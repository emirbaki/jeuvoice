//! The training data jobs in Rust: clean local clips, read a Hugging Face dataset, and write
//! the manifests.
//!
//! The Train tab asks the engine for these jobs (`prep_clean`, `prep_hf`, `prep_manifest`)
//! and polls `job` until the job ends. The Python engine ran them as background jobs. This
//! runner does the same on one thread per job, with `jeuvoice_core::train_prep` for the work.
//! It needs no graphics card, so it works in every build.
//!
//! [`WithPrep`] puts the runner in front of a voice engine: the prep calls and their job ids go
//! to the runner, and every other call goes to the voice engine.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::services::engine_api::{
    EngineApi, EngineError, Health, HfPrep, InpaintSpec, JobId, JobState, JobStatus, PrepClip, RenderRequest,
};
use jeuvoice_core::train_prep::{self as prep, HfQuery, HttpViewer, Viewer};

/// The id prefix of a prep job. A voice job never starts with it.
const PREFIX: &str = "prep-";

/// The most finished prep jobs the table keeps. A long session must not grow without bound.
const JOB_CAP: usize = 100;

struct Job {
    status: JobStatus,
    /// Set by `EngineApi::cancel`. No tab calls it yet.
    #[allow(dead_code)]
    cancel: Arc<AtomicBool>,
}

/// Drop the oldest finished prep rows above the cap. A running job is never dropped.
fn prune(table: &mut HashMap<JobId, Job>) {
    while table.len() >= JOB_CAP {
        let Some(oldest) = table
            .iter()
            .find(|(_, j)| matches!(j.status.state, JobState::Done | JobState::Failed | JobState::Cancelled))
            .map(|(id, _)| id.clone())
        else {
            break;
        };
        table.remove(&oldest);
    }
}

/// The prep jobs of this process.
pub struct PrepJobs {
    table: Arc<Mutex<HashMap<JobId, Job>>>,
    next: AtomicU64,
    viewer: Arc<dyn Viewer>,
}

impl Default for PrepJobs {
    fn default() -> Self {
        Self::with_viewer(Arc::new(HttpViewer::default()))
    }
}

impl PrepJobs {
    /// A runner that reads datasets through `viewer`. A test passes a fake viewer.
    pub fn with_viewer(viewer: Arc<dyn Viewer>) -> Self {
        Self { table: Arc::new(Mutex::new(HashMap::new())), next: AtomicU64::new(1), viewer }
    }

    /// True for the id of a prep job.
    #[cfg(test)]
    pub fn owns(id: &str) -> bool {
        id.starts_with(PREFIX)
    }

    /// Clean the local clips into `out_dir`. The result is `{"clips": [...]}`.
    pub fn clean(&self, clips: &[(String, String)], out_dir: &Path) -> JobId {
        let specs: Vec<prep::ClipSpec> = clips.iter().map(|(id, audio)| prep::ClipSpec { id: id.clone(), audio: audio.clone() }).collect();
        let out_dir = out_dir.to_path_buf();
        self.start(move |ctx| {
            // One clip at a time, so the progress moves and a cancel stops between clips.
            std::fs::create_dir_all(&out_dir).map_err(|e| folder_error(&out_dir, e))?;
            let mut done = Vec::with_capacity(specs.len());
            for (n, spec) in specs.iter().enumerate() {
                if ctx.cancelled() {
                    return Err(Stop::Cancelled);
                }
                ctx.progress(n, specs.len(), clip_message(n + 1, Some(specs.len())));
                let clip = prep::clean_clip(&spec.id, Path::new(&spec.audio), &out_dir).map_err(|e| Stop::Failed(e.to_string()))?;
                done.push(to_prep_clip(clip));
            }
            Ok(serde_json::json!({ "clips": done }))
        })
    }

    /// Read a Hugging Face dataset and write its clips into `req.out_dir`. The result is
    /// `{"clips": [...]}`.
    pub fn hf(&self, req: &HfPrep) -> JobId {
        let req = req.clone();
        let viewer = self.viewer.clone();
        self.start(move |ctx| {
            let query = HfQuery {
                repo: req.repo.clone(),
                config: req.config.clone(),
                split: req.split.clone(),
                audio_col: req.audio_col.clone(),
                text_col: req.text_col.clone(),
                limit: req.limit,
                token: req.token.clone(),
            };
            let scratch = req.out_dir.join(".download");
            let limit = req.limit.map(|n| n as usize);
            let rows = prep::read_rows(
                viewer.as_ref(),
                &query,
                &scratch,
                &mut |n| ctx.progress(n, limit.unwrap_or(0), clip_message(n, limit)),
                &|| ctx.cancelled(),
            );
            let _ = std::fs::remove_dir_all(&scratch);
            let rows = rows.map_err(|e| Stop::Failed(e.to_string()))?;
            if ctx.cancelled() {
                return Err(Stop::Cancelled);
            }
            let clips = prep::prep_hf(&rows, &req.repo, &req.out_dir).map_err(|e| Stop::Failed(e.to_string()))?;
            Ok(serde_json::json!({ "clips": clips.into_iter().map(to_prep_clip).collect::<Vec<_>>() }))
        })
    }

    /// Write `train.jsonl` and `dev.jsonl`. The result is `{"train": n, "dev": n}`.
    pub fn manifest(&self, clips: &[PrepClip], weights: &[(String, u32)], dev_ratio: f64, out_dir: &Path) -> JobId {
        let clips = clips.to_vec();
        let weights = weights.to_vec();
        let out_dir = out_dir.to_path_buf();
        self.start(move |_| {
            let (train, dev) = crate::train::local_prep::manifest(&clips, &weights, dev_ratio, &out_dir).map_err(Stop::Failed)?;
            Ok(serde_json::json!({ "train": train, "dev": dev }))
        })
    }

    /// The status of a prep job. `None` for an id that this runner did not give.
    pub fn job(&self, id: &str) -> Option<JobStatus> {
        self.table.lock().unwrap_or_else(|e| e.into_inner()).get(id).map(|j| j.status.clone())
    }

    /// Ask a prep job to stop. False for an id that this runner did not give.
    #[allow(dead_code)]
    pub fn cancel(&self, id: &str) -> bool {
        match self.table.lock().unwrap_or_else(|e| e.into_inner()).get(id) {
            Some(job) => {
                job.cancel.store(true, Ordering::SeqCst);
                true
            }
            None => false,
        }
    }

    fn start(&self, work: impl FnOnce(&Ctx) -> Result<serde_json::Value, Stop> + Send + 'static) -> JobId {
        let id = format!("{PREFIX}{}", self.next.fetch_add(1, Ordering::SeqCst));
        let cancel = Arc::new(AtomicBool::new(false));
        let status = JobStatus { state: JobState::Running, progress: 0.0, message: String::new(), result: None, error: None };
        {
            let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
            prune(&mut table);
            table.insert(id.clone(), Job { status, cancel: cancel.clone() });
        }
        let ctx = Ctx { id: id.clone(), table: self.table.clone(), cancel };
        std::thread::Builder::new()
            .name("jeuvoice-prep".into())
            .spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| work(&ctx))).unwrap_or_else(|_| {
                    Err(Stop::Failed(
                        crate::i18n::tr!("Preparing the data failed. Try again.", "Veri hazırlanamadı. Tekrar deneyin.").into(),
                    ))
                });
                ctx.finish(outcome);
            })
            .expect("the prep thread starts");
        id
    }
}

/// Why a job ended early.
enum Stop {
    Cancelled,
    Failed(String),
}

/// What a running job sees of its own table row.
struct Ctx {
    id: JobId,
    table: Arc<Mutex<HashMap<JobId, Job>>>,
    cancel: Arc<AtomicBool>,
}

impl Ctx {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }

    /// `done` of `total` clips. A total of 0 means an unknown total: the bar stays at 0.
    fn progress(&self, done: usize, total: usize, message: String) {
        if let Some(job) = self.table.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&self.id) {
            if total > 0 {
                job.status.progress = (done as f64 / total as f64).min(1.0);
            }
            job.status.message = message;
        }
    }

    fn finish(&self, outcome: Result<serde_json::Value, Stop>) {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let Some(job) = table.get_mut(&self.id) else { return };
        match outcome {
            Ok(result) => {
                job.status.state = JobState::Done;
                job.status.progress = 1.0;
                job.status.result = Some(result);
            }
            Err(Stop::Cancelled) => job.status.state = JobState::Cancelled,
            Err(Stop::Failed(reason)) => {
                job.status.state = JobState::Failed;
                job.status.error = Some(reason);
            }
        }
    }
}

fn clip_message(n: usize, total: Option<usize>) -> String {
    match total {
        Some(total) => crate::i18n::trf!("Clip {n} of {total}", "Klip {n} / {total}"),
        None => crate::i18n::trf!("Clip {n}", "Klip {n}"),
    }
}

fn folder_error(path: &Path, e: std::io::Error) -> Stop {
    let path = path.display();
    Stop::Failed(crate::i18n::trf!("The folder {path} could not be made: {e}", "{path} klasörü oluşturulamadı: {e}"))
}

fn to_prep_clip(c: prep::ClipResult) -> PrepClip {
    PrepClip { id: c.id, audio: c.audio, duration_s: c.duration_s, band_khz: c.band_khz, text: c.text, excluded: c.excluded }
}

/// A voice engine with the prep runner in front of it.
pub struct WithPrep {
    voice: Arc<dyn EngineApi>,
    prep: Arc<PrepJobs>,
}

impl WithPrep {
    pub fn new(voice: Arc<dyn EngineApi>, prep: Arc<PrepJobs>) -> Self {
        Self { voice, prep }
    }
}

impl EngineApi for WithPrep {
    fn health(&self) -> Result<Health, EngineError> {
        self.voice.health()
    }
    fn load(&self, model: &str, adapter_dir: Option<&str>, adapter_scale: f32, device: &str) -> Result<JobId, EngineError> {
        self.voice.load(model, adapter_dir, adapter_scale, device)
    }
    fn unload(&self) -> Result<(), EngineError> {
        self.voice.unload()
    }
    fn release_card(&self) -> Result<(), EngineError> {
        self.voice.release_card()
    }
    fn render(&self, req: &RenderRequest) -> Result<JobId, EngineError> {
        self.voice.render(req)
    }
    fn inpaint(&self, req: &RenderRequest, spec: &InpaintSpec) -> Result<JobId, EngineError> {
        self.voice.inpaint(req, spec)
    }
    fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
        match self.prep.job(id) {
            Some(status) => Ok(status),
            None => self.voice.job(id),
        }
    }
    fn cancel(&self, id: &JobId) -> Result<(), EngineError> {
        if self.prep.cancel(id) { Ok(()) } else { self.voice.cancel(id) }
    }
    fn fetch_adapter(&self, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, EngineError> {
        self.voice.fetch_adapter(repo, subfolder, token)
    }
    fn prep_clean(&self, clips: &[(String, String)], out_dir: &Path) -> Result<JobId, EngineError> {
        Ok(self.prep.clean(clips, out_dir))
    }
    fn prep_hf(&self, req: &HfPrep) -> Result<JobId, EngineError> {
        Ok(self.prep.hf(req))
    }
    fn prep_manifest(&self, clips: &[PrepClip], weights: &[(String, u32)], dev_ratio: f64, out_dir: &Path) -> Result<JobId, EngineError> {
        Ok(self.prep.manifest(clips, weights, dev_ratio, out_dir))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::engine_api::{FakeEngineApi, parse_prep_clips, parse_prep_manifest};
    use jeuvoice_core::train_prep::ViewerError;

    fn wait(api: &dyn EngineApi, id: &JobId) -> JobStatus {
        let started = std::time::Instant::now();
        loop {
            let s = api.job(id).unwrap();
            if matches!(s.state, JobState::Done | JobState::Failed | JobState::Cancelled) {
                return s;
            }
            assert!(started.elapsed().as_secs() < 20, "the job does not end");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn write_wav(path: &Path, n: usize, rate: u32, value: i16) {
        let spec = hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(path, spec).unwrap();
        for i in 0..n {
            // A tone, so the clean path finds speech level and a band.
            let s = (value as f32 * (i as f32 * 0.3).sin()) as i16;
            w.write_sample(s).unwrap();
        }
        w.finalize().unwrap();
    }

    fn wav_bytes(n: usize, rate: u32) -> Vec<u8> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("a.wav");
        write_wav(&p, n, rate, 8000);
        std::fs::read(p).unwrap()
    }

    /// A viewer with one config and `n` rows of audio.
    struct OneConfig(usize);

    impl Viewer for OneConfig {
        fn api(&self, path: &str, _token: Option<&str>) -> Result<(u16, Vec<u8>), ViewerError> {
            if path.starts_with("/splits") {
                return Ok((200, br#"{"splits":[{"config":"default","split":"train"}]}"#.to_vec()));
            }
            let rows: Vec<String> =
                (0..self.0).map(|i| format!(r#"{{"row":{{"audio":[{{"src":"a{i}","type":"audio/wav"}}],"text":"satır {i}"}}}}"#)).collect();
            Ok((200, format!(r#"{{"rows":[{}],"num_rows_total":{}}}"#, rows.join(","), self.0).into_bytes()))
        }
        fn asset(&self, _url: &str) -> Result<Vec<u8>, ViewerError> {
            Ok(wav_bytes(16_000, 16_000))
        }
    }

    fn engine(viewer: impl Viewer + 'static) -> WithPrep {
        WithPrep::new(Arc::new(FakeEngineApi::new()), Arc::new(PrepJobs::with_viewer(Arc::new(viewer))))
    }

    #[test]
    fn the_clean_job_writes_the_clips() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("in.wav");
        write_wav(&src, 48_000, 24_000, 8000);
        let api = engine(OneConfig(0));
        let id = api.prep_clean(&[("c1".into(), src.display().to_string())], &dir.path().join("out")).unwrap();
        assert!(PrepJobs::owns(&id), "{id}");
        let status = wait(&api, &id);
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        let clips = parse_prep_clips(&status).expect("a clip list");
        assert_eq!(clips.len(), 1);
        assert_eq!(clips[0].id, "c1");
        assert!(Path::new(&clips[0].audio).is_file(), "{}", clips[0].audio);
    }

    #[test]
    fn an_unreadable_clip_is_left_out_not_a_failure() {
        let dir = tempfile::tempdir().unwrap();
        let bad = dir.path().join("bad.wav");
        std::fs::write(&bad, b"not audio").unwrap();
        let api = engine(OneConfig(0));
        let id = api.prep_clean(&[("bad".into(), bad.display().to_string())], &dir.path().join("out")).unwrap();
        let status = wait(&api, &id);
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        let clips = parse_prep_clips(&status).unwrap();
        assert!(clips[0].excluded.is_some(), "the clip is left out with a reason");
    }

    #[test]
    fn the_hf_job_reads_the_rows_into_clips() {
        let dir = tempfile::tempdir().unwrap();
        let api = engine(OneConfig(3));
        let req = HfPrep {
            repo: "user/set".into(),
            config: None,
            split: "train".into(),
            audio_col: "audio".into(),
            text_col: Some("text".into()),
            limit: Some(2),
            token: None,
            out_dir: dir.path().join("hf"),
        };
        let status = wait(&api, &api.prep_hf(&req).unwrap());
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        let clips = parse_prep_clips(&status).unwrap();
        assert_eq!(clips.len(), 2, "the limit holds");
        // The engine's name: the repo with "/" as "__", then the row number.
        assert_eq!(clips[0].id, "user__set-00001");
        assert_eq!(clips[1].text, "satır 1");
        assert!((clips[0].duration_s - 1.0).abs() < 0.01, "{}", clips[0].duration_s);
        assert!(!dir.path().join("hf/.download").exists(), "the scratch folder is removed");
    }

    #[test]
    fn a_viewer_error_fails_the_job_in_plain_words() {
        struct Missing;
        impl Viewer for Missing {
            fn api(&self, _p: &str, _t: Option<&str>) -> Result<(u16, Vec<u8>), ViewerError> {
                Ok((404, b"{}".to_vec()))
            }
            fn asset(&self, _u: &str) -> Result<Vec<u8>, ViewerError> {
                Err(ViewerError::Download)
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let api = engine(Missing);
        let req = HfPrep {
            repo: "user/none".into(),
            config: None,
            split: "train".into(),
            audio_col: "audio".into(),
            text_col: None,
            limit: None,
            token: None,
            out_dir: dir.path().to_path_buf(),
        };
        let status = wait(&api, &api.prep_hf(&req).unwrap());
        assert_eq!(status.state, JobState::Failed);
        assert!(status.error.unwrap().contains("user/none"));
    }

    #[test]
    fn the_manifest_job_counts_the_rows() {
        let dir = tempfile::tempdir().unwrap();
        let clips: Vec<PrepClip> = (0..10)
            .map(|i| PrepClip {
                id: format!("c{i}"),
                audio: format!("c{i}.wav"),
                duration_s: 2.0,
                band_khz: 10.0,
                text: format!("metin {i}"),
                excluded: None,
            })
            .collect();
        let api = engine(OneConfig(0));
        let status = wait(&api, &api.prep_manifest(&clips, &[], 0.2, dir.path()).unwrap());
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        assert_eq!(parse_prep_manifest(&status), Some((8, 2)));
        assert!(dir.path().join("train.jsonl").is_file());
    }

    #[test]
    fn a_cancel_stops_a_prep_job() {
        // A viewer that waits until the job is cancelled.
        struct Slow(Arc<AtomicBool>);
        impl Viewer for Slow {
            fn api(&self, path: &str, _t: Option<&str>) -> Result<(u16, Vec<u8>), ViewerError> {
                if path.starts_with("/splits") {
                    return Ok((200, br#"{"splits":[{"config":"c","split":"train"}]}"#.to_vec()));
                }
                while !self.0.load(Ordering::SeqCst) {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
                Ok((200, br#"{"rows":[{"row":{"audio":[{"src":"a","type":"audio/wav"}]}}],"num_rows_total":5}"#.to_vec()))
            }
            fn asset(&self, _u: &str) -> Result<Vec<u8>, ViewerError> {
                Ok(wav_bytes(100, 16_000))
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let go = Arc::new(AtomicBool::new(false));
        let api = engine(Slow(go.clone()));
        let req = HfPrep {
            repo: "u/s".into(),
            config: None,
            split: "train".into(),
            audio_col: "audio".into(),
            text_col: None,
            limit: None,
            token: None,
            out_dir: dir.path().to_path_buf(),
        };
        let id = api.prep_hf(&req).unwrap();
        api.cancel(&id).unwrap();
        go.store(true, Ordering::SeqCst);
        assert_eq!(wait(&api, &id).state, JobState::Cancelled);
    }

    #[test]
    fn the_voice_calls_go_to_the_voice_engine() {
        let api = engine(OneConfig(0));
        assert!(api.health().is_ok(), "the fake voice engine answers the health call");
        assert!(api.prep.job("load-1").is_none(), "the runner does not own a voice id");
        assert!(!PrepJobs::owns("load-1"));
    }
}
