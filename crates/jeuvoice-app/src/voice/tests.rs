//! Headless tests of the Voice tab with `FakeEngineApi` and `FakeTranscriber`.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::services::engine_api::{EngineApi, FakeEngineApi, JobId, JobState, JobStatus, RenderRequest};
use jeuvoice_core::preset::{AdapterRef, DEFAULT_ADAPTER_SCALE, ModelRef, Preset, PresetKind, save_preset};
use jeuvoice_core::transcript::{Transcript, Word};
use jeuvoice_whisper::{FakeTranscriber, TranscribeOptions, Transcriber, WhisperError};
use rune::{Env, FileDialogKind, Runtime};

use crate::services::player::PlayerOwner;
use crate::settings::{ExportFormat, ExportLoudness, MemStore, Settings};
use crate::state::{App, Deps};
use crate::view::view;
use crate::voice::autofix::BurstFlag;
use crate::voice::state::{PendingAction, VoiceState, projects_root};

/// A transcriber that hears one word per quarter second, so spans track audio length.
struct Spanning;

impl Transcriber for Spanning {
    fn transcribe(&self, samples: &[f32], opts: &TranscribeOptions, _: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
        let secs = samples.len() as f64 / 16_000.0;
        let n = (secs / 0.25).ceil().max(1.0) as usize;
        Ok(Transcript {
            language: opts.language.clone(),
            words: (0..n).map(|i| Word { text: format!("w{i}"), start: i as f64 * 0.25, end: (i + 1) as f64 * 0.25, prob: 1.0 }).collect(),
        })
    }
}

/// A transcriber that hears the script words and gives "damara" the duration of each call.
struct StretchEar {
    /// One "damara" duration per call; `None` leaves the word out, as a merged word does.
    plan: Mutex<Vec<Option<f64>>>,
    calls: AtomicUsize,
}

impl StretchEar {
    fn new(plan: Vec<Option<f64>>) -> Self {
        Self { plan: Mutex::new(plan), calls: AtomicUsize::new(0) }
    }
}

impl Transcriber for StretchEar {
    fn transcribe(&self, _samples: &[f32], opts: &TranscribeOptions, _: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
        let call = self.calls.fetch_add(1, Ordering::SeqCst);
        let plan = self.plan.lock().unwrap();
        let seconds = plan.get(call).copied().flatten();
        drop(plan);
        let mut words = vec![Word { text: "çenesiyle".into(), start: 0.0, end: 0.3, prob: 1.0 }];
        let mut at = 0.3;
        if let Some(seconds) = seconds {
            words.push(Word { text: "damara".into(), start: at, end: at + seconds, prob: 1.0 });
            at += seconds;
        }
        words.push(Word { text: "tutunur".into(), start: at, end: at + 0.3, prob: 1.0 });
        Ok(Transcript { language: opts.language.clone(), words })
    }
}

/// Records the render requests the engine sees.
struct Spy {
    inner: FakeEngineApi,
    seen: Mutex<Vec<SpyReq>>,
}

#[derive(Clone, Debug)]
struct SpyReq {
    base_seed: u64,
    guidance: f32,
    respell: Vec<(String, String)>,
    pronounce: Vec<(String, String)>,
    ref_audio: Option<String>,
    paragraphs: Option<Vec<usize>>,
    tr_rule: bool,
    tr_rate: Option<f32>,
    /// `(span start, span end, new frames, tail)` for an inpaint job, `None` for a render.
    inpaint: Option<(usize, usize, usize, bool)>,
    /// The part tokens of an inpaint job, `None` when the engine must encode the WAV.
    tokens: Option<PathBuf>,
    /// The text the inpaint job decodes.
    text: String,
}

impl EngineApi for Spy {
    fn health(&self) -> Result<crate::services::engine_api::Health, crate::services::engine_api::EngineError> {
        self.inner.health()
    }
    fn load(&self, m: &str, a: Option<&str>, s: f32, d: &str) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.load(m, a, s, d)
    }
    fn unload(&self) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.unload()
    }
    fn render(&self, req: &RenderRequest) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.seen.lock().unwrap().push(SpyReq {
            base_seed: req.base_seed,
            guidance: req.preset.guidance,
            respell: req.terms.respell.clone(),
            pronounce: req.terms.pronounce.clone(),
            ref_audio: req.preset.ref_audio.clone(),
            paragraphs: req.paragraphs.clone(),
            tr_rule: req.preset.tr_rule,
            tr_rate: req.preset.tr_rate,
            inpaint: None,
            tokens: None,
            text: String::new(),
        });
        self.inner.render(req)
    }
    fn inpaint(
        &self,
        req: &RenderRequest,
        spec: &crate::services::engine_api::InpaintSpec,
    ) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.seen.lock().unwrap().push(SpyReq {
            base_seed: req.base_seed,
            guidance: req.preset.guidance,
            respell: req.terms.respell.clone(),
            pronounce: req.terms.pronounce.clone(),
            ref_audio: req.preset.ref_audio.clone(),
            paragraphs: req.paragraphs.clone(),
            tr_rule: req.preset.tr_rule,
            tr_rate: req.preset.tr_rate,
            inpaint: Some((spec.span.0, spec.span.1, spec.new_frames, spec.tail)),
            tokens: spec.tokens_file.clone(),
            text: spec.text.clone(),
        });
        self.inner.inpaint(req, spec)
    }
    fn job(&self, id: &JobId) -> Result<JobStatus, crate::services::engine_api::EngineError> {
        self.inner.job(id)
    }
    fn cancel(&self, id: &JobId) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.cancel(id)
    }
    fn fetch_adapter(&self, r: &str, s: Option<&str>, t: Option<&str>) -> Result<PathBuf, crate::services::engine_api::EngineError> {
        self.inner.fetch_adapter(r, s, t)
    }
}

/// The order of render and transcription calls across the worker threads.
#[derive(Default)]
struct CallLog {
    calls: Mutex<Vec<&'static str>>,
}

impl CallLog {
    fn push(&self, call: &'static str) {
        self.calls.lock().unwrap().push(call);
    }

    fn calls(&self) -> Vec<&'static str> {
        self.calls.lock().unwrap().clone()
    }

    fn clear(&self) {
        self.calls.lock().unwrap().clear();
    }

    /// The index of the first `name` call, or the length when there is none.
    fn first(&self, name: &str) -> usize {
        self.calls().iter().position(|c| *c == name).unwrap_or(usize::MAX)
    }

    /// The index of the last `name` call, or 0 when there is none.
    fn last(&self, name: &str) -> usize {
        self.calls().iter().rposition(|c| *c == name).unwrap_or(0)
    }
}

/// The fake engine that records each render, inpaint and unload call.
struct Ordered {
    inner: Arc<dyn EngineApi>,
    log: Arc<CallLog>,
}

impl EngineApi for Ordered {
    fn health(&self) -> Result<crate::services::engine_api::Health, crate::services::engine_api::EngineError> {
        self.inner.health()
    }
    fn load(&self, m: &str, a: Option<&str>, s: f32, d: &str) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.load(m, a, s, d)
    }
    fn unload(&self) -> Result<(), crate::services::engine_api::EngineError> {
        self.log.push("unload");
        self.inner.unload()
    }
    fn render(&self, req: &RenderRequest) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.log.push("render");
        self.inner.render(req)
    }
    fn inpaint(
        &self,
        req: &RenderRequest,
        spec: &crate::services::engine_api::InpaintSpec,
    ) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.log.push("inpaint");
        self.inner.inpaint(req, spec)
    }
    fn job(&self, id: &JobId) -> Result<JobStatus, crate::services::engine_api::EngineError> {
        self.inner.job(id)
    }
    fn cancel(&self, id: &JobId) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.cancel(id)
    }
    fn fetch_adapter(&self, r: &str, s: Option<&str>, t: Option<&str>) -> Result<PathBuf, crate::services::engine_api::EngineError> {
        self.inner.fetch_adapter(r, s, t)
    }
}

/// The transcriber that records each call and hears a short fixed text.
struct OrderEar {
    log: Arc<CallLog>,
}

impl Transcriber for OrderEar {
    fn transcribe(&self, _samples: &[f32], opts: &TranscribeOptions, _: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
        self.log.push("transcribe");
        Ok(Transcript { language: opts.language.clone(), words: heard("Joel Ellie").words })
    }
}

fn heard(text: &str) -> jeuvoice_core::transcript::Transcript {
    jeuvoice_core::transcript::Transcript {
        language: "tr".into(),
        words: text
            .split_whitespace()
            .enumerate()
            .map(|(i, w)| jeuvoice_core::transcript::Word { text: w.into(), start: i as f64, end: i as f64 + 0.5, prob: 1.0 })
            .collect(),
    }
}

/// A preset saved under `name` with an adapter strength. `None` reads as the trained adapter.
fn preset_with_scale(dir: &Path, name: &str, scale: Option<f32>) -> Preset {
    let mut preset = jeuvoice_core::preset::default_preset();
    preset.name = name.into();
    // A seed preset needs no reference clip, so the fake engine loads with no file.
    preset.kind = PresetKind::Seed;
    preset.ref_audio = None;
    preset.ref_text = None;
    preset.adapter_scale = scale;
    save_preset(dir, &preset, None).unwrap();
    preset
}

/// Records the adapter strength of every load call.
struct LoadSpy {
    inner: FakeEngineApi,
    scales: Mutex<Vec<f32>>,
}

impl LoadSpy {
    fn new() -> Self {
        Self { inner: FakeEngineApi::new(), scales: Mutex::new(Vec::new()) }
    }

    fn scales(&self) -> Vec<f32> {
        self.scales.lock().unwrap().clone()
    }
}

impl EngineApi for LoadSpy {
    fn health(&self) -> Result<crate::services::engine_api::Health, crate::services::engine_api::EngineError> {
        self.inner.health()
    }
    fn load(
        &self,
        model: &str,
        adapter_dir: Option<&str>,
        adapter_scale: f32,
        device: &str,
    ) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.scales.lock().unwrap().push(adapter_scale);
        self.inner.load(model, adapter_dir, adapter_scale, device)
    }
    fn unload(&self) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.unload()
    }
    fn render(&self, req: &RenderRequest) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.render(req)
    }
    fn inpaint(
        &self,
        req: &RenderRequest,
        spec: &crate::services::engine_api::InpaintSpec,
    ) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.inpaint(req, spec)
    }
    fn job(&self, id: &JobId) -> Result<JobStatus, crate::services::engine_api::EngineError> {
        self.inner.job(id)
    }
    fn cancel(&self, id: &JobId) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.cancel(id)
    }
    fn fetch_adapter(&self, r: &str, s: Option<&str>, t: Option<&str>) -> Result<PathBuf, crate::services::engine_api::EngineError> {
        self.inner.fetch_adapter(r, s, t)
    }
}

fn test_preset(presets: &Path) -> Preset {
    let preset = Preset {
        name: "test".into(),
        kind: PresetKind::Seed,
        ref_audio: None,
        ref_text: None,
        ref_prompt: None,
        seed: 1,
        instruct: None,
        model: ModelRef { base: "k2-fsa/OmniVoice".into(), adapter: AdapterRef::None },
        guidance: 2.5,
        pause: 0.1,
        para_pause: 0.3,
        num_step: 32,
        speed: 1.0,
        pitch_shift: 0.0,
        variety: 0.0,
        tr_rate: None,
        adapter_scale: None,
    };
    // Seed presets need no clip: save without one.
    save_preset(presets, &preset, None).unwrap();
    preset
}

/// The engine that always fails renders, for the failure path.
struct FailingEngine;

impl EngineApi for FailingEngine {
    fn health(&self) -> Result<crate::services::engine_api::Health, crate::services::engine_api::EngineError> {
        Ok(crate::services::engine_api::Health {
            ok: true,
            backend: "fake".into(),
            device: "none".into(),
            vram_total_gb: None,
            model_loaded: false,
            version: "test".into(),
        })
    }
    fn load(&self, _: &str, _: Option<&str>, _: f32, _: &str) -> Result<JobId, crate::services::engine_api::EngineError> {
        Err(crate::services::engine_api::EngineError::Stopped)
    }
    fn unload(&self) -> Result<(), crate::services::engine_api::EngineError> {
        Ok(())
    }
    fn render(&self, _: &crate::services::engine_api::RenderRequest) -> Result<JobId, crate::services::engine_api::EngineError> {
        Err(crate::services::engine_api::EngineError::Stopped)
    }
    fn job(&self, _: &JobId) -> Result<JobStatus, crate::services::engine_api::EngineError> {
        Err(crate::services::engine_api::EngineError::Stopped)
    }
    fn cancel(&self, _: &JobId) -> Result<(), crate::services::engine_api::EngineError> {
        Ok(())
    }
    fn fetch_adapter(&self, _: &str, _: Option<&str>, _: Option<&str>) -> Result<PathBuf, crate::services::engine_api::EngineError> {
        Err(crate::services::engine_api::EngineError::Stopped)
    }
}

/// The fake engine, with render jobs that end as cancelled by the user.
struct Stopping {
    inner: FakeEngineApi,
}

impl EngineApi for Stopping {
    fn health(&self) -> Result<crate::services::engine_api::Health, crate::services::engine_api::EngineError> {
        self.inner.health()
    }
    fn load(&self, m: &str, a: Option<&str>, s: f32, d: &str) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.load(m, a, s, d)
    }
    fn unload(&self) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.unload()
    }
    fn render(&self, req: &RenderRequest) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.render(req)?;
        Ok("stop-render".into())
    }
    fn job(&self, id: &JobId) -> Result<JobStatus, crate::services::engine_api::EngineError> {
        if id == "stop-render" {
            return Ok(JobStatus { state: JobState::Cancelled, progress: 0.5, message: "Stopped.".into(), result: None, error: None });
        }
        self.inner.job(id)
    }
    fn cancel(&self, id: &JobId) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.cancel(id)
    }
    fn fetch_adapter(&self, r: &str, s: Option<&str>, t: Option<&str>) -> Result<PathBuf, crate::services::engine_api::EngineError> {
        self.inner.fetch_adapter(r, s, t)
    }
}

struct Rig {
    rt: Runtime<App>,
    tmp: tempfile::TempDir,
}
impl Rig {
    fn with_engine(engine: Arc<dyn EngineApi>) -> Self {
        Self::with_all(engine, Arc::new(FakeTranscriber(heard("Joel Ellie"))))
    }

    fn with_all(engine: Arc<dyn EngineApi>, transcriber: Arc<dyn Transcriber>) -> Self {
        Self::at_size(engine, transcriber, (1100.0, 720.0))
    }

    /// The same rig at another window size, for the layout tests.
    fn at_size(engine: Arc<dyn EngineApi>, transcriber: Arc<dyn Transcriber>, size: (f32, f32)) -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let deps = Deps {
            whisper: crate::services::speech::WhisperService::for_tests(transcriber),
            ensure_model: None,
            cache_dir: Some(tmp.path().join("cache")),
            sound: false,
            model: None,
            settings: Default::default(),
            settings_path: Some(tmp.path().join("config").join("settings.json")),
            token_store: Arc::new(MemStore::default()),
            setup_paths: None,
        };
        let mut app = App::new(deps);
        test_preset(&tmp.path().join("presets"));
        app.voice.set_dirs(tmp.path().join("presets"), tmp.path().join("projects"));
        app.voice.deps.picks_dir = tmp.path().join("picks");
        app.voice.engine_api = Some(engine);
        App::setup(&mut app, Arc::new(|| {}));
        let mut rt = Runtime::new(app, view, size, Env { system_dark: true, scale: 2.0 });
        rt.poll = Some(App::poll);
        rt.frame(0.0);
        rt.frame(1.0 / 60.0);
        let mut rig = Rig { rt, tmp };
        rig.tap("tab-voice");
        rig
    }

    fn dir(&self) -> &Path {
        self.tmp.path()
    }

    fn until(&mut self, what: &str, done: impl Fn(&App) -> bool) {
        let start = Instant::now();
        while !done(&self.rt.state) {
            if start.elapsed() >= Duration::from_secs(60) {
                eprintln!(
                    "TIMEOUT waiting for {what}: status={:?} notice={:?} timeline={} project={} takes={:?} sel={:?} picked={:?} splices={:?}",
                    self.rt.state.voice.state,
                    self.rt.state.voice.notice,
                    self.rt.state.voice.timeline.is_some(),
                    self.rt.state.voice.project.is_some(),
                    self.rt.state.voice.project.as_ref().map(|p| p
                        .paragraphs
                        .iter()
                        .map(|q| (q.index, q.takes.len(), q.splices.len()))
                        .collect::<Vec<_>>()),
                    self.rt.state.voice.view.selection,
                    self.rt.state.voice.picked_take,
                    self.rt.state.voice.project.as_ref().map(|p| p.paragraphs.iter().map(|q| q.splices.clone()).collect::<Vec<_>>()),
                );
                panic!("timed out waiting for {what}");
            }
            std::thread::sleep(Duration::from_millis(5));
            self.rt.frame(1.0 / 60.0);
        }
        self.rt.frame(1.0 / 60.0);
        self.rt.frame(1.0 / 60.0);
    }

    /// Run frames until the layout settles: a rebuilt row animates into place.
    fn settle(&mut self) {
        for _ in 0..30 {
            self.rt.frame(1.0 / 60.0);
        }
    }

    fn tap(&mut self, key: &str) {
        let (x, y) = self.rt.find(key).unwrap_or_else(|| panic!("{key} is on screen"));
        self.rt.pointer_move(x, y);
        self.rt.pointer_down(x, y);
        self.rt.frame(1.0 / 120.0);
        self.rt.pointer_up(x, y);
        self.rt.frame(1.0 / 120.0);
        self.rt.frame(1.0 / 120.0);
    }

    fn text(&self, key: &str) -> String {
        self.rt
            .elements()
            .into_iter()
            .find(|e| e.key.as_deref() == Some(key) && !e.exiting)
            .and_then(|e| e.text.or(e.label))
            .unwrap_or_else(|| panic!("{key} shows text"))
    }

    fn on_screen(&self, key: &str) -> bool {
        self.rt.find(key).is_some()
    }

    fn paste_script(&mut self, script: &str) {
        self.tap("voice-script");
        self.rt.paste(script);
        // One frame applies the paste and polls; the next lets the cached flags reach the view.
        self.rt.frame(1.0 / 60.0);
        self.rt.frame(1.0 / 60.0);
    }
}

#[test]
fn the_pronunciation_panel_flags_and_accepts_a_word() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Beethoven'ın hikayesi");
    assert!(rig.on_screen("voice-pron-flag-beethoven"), "the foreign word is flagged");
    assert!(rig.on_screen("voice-pron-flag-hikayesi"), "the missing circumflex is flagged");
    rig.tap("voice-pron-accept-beethoven");
    assert_eq!(rig.rt.state.voice.pronounce, vec![("Beethoven".to_string(), "Betovın".to_string())]);
    assert!(rig.on_screen("voice-pron-entry-Beethoven/text"));
    rig.tap("voice-pron-entry-Beethoven/remove");
    assert!(rig.rt.state.voice.pronounce.is_empty());
}

/// The dictionary rows keep the word as their key: removing a middle entry leaves the other
/// rows, and their text, on the same keys.
#[test]
fn removing_a_middle_pronunciation_keeps_the_other_rows() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.rt.update(|s, _| {
        s.voice.pronounce = vec![
            ("Ankara".to_string(), "Ankara".to_string()),
            ("Beethoven".to_string(), "Betovın".to_string()),
            ("NATO".to_string(), "Nato".to_string()),
        ];
    });
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.text("voice-pron-entry-Beethoven/text"), "Beethoven -> Betovın");
    rig.tap("voice-pron-entry-Beethoven/remove");
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.rt.state.voice.pronounce, vec![("Ankara".to_string(), "Ankara".to_string()), ("NATO".to_string(), "Nato".to_string())]);
    assert!(rig.on_screen("voice-pron-entry-Ankara/text"), "the row above keeps its key");
    assert!(rig.on_screen("voice-pron-entry-NATO/text"), "the row below keeps its key");
    assert!(!rig.on_screen("voice-pron-entry-Beethoven"), "the removed row left");
    assert_eq!(rig.text("voice-pron-entry-NATO/text"), "NATO -> Nato", "the remaining row keeps its text");
}

#[test]
fn the_pronunciation_analysis_is_cached_for_the_same_text() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Beethoven'ın hikayesi");
    let first = rig.rt.state.voice.pron_flags.clone();
    let runs = rig.rt.state.voice.pron_flags_runs;
    assert!(runs >= 1, "the first text is analysed");
    // The view runs on every frame: the same text and dictionary must not run `analyze` again.
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.rt.state.voice.pron_flags, first);
    assert_eq!(rig.rt.state.voice.pron_flags_runs, runs, "the same text is not analysed again");
    // A new text changes the key and runs the analysis once.
    rig.paste_script("Başka bir metin.");
    assert!(rig.rt.state.voice.pron_flags_runs > runs, "a new text is analysed");
}

#[test]
fn the_pronunciation_dictionary_reaches_the_engine_request() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(Spanning));
    rig.paste_script("Beethoven'ın hikayesi");
    rig.tap("voice-pron-accept-beethoven");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.is_some());
    let seen = spy.seen.lock().unwrap().clone();
    let pair = ("Beethoven".to_string(), "Betovın".to_string());
    assert!(seen.iter().any(|r| r.pronounce.contains(&pair)), "the render request carries the dictionary: {seen:?}");
    assert!(rig.rt.state.voice.project.as_ref().unwrap().terms.pronounce.contains(&pair), "the project saves the dictionary");
}

#[test]
fn the_pronunciation_panel_offers_both_homophones() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Bu hala güzel.");
    assert!(rig.on_screen("voice-pron-flag-hala"));
    rig.tap("voice-pron-hat-hala");
    assert_eq!(rig.rt.state.voice.pronounce, vec![("hala".to_string(), "hâlâ".to_string())]);
}

#[test]
fn a_long_script_scrolls_inside_its_panel_instead_of_covering_the_status() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    let script = (1..=60).map(|i| format!("Paragraf {i} burada duruyor ve satır uzuyor.")).collect::<Vec<_>>().join("\n\n");
    rig.paste_script(&script);
    let elements = rig.rt.elements();
    let find =
        |key: &str| elements.iter().find(|e| e.key.as_deref() == Some(key) && !e.exiting).unwrap_or_else(|| panic!("{key} is on screen"));
    let viewport = find("voice-script-viewport");
    let field = find("voice-script");
    let status = find("voice-status");
    assert!((viewport.target[3] - 220.0).abs() < 0.5, "the script panel keeps its 220 pt height: {:?}", viewport.target);
    assert!(field.target[3] > viewport.target[3], "the whole script lays out in the scroll content: {:?}", field.target);
    assert!(field.visible[3] <= viewport.target[3] + 0.5, "the panel clips the field: {:?} in {:?}", field.visible, viewport.target);
    assert!(status.target[1] >= viewport.target[1] + viewport.target[3] - 0.5, "the status stays below the panel");
}

#[test]
fn a_stopped_render_is_a_message_not_a_failure() {
    let mut rig = Rig::with_engine(Arc::new(Stopping { inner: FakeEngineApi::new() }));
    rig.paste_script("Bir cümle.");
    rig.tap("voice-generate");
    rig.until("the stop message", |s| s.voice.notice.is_some());
    assert!(matches!(rig.rt.state.voice.state, VoiceState::Ready), "a stop is not a failure");
    assert_eq!(rig.rt.state.voice.notice.as_deref(), Some("The render stopped. The finished parts are kept."));
}

#[test]
fn generate_builds_a_timeline_with_words() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let tl = rig.rt.state.voice.timeline.as_ref().unwrap();
    assert!(tl.audio.samples.len() > 24_000, "two paragraphs of audio");
    assert!(matches!(rig.rt.state.voice.state, VoiceState::Ready));
    // The project exists on disk with takes for both paragraphs.
    let dir = rig.dir().join("projects").join("Untitled");
    assert!(dir.join("project.json").exists());
    let project = jeuvoice_core::project::load(&dir).unwrap();
    assert_eq!(project.paragraphs.len(), 2);
    assert!(project.paragraphs.iter().all(|p| p.takes.len() == 1 && p.words.len() == 2));
    assert!(dir.join("audio").join("p00_t1.wav").exists());
    assert!(dir.join("audio").join("p01_t1.wav").exists());
}

#[test]
fn generate_renders_every_paragraph_before_whisper_runs() {
    let log = Arc::new(CallLog::default());
    let engine = Arc::new(Ordered { inner: Arc::new(FakeEngineApi::new()), log: log.clone() });
    let mut rig = Rig::with_all(engine, Arc::new(OrderEar { log: log.clone() }));
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let calls = log.calls();
    assert_eq!(calls.iter().filter(|c| **c == "transcribe").count(), 2, "{calls:?}");
    assert!(log.last("render") < log.first("transcribe"), "every render runs before the first Whisper call: {calls:?}");
}

#[test]
fn retakes_render_every_take_before_whisper_runs() {
    let log = Arc::new(CallLog::default());
    let engine = Arc::new(Ordered { inner: Arc::new(FakeEngineApi::new()), log: log.clone() });
    let mut rig = Rig::with_all(engine, Arc::new(OrderEar { log: log.clone() }));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let before = rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0].takes.len();
    log.clear();
    drag_wave(&mut rig, 0.3, 0.8);
    rig.tap("voice-retake");
    rig.until("three takes appear", |s| {
        s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == before + 3) && !s.voice.is_busy()
    });
    let calls = log.calls();
    assert_eq!(calls.iter().filter(|c| **c == "render").count(), 3, "{calls:?}");
    assert_eq!(calls.iter().filter(|c| **c == "transcribe").count(), 3, "{calls:?}");
    assert!(log.last("render") < log.first("transcribe"), "every render runs before the first Whisper call: {calls:?}");
}

#[test]
fn word_fixes_render_every_candidate_before_whisper_runs() {
    let log = Arc::new(CallLog::default());
    let engine = Arc::new(Ordered { inner: Arc::new(FakeEngineApi::new()), log: log.clone() });
    let mut rig = Rig::with_all(engine, Arc::new(OrderEar { log: log.clone() }));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    log.clear();
    rig.rt.update(|s, _| s.voice.fix_word(0));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four word takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5) && !s.voice.is_busy());
    let calls = log.calls();
    assert_eq!(calls.iter().filter(|c| **c == "inpaint").count(), 4, "{calls:?}");
    assert_eq!(calls.iter().filter(|c| **c == "transcribe").count(), 4, "{calls:?}");
    assert!(log.last("inpaint") < log.first("transcribe"), "every candidate renders before the first Whisper call: {calls:?}");
}

#[test]
fn a_render_shows_the_audio_length_and_the_render_time() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    assert!(!rig.on_screen("voice-render-time"), "no time before the first render");
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.frame(1.0 / 60.0);
    let stats = rig.rt.state.voice.render_stats.expect("the render keeps its times");
    let tl = rig.rt.state.voice.timeline.as_ref().unwrap();
    let audio_s = tl.audio.samples.len() as f64 / f64::from(tl.audio.rate);
    assert!((stats.audio_s - audio_s).abs() < 1e-6, "{} against {audio_s}", stats.audio_s);
    assert!(stats.render_s > 0.0, "the render took some time");
    let line = rig.text("voice-render-time");
    assert!(line.contains("s of audio in"), "{line}");
}

#[test]
fn the_render_time_line_reads_well_in_both_languages() {
    use crate::voice::state::{RenderStats, render_time_text};
    let fast = RenderStats { audio_s: 8.76, render_s: 2.43, load_s: 0.2 };
    let slow = RenderStats { audio_s: 4.0, render_s: 8.0, load_s: 9.14 };
    crate::i18n::set_lang(crate::i18n::Lang::En);
    assert_eq!(render_time_text(&fast), "8.8 s of audio in 2.4 s (3.6× real time).");
    // A load over 1 s shows too. Slower than real time shows the factor under 1.
    assert_eq!(render_time_text(&slow), "4.0 s of audio in 8.0 s (0.5× real time). The model load took 9.1 s.");
    crate::i18n::set_lang(crate::i18n::Lang::Tr);
    assert_eq!(render_time_text(&fast), "8,8 sn ses, 2,4 sn'de üretildi (gerçek zamanın 3,6 katı).");
    assert_eq!(render_time_text(&slow), "4,0 sn ses, 8,0 sn'de üretildi (gerçek zamanın 0,5 katı). Model 9,1 sn'de yüklendi.");
    crate::i18n::set_lang(crate::i18n::Lang::En);
}

#[test]
fn the_play_button_takes_the_player_and_plays_the_timeline() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    // Transcribe may own the shared player after an earlier file.
    rig.rt
        .state
        .transcribe
        .player_mut()
        .load(PlayerOwner::Transcribe, jeuvoice_core::audio::Audio { samples: vec![0.0; 100], rate: 16_000 });
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.tap("voice-play");
    assert_eq!(rig.rt.state.transcribe.player().owner(), Some(PlayerOwner::Voice), "the Voice tab takes the player and loads the timeline");
}

#[test]
fn a_new_project_clears_the_old_timeline() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.is_some());

    rig.tap("voice-new");
    let voice = &rig.rt.state.voice;
    assert!(voice.timeline.is_none(), "the old waveform and player are gone");
    let project = voice.project.as_ref().expect("a project is open");
    assert!(project.paragraphs.iter().all(|p| p.takes.is_empty()), "no old takes");
}

#[test]
fn a_new_project_needs_no_name() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.rt.state.voice.name_field = rune::TextEdit::new("");

    rig.tap("voice-new");
    let project = rig.rt.state.voice.project.as_ref().expect("New opens a project even without a name");
    assert_eq!(project.name, "Untitled", "the fallback name");
}

#[test]
fn reopening_restores_the_timeline() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let dir = rig.dir().join("projects").join("Untitled");
    let before = rig.rt.state.voice.timeline.as_ref().unwrap().audio.samples.len();
    rig.rt.state.voice.open_project(&dir);
    rig.rt.frame(1.0 / 60.0);
    let after = rig.rt.state.voice.timeline.as_ref().expect("timeline rebuilt").audio.samples.len();
    assert_eq!(before, after);
    assert!(rig.rt.state.voice.script_field.text.contains("İkinci paragraf"));
}

#[test]
fn export_wav_matches_the_timeline() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let samples = rig.rt.state.voice.timeline.as_ref().unwrap().audio.samples.len();
    rig.rt.state.voice.export_subtitles = false;
    rig.tap("voice-export-wav");
    assert_eq!(rig.rt.file_dialog().map(|(k, _)| k), Some(FileDialogKind::Save));
    let to = rig.dir().join("out.wav");
    rig.rt.resolve_file_dialog(Some(to.clone())).unwrap();
    // The project save also says "Saved Untitled.": wait for the WAV notice only.
    rig.until("the export is saved", |s| s.voice.notice.as_deref() == Some("Saved out.wav."));
    let mut reader = hound::WavReader::open(&to).unwrap();
    assert_eq!(reader.spec().sample_rate, 24_000);
    assert_eq!(reader.samples::<i16>().count(), samples);
}

#[test]
fn the_export_choices_are_saved() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Bir cümle.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));

    rig.tap("voice-export-options");
    assert!(rig.on_screen("voice-export-format-mp3"), "the export panel shows its format choices");
    rig.tap("voice-export-format-mp3");
    rig.tap("voice-export-loudness-minus14");
    rig.tap("voice-export-subtitles");

    let export = rig.rt.state.settings.export;
    assert_eq!(export.format, ExportFormat::Mp3);
    assert_eq!(export.loudness, ExportLoudness::Minus14);
    assert!(!export.subtitles, "the switch turned the sidecar off");
    let saved = Settings::load_from(&rig.dir().join("config").join("settings.json"));
    assert_eq!(saved.export, export, "the choices survive a reload");
}

#[test]
fn engine_failure_shows_a_message_and_restart() {
    let mut rig = Rig::with_engine(Arc::new(FailingEngine));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the failure shows", |s| matches!(s.voice.state, VoiceState::Failed(_)));
    assert!(rig.text("voice-status").contains("stopped"), "plain engine error: {}", rig.text("voice-status"));
    // The project draft survives the failure.
    assert!(rig.rt.state.voice.project.is_some());
    // Restart lives in the Settings tab, next to the engine status.
    rig.tap("tab-settings");
    assert!(rig.on_screen("restart-engine"));
    assert!(rig.text("engine-status").starts_with("Voice engine: "));
}

#[test]
fn projects_root_defaults_under_documents() {
    let root = projects_root();
    assert!(root.ends_with("JeuVoice"), "projects live in {}", root.display());
}

/// Renders the tab with a generated fixture to `target/voice.png`:
/// `scripts\cargo.cmd test -p jeuvoice-app snap_voice -- --ignored`.
#[test]
#[ignore]
fn snap_voice() {
    snap_voice_to("voice", view);
}

/// The same in Turkish: `target/voice-tr.png`.
#[test]
#[ignore]
fn snap_voice_tr() {
    snap_voice_to("voice-tr", crate::i18n::turkish_view);
}

fn snap_voice_to(name: &str, view: fn(&App, &mut rune::Cx<App>) -> rune::El) {
    use jeuvoice_core::audio::Audio;
    use jeuvoice_core::peaks::{PEAKS_PER_SECOND, Peaks};
    use jeuvoice_core::project::Project;
    use jeuvoice_core::transcript::{Transcript, Word};
    use jeuvoice_whisper::FakeTranscriber;

    use crate::settings::MemStore;
    use crate::state::{App, Deps};
    use crate::voice::state::VoiceTimeline;

    fn fixture() -> App {
        let tmp = tempfile::tempdir().unwrap();
        let keep = tmp.keep();
        let deps = Deps {
            whisper: crate::services::speech::WhisperService::for_tests(Arc::new(FakeTranscriber(Transcript::default()))),
            ensure_model: None,
            cache_dir: None,
            sound: false,
            model: None,
            settings: Default::default(),
            settings_path: None,
            token_store: Arc::new(MemStore::default()),
            setup_paths: None,
        };
        let mut app = App::new(deps);
        app.tab = crate::state::Tab::Voice;
        app.voice.set_dirs(keep.join("presets"), keep.join("projects"));
        let words = vec![
            Word { text: "Joel".into(), start: 0.2, end: 0.6, prob: 0.9 },
            Word { text: "giriyor.".into(), start: 0.7, end: 1.5, prob: 0.9 },
        ];
        let audio = Audio { samples: vec![0.1; 2 * 24_000], rate: 24_000 };
        let peaks = Peaks { per_second: PEAKS_PER_SECOND, min: vec![-0.1; 20], max: vec![0.1; 20], zcr: vec![0.05; 20] };
        app.voice.project = Some(Project {
            version: 1,
            name: "ornek".into(),
            script: "Joel giriyor.".into(),
            preset: "test".into(),
            terms: Default::default(),
            render: Default::default(),
            paragraphs: vec![],
        });
        app.voice.timeline = Some(VoiceTimeline { audio, words, language: "tr".into(), peaks, duration: 2.0 });
        app.voice.state = VoiceState::Ready;
        app
    }
    let out = format!("{}/../../target/{name}.png", env!("CARGO_MANIFEST_DIR"));
    let spec = rune::AppSpec::new("Voice", (1100.0, 720.0), fixture, view);
    rune::App::new(spec).args(["--snap".to_string(), out.to_string()]).run();
    println!("wrote {out}");
}

/// Drag the wave from second `a` to second `b`.
fn drag_wave(rig: &mut Rig, a: f64, b: f64) {
    let (rect, _) = rig.rt.presented("voice-wave").expect("the wave is on screen");
    let span = rig.rt.state.voice.view.span.max(0.001);
    let x = |t: f64| rect[0] + (t / span) as f32 * rect[2];
    let y = rect[1] + rect[3] * 0.5;
    rig.rt.pointer_move(x(a), y);
    rig.rt.pointer_down(x(a), y);
    rig.rt.frame(1.0 / 60.0);
    rig.rt.pointer_move(x(b), y);
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.rt.pointer_up(x(b), y);
    rig.rt.frame(1.0 / 60.0);
}

#[test]
fn a_second_voice_action_while_busy_does_nothing() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(FakeTranscriber(heard("Joel Ellie"))));
    rig.paste_script("Joel sabah geldi.");
    // Two direct calls in one frame: the second finds the first job running.
    rig.rt.update(|s, _| {
        s.generate_voice();
        s.generate_voice();
    });
    rig.until("the render ends", |s| s.voice.timeline.is_some() && !s.voice.is_busy());
    assert_eq!(spy.seen.lock().unwrap().len(), 1, "two calls make one render");
}

#[test]
fn a_queued_retake_runs_as_a_retake() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(FakeTranscriber(heard("Joel Ellie"))));
    rig.paste_script("Joel sabah geldi.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.is_some() && !s.voice.is_busy());
    let before = spy.seen.lock().unwrap().len();

    // A Retake pressed while the engine started waits as a retake.
    rig.rt.update(|s, _| {
        s.voice.state = VoiceState::Starting(PendingAction::Retakes { regions: vec![(0, (0.0, 0.2))], count: 1, stretch: None });
    });
    let health = crate::services::engine_api::Health {
        ok: true,
        backend: "fake".into(),
        device: "none".into(),
        vram_total_gb: None,
        model_loaded: true,
        version: "test".into(),
    };
    rig.rt.update(move |s, _| s.transcribe.engine_mut().set_state_for_tests(crate::services::engine::EngineState::Ready(health)));
    rig.until("the queued retake ends", |s| {
        s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 2) && !s.voice.is_busy()
    });
    let seen = spy.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), before + 1, "one render job");
    assert_eq!(seen.last().unwrap().paragraphs, Some(vec![0]), "the queued action ran as a retake, not a generate");
}

#[test]
fn is_busy_matches_the_state_enum() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.rt.update(|s, _| s.voice.state = VoiceState::Idle);
    assert!(!rig.rt.state.voice.is_busy(), "Idle is not busy");
    rig.rt.update(|s, _| s.voice.state = VoiceState::Ready);
    assert!(!rig.rt.state.voice.is_busy(), "Ready is not busy");
    rig.rt.update(|s, _| s.voice.state = VoiceState::PickingBurst);
    assert!(!rig.rt.state.voice.is_busy(), "the burst picker is not busy");
    rig.rt.update(|s, _| s.voice.state = VoiceState::Failed("The render failed.".into()));
    assert!(!rig.rt.state.voice.is_busy(), "a failure is not busy");
    rig.rt.update(|s, _| s.voice.state = VoiceState::Starting(PendingAction::Generate));
    assert!(rig.rt.state.voice.is_busy(), "a waiting action is busy");
    rig.rt.update(|s, _| {
        s.voice.state = VoiceState::Rendering { kind: crate::voice::state::JobKind::Retakes, progress: "Retaking…".into() }
    });
    assert!(rig.rt.state.voice.is_busy(), "a render is busy");
    rig.rt.update(|s, _| s.voice.state = VoiceState::Autofixing { progress: "Fixing the bursts…".into() });
    assert!(rig.rt.state.voice.is_busy(), "the burst fix is busy");
}

#[test]
fn undo_after_a_pronunciation_edit_keeps_the_edit_undone_on_retake() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Beethoven'ın hikayesi");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.update(|s, _| s.voice.pron_accept("Beethoven", "Betovın"));
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.rt.state.voice.pronounce.len(), 1, "the edit is in the list");
    rig.tap("voice-undo");
    assert!(rig.rt.state.voice.pronounce.is_empty(), "undo clears the list");
    assert!(rig.rt.state.voice.project.as_ref().is_some_and(|p| p.terms.pronounce.is_empty()), "undo clears the project dictionary");
    let before = rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0].takes.len();
    rig.tap("voice-retake");
    rig.until("the retake lands", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() > before) && !s.voice.is_busy());
    assert!(
        rig.rt.state.voice.project.as_ref().is_some_and(|p| p.terms.pronounce.is_empty()),
        "the undone edit does not come back on the next retake"
    );
    assert!(rig.rt.state.voice.pronounce.is_empty());
}

#[test]
fn generate_writes_the_current_preset_and_render_settings() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    let presets = rig.dir().join("presets");
    let mut preset = test_preset(&presets);
    preset.name = "Yeni".into();
    preset.guidance = 3.7;
    preset.seed = 42;
    jeuvoice_core::preset::save_preset(&presets, &preset, None).unwrap();
    rig.rt.update(|s, _| {
        s.voice.refresh_presets();
        s.voice.preset_name = "Yeni".into();
    });
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.is_some());
    let dir = rig.dir().join("projects").join("Untitled");
    let saved = jeuvoice_core::project::load(&dir).expect("the project file reads");
    assert_eq!(saved.preset, "Yeni", "the preset name reaches project.json");
    assert_eq!(saved.render.guidance, 3.7, "the guidance reaches project.json");
    assert_eq!(saved.render.base_seed, 42, "the seed reaches project.json");
}

#[test]
fn a_renamed_dictionary_entry_keeps_the_edit_not_the_first_duplicate() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.rt.update(|s, _| {
        s.voice.pronounce = vec![("hala".into(), "birinci".into()), ("Beethoven".into(), "ikinci".into())];
        s.voice.pron_begin_edit(1);
        s.voice.pron_word = rune::TextEdit::new("hala");
        s.voice.pron_save_form();
    });
    assert_eq!(
        rig.rt.state.voice.pronounce,
        vec![("hala".to_string(), "ikinci".to_string())],
        "the edited entry survives and the other duplicate goes"
    );
}

#[test]
fn a_new_project_takes_the_terms_from_the_settings() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.rt.update(|s, _| {
        s.settings.terms.en = vec!["beethoven".into()];
        s.settings.terms.quote = vec!["the last of us".into()];
        let terms = s.settings.terms.clone();
        s.voice.new_project(&terms);
    });
    let project = rig.rt.state.voice.project.as_ref().expect("a new project");
    assert_eq!(project.terms.en, vec!["beethoven".to_string()], "Settings.terms.en reaches New");
    assert_eq!(project.terms.quote, vec!["the last of us".to_string()], "Settings.terms.quote reaches New");
}

#[test]
fn a_broken_project_file_opens_the_backup_and_says_so() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    let dir = rig.dir().join("projects").join("Bozuk");
    let project = jeuvoice_core::project::Project {
        version: jeuvoice_core::project::PROJECT_VERSION,
        name: "Bozuk".into(),
        script: "Bir metin.".into(),
        preset: "test".into(),
        terms: Default::default(),
        render: Default::default(),
        paragraphs: vec![],
    };
    jeuvoice_core::project::save(&project, &dir).unwrap();
    jeuvoice_core::project::save(&project, &dir).unwrap();
    std::fs::write(dir.join("project.json"), b"not json").unwrap();
    rig.rt.update(|s, _| s.voice.open_project(&dir));
    assert_eq!(rig.rt.state.voice.notice.as_deref(), Some("The project file was damaged. JeuVoice opened the backup."));
    assert_eq!(rig.rt.state.voice.project.as_ref().map(|p| p.name.as_str()), Some("Bozuk"));
}

#[test]
fn retake_use_take_and_undo() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy, Arc::new(Spanning));
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let samples_before = rig.rt.state.voice.timeline.as_ref().unwrap().audio.samples.len();
    let para0_words = rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0].words.clone();
    assert_eq!(samples_before, ((1.5 + 0.3 + 1.5) * 24_000.0) as usize, "two 1.5 s takes and a 0.3 s gap");

    // A region inside paragraph 2 (which starts at 1.8 s).
    drag_wave(&mut rig, 2.0, 2.5);
    assert!(rig.rt.state.voice.view.selection.is_some(), "the drag selects");
    rig.tap("word-2");
    assert!((rig.rt.state.voice.view.playhead - 0.5).abs() < 0.01, "tapping a word seeks to it");
    // Re-select the region: seeking cleared nothing, but the drag claims it fresh.
    drag_wave(&mut rig, 2.0, 2.5);
    rig.tap("voice-retake");
    rig.until("three takes appear", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[1].takes.len() == 4));
    assert!(rig.on_screen("take-2") && rig.on_screen("take-3") && rig.on_screen("take-4"));
    assert_eq!(rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0].takes.len(), 1);

    // Use take 2: the timeline shrinks by old span minus new span (1.5 s to 1.0 s).
    rig.tap("take-2");
    rig.tap("voice-use-take");
    rig.until("the splice applies", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[1].splices.len() == 1));
    let samples_after = rig.rt.state.voice.timeline.as_ref().unwrap().audio.samples.len();
    assert_eq!(samples_after, samples_before - 12_000, "0.5 s shorter");
    let p0 = &rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0];
    assert_eq!(p0.words, para0_words, "paragraph 1 untouched");
    assert!(p0.splices.is_empty() && p0.takes.len() == 1);

    // Undo restores the old timeline; redo changes it again.
    rig.tap("voice-undo");
    rig.until("undo restores", |s| s.voice.timeline.as_ref().is_some_and(|t| t.audio.samples.len() == samples_before));
    rig.tap("voice-redo");
    rig.until("redo changes again", |s| s.voice.timeline.as_ref().is_some_and(|t| t.audio.samples.len() == samples_after));
}

/// A reopened project has takes but no region. "Try 3 more" then retakes the whole panel
/// paragraph, and "Use this take" replaces the whole paragraph.
#[test]
fn try_more_and_use_take_work_without_a_region() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy, Arc::new(Spanning));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    // As after a reopen: no selection and no region of this session.
    rig.rt.state.voice.view.selection = None;
    rig.rt.state.voice.retake_regions.clear();
    rig.tap("voice-try-more");
    rig.until("three takes appear", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 4));
    let notice = rig.rt.state.voice.notice.clone().unwrap_or_default();
    assert!(!notice.contains("region") && !notice.contains("bölge"), "no 'drag a region' notice: {notice}");

    rig.rt.state.voice.retake_regions.clear();
    rig.tap("take-3");
    rig.tap("voice-use-take");
    rig.until("the take replaces the paragraph", |s| {
        s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].base_take == 2 && p.paragraphs[0].splices.is_empty())
    });
}

#[test]
fn fix_word_sends_a_respell() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(Spanning));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    // The panel opens on double-click (same rune gesture as the Transcribe word editor);
    // open it directly: headless frames only rebuild the tree after an action.
    rig.rt.state.voice.fix_word(1);
    rig.tap("voice-play");
    rig.tap("voice-play");
    assert!(rig.on_screen("voice-say-as"), "the say-it-as field opens");
    rig.tap("voice-say-as");
    rig.rt.update(|s, _| {
        let e = &mut s.voice.fix_word.as_mut().unwrap().field;
        (e.anchor, e.focus) = (0, e.text.len());
    });
    rig.rt.paste("w1x");
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-retake-word");
    rig.until("retakes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 4));
    let seen = spy.seen.lock().unwrap().clone();
    assert!(seen.iter().any(|r| r.respell.contains(&("w1".to_string(), "w1x".to_string()))), "the retake render carries the respell");
    assert!(rig.rt.state.voice.project.as_ref().unwrap().terms.respell.contains(&("w1".to_string(), "w1x".to_string())));
}

#[test]
fn fix_word_uses_the_script_word_not_the_heard_word() {
    // Whisper writes what it heard ("invinciblada"). That text is not in the script, so
    // a fix keyed on it changes nothing. The fix must key on the script word.
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(FakeTranscriber(heard("Dün invinciblada yeni sezon"))));
    rig.paste_script("Dün Invincible'da yeni sezon.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.state.voice.fix_word(1);
    assert_eq!(rig.rt.state.voice.fix_word.as_ref().unwrap().field.text, "Invincible'da", "the field shows the script word");
    rig.rt.update(|s, _| s.voice.fix_word.as_mut().unwrap().field = rune::TextEdit::new("invinsıbılda"));
    rig.rt.update(|s, _| {
        let (settings, store) = (s.settings.clone(), s.token_store());
        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
        voice.retake_word(engine.engine_mut(), &settings, store, false);
    });
    rig.until("retakes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 4));
    let fix = ("Invincible'da".to_string(), "invinsıbılda".to_string());
    let seen: Vec<_> = spy.seen.lock().unwrap().iter().map(|r| r.respell.clone()).collect();
    assert!(seen.iter().any(|r| r.contains(&fix)), "the retake render keys the fix on the script word: {seen:?}");
}

#[test]
fn advanced_guidance_reaches_the_next_render() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(Spanning));
    rig.paste_script("Birinci paragraf burada bitiyor.\n\nİkinci paragraf şimdi başlıyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    assert!(spy.seen.lock().unwrap().iter().all(|r| r.guidance == 2.5));
    rig.tap("voice-advanced");
    rig.tap("voice-guidance");
    rig.rt.update(|s, _| {
        let e = &mut s.voice.adv_guidance;
        (e.anchor, e.focus) = (0, e.text.len());
    });
    rig.rt.paste("3.5");
    rig.rt.frame(1.0 / 60.0);
    drag_wave(&mut rig, 0.5, 1.0);
    rig.tap("voice-retake");
    rig.until("retakes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 4));
    let seen = spy.seen.lock().unwrap().clone();
    let retakes: Vec<_> = seen.into_iter().filter(|r| r.base_seed >= 2000).collect();
    assert_eq!(retakes.len(), 3, "one job per seed");
    assert!(retakes.iter().all(|r| r.guidance == 3.5), "guidance reaches every retake");
    assert_eq!(rig.rt.state.voice.project.as_ref().unwrap().render.guidance, 3.5, "saved to the project");
}

#[test]
fn fix_stretch_uses_the_inpaint_path_and_picks_the_shortest() {
    // Call 0 is the Generate transcript; calls 1 to 4 are the inpaint takes. The word spans
    // match the app's Whisper on the fixture: 0.12 s is 0.040 s/syllable (good), 0.5 s is long.
    let ear = Arc::new(StretchEar::new(vec![
        Some(0.3),
        Some(0.5),
        Some(0.12),
        Some(0.5),
        Some(0.12),
        Some(0.5),
        Some(0.12),
        Some(0.5),
        Some(0.12),
        Some(0.5),
    ]));
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    assert!(rig.on_screen("voice-fix-stretch"), "the stretch action sits next to Retake word");
    rig.tap("voice-fix-stretch");
    rig.until("four inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));

    let jobs = inpaint_jobs(&spy);
    assert_eq!(jobs.len(), 4, "a word fix renders four seeds in place");
    assert!(jobs.iter().all(|&(_, (start, end, _, _))| start < end), "every job has a span");

    let st = rig.rt.state.voice.stretch.as_ref().expect("a stretch session");
    assert_eq!(st.scores.len(), 4);
    assert_eq!(st.word, "damara");
    let shortest = st.best().expect("a best take");
    let score = st.score(shortest).flatten().expect("the best take has a score");
    assert!(score < jeuvoice_core::transcript::STRETCH_WARN, "the short take scores {score}");
    assert!(!rig.text(&format!("take-score-{shortest}")).starts_with('⚠'), "the best take carries no warning");
    assert_eq!(rig.rt.state.voice.picked_take, Some(shortest), "the best take is picked for Use this take");

    // The list puts the shortest take first and marks a long one.
    let rows: Vec<String> = rig
        .rt
        .elements()
        .into_iter()
        .filter(|e| !e.exiting)
        .filter_map(|e| e.key)
        .filter(|k| k.starts_with("take-") && !k.starts_with("take-score-"))
        .collect();
    assert_eq!(rows.first(), Some(&format!("take-{shortest}")));
    let long = st.scores.iter().find(|(_, s)| s.is_some_and(|v| v > jeuvoice_core::transcript::STRETCH_WARN)).expect("a long take").0;
    assert!(rig.text(&format!("take-score-{long}")).starts_with('⚠'), "a take over the threshold carries the warning");

    // Three more takes join the same session and re-sort it. "+ Try 3 more" keeps the old
    // paragraph retake path, so these are whole-paragraph takes.
    rig.tap("voice-try-more");
    rig.until("three more stretch takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 8));
    let st = rig.rt.state.voice.stretch.as_ref().expect("the session grows");
    assert_eq!(st.scores.len(), 7);
    assert!(st.best().is_some());
}

#[test]
fn fix_stretch_says_when_the_word_is_missing() {
    let ear = Arc::new(StretchEar::new(vec![Some(0.3), None, None, None, None, None, None]));
    let mut rig = Rig::with_all(Arc::new(FakeEngineApi::new()), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-fix-stretch");
    rig.until("the takes land without the word", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));
    let st = rig.rt.state.voice.stretch.as_ref().expect("a stretch session");
    assert_eq!(st.best(), None, "no take has the word");
    assert_eq!(rig.rt.state.voice.picked_take, None);
    assert!(rig.on_screen("voice-stretch-missing"), "the plain message shows");
    let rows: Vec<String> = rig
        .rt
        .elements()
        .into_iter()
        .filter(|e| !e.exiting)
        .filter_map(|e| e.key)
        .filter(|k| k.starts_with("take-") && !k.starts_with("take-score-"))
        .collect();
    assert_eq!(rows.first().map(String::as_str), Some("take-1"), "the list keeps its order");
}

/// The inpaint jobs of a spy, in the order the engine saw them.
fn inpaint_jobs(spy: &Spy) -> Vec<(u64, (usize, usize, usize, bool))> {
    spy.seen.lock().unwrap().iter().filter_map(|r| r.inpaint.map(|shape| (r.base_seed, shape))).collect()
}

/// The take WAV of paragraph `para`'s base take.
fn take_path(rig: &Rig, para: usize) -> PathBuf {
    let voice = &rig.rt.state.voice;
    let project = voice.project.as_ref().expect("a project");
    let paragraph = project.paragraphs.iter().find(|p| p.index == para).expect("the paragraph");
    let take = paragraph.takes.get(paragraph.base_take).expect("a base take");
    voice.deps.projects_dir.join(&project.name).join("audio").join(&take.file)
}

/// The take WAV of the newest take of paragraph `para`.
fn last_take_path(rig: &Rig, para: usize) -> PathBuf {
    let voice = &rig.rt.state.voice;
    let project = voice.project.as_ref().expect("a project");
    let paragraph = project.paragraphs.iter().find(|p| p.index == para).expect("the paragraph");
    let take = paragraph.takes.last().expect("a take");
    voice.deps.projects_dir.join(&project.name).join("audio").join(&take.file)
}

/// The samples of a WAV file.
fn wav_samples(path: &Path) -> usize {
    let reader = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    reader.duration() as usize
}

#[test]
fn redo_word_uses_the_part_tokens_of_the_take() {
    let ear = Arc::new(StretchEar::new(vec![
        Some(0.3),
        Some(0.12),
        Some(0.5),
        Some(0.12),
        Some(0.5),
        Some(0.12),
        Some(0.5),
        Some(0.12),
        Some(0.5),
    ]));
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));

    // The take keeps its parts next to the WAV, with the part's tokens.
    let take = take_path(&rig, 0);
    let parts = crate::voice::take_parts::load(&take).expect("the take keeps its parts");
    assert_eq!(parts.parts.len(), 1, "the paragraph is one part");
    let tokens = crate::voice::take_parts::tokens_path(&take, &parts.parts[0]).expect("the part keeps tokens");
    assert!(tokens.is_file(), "{}", tokens.display());
    assert_eq!(parts.total_samples(), wav_samples(&take), "the offsets count the whole take");

    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));

    let jobs = inpaint_jobs(&spy);
    assert_eq!(jobs.len(), 4);
    let seen = spy.seen.lock().unwrap();
    let job = seen.iter().rev().find(|r| r.inpaint.is_some()).expect("an inpaint job");
    assert_eq!(job.tokens.as_ref(), Some(&tokens), "the fix starts from the part tokens, no encode");
    assert_eq!(job.text, parts.parts[0].text, "the decode sees the part text");
    drop(seen);

    // The new take keeps its own parts and tokens, so a second fix needs no encode either.
    let made = last_take_path(&rig, 0);
    let kept = crate::voice::take_parts::load(&made).expect("the new take keeps its parts");
    assert_eq!(kept.parts.len(), 1);
    let made_tokens = crate::voice::take_parts::tokens_path(&made, &kept.parts[0]).expect("the new part keeps tokens");
    assert!(made_tokens.is_file(), "{}", made_tokens.display());
    assert_eq!(kept.total_samples(), wav_samples(&made), "the new take and its manifest agree");

    // Use the take, then fix the word again: the second fix reads the new take's part tokens.
    rig.tap("voice-use-take");
    let used = take_path(&rig, 0);
    assert!(used != take, "the used take is an inpaint take: {}", used.display());
    assert!(crate::voice::take_parts::load(&used).is_some(), "the used take keeps its parts");
    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four more inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 9));
    let seen = spy.seen.lock().unwrap();
    let job = seen.iter().rev().find(|r| r.inpaint.is_some()).expect("a second inpaint job");
    let second = job.tokens.clone().expect("the second fix needs no encode");
    assert!(
        second.starts_with(crate::voice::take_parts::folder(&used)),
        "the second fix reads the used take's tokens: {}",
        second.display()
    );
}

#[test]
fn an_old_take_without_part_tokens_encodes_its_wav() {
    let ear = Arc::new(StretchEar::new(vec![Some(0.3), Some(0.12), Some(0.5), Some(0.12), Some(0.5)]));
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    // An old project has the take WAV and no part folder.
    let take = take_path(&rig, 0);
    std::fs::remove_dir_all(crate::voice::take_parts::folder(&take)).unwrap();
    assert!(crate::voice::take_parts::load(&take).is_none());

    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));

    let seen = spy.seen.lock().unwrap();
    let job = seen.iter().rev().find(|r| r.inpaint.is_some()).expect("an inpaint job");
    assert_eq!(job.tokens, None, "no part tokens: the engine encodes the take WAV");
    assert!(!job.text.is_empty(), "the whole paragraph text reaches the decode");
    drop(seen);
    // The take the fix makes still keeps its parts, so the next fix needs no encode.
    let made = last_take_path(&rig, 0);
    assert!(crate::voice::take_parts::load(&made).is_some());
}

#[test]
fn the_rebuilt_take_keeps_the_other_parts() {
    let ear = Arc::new(StretchEar::new(vec![Some(0.3), Some(0.12), Some(0.5), Some(0.12), Some(0.5)]));
    let mut rig = Rig::with_all(Arc::new(FakeEngineApi::new()), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));

    // Split the take into two parts by hand: the words of the first part and the "tutunur"
    // of the second one.
    let take = take_path(&rig, 0);
    let audio = jeuvoice_core::audio::decode(&take).expect("the take reads");
    let first = audio.samples[..12_000].to_vec(); // 0.0 to 0.5 s
    let second = audio.samples[14_400..].to_vec(); // 0.6 s to the end
    let dir = rig.dir().join("tokens");
    std::fs::create_dir_all(&dir).unwrap();
    let write_tokens = |name: &str, frames: usize| {
        let path = dir.join(name);
        let tokens = jeuvoice_omnivoice::decode::Tokens { codebooks: 8, len: frames, ids: vec![1; 8 * frames] };
        jeuvoice_omnivoice::token_file::write(&path, &tokens).unwrap();
        path
    };
    let a = write_tokens("a.tokens", 18);
    let b = write_tokens("b.tokens", 27);
    let drafts = [
        crate::voice::take_parts::NewPart {
            index: 1,
            text: "çenesiyle damara".into(),
            language: "tr".into(),
            samples: &first,
            tokens: Some(a),
        },
        crate::voice::take_parts::NewPart { index: 2, text: "tutunur.".into(), language: "tr".into(), samples: &second, tokens: Some(b) },
    ];
    let parts = crate::voice::take_parts::save_take(&take, &drafts, 0.1, 24_000).expect("the parts save");
    assert_eq!(parts.parts.len(), 2);
    let old_len = wav_samples(&take);

    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four rebuilt takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));

    let made = last_take_path(&rig, 0);
    let kept = crate::voice::take_parts::load(&made).expect("the new take keeps both parts");
    assert_eq!(kept.parts.len(), 2, "the take keeps every part");
    assert_eq!(kept.parts[1].samples, parts.parts[1].samples, "the second part is untouched");
    let new_len = wav_samples(&made);
    let delta = new_len as f64 - old_len as f64;
    assert_eq!(kept.parts[1].offset as f64, parts.parts[1].offset as f64 + delta, "the second part moves by the change");
    assert_eq!(kept.total_samples(), new_len, "the manifest follows the rebuilt take");
    assert_ne!(delta, 0.0, "the fake take has another length");

    // The word after the new part moves by the change.
    let words = &rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0].takes.last().unwrap().words;
    let moved = 0.6 + delta / 24_000.0;
    assert!(
        words.iter().any(|w| w.text == "tutunur" && (w.start - moved).abs() < 1e-6),
        "the word after the part moves to {moved}: {words:?}"
    );
}

#[test]
fn redo_word_renders_four_inpaint_takes_and_picks_the_best() {
    // Call 0 is the Generate transcript; calls 1 to 4 are the four inpaint takes.
    let ear = Arc::new(StretchEar::new(vec![Some(0.3), Some(0.5), Some(0.12), Some(0.5), Some(0.12)]));
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    assert!(rig.on_screen("voice-redo-word"), "the redo action sits next to Fix stretch");
    rig.tap("voice-redo-word");
    rig.until("four inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));

    let jobs = inpaint_jobs(&spy);
    assert_eq!(jobs.len(), 4, "four seeds, four inpaint jobs");
    assert!(jobs.iter().all(|&(_, (start, end, _, _))| start < end && start == 0), "the span holds the click");
    let span_text = "çenesiyle damara tutunur";
    let want_frames = jeuvoice_omnivoice::duration::estimate_frames_tr_consonants(span_text);
    assert!(jobs.iter().all(|&(_, (_, _, frames, _))| frames == want_frames), "the new span uses the consonant rule: {jobs:?}");
    assert!(jobs.iter().all(|&(_, (_, _, _, tail))| !tail), "a middle word needs no tail");
    assert!(jobs.windows(2).all(|w| w[0].0 != w[1].0), "each take has its own seed");

    let st = rig.rt.state.voice.stretch.as_ref().expect("a scored session");
    assert_eq!(st.word, "damara");
    assert_eq!(st.scores.len(), 4, "every inpaint take is scored");
    let best = st.best().expect("a best take");
    let score = st.score(best).flatten().expect("the best take has a score");
    assert!(score < jeuvoice_core::transcript::STRETCH_WARN, "the short take scores {score}");
    assert_eq!(rig.rt.state.voice.picked_take, Some(best), "the best take is picked");
    assert_eq!(rig.rt.state.voice.full_take, Some(0), "the takes are full paragraphs");

    // The list puts the shortest take first.
    let rows: Vec<String> = rig
        .rt
        .elements()
        .into_iter()
        .filter(|e| !e.exiting)
        .filter_map(|e| e.key)
        .filter(|k| k.starts_with("take-") && !k.starts_with("take-score-"))
        .collect();
    assert_eq!(rows.first(), Some(&format!("take-{best}")));

    // An inpaint take replaces the paragraph, with no splice.
    rig.tap("voice-use-take");
    let para = &rig.rt.state.voice.project.as_ref().unwrap().paragraphs[0];
    assert!(para.splices.is_empty(), "a full part needs no splice");
    assert_eq!(para.takes[para.base_take].id, best, "the best take becomes the paragraph's take");
}

#[test]
fn redo_word_at_the_last_word_adds_the_tail() {
    let ear = Arc::new(StretchEar::new(vec![Some(0.3), Some(0.3), Some(0.3), Some(0.3), Some(0.3)]));
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), ear);
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.update(|s, _| s.voice.fix_word(2));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));
    let jobs = inpaint_jobs(&spy);
    assert_eq!(jobs.len(), 4);
    assert!(jobs.iter().all(|&(_, (_, _, _, tail))| tail), "the last word takes the silence tail");
    let (_, (_, _, frames, _)) = jobs[0];
    assert_eq!(frames, jeuvoice_omnivoice::duration::estimate_frames_tr_consonants("çenesiyle damara tutunur"));
}

#[test]
fn fix_stretch_falls_back_to_the_paragraph_retake_with_a_reason() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(StretchEar::new(vec![Some(0.3)])));
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    // A paragraph with no take cannot be inpainted: the old path must take over.
    rig.rt.update(|s, _| s.voice.project.as_mut().unwrap().paragraphs[0].takes.clear());
    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-fix-stretch");
    rig.until("six paragraph retakes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 6));
    assert!(inpaint_jobs(&spy).is_empty(), "the fallback renders whole paragraphs");
    let jobs: Vec<_> = spy.seen.lock().unwrap().iter().filter(|r| r.inpaint.is_none() && r.base_seed >= 1000).cloned().collect();
    assert_eq!(jobs.len(), 6, "six takes, one seed each");
    let notice = rig.rt.state.voice.notice.clone().unwrap_or_default();
    assert!(!notice.is_empty(), "the app says why the word was not fixed in place");
}

#[test]
fn the_load_carries_the_adapter_strength_of_the_preset() {
    // The built-in preset (tr3) renders at 1.15, the strength the user picked by ear.
    let spy = Arc::new(LoadSpy::new());
    let mut rig = Rig::with_all(spy.clone(), Arc::new(StretchEar::new(vec![Some(0.3), Some(0.12)])));
    preset_with_scale(&rig.dir().join("presets"), "tr3", Some(DEFAULT_ADAPTER_SCALE));
    rig.rt.update(|s, _| {
        s.voice.preset_name = "tr3".into();
        s.voice.refresh_presets();
    });
    rig.paste_script("çenesiyle damara tutunur.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    assert_eq!(spy.scales(), vec![DEFAULT_ADAPTER_SCALE], "the default preset renders at its own strength");

    // "Redo word" loads the model again, and the same preset strength reaches the engine.
    rig.rt.update(|s, _| s.voice.fix_word(1));
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-redo-word");
    rig.until("four inpaint takes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 5));
    let scales = spy.scales();
    assert!(scales.len() > 1, "the inpaint path loads the model: {scales:?}");
    assert!(scales.iter().all(|&s| s == DEFAULT_ADAPTER_SCALE), "every load uses the preset strength: {scales:?}");
}

#[test]
fn a_preset_without_adapter_scale_loads_at_one() {
    let spy = Arc::new(LoadSpy::new());
    let mut rig = Rig::with_all(spy.clone(), Arc::new(FakeTranscriber(heard("Joel Ellie"))));
    preset_with_scale(&rig.dir().join("presets"), "plain", None);
    rig.rt.update(|s, _| {
        s.voice.preset_name = "plain".into();
        s.voice.refresh_presets();
    });
    rig.paste_script("Bir paragraf.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    assert_eq!(spy.scales(), vec![1.0], "no adapter_scale reads as the adapter as trained");
}

#[test]
fn the_advanced_switch_turns_the_turkish_rule_off() {
    let spy = Arc::new(Spy { inner: FakeEngineApi::new(), seen: Mutex::new(vec![]) });
    let mut rig = Rig::with_all(spy.clone(), Arc::new(Spanning));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    assert!(spy.seen.lock().unwrap().iter().all(|r| r.tr_rule), "the rule is on by default");
    rig.tap("voice-advanced");
    assert!(rig.on_screen("voice-tr-rule"), "the switch is in the Advanced panel");
    rig.tap("voice-tr-rule");
    assert!(!rig.rt.state.voice.adv_tr_rule);
    drag_wave(&mut rig, 0.5, 1.0);
    rig.tap("voice-retake");
    rig.until("retakes land", |s| s.voice.project.as_ref().is_some_and(|p| p.paragraphs[0].takes.len() == 4));
    let last = spy.seen.lock().unwrap().last().cloned().expect("a retake request");
    assert!(!last.tr_rule, "the switch reaches the render");
    assert!(!rig.rt.state.voice.project.as_ref().unwrap().render.tr_rule, "saved with the project");
}

// -- the Frost look --

#[test]
fn generate_is_the_only_main_button() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    let _ = crate::style::take_main_keys();
    rig.rt.update(|s, _| s.voice.notice = Some("redraw".into()));
    rig.rt.frame(1.0 / 60.0);
    let keys = crate::style::take_main_keys();
    assert!(!keys.is_empty(), "a frame drew the page");
    assert!(keys.iter().all(|k| k == "voice-generate"), "only Generate is a main button: {keys:?}");
}

#[test]
fn word_fix_keeps_the_blur_budget() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.state.voice.fix_word(1);
    rig.tap("voice-play");
    rig.tap("voice-play");
    assert!(rig.on_screen("voice-say-as"));
    let blurred = rig.rt.elements().iter().filter(|e| !e.exiting && e.key.as_deref().is_some_and(|k| k.starts_with("glass-"))).count();
    assert!(blurred <= 4, "{blurred} blurred panels");
    assert!(rig.on_screen("glass-voice-editor"), "the editor is a blurred glass panel");
}

#[test]
fn an_old_project_with_ses_0007_opens_with_sami() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    let presets = rig.dir().join("presets");
    jeuvoice_core::preset::save_preset(&presets, &jeuvoice_core::preset::default_preset(), None).unwrap();
    rig.rt.state.voice.refresh_presets();
    let dir = rig.dir().join("projects").join("Untitled");
    let path = dir.join("project.json");
    let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    json["preset"] = serde_json::json!("ses_0007");
    std::fs::write(&path, serde_json::to_vec(&json).unwrap()).unwrap();
    rig.rt.state.voice.open_project(&dir);
    assert_eq!(rig.rt.state.voice.preset_name, "Sami");
}

// -- the recent projects list --

/// The `[x, y, w, h]` layout target of the live element keyed `key`.
fn rect(rig: &Rig, key: &str) -> [f32; 4] {
    rig.rt
        .elements()
        .into_iter()
        .find(|e| e.key.as_deref() == Some(key) && !e.exiting)
        .unwrap_or_else(|| panic!("{key} is on screen"))
        .target
}

/// Write a project folder with `name` and set its `project.json` age.
fn seed_project(root: &Path, name: &str, age_secs: u64) -> PathBuf {
    let dir = root.join(name);
    let project = jeuvoice_core::project::Project {
        version: 1,
        name: name.into(),
        script: format!("{name} metni."),
        preset: "test".into(),
        terms: Default::default(),
        render: Default::default(),
        paragraphs: vec![],
    };
    jeuvoice_core::project::save(&project, &dir).unwrap();
    let when = std::time::SystemTime::now() - Duration::from_secs(age_secs);
    std::fs::OpenOptions::new().write(true).open(dir.join("project.json")).unwrap().set_modified(when).unwrap();
    dir
}

/// Generate a project with `name` and wait until its folder is saved.
fn generate_project(rig: &mut Rig, name: &str, script: &str) {
    let (name, script) = (name.to_string(), script.to_string());
    let field = name.clone();
    rig.rt.update(move |s, _| {
        s.voice.name_field = rune::TextEdit::new(&field);
        s.voice.script_field = rune::TextEdit::new(&script);
    });
    // The next frame applies the fields and enables Generate.
    rig.rt.frame(1.0 / 60.0);
    rig.tap("voice-generate");
    let want = format!("Saved {name}.");
    rig.until("the project is saved", move |s| s.voice.notice.as_deref() == Some(want.as_str()));
}

#[test]
fn the_recent_list_is_empty_until_a_project_is_saved() {
    let rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    assert_eq!(rig.text("voice-recent-empty"), "No projects yet.");
    assert!(
        rig.rt
            .elements()
            .iter()
            .all(|e| e.key.as_deref().is_none_or(|k| k == "voice-recent" || k == "voice-recent-empty" || !k.starts_with("voice-recent-"))),
        "no rows without a project folder"
    );
}

#[test]
fn the_recent_list_puts_the_newest_project_first() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    generate_project(&mut rig, "Birinci", "Birinci paragraf burada bitiyor.");
    // The file times of two quick saves sit close together: keep them apart.
    std::thread::sleep(Duration::from_millis(20));
    generate_project(&mut rig, "Ikinci", "İkinci paragraf şimdi başlıyor.");
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.text("voice-recent-Ikinci/name"), "Ikinci", "the newest save is first");
    assert_eq!(rig.text("voice-recent-Birinci/name"), "Birinci");
    assert_eq!(rig.text("voice-recent-Ikinci/age"), "now", "a fresh save shows a fresh age");
    assert!(!rig.rt.state.voice.recent.is_empty());
}

#[test]
fn a_recent_row_opens_that_project() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    generate_project(&mut rig, "Birinci", "Birinci paragraf burada bitiyor.");
    std::thread::sleep(Duration::from_millis(20));
    generate_project(&mut rig, "Ikinci", "İkinci paragraf şimdi başlıyor.");
    // The tab now shows the second project: tap the older row.
    rig.settle();
    rig.tap("voice-recent-Birinci");
    let project = rig.rt.state.voice.project.as_ref().expect("a project is open");
    assert_eq!(project.name, "Birinci", "the row opens its own project");
    assert!(rig.rt.state.voice.script_field.text.contains("Birinci paragraf"), "the script comes along");
    assert_eq!(rig.text("voice-project"), "Birinci");
}

#[test]
fn the_recent_list_shows_eight_rows_and_leaves_the_script_on_screen() {
    let mut rig = Rig::at_size(Arc::new(FakeEngineApi::new()), Arc::new(FakeTranscriber(heard("Joel Ellie"))), (900.0, 560.0));
    let root = rig.dir().join("projects");
    for i in 0..10 {
        // Newer first after the sort: Proje0 is the newest.
        seed_project(&root, &format!("Proje{i}"), (i + 1) * 3_600 + 60);
    }
    rig.rt.update(|s, _| s.voice.mark_recent_dirty());
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.text("voice-recent-Proje0/name"), "Proje0");
    assert_eq!(rig.text("voice-recent-Proje0/age"), "1 h", "a short relative age");
    assert!(rig.on_screen("voice-recent-Proje7"), "eight rows at most");
    assert!(!rig.on_screen("voice-recent-Proje8"), "the ninth project stays out");
    // The list sits inside the left column: the editor keeps its width.
    let (list, side) = (rect(&rig, "voice-recent"), rect(&rig, "glass-voice-takes"));
    assert!(list[0] >= side[0] && list[0] + list[2] <= side[0] + side[2] + 0.5, "the list is in the left panel: {list:?} in {side:?}");
    let viewport = rect(&rig, "voice-script-viewport");
    let play = rect(&rig, "glass-voice-play");
    assert!(viewport[0] >= 224.0 && viewport[2] >= 600.0, "the script keeps its room: {viewport:?}");
    assert!(play[1] + play[3] <= 560.0, "the play bar stays inside the window: {play:?}");
    assert!(viewport[1] + viewport[3] <= play[1] + 0.5, "the script stays above the play bar");
}

/// The fake engine, with a clean tone in place of the silent part. The detector scores the
/// tone low, so a manual burst flag has a candidate that passes the keep rule.
struct CleanInpaint {
    inner: FakeEngineApi,
}

impl CleanInpaint {
    fn new() -> Self {
        Self { inner: FakeEngineApi::new() }
    }
}

fn write_tone_part(path: &str) {
    let spec = hound::WavSpec { channels: 1, sample_rate: 24_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).expect("the candidate part");
    let n = 24_000;
    for i in 0..n {
        let v = (0.2 * (i as f32 * 220.0 * std::f32::consts::TAU / 24_000.0).sin()).clamp(-1.0, 1.0);
        w.write_sample((v * i16::MAX as f32) as i16).expect("a sample");
    }
    w.finalize().expect("the candidate part ends");
}

impl EngineApi for CleanInpaint {
    fn health(&self) -> Result<crate::services::engine_api::Health, crate::services::engine_api::EngineError> {
        self.inner.health()
    }
    fn load(&self, m: &str, a: Option<&str>, s: f32, d: &str) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.load(m, a, s, d)
    }
    fn unload(&self) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.unload()
    }
    fn render(&self, req: &RenderRequest) -> Result<JobId, crate::services::engine_api::EngineError> {
        self.inner.render(req)
    }
    fn inpaint(
        &self,
        req: &RenderRequest,
        spec: &crate::services::engine_api::InpaintSpec,
    ) -> Result<JobId, crate::services::engine_api::EngineError> {
        let job = self.inner.inpaint(req, spec)?;
        if let Ok(status) = self.inner.job(&job)
            && let Some(result) = status.render_result()
        {
            for part in result.parts {
                write_tone_part(&part.file);
            }
        }
        Ok(job)
    }
    fn job(&self, id: &JobId) -> Result<JobStatus, crate::services::engine_api::EngineError> {
        self.inner.job(id)
    }
    fn cancel(&self, id: &JobId) -> Result<(), crate::services::engine_api::EngineError> {
        self.inner.cancel(id)
    }
    fn fetch_adapter(&self, r: &str, s: Option<&str>, t: Option<&str>) -> Result<PathBuf, crate::services::engine_api::EngineError> {
        self.inner.fetch_adapter(r, s, t)
    }
}

#[test]
fn fix_all_bursts_marks_the_word_fixes_it_and_reverts_it() {
    let mut rig = Rig::with_all(Arc::new(CleanInpaint::new()), Arc::new(FakeTranscriber(heard("bir iki"))));
    rig.paste_script("bir iki");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    // The fake take is silence, which the detector scores high. Mark the word by hand so the
    // test targets the loop and not the model.
    rig.rt.update(|s, _| {
        s.voice.set_bursts_for_tests(vec![BurstFlag { index: 0, para: 0, local: 0, word: "bir".into(), prob: 0.9 }]);
    });
    rig.rt.frame(1.0 / 60.0);
    assert_eq!(rig.text("voice-autofix-all"), "Fix bursts (1)");
    assert!(rig.rt.state.voice.burst_marks().iter().any(|&(i, m)| i == 0 && m == crate::waveform::Mark::Burst));
    rig.tap("voice-autofix-all");
    rig.until("the picker shows the takes", |s| !s.voice.is_busy() && s.voice.burst_walk.is_some());
    let stats = rig.rt.state.voice.autofix_stats.clone().expect("stats");
    assert_eq!((stats.words, stats.candidates), (1, 3), "{stats:?}");
    let (n, count, pick) = rig.rt.state.voice.burst_heading().expect("a picker word");
    assert_eq!((n, count), (1, 1));
    assert_eq!(pick.candidates.len(), 3, "three scored takes");
    assert_eq!(rig.rt.state.voice.autofix_changes.len(), 0, "nothing is applied yet");
    let project = rig.rt.state.voice.project.as_ref().expect("a project");
    assert_eq!(project.paragraphs[0].takes.len(), 4, "the old take and three candidates");
    assert!(rig.on_screen("voice-burst-use"));
    rig.tap("voice-burst-use");
    rig.until("the picker moves on", |s| s.voice.burst_walk.is_none());
    assert_eq!(rig.rt.state.voice.autofix_changes.len(), 1, "one changed word");
    let log = rig.dir().join("picks").join("burst_picks.jsonl");
    let text = std::fs::read_to_string(&log).expect("the pick is logged");
    assert_eq!(text.lines().count(), 1, "one pick line");
    assert!(text.contains("\"word\":\"bir\""), "{text}");
    let project = rig.rt.state.voice.project.as_ref().expect("a project");
    assert_ne!(project.paragraphs[0].base_take, 0, "a candidate is in use");
    let change = &rig.rt.state.voice.autofix_changes[0];
    let revert = format!("voice-autofix-change-{}-{}-{}/revert", change.para, change.local, change.after_take);
    assert!(rig.on_screen(&revert), "{revert} is on screen");
    rig.rt.update(|s, _| s.voice.revert_burst(0));
    rig.rt.frame(1.0 / 60.0);
    let project = rig.rt.state.voice.project.as_ref().expect("a project");
    assert_eq!(project.paragraphs[0].base_take, 0, "revert puts the old take back");
    assert!(rig.rt.state.voice.autofix_changes.is_empty());
}

#[test]
fn autofix_renders_every_candidate_before_whisper_runs() {
    let log = Arc::new(CallLog::default());
    let engine = Arc::new(Ordered { inner: Arc::new(CleanInpaint::new()), log: log.clone() });
    let mut rig = Rig::with_all(engine, Arc::new(OrderEar { log: log.clone() }));
    rig.paste_script("bir iki");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    rig.rt.update(|s, _| {
        s.voice.set_bursts_for_tests(vec![BurstFlag { index: 0, para: 0, local: 0, word: "Joel".into(), prob: 0.9 }]);
    });
    // The view reads the burst marks: draw once so the Fix-bursts button is live.
    rig.rt.frame(1.0 / 60.0);
    log.clear();
    rig.tap("voice-autofix-all");
    rig.until("the picker shows the takes", |s| !s.voice.is_busy() && s.voice.burst_walk.is_some());
    let calls = log.calls();
    assert_eq!(calls.iter().filter(|c| **c == "inpaint").count(), 3, "{calls:?}");
    assert_eq!(calls.iter().filter(|c| **c == "transcribe").count(), 3, "{calls:?}");
    assert!(log.last("inpaint") < log.first("transcribe"), "every candidate renders before the first Whisper call: {calls:?}");
    assert!(
        log.first("unload") > log.last("inpaint") && log.first("unload") < log.first("transcribe"),
        "phase 2 frees the voice before Whisper runs: {calls:?}"
    );
}

#[test]
fn the_burst_fix_setting_is_off_by_default() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    assert!(!rig.rt.state.settings.voice_auto_fix);
    rig.rt.update(|s, _| s.set_voice_auto_fix(true));
    assert!(rig.rt.state.settings.voice_auto_fix);
    // The switch lives in the Advanced panel, so the default layout is unchanged.
    rig.paste_script("Bir paragraf.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.is_some());
    rig.tap("voice-advanced");
    assert!(rig.on_screen("voice-auto-fix"));
}

#[test]
fn the_pick_log_setting_is_on_by_default_and_shows_in_advanced() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    assert!(rig.rt.state.settings.burst_save_picks, "the pick log is on by default");
    rig.rt.update(|s, _| s.set_burst_save_picks(false));
    assert!(!rig.rt.state.settings.burst_save_picks);
    rig.paste_script("Bir paragraf.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.is_some());
    rig.tap("voice-advanced");
    assert!(rig.on_screen("voice-save-picks"));
}

// -- the bottom player bar --

/// Give the open timeline a length that the 5 s buttons can move around in.
fn stretch_timeline(rig: &mut Rig, duration: f64) {
    rig.rt.update(|s, _| {
        let t = s.voice.timeline.as_mut().expect("a timeline to stretch");
        t.duration = duration;
        t.audio.rate = 16_000;
        t.audio.samples.resize((duration * 16_000.0) as usize, 0.0);
        s.voice.view.span = duration;
    });
    rig.rt.frame(1.0 / 60.0);
}

/// A generated project with a 12.8 s timeline: long enough for a 5 s move each way.
fn rig_with_a_long_timeline() -> Rig {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    rig.paste_script("Birinci paragraf burada bitiyor.");
    rig.tap("voice-generate");
    rig.until("the timeline is ready", |s| s.voice.timeline.as_ref().is_some_and(|t| !t.words.is_empty()));
    stretch_timeline(&mut rig, 12.8);
    rig
}

fn playhead(rig: &Rig) -> f64 {
    rig.rt.state.voice.view.playhead
}

#[test]
fn the_player_bar_plays_pauses_and_resumes_where_it_stopped() {
    let mut rig = rig_with_a_long_timeline();
    assert_eq!(rig.text("voice-play"), "Play", "a fresh timeline shows Play");
    assert_eq!(rig.text("voice-time"), "0:00.0 / 0:12.8");

    rig.tap("voice-play");
    assert_eq!(rig.text("voice-play"), "Pause", "playing shows Pause");
    // No device in the tests: put the playhead where the sound would have carried it.
    rig.rt.update(|s, _| s.voice.view.playhead = 3.2);
    rig.tap("voice-play");
    assert_eq!(rig.text("voice-play"), "Resume", "paused mid-way shows Resume");
    assert_eq!(playhead(&rig), 3.2, "pausing keeps the position");

    rig.tap("voice-play");
    assert_eq!(rig.text("voice-play"), "Pause", "Resume plays again");
    assert_eq!(playhead(&rig), 3.2, "Resume continues from the paused position, not 0");
    assert_eq!(rig.text("voice-time"), "0:03.2 / 0:12.8", "the read-out follows the playhead");
}

#[test]
fn the_player_bar_moves_five_seconds_and_clamps() {
    let mut rig = rig_with_a_long_timeline();
    rig.rt.update(|s, _| s.voice.view.playhead = 6.0);

    rig.tap("voice-player-back");
    assert!((playhead(&rig) - 1.0).abs() < 1e-9, "back moves the playhead 5 s");

    rig.rt.update(|s, _| s.voice.view.playhead = 2.0);
    rig.tap("voice-player-back");
    assert_eq!(playhead(&rig), 0.0, "back clamps at the start");
    assert_eq!(rig.text("voice-play"), "Play", "at the start the bar shows Play");

    rig.tap("voice-player-forward");
    assert!((playhead(&rig) - 5.0).abs() < 1e-9, "forward moves the playhead 5 s");
    assert_eq!(rig.text("voice-play"), "Resume", "a playhead moved mid-way can resume");

    rig.rt.update(|s, _| s.voice.view.playhead = 10.0);
    rig.tap("voice-player-forward");
    assert_eq!(playhead(&rig), 12.8, "forward clamps at the end");
    assert_eq!(rig.text("voice-play"), "Play", "the end stops the sound");
    assert_eq!(rig.text("voice-time"), "0:12.8 / 0:12.8");
}

#[test]
fn a_seek_while_playing_keeps_playing() {
    let mut rig = rig_with_a_long_timeline();
    rig.tap("voice-play");
    rig.rt.update(|s, _| s.voice.view.playhead = 8.0);

    rig.tap("voice-player-back");
    assert!((playhead(&rig) - 3.0).abs() < 1e-9);
    assert_eq!(rig.text("voice-play"), "Pause", "the bar keeps playing after a seek");

    rig.tap("voice-player-forward");
    assert!((playhead(&rig) - 8.0).abs() < 1e-9);
    assert_eq!(rig.text("voice-play"), "Pause");
}

#[test]
fn stop_puts_the_playhead_back_at_the_start() {
    let mut rig = rig_with_a_long_timeline();
    rig.tap("voice-play");
    rig.rt.update(|s, _| s.voice.view.playhead = 4.0);

    rig.tap("voice-player-stop");
    assert_eq!(playhead(&rig), 0.0, "stop returns to the start");
    assert_eq!(rig.text("voice-play"), "Play");
    assert_eq!(rig.text("voice-time"), "0:00.0 / 0:12.8");
}

/// Press the pointer at `frac` of `key`'s width, as a click on a slider does.
fn click_at(rig: &mut Rig, key: &str, frac: f32) {
    let r = rect(rig, key);
    let (x, y) = (r[0] + r[2] * frac, r[1] + r[3] * 0.5);
    rig.rt.pointer_move(x, y);
    rig.rt.pointer_down(x, y);
    rig.rt.frame(1.0 / 60.0);
    rig.rt.pointer_up(x, y);
    rig.rt.frame(1.0 / 60.0);
    rig.rt.frame(1.0 / 60.0);
}

#[test]
fn the_volume_slider_sets_the_player_gain() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    assert_eq!(rig.rt.state.settings.volume, 100, "a fresh app is at full volume");
    assert!((rig.rt.state.transcribe.player().gain() - 1.0).abs() < 1e-6);

    click_at(&mut rig, "voice-volume", 0.5);
    assert_eq!(rig.rt.state.settings.volume, 50, "the middle of the slider is 50 %");
    assert!((rig.rt.state.transcribe.player().gain() - 0.25).abs() < 1e-6, "a square curve: 50 % is a quarter of the level");

    click_at(&mut rig, "voice-volume", 0.0);
    assert_eq!(rig.rt.state.settings.volume, 0, "the start of the slider mutes");
    assert!(rig.rt.state.transcribe.player().gain().abs() < 1e-6);
}

#[test]
fn the_mute_icon_brings_back_the_last_volume() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    click_at(&mut rig, "voice-volume", 0.4);
    assert_eq!(rig.rt.state.settings.volume, 40);

    rig.tap("voice-volume-mute");
    assert_eq!(rig.rt.state.settings.volume, 0, "the icon mutes");
    assert!(rig.rt.state.transcribe.player().gain().abs() < 1e-6);

    rig.tap("voice-volume-mute");
    assert_eq!(rig.rt.state.settings.volume, 40, "a second press brings 40 % back");
    assert!((rig.rt.state.transcribe.player().gain() - 0.16).abs() < 1e-6);
}

#[test]
fn the_volume_survives_a_settings_reload() {
    let mut rig = Rig::with_engine(Arc::new(FakeEngineApi::new()));
    click_at(&mut rig, "voice-volume", 0.6);
    assert_eq!(rig.rt.state.settings.volume, 60);

    let path = rig.dir().join("config").join("settings.json");
    let saved = crate::settings::Settings::load_from(&path);
    assert_eq!(saved.volume, 60, "the drag end saved the volume");

    // A fresh app on the same settings starts at the saved level.
    let deps = Deps {
        whisper: crate::services::speech::WhisperService::for_tests(Arc::new(FakeTranscriber(heard("Joel Ellie")))),
        ensure_model: None,
        cache_dir: Some(rig.dir().join("cache")),
        sound: false,
        model: None,
        settings: saved,
        settings_path: Some(path),
        token_store: Arc::new(MemStore::default()),
        setup_paths: None,
    };
    let app = App::new(deps);
    assert_eq!(app.settings.volume, 60, "the saved volume loads at start");
    assert!((app.transcribe.player().gain() - 0.36).abs() < 1e-6, "and reaches the shared player");
}
