//! One render pipeline for the Voice tab: prepare, render, build the take, transcribe, commit.
//!
//! Generate, the retakes, the word fixes and the autofix loop run the same chain. The chain is
//! here once, and the `run_*` functions are the policy: how many takes, which region, which
//! seeds, and what to do on a stop.
//!
//! The order matters on a 4 GB card: every take renders first, then all takes transcribe in one
//! pass. Whisper and the voice model do not fit on the card together.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use jeuvoice_core::audio::{self, Audio};
use jeuvoice_core::preset::Preset;
use jeuvoice_core::project::{Project, Take, TakePart};
use jeuvoice_core::transcript::Word;
use jeuvoice_omnivoice::join::join_parts;
use jeuvoice_whisper::{TranscribeOptions, Transcriber};

use crate::services::engine_api::{EngineApi, InpaintSpec, JobId, PartResult, RenderRequest, RenderResult};
use crate::services::jobs::{JobEnd, wait_job};
use crate::settings::{Settings, TokenStore};
use crate::voice::state::{read_part, resolved_adapter, write_wav_16};
use crate::voice::take_parts::{self, NewPart, TakeParts};

/// The project audio folder, relative to the project folder.
pub(crate) const TAKE_PREFIX: &str = "audio";
/// The render rate of the voice.
pub(crate) const RATE: u32 = 24_000;

/// Why a render or inpaint job did not produce a result.
pub(crate) enum Stop {
    /// The user stopped the job.
    Cancelled,
    /// The job failed. The text is the engine's own message, often empty.
    Failed(String),
}

impl Stop {
    /// The plain failure text the user sees.
    pub(crate) fn text(&self) -> String {
        match self {
            Self::Cancelled => crate::i18n::tr!("The render stopped.", "Seslendirme durdu.").into(),
            Self::Failed(why) if !why.is_empty() => {
                crate::i18n::trf!("The render failed: {why}", "Seslendirme başarısız oldu: {why}")
            }
            Self::Failed(_) => crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into(),
        }
    }
}

/// The voice model and the settings of one worker run.
pub(crate) struct TakeBuilder {
    pub api: Arc<dyn EngineApi>,
    pub transcriber: Arc<dyn Transcriber>,
    pub preset: Preset,
    pub ref_audio: Option<String>,
    pub ref_prompt: Option<String>,
    pub language: String,
    pub use_gpu: bool,
    pub projects_dir: PathBuf,
}

impl TakeBuilder {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        api: Arc<dyn EngineApi>,
        transcriber: Arc<dyn Transcriber>,
        preset: Preset,
        ref_audio: Option<String>,
        ref_prompt: Option<String>,
        language: String,
        use_gpu: bool,
        projects_dir: PathBuf,
    ) -> Self {
        Self { api, transcriber, preset, ref_audio, ref_prompt, language, use_gpu, projects_dir }
    }

    /// Release the clone encoder, resolve the adapter and load the voice model.
    ///
    /// Returns the seconds of the load. Blocking: call on a worker.
    pub(crate) fn prepare(&self, settings: &Settings, store: &dyn TokenStore, progress: &dyn Fn(&str)) -> Result<f64, String> {
        progress(crate::i18n::tr!("Preparing the voice model…", "Ses modeli hazırlanıyor…"));
        // The encoder and the main model share the card.
        crate::services::clone_prompt::release()?;
        let adapter = resolved_adapter(&self.api, &self.preset, settings, store)?;
        // The 8-bit engine calibrates once when its stats file is missing.
        #[cfg(feature = "cuda-kernels")]
        if crate::services::local_engine::will_calibrate(
            &self.preset.model.base,
            adapter.as_deref().map(std::path::Path::new),
            self.preset.adapter_strength(),
        ) {
            progress(crate::i18n::tr!("Preparing the faster engine…", "Hızlı motor hazırlanıyor…"));
        }
        progress(crate::i18n::tr!("Loading the voice model…", "Ses modeli yükleniyor…"));
        let started = Instant::now();
        let job = self
            .api
            .load(&self.preset.model.base, adapter.as_deref(), self.preset.adapter_strength(), "auto")
            .map_err(|e| e.to_string())?;
        if wait_job(&self.api, &job, Duration::from_secs(600)) != JobEnd::Done {
            return Err(crate::i18n::tr!("The voice model could not be loaded.", "Ses modeli yüklenemedi.").into());
        }
        Ok(started.elapsed().as_secs_f64())
    }

    /// The wire preset of the run: the preset, the render settings, the reference audio.
    pub(crate) fn wire(&self, project: &Project, guidance: f32) -> Result<crate::services::engine_api::Preset, String> {
        let mut wire: crate::services::engine_api::Preset =
            serde_json::from_value(jeuvoice_core::preset::to_engine_json(&self.preset, None, None)).map_err(|_| {
                crate::i18n::tr!(
                    "The preset is broken. Make it again in the preset editor.",
                    "Hazır ayar bozuk. Hazır ayar düzenleyicide yeniden oluşturun."
                )
                .to_string()
            })?;
        wire.guidance = guidance;
        wire.tr_rule = project.render.tr_rule;
        wire.ref_audio = self.ref_audio.clone();
        wire.ref_prompt = self.ref_prompt.clone();
        wire.ref_text = self.preset.ref_text.clone();
        Ok(wire)
    }

    /// The render request of one run: the whole script, or the named paragraphs.
    pub(crate) fn render_request(
        &self,
        project: &Project,
        paragraphs: Option<Vec<usize>>,
        base_seed: u64,
        guidance: f32,
    ) -> Result<RenderRequest, String> {
        let wire = self.wire(project, guidance)?;
        Ok(RenderRequest {
            script: project.script.clone(),
            paragraphs,
            preset: wire,
            terms: project.terms.clone(),
            base_seed,
            part_overrides: Default::default(),
            out_dir: self.parts_dir(project),
        })
    }

    /// The engine's part folder: `audio/.parts` of the project.
    pub(crate) fn parts_dir(&self, project: &Project) -> PathBuf {
        self.audio_dir(project).join(".parts")
    }

    /// The project audio folder.
    pub(crate) fn audio_dir(&self, project: &Project) -> PathBuf {
        self.projects_dir.join(&project.name).join(TAKE_PREFIX)
    }

    /// Create the project folders and answer the audio folder.
    pub(crate) fn make_audio_dir(&self, project: &Project) -> Result<PathBuf, String> {
        let dir = self.audio_dir(project);
        std::fs::create_dir_all(&dir)
            .map_err(|_| crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").to_string())?;
        Ok(dir)
    }

    /// Run one render job and wait for its result.
    pub(crate) fn render(&self, req: &RenderRequest, on_job: &dyn Fn(&JobId), _progress: &dyn Fn(&str)) -> Result<RenderResult, Stop> {
        let job = self.api.render(req).map_err(|e| Stop::Failed(e.to_string()))?;
        self.wait_result(&job, on_job)
    }

    /// Run one inpaint job and wait for its result.
    pub(crate) fn inpaint(&self, req: &RenderRequest, spec: &InpaintSpec, on_job: &dyn Fn(&JobId)) -> Result<RenderResult, Stop> {
        let job = self.api.inpaint(req, spec).map_err(|e| Stop::Failed(e.to_string()))?;
        self.wait_result(&job, on_job)
    }

    fn wait_result(&self, job: &JobId, on_job: &dyn Fn(&JobId)) -> Result<RenderResult, Stop> {
        on_job(job);
        match wait_job(&self.api, job, Duration::from_secs(1800)) {
            JobEnd::Done => {}
            JobEnd::Cancelled => return Err(Stop::Cancelled),
            JobEnd::Failed => {
                let why = self.api.job(job).ok().and_then(|s| s.error).unwrap_or_default();
                return Err(Stop::Failed(why));
            }
        }
        let result = self.api.job(job).ok().and_then(|s| s.render_result()).ok_or_else(|| {
            Stop::Failed(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into())
        })?;
        Ok(result)
    }

    /// Join the parts, write the take WAV and save its parts next to it.
    pub(crate) fn build(
        &self,
        audio_dir: &Path,
        para: usize,
        take_id: u32,
        parts: &[NewPart<'_>],
        pause: f64,
    ) -> Result<BuiltTake, String> {
        let items: Vec<(usize, Vec<f32>)> = parts.iter().map(|p| (0, p.samples.to_vec())).collect();
        let samples = join_parts(&items, pause as f32, pause as f32, RATE);
        let file = format!("p{para:02}_t{take_id}.wav");
        let path = audio_dir.join(&file);
        write_wav_16(&path, &Audio { samples: samples.clone(), rate: RATE })
            .map_err(|_| crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").to_string())?;
        let manifest = take_parts::save_take(&path, parts, pause, RATE)
            .map_err(|_| crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").to_string())?;
        Ok(BuiltTake { path, file, manifest, samples })
    }

    /// Transcribe every rendered take in one pass, so Whisper takes the card once for all.
    pub(crate) fn transcribe_all(&self, sources: Vec<Source>, progress: &dyn Fn(&str)) -> Result<Vec<(usize, Take)>, String> {
        let opts = TranscribeOptions { language: self.language.clone(), use_gpu: self.use_gpu };
        let mut done = Vec::with_capacity(sources.len());
        for source in sources {
            match source {
                Source::Take { para, mut take, path } => {
                    let id = take.id;
                    progress(&crate::i18n::trf!("Checking take {id}…", "Çekim {id} kontrol ediliyor…"));
                    let data = audio::decode(&path).map(|a| audio::to_whisper(&a)).map_err(|e| crate::core_text::audio_error(&e))?;
                    take.words = self.transcriber.transcribe(&data, &opts, &mut |_| {}).map_err(|e| e.to_string())?.words;
                    done.push((para, take));
                }
                Source::Part { para, mut take, wave, start, end, delta, old_words } => {
                    let id = take.id;
                    progress(&crate::i18n::trf!("Checking take {id}…", "Çekim {id} kontrol ediliyor…"));
                    let data = audio::to_whisper(&Audio { samples: wave, rate: RATE });
                    let words = self.transcriber.transcribe(&data, &opts, &mut |_| {}).map_err(|e| e.to_string())?.words;
                    let shifted: Vec<Word> =
                        words.iter().map(|w| Word { start: w.start + start, end: w.end + start, ..w.clone() }).collect();
                    take.words = take_parts::merge_words(&old_words, start, end, delta, &shifted);
                    done.push((para, take));
                }
            }
        }
        Ok(done)
    }

    /// Save the project and drop the engine's part folder.
    pub(crate) fn finish(&self, project: &Project) -> Result<(), String> {
        let dir = self.projects_dir.join(&project.name);
        jeuvoice_core::project::save(project, &dir)
            .map_err(|_| crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").to_string())?;
        let _ = std::fs::remove_dir_all(dir.join(TAKE_PREFIX).join(".parts"));
        Ok(())
    }

    /// Add the takes to their paragraphs and make them the paragraph take.
    pub(crate) fn activate(project: &mut Project, takes: Vec<(usize, Take)>) {
        for (para, take) in takes {
            if let Some(p) = project.paragraphs.iter_mut().find(|p| p.index == para) {
                let words = take.words.clone();
                p.takes.push(take);
                p.base_take = p.takes.len() - 1;
                p.words = words;
            }
        }
    }

    /// Add the takes to their paragraphs without changing the paragraph take.
    pub(crate) fn add(project: &mut Project, takes: &[(usize, Take)]) {
        for (para, take) in takes {
            if let Some(p) = project.paragraphs.iter_mut().find(|p| p.index == *para) {
                p.takes.push(take.clone());
            }
        }
    }
}

/// One take the builder wrote.
pub(crate) struct BuiltTake {
    pub path: PathBuf,
    pub file: String,
    pub manifest: TakeParts,
    /// The joined audio at 24 kHz.
    pub samples: Vec<f32>,
}

/// One rendered take that still needs its words.
pub(crate) enum Source {
    /// Take `para`'s joined WAV at `path`.
    Take { para: usize, take: Take, path: PathBuf },
    /// Take `para`'s rebuilt part: Whisper hears the part, then the old words are merged.
    Part { para: usize, take: Take, wave: Vec<f32>, start: f64, end: f64, delta: f64, old_words: Vec<Word> },
}

/// The take parts of one engine render, as the project stores them.
pub(crate) fn take_parts_of(parts: &[&PartResult]) -> Vec<TakePart> {
    parts
        .iter()
        .map(|pt| TakePart {
            index: pt.index,
            file: pt.file.clone(),
            language: pt.language.clone(),
            text: pt.text.clone(),
            audio_s: pt.audio_s,
        })
        .collect()
}

/// The take parts of a saved take, pointing at the token files the fix needs.
pub(crate) fn saved_parts_of(path: &Path, manifest: &TakeParts) -> Vec<TakePart> {
    manifest
        .parts
        .iter()
        .map(|span| TakePart {
            index: span.index,
            file: take_parts::tokens_path(path, span).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
            language: span.language.clone(),
            text: span.text.clone(),
            audio_s: span.samples as f32 / RATE as f32,
        })
        .collect()
}

/// Read a part WAV the engine wrote.
pub(crate) fn part_wave(part: &PartResult) -> Option<Vec<f32>> {
    read_part(&part.file)
}

/// The next free take id of a project.
pub(crate) fn next_take_id(project: &Project) -> u32 {
    project.paragraphs.iter().flat_map(|p| p.takes.iter().map(|t| t.id)).max().unwrap_or(0) + 1
}
