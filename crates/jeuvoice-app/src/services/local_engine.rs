//! The Rust voice engine behind [`EngineApi`]: one worker thread owns the model.
//!
//! `service::Voice` holds a `Blas`, which is not `Send`, so the app cannot keep it in a field
//! of a type that `EngineApi` shares between threads. One worker thread owns the voice instead,
//! and the app talks to it with commands: load, render, unload, stop. The job table, the
//! progress and the cancel flag are shared with the engine, so `job` and `cancel` answer at
//! once without a round trip.
//!
//! The render writes `part_<index>.wav` into the job folder, as the Python engine does. The
//! take and retake flows read the same names, so their seams stay.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

use crate::services::engine_api::{
    EngineApi, EngineError, Health, InpaintSpec, JobId, JobState, JobStatus, PartResult, RenderRequest, RenderResult,
};
use jeuvoice_core::train_prep::{FetchError, HttpHub, Hub, fetch_adapter_with};
use jeuvoice_omnivoice::decode::{Mode, Params, Tokens};
use jeuvoice_omnivoice::duration::TrLength;
use jeuvoice_omnivoice::parts::{Part, plan_parts_pron, seed_for};
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::token_file;

use crate::services::card::{self, CardFamily, CardOwner, Family};

/// The sample rate of a rendered part.
const RATE: u32 = 24_000;

/// How long `unload` and a synchronous load wait before they give up.
const REPLY_LIMIT: std::time::Duration = std::time::Duration::from_secs(120);

/// The position sampling temperature of the engine (`OmniVoiceGenerationConfig`). The engine
/// samples the positions with Gumbel noise at every render, also when the variety is 0.
pub const POSITION_TEMPERATURE: f32 = 5.0;

/// The decode settings of one part, as the engine builds them.
///
/// The engine's config has `position_temperature = 5.0` and `class_temperature = 0.0`, so a
/// default render always takes the product mode: the position order moves with the seed and the
/// token is the likeliest one. `variety` is the app's `class_temperature`; 0 stays greedy.
pub fn part_params(steps: u32, guidance: f32, variety: f32, seed: u64) -> Params {
    Params {
        mode: Mode::Product,
        guidance,
        num_step: steps as usize,
        position_temperature: POSITION_TEMPERATURE,
        class_temperature: variety.max(0.0),
        seed,
        ..Params::default()
    }
}

/// One part as the worker hands it to the voice.
#[derive(Clone, Debug, PartialEq)]
pub struct PartJob {
    pub index: usize,
    pub text: String,
    pub language: String,
    /// The style instruction of the preset. It changes the style ids of the layout.
    pub instruct: Option<String>,
    /// The decode settings: the seed, the guidance, the step count and the two temperatures.
    pub params: Params,
    pub speed: f32,
    /// The preset's pitch shift in semitones. 0 leaves the wave untouched.
    pub pitch: f32,
    /// The Turkish length rule and its rate. Every other language ignores it.
    pub tr: TrLength,
}

/// Why a part stopped.
#[derive(Debug, PartialEq, Eq)]
pub enum RenderStop {
    /// The user asked for a stop. The parts finished before it stay on disk.
    Cancelled,
    /// The part failed, in plain words.
    Failed(String),
}

/// One inpaint of a take, as the worker hands it to the voice.
pub struct InpaintJob {
    pub text: String,
    pub language: String,
    pub instruct: Option<String>,
    pub params: Params,
    /// The preset's pitch shift in semitones. 0 leaves the wave untouched.
    pub pitch: f32,
    /// The audio tokens of the take.
    pub known: Tokens,
    /// The frames of the take to render again.
    pub span: std::ops::Range<usize>,
    /// The new length of the span.
    pub new_frames: usize,
    /// Add the silence tail at the end of the take, and cut its samples.
    pub tail: bool,
    /// The frames of the part the decode reads. `None` reads the whole part.
    pub window: Option<std::ops::Range<usize>>,
    /// The part wave the windowed result is spliced into.
    pub part_samples: Vec<f32>,
}

/// One loaded voice, as the worker sees it. `service::Voice` is the real one, and a test uses
/// a fake.
pub trait LocalVoice {
    /// Load the main model and, when given, an adapter.
    fn load(&mut self, model: &str, adapter: Option<&Path>, adapter_scale: f32) -> Result<(), String>;
    /// Build the clone prompt from a reference clip, when the preset has no prompt file.
    fn prompt_from_clip(&mut self, clip: &Path, text: &str) -> Result<ClonePrompt, String>;
    /// Render one short text once and throw it away. The default does nothing, so a fake and a
    /// developer tool can skip the cost.
    fn warm_up(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// Render one part. `progress` gets `(step, steps)`, and `cancel` stops it after a step.
    fn render(
        &mut self,
        part: &PartJob,
        prompt: Option<&ClonePrompt>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, RenderStop>;
    /// Render one part and keep its audio tokens. The default leaves the tokens out, so a part
    /// of a fake voice has no token file.
    #[allow(clippy::type_complexity)]
    fn render_with_tokens(
        &mut self,
        part: &PartJob,
        prompt: Option<&ClonePrompt>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<(Vec<f32>, Option<Tokens>), RenderStop> {
        self.render(part, prompt, progress, cancel).map(|wave| (wave, None))
    }
    /// Encode a take WAV to audio tokens, for an inpaint that has no token file. The audio
    /// encoder needs the card alone, so the worker unloads the model first. The default says
    /// that this voice cannot encode a take.
    fn encode_take(&mut self, _take: &Path) -> Result<Tokens, String> {
        Err(crate::i18n::tr!(
            "This engine cannot read the audio of a take to fix one word.",
            "Bu motor tek sözcüğü düzeltmek için çekimin sesini okuyamaz."
        )
        .into())
    }
    /// Render one span of a take again and keep every other token.
    #[allow(clippy::type_complexity)]
    fn inpaint(
        &mut self,
        _job: &InpaintJob,
        _prompt: Option<&ClonePrompt>,
        _progress: &mut dyn FnMut(usize, usize),
        _cancel: &AtomicBool,
    ) -> Result<(Vec<f32>, Option<Tokens>), RenderStop> {
        Err(RenderStop::Failed(crate::i18n::tr!("This engine cannot redo one word.", "Bu motor tek sözcüğü yeniden üretemez.").into()))
    }
    /// Free the video memory.
    fn unload(&mut self);
    /// Free the video memory but keep the prepared weights in host RAM, so a later load is a
    /// host-to-device copy. The default frees everything.
    fn release_card(&mut self) {
        self.unload();
    }
}

/// What the worker works on.
enum Command {
    Load { model: String, adapter: Option<PathBuf>, adapter_scale: f32, job: JobId },
    Render { req: Box<RenderRequest>, job: JobId, cancel: Arc<AtomicBool> },
    Inpaint { req: Box<RenderRequest>, spec: Box<InpaintSpec>, job: JobId, cancel: Arc<AtomicBool> },
    Unload { reply: mpsc::Sender<()>, keep_host: bool },
    Stop,
}

/// The state the engine and the worker share.
#[derive(Default)]
struct Table {
    jobs: HashMap<JobId, JobStatus>,
    cancel: HashMap<JobId, Arc<AtomicBool>>,
    next: u64,
    loaded: bool,
}

/// The most jobs one table keeps. The app stays open all day, so finished rows must not pile up.
const JOB_CAP: usize = 100;

impl Table {
    fn add(&mut self, state: JobState) -> (JobId, Arc<AtomicBool>) {
        self.prune();
        self.next += 1;
        let id = format!("local-{}", self.next);
        let flag = Arc::new(AtomicBool::new(false));
        self.jobs.insert(id.clone(), JobStatus { state, progress: 0.0, message: String::new(), result: None, error: None });
        self.cancel.insert(id.clone(), flag.clone());
        (id, flag)
    }

    fn update(&mut self, id: &JobId, f: impl FnOnce(&mut JobStatus)) {
        if let Some(status) = self.jobs.get_mut(id) {
            f(status);
        }
    }

    /// Drop a finished row above the cap. A running job is never dropped.
    fn prune(&mut self) {
        while self.jobs.len() >= JOB_CAP {
            let Some(oldest) = self
                .jobs
                .iter()
                .find(|(_, s)| matches!(s.state, JobState::Done | JobState::Failed | JobState::Cancelled))
                .map(|(id, _)| id.clone())
            else {
                break;
            };
            self.jobs.remove(&oldest);
            self.cancel.remove(&oldest);
        }
    }
}

/// Change one job's status from either side of the worker.
fn update(table: &Mutex<Table>, id: &JobId, f: impl FnOnce(&mut JobStatus)) {
    table.lock().unwrap_or_else(|e| e.into_inner()).update(id, f);
}

/// The adapter download the local engine uses. A test swaps in a fake hub.
pub trait AdapterDownloads: Send + Sync {
    /// Download `repo` and answer the folder that holds `adapter_config.json`.
    fn fetch(&self, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, FetchError>;
}

/// The real download: over HTTPS, into the app data folder.
pub struct Downloads {
    /// The app data folder. The adapter lands in its `models` folder.
    data_dir: PathBuf,
    hub: Box<dyn Hub + Send + Sync>,
}

impl Downloads {
    /// The HTTPS download into `data_dir`.
    pub fn http(data_dir: PathBuf) -> Self {
        Self { data_dir, hub: Box::new(HttpHub::default()) }
    }

    /// The same layout with another hub, for tests and developer tools.
    #[cfg(test)]
    pub fn with_hub(data_dir: PathBuf, hub: Box<dyn Hub + Send + Sync>) -> Self {
        Self { data_dir, hub }
    }
}

impl AdapterDownloads for Downloads {
    fn fetch(&self, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, FetchError> {
        fetch_adapter_with(self.hub.as_ref(), &self.data_dir, repo, subfolder, token)
    }
}

/// The app data folder, as `runtime_paths` finds it: `JEUVOICE_DATA_DIR`, then the
/// `ProjectDirs` folder.
pub fn app_data_dir() -> PathBuf {
    if let Some(dir) = std::env::var("JEUVOICE_DATA_DIR").ok().map(PathBuf::from).filter(|d| !d.as_os_str().is_empty()) {
        return dir;
    }
    directories::ProjectDirs::from("com", "Jeu", "JeuVoice").map(|d| d.data_dir().to_path_buf()).unwrap_or_else(std::env::temp_dir)
}

/// The Rust voice engine: the app sees [`EngineApi`], the model lives on one worker thread.
/// The "Faster engine (8-bit)" switch of the settings, read at the next engine load.
static FAST_ENGINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Set the 8-bit engine on or off. The next load reads it; a running engine keeps its format.
pub fn set_fast_engine(on: bool) {
    FAST_ENGINE.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// True when the next load runs the SmoothQuant calibration first: the 8-bit engine is on and
/// the stats file of this model and adapter is missing.
pub fn will_calibrate(base: &str, adapter: Option<&Path>, adapter_scale: f32) -> bool {
    if weight_format() != jeuvoice_omnivoice::weights::WeightFormat::W8A8 {
        return false;
    }
    use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
    let given = Path::new(base);
    let dir = if given.join("model.safetensors").is_file() {
        given.to_path_buf()
    } else {
        match model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()) {
            Ok(dir) => dir,
            Err(_) => return false,
        }
    };
    let cache = app_data_dir().join("weights-cache");
    match jeuvoice_omnivoice::weights::SmoothStats::path(&cache, &dir, adapter, adapter_scale) {
        Ok(path) => !path.is_file(),
        Err(_) => false,
    }
}

/// The weight format of the next load: the dev override first, then the settings switch.
fn weight_format() -> jeuvoice_omnivoice::weights::WeightFormat {
    if let Some(tag) = std::env::var("JEUVOICE_WEIGHTS").ok()
        && let Some(format) = jeuvoice_omnivoice::weights::WeightFormat::from_tag(&tag)
    {
        return format;
    }
    if FAST_ENGINE.load(std::sync::atomic::Ordering::Relaxed) {
        jeuvoice_omnivoice::weights::WeightFormat::W8A8
    } else {
        jeuvoice_omnivoice::weights::WeightFormat::F16
    }
}

pub struct LocalEngine {
    table: Arc<Mutex<Table>>,
    tx: mpsc::Sender<Command>,
    // The handle detaches the worker on drop; the flags are shared with the worker. The GPU
    // build reads them through other owners, so the fields only keep the objects alive.
    #[allow(dead_code)]
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// True while the worker holds the model on the card.
    #[allow(dead_code)]
    holds: Arc<AtomicBool>,
    /// The adapter download. A test passes a fake hub.
    downloads: Arc<dyn AdapterDownloads>,
    /// True while a load renders one short text after the model load.
    #[allow(dead_code)]
    warm_up: Arc<AtomicBool>,
    /// False once the worker thread ended, so `health` does not report a dead engine as ready.
    alive: Arc<AtomicBool>,
}

impl LocalEngine {
    /// Start the worker. `make_voice` runs on the worker thread, because the voice is not
    /// `Send`: the real factory opens the card there and a test hands over a fake.
    pub fn start(make_voice: impl FnOnce() -> Result<Box<dyn LocalVoice>, String> + Send + 'static) -> Self {
        Self::start_with_downloads(make_voice, Arc::new(Downloads::http(app_data_dir())))
    }

    /// Start the worker with the given adapter download. A test passes a fake hub.
    pub fn start_with_downloads(
        make_voice: impl FnOnce() -> Result<Box<dyn LocalVoice>, String> + Send + 'static,
        downloads: Arc<dyn AdapterDownloads>,
    ) -> Self {
        Self::start_with_card(make_voice, downloads, card::owner().clone())
    }

    /// Start the worker under the given card owner. A test passes its own owner, so a test that
    /// frees the card does not touch the engines of other tests.
    pub fn start_with_card(
        make_voice: impl FnOnce() -> Result<Box<dyn LocalVoice>, String> + Send + 'static,
        downloads: Arc<dyn AdapterDownloads>,
        card: Arc<CardOwner>,
    ) -> Self {
        let table = Arc::new(Mutex::new(Table::default()));
        let (tx, rx) = mpsc::channel();
        let shared = table.clone();
        let holds = Arc::new(AtomicBool::new(false));
        let warm_up = Arc::new(AtomicBool::new(true));
        let worker_warm_up = warm_up.clone();
        let busy = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(AtomicBool::new(true));
        let worker = Worker { holds: holds.clone(), busy: busy.clone(), card: card.clone(), alive: alive.clone() };
        let thread = std::thread::Builder::new()
            .name("jeuvoice-local-engine".into())
            .spawn(move || {
                let voice = match make_voice() {
                    Ok(v) => Some(v),
                    Err(e) => {
                        log::error!("the Rust voice engine did not start: {e}");
                        None
                    }
                };
                worker_loop(voice, rx, shared, worker, worker_warm_up);
            })
            .expect("the voice worker starts");
        let engine = Self { table, tx, worker: Mutex::new(Some(thread)), holds: holds.clone(), downloads, warm_up, alive };
        // The encoder unloads the voice before it loads, so the two never share a 4 GB card.
        card.register(Arc::new(VoiceCard { holds, busy, tx: engine.tx.clone() }));
        engine
    }

    /// Turn the load warm-up on or off. On is the default. A test turns it off to prove that
    /// it is optional; the first part then pays the kernel load itself.
    #[cfg(test)]
    pub fn set_warm_up(&self, on: bool) {
        self.warm_up.store(on, Ordering::SeqCst);
    }

    /// The card total for `health`, read once from `nvidia-smi`.
    fn card_total_gb() -> Option<f64> {
        static TOTAL: std::sync::OnceLock<Option<f64>> = std::sync::OnceLock::new();
        *TOTAL.get_or_init(|| match crate::services::gpu::probe(&crate::setup::state::OsRunner) {
            crate::services::gpu::GpuProbe::Nvidia { vram_gb, .. } => Some(vram_gb),
            _ => None,
        })
    }

    /// Load and wait for the answer. The switch in `EngineService` uses this to find out
    /// whether the Rust path works before the app hands it a render.
    #[cfg(test)]
    pub fn load_now(&self, model: &str, adapter: Option<&Path>, adapter_scale: f32) -> Result<(), EngineError> {
        let job = self.queue_load(model, adapter, adapter_scale)?;
        let started = std::time::Instant::now();
        loop {
            let status = self.job(&job)?;
            match status.state {
                JobState::Done => return Ok(()),
                JobState::Failed | JobState::Cancelled => {
                    return Err(EngineError::Failed(status.error.unwrap_or_else(|| "The voice model did not load.".into())));
                }
                _ => {}
            }
            if started.elapsed() > REPLY_LIMIT {
                return Err(EngineError::Failed("The voice model did not load in time. Try again.".into()));
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    }

    fn queue_load(&self, model: &str, adapter: Option<&Path>, adapter_scale: f32) -> Result<JobId, EngineError> {
        let (job, _) = self.table.lock().unwrap_or_else(|e| e.into_inner()).add(JobState::Waiting);
        self.send(Command::Load { model: model.to_string(), adapter: adapter.map(Path::to_path_buf), adapter_scale, job: job.clone() })?;
        Ok(job)
    }

    fn send(&self, command: Command) -> Result<(), EngineError> {
        self.tx.send(command).map_err(|_| EngineError::Stopped)
    }
}

impl EngineApi for LocalEngine {
    fn health(&self) -> Result<Health, EngineError> {
        if !self.alive.load(Ordering::SeqCst) {
            return Err(EngineError::Stopped);
        }
        Ok(Health {
            ok: true,
            backend: "omnivoice (Rust)".into(),
            device: "cuda".into(),
            vram_total_gb: LocalEngine::card_total_gb(),
            model_loaded: self.table.lock().unwrap_or_else(|e| e.into_inner()).loaded,
            version: env!("CARGO_PKG_VERSION").into(),
        })
    }

    fn load(&self, model: &str, adapter_dir: Option<&str>, adapter_scale: f32, _device: &str) -> Result<JobId, EngineError> {
        let adapter = adapter_dir.map(Path::new);
        self.queue_load(model, adapter, adapter_scale)
    }

    fn unload(&self) -> Result<(), EngineError> {
        let (reply, answer) = mpsc::channel();
        self.send(Command::Unload { reply, keep_host: false })?;
        answer.recv_timeout(REPLY_LIMIT).map_err(|_| EngineError::Failed("The voice model did not unload. Try again.".into()))
    }

    fn release_card(&self) -> Result<(), EngineError> {
        let (reply, answer) = mpsc::channel();
        // The GPU copy goes; the host copy stays for the next render.
        self.send(Command::Unload { reply, keep_host: true })?;
        answer.recv_timeout(REPLY_LIMIT).map_err(|_| EngineError::Failed("The voice model did not unload. Try again.".into()))
    }

    fn render(&self, req: &RenderRequest) -> Result<JobId, EngineError> {
        let (job, flag) = self.table.lock().unwrap_or_else(|e| e.into_inner()).add(JobState::Waiting);
        self.send(Command::Render { req: Box::new(req.clone()), job: job.clone(), cancel: flag })?;
        Ok(job)
    }

    fn inpaint(&self, req: &RenderRequest, spec: &InpaintSpec) -> Result<JobId, EngineError> {
        let (job, flag) = self.table.lock().unwrap_or_else(|e| e.into_inner()).add(JobState::Waiting);
        self.send(Command::Inpaint { req: Box::new(req.clone()), spec: Box::new(spec.clone()), job: job.clone(), cancel: flag })?;
        Ok(job)
    }

    fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
        self.table.lock().unwrap_or_else(|e| e.into_inner()).jobs.get(id).cloned().ok_or_else(|| EngineError::Failed("No such job.".into()))
    }

    fn cancel(&self, id: &JobId) -> Result<(), EngineError> {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        let Some(flag) = table.cancel.get(id).cloned() else {
            return Err(EngineError::Failed("No such job.".into()));
        };
        flag.store(true, Ordering::SeqCst);
        // A job that did not start yet stops here, so the worker never renders it.
        if table.jobs.get(id).is_some_and(|s| s.state == JobState::Waiting) {
            table.update(id, |s| {
                s.state = JobState::Cancelled;
                s.message = crate::i18n::tr!("Stopped.", "Durduruldu.").into();
            });
        }
        Ok(())
    }

    fn fetch_adapter(&self, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, EngineError> {
        self.downloads.fetch(repo, subfolder, token).map_err(|e| EngineError::Failed(e.to_string()))
    }
}

impl Drop for LocalEngine {
    fn drop(&mut self) {
        // The worker exits when the render in hand finishes and the channel closes.
        self.tx.send(Command::Stop).ok();
    }
}

/// What the worker shares with its card family.
struct Worker {
    /// True while the worker holds the model on the card.
    holds: Arc<AtomicBool>,
    /// True while a render job runs. The worker reads no command then.
    busy: Arc<AtomicBool>,
    card: Arc<CardOwner>,
    /// False when this thread ends, so `health` sees a dead engine.
    alive: Arc<AtomicBool>,
}

fn worker_loop(
    voice: Option<Box<dyn LocalVoice>>,
    rx: mpsc::Receiver<Command>,
    table: Arc<Mutex<Table>>,
    worker: Worker,
    warm_up: Arc<AtomicBool>,
) {
    let Worker { holds, busy, card, alive } = worker;
    let mut voice = voice;
    // What the card holds now: the app calls `load` before every render. The adapter strength is
    // part of the key: another preset strength must merge the adapter again.
    let mut loaded_with: Option<(String, Option<PathBuf>, f32)> = None;
    while let Ok(command) = rx.recv() {
        match command {
            Command::Stop => break,
            Command::Load { model, adapter, adapter_scale, job } => {
                let same = loaded_with.as_ref().is_some_and(|(m, a, s)| m == &model && a == &adapter && *s == adapter_scale);
                // Whisper may share the card now; only the encoder takes it away.
                let other_family = card.holds(Family::Encoder);
                if same && holds.load(Ordering::SeqCst) && !other_family {
                    // The same model, adapter and strength are on the card: nothing to do.
                    update(&table, &job, |s| {
                        s.state = JobState::Done;
                        s.progress = 1.0;
                        s.message = String::new();
                        s.result = Some(serde_json::json!({"model": model, "device": "cuda"}));
                    });
                    continue;
                }
                let started = std::time::Instant::now();
                // The 8-bit engine calibrates once when its stats file is missing; the job
                // message says so while the f16 model runs the calibration sentences.
                let preparing = will_calibrate(&model, adapter.as_deref(), adapter_scale);
                update(&table, &job, |s| {
                    s.state = JobState::Running;
                    s.message = if preparing {
                        crate::i18n::tr!("Preparing the faster engine…", "Hızlı motor hazırlanıyor…").into()
                    } else {
                        crate::i18n::tr!("Loading the voice model…", "Ses modeli yükleniyor…").into()
                    };
                });
                // One model family on the card: Whisper and the encoder go first. A running
                // transcription finishes first; the job says why it waits.
                let loaded = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut on_wait = |family: Family| {
                        if family == Family::Whisper {
                            update(&table, &job, |s| {
                                s.state = JobState::Running;
                                s.message =
                                    crate::i18n::tr!("Waiting for the transcription to finish…", "Yazıya çevirmenin bitmesi bekleniyor…")
                                        .into();
                            });
                        }
                    };
                    card.acquire_waiting(Family::Voice, &mut on_wait)
                        .map_err(|e| e.to_string())
                        .and_then(|()| {
                            voice.as_mut().ok_or_else(|| "The Rust voice engine did not start.".to_string())?.load(
                                &model,
                                adapter.as_deref(),
                                adapter_scale,
                            )
                        })
                        .and_then(|()| {
                            if warm_up.load(Ordering::SeqCst) {
                                let started = std::time::Instant::now();
                                let result = voice.as_mut().ok_or_else(|| "The Rust voice engine did not start.".to_string())?.warm_up();
                                log::info!("the voice warms up in {:.1} s", started.elapsed().as_secs_f64());
                                result
                            } else {
                                Ok(())
                            }
                        })
                }));
                let loaded = match loaded {
                    Ok(loaded) => loaded,
                    Err(_) => {
                        panic_cleanup(&table, &job, &card, &holds, &mut voice);
                        loaded_with = None;
                        continue;
                    }
                };
                match loaded {
                    Ok(()) => {
                        holds.store(true, Ordering::SeqCst);
                        loaded_with = Some((model.clone(), adapter.clone(), adapter_scale));
                        table.lock().unwrap_or_else(|e| e.into_inner()).loaded = true;
                        update(&table, &job, |s| {
                            s.state = JobState::Done;
                            s.progress = 1.0;
                            s.message = String::new();
                            s.result = Some(serde_json::json!({"model": model, "device": "cuda"}));
                        });
                        log::info!("the voice model loads in {:.1} s", started.elapsed().as_secs_f64());
                    }
                    Err(e) => {
                        card.release(Family::Voice);
                        holds.store(false, Ordering::SeqCst);
                        loaded_with = None;
                        update(&table, &job, |s| {
                            s.state = JobState::Failed;
                            s.error = Some(e);
                        });
                    }
                }
            }
            Command::Render { req, job, cancel } => {
                busy.store(true, Ordering::SeqCst);
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let running = voice.as_mut().ok_or_else(|| "The Rust voice engine did not load the model.".to_string());
                    match running {
                        Ok(v) => {
                            let mut swap = Swap { card: &card, holds: &holds, loaded_with: &loaded_with };
                            resolve_prompt(v.as_mut(), &req, &mut swap)
                                .and_then(|prompt| render_job(v.as_mut(), &req, prompt, &job, &cancel, &table))
                        }
                        Err(e) => Err(e),
                    }
                }));
                busy.store(false, Ordering::SeqCst);
                let stopped = cancel.load(Ordering::SeqCst);
                let outcome = match outcome {
                    Ok(outcome) => outcome,
                    Err(_) => {
                        panic_cleanup(&table, &job, &card, &holds, &mut voice);
                        loaded_with = None;
                        continue;
                    }
                };
                match outcome {
                    Ok(parts) => {
                        let result = RenderResult { parts, pause: req.preset.pause, para_pause: req.preset.para_pause };
                        update(&table, &job, |s| {
                            s.state = if stopped { JobState::Cancelled } else { JobState::Done };
                            s.progress = if stopped { s.progress } else { 1.0 };
                            s.message = String::new();
                            s.result = Some(serde_json::to_value(result).unwrap_or(serde_json::Value::Null));
                        });
                    }
                    Err(e) => {
                        update(&table, &job, |s| {
                            s.state = JobState::Failed;
                            s.error = Some(e);
                        });
                    }
                }
            }
            Command::Inpaint { req, spec, job, cancel } => {
                busy.store(true, Ordering::SeqCst);
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let running = voice.as_mut().ok_or_else(|| "The Rust voice engine did not load the model.".to_string());
                    match running {
                        Ok(v) => {
                            let mut swap = Swap { card: &card, holds: &holds, loaded_with: &loaded_with };
                            take_tokens(v.as_mut(), &spec, &mut swap)
                                .and_then(|known| resolve_prompt(v.as_mut(), &req, &mut swap).map(|prompt| (known, prompt)))
                                .and_then(|(known, prompt)| inpaint_job(v.as_mut(), &req, &spec, &known, prompt, &job, &cancel, &table))
                        }
                        Err(e) => Err(e),
                    }
                }));
                busy.store(false, Ordering::SeqCst);
                let stopped = cancel.load(Ordering::SeqCst);
                let outcome = match outcome {
                    Ok(outcome) => outcome,
                    Err(_) => {
                        panic_cleanup(&table, &job, &card, &holds, &mut voice);
                        loaded_with = None;
                        continue;
                    }
                };
                match outcome {
                    Ok(parts) => {
                        let result = RenderResult { parts, pause: req.preset.pause, para_pause: req.preset.para_pause };
                        update(&table, &job, |s| {
                            s.state = if stopped { JobState::Cancelled } else { JobState::Done };
                            s.progress = if stopped { s.progress } else { 1.0 };
                            s.message = String::new();
                            s.result = Some(serde_json::to_value(result).unwrap_or(serde_json::Value::Null));
                        });
                    }
                    Err(e) => {
                        update(&table, &job, |s| {
                            s.state = JobState::Failed;
                            s.error = Some(e);
                        });
                    }
                }
            }
            Command::Unload { reply, keep_host } => {
                let released = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    if let Some(v) = voice.as_mut() {
                        if keep_host {
                            v.release_card();
                        } else {
                            v.unload();
                        }
                    }
                }));
                if released.is_err() {
                    // A panic in the unload: drop the voice and start clean on the next load.
                    voice = None;
                }
                card.release(Family::Voice);
                holds.store(false, Ordering::SeqCst);
                loaded_with = None;
                table.lock().unwrap_or_else(|e| e.into_inner()).loaded = false;
                reply.send(()).ok();
            }
        }
    }
    // The engine is gone: free the card, so this family never blocks the others.
    if let Some(v) = voice.as_mut() {
        v.unload();
    }
    holds.store(false, Ordering::SeqCst);
    card.release(Family::Voice);
    alive.store(false, Ordering::SeqCst);
}

/// The plain message of a worker panic.
fn worker_panic_message() -> String {
    crate::i18n::tr!(
        "The voice engine failed on the graphics card. The card is free; try again.",
        "Ses motoru ekran kartında hata verdi. Kart serbest; yeniden deneyin."
    )
    .into()
}

/// After a panic in a command: drop the model, fail the job and free the card.
///
/// The worker stays alive. The next load starts the model again from a clean state.
fn panic_cleanup(table: &Mutex<Table>, job: &JobId, card: &CardOwner, holds: &AtomicBool, voice: &mut Option<Box<dyn LocalVoice>>) {
    if let Some(v) = voice.as_mut() {
        v.unload();
    }
    card.release(Family::Voice);
    holds.store(false, Ordering::SeqCst);
    table.lock().unwrap_or_else(|e| e.into_inner()).loaded = false;
    update(table, job, |s| {
        s.state = JobState::Failed;
        s.progress = s.progress.min(1.0);
        s.message = String::new();
        s.error = Some(worker_panic_message());
    });
}

/// The worker state that a clip prompt changes: the encoder needs the card, so the worker
/// unloads its own model first and loads it again after the encoder.
struct Swap<'a> {
    card: &'a CardOwner,
    holds: &'a AtomicBool,
    loaded_with: &'a Option<(String, Option<PathBuf>, f32)>,
}

/// The voice prompt of a render: the prompt file, or a prompt made from the reference clip.
///
/// The clip path runs on this worker thread. It must not ask the card owner to unload the
/// voice: the owner would send `Command::Unload` to this same worker and wait for itself. So
/// the worker unloads its own model, makes the prompt, and loads the model again.
fn resolve_prompt(voice: &mut dyn LocalVoice, req: &RenderRequest, swap: &mut Swap) -> Result<Option<ClonePrompt>, String> {
    match (&req.preset.ref_prompt, &req.preset.ref_audio) {
        (Some(file), _) => {
            let mut prompt = ClonePrompt::read(Path::new(file))
                .map_err(|e| crate::i18n::trf!("The voice prompt file could not be read: {e}", "Ses istemi dosyası okunamadı: {e}"))?;
            // The file keeps the text of the clip check. A text in the request is newer: the
            // user can change it after the check. The Python engine also used it.
            if let Some(text) = req.preset.ref_text.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
                prompt.text = text.to_string();
            }
            Ok(Some(prompt))
        }
        (None, Some(clip)) => {
            let text = req.preset.ref_text.clone().unwrap_or_default();
            if swap.holds.load(Ordering::SeqCst) {
                voice.unload();
                swap.holds.store(false, Ordering::SeqCst);
                swap.card.release(Family::Voice);
            }
            swap.card.acquire(Family::Encoder)?;
            let prompt = voice.prompt_from_clip(Path::new(clip), &text);
            swap.card.release(Family::Encoder);
            let prompt = prompt?;
            if let Some((model, adapter, scale)) = swap.loaded_with {
                swap.card.acquire(Family::Voice)?;
                voice.load(model, adapter.as_deref(), *scale)?;
                swap.holds.store(true, Ordering::SeqCst);
            }
            Ok(Some(prompt))
        }
        (None, None) => Ok(None),
    }
}

/// Run `f` with the card alone: the audio encoder needs about 1 GB, and the voice model does
/// not fit beside it on a 4 GB card. The voice model comes back when it was loaded.
fn with_card_alone<T>(
    voice: &mut dyn LocalVoice,
    swap: &mut Swap,
    f: impl FnOnce(&mut dyn LocalVoice) -> Result<T, String>,
) -> Result<T, String> {
    if swap.holds.load(Ordering::SeqCst) {
        voice.unload();
        swap.holds.store(false, Ordering::SeqCst);
        swap.card.release(Family::Voice);
    }
    swap.card.acquire(Family::Encoder)?;
    let out = f(voice);
    swap.card.release(Family::Encoder);
    let out = out?;
    if let Some((model, adapter, scale)) = swap.loaded_with {
        swap.card.acquire(Family::Voice)?;
        voice.load(model, adapter.as_deref(), *scale)?;
        swap.holds.store(true, Ordering::SeqCst);
    }
    Ok(out)
}

/// The audio tokens of the take: its token file when one exists, else the clone encoder.
///
/// A token file that does not read falls back to the encoder: the WAV is the truth of the
/// take, and the tokens of a re-encode differ only a little (handoff 2026-12-04, section 5).
fn take_tokens(voice: &mut dyn LocalVoice, spec: &InpaintSpec, swap: &mut Swap) -> Result<Tokens, String> {
    if let Some(path) = &spec.tokens_file
        && let Ok(tokens) = token_file::read(path)
    {
        return Ok(tokens);
    }
    with_card_alone(voice, swap, |v| v.encode_take(&spec.take_wav))
}

/// Render one span of a take again, write the part WAV and its tokens, and answer the part.
#[allow(clippy::too_many_arguments)]
fn inpaint_job(
    voice: &mut dyn LocalVoice,
    req: &RenderRequest,
    spec: &InpaintSpec,
    known: &Tokens,
    prompt: Option<ClonePrompt>,
    job: &JobId,
    cancel: &AtomicBool,
    table: &Mutex<Table>,
) -> Result<Vec<PartResult>, String> {
    let parts = plan_parts_pron(&req.script, &req.terms.en, &req.terms.quote, &req.terms.respell, &req.terms.pronounce);
    let para = req
        .paragraphs
        .as_ref()
        .and_then(|w| w.first().copied())
        .or_else(|| parts.first().map(|p| p.paragraph))
        .ok_or_else(|| crate::i18n::tr!("The script has no paragraph to redo.", "Yeniden üretilecek paragraf yok.").to_string())?;
    // The app sends the part's own text and language when the take keeps its parts. An empty
    // text means the whole paragraph: the engine then uses the planned part, as before.
    let planned = parts.iter().find(|p| p.paragraph == para);
    let text = if spec.text.trim().is_empty() {
        planned.map(|p| p.text.clone()).ok_or_else(|| {
            crate::i18n::tr!(
                "The paragraph of the word is not in the script. Generate again.",
                "Sözcüğün paragrafı metinde yok. Yeniden üretin."
            )
            .to_string()
        })?
    } else {
        spec.text.clone()
    };
    let language = match (spec.language.trim().is_empty(), planned) {
        (true, Some(p)) => p.language.clone(),
        (true, None) => "tr".to_string(),
        (false, _) => spec.language.clone(),
    };
    let index = spec.part_index.or_else(|| planned.map(|p| p.index)).unwrap_or(1);
    std::fs::create_dir_all(&req.out_dir)
        .map_err(|e| crate::i18n::trf!("The output folder could not be made: {e}", "Çıktı klasörü oluşturulamadı: {e}"))?;

    let override_ = req.part_overrides.get(&index.to_string());
    let seed = override_.and_then(|o| o.seed).unwrap_or(req.base_seed);
    let guidance = override_.and_then(|o| o.guidance).unwrap_or(req.preset.guidance);
    let params = part_params(req.preset.num_step, guidance, req.preset.variety, seed);
    let work = InpaintJob {
        text: text.clone(),
        language: language.clone(),
        instruct: req.preset.instruct.clone(),
        params,
        pitch: req.preset.pitch_shift,
        known: known.clone(),
        span: spec.span.0..spec.span.1,
        new_frames: spec.new_frames,
        tail: spec.tail,
        window: spec.window.map(|(a, b)| a..b),
        part_samples: spec.part_samples.clone(),
    };
    update(table, job, |s| {
        s.state = JobState::Running;
        s.message = crate::i18n::tr!("Redoing the word…", "Sözcük yeniden üretiliyor…").into();
    });
    let mut progress = |step: usize, steps: usize| {
        let inside = if steps == 0 { 0.0 } else { step as f64 / steps as f64 };
        update(table, job, |s| s.progress = inside);
    };
    let (wave, tokens) = match voice.inpaint(&work, prompt.as_ref(), &mut progress, cancel) {
        Ok(out) => out,
        Err(RenderStop::Cancelled) => return Ok(Vec::new()),
        Err(RenderStop::Failed(e)) => return Err(e),
    };
    // The engine shifts the pitch after the post-process and before the part file.
    let wave = jeuvoice_omnivoice::pitch::shift(&wave, RATE, work.pitch);
    let file = req.out_dir.join(format!("part_{index}.wav"));
    write_wav(&file, &wave)?;
    // The tokens of the result let the next inpaint of this take start from the exact audio.
    let tokens_path = token_file::part_path(&req.out_dir, index);
    let tokens_file = match &tokens {
        Some(tokens) => {
            token_file::write(&tokens_path, tokens).map_err(|e| crate::i18n::trf!("{e}", "{e}"))?;
            Some(tokens_path.to_string_lossy().into_owned())
        }
        None => {
            let _ = std::fs::remove_file(&tokens_path);
            None
        }
    };
    Ok(vec![PartResult {
        index,
        paragraph: para,
        language,
        text,
        seed,
        guidance,
        file: file.to_string_lossy().into_owned(),
        audio_s: (wave.len() as f64 / RATE as f64 * 100.0).round() as f32 / 100.0,
        tokens_file,
    }])
}

/// The voice engine as one card family: the encoder unloads it before it loads.
struct VoiceCard {
    holds: Arc<AtomicBool>,
    /// True while a render runs: the worker reads the Unload only after the render.
    busy: Arc<AtomicBool>,
    tx: mpsc::Sender<Command>,
}

impl CardFamily for VoiceCard {
    fn family(&self) -> Family {
        Family::Voice
    }

    fn holds_card(&self) -> bool {
        self.holds.load(Ordering::SeqCst)
    }

    /// The measured peak of the voice model on the 4 GB card, MiB above idle: 1171 in W8A8.
    ///
    /// The f16 voice weighs 1689 and does not share the card: the user asked for the old swap
    /// in f16, and its margin on this card is under 200 MiB.
    fn peak_mb(&self) -> Option<u32> {
        match weight_format() {
            jeuvoice_omnivoice::weights::WeightFormat::W8A8 => Some(1171),
            _ => None,
        }
    }

    fn unload(&self) -> Result<(), String> {
        if self.busy.load(Ordering::SeqCst) {
            // The worker answers only after the render, which can take minutes. Say so now.
            return Err(crate::i18n::tr!(
                "The voice model is busy with a render. Try again when the render ends.",
                "Ses modeli bir seslendirmeyle meşgul. Seslendirme bitince tekrar deneyin."
            )
            .to_string());
        }
        let (reply, answer) = mpsc::channel();
        if self.tx.send(Command::Unload { reply, keep_host: true }).is_err() {
            // The worker is gone, so nothing holds the card.
            self.holds.store(false, Ordering::SeqCst);
            return Ok(());
        }
        answer.recv_timeout(REPLY_LIMIT).map_err(|_| {
            crate::i18n::tr!(
                "The voice model did not let go of the graphics card. Close other apps that use the graphics card and try again.",
                "Ses modeli ekran kartını bırakmadı. Ekran kartını kullanan diğer uygulamaları kapatıp tekrar deneyin."
            )
            .to_string()
        })
    }

    fn busy(&self) -> bool {
        self.busy.load(Ordering::SeqCst)
    }
}

/// Render every wanted part and write `part_<index>.wav`. A cancel keeps the parts done.
fn render_job(
    voice: &mut dyn LocalVoice,
    req: &RenderRequest,
    prompt: Option<ClonePrompt>,
    job: &JobId,
    cancel: &AtomicBool,
    table: &Mutex<Table>,
) -> Result<Vec<PartResult>, String> {
    let parts = plan_parts_pron(&req.script, &req.terms.en, &req.terms.quote, &req.terms.respell, &req.terms.pronounce);
    let parts: Vec<Part> = match &req.paragraphs {
        Some(wanted) => parts.into_iter().filter(|p| wanted.contains(&p.paragraph)).collect(),
        None => parts,
    };
    if parts.is_empty() {
        return Ok(Vec::new());
    }
    std::fs::create_dir_all(&req.out_dir)
        .map_err(|e| crate::i18n::trf!("The output folder could not be made: {e}", "Çıktı klasörü oluşturulamadı: {e}"))?;

    let has_prompt = req.preset.ref_prompt.is_some() || req.preset.ref_audio.is_some();

    let total = parts.len();
    let mut done = Vec::with_capacity(total);
    for (n, part) in parts.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let override_ = req.part_overrides.get(&part.index.to_string());
        let seed = override_.and_then(|o| o.seed).unwrap_or_else(|| seed_for(part.index, req.base_seed, has_prompt));
        let guidance = override_.and_then(|o| o.guidance).unwrap_or(req.preset.guidance);
        let params = part_params(req.preset.num_step, guidance, req.preset.variety, seed);
        let work = PartJob {
            index: part.index,
            text: part.text.clone(),
            language: part.language.clone(),
            instruct: req.preset.instruct.clone(),
            params,
            speed: req.preset.speed,
            pitch: req.preset.pitch_shift,
            tr: TrLength { on: req.preset.tr_rule, rate: req.preset.tr_rate },
        };
        update(&table, job, |s| {
            s.state = JobState::Running;
            let (now, all) = (n + 1, total);
            s.message = crate::i18n::trf!("Part {now} of {all}", "Bölüm {now} / {all}");
        });
        let mut progress = |step: usize, steps: usize| {
            let inside = if steps == 0 { 0.0 } else { step as f64 / steps as f64 };
            update(&table, job, |s| s.progress = (n as f64 + inside) / total as f64);
        };
        let wave = match voice.render_with_tokens(&work, prompt.as_ref(), &mut progress, cancel) {
            Ok((wave, tokens)) => (wave, tokens),
            Err(RenderStop::Cancelled) => break,
            Err(RenderStop::Failed(e)) => return Err(e),
        };
        let (wave, tokens) = wave;
        // The engine shifts the pitch after the post-process and before the part file
        // (`jobs.py`, line 180). 0 semitones returns the wave untouched.
        let wave = jeuvoice_omnivoice::pitch::shift(&wave, RATE, work.pitch);
        let file = req.out_dir.join(format!("part_{}.wav", part.index));
        write_wav(&file, &wave)?;
        // The tokens sit next to the WAV, so an inpaint of this part can start from them.
        let tokens_path = token_file::part_path(&req.out_dir, part.index);
        let tokens_file = match &tokens {
            Some(tokens) => {
                token_file::write(&tokens_path, tokens).map_err(|e| format!("{}: {e}", tokens_path.display()))?;
                Some(tokens_path.to_string_lossy().into_owned())
            }
            None => {
                let _ = std::fs::remove_file(&tokens_path);
                None
            }
        };
        done.push(PartResult {
            index: part.index,
            paragraph: part.paragraph,
            language: part.language.clone(),
            text: part.text.clone(),
            seed,
            guidance,
            file: file.to_string_lossy().into_owned(),
            // The engine rounds the length for the app's part list.
            audio_s: (wave.len() as f64 / RATE as f64 * 100.0).round() as f32 / 100.0,
            tokens_file,
        });
        update(&table, job, |s| s.progress = (n + 1) as f64 / total as f64);
    }
    Ok(done)
}

/// Write a mono 24 kHz WAV from floats, as the engine writes a part.
fn write_wav(path: &Path, wave: &[f32]) -> Result<(), String> {
    let name = path.display();
    let spec = hound::WavSpec { channels: 1, sample_rate: RATE, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| crate::i18n::trf!("{name} could not be written: {e}", "{name} yazılamadı: {e}"))?;
    for v in wave {
        writer
            .write_sample((v.clamp(-1.0, 1.0) * 32767.0) as i16)
            .map_err(|e| crate::i18n::trf!("{name} could not be written: {e}", "{name} yazılamadı: {e}"))?;
    }
    writer.finalize().map_err(|e| crate::i18n::trf!("{name} could not be written: {e}", "{name} yazılamadı: {e}"))
}

/// The real voice: `service::Voice` on the worker thread.
///
/// The prepared weights stay in host RAM when the card owner takes the card for Whisper or the
/// encoder. A later load is then a host-to-device copy, not a disk read and an adapter merge.
pub struct RustVoice {
    voice: Option<jeuvoice_omnivoice::service::Voice>,
    host: Option<jeuvoice_omnivoice::weights::HostWeights>,
}

impl RustVoice {
    /// The voice for the worker. It holds nothing until `load` runs.
    pub fn new() -> Self {
        Self { voice: None, host: None }
    }

    fn load_inner(&mut self, model: &str, adapter: Option<&Path>, adapter_scale: f32) -> Result<(), String> {
        use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

        // The preset names the Hugging Face repo. A path is used as it is, so a test and a
        // developer tool can point at a folder.
        let given = Path::new(model);
        let dir = if given.join("model.safetensors").is_file() {
            Ok(given.to_path_buf())
        } else {
            model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())
        }
        .map_err(|e| e.to_string())?;
        let started = std::time::Instant::now();
        // Release the old arena before the new one is built: a reload would otherwise hold two
        // model arenas on the card at the same time, and the 4 GB card fits only one.
        self.voice = None;
        // `JEUVOICE_WEIGHT_CACHE=0` turns the disk cache and the host copy off, so a developer
        // can measure the old load path on the same build.
        let cache_on = std::env::var("JEUVOICE_WEIGHT_CACHE").map(|v| v != "0").unwrap_or(true);
        let format = weight_format();
        let key = jeuvoice_omnivoice::weights::weights_key_with(&dir, adapter, adapter_scale, format, None).map_err(|e| e.to_string())?;
        // A host copy of the same key is the fastest load: no disk, no merge.
        if cache_on
            && let Some(host) = self.host.as_ref()
            && host.key() == key
            && let Ok(voice) = jeuvoice_omnivoice::service::Voice::load_from_host(&dir, host)
        {
            log::info!("the voice model loads from host RAM in {:.1} s", started.elapsed().as_secs_f64());
            self.voice = Some(voice);
            return Ok(());
        }
        // A host copy is only kept when the machine has room for it. The check is cheap. A
        // developer can force it with `JEUVOICE_WEIGHT_HOST=1` to measure the reload.
        let force_host = std::env::var("JEUVOICE_WEIGHT_HOST").map(|v| v == "1").unwrap_or(false);
        let keep_host = cache_on && (force_host || crate::services::mem::free_ram_gb().is_some_and(|gb| gb >= 6.0));
        let cache = app_data_dir().join("weights-cache");
        let cache_dir = cache_on.then_some(cache.as_path());
        let mut fallback: Option<String> = None;
        let (voice, host) =
            match jeuvoice_omnivoice::service::Voice::load_cached_with(&dir, adapter, adapter_scale, cache_dir, keep_host, format) {
                Ok(pair) => pair,
                Err(e) if format == jeuvoice_omnivoice::weights::WeightFormat::W8A8 => {
                    // The 8-bit engine must never stop the app: one log line, then f16.
                    log::warn!("the 8-bit engine did not load ({e}); the f16 engine loads instead");
                    fallback = Some(e.to_string());
                    jeuvoice_omnivoice::service::Voice::load_cached_with(
                        &dir,
                        adapter,
                        adapter_scale,
                        cache_dir,
                        keep_host,
                        jeuvoice_omnivoice::weights::WeightFormat::F16,
                    )
                    .map_err(|e| e.to_string())?
                }
                Err(e) => return Err(e.to_string()),
            };
        if !keep_host {
            log::warn!("the host weight copy is skipped: free RAM is under 6 GB");
        }
        log::info!(
            "the voice model loads in {:.1} s ({} weights{}){}",
            started.elapsed().as_secs_f64(),
            voice.weight_format().tag(),
            fallback.as_ref().map(|why| format!(", fell back from 8-bit: {why}")).unwrap_or_default(),
            host.as_ref().map(|h| format!(", {} MB in host RAM", h.bytes() / (1024 * 1024))).unwrap_or_default()
        );
        self.voice = Some(voice);
        self.host = host;
        Ok(())
    }
}

impl Default for RustVoice {
    fn default() -> Self {
        Self::new()
    }
}

impl LocalVoice for RustVoice {
    fn load(&mut self, model: &str, adapter: Option<&Path>, adapter_scale: f32) -> Result<(), String> {
        match self.load_inner(model, adapter, adapter_scale) {
            Err(e) if crate::services::card::is_out_of_memory(&e) && crate::services::card::owner().holds(Family::Whisper) => {
                // The one-owner rule was loosened and the card did not take both: free the
                // transcription model and try once more.
                log::warn!(
                    "the voice model did not fit next to the transcription model ({e}); the transcription model unloads and the load runs again"
                );
                let card = crate::services::card::owner();
                if let Err(why) = card.evict(Family::Whisper) {
                    log::warn!("the transcription model did not unload: {why}");
                    return Err(e);
                }
                self.load_inner(model, adapter, adapter_scale)
            }
            other => other,
        }
    }

    fn warm_up(&mut self) -> Result<(), String> {
        let voice = self.voice.as_ref().ok_or("The voice model is not loaded. Try again.")?;
        voice.warm_up().map_err(|e| e.to_string())
    }

    fn prompt_from_clip(&mut self, clip: &Path, text: &str) -> Result<ClonePrompt, String> {
        // The worker freed the card for the encoder before this call (`resolve_prompt`).
        crate::services::clone_prompt::make_prompt(clip, text)
    }

    fn render(
        &mut self,
        part: &PartJob,
        prompt: Option<&ClonePrompt>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<Vec<f32>, RenderStop> {
        self.render_with_tokens(part, prompt, progress, cancel).map(|(wave, _)| wave)
    }

    fn render_with_tokens(
        &mut self,
        part: &PartJob,
        prompt: Option<&ClonePrompt>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<(Vec<f32>, Option<Tokens>), RenderStop> {
        use jeuvoice_omnivoice::TtsError;
        use jeuvoice_omnivoice::service::PartRequest;

        let Some(voice) = self.voice.as_ref() else {
            return Err(RenderStop::Failed("The voice model is not loaded. Try again.".into()));
        };
        let req = PartRequest {
            text: &part.text,
            language: Some(&part.language),
            instruct: part.instruct.as_deref(),
            prompt,
            params: part.params,
            speed: part.speed,
            tr: part.tr,
        };
        voice.render_with_tokens(&req, progress, Some(cancel)).map(|audio| (audio.wave, audio.tokens)).map_err(|e| match e {
            TtsError::Cancelled => RenderStop::Cancelled,
            other => RenderStop::Failed(other.to_string()),
        })
    }

    /// Encode the take WAV to audio tokens, as `omni_inpaint.py` does: cut the 0.1 s pad on each
    /// side, keep whole hops, then the clone encoder. The worker frees the card for the encoder
    /// before this call.
    fn encode_take(&mut self, take: &Path) -> Result<Tokens, String> {
        use jeuvoice_core::audio;
        use jeuvoice_omnivoice::audio_prep::HOP;
        use jeuvoice_omnivoice::inpaint::{PAD_S, tokens_from_ids};

        let decoded = audio::decode(take).map_err(|e| crate::core_text::audio_error(&e))?;
        let wav24 = audio::resample_sinc(&decoded, RATE);
        let pad = (PAD_S * f64::from(RATE)) as usize;
        if wav24.samples.len() <= 2 * pad {
            return Err(crate::i18n::tr!("The take is too short to fix one word.", "Çekim tek sözcüğü düzeltmek için çok kısa.").into());
        }
        let mut samples = wav24.samples[pad..wav24.samples.len() - pad].to_vec();
        samples.truncate(samples.len() / HOP * HOP);
        if samples.is_empty() {
            return Err(crate::i18n::tr!("The take has no speech to fix a word in.", "Çekimde düzeltilecek bir konuşma yok.").into());
        }
        let wav16 = audio::resample_sinc(&audio::Audio { samples: samples.clone(), rate: RATE }, 16_000);
        let ids = jeuvoice_omnivoice::audio_encode::encode_reference(&samples, &wav16.samples)
            .map_err(|e| crate::i18n::trf!("The take could not be encoded: {e}", "Çekim kodlanamadı: {e}"))?;
        tokens_from_ids(8, ids).map_err(|e| e.to_string())
    }

    fn inpaint(
        &mut self,
        job: &InpaintJob,
        prompt: Option<&ClonePrompt>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &AtomicBool,
    ) -> Result<(Vec<f32>, Option<Tokens>), RenderStop> {
        use jeuvoice_omnivoice::TtsError;
        use jeuvoice_omnivoice::service::InpaintRequest;

        let Some(voice) = self.voice.as_ref() else {
            return Err(RenderStop::Failed("The voice model is not loaded. Try again.".into()));
        };
        let req = InpaintRequest {
            text: &job.text,
            language: Some(&job.language),
            instruct: job.instruct.as_deref(),
            prompt,
            params: job.params,
            known: &job.known,
            span: job.span.clone(),
            new_frames: job.new_frames,
            tail: job.tail,
            take_samples: (!job.part_samples.is_empty()).then_some(job.part_samples.as_slice()),
            window: job.window.clone(),
        };
        voice.render_inpaint(&req, progress, Some(cancel)).map(|audio| (audio.wave, audio.tokens)).map_err(|e| match e {
            TtsError::Cancelled => RenderStop::Cancelled,
            other => RenderStop::Failed(other.to_string()),
        })
    }

    fn unload(&mut self) {
        self.voice = None;
        self.host = None;
    }

    fn release_card(&mut self) {
        // The GPU copy goes; the host copy stays for the next load.
        self.voice = None;
    }
}

/// The voice engine the app uses. The model loads on the first render, not here.
pub fn rust_engine() -> Result<Arc<dyn EngineApi>, EngineError> {
    let engine = LocalEngine::start(|| Ok(Box::new(RustVoice::new()) as Box<dyn LocalVoice>));
    engine.health()?;
    Ok(Arc::new(engine))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A voice that renders a fixed wave and can fail or stop on demand.
    struct FakeVoice {
        loaded: bool,
        /// The load count, read from the test after the worker ran.
        loads: Arc<AtomicUsize>,
        /// The warm-up count of the loads.
        warm_ups: Arc<AtomicUsize>,
        unloads: Arc<AtomicUsize>,
        /// The free-the-card calls that keep the host copy.
        releases: Arc<AtomicUsize>,
        /// The parts the worker handed to the voice.
        seen: Arc<Mutex<Vec<PartJob>>>,
        /// The part index that stops after one step, as a cancel inside a decode does.
        stop_at: Option<usize>,
        /// The part index that fails.
        fail_at: Option<usize>,
        /// The part index that panics, as a missing tensor does.
        panic_at: Option<usize>,
        steps: usize,
        /// A pause per step, so a test that samples the progress sees values inside a part.
        slow: bool,
        /// Signals the first render, so a test does not poll for the Running state.
        started: Option<std::sync::mpsc::Sender<()>>,
        /// For each `prompt_from_clip` call: was the main model loaded at that moment.
        clip_while_loaded: Arc<Mutex<Vec<bool>>>,
        /// The takes the worker asked the encoder for.
        encoded: Arc<Mutex<Vec<PathBuf>>>,
    }

    impl FakeVoice {
        fn new() -> Self {
            Self {
                loaded: false,
                loads: Arc::new(AtomicUsize::new(0)),
                warm_ups: Arc::new(AtomicUsize::new(0)),
                unloads: Arc::new(AtomicUsize::new(0)),
                releases: Arc::new(AtomicUsize::new(0)),
                seen: Arc::new(Mutex::new(Vec::new())),
                stop_at: None,
                fail_at: None,
                panic_at: None,
                steps: 4,
                slow: false,
                started: None,
                clip_while_loaded: Arc::new(Mutex::new(Vec::new())),
                encoded: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn load_count(&self) -> usize {
            self.loads.load(Ordering::SeqCst)
        }

        fn seen(&self) -> Vec<PartJob> {
            self.seen.lock().unwrap().clone()
        }
    }

    impl LocalVoice for FakeVoice {
        fn load(&mut self, model: &str, _adapter: Option<&Path>, _adapter_scale: f32) -> Result<(), String> {
            if model == "missing" {
                return Err("The model folder is not there.".into());
            }
            self.loads.fetch_add(1, Ordering::SeqCst);
            self.loaded = true;
            Ok(())
        }

        fn prompt_from_clip(&mut self, clip: &Path, text: &str) -> Result<ClonePrompt, String> {
            let _ = clip;
            self.clip_while_loaded.lock().unwrap().push(self.loaded);
            ClonePrompt::new(vec![1; 8 * 2], 0.1, text.to_string())
        }

        fn warm_up(&mut self) -> Result<(), String> {
            self.warm_ups.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn render(
            &mut self,
            part: &PartJob,
            prompt: Option<&ClonePrompt>,
            progress: &mut dyn FnMut(usize, usize),
            cancel: &AtomicBool,
        ) -> Result<Vec<f32>, RenderStop> {
            if !self.loaded {
                return Err(RenderStop::Failed("The voice model is not loaded. Try again.".into()));
            }
            let _ = prompt;
            self.seen.lock().unwrap().push(part.clone());
            if let Some(tx) = &self.started {
                tx.send(()).ok();
            }
            for step in 0..self.steps {
                if cancel.load(Ordering::SeqCst) {
                    return Err(RenderStop::Cancelled);
                }
                if self.stop_at == Some(part.index) {
                    cancel.store(true, Ordering::SeqCst);
                }
                if self.slow {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                progress(step, self.steps);
            }
            if self.panic_at == Some(part.index) {
                panic!("the checkpoint has no tensor");
            }
            if self.fail_at == Some(part.index) {
                return Err(RenderStop::Failed("the model ran out of memory".into()));
            }
            Ok(vec![0.1f32; 480])
        }

        fn unload(&mut self) {
            self.unloads.fetch_add(1, Ordering::SeqCst);
            self.loaded = false;
        }

        fn release_card(&mut self) {
            // The GPU copy goes; the host copy would stay on the real voice.
            self.releases.fetch_add(1, Ordering::SeqCst);
            self.loaded = false;
        }

        fn encode_take(&mut self, take: &Path) -> Result<Tokens, String> {
            self.encoded.lock().unwrap().push(take.to_path_buf());
            Ok(Tokens { codebooks: 8, len: 20, ids: (0..160).map(|i| i % 512).collect() })
        }

        fn inpaint(
            &mut self,
            job: &InpaintJob,
            prompt: Option<&ClonePrompt>,
            progress: &mut dyn FnMut(usize, usize),
            cancel: &AtomicBool,
        ) -> Result<(Vec<f32>, Option<Tokens>), RenderStop> {
            if !self.loaded {
                return Err(RenderStop::Failed("The voice model is not loaded. Try again.".into()));
            }
            let _ = prompt;
            for step in 0..self.steps {
                if cancel.load(Ordering::SeqCst) {
                    return Err(RenderStop::Cancelled);
                }
                progress(step, self.steps);
            }
            if job.span.end > job.known.len {
                return Err(RenderStop::Failed("the span is past the take".into()));
            }
            let len = job.known.len - job.span.len() + job.new_frames;
            Ok((vec![0.2f32; 960], Some(Tokens { codebooks: 8, len, ids: vec![3; 8 * len] })))
        }
    }

    fn request(dir: &Path) -> RenderRequest {
        use crate::services::engine_api::Preset;
        RenderRequest {
            script: "Birinci paragraf.\n\nİkinci paragraf.".into(),
            paragraphs: None,
            preset: Preset { num_step: 4, variety: 0.0, ..Preset::default() },
            terms: Default::default(),
            base_seed: 7,
            part_overrides: HashMap::new(),
            out_dir: dir.to_path_buf(),
        }
    }

    fn wait(api: &LocalEngine, job: &JobId) -> JobStatus {
        wait_for(api, job, std::time::Duration::from_secs(10))
    }

    /// As `wait`, with a given time limit. A clip render on the real model needs more than
    /// 10 s, because it runs the encoder and loads the voice again before the render.
    fn wait_for(api: &LocalEngine, job: &JobId, limit: std::time::Duration) -> JobStatus {
        let started = std::time::Instant::now();
        loop {
            let status = api.job(job).unwrap();
            if matches!(status.state, JobState::Done | JobState::Failed | JobState::Cancelled) {
                return status;
            }
            assert!(started.elapsed() < limit, "the job does not finish in {limit:?}");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    fn engine(fake: FakeVoice) -> LocalEngine {
        let shared = Arc::new(Mutex::new(Some(fake)));
        let handle = shared.clone();
        LocalEngine::start(move || {
            let fake = handle.lock().unwrap().take().expect("one fake");
            Ok(Box::new(fake) as Box<dyn LocalVoice>)
        })
    }

    /// Start an engine with the fake and keep the handles the test reads.
    fn engine_with(fake: FakeVoice) -> (LocalEngine, Arc<AtomicUsize>, Arc<Mutex<Vec<PartJob>>>) {
        let (loads, seen) = (fake.loads.clone(), fake.seen.clone());
        (engine(fake), loads, seen)
    }

    /// An engine with its own card owner, so a test that frees the card does not touch the
    /// engines of other tests (the process owner is shared).
    fn engine_on(card: Arc<CardOwner>, fake: FakeVoice) -> LocalEngine {
        let shared = Arc::new(Mutex::new(Some(fake)));
        LocalEngine::start_with_card(
            move || Ok(Box::new(shared.lock().unwrap().take().expect("one fake")) as Box<dyn LocalVoice>),
            Arc::new(Downloads::http(std::env::temp_dir())),
            card,
        )
    }

    /// A family that only reports the encoder state, for the card tests of this file.
    struct EncoderFake(AtomicBool);

    impl CardFamily for EncoderFake {
        fn family(&self) -> Family {
            Family::Encoder
        }

        fn holds_card(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }

        fn unload(&self) -> Result<(), String> {
            self.0.store(false, Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn a_clip_prompt_frees_the_voice_first_and_loads_it_again() {
        // A preset with a reference clip and no prompt file. The encoder needs the card, so the
        // worker unloads its own model first. Before the fix it asked the card owner, which
        // sent an Unload to this same worker and waited 120 s for itself.
        let dir = tempfile::tempdir().unwrap();
        let card = Arc::new(CardOwner::new(Vec::new()));
        let fake = FakeVoice::new();
        let (loads, unloads, during) = (fake.loads.clone(), fake.unloads.clone(), fake.clip_while_loaded.clone());
        let api = engine_on(card.clone(), fake);
        api.set_warm_up(false);
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        assert_eq!(wait(&api, &job).state, JobState::Done);

        let mut req = request(dir.path());
        req.preset.ref_audio = Some("D:/clips/voice.wav".into());
        req.preset.ref_text = Some("Merhaba.".into());
        let started = std::time::Instant::now();
        let job = api.render(&req).unwrap();
        let status = wait(&api, &job);
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        assert!(started.elapsed() < std::time::Duration::from_secs(5), "the render took {:?}", started.elapsed());
        assert_eq!(*during.lock().unwrap(), vec![false], "the encoder ran beside the main model");
        assert_eq!(unloads.load(Ordering::SeqCst), 1);
        assert_eq!(loads.load(Ordering::SeqCst), 2, "the voice loads again after the encoder");
        assert!(card.holds(Family::Voice));
    }

    #[test]
    fn a_busy_voice_refuses_to_unload_at_once() {
        // The encoder asks for the card while a render runs. The worker cannot answer before the
        // render ends, so the voice says so at once instead of making the caller wait.
        let dir = tempfile::tempdir().unwrap();
        let card = Arc::new(CardOwner::new(Vec::new()));
        let mut fake = FakeVoice::new();
        fake.slow = true;
        fake.steps = 200;
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        fake.started = Some(started_tx);
        let api = engine_on(card.clone(), fake);
        api.set_warm_up(false);
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        assert_eq!(wait(&api, &job).state, JobState::Done);
        let job = api.render(&request(dir.path())).unwrap();
        // The fake signals the first render step, so the test does not poll for Running.
        started_rx.recv_timeout(std::time::Duration::from_secs(10)).expect("the render starts");
        let started = std::time::Instant::now();
        let err = card.acquire(Family::Encoder).unwrap_err();
        assert!(started.elapsed() < std::time::Duration::from_secs(1), "the acquire waited {:?}", started.elapsed());
        assert!(err.contains("render") || err.contains("seslendirme"), "{err}");
        api.cancel(&job).unwrap();
        wait(&api, &job);
    }

    /// The prompt file keeps the text of the clip check. The user can change the clip text
    /// after the check, so the text of the request wins, as in the Python engine
    /// (`voice_clone_prompt(path, text)`). A wrong text makes the length estimate wrong.
    #[test]
    fn the_request_text_wins_over_the_prompt_file_text() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("ref.bin");
        ClonePrompt::new(vec![0; 8 * 4], 0.1, "Müzik.".into()).unwrap().write(&file).unwrap();
        let card = CardOwner::new(Vec::new());
        let holds = AtomicBool::new(false);
        let mut voice = FakeVoice::new();
        let mut req = request(dir.path());
        req.preset.ref_prompt = Some(file.display().to_string());

        req.preset.ref_text = Some("Bu klibin gerçek metni.".into());
        let mut swap = Swap { card: &card, holds: &holds, loaded_with: &None };
        let prompt = resolve_prompt(&mut voice, &req, &mut swap).unwrap().expect("a prompt");
        assert_eq!(prompt.text, "Bu klibin gerçek metni.");

        // No text in the request, or only spaces: the text of the file stays.
        for none in [None, Some("  ".to_string())] {
            req.preset.ref_text = none;
            let prompt = resolve_prompt(&mut voice, &req, &mut swap).unwrap().expect("a prompt");
            assert_eq!(prompt.text, "Müzik.");
        }
    }

    #[test]
    fn a_dropped_engine_frees_its_card_slot() {
        let card = Arc::new(CardOwner::new(Vec::new()));
        let encoder = Arc::new(EncoderFake(AtomicBool::new(false)));
        card.register(encoder.clone());
        let api = engine_on(card.clone(), FakeVoice::new());
        api.set_warm_up(false);
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        assert_eq!(wait(&api, &job).state, JobState::Done);
        drop(api);
        // The worker leaves its loop on Stop. Its family must not hold the card after that.
        let started = std::time::Instant::now();
        loop {
            if card.acquire(Family::Encoder).is_ok() {
                break;
            }
            assert!(started.elapsed() < std::time::Duration::from_secs(10), "the dropped voice still holds the card");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    /// A hub for the adapter tests. It writes each file and never touches the network.
    struct FakeHub {
        files: Vec<String>,
        fail: Option<FetchError>,
    }

    impl Hub for FakeHub {
        fn files(&self, _repo: &str, _token: Option<&str>) -> Result<Vec<String>, FetchError> {
            match &self.fail {
                Some(e) => Err(e.clone()),
                None => Ok(self.files.clone()),
            }
        }

        fn download(&self, _repo: &str, file: &str, _token: Option<&str>, dest: &Path) -> Result<(), FetchError> {
            std::fs::create_dir_all(dest.parent().expect("a parent")).map_err(|e| FetchError::Save(e.to_string()))?;
            std::fs::write(dest, file.as_bytes()).map_err(|e| FetchError::Save(e.to_string()))?;
            Ok(())
        }

        // This fake serves the adapter path only.
        fn snapshot(&self, _repo: &str, _token: Option<&str>) -> Result<jeuvoice_core::train_prep::Snapshot, FetchError> {
            Err(FetchError::Download)
        }

        fn open_file(
            &self,
            _repo: &str,
            _revision: &str,
            _file: &str,
            _token: Option<&str>,
            _offset: u64,
        ) -> Result<jeuvoice_core::train_prep::FileBody, FetchError> {
            Err(FetchError::Download)
        }
    }

    fn engine_with_hub(hub: FakeHub, data_dir: &Path) -> LocalEngine {
        let downloads = Arc::new(Downloads::with_hub(data_dir.to_path_buf(), Box::new(hub)));
        LocalEngine::start_with_downloads(|| Ok(Box::new(FakeVoice::new()) as Box<dyn LocalVoice>), downloads)
    }

    #[test]
    fn the_local_engine_downloads_an_adapter_with_no_python() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = FakeHub { files: vec!["lora/adapter_config.json".into(), "lora/adapter_model.safetensors".into()], fail: None };
        let api = engine_with_hub(hub, tmp.path());
        let dir = api.fetch_adapter("org/repo", Some("lora"), Some("tok")).expect("the download");
        assert_eq!(dir, tmp.path().join("models/org__repo/lora"));
        assert!(dir.join("adapter_config.json").is_file());
    }

    #[test]
    fn a_refused_token_is_a_plain_error() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = FakeHub { files: Vec::new(), fail: Some(FetchError::Token) };
        let api = engine_with_hub(hub, tmp.path());
        let err = api.fetch_adapter("org/repo", None, Some("bad")).unwrap_err().to_string();
        assert_eq!(err, "Add your Hugging Face token in Settings.");
    }

    #[test]
    fn the_engine_runs_in_process() {
        let api = engine(FakeVoice::new());
        let health = api.health().unwrap();
        assert!(health.ok);
        assert!(health.backend.contains("Rust"), "{}", health.backend);
        assert_eq!(health.device, "cuda");
        assert_eq!(health.version, env!("CARGO_PKG_VERSION"));
        assert!(!health.model_loaded, "nothing is loaded yet");
    }

    #[test]
    fn a_load_job_reports_the_model() {
        let api = engine(FakeVoice::new());
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        let status = wait(&api, &job);
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        assert_eq!(status.result.unwrap()["model"], "k2-fsa/OmniVoice");
        assert!(api.health().unwrap().model_loaded);
    }

    #[test]
    fn a_failed_load_says_why() {
        let api = engine(FakeVoice::new());
        let job = api.load("missing", None, 1.0, "auto").unwrap();
        let status = wait(&api, &job);
        assert_eq!(status.state, JobState::Failed);
        assert!(status.error.unwrap().contains("model folder"));
        assert!(!api.health().unwrap().model_loaded);
    }

    #[test]
    fn a_render_writes_the_engine_part_names() {
        let dir = tempfile::tempdir().unwrap();
        let api = engine(FakeVoice::new());
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        assert_eq!(wait(&api, &job).state, JobState::Done);

        let job = api.render(&request(dir.path())).unwrap();
        let status = wait(&api, &job);
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        assert_eq!(status.progress, 1.0);
        let result = status.render_result().expect("a render result");
        assert_eq!(result.parts.len(), 2);
        assert_eq!(result.pause, 0.1);
        assert_eq!(result.para_pause, 0.3);
        let first = &result.parts[0];
        assert_eq!(first.index, 1);
        assert_eq!(first.file, dir.path().join("part_1.wav").to_string_lossy());
        assert!(dir.path().join("part_1.wav").is_file());
        assert!(dir.path().join("part_2.wav").is_file());
        assert_eq!(first.seed, 7, "no prompt, so the seed stays");
        assert!((first.audio_s - 0.02).abs() < 1e-6, "{}", first.audio_s);
    }

    #[test]
    fn the_pitch_shift_reaches_the_voice_and_zero_keeps_the_wav() {
        let dir = tempfile::tempdir().unwrap();
        let (api, _loads, seen) = engine_with(FakeVoice::new());
        api.load("k", None, 1.0, "auto").unwrap();

        let status = wait(&api, &api.render(&request(dir.path())).unwrap());
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        assert_eq!(seen.lock().unwrap()[0].pitch, 0.0, "the default preset has no shift");
        let plain = dir.path().join("plain.wav");
        write_wav(&plain, &vec![0.1f32; 480]).unwrap();
        assert_eq!(
            std::fs::read(dir.path().join("part_1.wav")).unwrap(),
            std::fs::read(&plain).unwrap(),
            "0 semitones must not change a sample"
        );

        let mut req = request(dir.path());
        req.preset.pitch_shift = -3.0;
        assert_eq!(wait(&api, &api.render(&req).unwrap()).state, JobState::Done);
        assert_eq!(seen.lock().unwrap()[2].pitch, -3.0, "the preset reaches the voice");
    }

    #[test]
    fn a_prompt_file_hands_the_seeds_up() {
        let dir = tempfile::tempdir().unwrap();
        let prompt = dir.path().join("ref.bin");
        ClonePrompt::new(vec![1; 8 * 3], 0.2, "referans".into()).unwrap().write(&prompt).unwrap();
        let api = engine(FakeVoice::new());
        api.load("k", None, 1.0, "auto").unwrap();
        let mut req = request(dir.path());
        req.preset.ref_prompt = Some(prompt.to_string_lossy().into_owned());
        let status = wait(&api, &api.render(&req).unwrap());
        let result = status.render_result().unwrap();
        assert_eq!(result.parts[0].seed, 8, "with a prompt the seed counts up");
        assert_eq!(result.parts[1].seed, 9);
    }

    /// The engine's config is `position_temperature = 5.0` and `class_temperature = 0.0`, so
    /// every render takes the product mode, also at variety 0. The variety only sets the token
    /// temperature. The deterministic mode stays for the fixtures.
    #[test]
    fn the_app_renders_in_the_engine_product_mode() {
        let greedy = part_params(32, 2.5, 0.0, 7);
        assert_eq!(greedy.mode, Mode::Product, "variety 0 is the product mode with greedy tokens");
        assert_eq!(greedy.position_temperature, 5.0);
        assert_eq!(greedy.class_temperature, 0.0);
        assert_eq!(greedy.guidance, 2.5);
        assert_eq!(greedy.num_step, 32);
        assert_eq!(greedy.seed, 7);

        let varied = part_params(32, 2.5, 0.7, 7);
        assert_eq!(varied.mode, Mode::Product);
        assert_eq!(varied.position_temperature, 5.0);
        assert_eq!(varied.class_temperature, 0.7);
        assert_eq!(varied.seed, 7);
    }

    /// The voice gets the engine's params for both varieties, and the style instruction.
    #[test]
    fn the_voice_receives_the_params_and_the_instruct() {
        let dir = tempfile::tempdir().unwrap();
        let (api, _loads, seen) = engine_with(FakeVoice::new());
        api.load("k", None, 1.0, "auto").unwrap();

        let mut req = request(dir.path());
        req.preset.variety = 0.0;
        req.preset.instruct = Some("fısıltıyla söyle".into());
        assert_eq!(wait(&api, &api.render(&req).unwrap()).state, JobState::Done);
        let jobs = seen.lock().unwrap().clone();
        assert_eq!(jobs.len(), 2, "two parts");
        assert_eq!(jobs[0].params, part_params(4, 2.5, 0.0, 7));
        assert_eq!(jobs[0].instruct.as_deref(), Some("fısıltıyla söyle"));
        assert_eq!(jobs[1].instruct.as_deref(), Some("fısıltıyla söyle"));
        drop(jobs);

        let mut req = request(dir.path());
        req.preset.variety = 0.7;
        req.preset.instruct = None;
        assert_eq!(wait(&api, &api.render(&req).unwrap()).state, JobState::Done);
        let jobs = seen.lock().unwrap().clone();
        assert_eq!(jobs[2].params, part_params(4, 2.5, 0.7, 7));
        assert_eq!(jobs[2].instruct, None);
    }

    /// The app calls `load` before every render: the same model and adapter must not reload.
    #[test]
    fn a_second_load_of_the_same_model_keeps_the_model() {
        let (api, loads, _seen) = engine_with(FakeVoice::new());
        let adapter = std::path::PathBuf::from("tr2/checkpoint-6000");
        assert_eq!(wait(&api, &api.load("k", Some(adapter.to_str().unwrap()), 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(loads.load(Ordering::SeqCst), 1);

        assert_eq!(wait(&api, &api.load("k", Some(adapter.to_str().unwrap()), 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(loads.load(Ordering::SeqCst), 1, "the same model and adapter do not load again");

        // A different adapter reloads.
        assert_eq!(wait(&api, &api.load("k", Some("tr2/checkpoint-9000"), 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(loads.load(Ordering::SeqCst), 2, "a different adapter loads the model again");

        // A different model reloads too.
        assert_eq!(wait(&api, &api.load("other", Some("tr2/checkpoint-9000"), 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(loads.load(Ordering::SeqCst), 3);

        // An unload takes the model off the card, so the next load reads it again.
        api.unload().unwrap();
        assert_eq!(wait(&api, &api.load("other", Some("tr2/checkpoint-9000"), 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(loads.load(Ordering::SeqCst), 4, "a load after an unload reads the model");
    }

    #[test]
    fn the_load_warm_up_is_optional() {
        let fake = FakeVoice::new();
        let warm_ups = fake.warm_ups.clone();
        let api = engine(fake);
        api.set_warm_up(false);
        assert_eq!(wait(&api, &api.load("a", None, 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(warm_ups.load(Ordering::SeqCst), 0, "off skips the warm-up");

        api.set_warm_up(true);
        assert_eq!(wait(&api, &api.load("b", None, 1.0, "auto").unwrap()).state, JobState::Done);
        assert_eq!(warm_ups.load(Ordering::SeqCst), 1, "on runs one warm-up");
    }

    #[test]
    fn a_cancel_inside_a_part_keeps_the_parts_done() {
        let dir = tempfile::tempdir().unwrap();
        let mut fake = FakeVoice::new();
        fake.stop_at = Some(2);
        let api = engine(fake);
        api.load("k", None, 1.0, "auto").unwrap();
        let status = wait(&api, &api.render(&request(dir.path())).unwrap());
        assert_eq!(status.state, JobState::Cancelled);
        let result = status.render_result().expect("the parts done so far");
        assert_eq!(result.parts.len(), 1, "only the first part finished");
        assert!(dir.path().join("part_1.wav").is_file());
        assert!(!dir.path().join("part_2.wav").exists());
    }

    #[test]
    fn a_cancel_before_the_render_starts_renders_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let api = engine(FakeVoice::new());
        api.load("k", None, 1.0, "auto").unwrap();
        // A cancel of a waiting job marks it cancelled, so the worker skips it.
        let job = api.render(&request(dir.path())).unwrap();
        api.cancel(&job).unwrap();
        let status = wait(&api, &job);
        if status.state == JobState::Done {
            // The worker may have started before the cancel; then the parts are its own.
            assert!(status.render_result().is_some());
        } else {
            assert_eq!(status.state, JobState::Cancelled);
        }
    }

    #[test]
    fn a_failed_part_fails_the_job() {
        let dir = tempfile::tempdir().unwrap();
        let mut fake = FakeVoice::new();
        fake.fail_at = Some(1);
        let api = engine(fake);
        api.load("k", None, 1.0, "auto").unwrap();
        let status = wait(&api, &api.render(&request(dir.path())).unwrap());
        assert_eq!(status.state, JobState::Failed);
        assert!(status.error.unwrap().contains("out of memory"));
    }

    #[test]
    fn an_unload_frees_the_voice() {
        let api = engine(FakeVoice::new());
        api.load("k", None, 1.0, "auto").unwrap();
        assert!(api.health().unwrap().model_loaded);
        api.unload().unwrap();
        assert!(!api.health().unwrap().model_loaded);
        // A render after the unload fails in plain words instead of a panic.
        let dir = tempfile::tempdir().unwrap();
        let status = wait(&api, &api.render(&request(dir.path())).unwrap());
        assert_eq!(status.state, JobState::Failed);
        assert!(status.error.unwrap().contains("not loaded"));
    }

    #[test]
    fn an_unknown_job_is_a_plain_error() {
        let api = engine(FakeVoice::new());
        let err = api.job(&"local-99".to_string()).unwrap_err().to_string();
        assert!(err.contains("No such job"), "{err}");
        assert!(api.cancel(&"local-99".to_string()).is_err());
    }

    #[test]
    fn the_parts_report_their_progress() {
        let dir = tempfile::tempdir().unwrap();
        let mut fake = FakeVoice::new();
        fake.slow = true;
        let api = engine(fake);
        api.load("k", None, 1.0, "auto").unwrap();
        let job = api.render(&request(dir.path())).unwrap();
        let mut seen = Vec::new();
        let started = std::time::Instant::now();
        loop {
            let status = api.job(&job).unwrap();
            if let Some(&last) = seen.last() {
                assert!(status.progress >= last, "progress must not go back: {last} then {}", status.progress);
            }
            seen.push(status.progress);
            if status.state == JobState::Done {
                break;
            }
            assert!(started.elapsed() < std::time::Duration::from_secs(10));
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        assert!(seen.iter().any(|p| *p > 0.0 && *p < 1.0), "the progress moves between 0 and 1: {seen:?}");
    }

    #[test]
    fn the_counter_of_unloads_reaches_the_voice() {
        // The fake counts its unloads; the worker calls it once per unload command.
        let shared = Arc::new(Mutex::new(None::<Arc<AtomicUsize>>));
        let handle = shared.clone();
        let api = LocalEngine::start(move || {
            let counter = Arc::new(AtomicUsize::new(0));
            *handle.lock().unwrap() = Some(counter.clone());
            Ok(Box::new(CountingVoice { unloads: counter }) as Box<dyn LocalVoice>)
        });
        api.unload().unwrap();
        assert_eq!(shared.lock().unwrap().as_ref().unwrap().load(Ordering::SeqCst), 1);
    }

    struct CountingVoice {
        unloads: Arc<AtomicUsize>,
    }

    impl LocalVoice for CountingVoice {
        fn load(&mut self, _model: &str, _adapter: Option<&Path>, _adapter_scale: f32) -> Result<(), String> {
            Ok(())
        }

        fn prompt_from_clip(&mut self, _clip: &Path, _text: &str) -> Result<ClonePrompt, String> {
            Err("no prompt".into())
        }

        fn render(
            &mut self,
            _part: &PartJob,
            _prompt: Option<&ClonePrompt>,
            _progress: &mut dyn FnMut(usize, usize),
            _cancel: &AtomicBool,
        ) -> Result<Vec<f32>, RenderStop> {
            Ok(vec![0.0; 8])
        }

        fn unload(&mut self) {
            self.unloads.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// Cold, warm and reload-after-Whisper load times, cache off and cache on, median of three.
    ///
    ///     scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release \
    ///       --bin jeuvoice-app -- --ignored --nocapture --test-threads 1 the_load_times
    #[test]
    #[ignore = "needs the GPU and the main model; the adapter is used when its folder is there"]
    fn the_load_times_cold_warm_and_after_whisper() {
        use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

        struct Other(Arc<AtomicBool>);
        impl CardFamily for Other {
            fn family(&self) -> Family {
                Family::Whisper
            }
            fn holds_card(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }
            fn unload(&self) -> Result<(), String> {
                self.0.store(false, Ordering::SeqCst);
                Ok(())
            }
        }

        let dir =
            model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).expect("the main model folder");
        let adapter = std::env::var("JEUVOICE_LOAD_ADAPTER").ok().map(PathBuf::from).filter(|p| p.is_dir());
        let cache = app_data_dir().join("weights-cache");
        let data = app_data_dir();
        let start = |card: Arc<CardOwner>| {
            LocalEngine::start_with_card(
                || Ok(Box::new(RustVoice::new()) as Box<dyn LocalVoice>),
                Arc::new(Downloads::http(data.clone())),
                card,
            )
        };
        let model = dir.to_string_lossy().into_owned();
        let mut report: Vec<(String, Vec<f64>)> = Vec::new();
        for cache_on in [false, true] {
            // SAFETY: the test runs with --test-threads 1, so no other thread reads the env.
            unsafe { std::env::set_var("JEUVOICE_WEIGHT_CACHE", if cache_on { "1" } else { "0" }) };
            let mut cold = Vec::new();
            let mut warm = Vec::new();
            let mut after = Vec::new();
            for run in 0..3 {
                if cache_on {
                    let _ = std::fs::remove_dir_all(&cache);
                }
                let card = Arc::new(CardOwner::new(Vec::new()));
                let engine = start(card.clone());
                let t = std::time::Instant::now();
                engine.load_now(&model, adapter.as_deref(), 1.15).expect("the model loads");
                cold.push(t.elapsed().as_secs_f64());
                engine.unload().expect("the card is free");
                drop(engine);

                // Warm: the cache file exists, the host copy is empty.
                let card = Arc::new(CardOwner::new(Vec::new()));
                let engine = start(card.clone());
                let t = std::time::Instant::now();
                engine.load_now(&model, adapter.as_deref(), 1.15).expect("the model loads");
                warm.push(t.elapsed().as_secs_f64());

                // Another family takes the card, as Whisper does. The voice keeps a host copy.
                let whisper = Arc::new(Other(Arc::new(AtomicBool::new(true))));
                card.register(whisper.clone());
                card.acquire(Family::Whisper).expect("the voice lets go");
                let t = std::time::Instant::now();
                engine.load_now(&model, adapter.as_deref(), 1.15).expect("the model loads");
                after.push(t.elapsed().as_secs_f64());
                engine.unload().ok();
                let _ = whisper;
                eprintln!("run {run} cache_on {cache_on}: cold {:.2} s", cold.last().unwrap());
            }
            report.push((format!("cold, cache {}", if cache_on { "on" } else { "off" }), cold));
            report.push((format!("warm, cache {}", if cache_on { "on" } else { "off" }), warm));
            report.push((format!("after Whisper, cache {}", if cache_on { "on" } else { "off" }), after));
        }
        unsafe { std::env::remove_var("JEUVOICE_WEIGHT_CACHE") };
        for (name, mut values) in report {
            values.sort_by(f64::total_cmp);
            eprintln!("{name}: median {:.2} s, runs {:?}", values[1], values);
        }
    }

    /// The real model renders s1 and writes its part file. The prompt ids come from the
    /// engine fixture, so no encoder runs and the card holds one family.
    /// `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release --bin jeuvoice-app -- --ignored --nocapture the_real_voice_renders_s1`
    #[test]
    #[ignore = "needs the GPU, the main model and the text fixtures"]
    fn the_real_voice_renders_s1() {
        use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

        let dir =
            model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).expect("the main model folder");
        let api = LocalEngine::start(|| Ok(Box::new(RustVoice::new()) as Box<dyn LocalVoice>));
        let started = std::time::Instant::now();
        api.load_now(dir.to_string_lossy().as_ref(), None, 1.0).expect("the model loads");
        eprintln!("the model loads in {:.1} s", started.elapsed().as_secs_f64());

        let vectors = Path::new(env!("CARGO_MANIFEST_DIR")).join("../jeuvoice-omnivoice/tests/data/text_vectors.json");
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&vectors).expect("the text vectors")).expect("the vectors parse");
        let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s1").expect("s1");
        let text = script["text"].as_str().expect("the s1 text");
        let ref_text = data["ref_text"].as_str().unwrap_or("");
        let prompt_ids: Vec<i32> = script["prompt_ids"]
            .as_array()
            .expect("prompt rows")
            .iter()
            .flat_map(|row| row.as_array().expect("a row").iter().map(|v| v.as_i64().expect("an id") as i32))
            .collect();
        let prompt = ClonePrompt::new(prompt_ids, 0.1260, ref_text.to_string()).expect("a prompt");

        let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/local-engine-s1");
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).expect("the output folder");
        let prompt_path = out_dir.join("ref.bin");
        prompt.write(&prompt_path).expect("the prompt file");

        let mut preset = crate::services::engine_api::Preset { num_step: 32, guidance: 2.5, ..Default::default() };
        preset.ref_prompt = Some(prompt_path.to_string_lossy().into_owned());
        preset.ref_text = Some(ref_text.to_string());
        let req = RenderRequest {
            script: text.to_string(),
            paragraphs: None,
            preset,
            terms: Default::default(),
            base_seed: 1,
            part_overrides: HashMap::new(),
            out_dir: out_dir.clone(),
        };
        let started = std::time::Instant::now();
        let job = api.render(&req).expect("the render starts");
        let status = wait(&api, &job);
        let render_secs = started.elapsed().as_secs_f64();
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        let result = status.render_result().expect("a render result");
        assert_eq!(result.parts.len(), 1, "s1 is one part");
        let part = &result.parts[0];
        eprintln!("s1 renders in {render_secs:.2} s, {:.2} s of audio, {}", part.audio_s, part.file);
        assert!(Path::new(&part.file).is_file(), "{} is missing", part.file);
        assert!(part.file.ends_with("part_1.wav"), "{}", part.file);
        // The fixture is 8.49 s of audio; the post-process trims silence from the ends.
        assert!(part.audio_s > 6.0 && part.audio_s < 10.0, "the part is {:.2} s long", part.audio_s);
        assert_eq!(part.language, "tr");
        assert!(!part.text.is_empty(), "the part carries its text");

        api.unload().expect("the card is freed");
        assert!(!api.health().unwrap().model_loaded);
    }

    /// The real model renders s1 from the reference clip, with no prompt file. The worker must
    /// unload the voice, run the encoder, free the encoder and load the voice again. A second
    /// render checks that the voice is on the card again and that the swap repeats.
    /// `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release --bin jeuvoice-app -- --ignored --nocapture the_real_voice_renders_from_a_clip`
    #[test]
    #[ignore = "needs the GPU, the main model, the tokenizer weights and the prompt fixture"]
    fn the_real_voice_renders_from_a_clip() {
        use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

        crate::services::clone_prompt::register_card_family();
        let dir =
            model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).expect("the main model folder");
        let clip = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/prompt8.wav");
        assert!(clip.is_file(), "{} is missing", clip.display());
        let vectors = Path::new(env!("CARGO_MANIFEST_DIR")).join("../jeuvoice-omnivoice/tests/data/text_vectors.json");
        let data: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&vectors).expect("the text vectors")).expect("the vectors parse");
        let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s1").expect("s1");
        let text = script["text"].as_str().expect("the s1 text");
        let ref_text = data["ref_text"].as_str().unwrap_or("");

        let api = LocalEngine::start(|| Ok(Box::new(RustVoice::new()) as Box<dyn LocalVoice>));
        api.load_now(dir.to_string_lossy().as_ref(), None, 1.0).expect("the model loads");

        let out_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/local-engine-clip");
        let _ = std::fs::remove_dir_all(&out_dir);
        std::fs::create_dir_all(&out_dir).expect("the output folder");
        let mut preset = crate::services::engine_api::Preset { num_step: 32, guidance: 2.5, ..Default::default() };
        preset.ref_audio = Some(clip.to_string_lossy().into_owned());
        preset.ref_text = Some(ref_text.to_string());
        let req = RenderRequest {
            script: text.to_string(),
            paragraphs: None,
            preset,
            terms: Default::default(),
            base_seed: 1,
            part_overrides: HashMap::new(),
            out_dir: out_dir.clone(),
        };

        for round in 1..=2 {
            let started = std::time::Instant::now();
            let job = api.render(&req).expect("the render starts");
            let status = wait_for(&api, &job, std::time::Duration::from_secs(120));
            let secs = started.elapsed().as_secs_f64();
            assert_eq!(status.state, JobState::Done, "round {round}: {:?}", status.error);
            let result = status.render_result().expect("a render result");
            assert_eq!(result.parts.len(), 1, "s1 is one part");
            let part = &result.parts[0];
            eprintln!("round {round}: the clip render takes {secs:.2} s, {:.2} s of audio", part.audio_s);
            assert!(Path::new(&part.file).is_file(), "{} is missing", part.file);
            assert!(part.audio_s > 6.0 && part.audio_s < 10.0, "the part is {:.2} s long", part.audio_s);
            // After the render, the voice is on the card again and the encoder is not.
            assert!(api.health().unwrap().model_loaded, "round {round}: the voice is not loaded again");
            assert!(card::owner().holds(Family::Voice), "round {round}: the card holder");
            assert!(!jeuvoice_omnivoice::audio_encode::encoder_holds_card(), "round {round}: the encoder stays on the card");
        }

        api.unload().expect("the card is freed");
        assert!(!api.health().unwrap().model_loaded);
    }

    #[test]
    fn a_panicking_command_fails_the_job_and_frees_the_card() {
        let dir = tempfile::tempdir().unwrap();
        let card = Arc::new(CardOwner::new(Vec::new()));
        let mut fake = FakeVoice::new();
        fake.panic_at = Some(1);
        let (unloads, loads) = (fake.unloads.clone(), fake.loads.clone());
        let api = engine_on(card.clone(), fake);
        api.set_warm_up(false);
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        assert_eq!(wait(&api, &job).state, JobState::Done);
        assert!(card.holds(Family::Voice));

        let job = api.render(&request(dir.path())).unwrap();
        let status = wait(&api, &job);
        assert_eq!(status.state, JobState::Failed, "{:?}", status.error);
        let error = status.error.unwrap_or_default();
        assert!(error.contains("graphics card"), "a plain message: {error}");
        assert!(card.holders().is_empty(), "the card is free");
        assert_eq!(unloads.load(Ordering::SeqCst), 1, "the model went");
        assert!(!api.health().unwrap().model_loaded, "health says the model is not loaded");

        // The worker is alive: the next load and render run normally.
        let job = api.load("k2-fsa/OmniVoice", None, 1.0, "auto").unwrap();
        assert_eq!(wait(&api, &job).state, JobState::Done);
        assert_eq!(loads.load(Ordering::SeqCst), 2, "the model loads again");
    }

    #[test]
    fn releasing_the_card_keeps_the_host_copy() {
        let fake = FakeVoice::new();
        let (releases, unloads) = (fake.releases.clone(), fake.unloads.clone());
        let api = engine_on(Arc::new(CardOwner::new(Vec::new())), fake);
        api.release_card().unwrap();
        assert_eq!(releases.load(Ordering::SeqCst), 1, "the keep-host path ran");
        assert_eq!(unloads.load(Ordering::SeqCst), 0, "the host copy was not dropped");
        assert!(!api.health().unwrap().model_loaded, "the card is free");
    }

    #[test]
    fn the_finished_jobs_are_pruned() {
        let mut table = Table::default();
        for _ in 0..(JOB_CAP + 10) {
            let (id, _) = table.add(JobState::Waiting);
            table.update(&id, |s| s.state = JobState::Done);
        }
        assert_eq!(table.jobs.len(), JOB_CAP, "the table keeps its cap");
        assert!(table.jobs.values().all(|s| s.state == JobState::Done), "only finished rows are dropped");
        assert_eq!(table.cancel.len(), JOB_CAP, "the cancel flags go with their jobs");
    }

    #[test]
    fn a_dead_worker_is_not_ready() {
        let api = engine_on(Arc::new(CardOwner::new(Vec::new())), FakeVoice::new());
        assert!(api.health().unwrap().ok, "a live worker is ready");
        api.tx.send(Command::Stop).unwrap();
        api.worker.lock().unwrap().take().expect("the worker handle").join().expect("the worker ends");
        assert_eq!(api.health().unwrap_err(), EngineError::Stopped, "a dead worker is not ready");
    }
}
