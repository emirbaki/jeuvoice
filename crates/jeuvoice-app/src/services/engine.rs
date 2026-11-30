//! The voice engine as the app sees it: off until the Voice tab needs it.
//!
//! `ensure_started` returns at once; the start runs on a worker and wakes the window.
//! While the engine holds OmniVoice on CUDA on a card under 8 GB, Whisper runs on
//! the CPU ([`whisper_must_use_cpu`]).

use std::sync::{Arc, Mutex};

use jeuvoice_engine_client::{EngineApi, EngineConfig, EngineError, EngineProcess, Health, JobId, JobStatus, RenderRequest};
use rune::Waker;

/// What the engine is doing now.
#[derive(Clone, Debug, PartialEq)]
pub enum EngineState {
    Off,
    Starting,
    Ready(Health),
    Failed(String),
}

impl Default for EngineState {
    fn default() -> Self {
        Self::Off
    }
}

/// Whisper must run on the CPU: the engine holds OmniVoice on CUDA on a small card.
pub fn whisper_must_use_cpu(engine: &EngineState) -> bool {
    match engine {
        EngineState::Ready(h) => h.device == "cuda" && h.model_loaded && h.vram_total_gb.is_some_and(|g| g < 8.0),
        _ => false,
    }
}

/// Starts the engine process for a Transcribe batch when Whisper needs the whole GPU:
/// the engine is Ready on CUDA with under 8 GB of VRAM and no Voice job runs.
/// Best effort: a refused unload never stops the batch.
pub fn unload_for_transcribe(api: Option<&dyn EngineApi>, engine: &EngineState, voice_busy: bool) -> bool {
    if voice_busy || !whisper_must_use_cpu(engine) {
        return false;
    }
    let Some(api) = api else { return false };
    api.unload().is_ok()
}

/// The state for a started engine: Ready, or Failed when it is from another
/// JeuVoice version (Settings then offers Repair).
pub fn state_for_health(health: Health) -> EngineState {
    match crate::version::check_engine_version(&health.version) {
        Ok(()) => EngineState::Ready(health),
        Err(message) => EngineState::Failed(message),
    }
}

/// True when the app asks for the Rust voice engine. It is the default.
///
/// `JEUVOICE_RUST_VOICE=0` (or `false`) forces the Python engine, for a machine that still
/// has it. `=1` stays accepted, as an explicit ask for the Rust engine.
pub fn rust_voice_requested(value: Option<&str>) -> bool {
    !matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0") | Some("false"))
}

/// True when this build can render with the Rust models. Without the GPU kernels only the
/// Python engine can render, and setup says that this build has no voice engine.
pub fn rust_voice_built() -> bool {
    cfg!(feature = "cuda-kernels")
}

/// Which engine the app calls now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// The Rust models, in this process.
    Local,
    /// The Python engine process.
    Python,
}

/// Pick the engine for the app: the Rust one when it is asked for and built, else the Python
/// one. `local` is called only when the request asks for it. The Rust path is the default, so
/// a machine with no Python process renders with the Rust engine alone.
pub fn pick_engine(
    requested: bool,
    local: impl FnOnce() -> Option<Arc<dyn EngineApi>>,
    python: Option<Arc<dyn EngineApi>>,
    target: Arc<Mutex<Target>>,
) -> Option<Arc<dyn EngineApi>> {
    let local = if requested { local() } else { None };
    match (local, python) {
        (Some(local), Some(python)) => Some(Arc::new(Fallback::with_decision(local, python, target))),
        (Some(local), None) => Some(local),
        (None, python) => python,
    }
}

/// The Rust engine in front of the Python engine.
///
/// The app calls `load` before every render. The wrapper waits for the Rust load at that
/// point, so a failure is known before the render starts: every later call goes to the
/// Python engine. A good load keeps the Rust engine for the rest of the run.
pub struct Fallback {
    local: Arc<dyn EngineApi>,
    python: Arc<dyn EngineApi>,
    target: Arc<Mutex<Target>>,
    /// The card owner. The Python engine is not one of its families, so the switch frees the
    /// card before a Python load.
    card: Arc<crate::services::card::CardOwner>,
}

impl Fallback {
    pub fn new(local: Arc<dyn EngineApi>, python: Arc<dyn EngineApi>) -> Self {
        Self::with_decision(local, python, Arc::new(Mutex::new(Target::Local)))
    }

    pub fn with_decision(local: Arc<dyn EngineApi>, python: Arc<dyn EngineApi>, target: Arc<Mutex<Target>>) -> Self {
        Self::with_card(local, python, target, crate::services::card::owner().clone())
    }

    /// As `with_decision`, under the given card owner. A test passes its own owner.
    pub fn with_card(
        local: Arc<dyn EngineApi>,
        python: Arc<dyn EngineApi>,
        target: Arc<Mutex<Target>>,
        card: Arc<crate::services::card::CardOwner>,
    ) -> Self {
        Self { local, python, target, card }
    }

    /// The engine in use. A test reads it.
    pub fn target(&self) -> Target {
        *self.target.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// True when the Rust engine runs.
    fn is_local(&self) -> bool {
        self.target() == Target::Local
    }

    /// The Rust load failed: the Python engine takes every later call.
    fn use_python(&self, why: EngineError) {
        eprintln!("the Rust voice engine did not load, so the Python engine runs: {why}");
        *self.target.lock().unwrap_or_else(|e| e.into_inner()) = Target::Python;
        // The card must not stay half full from the failed load.
        let _ = self.local.unload();
    }
}

/// The load limit of the switch: the model takes about 25 s, so 120 s means a stuck load.
const LOAD_LIMIT: std::time::Duration = std::time::Duration::from_secs(120);

/// Wait for a job of the Rust engine, because the switch must know whether the load works.
fn wait_done(api: &dyn EngineApi, job: &JobId) -> Result<(), EngineError> {
    let started = std::time::Instant::now();
    loop {
        let status = api.job(job)?;
        match status.state {
            jeuvoice_engine_client::JobState::Done => return Ok(()),
            jeuvoice_engine_client::JobState::Failed | jeuvoice_engine_client::JobState::Cancelled => {
                return Err(EngineError::Failed(status.error.unwrap_or_else(|| "The voice model did not load.".into())));
            }
            _ => {}
        }
        if started.elapsed() > LOAD_LIMIT {
            return Err(EngineError::Failed("The voice model did not load in time. Try again.".into()));
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

impl EngineApi for Fallback {
    fn health(&self) -> Result<Health, EngineError> {
        if self.is_local() { self.local.health() } else { self.python.health() }
    }

    /// Every load tries the Rust engine first. One failure (a busy card, for example) sends this
    /// load to the Python engine, and the next load tries the Rust engine again.
    fn load(&self, model: &str, adapter_dir: Option<&str>, device: &str) -> Result<JobId, EngineError> {
        let was_python = !self.is_local();
        match self.local.load(model, adapter_dir, device) {
            Ok(job) => match wait_done(self.local.as_ref(), &job) {
                Ok(()) => {
                    *self.target.lock().unwrap_or_else(|e| e.into_inner()) = Target::Local;
                    if was_python {
                        // The Python engine held the card for the last renders. Free it.
                        let _ = self.python.unload();
                    }
                    return Ok(job);
                }
                Err(e) => self.use_python(e),
            },
            Err(e) => self.use_python(e),
        }
        // The Python engine is outside the card owner's rule: free the card for it first, so
        // Whisper and the encoder do not stay beside its model.
        self.card.acquire(crate::services::card::Family::Voice).map_err(EngineError::Failed)?;
        self.python.load(model, adapter_dir, device)
    }

    fn unload(&self) -> Result<(), EngineError> {
        // Both engines drop their model: the card is one, and a later load must find it free.
        let local = self.local.unload();
        let python = self.python.unload();
        local.and(python)
    }

    fn render(&self, req: &RenderRequest) -> Result<JobId, EngineError> {
        if self.is_local() { self.local.render(req) } else { self.python.render(req) }
    }

    fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
        // The Rust engine names its jobs `local-<n>`, the Python one numbers its own.
        if id.starts_with("local-") { self.local.job(id) } else { self.python.job(id) }
    }

    fn cancel(&self, id: &JobId) -> Result<(), EngineError> {
        if id.starts_with("local-") { self.local.cancel(id) } else { self.python.cancel(id) }
    }

    fn fetch_adapter(&self, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<std::path::PathBuf, EngineError> {
        // The Rust engine downloads first when it is in use. A failed Rust download tries the
        // Python engine, so a machine that still has it keeps working.
        if self.is_local() {
            return match self.local.fetch_adapter(repo, subfolder, token) {
                Ok(path) => Ok(path),
                Err(rust) => self.python.fetch_adapter(repo, subfolder, token).map_err(|_| rust),
            };
        }
        self.python.fetch_adapter(repo, subfolder, token)
    }
}

/// Starts, watches and restarts the engine process.
pub struct EngineService {
    state: Arc<Mutex<EngineState>>,
    // The process and its config: the Voice tab (Plan 2) starts and restarts it.
    #[allow(dead_code)]
    process: Arc<Mutex<Option<EngineProcess>>>,
    #[allow(dead_code)]
    config: Option<EngineConfig>,
    /// The folders this service runs from (Task 3 setup reads these).
    #[allow(dead_code)]
    paths: crate::runtime_paths::RuntimePaths,
    waker: Waker,
    /// No supported graphics card: the engine refuses to start (CPU mode).
    gpu_missing: bool,
    /// True when this build has the Rust voice engine and the environment does not force the
    /// Python engine.
    rust_voice: bool,
    /// The Rust engine, built on the first render that needs it.
    local: Mutex<Option<Arc<dyn EngineApi>>>,
    /// Which engine the switch uses. A failed Rust load sends that load to the Python engine,
    /// and the next load tries the Rust engine again.
    target: Arc<Mutex<Target>>,
    /// A test double that answers instead of the process (tests only).
    #[cfg(test)]
    test_api: Option<Arc<dyn EngineApi>>,
}

impl EngineService {
    /// Off. Pass the engine folders; `None` when they are unknown (tests).
    /// Task 3 constructs from paths instead.
    #[allow(dead_code)]
    pub fn new(config: Option<EngineConfig>, waker: Waker) -> Self {
        Self::from_paths(crate::runtime_paths::detect(), config, waker)
    }

    /// Off with known folders; the config starts the process, the paths locate it.
    pub fn from_paths(paths: crate::runtime_paths::RuntimePaths, config: Option<EngineConfig>, waker: Waker) -> Self {
        Self {
            state: Arc::new(Mutex::new(EngineState::Off)),
            process: Arc::new(Mutex::new(None)),
            config,
            paths,
            waker,
            gpu_missing: false,
            rust_voice: rust_voice_built() && rust_voice_requested(std::env::var("JEUVOICE_RUST_VOICE").ok().as_deref()),
            local: Mutex::new(None),
            target: Arc::new(Mutex::new(Target::Local)),
            #[cfg(test)]
            test_api: None,
        }
    }

    /// The folders this service runs from (the setup flow in Plan 4 reads these).
    /// Task 3 is its first reader.
    #[allow(dead_code)]
    pub(crate) fn paths(&self) -> &crate::runtime_paths::RuntimePaths {
        &self.paths
    }

    /// Point at a newly installed engine; setup just made the env python.
    pub(crate) fn set_config(&mut self, config: Option<EngineConfig>) {
        self.config = config;
    }

    /// The GPU probe found no supported card. The engine then refuses to start.
    pub fn set_gpu_missing(&mut self, missing: bool) {
        self.gpu_missing = missing;
    }

    /// In CPU mode, fail with the plain text instead of starting. True when refused.
    fn refuse_without_gpu(&mut self) -> bool {
        if !self.gpu_missing {
            return false;
        }
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) =
            EngineState::Failed(crate::services::gpu::no_gpu_engine().into());
        (self.waker)();
        true
    }

    pub fn state(&self) -> EngineState {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn set_waker(&mut self, waker: Waker) {
        self.waker = waker;
    }

    /// The engine API for a Voice render. `None` until the engine is ready.
    ///
    /// With the GPU kernels the Rust engine runs in this process and the Python engine is the
    /// fallback when its load fails. `JEUVOICE_RUST_VOICE=0` forces the Python engine.
    pub fn api(&self) -> Option<Arc<dyn EngineApi>> {
        #[cfg(test)]
        if let Some(api) = self.test_api.as_ref() {
            return Some(api.clone());
        }
        let python = self.process.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|p| Arc::new(p.api()) as Arc<dyn EngineApi>);
        pick_engine(self.rust_voice, || self.local_api(), python, self.target.clone())
    }

    /// The Rust engine, built once. A build that fails to start leaves the Python engine.
    fn local_api(&self) -> Option<Arc<dyn EngineApi>> {
        #[cfg(feature = "cuda-kernels")]
        {
            let mut slot = self.local.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                match crate::services::local_engine::rust_engine() {
                    Ok(api) => *slot = Some(api),
                    Err(e) => eprintln!("the Rust voice engine did not start: {e}"),
                }
            }
            return slot.clone();
        }
        #[cfg(not(feature = "cuda-kernels"))]
        {
            None
        }
    }

    /// Point the service at a test double (tests only).
    #[cfg(test)]
    pub fn set_test_api(&mut self, api: Arc<dyn EngineApi>) {
        self.test_api = Some(api);
    }

    /// Set the state directly (tests only).
    #[cfg(test)]
    pub fn set_state_for_tests(&mut self, state: EngineState) {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = state;
    }

    /// Start the engine unless it runs or starts already. Never blocks the UI thread.
    /// The Voice tab (Plan 2) uses this; until then it stays unused.
    #[allow(dead_code)]
    pub fn ensure_started(&mut self) {
        if !matches!(*self.state.lock().unwrap_or_else(|e| e.into_inner()), EngineState::Off | EngineState::Failed(_)) {
            return;
        }
        if self.refuse_without_gpu() {
            return;
        }
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = EngineState::Starting;
        let (state, process, waker, config) =
            (self.state.clone(), self.process.clone(), self.waker.clone(), self.config.clone());
        std::thread::spawn(move || Self::start_on_worker(state, process, waker, config));
    }

    /// Stop what runs and start again. The stop and the start run on a worker; the
    /// state goes to Starting at once. The Voice tab (Plan 2) uses this.
    #[allow(dead_code)]
    pub fn restart(&mut self) {
        if self.refuse_without_gpu() {
            return;
        }
        let proc = self.process.lock().unwrap_or_else(|e| e.into_inner()).take();
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = EngineState::Starting;
        let (state, process, waker, config) =
            (self.state.clone(), self.process.clone(), self.waker.clone(), self.config.clone());
        std::thread::spawn(move || {
            if let Some(proc) = proc {
                proc.stop();
            }
            Self::start_on_worker(state, process, waker, config);
        });
    }

    fn start_on_worker(
        state: Arc<Mutex<EngineState>>,
        process: Arc<Mutex<Option<EngineProcess>>>,
        waker: Waker,
        config: Option<EngineConfig>,
    ) {
        let Some(cfg) = config else {
            *state.lock().unwrap_or_else(|e| e.into_inner()) =
                EngineState::Failed(crate::i18n::tr!("The voice engine is not installed yet.", "Ses motoru henüz kurulmadı.").into());
            waker();
            return;
        };
        let outcome: Result<(EngineProcess, Health), EngineError> = (|| {
            let proc = EngineProcess::start(&cfg)?;
            let health = proc.api().health()?;
            Ok((proc, health))
        })();
        match outcome {
            Ok((proc, health)) => {
                let next = state_for_health(health);
                if matches!(next, EngineState::Ready(_)) {
                    *process.lock().unwrap_or_else(|e| e.into_inner()) = Some(proc);
                } else {
                    // An engine from another version must not take jobs.
                    proc.stop();
                }
                *state.lock().unwrap_or_else(|e| e.into_inner()) = next;
            }
            Err(e) => {
                *state.lock().unwrap_or_else(|e| e.into_inner()) = EngineState::Failed(e.to_string());
            }
        }
        waker();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jeuvoice_engine_client::JobState;

    fn health(version: &str) -> Health {
        Health {
            ok: true,
            backend: "omnivoice".into(),
            device: "cuda".into(),
            vram_total_gb: Some(12.0),
            model_loaded: false,
            version: version.into(),
        }
    }

    #[test]
    fn without_a_gpu_the_engine_refuses_to_start() {
        let mut svc = EngineService::from_paths(crate::runtime_paths::detect(), None, std::sync::Arc::new(|| {}));
        svc.set_gpu_missing(true);
        svc.ensure_started();
        assert_eq!(svc.state(), EngineState::Failed(crate::services::gpu::no_gpu_engine().into()));
        svc.restart();
        assert_eq!(svc.state(), EngineState::Failed(crate::services::gpu::no_gpu_engine().into()));
    }

    #[test]
    fn an_engine_from_another_version_is_refused() {
        let state = state_for_health(health("0.0.9"));
        assert_eq!(
            state,
            EngineState::Failed("The voice engine is from another JeuVoice version. Click Repair.".into())
        );
        let ok = health(crate::version::ENGINE_VERSION);
        assert_eq!(state_for_health(ok.clone()), EngineState::Ready(ok));
    }

    #[test]
    fn small_cuda_engine_forces_cpu_whisper() {
        let ready = |device: &str, loaded: bool, vram: Option<f64>| EngineState::Ready(Health {
            ok: true,
            backend: "omnivoice".into(),
            device: device.into(),
            vram_total_gb: vram,
            model_loaded: loaded,
            version: "test".into(),
        });
        assert!(whisper_must_use_cpu(&ready("cuda", true, Some(4.0))));
        assert!(!whisper_must_use_cpu(&ready("cuda", true, Some(16.0))), "big card shares the GPU");
        assert!(!whisper_must_use_cpu(&ready("cuda", true, None)), "unknown memory shares the GPU");
        assert!(!whisper_must_use_cpu(&ready("cuda", false, Some(4.0))), "nothing loaded shares the GPU");
        assert!(!whisper_must_use_cpu(&ready("cpu", true, Some(4.0))));
        assert!(!whisper_must_use_cpu(&ready("mps", true, Some(4.0))));
        for off in [EngineState::Off, EngineState::Starting, EngineState::Failed("x".into())] {
            assert!(!whisper_must_use_cpu(&off));
        }
    }

    /// Counts engine calls, so a test can tell unloads from loads.
    struct Counting {
        inner: jeuvoice_engine_client::FakeEngineApi,
        unloads: std::sync::atomic::AtomicUsize,
        loads: std::sync::atomic::AtomicUsize,
    }

    impl EngineApi for Counting {
        fn health(&self) -> Result<Health, EngineError> {
            self.inner.health()
        }
        fn load(&self, m: &str, a: Option<&str>, d: &str) -> Result<JobId, EngineError> {
            self.loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.load(m, a, d)
        }
        fn unload(&self) -> Result<(), EngineError> {
            self.unloads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.unload()
        }
        fn render(&self, r: &RenderRequest) -> Result<JobId, EngineError> {
            self.inner.render(r)
        }
        fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
            self.inner.job(id)
        }
        fn cancel(&self, id: &JobId) -> Result<(), EngineError> {
            self.inner.cancel(id)
        }
        fn fetch_adapter(&self, r: &str, s: Option<&str>, t: Option<&str>) -> Result<std::path::PathBuf, EngineError> {
            self.inner.fetch_adapter(r, s, t)
        }
    }

    fn small_cuda() -> EngineState {
        EngineState::Ready(Health {
            ok: true,
            backend: "omnivoice".into(),
            device: "cuda".into(),
            vram_total_gb: Some(4.0),
            model_loaded: true,
            version: "test".into(),
        })
    }

    #[test]
    fn transcribe_batch_unloads_a_small_cuda_engine() {
        let engine = Arc::new(Counting {
            inner: jeuvoice_engine_client::FakeEngineApi::new(),
            unloads: Default::default(),
            loads: Default::default(),
        });
        // A Transcribe batch starts while no Voice job runs: the engine unloads.
        assert!(unload_for_transcribe(Some(engine.as_ref()), &small_cuda(), false));
        assert_eq!(engine.unloads.load(std::sync::atomic::Ordering::SeqCst), 1);
        // The next Voice job loads the model again.
        engine.load("k2-fsa/OmniVoice", None, "auto").unwrap();
        assert_eq!(engine.loads.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    fn no_unload_while_voice_runs_or_big_cards() {
        let engine = Arc::new(Counting {
            inner: jeuvoice_engine_client::FakeEngineApi::new(),
            unloads: Default::default(),
            loads: Default::default(),
        });
        let big = EngineState::Ready(Health {
            ok: true,
            backend: "omnivoice".into(),
            device: "cuda".into(),
            vram_total_gb: Some(16.0),
            model_loaded: true,
            version: "test".into(),
        });
        assert!(!unload_for_transcribe(Some(engine.as_ref()), &small_cuda(), true), "a Voice job runs");
        assert!(!unload_for_transcribe(Some(engine.as_ref()), &big, false), "a big card shares the GPU");
        assert!(!unload_for_transcribe(Some(engine.as_ref()), &EngineState::Off, false));
        assert!(!unload_for_transcribe(None, &small_cuda(), false), "no engine, nothing to unload");
        assert_eq!(engine.unloads.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    /// One engine double: it counts the calls and can fail its load job.
    struct Stub {
        name: &'static str,
        loads: std::sync::atomic::AtomicUsize,
        renders: std::sync::atomic::AtomicUsize,
        unloads: std::sync::atomic::AtomicUsize,
        load_fails: bool,
    }

    impl Stub {
        fn new(name: &'static str, load_fails: bool) -> Arc<Self> {
            Arc::new(Self {
                name,
                loads: Default::default(),
                renders: Default::default(),
                unloads: Default::default(),
                load_fails,
            })
        }

        fn count(c: &std::sync::atomic::AtomicUsize) -> usize {
            c.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl EngineApi for Stub {
        fn health(&self) -> Result<Health, EngineError> {
            Ok(Health {
                ok: true,
                backend: self.name.into(),
                device: "cuda".into(),
                vram_total_gb: Some(4.0),
                model_loaded: false,
                version: crate::version::ENGINE_VERSION.into(),
            })
        }

        fn load(&self, _model: &str, _adapter: Option<&str>, _device: &str) -> Result<JobId, EngineError> {
            self.loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(format!("{}-load", self.name))
        }

        fn unload(&self) -> Result<(), EngineError> {
            self.unloads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }

        fn render(&self, _req: &RenderRequest) -> Result<JobId, EngineError> {
            self.renders.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(format!("{}-render", self.name))
        }

        fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
            if self.load_fails && id.ends_with("-load") {
                return Ok(JobStatus {
                    state: JobState::Failed,
                    progress: 0.0,
                    message: String::new(),
                    result: None,
                    error: Some("The model folder is not there.".into()),
                });
            }
            Ok(JobStatus { state: JobState::Done, progress: 1.0, message: String::new(), result: None, error: None })
        }

        fn cancel(&self, _id: &JobId) -> Result<(), EngineError> {
            Ok(())
        }

        fn fetch_adapter(&self, _repo: &str, _subfolder: Option<&str>, _token: Option<&str>) -> Result<std::path::PathBuf, EngineError> {
            Err(EngineError::Failed("This engine cannot download a model.".into()))
        }
    }

    /// One engine double for the adapter route: it answers a download or fails it.
    struct FetchStub {
        inner: jeuvoice_engine_client::FakeEngineApi,
        answer: &'static str,
        works: bool,
    }

    impl EngineApi for FetchStub {
        fn health(&self) -> Result<Health, EngineError> {
            self.inner.health()
        }
        fn load(&self, m: &str, a: Option<&str>, d: &str) -> Result<JobId, EngineError> {
            self.inner.load(m, a, d)
        }
        fn unload(&self) -> Result<(), EngineError> {
            self.inner.unload()
        }
        fn render(&self, r: &RenderRequest) -> Result<JobId, EngineError> {
            self.inner.render(r)
        }
        fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
            self.inner.job(id)
        }
        fn cancel(&self, id: &JobId) -> Result<(), EngineError> {
            self.inner.cancel(id)
        }
        fn fetch_adapter(&self, _repo: &str, _subfolder: Option<&str>, _token: Option<&str>) -> Result<std::path::PathBuf, EngineError> {
            if self.works {
                Ok(std::path::PathBuf::from(self.answer))
            } else {
                Err(EngineError::Failed(format!("{} cannot download.", self.answer)))
            }
        }
    }

    #[test]
    fn the_rust_download_runs_first_and_python_covers_a_failure() {
        let local = Arc::new(FetchStub { inner: jeuvoice_engine_client::FakeEngineApi::new(), answer: "local", works: true });
        let python = Arc::new(FetchStub { inner: jeuvoice_engine_client::FakeEngineApi::new(), answer: "python", works: true });
        let fallback = Fallback::new(local.clone(), python.clone());
        assert_eq!(fallback.fetch_adapter("r", None, None).unwrap(), std::path::PathBuf::from("local"));

        let local = Arc::new(FetchStub { inner: jeuvoice_engine_client::FakeEngineApi::new(), answer: "local", works: false });
        let fallback = Fallback::new(local, python.clone());
        assert_eq!(fallback.fetch_adapter("r", None, None).unwrap(), std::path::PathBuf::from("python"));

        let python = Arc::new(FetchStub { inner: jeuvoice_engine_client::FakeEngineApi::new(), answer: "python", works: false });
        let local = Arc::new(FetchStub { inner: jeuvoice_engine_client::FakeEngineApi::new(), answer: "local", works: false });
        let err = Fallback::new(local, python).fetch_adapter("r", None, None).unwrap_err().to_string();
        assert!(err.contains("local cannot download"), "{err}");
    }

    fn decision() -> Arc<Mutex<Target>> {
        Arc::new(Mutex::new(Target::Local))
    }

    fn request() -> RenderRequest {
        RenderRequest {
            script: "Bir cümle.".into(),
            paragraphs: None,
            preset: Default::default(),
            terms: Default::default(),
            base_seed: 1,
            part_overrides: Default::default(),
            out_dir: std::env::temp_dir(),
        }
    }

    /// The Rust voice is the default. Only `0` or `false` asks for the Python engine.
    #[test]
    fn only_the_value_zero_turns_the_rust_voice_off() {
        assert!(rust_voice_requested(None), "the Rust voice is the default");
        assert!(rust_voice_requested(Some("1")), "the old value stays accepted");
        assert!(rust_voice_requested(Some("true")));
        assert!(!rust_voice_requested(Some("0")), "0 forces the Python engine");
        assert!(!rust_voice_requested(Some("false")));
    }

    /// Case one: no variable. The Rust engine is built, loads and renders. The Python engine
    /// waits.
    #[test]
    fn without_the_variable_the_rust_engine_runs() {
        let local = Stub::new("local", false);
        let python = Stub::new("python", false);
        let engine = pick_engine(
            rust_voice_requested(None),
            || Some(local.clone() as Arc<dyn EngineApi>),
            Some(python.clone()),
            decision(),
        )
        .expect("an engine");
        let job = engine.load("k2-fsa/OmniVoice", None, "auto").expect("the Rust load works");
        assert!(job.starts_with("local-"), "{job}");
        engine.render(&request()).unwrap();
        assert_eq!(Stub::count(&local.renders), 1, "the Rust engine renders");
        assert_eq!(Stub::count(&python.renders), 0, "the Python engine waits");
        assert_eq!(Stub::count(&python.loads), 0);
    }

    /// Case two: the variable `1` and a good load. The Rust engine renders and the Python
    /// engine waits.
    #[test]
    fn the_variable_with_a_good_load_uses_the_rust_engine() {
        let local = Stub::new("local", false);
        let python = Stub::new("python", false);
        let engine = pick_engine(
            rust_voice_requested(Some("1")),
            || Some(local.clone() as Arc<dyn EngineApi>),
            Some(python.clone()),
            decision(),
        )
        .expect("an engine");

        let job = engine.load("k2-fsa/OmniVoice", None, "auto").expect("the Rust load works");
        assert!(job.starts_with("local-"), "{job}");
        engine.render(&request()).unwrap();
        assert_eq!(Stub::count(&local.renders), 1, "the Rust engine renders");
        assert_eq!(Stub::count(&python.renders), 0, "the Python engine waits");
        assert_eq!(Stub::count(&python.loads), 0);
    }

    /// Case three: the default and a failed load. The Python engine takes over and the
    /// half-loaded Rust engine lets go of the card.
    #[test]
    fn a_failed_rust_load_falls_back_to_python() {
        let local = Stub::new("local", true);
        let python = Stub::new("python", false);
        let target = decision();
        let engine = pick_engine(
            rust_voice_requested(None),
            || Some(local.clone() as Arc<dyn EngineApi>),
            Some(python.clone()),
            target.clone(),
        )
        .expect("an engine");

        let job = engine.load("k2-fsa/OmniVoice", None, "auto").expect("the Python load works");
        assert!(job.starts_with("python-"), "{job}");
        assert_eq!(*target.lock().unwrap(), Target::Python);
        assert_eq!(Stub::count(&local.unloads), 1, "the Rust engine frees the card");
        engine.render(&request()).unwrap();
        assert_eq!(Stub::count(&python.renders), 1, "the Python engine renders");
        assert_eq!(Stub::count(&local.renders), 0);
        // The next load tries the Rust engine again: one failure (a busy card, for example)
        // must not keep the Python engine for the rest of the run.
        engine.load("k2-fsa/OmniVoice", None, "auto").unwrap();
        assert_eq!(Stub::count(&local.loads), 2, "the Rust engine is tried again on the next load");
    }

    /// An engine whose first load fails and whose later loads work, as a card that is busy for
    /// a moment does.
    struct Flaky {
        loads: std::sync::atomic::AtomicUsize,
    }

    impl EngineApi for Flaky {
        fn health(&self) -> Result<Health, EngineError> {
            Stub::new("local", false).health()
        }
        fn load(&self, _m: &str, _a: Option<&str>, _d: &str) -> Result<JobId, EngineError> {
            let n = self.loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(format!("local-load-{n}"))
        }
        fn unload(&self) -> Result<(), EngineError> {
            Ok(())
        }
        fn render(&self, _r: &RenderRequest) -> Result<JobId, EngineError> {
            Ok("local-render".into())
        }
        fn job(&self, id: &JobId) -> Result<JobStatus, EngineError> {
            let failed = id == "local-load-0";
            Ok(JobStatus {
                state: if failed { JobState::Failed } else { JobState::Done },
                progress: 1.0,
                message: String::new(),
                result: None,
                error: failed.then(|| "The graphics card is busy.".to_string()),
            })
        }
        fn cancel(&self, _id: &JobId) -> Result<(), EngineError> {
            Ok(())
        }
        fn fetch_adapter(&self, _r: &str, _s: Option<&str>, _t: Option<&str>) -> Result<std::path::PathBuf, EngineError> {
            Err(EngineError::Failed("no".into()))
        }
    }

    #[test]
    fn a_later_good_rust_load_moves_back_from_python() {
        let local = Arc::new(Flaky { loads: Default::default() });
        let python = Stub::new("python", false);
        let target = decision();
        let card = Arc::new(crate::services::card::CardOwner::new(Vec::new()));
        let engine = Fallback::with_card(local.clone(), python.clone(), target.clone(), card);
        assert!(engine.load("m", None, "auto").unwrap().starts_with("python-"), "the first load falls back");
        assert_eq!(*target.lock().unwrap(), Target::Python);
        let job = engine.load("m", None, "auto").unwrap();
        assert!(job.starts_with("local-"), "the second load must use the Rust engine: {job}");
        assert_eq!(*target.lock().unwrap(), Target::Local);
        assert_eq!(Stub::count(&python.unloads), 1, "the Python engine frees the card for the Rust one");
    }

    /// A family that holds the card until the owner unloads it.
    struct Held(std::sync::atomic::AtomicBool, crate::services::card::Family);

    impl crate::services::card::CardFamily for Held {
        fn family(&self) -> crate::services::card::Family {
            self.1
        }
        fn holds_card(&self) -> bool {
            self.0.load(std::sync::atomic::Ordering::SeqCst)
        }
        fn unload(&self) -> Result<(), String> {
            self.0.store(false, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        }
    }

    #[test]
    fn a_python_load_frees_the_card_first() {
        // The Python engine is not a card family, so the switch frees the card for it: Whisper
        // and the encoder unload before its 2 GB model loads.
        use crate::services::card::{CardFamily, CardOwner, Family};
        let whisper = Arc::new(Held(true.into(), Family::Whisper));
        let encoder = Arc::new(Held(true.into(), Family::Encoder));
        let card = Arc::new(CardOwner::new(vec![whisper.clone(), encoder.clone()]));
        let engine = Fallback::with_card(Stub::new("local", true), Stub::new("python", false), decision(), card.clone());
        engine.load("m", None, "auto").unwrap();
        assert!(!whisper.holds_card(), "Whisper stays on the card beside the Python engine");
        assert!(!encoder.holds_card(), "the encoder stays on the card beside the Python engine");
        assert_eq!(card.holder(), Some(Family::Voice));
    }

    /// A machine with no Python engine at all: the Rust path answers alone, also when its
    /// load fails. The app then uses the Rust failure message.
    #[test]
    fn the_rust_engine_renders_without_the_python_process() {
        let local = Stub::new("local", false);
        let engine = pick_engine(rust_voice_requested(None), || Some(local.clone() as Arc<dyn EngineApi>), None, decision())
            .expect("an engine");
        assert_eq!(engine.health().unwrap().backend, "local");
        let job = engine.load("k2-fsa/OmniVoice", None, "auto").expect("the Rust load works");
        assert!(job.starts_with("local-"), "{job}");
        engine.render(&request()).unwrap();
        assert_eq!(Stub::count(&local.renders), 1);
    }

    /// `JEUVOICE_RUST_VOICE=0` forces the Python engine even when the Rust engine is there.
    #[test]
    fn the_value_zero_forces_the_python_engine() {
        let python = Stub::new("python", false);
        let engine = pick_engine(
            rust_voice_requested(Some("0")),
            || panic!("the Rust engine must not be built with JEUVOICE_RUST_VOICE=0"),
            Some(python.clone()),
            decision(),
        )
        .expect("an engine");
        assert!(Arc::ptr_eq(&engine, &(python.clone() as Arc<dyn EngineApi>)), "the Python engine answers");
        engine.render(&request()).unwrap();
        assert_eq!(Stub::count(&python.renders), 1);
    }

    /// The value `0` on a machine with no Python engine leaves nothing to render with.
    #[test]
    fn the_value_zero_without_python_gives_no_engine() {
        assert!(pick_engine(rust_voice_requested(Some("0")), || panic!("not built"), None, decision()).is_none());
    }

    /// The app's own load path: with the variable unset and no Python process, `api` builds
    /// the Rust engine and it answers. This starts the worker but loads no model.
    /// `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels`
    #[test]
    #[cfg(feature = "cuda-kernels")]
    fn the_service_picks_the_rust_engine_with_no_python_process() {
        let env = std::env::var("JEUVOICE_RUST_VOICE").ok();
        if !rust_voice_requested(env.as_deref()) {
            eprintln!("JEUVOICE_RUST_VOICE forces the Python engine, so this check is skipped");
            return;
        }
        let svc = EngineService::from_paths(crate::runtime_paths::detect(), None, std::sync::Arc::new(|| {}));
        let api = svc.api().expect("the Rust engine answers");
        let health = api.health().expect("a health answer");
        assert!(health.backend.contains("Rust"), "{}", health.backend);
    }
}