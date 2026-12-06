//! The voice engine as the app sees it.
//!
//! The voice runs in this process on the Rust models ([`crate::services::local_engine`]).
//! The training data jobs run in front of it ([`crate::services::prep_jobs`]). The card owner
//! ([`crate::services::card`]) keeps one model family on the graphics card at a time, so the
//! service does not move Whisper to the CPU.
//!
//! A build without the GPU kernels has no voice: its voice calls fail with one plain sentence,
//! and the training data jobs still work.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use rune::Waker;

use crate::services::engine_api::{EngineApi, EngineError, Health, JobId, JobStatus, RenderRequest};
use crate::services::prep_jobs::{PrepJobs, WithPrep};

/// What the voice engine is doing now.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum EngineState {
    #[default]
    Off,
    Ready(Health),
    /// The old engine unloads on a worker, so the settings button returns at once.
    Restarting,
    Failed(String),
}

/// The sentence for a build without the GPU kernels.
#[cfg(any(test, not(feature = "cuda-kernels")))]
pub fn no_voice_engine() -> &'static str {
    crate::i18n::tr!(
        "This build has no voice engine, so it cannot read text aloud. Install the release build.",
        "Bu sürümde ses motoru yok, bu yüzden metni seslendiremez. Yayın sürümünü kurun."
    )
}

/// True when this build can render with the Rust models.
pub fn voice_built() -> bool {
    cfg!(feature = "cuda-kernels")
}

/// A voice engine that is not there: every voice call fails with `why`.
struct NoVoice {
    why: String,
}

impl NoVoice {
    fn fail<T>(&self) -> Result<T, EngineError> {
        Err(EngineError::Failed(self.why.clone()))
    }
}

impl EngineApi for NoVoice {
    fn health(&self) -> Result<Health, EngineError> {
        self.fail()
    }
    fn load(&self, _model: &str, _adapter_dir: Option<&str>, _adapter_scale: f32, _device: &str) -> Result<JobId, EngineError> {
        self.fail()
    }
    fn unload(&self) -> Result<(), EngineError> {
        // Nothing is on the card, so there is nothing to free.
        Ok(())
    }
    fn render(&self, _req: &RenderRequest) -> Result<JobId, EngineError> {
        self.fail()
    }
    fn inpaint(&self, _req: &RenderRequest, _spec: &crate::services::engine_api::InpaintSpec) -> Result<JobId, EngineError> {
        self.fail()
    }
    fn job(&self, _id: &JobId) -> Result<JobStatus, EngineError> {
        self.fail()
    }
    fn cancel(&self, _id: &JobId) -> Result<(), EngineError> {
        Ok(())
    }
    fn fetch_adapter(&self, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, EngineError> {
        // An adapter download needs no voice model, so it works in every build.
        crate::train::local_prep::fetch_adapter(&app_data_dir(), repo, subfolder, token).map_err(EngineError::Failed)
    }
}

/// The app data folder, where the downloaded adapters go.
fn app_data_dir() -> PathBuf {
    directories::ProjectDirs::from("com", "Jeu", "JeuVoice").map(|d| d.data_dir().to_path_buf()).unwrap_or_else(std::env::temp_dir)
}

/// The voice engine of this process, made on the first call that needs it.
pub struct EngineService {
    waker: Waker,
    /// No supported graphics card: the voice calls fail with the plain text.
    gpu_missing: bool,
    /// The Rust engine, or the reason it did not start.
    voice: Mutex<Option<Result<Arc<dyn EngineApi>, String>>>,
    prep: Arc<PrepJobs>,
    /// True while a restart unloads the old engine on a worker.
    restarting: Arc<std::sync::atomic::AtomicBool>,
    /// A test double that answers instead of the engine (tests only).
    #[cfg(test)]
    test_api: Option<Arc<dyn EngineApi>>,
}

impl EngineService {
    pub fn new(waker: Waker) -> Self {
        Self {
            waker,
            gpu_missing: false,
            voice: Mutex::new(None),
            prep: Arc::new(PrepJobs::default()),
            restarting: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(test)]
            test_api: None,
        }
    }

    /// The GPU probe found no supported card. The voice calls then fail with the plain text.
    pub fn set_gpu_missing(&mut self, missing: bool) {
        self.gpu_missing = missing;
    }

    /// Ready when the voice engine runs, Failed when it cannot start, Off before the first
    /// voice call. A build without the GPU kernels shows Failed after its first voice call.
    pub fn state(&self) -> EngineState {
        if self.restarting.load(std::sync::atomic::Ordering::SeqCst) {
            return EngineState::Restarting;
        }
        if self.gpu_missing {
            return EngineState::Failed(crate::services::gpu::no_gpu_engine().into());
        }
        match &*self.voice.lock().unwrap_or_else(|e| e.into_inner()) {
            None => EngineState::Off,
            Some(Err(why)) => EngineState::Failed(why.clone()),
            Some(Ok(api)) => match api.health() {
                Ok(health) => EngineState::Ready(health),
                Err(e) => EngineState::Failed(e.to_string()),
            },
        }
    }

    pub fn set_waker(&mut self, waker: Waker) {
        self.waker = waker;
    }

    /// The engine for the tabs: the voice engine with the training data jobs in front of it.
    /// It is always there. A voice call fails in plain words when this build or this machine
    /// has no voice.
    pub fn api(&self) -> Option<Arc<dyn EngineApi>> {
        #[cfg(test)]
        if let Some(api) = self.test_api.as_ref() {
            return Some(api.clone());
        }
        Some(Arc::new(WithPrep::new(self.voice_api(), self.prep.clone())))
    }

    /// The voice engine, made once.
    fn voice_api(&self) -> Arc<dyn EngineApi> {
        if self.gpu_missing {
            return Arc::new(NoVoice { why: crate::services::gpu::no_gpu_engine().into() });
        }
        let mut slot = self.voice.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(start_voice());
            (self.waker)();
        }
        match slot.as_ref().expect("the slot is filled above") {
            Ok(api) => api.clone(),
            Err(why) => Arc::new(NoVoice { why: why.clone() }),
        }
    }

    /// Free the card and start the voice engine again on the next call.
    ///
    /// The unload can wait for a render that takes minutes, so it runs on a worker: the
    /// settings button returns at once and the status says "restarting".
    pub fn restart(&mut self) {
        let old = self.voice.lock().unwrap_or_else(|e| e.into_inner()).take();
        let restarting = self.restarting.clone();
        restarting.store(true, std::sync::atomic::Ordering::SeqCst);
        let waker = self.waker.clone();
        std::thread::spawn(move || {
            if let Some(Ok(api)) = old {
                let _ = api.unload();
            }
            restarting.store(false, std::sync::atomic::Ordering::SeqCst);
            waker();
        });
        // Show the restarting status on this frame.
        (self.waker)();
    }

    /// Point the service at a test double (tests only).
    #[cfg(test)]
    pub fn set_test_api(&mut self, api: Arc<dyn EngineApi>) {
        self.test_api = Some(api);
    }

    /// Install a ready engine whose unload takes `unload_delay` (tests only).
    #[cfg(test)]
    pub fn set_ready_slow_for_tests(&mut self, health: Health, unload_delay: std::time::Duration) {
        *self.voice.lock().unwrap_or_else(|e| e.into_inner()) =
            Some(Ok(Arc::new(FixedHealth { health, unload_delay }) as Arc<dyn EngineApi>));
    }

    /// Set the state directly (tests only): `Ready` installs a fake voice engine with that
    /// health, `Failed` installs the reason.
    #[cfg(test)]
    pub fn set_state_for_tests(&mut self, state: EngineState) {
        let slot = match state {
            EngineState::Off => None,
            EngineState::Failed(why) => Some(Err(why)),
            EngineState::Ready(health) => {
                Some(Ok(Arc::new(FixedHealth { health, unload_delay: std::time::Duration::ZERO }) as Arc<dyn EngineApi>))
            }
            EngineState::Restarting => None,
        };
        *self.voice.lock().unwrap_or_else(|e| e.into_inner()) = slot;
    }
}

/// Start the Rust voice engine. The model loads on the first render, not here.
fn start_voice() -> Result<Arc<dyn EngineApi>, String> {
    #[cfg(feature = "cuda-kernels")]
    {
        crate::services::local_engine::rust_engine().map_err(|e| e.to_string())
    }
    #[cfg(not(feature = "cuda-kernels"))]
    {
        Err(no_voice_engine().into())
    }
}

/// A test voice engine with a fixed health.
#[cfg(test)]
struct FixedHealth {
    health: Health,
    /// How long `unload` takes, so a test can see the restart come back at once.
    unload_delay: std::time::Duration,
}

#[cfg(test)]
impl EngineApi for FixedHealth {
    fn health(&self) -> Result<Health, EngineError> {
        Ok(self.health.clone())
    }
    fn load(&self, _m: &str, _a: Option<&str>, _s: f32, _d: &str) -> Result<JobId, EngineError> {
        Err(EngineError::Failed("test".into()))
    }
    fn unload(&self) -> Result<(), EngineError> {
        std::thread::sleep(self.unload_delay);
        Ok(())
    }
    fn render(&self, _r: &RenderRequest) -> Result<JobId, EngineError> {
        Err(EngineError::Failed("test".into()))
    }
    fn job(&self, _id: &JobId) -> Result<JobStatus, EngineError> {
        Err(EngineError::Failed("test".into()))
    }
    fn cancel(&self, _id: &JobId) -> Result<(), EngineError> {
        Ok(())
    }
    fn fetch_adapter(&self, _r: &str, _s: Option<&str>, _t: Option<&str>) -> Result<PathBuf, EngineError> {
        Err(EngineError::Failed("test".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::engine_api::{JobState, parse_prep_manifest};

    fn service() -> EngineService {
        EngineService::new(Arc::new(|| {}))
    }

    fn health() -> Health {
        Health {
            ok: true,
            backend: "omnivoice (Rust)".into(),
            device: "cuda".into(),
            vram_total_gb: Some(4.0),
            model_loaded: true,
            version: "test".into(),
        }
    }

    /// Wait for the restart worker to finish, so the next assertion sees the new state.
    fn wait_until_restarted(svc: &EngineService) {
        let started = std::time::Instant::now();
        while svc.state() == EngineState::Restarting {
            assert!(started.elapsed() < std::time::Duration::from_secs(3), "the restart does not end");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    #[test]
    fn without_a_gpu_the_voice_calls_fail_in_plain_words() {
        let mut svc = service();
        svc.set_gpu_missing(true);
        assert_eq!(svc.state(), EngineState::Failed(crate::services::gpu::no_gpu_engine().into()));
        let api = svc.api().expect("the engine is always there");
        let e = api.load("m", None, 1.0, "auto").unwrap_err();
        assert_eq!(e.to_string(), crate::services::gpu::no_gpu_engine());
        assert!(api.unload().is_ok(), "nothing to free");
    }

    #[test]
    fn the_training_data_jobs_work_in_every_build() {
        // The Train tab prepares data with no voice model, also without a graphics card.
        let mut svc = service();
        svc.set_gpu_missing(true);
        let api = svc.api().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let job = api.prep_manifest(&[], &[], 0.1, dir.path()).expect("the prep job starts");
        let started = std::time::Instant::now();
        let status = loop {
            let s = api.job(&job).unwrap();
            if s.state != JobState::Running {
                break s;
            }
            assert!(started.elapsed().as_secs() < 10);
            std::thread::sleep(std::time::Duration::from_millis(5));
        };
        assert_eq!(status.state, JobState::Done, "{:?}", status.error);
        assert_eq!(parse_prep_manifest(&status), Some((0, 0)));
    }

    #[cfg(not(feature = "cuda-kernels"))]
    #[test]
    fn a_build_without_the_kernels_says_it_has_no_voice() {
        let svc = service();
        let e = svc.api().unwrap().render(&RenderRequest {
            script: "a".into(),
            paragraphs: None,
            preset: Default::default(),
            terms: Default::default(),
            base_seed: 1,
            part_overrides: Default::default(),
            out_dir: std::env::temp_dir(),
        });
        assert_eq!(e.unwrap_err().to_string(), no_voice_engine());
        assert_eq!(svc.state(), EngineState::Failed(no_voice_engine().into()), "Settings shows the reason");
    }

    #[test]
    fn the_state_follows_the_voice_engine() {
        let mut svc = service();
        let health = health();
        assert_eq!(svc.state(), EngineState::Off, "no voice call yet");
        svc.set_state_for_tests(EngineState::Ready(health.clone()));
        assert_eq!(svc.state(), EngineState::Ready(health));
        svc.restart();
        wait_until_restarted(&svc);
        assert_eq!(svc.state(), EngineState::Off, "a restart starts the engine again on the next call");
    }

    #[test]
    fn a_restart_returns_at_once_and_shows_a_status() {
        let mut svc = service();
        svc.set_ready_slow_for_tests(health(), std::time::Duration::from_millis(300));
        let started = std::time::Instant::now();
        svc.restart();
        assert!(started.elapsed() < std::time::Duration::from_millis(150), "the UI call waited for the unload");
        assert_eq!(svc.state(), EngineState::Restarting, "the status shows the restart");
        wait_until_restarted(&svc);
        assert_eq!(svc.state(), EngineState::Off);
    }
}
