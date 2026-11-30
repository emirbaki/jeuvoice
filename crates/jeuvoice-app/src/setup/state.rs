//! Setup state, the worker that runs it, and the command runner seam.
//!
//! The steps themselves live in [`crate::setup::steps`]. Tests replace
//! [`OsRunner`] with a fake, so no test starts a real command.

use std::path::PathBuf;
use std::process::Command;
use std::sync::mpsc::{Receiver, Sender};

use jeuvoice_core::train_prep::{Hub, HttpHub};
use rune::Waker;

use crate::runtime_paths::{RuntimeMode, RuntimePaths};

/// What setup is doing. The order is the order the steps run in.
///
/// The voice runs in the app since Phase 5, so setup installs nothing. It checks the
/// machine, downloads the base voice model, and writes a marker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SetupStep {
    CheckDisk,
    CheckGpu,
    DownloadModels,
}

/// Where the run is. `NotNeeded` means the check is done and up to date;
/// `Checking` is the moment before the worker reports its first step.
/// `Unavailable` is a build with no voice models, which setup cannot fix.
#[derive(Clone, Debug, PartialEq)]
pub enum SetupState {
    NotNeeded,
    Checking,
    Running { step: SetupStep, progress: f32, detail: String },
    Failed { message: String },
    Unavailable { message: String },
    Done,
}

/// One command's result: `status` true on success, and the stdout bytes.
///
/// Setup reads no error text: a missing `nvidia-smi` is not a failure.
#[derive(Clone, Debug)]
pub struct RunResult {
    pub status: bool,
    pub stdout: Vec<u8>,
}

impl RunResult {
    #[cfg(test)]
    pub fn ok() -> Self {
        Self { status: true, stdout: b"ok\n".to_vec() }
    }
}

/// Runs the external commands (nvidia-smi). Tests fake this.
pub trait CommandRunner: Send + Sync {
    fn run(&self, cmd: &str, args: &[String], envs: &[(String, String)]) -> Result<RunResult, String>;
}

/// The real runner over `std::process::Command`.
pub struct OsRunner;

impl CommandRunner for OsRunner {
    fn run(&self, cmd: &str, args: &[String], envs: &[(String, String)]) -> Result<RunResult, String> {
        let out = self.command(cmd, args, envs).output().map_err(|e| e.to_string())?;
        Ok(RunResult { status: out.status.success(), stdout: out.stdout })
    }
}

impl OsRunner {
    fn command(&self, cmd: &str, args: &[String], envs: &[(String, String)]) -> Command {
        let mut c = Command::new(cmd);
        c.args(args);
        for (k, v) in envs {
            c.env(k, v);
        }
        // A GUI app must not flash a console window for every command.
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        c
    }
}

/// What setup needs to know before it starts.
pub struct SetupRequest {
    pub paths: RuntimePaths,
    /// True when this build can read text aloud with the Rust voice models. A build
    /// without the GPU kernels does not install Python; it says what is missing.
    pub voice_available: bool,
    /// Where the base voice model goes, and where its bytes come from. Tests give a fake
    /// hub, so no test uses the network.
    pub model: ModelSetup,
}

/// The base voice model download for setup.
pub struct ModelSetup {
    /// The Hugging Face cache root. The snapshot lands under it.
    pub cache_root: PathBuf,
    /// The folder of `JEUVOICE_OMNIVOICE_MODEL`, when the user set one. That folder wins.
    pub env_override: Option<String>,
    /// The Hugging Face token. The base repo is public, so it stays `None` today.
    pub token: Option<String>,
    /// The bytes over HTTPS. A test passes a fake.
    pub hub: Box<dyn Hub + Send + Sync>,
}

impl ModelSetup {
    /// The download over HTTPS, into the Hugging Face cache of this user.
    pub fn http() -> Self {
        Self {
            cache_root: jeuvoice_core::model_download::cache_root(),
            env_override: std::env::var(jeuvoice_core::model_download::ENV_MODEL).ok(),
            token: None,
            hub: Box::new(HttpHub::default()),
        }
    }
}

/// The value of the setup marker: the version of this app.
pub(crate) fn setup_marker() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Whether setup must run: this version never checked this machine, or the last
/// check was from another version.
///
/// The marker holds the app version, so a fresh install runs the quick check once.
pub fn needs_setup(paths: &RuntimePaths) -> bool {
    let Ok(ok) = std::fs::read_to_string(paths.engine_env.join(".jeuvoice-ok")) else {
        return true;
    };
    ok.trim() != setup_marker()
}

/// The setup run as the app sees it: a state, a worker and a channel.
pub struct SetupDriver {
    state: SetupState,
    paths: Option<RuntimePaths>,
    waker: Option<Waker>,
    tx: Sender<SetupState>,
    rx: Receiver<SetupState>,
    running: bool,
}

impl SetupDriver {
    /// `None` (tests) means no setup. Dev reuses `engine/.venv`, which
    /// `scripts/engine-dev.cmd` owns, so only an installed app runs setup.
    pub fn new(paths: Option<RuntimePaths>) -> Self {
        let state = match &paths {
            Some(p) if p.mode == RuntimeMode::Installed && needs_setup(p) => SetupState::Checking,
            _ => SetupState::NotNeeded,
        };
        let (tx, rx) = std::sync::mpsc::channel();
        Self { state, paths, waker: None, tx, rx, running: false }
    }

    pub fn state(&self) -> &SetupState {
        &self.state
    }

    /// The engine can be used: setup finished, or it was never needed.
    pub fn ready(&self) -> bool {
        matches!(self.state, SetupState::NotNeeded | SetupState::Done)
    }

    /// Start the worker if setup is needed. `App::setup` calls this once.
    pub fn start(&mut self, waker: Waker) {
        self.waker = Some(waker);
        if self.running || self.ready() {
            return;
        }
        self.spawn();
    }

    /// Run setup again after a failure. The worker removes the half-made env.
    pub fn retry(&mut self) {
        if self.running {
            return;
        }
        self.spawn();
    }

    /// Run setup again for an engine from another version. Only an installed
    /// app does this: dev keeps `engine/.venv`, which `engine-dev.cmd` owns.
    pub fn repair(&mut self) {
        let Some(paths) = self.paths.as_ref() else { return };
        if paths.mode != RuntimeMode::Installed || self.running {
            return;
        }
        let _ = std::fs::remove_file(paths.engine_env.join(".jeuvoice-ok"));
        self.state = SetupState::Checking;
        if self.waker.is_some() {
            self.spawn();
        }
    }

    fn spawn(&mut self) {
        let (Some(paths), Some(waker)) = (self.paths.clone(), self.waker.clone()) else {
            self.state = SetupState::NotNeeded;
            return;
        };
        self.running = true;
        self.state = SetupState::Checking;
        let (tx1, wake1) = (self.tx.clone(), waker.clone());
        let (tx2, wake2) = (self.tx.clone(), waker);
        std::thread::spawn(move || {
            let req = SetupRequest {
                paths,
                voice_available: crate::services::engine::rust_voice_built(),
                model: ModelSetup::http(),
            };
            crate::setup::steps::run(
                req,
                &OsRunner,
                move |s| {
                    let _ = tx1.send(s);
                    wake1();
                },
                move |s| {
                    let _ = tx2.send(s);
                    wake2();
                },
            );
        });
        // Show "Checking…" at once.
        if let Some(w) = &self.waker {
            w();
        }
    }

    /// Take the worker's states. True when the screen must redraw.
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Ok(s) = self.rx.try_recv() {
            self.running = !matches!(s, SetupState::Done | SetupState::Failed { .. } | SetupState::Unavailable { .. });
            self.state = s;
            changed = true;
        }
        changed
    }

    /// Set the state for a screenshot (tests only).
    #[cfg(test)]
    pub(crate) fn set_state_for_tests(&mut self, state: SetupState) {
        self.state = state;
    }
}
