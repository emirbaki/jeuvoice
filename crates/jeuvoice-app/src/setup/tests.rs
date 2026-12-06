//! Headless setup tests with a fake command runner: the happy path, a build with no
//! voice models, a kept Python env, a changed version, a Turkish path.

use std::io::Cursor;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use jeuvoice_core::train_prep::{FetchError, FileBody, Hub, RepoFile, Snapshot};

use crate::runtime_paths::detect_from;
use crate::setup::state::{CommandRunner, ModelSetup, RunResult, SetupDriver, SetupRequest, SetupState, needs_setup};
use crate::setup::steps::run;
use crate::setup::SetupStep;

/// Records each command the steps run.
struct FakeRunner {
    calls: Mutex<Vec<(String, Vec<String>)>>,
}

impl FakeRunner {
    fn new() -> Self {
        Self { calls: Mutex::new(Vec::new()) }
    }
}

impl CommandRunner for FakeRunner {
    fn run(&self, cmd: &str, args: &[String], _envs: &[(String, String)]) -> Result<RunResult, String> {
        self.calls.lock().unwrap().push((cmd.into(), args.to_vec()));
        Ok(RunResult::ok())
    }
}

fn installed_paths(tmp: &Path) -> crate::runtime_paths::RuntimePaths {
    let exe = tmp.join("dist").join("JeuVoice").join(if cfg!(windows) { "jeuvoice-app.exe" } else { "jeuvoice-app" });
    std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
    std::fs::write(&exe, b"x").unwrap();
    let data = tmp.join("data");
    std::fs::create_dir_all(&data).unwrap();
    detect_from(&exe, &data)
}

fn collect(states: &Mutex<Vec<SetupState>>) -> Vec<SetupState> {
    std::mem::take(&mut *states.lock().unwrap())
}

fn run_with(paths: crate::runtime_paths::RuntimePaths, runner: &FakeRunner) -> Vec<SetupState> {
    run_with_voice(paths, runner, true)
}

fn run_with_voice(paths: crate::runtime_paths::RuntimePaths, runner: &FakeRunner, voice_available: bool) -> Vec<SetupState> {
    let cache = paths.data.join("hf-cache");
    let (hub, _) = fake_hub();
    let model = ModelSetup { cache_root: cache, env_override: None, token: None, hub: Box::new(hub) };
    run_model(paths, runner, model, voice_available)
}

fn run_model(
    paths: crate::runtime_paths::RuntimePaths,
    runner: &FakeRunner,
    model: ModelSetup,
    voice_available: bool,
) -> Vec<SetupState> {
    let states = Mutex::new(Vec::new());
    run(
        SetupRequest { paths, voice_available, model },
        runner,
        |s| states.lock().unwrap().push(s),
        |s| states.lock().unwrap().push(s),
    );
    collect(&states)
}

/// A hub that serves the four model files from memory and counts its snapshot calls.
struct FakeHub {
    calls: Arc<AtomicUsize>,
}

/// The fake hub, plus its call counter.
fn fake_hub() -> (FakeHub, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    (FakeHub { calls: calls.clone() }, calls)
}

fn bytes(path: &str) -> Vec<u8> {
    format!("the bytes of {path}").into_bytes()
}

impl Hub for FakeHub {
    // The base model path needs only `snapshot` and `open_file`.
    fn files(&self, _repo: &str, _token: Option<&str>) -> Result<Vec<String>, FetchError> {
        Err(FetchError::Download)
    }

    fn download(&self, _repo: &str, _file: &str, _token: Option<&str>, _dest: &Path) -> Result<(), FetchError> {
        Err(FetchError::Download)
    }

    fn snapshot(&self, _repo: &str, _token: Option<&str>) -> Result<Snapshot, FetchError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let files = jeuvoice_core::model_download::MODEL_FILES
            .iter()
            .map(|f| RepoFile { path: f.path.to_string(), size: bytes(f.path).len() as u64 })
            .collect();
        Ok(Snapshot { revision: "abc".into(), files })
    }

    fn open_file(&self, _repo: &str, _revision: &str, file: &str, _token: Option<&str>, offset: u64) -> Result<FileBody, FetchError> {
        let all = bytes(file);
        let rest = all[(offset as usize).min(all.len())..].to_vec();
        Ok(FileBody { reader: Box::new(Cursor::new(rest)), restarted: false })
    }
}

#[test]
fn happy_path_reaches_done_and_writes_the_ok_file() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = installed_paths(tmp.path());
    let runner = FakeRunner::new();
    let states = run_with(paths.clone(), &runner);
    assert!(matches!(states.last(), Some(SetupState::Done)), "{states:?}");
    let seen: std::collections::HashSet<_> = states
        .iter()
        .filter_map(|s| match s {
            SetupState::Running { step, .. } => Some(*step),
            _ => None,
        })
        .collect();
    for step in [SetupStep::CheckDisk, SetupStep::CheckGpu, SetupStep::DownloadModels] {
        assert!(seen.contains(&step), "step {step:?} ran");
    }
    assert_eq!(std::fs::read_to_string(paths.setup_marker()).unwrap(), crate::setup::state::setup_marker());
    let calls = runner.calls.lock().unwrap();
    assert!(calls.iter().any(|(c, _)| c.contains("nvidia-smi")), "the GPU check ran: {calls:?}");
    assert!(
        !calls.iter().any(|(c, a)| c.contains("uv") || c.contains("python") || a.iter().any(|x| x.contains("python"))),
        "setup runs no Python: {calls:?}"
    );
}

/// The setup writes the four model files into the cache, and a second run downloads nothing.
#[test]
fn setup_downloads_the_voice_model_once() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = installed_paths(tmp.path());
    let cache = paths.data.join("hf-cache");
    let runner = FakeRunner::new();
    let (hub, calls) = fake_hub();
    let model = ModelSetup { cache_root: cache.clone(), env_override: None, token: None, hub: Box::new(hub) };
    let states = run_model(paths, &runner, model, true);
    assert!(matches!(states.last(), Some(SetupState::Done)), "{states:?}");

    let dir = cache.join("models--k2-fsa--OmniVoice").join("snapshots").join("abc");
    assert!(jeuvoice_core::model_download::is_complete(&dir), "the four files are there");
    assert_eq!(calls.load(Ordering::SeqCst), 1, "one snapshot request");

    let running: Vec<(f32, String)> = states
        .iter()
        .filter_map(|s| match s {
            SetupState::Running { step: SetupStep::DownloadModels, progress, detail } => Some((*progress, detail.clone())),
            _ => None,
        })
        .collect();
    assert!(running.len() > 1, "the step reports its files: {running:?}");
    let (last, _) = running.last().expect("a download state");
    assert!(*last > 0.9, "the bar is at the end: {last}");
    assert!(running.iter().any(|(_, detail)| detail.contains("MB")), "the file text shows the size: {running:?}");
    assert!(running.windows(2).all(|w| w[1].0 >= w[0].0), "the bar never goes back");

    // A second start finds the snapshot and asks the hub nothing.
    let paths = installed_paths(tmp.path());
    let (hub, again) = fake_hub();
    let model = ModelSetup { cache_root: cache, env_override: None, token: None, hub: Box::new(hub) };
    let states = run_model(paths, &runner, model, true);
    assert!(matches!(states.last(), Some(SetupState::Done)), "{states:?}");
    assert_eq!(again.load(Ordering::SeqCst), 0, "the complete snapshot skips the download");
}

/// A build without the GPU kernels cannot read text aloud. It says so and installs nothing.
#[test]
fn a_build_without_the_voice_models_says_so() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = installed_paths(tmp.path());
    let runner = FakeRunner::new();
    let states = run_with_voice(paths, &runner, false);
    match states.last() {
        Some(SetupState::Unavailable { message }) => {
            assert!(message.contains("no voice engine"), "{message}");
            assert!(message.contains("release build"), "{message}");
            assert!(!message.contains("Python"), "no Python step: {message}");
            assert!(!message.contains("traceback"), "no traceback leaks: {message}");
        }
        other => panic!("expected Unavailable, got {other:?}"),
    }
    assert!(runner.calls.lock().unwrap().is_empty(), "a build with no voice models runs no command");
}

#[test]
fn a_new_version_needs_setup() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = installed_paths(tmp.path());
    std::fs::write(paths.setup_marker(), b"old-version").unwrap();
    assert!(needs_setup(&paths), "another version means setup");
    std::fs::write(paths.setup_marker(), crate::setup::state::setup_marker()).unwrap();
    assert!(!needs_setup(&paths), "the same version skips setup");
    std::fs::remove_file(paths.setup_marker()).unwrap();
    assert!(needs_setup(&paths), "a fresh install needs setup");
}

#[test]
fn a_turkish_path_works() {
    let tmp = tempfile::tempdir().unwrap();
    let base = tmp.path().join("Çağrı Öz");
    std::fs::create_dir_all(&base).unwrap();
    let mut paths = installed_paths(tmp.path());
    paths.data = base.clone();
    let runner = FakeRunner::new();
    let states = run_with(paths, &runner);
    assert!(matches!(states.last(), Some(SetupState::Done)), "{states:?}");
}

#[test]
fn the_driver_waits_only_for_an_installed_env_that_needs_it() {
    let tmp = tempfile::tempdir().unwrap();

    // A fresh installed app: setup is needed, so the voice screen waits.
    let installed = installed_paths(tmp.path());
    let driver = SetupDriver::new(Some(installed));
    assert_eq!(driver.state(), &SetupState::Checking);
    assert!(!driver.ready());

    // A dev checkout runs from the cargo target folder and needs no setup.
    let root = tmp.path().join("ws");
    std::fs::create_dir_all(root.join("crates")).unwrap();
    std::fs::write(root.join("Cargo.toml"), b"[workspace]").unwrap();
    let exe = root.join("target").join("debug").join(if cfg!(windows) { "jeuvoice-app.exe" } else { "jeuvoice-app" });
    std::fs::create_dir_all(exe.parent().unwrap()).unwrap();
    std::fs::write(&exe, b"x").unwrap();
    let dev = detect_from(&exe, &tmp.path().join("data"));
    assert_eq!(dev.mode, crate::runtime_paths::RuntimeMode::Dev);
    assert_eq!(SetupDriver::new(Some(dev)).state(), &SetupState::NotNeeded);

    // Tests and other callers that pass no paths never set up.
    assert_eq!(SetupDriver::new(None).state(), &SetupState::NotNeeded);
}


/// A ready install: the marker with the current version.
fn make_ready_env(paths: &crate::runtime_paths::RuntimePaths) {
    std::fs::create_dir_all(&paths.data).unwrap();
    std::fs::write(paths.setup_marker(), crate::setup::state::setup_marker()).unwrap();
}

#[test]
fn an_update_of_the_same_version_skips_setup_and_keeps_user_files() {
    let tmp = tempfile::tempdir().unwrap();
    let paths = installed_paths(tmp.path());
    make_ready_env(&paths);
    // User files live in Documents\JeuVoice, outside the bundle and the env.
    let docs = tmp.path().join("Documents").join("JeuVoice");
    let preset = docs.join("presets").join("mine").join("preset.json");
    let project = docs.join("projects").join("ep1").join("project.json");
    for f in [&preset, &project] {
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, b"{}").unwrap();
    }
    // The update: new resources over the old ones, the same version.
    let new = tmp.path().join("new-bundle");
    std::fs::create_dir_all(new.join("assets")).unwrap();
    std::fs::write(new.join("assets").join("recipe.json"), b"v2").unwrap();
    std::fs::write(new.join("jeuvoice-app.exe"), b"v2").unwrap();
    for name in ["assets/recipe.json", "jeuvoice-app.exe"] {
        let to = paths.resources.join(name);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(new.join(name), to).unwrap();
    }
    assert!(!needs_setup(&paths), "the same version keeps the marker");
    assert!(preset.is_file() && project.is_file(), "presets and projects stay");
    assert!(paths.setup_marker().is_file());
}

#[test]
fn the_setup_card_is_centered() {
    use std::sync::Arc;

    use jeuvoice_whisper::FakeTranscriber;
    use rune::{Env, Runtime};

    use crate::settings::{MemStore, Settings};
    use crate::state::{App, Deps, Tab};

    let deps = Deps {
        whisper: crate::services::speech::WhisperService::for_tests(Arc::new(FakeTranscriber(Default::default()))),
        ensure_model: None,
        cache_dir: None,
        sound: false,
        model: None,
        settings: Settings::default(),
        settings_path: None,
        token_store: Arc::new(MemStore::default()),
        setup_paths: None,
    };
    let mut app = App::new(deps);
    app.tab = Tab::Voice;
    app.setup.set_state_for_tests(SetupState::Running { step: SetupStep::CheckGpu, progress: 0.5, detail: "Checking the graphics card…".into() });
    let mut rt = Runtime::new(app, crate::view::view, (1100.0, 720.0), Env { system_dark: true, scale: 2.0 });
    for _ in 0..3 {
        rt.frame(1.0 / 60.0);
    }
    let card = rt
        .elements()
        .into_iter()
        .find(|e| e.key.as_deref() == Some("glass-setup") && !e.exiting)
        .expect("the setup card is a glass panel")
        .target;
    let center = card[0] + card[2] / 2.0;
    assert!((center - 550.0).abs() <= 20.0, "card center {center}");
}

/// Renders the setup screen at the GPU check to `target/setup.png`:
/// `scripts\cargo.cmd test -p jeuvoice-app snap_setup -- --ignored`.
#[test]
#[ignore]
fn snap_setup() {
    snap_setup_to("setup", crate::view::view);
}

/// The same in Turkish: `target/setup-tr.png`.
#[test]
#[ignore]
fn snap_setup_tr() {
    snap_setup_to("setup-tr", crate::i18n::turkish_view);
}

fn snap_setup_to(name: &str, view: fn(&crate::state::App, &mut rune::Cx<crate::state::App>) -> rune::El) {
    use std::sync::Arc;

    use jeuvoice_whisper::FakeTranscriber;

    use crate::settings::{MemStore, Settings};
    use crate::state::{App, Deps, Tab};

    fn fixture() -> App {
        let deps = Deps {
            whisper: crate::services::speech::WhisperService::for_tests(Arc::new(FakeTranscriber(Default::default()))),
            ensure_model: None,
            cache_dir: None,
            sound: false,
            model: None,
            settings: Settings::default(),
            settings_path: None,
            token_store: Arc::new(MemStore::default()),
            setup_paths: None,
        };
        let mut app = App::new(deps);
        app.tab = Tab::Voice;
        app.setup.set_state_for_tests(SetupState::Running {
            step: SetupStep::CheckGpu,
            progress: 0.6,
            detail: "Checking the graphics card…".into(),
        });
        app
    }
    let out = format!("{}/../../target/{name}.png", env!("CARGO_MANIFEST_DIR"));
    let spec = rune::AppSpec::new("Setup", (1100.0, 720.0), fixture, view);
    rune::App::new(spec).args(["--snap".to_string(), out.to_string()]).run();
    println!("wrote {out}");
}
