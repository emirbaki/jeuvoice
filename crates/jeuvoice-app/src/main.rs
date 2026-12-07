//! JeuVoice desktop app: speech, transcription and training in one window.

// The release build is a GUI app: no console window behind the main window.
// Debug builds keep the console for logs and panics.
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

mod cache;
mod core_text;
mod export;
mod i18n;
mod logging;
mod marks;
mod playback;
mod runtime_paths;
mod services;
mod settings;
mod settings_tab;
mod setup;
mod state;
mod style;
mod train;
mod transcribe;
mod transcribe_tab;
mod view;
/// Voice tab pieces. The Voice tab (Task 11) plugs these into the window.
#[allow(dead_code)]
mod voice;
mod voices;
mod waveform;

use std::sync::{Arc, Mutex};

use jeuvoice_whisper::{WhisperError, WhisperRs, download_model, model_path};
use rune::AppSpec;
use services::speech::EnsureModel;
use services::speech::{Device, LoadedModel, ModelLoader, WhisperConfig, WhisperService};
use settings::Settings;
use state::{App, Deps};

/// True when the app uses the Rust `CudaWhisper` on the GPU. It is the default.
///
/// `JEUVOICE_CUDA_WHISPER=0` (or `false`) forces whisper.cpp on the CPU, for a machine that
/// needs it. `=1` stays accepted, as an explicit ask for the Rust Whisper.
fn cuda_requested(value: Option<&str>) -> bool {
    !matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0") | Some("false"))
}

/// Loads the model for one transcription. The Rust Whisper runs when the settings allow the
/// GPU. If it fails to load, whisper.cpp takes over on the CPU: every load failure is
/// `WhisperError::ModelLoad`, so a build without the GPU kernels still transcribes.
fn load_with(
    use_gpu: bool,
    cuda_requested: bool,
    cuda: impl FnOnce() -> Result<LoadedModel, WhisperError>,
    whisper: impl FnOnce(bool) -> Result<LoadedModel, WhisperError>,
) -> Result<LoadedModel, WhisperError> {
    if cuda_requested && use_gpu {
        match cuda() {
            Ok(loaded) => return Ok(loaded),
            Err(e) => log::warn!("the Rust Whisper did not load, so whisper.cpp runs on the CPU: {e}"),
        }
    }
    whisper(use_gpu)
}

/// `CudaWhisper` when this build has the GPU kernels, else a load error that sends the app to
/// whisper.cpp.
fn load_cuda() -> Result<LoadedModel, WhisperError> {
    #[cfg(feature = "cuda-kernels")]
    {
        let m = jeuvoice_whisper::cuda::transcriber::CudaWhisper::load(&model_path())?;
        return Ok(LoadedModel { model: Arc::new(m), on_gpu: Some(true) });
    }
    #[cfg(not(feature = "cuda-kernels"))]
    {
        Err(WhisperError::ModelLoad("this build has no CUDA kernels (build with the cuda-kernels feature)".into()))
    }
}

/// whisper.cpp. It has no CUDA build on Windows, so `WhisperRs::load` returns a CPU model. A
/// Mac build still asks for the Metal device.
fn load_whisper(use_gpu: bool) -> Result<LoadedModel, WhisperError> {
    let m = WhisperRs::load(&model_path(), use_gpu)?;
    Ok(LoadedModel { on_gpu: Some(m.on_gpu), model: Arc::new(m) })
}

/// The device picker the service uses: the Rust Whisper, then whisper.cpp.
fn model_loader(cuda_requested: bool) -> ModelLoader {
    Arc::new(move |device: Device| load_with(device.on_gpu(), cuda_requested, load_cuda, load_whisper))
}

/// Download the model if it is missing. It reports progress only while it downloads. One
/// download runs at a time: a second caller waits, then finds the file.
fn ensure_model() -> EnsureModel {
    let one_at_a_time = Mutex::new(());
    Arc::new(move |progress: &mut dyn FnMut(u64, u64)| {
        let _turn = one_at_a_time.lock().unwrap_or_else(|e| e.into_inner());
        if model_path().exists() {
            return Ok(());
        }
        download_model(progress).map(|_| ()).map_err(|e| e.to_string())
    })
}

fn init() -> App {
    // The layout also points at the bundled assets, in dev and installed mode.
    let paths = runtime_paths::detect();
    // Built-in voice presets on first start only; never overwrites user edits.
    if let Some(presets) = jeuvoice_core::preset::default_presets_dir()
        && paths.assets.join("presets").is_dir()
    {
        // An old install has ses_0007: rename it to Sami first, so the install
        // below does not add a second copy of the built-in voice.
        let _ = jeuvoice_core::preset::migrate_legacy_builtin(&presets);
        let _ = jeuvoice_core::preset::install_default_presets(&paths.assets, &presets);
    }
    let wants_cuda = cuda_requested(std::env::var("JEUVOICE_CUDA_WHISPER").ok().as_deref());
    let ensure = ensure_model();
    // One Whisper service for the app: one worker thread, one model, one cache.
    let whisper = WhisperService::start(WhisperConfig {
        loader: model_loader(wants_cuda),
        ensure_model: Some(ensure.clone()),
        cache_dir: cache::default_dir(),
        card: services::card::owner().clone(),
        model_path: model_path(),
    });
    // One model family on the card at a time: the card owner unloads Whisper before a voice
    // render loads the main model, and the encoder before either of them.
    services::card::owner().register(whisper.clone());
    services::clone_prompt::register_card_family();
    let settings = Settings::load();
    #[cfg(feature = "cuda-kernels")]
    services::local_engine::set_fast_engine(settings.fast_engine);
    // The start lines: version, OS, card, driver, models and the settings that matter.
    logging::log_startup(&settings);
    App::new(Deps {
        whisper: whisper.clone(),
        ensure_model: Some(ensure),
        cache_dir: cache::default_dir(),
        sound: true,
        model: Some(whisper),
        settings,
        settings_path: Settings::default_path(),
        token_store: Arc::new(settings::KeyringStore),
        setup_paths: Some(paths),
    })
}

/// The app icon, drawn by `packaging/windows/make-icon.py`. The exe resource from build.rs
/// gives Explorer its icon. The window, the taskbar and Alt+Tab need this call too.
const APP_ICON: &[u8] = include_bytes!("../../../packaging/windows/icon.png");

fn main() {
    rune::prewarm_gpu();
    // The log file and the panic hook come first: every later line reaches the folder.
    logging::init();
    logging::install_panic_hook();
    if let Err(e) = rune::set_app_icon(APP_ICON) {
        log::warn!("the app icon did not set: {e}");
    }
    rune::App::new(AppSpec::<App> {
        min_size: Some((900.0, 560.0)),
        setup: Some(App::setup),
        poll: Some(App::poll),
        ..AppSpec::new("JeuVoice", (1100.0, 720.0), init, view::view)
    })
    // The window draws its own title bar; Windows keeps its caption buttons over it.
    .titlebar(rune::Titlebar::new(view::TITLEBAR_HEIGHT))
    .run();
}

#[cfg(test)]
mod tests {
    use super::*;
    use jeuvoice_core::transcript::Transcript;
    use jeuvoice_whisper::FakeTranscriber;
    use std::cell::Cell;

    fn fake(on_gpu: Option<bool>) -> LoadedModel {
        LoadedModel { model: Arc::new(FakeTranscriber(Transcript::default())), on_gpu }
    }

    fn failed() -> Result<LoadedModel, WhisperError> {
        Err(WhisperError::ModelLoad("no GPU in this test".into()))
    }

    /// The check flow of the voice tab on the real models: generate 3 takes, check them with
    /// Whisper, then Try 3 more. It prints the phase times, so the card sharing shows in numbers.
    ///
    ///     JEUVOICE_CARD_SHARE=0 cargo test -p jeuvoice-app --bins the_check_flow_time -- --ignored --nocapture
    #[test]
    #[cfg(feature = "cuda-kernels")]
    #[ignore = "needs the GPU, both models and the Sami preset; it measures the check flow"]
    fn the_check_flow_time() {
        use crate::services::card;
        use crate::services::engine_api::{JobState, RenderRequest};
        use crate::services::{local_engine, speech};
        use std::time::{Duration, Instant};

        let whisper = speech::WhisperService::start(speech::WhisperConfig {
            loader: model_loader(true),
            ensure_model: None,
            cache_dir: None,
            card: card::owner().clone(),
            model_path: model_path(),
        });
        card::owner().register(whisper.clone());

        let data = directories::ProjectDirs::from("com", "Jeu", "JeuVoice").expect("an app data folder").data_dir().to_path_buf();
        let preset_dir = data.join("presets").join("Sami");
        let preset =
            jeuvoice_core::preset::list_presets(&data.join("presets")).into_iter().find(|p| p.name == "Sami").expect("the Sami preset");
        let ref_audio = preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let wire: crate::services::engine_api::Preset =
            serde_json::from_value(jeuvoice_core::preset::to_engine_json(&preset, ref_audio.clone(), preset.ref_text.clone()))
                .expect("the preset reaches the engine");
        // The prompt is made once, as the app does when the user checks the clip: a preset
        // without the prompt file re-encodes the clip on every render.
        let root = tempfile::tempdir().expect("a temp folder");
        let mut wire = wire;
        if let (Some(clip), Some(text)) = (ref_audio.as_deref(), preset.ref_text.as_deref()) {
            let prompt = crate::services::clone_prompt::make_prompt(std::path::Path::new(clip), text).expect("the clip prompt");
            let file = root.path().join("prompt.jvp");
            prompt.write(&file).expect("the prompt file");
            wire.ref_prompt = Some(file.to_string_lossy().into_owned());
            wire.ref_audio = None;
            // The prompt is made; the encoder must let go of the card for the voice, as the
            // app's prepare does.
            let _ = crate::services::clone_prompt::release();
        }
        let adapter = match &preset.model.adapter {
            jeuvoice_core::preset::AdapterRef::HfRepo { repo, .. } => {
                let models =
                    jeuvoice_omnivoice::paths::data_models_dir(None, std::env::var("APPDATA").ok().as_deref()).expect("the models folder");
                jeuvoice_omnivoice::paths::adapter_dir_of(&models, &repo.replace('/', "__"))
            }
            jeuvoice_core::preset::AdapterRef::Local { dir } => Some(std::path::PathBuf::from(dir)),
            jeuvoice_core::preset::AdapterRef::None => None,
        };

        let api = local_engine::rust_engine().expect("the voice engine");
        let wait = |job: &crate::services::engine_api::JobId| loop {
            let status = api.job(job).expect("the job answers");
            match status.state {
                JobState::Done => return status,
                JobState::Failed | JobState::Cancelled => panic!("the job failed: {:?}", status.error),
                _ => std::thread::sleep(Duration::from_millis(50)),
            }
        };
        let load = || {
            let started = Instant::now();
            let adapter = adapter.as_deref().map(|p| p.to_string_lossy().into_owned());
            let job = api.load(&preset.model.base, adapter.as_deref(), preset.adapter_strength(), "auto").expect("the load starts");
            wait(&job);
            started.elapsed().as_secs_f64()
        };
        let render3 = |round: &str| -> Vec<std::path::PathBuf> {
            let dir = root.path().join(round);
            std::fs::create_dir_all(&dir).expect("a render folder");
            let mut files = Vec::new();
            for seed in 1..=3u64 {
                let req = RenderRequest {
                    script: "Bilim insanları yıllarca bu sorunun cevabını aradılar.".into(),
                    paragraphs: None,
                    preset: wire.clone(),
                    terms: Default::default(),
                    base_seed: seed,
                    part_overrides: Default::default(),
                    out_dir: dir.join(format!("s{seed}")),
                };
                std::fs::create_dir_all(&req.out_dir).expect("a take folder");
                let job = api.render(&req).expect("the render starts");
                let status = wait(&job);
                let parts = status.render_result().expect("a render result").parts;
                files.extend(parts.into_iter().map(|p| std::path::PathBuf::from(p.file)));
            }
            files
        };
        let check3 = |files: &[std::path::PathBuf]| {
            for file in files {
                let audio = jeuvoice_core::audio::decode(file).expect("the take decodes");
                let samples = jeuvoice_core::audio::to_whisper(&audio);
                let opts = jeuvoice_whisper::TranscribeOptions { language: "tr".into(), use_gpu: true };
                whisper.transcribe_blocking(&samples, &opts, &mut |_| {}).expect("the check transcribes");
            }
        };

        let voice1 = load();
        let started = Instant::now();
        let first = render3("first");
        let render1 = started.elapsed().as_secs_f64();
        let started = Instant::now();
        check3(&first);
        let check1 = started.elapsed().as_secs_f64();
        let voice2 = load();
        let started = Instant::now();
        let second = render3("second");
        let render2 = started.elapsed().as_secs_f64();
        let started = Instant::now();
        check3(&second);
        let check2 = started.elapsed().as_secs_f64();
        eprintln!(
            "check flow: load {voice1:.2} s, render 3 {render1:.2} s, check 3 {check1:.2} s; try 3 more: load {voice2:.2} s, render 3 {render2:.2} s, check 3 {check2:.2} s; generate to checked {:.2} s then {:.2} s; holders {:?}",
            voice1 + render1 + check1,
            voice2 + render2 + check2,
            card::owner().holders()
        );
    }

    #[test]
    fn the_cuda_path_is_the_default() {
        assert!(cuda_requested(None), "the Rust Whisper is the default GPU path");
        assert!(cuda_requested(Some("1")), "the old value stays accepted");
        assert!(cuda_requested(Some("true")));
        assert!(!cuda_requested(Some("0")), "0 forces whisper.cpp");
        assert!(!cuda_requested(Some("false")));
    }

    #[test]
    fn the_default_loads_the_cuda_path() {
        let whisper_used = Cell::new(false);
        let loaded = load_with(
            true,
            cuda_requested(None),
            || Ok(fake(Some(true))),
            |_| {
                whisper_used.set(true);
                Ok(fake(Some(false)))
            },
        )
        .unwrap();
        assert_eq!(loaded.on_gpu, Some(true));
        assert!(!whisper_used.get(), "whisper.cpp loaded although the CUDA model was the default");
    }

    #[test]
    fn the_variable_zero_forces_whisper_cpp() {
        let tried = Cell::new(0);
        let loaded = load_with(
            true,
            cuda_requested(Some("0")),
            || {
                tried.set(tried.get() + 1);
                Err(WhisperError::ModelLoad("must not run".into()))
            },
            |_| Ok(fake(Some(false))),
        )
        .unwrap();
        assert_eq!(tried.get(), 0, "the CUDA loader ran although JEUVOICE_CUDA_WHISPER=0");
        assert_eq!(loaded.on_gpu, Some(false));
    }

    #[test]
    fn a_failed_cuda_load_falls_back_to_whisper_cpp() {
        let loaded = load_with(true, true, failed, |_| Ok(fake(Some(false)))).unwrap();
        // whisper.cpp reports its own device, so the fallback is visible in the flag.
        assert_eq!(loaded.on_gpu, Some(false));
    }

    #[test]
    fn a_good_cuda_load_is_used_and_reported_as_gpu() {
        let whisper_used = Cell::new(false);
        let loaded = load_with(
            true,
            true,
            || Ok(fake(Some(true))),
            |_| {
                whisper_used.set(true);
                Ok(fake(Some(false)))
            },
        )
        .unwrap();
        assert_eq!(loaded.on_gpu, Some(true));
        assert!(!whisper_used.get(), "whisper.cpp loaded although the CUDA model was fine");
    }

    #[test]
    fn the_gpu_choice_reaches_the_whisper_loader() {
        let asked = Cell::new(None);
        load_with(
            false,
            false,
            || unreachable!("the CUDA path was not requested"),
            |use_gpu| {
                asked.set(Some(use_gpu));
                Ok(fake(Some(false)))
            },
        )
        .unwrap();
        assert_eq!(asked.get(), Some(false));
    }

    /// The settings win over the variable: "GPU off" means the GPU, also when
    /// `JEUVOICE_CUDA_WHISPER=1` asks for the CUDA path.
    #[test]
    fn the_gpu_setting_off_skips_the_cuda_path() {
        let tried = Cell::new(0);
        let loaded = load_with(
            false,
            true,
            || {
                tried.set(tried.get() + 1);
                Err(WhisperError::ModelLoad("must not run".into()))
            },
            |use_gpu| {
                assert!(!use_gpu, "whisper.cpp must load on the CPU");
                Ok(fake(Some(false)))
            },
        )
        .unwrap();
        assert_eq!(tried.get(), 0, "the CUDA loader ran although the GPU setting is off");
        assert_eq!(loaded.on_gpu, Some(false));
    }
}
