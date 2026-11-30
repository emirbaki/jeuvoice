//! JeuVoice desktop app: speech, transcription and training in one window.

// The release build is a GUI app: no console window behind the main window.
// Debug builds keep the console for logs and panics.
#![cfg_attr(all(not(debug_assertions), target_os = "windows"), windows_subsystem = "windows")]

mod cache;
mod core_text;
mod i18n;
mod marks;
mod playback;
mod runtime_paths;
mod setup;
mod services;
mod settings;
mod settings_tab;
mod state;
mod style;
mod train;
mod transcribe;
mod transcribe_tab;
/// Voice tab pieces. The Voice tab (Task 11) plugs these into the window.
#[allow(dead_code)]
mod voice;
mod voices;
mod version;
mod view;
mod waveform;

use std::sync::{Arc, Mutex};

use jeuvoice_core::transcript::Transcript;
use jeuvoice_whisper::{TranscribeOptions, Transcriber, WhisperError, WhisperRs, download_model, model_path};
use rune::AppSpec;
use services::card::{CardFamily, Family};
use settings::Settings;
use services::speech::EnsureModel;
use state::{App, Deps, ModelHost};

/// The transcription model, loaded on the first transcription (on the worker thread). A failed
/// load is not kept, so the next file tries again. The app drops the loaded model when the GPU
/// choice changes (`ModelHost::unload`), and the next file loads it again with the new choice.
///
/// The second field is true while a GPU model exists anywhere: in the slot or in a
/// transcription that still runs with its own clone. The card owner reads it, so the card
/// counts as free only after the last user drops the model.
#[derive(Default)]
struct LazyWhisper(Mutex<Option<Loaded>>, Arc<std::sync::atomic::AtomicBool>);

/// A GPU model that clears the card flag after it is dropped. `CudaWhisper` frees the card in
/// its own drop (it joins its worker), so the flag turns false only after that.
struct Tracked {
    inner: Option<Arc<dyn Transcriber>>,
    alive: Arc<std::sync::atomic::AtomicBool>,
}

impl Transcriber for Tracked {
    fn transcribe(&self, samples_16k: &[f32], opts: &TranscribeOptions, progress: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
        self.inner.as_ref().expect("the model exists until drop").transcribe(samples_16k, opts, progress)
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        drop(self.inner.take());
        self.alive.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

impl LazyWhisper {
    /// Put a loaded model in the slot and return the clone for this transcription. A GPU model
    /// is tracked, so `holds_card` stays true while any clone of it exists.
    fn store(&self, loaded: Loaded) -> Arc<dyn Transcriber> {
        let Loaded { model, on_gpu } = loaded;
        let model: Arc<dyn Transcriber> = if on_gpu == Some(true) {
            self.1.store(true, std::sync::atomic::Ordering::SeqCst);
            Arc::new(Tracked { inner: Some(model), alive: self.1.clone() })
        } else {
            model
        };
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(Loaded { model: model.clone(), on_gpu });
        model
    }
}

/// One loaded model and whether it runs on the GPU.
struct Loaded {
    model: Arc<dyn Transcriber>,
    on_gpu: Option<bool>,
}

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
    cuda: impl FnOnce() -> Result<Loaded, WhisperError>,
    whisper: impl FnOnce(bool) -> Result<Loaded, WhisperError>,
) -> Result<Loaded, WhisperError> {
    if cuda_requested && use_gpu {
        match cuda() {
            Ok(loaded) => return Ok(loaded),
            Err(e) => eprintln!("the Rust Whisper did not load, so whisper.cpp runs on the CPU: {e}"),
        }
    }
    whisper(use_gpu)
}

/// `load_with` under the card owner's rule. The GPU path first asks the owner for the card,
/// which unloads the voice model and the encoder. When the owner cannot free the card,
/// whisper.cpp runs on the CPU instead. A result that is not on the GPU gives the card back.
fn load_on_card(
    use_gpu: bool,
    cuda_requested: bool,
    acquire: impl FnOnce() -> Result<(), String>,
    release: impl FnOnce(),
    cuda: impl FnOnce() -> Result<Loaded, WhisperError>,
    whisper: impl FnOnce(bool) -> Result<Loaded, WhisperError>,
) -> Result<Loaded, WhisperError> {
    let wants_card = cuda_requested && use_gpu;
    if wants_card {
        if let Err(e) = acquire() {
            eprintln!("the graphics card is not free, so whisper.cpp runs on the CPU: {e}");
            return whisper(use_gpu);
        }
    }
    let loaded = load_with(use_gpu, cuda_requested, cuda, whisper);
    if wants_card && !matches!(&loaded, Ok(l) if l.on_gpu == Some(true)) {
        release();
    }
    loaded
}

/// `CudaWhisper` when this build has the GPU kernels, else a load error that sends the app to
/// whisper.cpp.
fn load_cuda() -> Result<Loaded, WhisperError> {
    #[cfg(feature = "cuda-kernels")]
    {
        let m = jeuvoice_whisper::cuda::transcriber::CudaWhisper::load(&model_path())?;
        return Ok(Loaded { model: Arc::new(m), on_gpu: Some(true) });
    }
    #[cfg(not(feature = "cuda-kernels"))]
    {
        Err(WhisperError::ModelLoad("this build has no CUDA kernels (build with the cuda-kernels feature)".into()))
    }
}

/// whisper.cpp. It has no CUDA build on Windows, so `WhisperRs::load` returns a CPU model. A
/// Mac build still asks for the Metal device.
fn load_whisper(use_gpu: bool) -> Result<Loaded, WhisperError> {
    let m = WhisperRs::load(&model_path(), use_gpu)?;
    Ok(Loaded { on_gpu: Some(m.on_gpu), model: Arc::new(m) })
}

impl Transcriber for LazyWhisper {
    fn transcribe(
        &self,
        samples_16k: &[f32],
        opts: &TranscribeOptions,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Transcript, WhisperError> {
        let loaded = self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|l| l.model.clone());
        let model = match loaded {
            Some(model) => model,
            None => {
                let wants_cuda = cuda_requested(std::env::var("JEUVOICE_CUDA_WHISPER").ok().as_deref());
                let owner = services::card::owner();
                let loaded = load_on_card(
                    opts.use_gpu,
                    wants_cuda,
                    || owner.acquire(Family::Whisper),
                    || owner.release(Family::Whisper),
                    load_cuda,
                    load_whisper,
                )?;
                self.store(loaded)
            }
        };
        model.transcribe(samples_16k, opts, progress)
    }
}

impl ModelHost for LazyWhisper {
    fn file_exists(&self) -> bool {
        model_path().exists()
    }

    fn loaded_on_gpu(&self) -> Option<bool> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|l| l.on_gpu)
    }

    fn unload(&self) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = None;
        services::card::owner().release(Family::Whisper);
    }
}

/// Whisper as one model family of the card owner. A voice render unloads it first, because the
/// two models do not fit together on a 4 GB card.
impl CardFamily for LazyWhisper {
    fn family(&self) -> Family {
        Family::Whisper
    }

    /// True while the GPU model exists, also in a transcription that still runs.
    fn holds_card(&self) -> bool {
        self.1.load(std::sync::atomic::Ordering::SeqCst)
    }

    fn unload(&self) -> Result<(), String> {
        ModelHost::unload(self);
        Ok(())
    }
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
    let whisper = Arc::new(LazyWhisper::default());
    // One model family on the card at a time: the card owner unloads Whisper before a voice
    // render loads the main model, and the encoder before either of them.
    services::card::owner().register(whisper.clone());
    services::clone_prompt::register_card_family();
    App::new(Deps {
        transcriber: whisper.clone(),
        ensure_model: Some(ensure_model()),
        cache_dir: cache::default_dir(),
        sound: true,
        model: Some(whisper),
        settings: Settings::load(),
        settings_path: Settings::default_path(),
        token_store: Arc::new(settings::KeyringStore),
        setup_paths: Some(paths),
    })
}

/// The app icon, drawn by `packaging/windows/make-icon.py`. The exe resource from build.rs
/// gives Explorer its icon. The window, the taskbar and Alt+Tab need this call too.
const APP_ICON: &[u8] = include_bytes!("../../../packaging/windows/icon.png");

fn main() {
    if let Err(e) = rune::set_app_icon(APP_ICON) {
        eprintln!("{e}");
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
    use jeuvoice_whisper::FakeTranscriber;
    use std::cell::Cell;

    fn fake(on_gpu: Option<bool>) -> Loaded {
        Loaded { model: Arc::new(FakeTranscriber(Transcript::default())), on_gpu }
    }

    fn failed() -> Result<Loaded, WhisperError> {
        Err(WhisperError::ModelLoad("no GPU in this test".into()))
    }

    #[test]
    fn the_cuda_path_asks_the_card_owner_first() {
        // F2: CudaWhisper needs about 1.8 GB. The card owner must unload the voice and the
        // encoder before the load, as it does for the other families.
        let order = std::cell::RefCell::new(Vec::new());
        let loaded = load_on_card(
            true,
            true,
            || {
                order.borrow_mut().push("acquire");
                Ok(())
            },
            || order.borrow_mut().push("release"),
            || {
                order.borrow_mut().push("cuda");
                Ok(fake(Some(true)))
            },
            |_| unreachable!("whisper.cpp must not load"),
        )
        .unwrap();
        assert_eq!(loaded.on_gpu, Some(true));
        assert_eq!(*order.borrow(), vec!["acquire", "cuda"]);
    }

    #[test]
    fn a_busy_card_sends_whisper_to_the_cpu() {
        let cuda_tried = Cell::new(false);
        let loaded = load_on_card(
            true,
            true,
            || Err("The voice model is busy with a render.".into()),
            || {},
            || {
                cuda_tried.set(true);
                Ok(fake(Some(true)))
            },
            |_| Ok(fake(Some(false))),
        )
        .unwrap();
        assert!(!cuda_tried.get(), "the CUDA model loaded on a card that the owner did not free");
        assert_eq!(loaded.on_gpu, Some(false));
    }

    #[test]
    fn a_cpu_result_gives_the_card_back() {
        let released = Cell::new(false);
        let loaded = load_on_card(true, true, || Ok(()), || released.set(true), failed, |_| Ok(fake(Some(false)))).unwrap();
        assert_eq!(loaded.on_gpu, Some(false));
        assert!(released.get(), "whisper.cpp on the CPU keeps the card reserved");
    }

    #[test]
    fn the_cpu_path_does_not_touch_the_card() {
        let asked = Cell::new(false);
        load_on_card(false, true, || {
            asked.set(true);
            Ok(())
        }, || {}, || unreachable!(), |_| Ok(fake(Some(false))))
        .unwrap();
        assert!(!asked.get(), "the CPU path asked for the card");
    }

    /// A transcriber that takes a moment to free its memory, as CudaWhisper joins its worker.
    struct SlowDrop(Arc<std::sync::atomic::AtomicBool>);

    impl Transcriber for SlowDrop {
        fn transcribe(&self, _s: &[f32], _o: &TranscribeOptions, _p: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
            Ok(Transcript::default())
        }
    }

    impl Drop for SlowDrop {
        fn drop(&mut self) {
            std::thread::sleep(std::time::Duration::from_millis(30));
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    #[test]
    fn whisper_holds_the_card_until_the_last_user_lets_go() {
        // F3: a transcription in progress keeps a clone of the model. An unload empties the
        // slot, but the card is free only when that clone drops.
        let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let lazy = LazyWhisper::default();
        lazy.store(Loaded { model: Arc::new(SlowDrop(dropped.clone())), on_gpu: Some(true) });
        assert!(lazy.holds_card());
        let in_flight = lazy.0.lock().unwrap().as_ref().unwrap().model.clone();
        CardFamily::unload(&lazy).unwrap();
        assert!(lazy.holds_card(), "the card reads free while a transcription still runs");
        drop(in_flight);
        assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!lazy.holds_card(), "the card stays held after the last user let go");
    }

    #[test]
    fn whisper_on_the_cpu_holds_no_card() {
        let lazy = LazyWhisper::default();
        lazy.store(fake(Some(false)));
        assert!(!lazy.holds_card());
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
