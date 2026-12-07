//! App state: which tab is open, and the Transcribe tab's files, jobs, playback and script check.

use std::path::PathBuf;
use std::sync::Arc;

use rune::{TextEdit, Tx, Waker};

use crate::services::speech::WhisperService;
use crate::settings::{Settings, TokenStore};
use crate::setup::{SetupDriver, SetupState};
use crate::train::state::{TrainData, training_root};
use crate::transcribe::TranscribeTab;
use crate::voice::state::{PendingAction, VoiceDeps, projects_root};

pub use crate::services::speech::EnsureModel;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tab {
    Voice,
    Voices,
    Transcribe,
    Train,
    Settings,
}

/// The speech model as the app sees it: the file on disk and the copy loaded in memory.
pub trait ModelHost: Send + Sync {
    /// Whether the model file is on disk.
    fn file_exists(&self) -> bool;
    /// `Some(on GPU)` once the model is loaded, `None` before.
    fn loaded_on_gpu(&self) -> Option<bool>;
    /// Drop the loaded model. The next transcription loads it again.
    #[allow(dead_code)]
    fn unload(&self);
}

/// What the app runs on. `main` passes the real ones, tests pass fakes.
pub struct Deps {
    /// The one Whisper service: the Transcribe, Train and Voice tabs and autofix use it.
    pub whisper: Arc<WhisperService>,
    /// `None` when the transcriber needs no model file (tests).
    pub ensure_model: Option<EnsureModel>,
    /// The transcript cache folder. `None` turns the cache off.
    pub cache_dir: Option<PathBuf>,
    /// Open the sound output for playback. Tests turn it off.
    pub sound: bool,
    /// The model file and the loaded model. `None` when there is no model (tests): the
    /// Settings tab then shows "Ready".
    pub model: Option<Arc<dyn ModelHost>>,
    pub settings: Settings,
    /// Where settings are saved. `None` turns saving off.
    pub settings_path: Option<PathBuf>,
    /// Reads and writes the Hugging Face token in the OS keychain.
    pub token_store: Arc<dyn TokenStore>,
    /// Where the app runs from; `None` turns first-start setup off (tests).
    pub setup_paths: Option<crate::runtime_paths::RuntimePaths>,
}

pub struct App {
    pub tab: Tab,
    pub transcribe: TranscribeTab,
    pub train: TrainData,
    pub voice: crate::voice::state::VoiceTab,
    /// The Voices tab: make, listen to, save and delete voices.
    pub voices: crate::voices::state::VoicesTab,
    /// The first-start engine setup; `ready()` gates the Voice and Train tabs.
    pub setup: SetupDriver,
    pub settings: Settings,
    /// Why the last save of the settings failed, in plain words.
    pub settings_error: Option<String>,
    settings_path: Option<PathBuf>,
    token_store: Arc<dyn TokenStore>,
    /// The Hugging Face token field (never filled from the keychain).
    pub token_field: TextEdit,
    /// A local adapter folder; empty means "use the preset's own model".
    pub adapter_field: TextEdit,
    /// A new Kaggle profile: name, user name and key (never filled from the keychain).
    pub profile_name_field: TextEdit,
    pub profile_user_field: TextEdit,
    pub profile_key_field: TextEdit,
    kaggle_store: Arc<dyn jeuvoice_kaggle::KeyStore>,
    /// What the last token/adapter save did.
    pub files_status: Option<String>,
    /// What the last Report problem press did.
    pub report_status: Option<String>,
    /// The graphics card the app can use. `Missing` means CPU mode.
    pub gpu: crate::services::gpu::GpuProbe,
    /// Probe the card in `setup` (off in tests, which have no setup paths).
    probe_gpu: bool,
    gpu_rx: Option<std::sync::mpsc::Receiver<crate::services::gpu::GpuProbe>>,
    /// The volume to bring back when the mute icon is pressed again.
    volume_before_mute: u8,
}

impl App {
    pub fn new(deps: Deps) -> Self {
        let (settings, settings_path) = (deps.settings.clone(), deps.settings_path.clone());
        // The saved UI language applies before the first frame.
        crate::i18n::set_lang(crate::i18n::Lang::from_code(&settings.ui_language));
        let token_store = deps.token_store.clone();
        let adapter = settings.local_adapter_dir.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
        let mut voice = crate::voice::state::VoiceTab::new(VoiceDeps {
            transcriber: deps.whisper.clone(),
            presets_dir: jeuvoice_core::preset::default_presets_dir().unwrap_or_else(std::env::temp_dir),
            projects_dir: projects_root(),
            picks_dir: directories::ProjectDirs::from("com", "Jeu", "JeuVoice")
                .map(|d| d.data_dir().to_path_buf())
                .unwrap_or_else(std::env::temp_dir),
        });
        voice.export_format = settings.export.format;
        voice.export_loudness = settings.export.loudness;
        voice.export_subtitles = settings.export.subtitles;
        let voices = crate::voices::state::VoicesTab::new(
            jeuvoice_core::preset::default_presets_dir().unwrap_or_else(std::env::temp_dir),
            directories::ProjectDirs::from("com", "Jeu", "JeuVoice")
                .map(|d| d.data_dir().join("voice-tries"))
                .unwrap_or_else(|| std::env::temp_dir().join("jeuvoice-voice-tries")),
            deps.whisper.clone(),
        );
        let training_dir = training_root().join("My training");
        let kaggle_store: Arc<dyn jeuvoice_kaggle::KeyStore> = std::sync::Arc::new(jeuvoice_kaggle::KeyringStore);
        let train =
            TrainData::new("My training", training_dir, deps.whisper.clone(), token_store.clone(), kaggle_store.clone(), deps.sound);
        // A fresh install opens on the setup screen; dev and tests open on Transcribe.
        let setup = SetupDriver::new(deps.setup_paths.clone());
        let probe_gpu = deps.setup_paths.is_some();
        let first_tab = if matches!(setup.state(), SetupState::Checking) { Tab::Voice } else { Tab::Transcribe };
        let volume_before_mute = if settings.volume == 0 { 100 } else { settings.volume };
        let mut app = Self {
            tab: first_tab,
            transcribe: TranscribeTab::new(deps),
            train,
            voice,
            voices,
            setup,
            settings,
            settings_error: None,
            settings_path,
            token_store,
            token_field: TextEdit::new(""),
            adapter_field: TextEdit::new(adapter),
            profile_name_field: TextEdit::new(""),
            profile_user_field: TextEdit::new(""),
            profile_key_field: TextEdit::new(""),
            kaggle_store,
            files_status: None,
            report_status: None,
            gpu: crate::services::gpu::GpuProbe::Unknown,
            probe_gpu,
            gpu_rx: None,
            volume_before_mute,
        };
        app.migrate_legacy_kaggle_key();
        app.apply_volume();
        app
    }

    /// A single key saved before profiles existed becomes the "default" profile.
    fn migrate_legacy_kaggle_key(&mut self) {
        if !self.settings.kaggle_profiles.is_empty() {
            return;
        }
        let Some(auth) = self.kaggle_store.load() else { return };
        if self.kaggle_store.save_profile("default", &auth).is_err() {
            return;
        }
        self.settings.kaggle_profiles = vec!["default".into()];
        self.settings.active_kaggle_profile = Some("default".into());
        self.train.active_profile = Some("default".into());
        self.save_settings();
    }

    /// Save the token field to the keychain. Empty removes it.
    pub fn save_hf_token(&mut self) {
        let token = self.token_field.text.trim().to_string();
        let done = if token.is_empty() {
            self.token_store.delete(crate::settings::HF_TOKEN_KEY)
        } else {
            self.token_store.set(crate::settings::HF_TOKEN_KEY, &token)
        };
        self.files_status = Some(match done {
            Ok(()) if token.is_empty() => crate::i18n::tr!("Removed the Hugging Face token.", "Hugging Face tokeni kaldırıldı.").into(),
            Ok(()) => crate::i18n::tr!("Saved the Hugging Face token.", "Hugging Face tokeni kaydedildi.").into(),
            Err(e) => e,
        });
        self.token_field.replace_text(String::new());
    }

    /// Save the adapter folder field to the settings. Empty means "use each preset's model".
    pub fn save_adapter_dir(&mut self) {
        let dir = self.adapter_field.text.trim().to_string();
        self.settings.local_adapter_dir = (!dir.is_empty()).then(|| PathBuf::from(dir));
        self.save_settings();
        if self.settings_error.is_none() {
            self.files_status = Some(crate::i18n::tr!("Saved the adapter folder.", "Adaptör klasörü kaydedildi.").into());
        }
    }

    /// The export format choice, remembered in the settings.
    pub fn set_export_format(&mut self, format: crate::settings::ExportFormat) {
        self.voice.export_format = format;
        self.settings.export.format = format;
        self.save_settings();
    }

    /// The loudness choice, remembered in the settings.
    pub fn set_export_loudness(&mut self, loudness: crate::settings::ExportLoudness) {
        self.voice.export_loudness = loudness;
        self.settings.export.loudness = loudness;
        self.save_settings();
    }

    /// Write the subtitle sidecar with the audio export, remembered in the settings.
    pub fn set_export_subtitles(&mut self, on: bool) {
        self.voice.export_subtitles = on;
        self.settings.export.subtitles = on;
        self.save_settings();
    }

    /// Copy a short report and open the log folder.
    pub fn report_problem(&mut self) {
        let text = crate::logging::report_text();
        let copied = arboard::Clipboard::new().and_then(|mut clipboard| clipboard.set_text(text));
        let opened = crate::logging::open_log_folder();
        self.report_status = Some(match (copied, opened) {
            (Ok(()), Ok(())) => {
                crate::i18n::tr!("The report is copied. The log folder is open.", "Rapor kopyalandı. Günlük klasörü açıldı.").to_string()
            }
            (Ok(()), Err(e)) => {
                crate::i18n::trf!(
                    "The report is copied. The log folder could not open: {e}",
                    "Rapor kopyalandı. Günlük klasörü açılamadı: {e}"
                )
            }
            (Err(e), Ok(())) => crate::i18n::trf!(
                "The log folder is open. The report could not be copied: {e}",
                "Günlük klasörü açıldı. Rapor kopyalanamadı: {e}"
            ),
            (Err(e), Err(open)) => crate::i18n::trf!(
                "The report could not be copied: {e}. The log folder could not open: {open}",
                "Rapor kopyalanamadı: {e}. Günlük klasörü açılamadı: {open}"
            ),
        });
    }

    /// Save the profile form as a new Kaggle key profile. The first one becomes active.
    pub fn add_kaggle_profile(&mut self) {
        let name = self.profile_name_field.text.trim().to_string();
        let username = self.profile_user_field.text.trim().to_string();
        let key = self.profile_key_field.text.trim().to_string();
        if name.is_empty() || username.is_empty() || key.is_empty() {
            self.files_status =
                Some(crate::i18n::tr!("Name the profile, the user and the key.", "Profil adını, kullanıcıyı ve anahtarı girin.").into());
            return;
        }
        if let Err(e) = self.kaggle_store.save_profile(&name, &jeuvoice_kaggle::KaggleAuth { username, key }) {
            self.files_status = Some(e.to_string());
            return;
        }
        if !self.settings.kaggle_profiles.contains(&name) {
            self.settings.kaggle_profiles.push(name.clone());
        }
        if self.settings.active_kaggle_profile.is_none() {
            self.settings.active_kaggle_profile = Some(name.clone());
            self.train.active_profile = Some(name);
        }
        self.save_settings();
        self.profile_name_field = TextEdit::new("");
        self.profile_user_field = TextEdit::new("");
        self.profile_key_field = TextEdit::new("");
        if self.settings_error.is_none() {
            self.files_status = Some(crate::i18n::tr!("Saved the Kaggle profile.", "Kaggle profili kaydedildi.").into());
        }
        self.train.refresh_kaggle_user();
    }

    /// Run the Train tab with this profile's key.
    pub fn select_kaggle_profile(&mut self, name: &str) {
        if !self.settings.kaggle_profiles.iter().any(|p| p == name) {
            return;
        }
        self.settings.active_kaggle_profile = Some(name.into());
        self.train.active_profile = Some(name.into());
        self.train.refresh_kaggle_user();
        self.save_settings();
    }

    /// Forget a profile's key and drop it from the list.
    pub fn delete_kaggle_profile(&mut self, name: &str) {
        if let Err(e) = self.kaggle_store.delete_profile(name) {
            self.files_status = Some(e.to_string());
            return;
        }
        self.settings.kaggle_profiles.retain(|p| p != name);
        if self.settings.active_kaggle_profile.as_deref() == Some(name) {
            self.settings.active_kaggle_profile = self.settings.kaggle_profiles.first().cloned();
            self.train.active_profile = self.settings.active_kaggle_profile.clone();
        }
        self.save_settings();
        self.files_status = Some(crate::i18n::tr!("Removed the Kaggle profile.", "Kaggle profili kaldırıldı.").into());
        self.train.refresh_kaggle_user();
    }

    /// Point the tabs at another key store (tests use memory).
    #[allow(dead_code)]
    pub(crate) fn set_kaggle_store(&mut self, store: Arc<dyn jeuvoice_kaggle::KeyStore>) {
        self.kaggle_store = store.clone();
        self.train.set_kaggle_store(store);
    }

    pub fn set_language(&mut self, code: &str) {
        if self.settings.whisper_language != code {
            self.settings.whisper_language = code.to_string();
            self.transcribe.deps.settings.whisper_language = code.to_string();
            self.save_settings();
        }
    }

    /// Show the UI in this language ("en" or "tr") and save the choice.
    pub fn set_ui_language(&mut self, code: &str) {
        let code = crate::i18n::Lang::from_code(code).code();
        crate::i18n::set_lang(crate::i18n::Lang::from_code(code));
        if self.settings.ui_language != code {
            self.settings.ui_language = code.to_string();
            self.save_settings();
        }
    }

    pub fn set_use_gpu(&mut self, on: bool) {
        if self.settings.use_gpu != on {
            self.settings.use_gpu = on;
            self.transcribe.drop_loaded_model();
            self.save_settings();
        }
    }

    /// The "Faster engine (8-bit)" switch. The next engine load reads it; a running engine keeps
    /// its format until the user presses Restart engine.
    pub fn set_fast_engine(&mut self, on: bool) {
        if self.settings.fast_engine != on {
            self.settings.fast_engine = on;
            #[cfg(feature = "cuda-kernels")]
            crate::services::local_engine::set_fast_engine(on);
            self.save_settings();
        }
    }

    /// The token store for the voice model files.
    /// Voices tab: start the tries (three, or three more).
    pub fn voices_try(&mut self, more: bool) {
        let store = self.token_store();
        let voice_busy = self.voice.is_busy();
        let (transcribe, voices) = (&mut self.transcribe, &mut self.voices);
        voices.try_voices(more, transcribe.engine_mut(), &self.settings, store, voice_busy);
    }

    /// Voices tab: render the test sentence with a saved voice.
    pub fn voices_listen(&mut self, name: &str) {
        let store = self.token_store();
        let voice_busy = self.voice.is_busy();
        let (transcribe, voices) = (&mut self.transcribe, &mut self.voices);
        voices.listen(name, transcribe.engine_mut(), &self.settings, store, voice_busy);
    }

    /// Voices tab: save the picked try. The Voice tab lists and selects the new voice.
    pub fn voices_save(&mut self) -> Result<String, String> {
        let name = self.voices.save();
        if let Ok(name) = &name {
            self.voice.refresh_presets();
            self.voice.preset_name = name.clone();
        }
        if let Err(e) = &name {
            self.voices.notice = Some(e.clone());
        }
        name
    }

    /// Voices tab: delete the voice the question asked about.
    pub fn voices_confirm_delete(&mut self) {
        if let Some(name) = self.voices.confirm_delete() {
            self.voice.refresh_presets();
            if self.voice.preset_name == name {
                self.voice.preset_name = jeuvoice_core::preset::BUILTIN_PRESET.into();
            }
        }
    }

    pub(crate) fn token_store(&self) -> Arc<dyn TokenStore> {
        self.token_store.clone()
    }

    /// Save now, on the UI thread: the file is tiny.
    fn save_settings(&mut self) {
        let Some(path) = &self.settings_path else { return };
        self.settings_error = self.settings.save_to(path).err().map(|e| {
            let path = path.display();
            crate::i18n::trf!(
                "The settings could not be saved in {path}: {e}. Your choice works until you close JeuVoice.",
                "Ayarlar {path} konumuna kaydedilemedi: {e}. Seçiminiz JeuVoice kapanana kadar geçerli."
            )
        });
    }

    /// `AppSpec::setup`: starts the transcription worker with the window's waker.
    pub fn setup(s: &mut App, waker: Waker) {
        s.transcribe.setup(waker.clone());
        s.train.setup(waker.clone());
        s.voice.setup(waker.clone());
        s.voices.setup(waker.clone());
        if s.probe_gpu {
            // nvidia-smi can take a second: never block the first frame.
            let (tx, rx) = std::sync::mpsc::channel();
            s.gpu_rx = Some(rx);
            let wake = waker.clone();
            std::thread::spawn(move || {
                let _ = tx.send(crate::services::gpu::probe(&crate::setup::state::OsRunner));
                wake();
            });
        }
        s.setup.start(waker);
    }

    /// Generate from the Voice tab. The engine and Whisper share one card: on a
    /// small card, drop the loaded Whisper model first and keep the voice
    /// worker's ASR on the CPU, or the OmniVoice load runs out of memory.
    pub(crate) fn generate_voice(&mut self) {
        let small = matches!(
            &self.gpu,
            crate::services::gpu::GpuProbe::Nvidia { vram_gb, .. } if *vram_gb < 8.0
        );
        let cpu = small;
        self.transcribe.drop_loaded_model();
        let store = self.token_store();
        let settings = self.settings.clone();
        let (transcribe, voice) = (&mut self.transcribe, &mut self.voice);
        voice.generate(transcribe.engine_mut(), &settings, store, cpu);
    }

    /// Run the one voice action that waited for the engine, or the post-render burst fix.
    fn resume_voice_pending(&mut self) {
        if let Some(action) = self.voice.take_starting() {
            let small = matches!(
                &self.gpu,
                crate::services::gpu::GpuProbe::Nvidia { vram_gb, .. } if *vram_gb < 8.0
            );
            let cpu = small;
            let store = self.token_store();
            let settings = self.settings.clone();
            match action {
                PendingAction::Generate => self.generate_voice(),
                PendingAction::Retakes { regions, count, stretch } => {
                    let (transcribe, voice) = (&mut self.transcribe, &mut self.voice);
                    voice.start_retakes(transcribe.engine_mut(), &settings, store, cpu, regions, count, stretch);
                }
                PendingAction::Inpaint { plan, word, count } => {
                    let (transcribe, voice) = (&mut self.transcribe, &mut self.voice);
                    voice.start_inpaint(transcribe.engine_mut(), &settings, store, cpu, plan, word, count);
                }
                PendingAction::Autofix { targets, pick, seeds } => {
                    let (transcribe, voice) = (&mut self.transcribe, &mut self.voice);
                    voice.start_autofix(transcribe.engine_mut(), &settings, store, cpu, targets, pick, seeds);
                }
            }
            return;
        }
        if std::mem::take(&mut self.voice.auto_fix_after_render) {
            let settings = self.settings.clone();
            if settings.voice_auto_fix {
                let small = matches!(
                    &self.gpu,
                    crate::services::gpu::GpuProbe::Nvidia { vram_gb, .. } if *vram_gb < 8.0
                );
                let store = self.token_store();
                let (transcribe, voice) = (&mut self.transcribe, &mut self.voice);
                voice.auto_fix_bursts(transcribe.engine_mut(), &settings, store, small);
            }
        }
    }

    /// Save the "Fix bursts after render" switch.
    pub(crate) fn set_voice_auto_fix(&mut self, on: bool) {
        if self.settings.voice_auto_fix != on {
            self.settings.voice_auto_fix = on;
            self.save_settings();
        }
    }

    /// Save the "Save my picks for training" switch.
    pub(crate) fn set_burst_save_picks(&mut self, on: bool) {
        if self.settings.burst_save_picks != on {
            self.settings.burst_save_picks = on;
            self.save_settings();
        }
    }

    /// The player's volume, 0 to 100 percent.
    pub(crate) fn volume(&self) -> u8 {
        self.settings.volume
    }

    /// Set the player's volume, 0 to 100 percent. The sound changes at once; the settings
    /// save when the drag ends (`save_volume`), so a drag does not write the file on every step.
    pub(crate) fn set_volume(&mut self, percent: u8) {
        let percent = percent.min(100);
        if percent > 0 {
            self.volume_before_mute = percent;
        }
        self.settings.volume = percent;
        self.apply_volume();
    }

    /// Save the volume that `set_volume` changed.
    pub(crate) fn save_volume(&mut self) {
        self.save_settings();
    }

    /// Mute the player, or bring the last volume back with a second press.
    pub(crate) fn toggle_mute(&mut self) {
        let restore = if self.settings.volume == 0 { self.volume_before_mute.max(1) } else { 0 };
        self.set_volume(restore);
        self.save_settings();
    }

    /// Give the shared player the gain of the saved volume.
    fn apply_volume(&mut self) {
        let gain = crate::playback::gain_of_percent(self.settings.volume);
        self.transcribe.player_mut().set_gain(gain);
    }

    /// `AppSpec::poll`: takes in what the other threads finished.
    pub fn poll(s: &mut App, _clock: f64, tx: &mut Tx) -> bool {
        let mut changed = s.setup.poll();
        if let Some(probe) = s.gpu_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            let missing = probe == crate::services::gpu::GpuProbe::Missing;
            let nvidia = matches!(probe, crate::services::gpu::GpuProbe::Nvidia { .. });
            s.transcribe.engine_mut().set_gpu_missing(missing);
            s.gpu = probe;
            // An NVIDIA card is used by default. The switch stays a manual
            // fallback for a user who turns it off during this run.
            if nvidia && !s.settings.use_gpu {
                s.settings.use_gpu = true;
                s.save_settings();
            }
            s.gpu_rx = None;
            changed = true;
        }
        // Load the voice in the background once, after setup and the card check. The status
        // row shows it; the first render does not wait for a cold load.
        // `engine_state` is Off until the first voice call: `start_preload` starts the engine
        // on its worker, so a Ready check here would never fire at app open.
        if !s.voice.preload_started
            && s.setup.ready()
            && s.settings.use_gpu
            && matches!(s.gpu, crate::services::gpu::GpuProbe::Nvidia { .. })
            && !matches!(s.transcribe.engine_state(), crate::services::engine::EngineState::Failed(_))
        {
            let settings = s.settings.clone();
            let store = s.token_store();
            let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
            voice.start_preload(transcribe.engine_mut(), &settings, store);
            changed = true;
        }
        changed |= s.transcribe.animate(_clock);
        changed |= s.transcribe.poll(tx, &s.settings);
        // A seek starts a matched-pill flight and a scroll glide. Keep frames
        // coming for a moment; otherwise a paused window draws only its end.
        if s.transcribe.keep_drawing() {
            tx.wake_after(std::time::Duration::from_millis(16));
            changed = true;
        }
        // The Train tab shares the engine service: the voice and the training data jobs.
        if s.train.engine_api.is_none() {
            s.train.engine_api = s.transcribe.engine_api();
        }
        // The Train tab runs with the Settings profile.
        if s.train.active_profile != s.settings.active_kaggle_profile {
            s.train.active_profile = s.settings.active_kaggle_profile.clone();
            s.train.refresh_kaggle_user();
            changed = true;
        }
        changed |= s.train.poll(&s.settings, tx);
        // The Voice and Voices tabs ask the engine service when they have no engine of their
        // own, so the poll does not hand them one.
        changed |= s.voice.poll();
        // The recent list reads its folder when the tab appears, not every frame.
        changed |= s.voice.sync_recent(s.tab == Tab::Voice);
        if matches!(s.transcribe.engine_state(), crate::services::engine::EngineState::Ready(_)) && s.voices.has_pending() {
            match s.voices.take_pending() {
                Some((_, Some(name))) => s.voices_listen(&name),
                Some((more, None)) => s.voices_try(more),
                None => {}
            }
            changed = true;
        }
        if s.voices.has_pending()
            && let crate::services::engine::EngineState::Failed(why) = s.transcribe.engine_state()
        {
            s.voices.fail_pending(why);
            changed = true;
        }
        changed |= s.voices.poll(s.transcribe.player_mut());
        // An action pressed while the engine started now continues as itself.
        if s.voice.has_starting() {
            if matches!(s.transcribe.engine_state(), crate::services::engine::EngineState::Ready(_)) {
                s.resume_voice_pending();
                changed = true;
            }
        } else if s.voice.auto_fix_after_render {
            if matches!(s.transcribe.engine_state(), crate::services::engine::EngineState::Ready(_)) {
                s.resume_voice_pending();
                changed = true;
            } else {
                // No engine, no run: drop the post-render request.
                s.voice.auto_fix_after_render = false;
                changed = true;
            }
        }
        changed |= s.voice.follow_playback(s.transcribe.player_mut(), tx);
        changed
    }
}
