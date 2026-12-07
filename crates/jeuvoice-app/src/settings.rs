//! Saved settings: `settings.json` in the OS config folder.
//! These functions read and write a small file: the app saves on the UI thread.
//!
//! Secrets never land in `settings.json`: the Hugging Face token lives in the OS keychain
//! ([`TokenStore`]).

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use jeuvoice_core::terms::Terms;
use serde::{Deserialize, Serialize};

/// Key of the Hugging Face token in the keychain (service `JeuVoice`).
pub const HF_TOKEN_KEY: &str = "hf_token";

/// Where a secret lives. The app uses the OS keychain; tests use memory.
pub trait TokenStore: Send + Sync {
    /// The Voice tab (Plan 2) reads the token through this.
    #[allow(dead_code)]
    fn get(&self, key: &str) -> Option<String>;
    fn set(&self, key: &str, value: &str) -> Result<(), String>;
    fn delete(&self, key: &str) -> Result<(), String>;
}

/// The OS keychain, service `JeuVoice`.
pub struct KeyringStore;

impl TokenStore for KeyringStore {
    fn get(&self, key: &str) -> Option<String> {
        let entry = keyring::Entry::new("JeuVoice", key).ok()?;
        entry.get_password().ok()
    }

    fn set(&self, key: &str, value: &str) -> Result<(), String> {
        let failed = || crate::i18n::tr!("The token could not be saved.", "Token kaydedilemedi.").to_string();
        let entry = keyring::Entry::new("JeuVoice", key).map_err(|_| failed())?;
        entry.set_password(value).map_err(|_| failed())
    }

    fn delete(&self, key: &str) -> Result<(), String> {
        let failed = || crate::i18n::tr!("The token could not be removed.", "Token kaldırılamadı.").to_string();
        let entry = keyring::Entry::new("JeuVoice", key).map_err(|_| failed())?;
        match entry.delete_credential() {
            Ok(()) | Err(keyring::Error::NoEntry) => Ok(()),
            Err(_) => Err(failed()),
        }
    }
}

/// In-memory store for tests.
#[allow(dead_code)]
#[derive(Default)]
pub struct MemStore(Mutex<HashMap<String, String>>);

impl TokenStore for MemStore {
    fn get(&self, key: &str) -> Option<String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).get(key).cloned()
    }

    fn set(&self, key: &str, value: &str) -> Result<(), String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).insert(key.into(), value.into());
        Ok(())
    }

    fn delete(&self, key: &str) -> Result<(), String> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).remove(key);
        Ok(())
    }
}

/// The audio format of the video export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ExportFormat {
    #[default]
    Wav,
    Mp3,
}

impl ExportFormat {
    pub fn code(self) -> &'static str {
        match self {
            ExportFormat::Wav => "wav",
            ExportFormat::Mp3 => "mp3",
        }
    }

    pub fn ext(self) -> &'static str {
        self.code()
    }
}

/// The loudness normalization of the video export.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum ExportLoudness {
    Off,
    #[default]
    Minus16,
    Minus14,
}

impl ExportLoudness {
    /// The target in LUFS, or `None` when the export keeps its level.
    pub fn target_lufs(self) -> Option<f64> {
        match self {
            ExportLoudness::Off => None,
            ExportLoudness::Minus16 => Some(jeuvoice_core::loudness::DEFAULT_LUFS),
            ExportLoudness::Minus14 => Some(jeuvoice_core::loudness::LOUD_LUFS),
        }
    }
}

/// The last export choices, saved with the settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExportPrefs {
    pub format: ExportFormat,
    pub loudness: ExportLoudness,
    pub subtitles: bool,
}

impl Default for ExportPrefs {
    fn default() -> Self {
        Self { format: ExportFormat::Wav, loudness: ExportLoudness::Minus16, subtitles: true }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// A language code such as "tr" or "en", or "auto" to detect it.
    pub whisper_language: String,
    pub use_gpu: bool,
    /// A local adapter folder that overrides every Hugging Face adapter (development).
    pub local_adapter_dir: Option<PathBuf>,
    /// Script words: English terms, quoted titles and respellings.
    #[serde(default = "default_terms")]
    pub terms: Terms,
    /// Kaggle key profile names in the keychain (no secrets here).
    #[serde(default)]
    pub kaggle_profiles: Vec<String>,
    /// The profile the Train tab runs with.
    #[serde(default)]
    pub active_kaggle_profile: Option<String>,
    /// The UI language: "en" or "tr". Every other value shows English.
    #[serde(default = "default_ui_language")]
    pub ui_language: String,
    /// Fix the burst words right after a render. Off by default.
    #[serde(default)]
    pub voice_auto_fix: bool,
    /// Save the burst picker decisions to `<app data>/burst_picks.jsonl` for training. On by
    /// default.
    #[serde(default = "picks_on")]
    pub burst_save_picks: bool,
    /// The playback volume, 0 to 100 percent. Saved with the settings.
    #[serde(default = "full_volume")]
    pub volume: u8,
    /// The 8-bit voice engine (W8A8): faster and smaller on the card. Off means f16. The choice
    /// takes effect on the next engine load.
    #[serde(default = "fast_engine_on")]
    pub fast_engine: bool,
    /// The last video export choices.
    #[serde(default)]
    pub export: ExportPrefs,
}

fn picks_on() -> bool {
    true
}

fn full_volume() -> u8 {
    100
}

fn fast_engine_on() -> bool {
    true
}

fn default_ui_language() -> String {
    "en".into()
}

/// The seeded script terms: the quote term every preset starts with.
pub fn default_terms() -> Terms {
    Terms { en: vec![], quote: vec!["The Last of Us".into()], respell: vec![], pronounce: vec![] }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            whisper_language: "tr".into(),
            use_gpu: true,
            local_adapter_dir: None,
            terms: default_terms(),
            kaggle_profiles: Vec::new(),
            active_kaggle_profile: None,
            ui_language: default_ui_language(),
            voice_auto_fix: false,
            burst_save_picks: true,
            volume: 100,
            fast_engine: true,
            export: ExportPrefs::default(),
        }
    }
}

impl Settings {
    /// `<config dir>/settings.json`, or `None` when the system has no config folder.
    pub fn default_path() -> Option<PathBuf> {
        let dirs = directories::ProjectDirs::from("com", "Jeu", "JeuVoice")?;
        Some(dirs.config_dir().join("settings.json"))
    }

    /// The saved settings, or the defaults when the file is missing or cannot be read.
    pub fn load_from(path: &Path) -> Self {
        std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    pub fn save_to(&self, path: &Path) -> io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let json = serde_json::to_vec_pretty(self).map_err(io::Error::other)?;
        std::fs::write(path, json)
    }

    pub fn load() -> Self {
        Self::default_path().map(|p| Self::load_from(&p)).unwrap_or_default()
    }

    /// The real-path wrapper. The app saves through `save_to` with the path in `Deps`.
    #[allow(dead_code)]
    pub fn save(&self) -> io::Result<()> {
        let path = Self::default_path().ok_or_else(|| io::Error::other("this computer has no config folder"))?;
        self.save_to(&path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn settings_round_trip() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("config").join("settings.json");
        let s = Settings {
            whisper_language: "auto".into(),
            use_gpu: false,
            local_adapter_dir: Some(PathBuf::from("D:/ckpt")),
            terms: Terms {
                en: vec!["tunnel".into()],
                quote: vec![],
                respell: vec![("a".into(), "b".into())],
                pronounce: vec![("Beethoven".into(), "Betovın".into())],
            },
            kaggle_profiles: vec!["work".into()],
            active_kaggle_profile: Some("work".into()),
            ui_language: "tr".into(),
            voice_auto_fix: false,
            burst_save_picks: true,
            volume: 42,
            fast_engine: true,
            export: ExportPrefs { format: ExportFormat::Mp3, loudness: ExportLoudness::Minus14, subtitles: false },
        };
        s.save_to(&path).unwrap();
        assert_eq!(Settings::load_from(&path), s);
        // No token in the file, ever.
        assert!(!std::fs::read_to_string(&path).unwrap().contains("token"));
    }

    #[test]
    fn bad_settings_file_gives_defaults() {
        let tmp = tempfile::tempdir().unwrap();
        let missing = tmp.path().join("none.json");
        assert_eq!(Settings::load_from(&missing), Settings::default());
        let bad = tmp.path().join("bad.json");
        std::fs::write(&bad, b"{ not json").unwrap();
        assert_eq!(Settings::load_from(&bad), Settings::default());
        assert_eq!(
            Settings::default(),
            Settings {
                whisper_language: "tr".into(),
                use_gpu: true,
                local_adapter_dir: None,
                terms: Terms { en: vec![], quote: vec!["The Last of Us".into()], respell: vec![], pronounce: vec![] },
                kaggle_profiles: Vec::new(),
                active_kaggle_profile: None,
                ui_language: "en".into(),
                voice_auto_fix: false,
                burst_save_picks: true,
                volume: 100,
                fast_engine: true,
                export: ExportPrefs::default(),
            }
        );
    }

    #[test]
    fn a_file_with_a_missing_field_keeps_the_default_for_it() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("s.json");
        std::fs::write(&path, br#"{"whisper_language":"en"}"#).unwrap();
        assert_eq!(
            Settings::load_from(&path),
            Settings {
                whisper_language: "en".into(),
                use_gpu: true,
                local_adapter_dir: None,
                terms: Terms { en: vec![], quote: vec!["The Last of Us".into()], respell: vec![], pronounce: vec![] },
                kaggle_profiles: Vec::new(),
                active_kaggle_profile: None,
                ui_language: "en".into(),
                voice_auto_fix: false,
                burst_save_picks: true,
                volume: 100,
                fast_engine: true,
                export: ExportPrefs::default(),
            }
        );
    }

    #[test]
    fn old_settings_load_in_english() {
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("s.json");
        std::fs::write(&path, br#"{"whisper_language":"tr","use_gpu":true}"#).unwrap();
        assert_eq!(Settings::load_from(&path).ui_language, "en");
    }

    #[test]
    fn mem_store_round_trip() {
        let store = MemStore::default();
        assert_eq!(store.get(HF_TOKEN_KEY), None);
        store.set(HF_TOKEN_KEY, "abc").unwrap();
        assert_eq!(store.get(HF_TOKEN_KEY), Some("abc".into()));
        store.delete(HF_TOKEN_KEY).unwrap();
        assert_eq!(store.get(HF_TOKEN_KEY), None);
    }

    /// Manual check of the real Windows/macOS keychain:
    /// `scripts\cargo.cmd test -p jeuvoice-app real_keyring -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn real_keyring_round_trip() {
        let store = KeyringStore;
        let key = "jeuvoice_test_round_trip";
        store.set(key, "abc").unwrap();
        assert_eq!(store.get(key), Some("abc".into()));
        store.delete(key).unwrap();
        assert_eq!(store.get(key), None);
        println!("the OS keychain round trip works");
    }
}
