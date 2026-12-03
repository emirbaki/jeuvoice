//! Where the OmniVoice files are. The checkpoint lives in the Hugging Face cache, the LoRA
//! adapter in the app data folder. Both are overridable with an environment variable, which
//! the tests and the developer tools use.

use std::path::{Path, PathBuf};

use crate::{Result, TtsError};

/// The adapter folder of the built-in voice in the app data directory: the Hugging Face repo
/// id with `/` as `__`, as `/fetch_adapter` writes it. The tr3 Turkish adapter is the default.
pub const ADAPTER_DIR_NAME: &str = "emirbakid__jeuvoice-omnivoice-tr3";

/// The folder of the tr2 adapter, the default before 2026-12-03. An install from before that
/// date keeps it, and a preset that still names tr2 uses it.
pub const ADAPTER_DIR_NAME_TR2: &str = "emirbakid__jeuvoice-omnivoice-tr2";

/// The tr2 adapter of an old install sits in this subfolder of its repo folder.
pub const TR2_SUBFOLDER: &str = "checkpoint-6000";

/// The app data folder: `%APPDATA%\Jeu\JeuVoice\data\models`. In this order:
/// `JEUVOICE_DATA_DIR`, then `%APPDATA%\Jeu\JeuVoice\data`.
pub fn data_models_dir(env_data_dir: Option<&str>, appdata: Option<&str>) -> Result<PathBuf> {
    if let Some(dir) = env_data_dir.map(str::trim).filter(|s| !s.is_empty()) {
        return Ok(PathBuf::from(dir).join("models"));
    }
    let appdata = appdata
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| TtsError::ModelLoad("APPDATA is not set, so the adapter folder is unknown".into()))?;
    Ok(PathBuf::from(appdata).join("Jeu").join("JeuVoice").join("data").join("models"))
}

/// True when `dir` holds both files of a complete adapter.
fn has_adapter(dir: &Path) -> bool {
    dir.join("adapter_config.json").is_file() && dir.join("adapter_model.safetensors").is_file()
}

/// The adapter folder of the repo named `dir_name` (its id with `/` as `__`), or `None`. The
/// files may sit at the folder or in the `checkpoint-6000` subfolder of an old download.
pub fn adapter_dir_of(data_models: &Path, dir_name: &str) -> Option<PathBuf> {
    let root = data_models.join(dir_name);
    [root.join(TR2_SUBFOLDER), root].into_iter().find(|dir| has_adapter(dir))
}

/// The adapter folder of this install, or `None` when there is none (the base model then runs
/// alone). The tr3 folder wins, then the tr2 folder of an old install.
pub fn adapter_dir(data_models: &Path) -> Option<PathBuf> {
    adapter_dir_of(data_models, ADAPTER_DIR_NAME).or_else(|| adapter_dir_of(data_models, ADAPTER_DIR_NAME_TR2))
}
