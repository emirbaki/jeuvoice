//! The base OmniVoice model download, into the Hugging Face cache layout.
//!
//! The voice loaders of `jeuvoice-omnivoice` open four files from one snapshot folder:
//! `config.json`, `tokenizer.json`, `model.safetensors` and
//! `audio_tokenizer/model.safetensors`. No other file of the repo is read at run time.
//! This module writes those four files to
//! `<cache>/models--k2-fsa--OmniVoice/snapshots/<sha>/`, beside the engine's own cache
//! entry, so `jeuvoice_omnivoice::config::model_dir` finds them with no Python.
//!
//! A repo file lands as a plain copy, not as a link to a blob. The download resumes a half
//! file with a range request and renames it only after the byte count matches the Hub's
//! answer.
//!
//! The [`Hub`] trait of `train_prep` is the seam: a test gives a fake that serves ranges, so
//! no test uses the network. [`ensure_model_with`] is the whole step; [`ensure_model`] is
//! the same over HTTPS.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::train_prep::{FetchError, HF_TOKEN_MESSAGE, HttpHub, Hub, Snapshot};

/// The repo the Rust voice loads.
pub const MODEL_REPO: &str = "k2-fsa/OmniVoice";
/// The folder of that repo in the Hugging Face cache.
pub const MODEL_DIR: &str = "models--k2-fsa--OmniVoice";
/// The setting that points the loader at another copy. The download then reads that folder.
pub const ENV_MODEL: &str = "JEUVOICE_OMNIVOICE_MODEL";
/// The bytes the model needs above the download, to unpack and to round the blocks.
const DISK_MARGIN: u64 = 10;

/// One file of the model with its size at revision `3fc979d` (2026-11-30).
///
/// The size is a fallback for the disk estimate and the size check. The Hub's own size wins
/// when it gives one, so a new revision works without a code change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelFile {
    /// The path inside the repo, with `/` between the folders.
    pub path: &'static str,
    /// The bytes of the file.
    pub size: u64,
}

/// The revision whose sizes `MODEL_FILES` holds. A snapshot of this revision must have these
/// exact sizes to count as complete.
pub const PINNED_REVISION: &str = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1";

/// The files the Rust loaders open, in download order. The small ones come first.
pub const MODEL_FILES: [ModelFile; 4] = [
    ModelFile { path: "config.json", size: 2_238 },
    ModelFile { path: "tokenizer.json", size: 11_423_986 },
    ModelFile { path: "model.safetensors", size: 2_450_344_112 },
    ModelFile { path: "audio_tokenizer/model.safetensors", size: 805_665_628 },
];

/// The bytes of the whole model: 3.27 GB.
pub fn total_bytes() -> u64 {
    MODEL_FILES.iter().map(|f| f.size).sum()
}

/// The Hugging Face cache folder of this user: `%USERPROFILE%\.cache\huggingface\hub`.
pub fn cache_root() -> PathBuf {
    let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
    PathBuf::from(home).join(".cache").join("huggingface").join("hub")
}

/// The folder of the repo in the cache.
pub fn repo_dir(cache_root: &Path) -> PathBuf {
    cache_root.join(MODEL_DIR)
}

/// The folder of one revision.
pub fn snapshot_dir(cache_root: &Path, revision: &str) -> PathBuf {
    repo_dir(cache_root).join("snapshots").join(revision)
}

/// True when every file the loaders open is in `dir` and none of them is empty.
///
/// The size is not checked here: a snapshot of another revision holds the same file names
/// with other sizes.
pub fn is_complete(dir: &Path) -> bool {
    MODEL_FILES.iter().all(|f| std::fs::metadata(dir.join(f.path)).is_ok_and(|m| m.is_file() && m.len() > 0))
}

/// The progress of one download step. The UI shows the file name and a fraction.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelProgress {
    /// The file being written.
    pub file: String,
    /// The bytes of this file that are on disk now.
    pub file_bytes: u64,
    /// The bytes this file will have.
    pub file_total: u64,
    /// The bytes of the whole model that are on disk now, the finished files included.
    pub bytes_done: u64,
    /// The bytes of the whole model.
    pub bytes_total: u64,
    /// The place of this file in the list, from zero.
    pub file_index: usize,
    pub file_count: usize,
}

impl ModelProgress {
    /// The part of the model that is on disk, from 0 to 1.
    pub fn fraction(&self) -> f32 {
        if self.bytes_total == 0 {
            return 1.0;
        }
        (self.bytes_done as f64 / self.bytes_total as f64).clamp(0.0, 1.0) as f32
    }
}

/// Why the base model download failed. `Display` is one plain sentence for the UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelError {
    /// Hugging Face refused the token (401 or 403).
    Token,
    /// The repo is not there (404). It holds the repo id.
    NotFound(String),
    /// The connection, the server or a file failed.
    Network,
    /// The repo holds no file of that name.
    Missing(String),
    /// The folder given by the setting does not hold every model file.
    Incomplete(PathBuf),
    /// A file came down with another size than the Hub says.
    Size { file: String, expected: u64, got: u64 },
    /// The disk has no room for the model.
    Disk { need: u64, free: u64, dir: PathBuf },
    /// A file could not be written on this disk.
    Save(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Token => f.write_str(HF_TOKEN_MESSAGE),
            Self::NotFound(repo) => {
                write!(f, "The voice model repository {repo} was not found. Check the connection and try again.")
            }
            Self::Network => f.write_str("The voice model could not be downloaded. Check the connection and try again."),
            Self::Missing(file) => write!(f, "The voice model repository has no {file}. Try again later."),
            Self::Incomplete(dir) => write!(
                f,
                "The voice model folder in Settings is not complete: {}. Choose a full OmniVoice folder or clear the setting.",
                dir.display()
            ),
            Self::Size { file, expected, got } => {
                write!(f, "The voice model file {file} is {got} bytes, but it needs {expected}. Download the model again.")
            }
            Self::Disk { need, free, dir } => f.write_str(&disk_message(*need, *free, dir)),
            Self::Save(detail) => write!(f, "The voice model files could not be saved: {detail}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<FetchError> for ModelError {
    fn from(e: FetchError) -> Self {
        match e {
            FetchError::Token => Self::Token,
            FetchError::NotFound(repo) => Self::NotFound(repo),
            FetchError::Download => Self::Network,
            FetchError::Save(detail) => Self::Save(detail),
        }
    }
}

/// True when `free` bytes hold the model plus the 10% margin. `None`, an unreadable probe,
/// never blocks the download.
pub fn disk_ok(free: Option<u64>, need: u64) -> bool {
    match free {
        Some(free) => free >= need + need * DISK_MARGIN / 100,
        None => true,
    }
}

/// The plain sentence for a full disk.
pub fn disk_message(need: u64, free: u64, dir: &Path) -> String {
    format!(
        "The voice model needs {} of free space on {}, but only {} is free. Free some space and click Try again.",
        gb(need),
        dir.display(),
        gb(free)
    )
}

/// `3.6 GB` for a byte count.
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / 1e9)
}

/// The free bytes of the disk that holds `dir`, or `None` when the probe fails.
pub fn free_bytes(dir: &Path) -> Option<u64> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;

        let dir = dir.ancestors().find(|p| p.is_dir())?;
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let (mut avail, mut total, mut free) = (0u64, 0u64, 0u64);
        // SAFETY: `wide` is a null-ended UTF-16 path, and the three pointers go to live u64
        // values for the call.
        let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
        (ok != 0).then_some(avail)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        None
    }
}

// SAFETY: the function has the standard Win32 signature, and `free_bytes` passes a
// null-ended UTF-16 path and three pointers to live `u64` values.
#[cfg(windows)]
unsafe extern "system" {
    fn GetDiskFreeSpaceExW(
        lpDirectoryName: *const u16,
        lpFreeBytesAvailableToCaller: *mut u64,
        lpTotalNumberOfBytes: *mut u64,
        lpTotalNumberOfFreeBytes: *mut u64,
    ) -> i32;
}

/// True when a snapshot of the pinned revision has the pinned size of every file. A snapshot of
/// another revision has no sizes to compare offline, so it passes: the Hugging Face library and
/// this downloader both write a file under its final name only after the whole file is there.
fn pinned_sizes_ok(dir: &Path) -> bool {
    if dir.file_name().and_then(|n| n.to_str()) != Some(PINNED_REVISION) {
        return true;
    }
    MODEL_FILES.iter().all(|f| std::fs::metadata(dir.join(f.path)).is_ok_and(|m| m.len() == f.size))
}

/// The snapshot the loaders would use now, or `None` when the cache holds no complete one.
fn existing_snapshot(cache_root: &Path) -> Option<PathBuf> {
    let mut found: Vec<PathBuf> = std::fs::read_dir(repo_dir(cache_root).join("snapshots"))
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_complete(p) && pinned_sizes_ok(p))
        .collect();
    found.sort();
    found.pop()
}

/// The files to download with the size of each: the Hub size when it gives one, else the
/// pinned size.
fn wanted_files(snapshot: &Snapshot) -> Result<Vec<(&'static ModelFile, u64)>, ModelError> {
    MODEL_FILES
        .iter()
        .map(|file| {
            let given = snapshot.files.iter().find(|f| f.path == file.path);
            let size = given.map(|f| if f.size > 0 { f.size } else { file.size });
            match size {
                Some(size) if size > 0 => Ok((file, size)),
                _ => Err(ModelError::Missing(file.path.to_string())),
            }
        })
        .collect()
}

/// Make sure a complete model folder exists and answer it.
///
/// The order: the folder of [`ENV_MODEL`], then a complete snapshot in the cache, then the
/// download. The first two answer without a request, so a second start does nothing.
pub fn ensure_model_with(
    hub: &dyn Hub,
    cache_root: &Path,
    env_override: Option<&str>,
    token: Option<&str>,
    on_progress: &mut dyn FnMut(ModelProgress),
) -> Result<PathBuf, ModelError> {
    if let Some(dir) = env_override.map(str::trim).filter(|s| !s.is_empty()) {
        let dir = PathBuf::from(dir);
        return if is_complete(&dir) { Ok(dir) } else { Err(ModelError::Incomplete(dir)) };
    }
    if let Some(dir) = existing_snapshot(cache_root) {
        return Ok(dir);
    }

    let snapshot = hub.snapshot(MODEL_REPO, token)?;
    let wanted = wanted_files(&snapshot)?;
    let total: u64 = wanted.iter().map(|(_, size)| *size).sum();
    let dir = snapshot_dir(cache_root, &snapshot.revision);

    // The first byte waits for this check. The probe reads the disk of the cache folder. A
    // resumed download needs room only for the bytes that are not on the disk yet.
    let sizes: Vec<(&str, u64)> = wanted.iter().map(|(f, size)| (f.path, *size)).collect();
    let need = bytes_to_download(&dir, &sizes);
    let free = free_bytes(&repo_dir(cache_root).join("snapshots"));
    if !disk_ok(free, need) {
        return Err(ModelError::Disk { need: need + need * DISK_MARGIN / 100, free: free.unwrap_or(0), dir });
    }

    let mut done = 0u64;
    for (index, (file, size)) in wanted.iter().enumerate() {
        let base = done;
        let mut report = |file: &str, file_done: u64, file_total: u64| {
            on_progress(ModelProgress {
                file: file.to_string(),
                file_bytes: file_done,
                file_total,
                bytes_done: (base + file_done).min(total),
                bytes_total: total,
                file_index: index,
                file_count: wanted.len(),
            });
        };
        download_one(hub, &snapshot.revision, token, file.path, *size, &dir.join(file.path), &mut report)?;
        done += *size;
    }
    if is_complete(&dir) { Ok(dir) } else { Err(ModelError::Incomplete(dir)) }
}

/// [`ensure_model_with`] over HTTPS, with the setting read from the environment.
pub fn ensure_model(cache_root: &Path, token: Option<&str>, on_progress: &mut dyn FnMut(ModelProgress)) -> Result<PathBuf, ModelError> {
    let env = std::env::var(ENV_MODEL).ok();
    ensure_model_with(&HttpHub::default(), cache_root, env.as_deref(), token, on_progress)
}

/// The bytes that a download into `dir` still has to write: a final file of the right size
/// counts 0, a `.part` file counts the rest of its file, and anything else counts in full.
pub fn bytes_to_download(dir: &Path, files: &[(&str, u64)]) -> u64 {
    files
        .iter()
        .map(|&(path, size)| {
            let dest = dir.join(path);
            if std::fs::metadata(&dest).is_ok_and(|m| m.is_file() && m.len() == size) {
                return 0;
            }
            match std::fs::metadata(part_path(&dest)) {
                Ok(m) if m.len() <= size => size - m.len(),
                _ => size,
            }
        })
        .sum()
}

/// The half file of `dest`.
fn part_path(dest: &Path) -> PathBuf {
    let mut name = dest.as_os_str().to_os_string();
    name.push(".part");
    PathBuf::from(name)
}

/// Write one file to `dest`, resuming `<dest>.part` when it exists.
///
/// The file is read in 1 MiB pieces, so `report` runs often. A server that ignores the range
/// (`restarted`) makes the download start the file again from byte 0.
fn download_one(
    hub: &dyn Hub,
    revision: &str,
    token: Option<&str>,
    file: &str,
    expected: u64,
    dest: &Path,
    report: &mut dyn FnMut(&str, u64, u64),
) -> Result<(), ModelError> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| ModelError::Save(e.to_string()))?;
    }
    if dest.is_file() {
        let len = std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
        if len == expected {
            report(file, expected, expected);
            return Ok(());
        }
        // A file of another size is a broken download. The Hub size is the standard.
        std::fs::remove_file(dest).map_err(|e| ModelError::Save(e.to_string()))?;
    }

    let part = part_path(dest);
    let mut have = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > expected {
        std::fs::remove_file(&part).map_err(|e| ModelError::Save(e.to_string()))?;
        have = 0;
    }
    if have == expected {
        finish(&part, dest, file, expected, report)?;
        return Ok(());
    }

    // The request comes first: a failed start leaves no `.part` file behind.
    let body = hub.open_file(MODEL_REPO, revision, file, token, have)?;
    let mut out =
        std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(&part).map_err(|e| ModelError::Save(e.to_string()))?;
    if body.restarted {
        out.set_len(0).map_err(|e| ModelError::Save(e.to_string()))?;
        have = 0;
    }
    out.seek(SeekFrom::Start(have)).map_err(|e| ModelError::Save(e.to_string()))?;

    let mut reader = body.reader;
    let mut buf = vec![0u8; 1 << 20];
    let mut written = have;
    loop {
        let n = reader.read(&mut buf).map_err(|_| ModelError::Network)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n]).map_err(|e| ModelError::Save(e.to_string()))?;
        written += n as u64;
        report(file, written.min(expected), expected);
    }
    out.flush().map_err(|e| ModelError::Save(e.to_string()))?;
    drop(out);

    let len = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if len != expected {
        let _ = std::fs::remove_file(&part);
        return Err(ModelError::Size { file: file.to_string(), expected, got: len });
    }
    finish(&part, dest, file, expected, report)
}

/// Rename a checked `.part` to its final name, atomically where the system allows.
fn finish(part: &Path, dest: &Path, file: &str, expected: u64, report: &mut dyn FnMut(&str, u64, u64)) -> Result<(), ModelError> {
    if dest.exists() {
        std::fs::remove_file(dest).map_err(|e| ModelError::Save(e.to_string()))?;
    }
    std::fs::rename(part, dest).map_err(|e| ModelError::Save(e.to_string()))?;
    report(file, expected, expected);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_file_list_holds_the_four_loader_files() {
        assert_eq!(total_bytes(), 3_267_435_964);
        assert!(MODEL_FILES.iter().all(|f| f.size > 0));
    }

    #[test]
    fn the_disk_margin_is_ten_percent() {
        assert!(disk_ok(Some(1_100), 1_000));
        assert!(!disk_ok(Some(1_099), 1_000));
        assert!(disk_ok(None, 1_000));
    }

    #[test]
    fn the_errors_are_plain_sentences() {
        let e = ModelError::Network;
        assert!(e.to_string().contains("Check the connection"), "{e}");
        assert!(!e.to_string().contains("os error"), "{e}");
        let e = ModelError::Incomplete(PathBuf::from("D:/model"));
        assert!(e.to_string().contains("not complete"), "{e}");
        let e = ModelError::Size { file: "model.safetensors".into(), expected: 10, got: 4 };
        assert!(e.to_string().contains("Download the model again"), "{e}");
    }

    #[test]
    fn the_snapshot_folder_is_the_cache_layout() {
        let dir = snapshot_dir(Path::new("C:/hub"), "abc");
        assert_eq!(dir, Path::new("C:/hub/models--k2-fsa--OmniVoice/snapshots/abc"));
    }

    #[test]
    fn the_part_name_adds_the_suffix() {
        assert_eq!(part_path(Path::new("D:/m/model.safetensors")), PathBuf::from("D:/m/model.safetensors.part"));
    }
}
