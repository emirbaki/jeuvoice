//! The LoRA adapter download from Hugging Face, into the engine's folder layout.
//!
//! The engine's `fetch.py` calls `snapshot_download` twice: first with the subfolder as the
//! allowed pattern, then with every file, so a repo that keeps the adapter at its root also
//! works. Success is `<data>/models/<repo with "/" as "__">/<subfolder>/adapter_config.json`.
//!
//! Two plain errors matter to the user: a bad token and a repo that is not there. Both are
//! [`FetchError`] display texts.

use std::path::{Path, PathBuf};

/// The engine's words for a refused token.
pub const HF_TOKEN_MESSAGE: &str = "Add your Hugging Face token in Settings.";
/// The engine's words for a download that wrote nothing.
pub const DOWNLOAD_FAILED: &str = "The model files could not be downloaded. Check the connection and try again.";

/// Why an adapter download failed. `Display` is plain English for the UI.
#[derive(Clone, Debug, PartialEq)]
pub enum FetchError {
    /// Hugging Face refused the token (401 or 403).
    Token,
    /// The repo does not exist (404). It holds the repo id.
    NotFound(String),
    /// The connection, the server or the files failed.
    Download,
    /// A file could not be saved on this disk.
    Save(String),
}

impl std::fmt::Display for FetchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Token => f.write_str(HF_TOKEN_MESSAGE),
            Self::NotFound(repo) => write!(f, "The model repository {repo} was not found. Check the name."),
            Self::Download => f.write_str(DOWNLOAD_FAILED),
            Self::Save(detail) => write!(f, "The adapter files could not be saved: {detail}"),
        }
    }
}

impl std::error::Error for FetchError {}

/// The folder a repo lands in, as `fetch.adapter_dir` builds it.
pub fn adapter_dir(data_dir: &Path, repo: &str, subfolder: Option<&str>) -> PathBuf {
    let root = data_dir.join("models").join(repo.replace('/', "__"));
    match subfolder {
        Some(s) if !s.is_empty() => root.join(s),
        _ => root,
    }
}

/// One file of a repo with its size, as the Hub API reports it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepoFile {
    /// The path inside the repo, with `/` between the folders.
    pub path: String,
    /// The bytes. Zero when the Hub API gives no size.
    pub size: u64,
}

/// One repo revision and the files it holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snapshot {
    /// The commit sha of the revision.
    pub revision: String,
    pub files: Vec<RepoFile>,
}

/// One file body, read from a byte offset.
pub struct FileBody {
    pub reader: Box<dyn std::io::Read + Send>,
    /// True when the server ignored the range and sent the whole file from byte 0.
    pub restarted: bool,
}

/// What the download needs from Hugging Face: the file list of a repo, and one file.
///
/// The trait keeps the tests off the network and lets the app hold the token in one place.
pub trait Hub {
    /// Every file path in the repo, or the plain error.
    fn files(&self, repo: &str, token: Option<&str>) -> Result<Vec<String>, FetchError>;
    /// Download one repo file to `dest`, which the caller has not made yet.
    fn download(&self, repo: &str, file: &str, token: Option<&str>, dest: &Path) -> Result<(), FetchError>;
    /// The revision of the repo and every file with its size.
    fn snapshot(&self, repo: &str, token: Option<&str>) -> Result<Snapshot, FetchError>;
    /// The body of one file of `revision`, from `offset` to the end.
    ///
    /// The caller resumes a half file with `offset`. A server without range support answers
    /// 200 with the whole file, and then `restarted` is true.
    fn open_file(&self, repo: &str, revision: &str, file: &str, token: Option<&str>, offset: u64) -> Result<FileBody, FetchError>;
}

/// The download over plain HTTPS, against `endpoint` (`https://huggingface.co`).
pub struct HttpHub {
    pub endpoint: String,
}

impl Default for HttpHub {
    fn default() -> Self {
        Self { endpoint: "https://huggingface.co".into() }
    }
}

fn agent() -> ureq::Agent {
    // Every status comes back, so the caller can tell a refused token from a missing repo.
    ureq::Agent::new_with_config(ureq::Agent::config_builder().http_status_as_error(false).build())
}

impl HttpHub {
    fn get(&self, url: &str, token: Option<&str>) -> Result<(u16, ureq::Body), FetchError> {
        let mut req = agent().get(url);
        if let Some(token) = token.map(str::trim).filter(|t| !t.is_empty()) {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        let res = req.call().map_err(|_| FetchError::Download)?;
        let status = res.status().as_u16();
        Ok((status, res.into_body()))
    }
}

impl Hub for HttpHub {
    fn files(&self, repo: &str, token: Option<&str>) -> Result<Vec<String>, FetchError> {
        let url = format!("{}/api/models/{}", self.endpoint.trim_end_matches('/'), repo);
        let (status, mut body) = self.get(&url, token)?;
        match status {
            200..=299 => {}
            401 | 403 => return Err(FetchError::Token),
            404 => return Err(FetchError::NotFound(repo.to_string())),
            _ => return Err(FetchError::Download),
        }
        let bytes = body.read_to_vec().map_err(|_| FetchError::Download)?;
        let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| FetchError::Download)?;
        let siblings = json.get("siblings").and_then(|v| v.as_array()).ok_or(FetchError::Download)?;
        Ok(siblings
            .iter()
            .filter_map(|s| s.get("rfilename").and_then(|v| v.as_str()).map(str::to_string))
            .collect())
    }

    fn download(&self, repo: &str, file: &str, token: Option<&str>, dest: &Path) -> Result<(), FetchError> {
        let url = format!("{}/{}/resolve/main/{}", self.endpoint.trim_end_matches('/'), repo, file);
        let (status, body) = self.get(&url, token)?;
        match status {
            200..=299 => {}
            401 | 403 => return Err(FetchError::Token),
            404 => return Err(FetchError::Download),
            _ => return Err(FetchError::Download),
        }
        if let Some(dir) = dest.parent() {
            std::fs::create_dir_all(dir).map_err(|e| FetchError::Save(e.to_string()))?;
        }
        let mut reader = body.into_reader();
        let mut out = std::fs::File::create(dest).map_err(|e| FetchError::Save(e.to_string()))?;
        std::io::copy(&mut reader, &mut out).map_err(|e| FetchError::Save(e.to_string()))?;
        Ok(())
    }

    fn snapshot(&self, repo: &str, token: Option<&str>) -> Result<Snapshot, FetchError> {
        // `blobs=true` adds the size of each file to the answer.
        let url = format!("{}/api/models/{}?blobs=true", self.endpoint.trim_end_matches('/'), repo);
        let (status, mut body) = self.get(&url, token)?;
        match status {
            200..=299 => {}
            401 | 403 => return Err(FetchError::Token),
            404 => return Err(FetchError::NotFound(repo.to_string())),
            _ => return Err(FetchError::Download),
        }
        let bytes = body.read_to_vec().map_err(|_| FetchError::Download)?;
        let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|_| FetchError::Download)?;
        let revision = json.get("sha").and_then(|v| v.as_str()).ok_or(FetchError::Download)?.to_string();
        let siblings = json.get("siblings").and_then(|v| v.as_array()).ok_or(FetchError::Download)?;
        let files = siblings
            .iter()
            .filter_map(|s| {
                let path = s.get("rfilename").and_then(|v| v.as_str())?.to_string();
                let size = s.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
                Some(RepoFile { path, size })
            })
            .collect();
        Ok(Snapshot { revision, files })
    }

    fn open_file(&self, repo: &str, revision: &str, file: &str, token: Option<&str>, offset: u64) -> Result<FileBody, FetchError> {
        let url = format!("{}/{}/resolve/{}/{}", self.endpoint.trim_end_matches('/'), repo, revision, file);
        let mut req = agent().get(&url);
        if let Some(token) = token.map(str::trim).filter(|t| !t.is_empty()) {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        if offset > 0 {
            req = req.header("Range", &format!("bytes={offset}-"));
        }
        let res = req.call().map_err(|_| FetchError::Download)?;
        let status = res.status().as_u16();
        let restarted = status == 200 && offset > 0;
        match status {
            // 206 is the range answer, 200 the whole file from byte 0.
            200 | 206 => Ok(FileBody { reader: Box::new(res.into_body().into_reader()), restarted }),
            401 | 403 => Err(FetchError::Token),
            404 => Err(FetchError::NotFound(repo.to_string())),
            _ => Err(FetchError::Download),
        }
    }
}

/// Download `repo` into `data_dir`, with the given hub. Answers the folder with
/// `adapter_config.json`.
pub fn fetch_adapter_with(
    hub: &dyn Hub,
    data_dir: &Path,
    repo: &str,
    subfolder: Option<&str>,
    token: Option<&str>,
) -> Result<PathBuf, FetchError> {
    if repo.trim().is_empty() {
        return Err(FetchError::Download);
    }
    let files = hub.files(repo, token)?;
    let mut candidates: Vec<Option<&str>> = Vec::new();
    if let Some(s) = subfolder.map(str::trim).filter(|s| !s.is_empty()) {
        candidates.push(Some(s));
    }
    candidates.push(None);

    for sub in candidates {
        let prefix = sub.map(|s| format!("{s}/"));
        let wanted: Vec<&String> = files
            .iter()
            .filter(|f| prefix.as_ref().is_none_or(|p| f.starts_with(p.as_str())))
            .collect();
        if wanted.is_empty() {
            continue;
        }
        let mut failed = false;
        for file in wanted {
            if file.split('/').any(|part| part == ".." || part.is_empty()) {
                failed = true;
                break;
            }
            let dest = data_dir_adapter_path(data_dir, repo, file);
            match hub.download(repo, file, token, &dest) {
                Ok(()) => {}
                Err(FetchError::Token) => return Err(FetchError::Token),
                Err(_) => {
                    failed = true;
                    break;
                }
            }
        }
        if failed {
            continue;
        }
        let dest = adapter_dir(data_dir, repo, sub);
        if dest.join("adapter_config.json").is_file() {
            return Ok(dest);
        }
    }
    Err(FetchError::Download)
}

/// The local file of one repo path: `models/<repo as __>/<the repo path>`.
fn data_dir_adapter_path(data_dir: &Path, repo: &str, file: &str) -> PathBuf {
    let root = data_dir.join("models").join(repo.replace('/', "__"));
    let mut out = root;
    for part in file.split('/') {
        out.push(part);
    }
    out
}

/// Download `repo` over HTTPS into `data_dir`.
pub fn fetch_adapter(data_dir: &Path, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, FetchError> {
    fetch_adapter_with(&HttpHub::default(), data_dir, repo, subfolder, token)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        files: Vec<String>,
        fail: Option<FetchError>,
    }

    impl Hub for Fake {
        fn files(&self, _repo: &str, _token: Option<&str>) -> Result<Vec<String>, FetchError> {
            match &self.fail {
                Some(e) => Err(e.clone()),
                None => Ok(self.files.clone()),
            }
        }

        fn download(&self, _repo: &str, file: &str, _token: Option<&str>, dest: &Path) -> Result<(), FetchError> {
            std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
            std::fs::write(dest, file.as_bytes()).map_err(|e| FetchError::Save(e.to_string()))?;
            Ok(())
        }

        // This fake serves the adapter path only.
        fn snapshot(&self, _repo: &str, _token: Option<&str>) -> Result<Snapshot, FetchError> {
            Err(FetchError::Download)
        }

        fn open_file(&self, _repo: &str, _revision: &str, _file: &str, _token: Option<&str>, _offset: u64) -> Result<FileBody, FetchError> {
            Err(FetchError::Download)
        }
    }

    #[test]
    fn the_subfolder_wins_and_the_files_keep_their_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = Fake { files: vec!["lora/adapter_config.json".into(), "lora/adapter_model.safetensors".into(), "README.md".into()], fail: None };
        let dir = fetch_adapter_with(&hub, tmp.path(), "org/repo", Some("lora"), None).expect("fetch");
        assert_eq!(dir, tmp.path().join("models/org__repo/lora"));
        assert!(dir.join("adapter_config.json").is_file());
        assert!(!tmp.path().join("models/org__repo/README.md").exists(), "only the subfolder came down");
    }

    #[test]
    fn the_root_is_the_second_try() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = Fake { files: vec!["adapter_config.json".into()], fail: None };
        let dir = fetch_adapter_with(&hub, tmp.path(), "org/repo", Some("lora"), None).expect("fetch");
        assert_eq!(dir, tmp.path().join("models/org__repo"));
    }

    /// The tr3 adapter sits at the root of its repo, so its preset has an empty subfolder.
    #[test]
    fn an_empty_subfolder_means_the_repo_root() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = Fake { files: vec!["adapter_config.json".into(), "adapter_model.safetensors".into()], fail: None };
        let dir = fetch_adapter_with(&hub, tmp.path(), "org/tr3", Some(""), None).expect("fetch");
        assert_eq!(dir, tmp.path().join("models/org__tr3"));
        assert!(dir.join("adapter_model.safetensors").is_file());
    }

    #[test]
    fn a_path_that_climbs_out_is_refused() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = Fake { files: vec!["../evil.json".into()], fail: None };
        assert_eq!(fetch_adapter_with(&hub, tmp.path(), "org/repo", None, None), Err(FetchError::Download));
    }

    #[test]
    fn an_empty_repo_is_a_download_error() {
        let tmp = tempfile::tempdir().unwrap();
        let hub = Fake { files: vec![], fail: None };
        assert_eq!(fetch_adapter_with(&hub, tmp.path(), "  ", None, None), Err(FetchError::Download));
    }

    #[test]
    fn the_folder_is_the_engine_layout() {
        let dir = adapter_dir(Path::new("D:/data"), "a/b", None);
        assert_eq!(dir, Path::new("D:/data/models/a__b"));
    }
}
