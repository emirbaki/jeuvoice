//! Hugging Face dataset rows through the dataset viewer API.
//!
//! The Python engine read a dataset with `datasets.load_dataset(..., streaming=True)`. This
//! reader uses the dataset viewer instead (`https://datasets-server.huggingface.co`), so no
//! Parquet or Arrow reader is necessary:
//!
//! 1. `/splits` gives the configs and the splits. When the user gives no config, the reader
//!    takes the first config that has the split.
//! 2. `/rows` gives one page of at most 100 rows. Each audio cell holds the URL of one audio
//!    file, which the reader downloads and decodes.
//!
//! The viewer works only for the datasets that it can show. A local dataset folder
//! (`load_from_disk`) does not work here.

use std::path::Path;

use super::HfRow;
use super::adapter::HF_TOKEN_MESSAGE;

/// The public dataset viewer.
pub const VIEWER_ENDPOINT: &str = "https://datasets-server.huggingface.co";
/// The largest page that `/rows` gives.
pub const PAGE: usize = 100;

/// Which rows to read.
#[derive(Clone, Debug, PartialEq)]
pub struct HfQuery {
    pub repo: String,
    /// `None` takes the first config that has the split.
    pub config: Option<String>,
    pub split: String,
    pub audio_col: String,
    /// `None` gives empty text: Whisper makes the text later.
    pub text_col: Option<String>,
    /// `None` reads every row.
    pub limit: Option<u32>,
    pub token: Option<String>,
}

/// Why the rows could not be read. `Display` is plain English for the UI.
#[derive(Clone, Debug, PartialEq)]
pub enum ViewerError {
    /// Hugging Face refused the token (401 or 403).
    Token,
    /// The dataset does not exist, or it is private and the token cannot read it (404).
    NotFound(String),
    /// The dataset has no split with this name.
    NoSplit(String),
    /// The rows have no audio column with this name.
    NoColumn(String),
    /// The viewer cannot show this dataset.
    NoViewer(String),
    /// The connection or the server failed.
    Download,
    /// An audio file of a row could not be read.
    Audio(String),
    /// A file could not be saved on this disk.
    Save(String),
}

impl std::fmt::Display for ViewerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Token => f.write_str(HF_TOKEN_MESSAGE),
            Self::NotFound(repo) => write!(
                f,
                "The dataset {repo} was not found. Check the name. For a private dataset, add your Hugging Face token in Settings."
            ),
            Self::NoSplit(split) => write!(f, "The dataset has no split named {split}. Check the split name."),
            Self::NoColumn(col) => write!(f, "The dataset has no audio column named {col}. Check the column name."),
            Self::NoViewer(repo) => write!(
                f,
                "Hugging Face cannot show the rows of {repo}, so JeuVoice cannot read it. Use a dataset that has a working dataset viewer."
            ),
            Self::Download => f.write_str("The dataset could not be downloaded. Check the connection and try again."),
            Self::Audio(detail) => write!(f, "An audio file of the dataset could not be read: {detail}"),
            Self::Save(detail) => write!(f, "A dataset file could not be saved: {detail}"),
        }
    }
}

impl std::error::Error for ViewerError {}

/// What the reader needs from the dataset viewer. The trait keeps the tests off the network.
pub trait Viewer: Send + Sync {
    /// GET one API path, for example `/splits?dataset=user/name`. Answers the status and the
    /// body. Only a failed connection is an error here.
    fn api(&self, path: &str, token: Option<&str>) -> Result<(u16, Vec<u8>), ViewerError>;
    /// GET one audio file from the URL that a row gave. The URL is signed, so it needs no token.
    fn asset(&self, url: &str) -> Result<Vec<u8>, ViewerError>;
}

/// The viewer over plain HTTPS.
pub struct HttpViewer {
    pub endpoint: String,
}

impl Default for HttpViewer {
    fn default() -> Self {
        Self { endpoint: VIEWER_ENDPOINT.into() }
    }
}

fn agent() -> ureq::Agent {
    // Every status comes back, so the caller can tell a refused token from a missing dataset.
    ureq::Agent::new_with_config(ureq::Agent::config_builder().http_status_as_error(false).build())
}

impl Viewer for HttpViewer {
    fn api(&self, path: &str, token: Option<&str>) -> Result<(u16, Vec<u8>), ViewerError> {
        let url = format!("{}{path}", self.endpoint.trim_end_matches('/'));
        let mut req = agent().get(&url);
        if let Some(token) = token.map(str::trim).filter(|t| !t.is_empty()) {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        let res = req.call().map_err(|_| ViewerError::Download)?;
        let status = res.status().as_u16();
        let body = res.into_body().read_to_vec().map_err(|_| ViewerError::Download)?;
        Ok((status, body))
    }

    fn asset(&self, url: &str) -> Result<Vec<u8>, ViewerError> {
        let res = agent().get(url).call().map_err(|_| ViewerError::Download)?;
        if !res.status().is_success() {
            return Err(ViewerError::Download);
        }
        // An audio file can be larger than the default body limit of 10 MB.
        res.into_body().with_config().limit(512 * 1024 * 1024).read_to_vec().map_err(|_| ViewerError::Download)
    }
}

/// Read the rows of `q` as decoded audio and text.
///
/// `scratch` holds one audio file at a time while the reader decodes it. `progress` gets the
/// count of clips read so far. `cancelled` is asked before each clip: a cancel keeps the clips
/// that the reader read before it.
pub fn read_rows(
    viewer: &dyn Viewer,
    q: &HfQuery,
    scratch: &Path,
    progress: &mut dyn FnMut(usize),
    cancelled: &dyn Fn() -> bool,
) -> Result<Vec<HfRow>, ViewerError> {
    std::fs::create_dir_all(scratch).map_err(|e| ViewerError::Save(e.to_string()))?;
    let token = q.token.as_deref();
    let config = pick_config(viewer, q, token)?;
    let limit = q.limit.map(|n| n as usize);
    let mut rows = Vec::new();
    let mut offset = 0usize;
    loop {
        let want = limit.map_or(PAGE, |l| l.saturating_sub(rows.len()).min(PAGE));
        if want == 0 {
            break;
        }
        let path = format!(
            "/rows?dataset={}&config={}&split={}&offset={offset}&length={want}",
            encode(&q.repo),
            encode(&config),
            encode(&q.split)
        );
        let page = get_json(viewer, &path, token, &q.repo)?;
        let items = page.get("rows").and_then(|v| v.as_array()).ok_or(ViewerError::Download)?;
        if items.is_empty() {
            break;
        }
        for item in items {
            if cancelled() {
                return Ok(rows);
            }
            let row = item.get("row").ok_or(ViewerError::Download)?;
            rows.push(read_row(viewer, row, q, scratch)?);
            progress(rows.len());
            if limit.is_some_and(|l| rows.len() >= l) {
                return Ok(rows);
            }
        }
        offset += items.len();
        let total = page.get("num_rows_total").and_then(|v| v.as_u64()).map(|n| n as usize);
        if total.is_some_and(|t| offset >= t) {
            break;
        }
    }
    Ok(rows)
}

/// The config to read: the given one when it has the split, else the first that has it.
fn pick_config(viewer: &dyn Viewer, q: &HfQuery, token: Option<&str>) -> Result<String, ViewerError> {
    let splits = get_json(viewer, &format!("/splits?dataset={}", encode(&q.repo)), token, &q.repo)?;
    let list = splits.get("splits").and_then(|v| v.as_array()).ok_or(ViewerError::Download)?;
    list.iter()
        .filter(|s| s.get("split").and_then(|v| v.as_str()) == Some(q.split.as_str()))
        .filter_map(|s| s.get("config").and_then(|v| v.as_str()))
        .find(|c| q.config.as_deref().is_none_or(|want| want == *c))
        .map(str::to_string)
        .ok_or_else(|| ViewerError::NoSplit(q.split.clone()))
}

fn get_json(viewer: &dyn Viewer, path: &str, token: Option<&str>, repo: &str) -> Result<serde_json::Value, ViewerError> {
    let (status, body) = viewer.api(path, token)?;
    match status {
        200..=299 => serde_json::from_slice(&body).map_err(|_| ViewerError::Download),
        401 | 403 => Err(ViewerError::Token),
        404 => Err(ViewerError::NotFound(repo.to_string())),
        500..=599 if status != 501 => Err(ViewerError::Download),
        _ => Err(ViewerError::NoViewer(repo.to_string())),
    }
}

/// One row: download its audio file, decode it to mono, and take its text.
fn read_row(viewer: &dyn Viewer, row: &serde_json::Value, q: &HfQuery, scratch: &Path) -> Result<HfRow, ViewerError> {
    let cell = row.get(&q.audio_col).ok_or_else(|| ViewerError::NoColumn(q.audio_col.clone()))?;
    // The viewer gives a list of assets. Some answers give one object.
    let asset = match cell {
        serde_json::Value::Array(items) => items.first(),
        other => Some(other),
    };
    let asset = asset.ok_or_else(|| ViewerError::NoColumn(q.audio_col.clone()))?;
    let src = asset.get("src").and_then(|v| v.as_str()).ok_or_else(|| ViewerError::NoColumn(q.audio_col.clone()))?;
    let kind = asset.get("type").and_then(|v| v.as_str()).unwrap_or("");
    let bytes = viewer.asset(src)?;
    let file = scratch.join(format!("viewer-clip.{}", extension(kind, src)));
    std::fs::write(&file, &bytes).map_err(|e| ViewerError::Save(e.to_string()))?;
    let audio = crate::audio::decode(&file).map_err(|e| ViewerError::Audio(e.to_string()));
    let _ = std::fs::remove_file(&file);
    let audio = audio?;
    let text = q
        .text_col
        .as_ref()
        .and_then(|col| row.get(col))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    Ok(HfRow { samples: audio.samples, rate: audio.rate, text })
}

/// A file extension for the decoder's hint: from the media type, else from the URL.
fn extension(kind: &str, src: &str) -> String {
    let from_type = match kind {
        "audio/wav" | "audio/x-wav" | "audio/wave" => Some("wav"),
        "audio/mpeg" | "audio/mp3" => Some("mp3"),
        "audio/flac" | "audio/x-flac" => Some("flac"),
        "audio/ogg" => Some("ogg"),
        "audio/mp4" | "audio/m4a" => Some("m4a"),
        _ => None,
    };
    if let Some(ext) = from_type {
        return ext.into();
    }
    let path = src.split(['?', '#']).next().unwrap_or("");
    path.rsplit_once('.')
        .map(|(_, ext)| ext)
        .filter(|ext| !ext.is_empty() && ext.len() <= 4 && ext.chars().all(|c| c.is_ascii_alphanumeric()))
        .unwrap_or("bin")
        .to_ascii_lowercase()
}

/// Percent-encode a query value. `/` stays, as the viewer takes `user/name` as it is.
fn encode(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for b in value.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~' | b'/') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_extension_comes_from_the_type_then_the_url() {
        assert_eq!(extension("audio/flac", "https://x/a.wav"), "flac");
        assert_eq!(extension("", "https://x/a.MP3?sig=1"), "mp3");
        assert_eq!(extension("", "https://x/audio"), "bin");
    }

    #[test]
    fn the_encoder_keeps_the_slash() {
        assert_eq!(encode("user/my set"), "user/my%20set");
        assert_eq!(encode("ç"), "%C3%A7");
    }
}
