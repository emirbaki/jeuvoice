//! The engine's training data preparation (`tools/reference/engine_ref/dataprep.py`).
//!
//! The Train tab sends clips to the engine for cleaning, for a Hugging Face dataset read and
//! for the two manifests. This module does the same work in Rust: it reads a clip as mono at
//! 24 kHz, limits the bursts, writes a 16-bit WAV, reports the band and builds the manifest
//! rows with the engine's own order and JSON. The plan holds the contract (P6) and the gaps.
//!
//! The engine is the standard. Every step below cites the engine's function, and
//! `tests/train_prep.rs` compares the output with the engine's own files.

mod adapter;
mod band;
mod hf_viewer;
mod manifest;
mod rng;
mod sos;

use std::path::{Path, PathBuf};

pub use adapter::{
    DOWNLOAD_FAILED, FetchError, FileBody, HF_TOKEN_MESSAGE, Hub, HttpHub, RepoFile, Snapshot,
    adapter_dir, fetch_adapter, fetch_adapter_with,
};
pub use hf_viewer::{HfQuery, HttpViewer, PAGE, VIEWER_ENDPOINT, Viewer, ViewerError, read_rows};
pub use manifest::{ManifestClip, Row, manifest_rows, prep_manifest, write_manifests};

/// Rate of every cleaned clip. The tokenizer and the trainer both read 24 kHz.
pub const TARGET_SR: u32 = 24_000;
/// A burst peak above this multiple of the speech level comes down.
pub const LIMIT: f64 = 2.5;
/// The lower ceiling for the first [`ONSET_S`] seconds, where a clip may start loud.
pub const ONSET_LIMIT: f64 = 1.6;
/// Length of the lower ceiling in seconds.
pub const ONSET_S: f64 = 0.6;
/// More clipped samples than this share of the clip throws the clip out.
pub const MAX_CLIPPED: f64 = 0.0005;
/// A clean clip is scaled to this peak.
pub const PEAK: f64 = 0.72;

/// Reason of a clip that is clipped. The engine's words, and the app shows them.
pub const CLIPPED_MSG: &str = "The clip is clipped.";
/// Reason of a clip that no reader could open. The engine's words.
pub const UNREADABLE_MSG: &str = "The clip could not be read.";

/// One clip of a `/prep/clean` request: the id and the file.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipSpec {
    pub id: String,
    pub audio: String,
}

/// One cleaned or fetched clip, as the `/prep/*` jobs report it.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipResult {
    pub id: String,
    /// The written WAV, or `""` when the clip is left out.
    pub audio: String,
    pub duration_s: f32,
    pub band_khz: f32,
    /// Empty on the clean path, where the source has no text.
    pub text: String,
    /// The plain reason when the clip is left out.
    pub excluded: Option<String>,
}

/// One row of a Hugging Face dataset: the samples as the dataset gave them.
#[derive(Clone, Debug, PartialEq)]
pub struct HfRow {
    pub samples: Vec<f32>,
    pub rate: u32,
    pub text: String,
}

/// Why the preparation could not write its files. `Display` is plain English.
#[derive(Debug)]
pub enum PrepError {
    /// A file could not be read as audio. The clean path turns this into an exclusion.
    Read { path: PathBuf, detail: String },
    Folder { path: PathBuf, detail: String },
    Write { path: PathBuf, detail: String },
}

impl std::fmt::Display for PrepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read { path, .. } => write!(f, "The file {} could not be read as audio.", path.display()),
            Self::Folder { path, .. } => write!(f, "The folder {} could not be made.", path.display()),
            Self::Write { path, .. } => write!(f, "The file {} could not be saved.", path.display()),
        }
    }
}

impl std::error::Error for PrepError {}

fn folder_error(path: &Path, detail: String) -> PrepError {
    PrepError::Folder { path: path.to_path_buf(), detail }
}

fn write_error(path: &Path, detail: String) -> PrepError {
    PrepError::Write { path: path.to_path_buf(), detail }
}

/// Read a clip as mono `f32` at [`TARGET_SR`]: the mean of the channels, then a resample.
pub fn load_mono(path: &Path) -> Result<Vec<f32>, PrepError> {
    let audio = crate::audio::decode(path).map_err(|e| PrepError::Read { path: path.to_path_buf(), detail: e.to_string() })?;
    if audio.rate == TARGET_SR {
        Ok(audio.samples)
    } else {
        Ok(crate::audio::resample(&audio, TARGET_SR).samples)
    }
}

/// The engine's clip test: more than [`MAX_CLIPPED`] of the samples sit over 0.99.
pub fn is_clipped(y: &[f32]) -> bool {
    if y.is_empty() {
        return false;
    }
    let over = y.iter().filter(|v| v.abs() > 0.99).count();
    over as f64 / y.len() as f64 > MAX_CLIPPED
}

/// The engine's `limit_bursts`, then its peak scale: a high-pass filter, a limiter that
/// follows the speech level and a peak of [`PEAK`]. The input is `y` at `rate`.
pub fn limit_bursts(y: &[f32], rate: u32) -> Vec<f32> {
    let (hp, _rms, gain) = steps(y, rate);
    let out: Vec<f64> = hp.iter().zip(&gain).map(|(v, g)| v * g).collect();
    let peak = out.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let k = PEAK / peak.max(1e-6);
    out.iter().map(|v| (v * k) as f32).collect()
}

/// The three arrays inside [`limit_bursts`], for the comparison with the engine: the
/// filtered wave, the RMS envelope and the gain.
pub fn steps(y: &[f32], rate: u32) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = y.iter().map(|&v| v as f64).collect();
    let hp = sos::highpass_70(&x);

    // `rms = sqrt(uniform_filter1d(y * y, 0.05 * sr) + 1e-12)` in float64.
    let squares: Vec<f64> = hp.iter().map(|v| v * v).collect();
    let window = (0.05 * rate as f64) as usize;
    let rms: Vec<f64> = box_mean(&squares, window).iter().map(|v| (v + 1e-12).sqrt()).collect();

    // The speech level: the median of the frames over 0.02, else the loudest frame.
    let level = speech_level(&rms);

    // The ceiling: the onset value for the first 0.6 s, then a line to the limit.
    let ceiling = ceiling(rate, y.len());
    let gain: Vec<f64> = (0..y.len())
        .map(|i| f64::min(1.0, ceiling[i] * level / rms.get(i).copied().unwrap_or(0.0).max(1e-12)))
        .collect();
    // Smooth the gain, as the engine does: a 30 ms maximum, then a 20 ms mean.
    let max_window = (0.03 * rate as f64) as usize;
    let smooth: Vec<f64> = sliding_max(&gain.iter().map(|g| 1.0 - g).collect::<Vec<f64>>(), max_window)
        .iter()
        .map(|v| 1.0 - v)
        .collect();
    let gain = box_mean(&smooth, (0.02 * rate as f64) as usize);
    (hp, rms, gain)
}

fn speech_level(rms: &[f64]) -> f64 {
    let mut over: Vec<f64> = rms.iter().copied().filter(|v| *v > 0.02).collect();
    if over.is_empty() {
        return rms.iter().copied().fold(0.0f64, f64::max);
    }
    over.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = over.len();
    if n % 2 == 1 { over[n / 2] } else { (over[n / 2 - 1] + over[n / 2]) / 2.0 }
}

fn ceiling(rate: u32, len: usize) -> Vec<f64> {
    let mut out = vec![LIMIT; len];
    let a = ((ONSET_S * rate as f64) as usize).min(len);
    let b = (((ONSET_S + 0.2) * rate as f64) as usize).min(len);
    for v in out.iter_mut().take(a) {
        *v = ONSET_LIMIT;
    }
    if b > a {
        // `np.linspace(ONSET_LIMIT, LIMIT, b - a)`: the last value is the limit itself.
        let n = b - a;
        let step = (LIMIT - ONSET_LIMIT) / (n - 1) as f64;
        for i in 0..n {
            out[a + i] = if i + 1 == n { LIMIT } else { ONSET_LIMIT + i as f64 * step };
        }
    }
    out
}

/// `scipy.ndimage.uniform_filter1d(x, size, mode="reflect")`: the mean over the window
/// `[i - size / 2, i - size / 2 + size)` on a half-sample reflected edge.
fn box_mean(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size == 0 {
        return x.to_vec();
    }
    let edge = size / 2;
    let ext_len = n + 2 * edge + 1;
    let mut prefix = vec![0.0f64; ext_len + 1];
    for i in 0..ext_len {
        prefix[i + 1] = prefix[i] + x[reflect(i as isize - edge as isize, n)];
    }
    (0..n).map(|i| (prefix[i + size] - prefix[i]) / size as f64).collect()
}

/// `scipy.ndimage.maximum_filter1d` with the same window and the same edge.
fn sliding_max(x: &[f64], size: usize) -> Vec<f64> {
    let n = x.len();
    if n == 0 || size == 0 {
        return x.to_vec();
    }
    let edge = size / 2;
    (0..n)
        .map(|i| {
            let start = i as isize - edge as isize;
            (0..size).fold(f64::NEG_INFINITY, |m, k| m.max(x[reflect(start + k as isize, n)]))
        })
        .collect()
}

/// The half-sample reflection of `scipy.ndimage` (`d c b a | a b c d`): `-1` gives `0`.
fn reflect(mut i: isize, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let period = 2 * n as isize;
    i %= period;
    if i < 0 {
        i += period;
    }
    let i = i as usize;
    if i < n { i } else { period as usize - 1 - i }
}

/// The key numbers of an exclusion: no file, and the engine's zero values.
fn excluded(id: &str, reason: &str) -> ClipResult {
    ClipResult {
        id: id.to_string(),
        audio: String::new(),
        duration_s: 0.0,
        band_khz: 0.0,
        text: String::new(),
        excluded: Some(reason.to_string()),
    }
}

/// Clean one clip: write `<out_dir>/<id>.wav` at 24 kHz, or report why it is left out.
///
/// The order is the engine's: read, clip test, filter, peak, write. A clip that no reader
/// opens is an exclusion, not an error, so one bad file never stops the run.
pub fn clean_clip(id: &str, path: &Path, out_dir: &Path) -> Result<ClipResult, PrepError> {
    let y = match load_mono(path) {
        Ok(y) => y,
        Err(_) => return Ok(excluded(id, UNREADABLE_MSG)),
    };
    if is_clipped(&y) {
        return Ok(excluded(id, CLIPPED_MSG));
    }
    let out = limit_bursts(&y, TARGET_SR);
    std::fs::create_dir_all(out_dir).map_err(|e| folder_error(out_dir, e.to_string()))?;
    let dest = out_dir.join(format!("{id}.wav"));
    write_wav_i16(&dest, &out, TARGET_SR)?;
    Ok(ClipResult {
        id: id.to_string(),
        audio: dest.display().to_string(),
        duration_s: round2(out.len() as f64 / TARGET_SR as f64),
        band_khz: round1(band::band_khz(&out, TARGET_SR) as f64),
        text: String::new(),
        excluded: None,
    })
}

/// Clean a whole `/prep/clean` request, in the caller's order.
pub fn prep_clean(clips: &[ClipSpec], out_dir: &Path) -> Result<Vec<ClipResult>, PrepError> {
    std::fs::create_dir_all(out_dir).map_err(|e| folder_error(out_dir, e.to_string()))?;
    clips.iter().map(|c| clean_clip(&c.id, Path::new(&c.audio), out_dir)).collect()
}

/// Write the Hugging Face rows as clips: 24 kHz, mono, named `<repo>-<n:05>`.
///
/// This path has no burst limiter, no level change and no clip test, as the engine's
/// `make_hf_run` has none: the dataset's own clips are already the audio.
pub fn prep_hf(rows: &[HfRow], repo: &str, out_dir: &Path) -> Result<Vec<ClipResult>, PrepError> {
    std::fs::create_dir_all(out_dir).map_err(|e| folder_error(out_dir, e.to_string()))?;
    let leaf = std::path::Path::new(&repo.replace('/', "__"))
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| repo.replace('/', "__"));
    let mut out = Vec::with_capacity(rows.len());
    for (n, row) in rows.iter().enumerate() {
        let mono = if row.rate == TARGET_SR {
            row.samples.clone()
        } else {
            let audio = crate::audio::Audio { samples: row.samples.clone(), rate: row.rate };
            crate::audio::resample(&audio, TARGET_SR).samples
        };
        let id = format!("{leaf}-{:05}", n + 1);
        let dest = out_dir.join(format!("{id}.wav"));
        write_wav_i16(&dest, &mono, TARGET_SR)?;
        out.push(ClipResult {
            id,
            audio: dest.display().to_string(),
            duration_s: round2(mono.len() as f64 / TARGET_SR as f64),
            band_khz: round1(band::band_khz(&mono, TARGET_SR) as f64),
            text: row.text.clone(),
            excluded: None,
        });
    }
    Ok(out)
}

/// `round(x, 2)` for a duration in seconds.
fn round2(x: f64) -> f32 {
    (x * 100.0).round() as f32 / 100.0
}

/// `round(x, 1)` for a band in kHz.
fn round1(x: f64) -> f32 {
    (x * 10.0).round() as f32 / 10.0
}

/// Write 16-bit PCM, the engine's format: `floor(x * 32768)`, clamped.
pub(crate) fn write_wav_i16(path: &Path, samples: &[f32], rate: u32) -> Result<(), PrepError> {
    let spec = hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| write_error(path, e.to_string()))?;
    for &v in samples {
        let s = (v as f64 * 32768.0).floor().clamp(-32768.0, 32767.0) as i16;
        w.write_sample(s).map_err(|e| write_error(path, e.to_string()))?;
    }
    w.finalize().map_err(|e| write_error(path, e.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reflect_edge_matches_the_engine() {
        // scipy.ndimage mode="reflect" on 1..8: -1 → 0, -2 → 1, 8 → 7, 9 → 6.
        assert_eq!(reflect(-1, 8), 0);
        assert_eq!(reflect(-2, 8), 1);
        assert_eq!(reflect(8, 8), 7);
        assert_eq!(reflect(9, 8), 6);
        assert_eq!(reflect(0, 1), 0);
    }

    #[test]
    fn an_even_box_window_starts_half_before_the_index() {
        // scipy: uniform_filter1d([1..8], 4) = [1.5, 1.75, 2.5, 3.5, 4.5, 5.5, 6.5, 7.25].
        let x: Vec<f64> = (1..=8).map(|v| v as f64).collect();
        assert_eq!(box_mean(&x, 4), vec![1.5, 1.75, 2.5, 3.5, 4.5, 5.5, 6.5, 7.25]);
        // scipy: maximum_filter1d([1..8], 3) = [2, 3, 4, 5, 6, 7, 8, 8].
        assert_eq!(sliding_max(&x, 3), vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.0]);
    }

    #[test]
    fn the_onset_ceiling_ramps_to_the_limit() {
        // The engine's `int(0.6 * sr)` and `int(0.8 * sr)`: the lower ceiling runs to 14400,
        // the ramp to 19200, so the middle of the ramp sits at 0.7 s.
        let c = ceiling(TARGET_SR, TARGET_SR as usize);
        assert_eq!(c[0], ONSET_LIMIT);
        assert_eq!(c[14_400], ONSET_LIMIT);
        assert_eq!(*c.last().unwrap(), LIMIT);
        assert!((c[16_800] - (ONSET_LIMIT + LIMIT) / 2.0).abs() < 1e-3, "{}", c[16_800]);
        assert!(c.windows(1201).all(|w| w[0] <= w[1200]), "the ramp only goes up");
    }

    #[test]
    fn a_short_clip_still_has_a_ceiling() {
        let c = ceiling(TARGET_SR, 100);
        assert_eq!(c.len(), 100);
        assert!(c.iter().all(|v| *v == ONSET_LIMIT));
    }

    #[test]
    fn the_speech_level_is_the_median_over_the_threshold() {
        assert_eq!(speech_level(&[0.0, 0.01, 0.1, 0.2, 0.3]), 0.2);
        assert_eq!(speech_level(&[0.1, 0.2, 0.3, 0.4]), 0.25);
        // Nothing over the threshold: the loudest frame.
        assert_eq!(speech_level(&[0.0, 0.001, 0.002]), 0.002);
    }
}
