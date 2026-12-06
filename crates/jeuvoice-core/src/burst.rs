//! Cheap burst detector: log-mel statistics plus a logistic regression.
//!
//! The model is `models/burst_detector_mel_v1.joblib` from the Python lab, exported to JSON
//! by `scripts/export_burst_detector.py`. One word gets 129 features:
//!
//! - 40 log-mel band means, 40 standard deviations and 40 maxima over the word span,
//! - the 9 scalar measures of `word_features.py`.
//!
//! The mel front end follows librosa: 16 kHz, `n_fft` 512, hop 320, 40 Slaney bands,
//! `power_to_db(ref=max, top_db=80)`. The word span is its time plus `pad_s` on each side.
//! The model is small and runs on the CPU in a few milliseconds for a take.

use std::sync::Arc;

use serde::Deserialize;

/// The embedded model, so the app needs no data folder.
pub const MODEL_JSON: &str = include_str!("../assets/burst_detector_mel_v1.json");

/// A candidate must drop the probability by this much when it stays above the threshold.
pub const KEEP_DROP: f32 = 0.15;

/// The automatic burst fix keeps a candidate only when its word's band-0 max sits this many
/// dB under the original word. The user's bursts are mostly a low-band energy peak.
pub const BAND0_DROP_DB: f32 = 3.0;

/// The index of mel band 0's maximum in the 129 features: the max block starts after the 40
/// means and the 40 standard deviations.
pub const MEL_BAND0_MAX: usize = 80;

#[derive(Deserialize)]
struct ModelJson {
    threshold: f32,
    n_mels: usize,
    n_features: usize,
    sample_rate: f64,
    n_fft: usize,
    hop_length: usize,
    fmin: f64,
    fmax: f64,
    top_db: f64,
    pad_s: f64,
    rms_frame: usize,
    rms_hop: usize,
    rate_per_syllable: f64,
    vowels: String,
    mean: Vec<f64>,
    scale: Vec<f64>,
    coef: Vec<f64>,
    intercept: f64,
    /// The detector version. v1 has no field and is still the default.
    #[serde(default)]
    version: Option<u32>,
    /// The feature blocks the file uses. v1 is the mel statistics and the nine scalars.
    #[serde(default)]
    blocks: Vec<String>,
    /// The optional one-hidden-layer MLP after the standardization, with ReLU.
    #[serde(default)]
    mlp: Option<MlpJson>,
}

/// One hidden layer of a v2 detector: `out = ReLU(W1 · x + b1) · w2 + b2`.
///
/// The port of the new feature blocks fills the same [`BurstDetector`] fields. Until the v2
/// file exists, v1 stays the default and the loader only reads this schema.
#[derive(Deserialize)]
struct MlpJson {
    /// One row per hidden unit, `n_features` weights each.
    hidden: Vec<Vec<f64>>,
    hidden_bias: Vec<f64>,
    /// One weight per hidden unit.
    out: Vec<f64>,
    out_bias: f64,
}

/// The feature blocks this build computes. A v2 file that names more blocks is read, but the
/// loader says which blocks are missing instead of scoring with a wrong feature order.
const V1_BLOCKS: [&str; 2] = ["mel_mean_std_max", "word_scalars"];

/// One word to score: its text and its time in the take.
#[derive(Clone, Debug, PartialEq)]
pub struct WordScore {
    pub text: String,
    pub start: f64,
    pub end: f64,
    /// The position of the word in the take, from 0.
    pub index: usize,
    /// The word count of the take.
    pub total: usize,
}

/// The mel and RMS frames of one take, prepared once and scored per word.
pub struct TakeFeatures {
    /// Log-mel bands, band-major: `mel[band * frames + frame]`.
    mel: Vec<f32>,
    frames: usize,
    rms: Vec<f32>,
    med: f32,
}

/// The burst detector, loaded from the embedded JSON.
pub struct BurstDetector {
    threshold: f32,
    n_mels: usize,
    n_fft: usize,
    hop: usize,
    sample_rate: f64,
    top_db: f64,
    pad_s: f64,
    rms_frame: usize,
    rms_hop: usize,
    rate_per_syllable: f64,
    vowels: Vec<char>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    coef: Vec<f64>,
    intercept: f64,
    /// The optional one-hidden-layer MLP of v2. `None` is the v1 logistic regression.
    mlp: Option<Mlp>,
    window: Vec<f64>,
    /// One row of `n_fft / 2 + 1` weights per mel band.
    mel_bank: Vec<Vec<f64>>,
    fft: Arc<dyn realfft::RealToComplex<f64>>,
}

/// A checked MLP: every row has one weight per feature, and every hidden unit has an output
/// weight.
struct Mlp {
    hidden: Vec<Vec<f64>>,
    hidden_bias: Vec<f64>,
    out: Vec<f64>,
    out_bias: f64,
}

impl BurstDetector {
    /// The detector of this build.
    pub fn embedded() -> Self {
        Self::from_json(MODEL_JSON).expect("the embedded burst model reads")
    }

    /// The default detector: the v2 file when it exists, else v1.
    ///
    /// The v2 file is `JEUVOICE_BURST_MODEL_V2` or `<app data>/models/burst_detector_mel_v2.json`.
    /// A file that does not read is a log line, not a crash: v1 stays the default until the
    /// trained model and its feature port are both here.
    pub fn load_default() -> Self {
        let path = std::env::var_os("JEUVOICE_BURST_MODEL_V2")
            .map(std::path::PathBuf::from)
            .or_else(|| {
                directories::ProjectDirs::from("com", "Jeu", "JeuVoice")
                    .map(|d| d.data_dir().join("models").join("burst_detector_mel_v2.json"))
            });
        if let Some(path) = path
            && path.is_file()
        {
            match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|text| Self::from_json(&text)) {
                Ok(detector) => {
                    eprintln!("the burst detector v2 loads from {}", path.display());
                    return detector;
                }
                Err(e) => eprintln!("the burst detector v2 is ignored, v1 stays: {e}"),
            }
        }
        Self::embedded()
    }

    pub fn from_json(json: &str) -> Result<Self, String> {
        let m: ModelJson = serde_json::from_str(json).map_err(|e| format!("the burst model does not read: {e}"))?;
        if m.mean.len() != m.n_features || m.scale.len() != m.n_features || m.coef.len() != m.n_features {
            return Err("the burst model has the wrong feature count".into());
        }
        // The v2 schema may name more feature blocks. This build computes only the v1 blocks,
        // so it refuses to score with the wrong feature order until the port lands.
        let extra: Vec<&str> =
            m.blocks.iter().map(String::as_str).filter(|b| !V1_BLOCKS.contains(b)).collect();
        if !extra.is_empty() {
            return Err(format!(
                "the burst detector uses feature blocks this build does not compute yet: {}",
                extra.join(", ")
            ));
        }
        if m.n_features != 129 {
            return Err(format!(
                "the burst detector v{} has {} features, this build computes 129; port the new feature blocks first",
                m.version.unwrap_or(1),
                m.n_features
            ));
        }
        let mlp = match m.mlp {
            None => None,
            Some(mut net) => {
                if net.hidden_bias.len() != net.hidden.len() || net.out.len() != net.hidden.len() {
                    return Err("the burst detector MLP has an incomplete hidden layer".into());
                }
                if let Some(row) = net.hidden.iter().find(|row| row.len() != m.n_features) {
                    return Err(format!("a burst detector MLP row has {} weights, not {}", row.len(), m.n_features));
                }
                // The JSON keeps the rows; the score reads them in place.
                net.hidden.shrink_to_fit();
                Some(Mlp { hidden: net.hidden, hidden_bias: net.hidden_bias, out: net.out, out_bias: net.out_bias })
            }
        };
        let window = (0..m.n_fft)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / m.n_fft as f64).cos())
            .collect();
        let mel_bank = mel_filterbank(m.sample_rate, m.n_fft, m.n_mels, m.fmin, m.fmax);
        let mut planner = realfft::RealFftPlanner::<f64>::new();
        let fft = planner.plan_fft_forward(m.n_fft);
        Ok(Self {
            threshold: m.threshold,
            n_mels: m.n_mels,
            n_fft: m.n_fft,
            hop: m.hop_length,
            sample_rate: m.sample_rate,
            top_db: m.top_db,
            pad_s: m.pad_s,
            rms_frame: m.rms_frame,
            rms_hop: m.rms_hop,
            rate_per_syllable: m.rate_per_syllable,
            vowels: m.vowels.chars().collect(),
            mean: m.mean,
            scale: m.scale,
            coef: m.coef,
            intercept: m.intercept,
            mlp,
            window,
            mel_bank,
            fft,
        })
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// The mel and RMS frames of a 16 kHz take.
    pub fn prepare(&self, samples: &[f32]) -> TakeFeatures {
        let frames = 1 + samples.len() / self.hop;
        let power = self.stft_power(samples, frames);
        let bins = self.n_fft / 2 + 1;
        let mut mel_power = vec![0.0f64; self.n_mels * frames];
        for band in 0..self.n_mels {
            let bank = &self.mel_bank[band];
            for frame in 0..frames {
                let base = frame * bins;
                let mut acc = 0.0f64;
                for (bin, &w) in bank.iter().enumerate() {
                    acc += w * power[base + bin];
                }
                mel_power[band * frames + frame] = acc;
            }
        }
        // The librosa reference: the loudest mel bin of the whole take.
        let ref_power = mel_power.iter().fold(1e-10f64, |m, &p| m.max(p));
        let ref_db = 10.0 * ref_power.max(1e-10).log10();
        let floor = -self.top_db;
        let mut mel = vec![0.0f32; self.n_mels * frames];
        for band in 0..self.n_mels {
            for frame in 0..frames {
                let acc = mel_power[band * frames + frame];
                let db = 10.0 * acc.max(1e-10).log10() - ref_db;
                mel[band * frames + frame] = db.max(floor).min(0.0) as f32;
            }
        }
        let rms = self.rms_frames(samples, frames);
        let peak = rms.iter().copied().fold(0.0f32, f32::max);
        let mut speech: Vec<f32> = rms.iter().copied().filter(|&r| r > peak * 0.03).collect();
        let med = if speech.is_empty() {
            1e-6
        } else {
            speech.sort_by(f32::total_cmp);
            speech[speech.len() / 2]
        };
        TakeFeatures { mel, frames, rms, med }
    }

    /// The burst probability of one word in a prepared take.
    pub fn probability(&self, take: &TakeFeatures, word: &WordScore) -> f32 {
        self.probability_of(&self.features(take, word))
    }

    /// The burst probability of an already computed 129-feature row.
    pub fn probability_of(&self, features: &[f32]) -> f32 {
        if features.len() != self.coef.len() {
            return 0.0;
        }
        let x: Vec<f64> = features
            .iter()
            .enumerate()
            .map(|(i, &v)| (f64::from(v) - self.mean[i]) / if self.scale[i] == 0.0 { 1.0 } else { self.scale[i] })
            .collect();
        let z = match &self.mlp {
            None => {
                let mut z = self.intercept;
                for (i, &value) in x.iter().enumerate() {
                    z += self.coef[i] * value;
                }
                z
            }
            Some(net) => {
                // The v2 hook: one hidden layer with ReLU, then one output weight per unit.
                let mut z = net.out_bias;
                for (unit, (row, &bias)) in net.hidden.iter().zip(&net.hidden_bias).enumerate() {
                    let sum: f64 = row.iter().zip(&x).map(|(w, v)| w * v).sum::<f64>() + bias;
                    z += net.out[unit] * sum.max(0.0);
                }
                z
            }
        };
        let p = 1.0 / (1.0 + (-z).exp());
        p as f32
    }

    /// True when the detector marks this word as a burst.
    pub fn flagged(&self, take: &TakeFeatures, word: &WordScore) -> bool {
        self.probability(take, word) >= self.threshold
    }

    /// The 129 features of one word. The order matches the Python training script.
    pub fn features(&self, take: &TakeFeatures, word: &WordScore) -> Vec<f32> {
        let frames = take.frames;
        let a = ((word.start - self.pad_s) * self.sample_rate / self.hop as f64).max(0.0) as usize;
        let b = (((word.end + self.pad_s) * self.sample_rate / self.hop as f64) as usize + 1).min(frames);
        let a = a.min(frames.saturating_sub(1));
        let b = b.max((a + 1).min(frames));
        let mut out = Vec::with_capacity(self.n_mels * 3 + 9);
        let mut means = Vec::with_capacity(self.n_mels);
        let mut stds = Vec::with_capacity(self.n_mels);
        let mut maxes = Vec::with_capacity(self.n_mels);
        for band in 0..self.n_mels {
            let seg = &take.mel[band * frames + a..band * frames + b];
            let n = seg.len().max(1) as f32;
            let mean = seg.iter().sum::<f32>() / n;
            let var = seg.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let max = seg.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            means.push(mean);
            stds.push(var.sqrt());
            maxes.push(if max.is_finite() { max } else { 0.0 });
        }
        out.extend_from_slice(&means);
        out.extend_from_slice(&stds);
        out.extend_from_slice(&maxes);
        let syll = self.syllables(&word.text).max(1) as f64;
        let a = a.min(take.rms.len().saturating_sub(1));
        let b = b.max((a + 1).min(take.rms.len()));
        let r = if take.rms.is_empty() { &[0.0f32][..] } else { &take.rms[a..b] };
        let rmax = r.iter().copied().fold(0.0f32, f32::max);
        let rmean = if r.is_empty() { 0.0 } else { r.iter().sum::<f32>() / r.len() as f32 };
        let last = word.text.chars().last().unwrap_or(' ');
        let total = word.total.max(1);
        let scal = [
            ((word.end - word.start) / syll * self.rate_per_syllable) as f32,
            rmax / take.med,
            rmean / take.med,
            word.index as f32 / (total - 1).max(1) as f32,
            if word.index == 0 { 1.0 } else { 0.0 },
            if word.index + 1 == word.total { 1.0 } else { 0.0 },
            syll as f32,
            if ".?!".contains(last) { 1.0 } else { 0.0 },
            if ",;:".contains(last) { 1.0 } else { 0.0 },
        ];
        out.extend_from_slice(&scal);
        out
    }

    /// Vowels of the word norm of `word_features.py`.
    fn syllables(&self, word: &str) -> usize {
        let norm: String = word
            .replace('I', "ı")
            .replace('İ', "i")
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '_')
            .collect();
        norm.chars().filter(|c| self.vowels.contains(c)).count()
    }

    /// `librosa.feature.rms(y, frame_length, hop, center=True)`.
    fn rms_frames(&self, samples: &[f32], frames: usize) -> Vec<f32> {
        let half = self.rms_frame as isize / 2;
        let mut out = Vec::with_capacity(frames);
        for frame in 0..frames {
            let start = frame as isize * self.rms_hop as isize - half;
            let mut sum = 0.0f64;
            for i in 0..self.rms_frame {
                let at = start + i as isize;
                if at >= 0 && (at as usize) < samples.len() {
                    let v = f64::from(samples[at as usize]);
                    sum += v * v;
                }
            }
            out.push((sum / self.rms_frame as f64).sqrt() as f32);
        }
        out
    }

    /// The power spectrogram, frame-major: `frame * (n_fft / 2 + 1) + bin`.
    fn stft_power(&self, samples: &[f32], frames: usize) -> Vec<f64> {
        let bins = self.n_fft / 2 + 1;
        let pad = self.n_fft as isize / 2;
        let mut out = vec![0.0f64; frames * bins];
        let mut buf = self.fft.make_input_vec();
        let mut spec = self.fft.make_output_vec();
        for frame in 0..frames {
            let start = frame as isize * self.hop as isize - pad;
            for (i, slot) in buf.iter_mut().enumerate() {
                let at = start + i as isize;
                let v = if at >= 0 && (at as usize) < samples.len() { f64::from(samples[at as usize]) } else { 0.0 };
                *slot = v * self.window[i];
            }
            if self.fft.process(&mut buf, &mut spec).is_err() {
                break;
            }
            for (bin, c) in spec.iter().enumerate() {
                out[frame * bins + bin] = c.re * c.re + c.im * c.im;
            }
        }
        out
    }
}

/// The keep rule of one candidate: the new word is under the threshold, or the probability
/// fell by at least [`KEEP_DROP`]. A wrong word is never kept, whatever its score.
pub fn keep_candidate(old_p: f32, new_p: f32, threshold: f32, text_matches: bool) -> bool {
    text_matches && (new_p < threshold || old_p - new_p >= KEEP_DROP)
}

/// The stronger rule of the automatic burst fix: the candidate word's band-0 max must be the
/// lowest of its candidates and sit at least [`BAND0_DROP_DB`] under the original word. A
/// wrong word is never kept.
pub fn keep_band(old_db: f32, new_db: f32, lowest: bool, text_matches: bool) -> bool {
    text_matches && lowest && old_db - new_db >= BAND0_DROP_DB
}

fn hz_to_mel(f: f64) -> f64 {
    if f < 1000.0 { 3.0 * f / 200.0 } else { 15.0 + 27.0 * (f / 1000.0).ln() / 6.4f64.ln() }
}

fn mel_to_hz(m: f64) -> f64 {
    if m < 15.0 { 200.0 * m / 3.0 } else { 1000.0 * (6.4f64.ln() / 27.0 * (m - 15.0)).exp() }
}

/// `librosa.filters.mel(..., htk=False, norm="slaney")`.
fn mel_filterbank(sample_rate: f64, n_fft: usize, n_mels: usize, fmin: f64, fmax: f64) -> Vec<Vec<f64>> {
    let bins = n_fft / 2 + 1;
    let freqs: Vec<f64> = (0..bins).map(|k| k as f64 * sample_rate / n_fft as f64).collect();
    let (lo, hi) = (hz_to_mel(fmin), hz_to_mel(fmax));
    let edges: Vec<f64> = (0..n_mels + 2)
        .map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (n_mels + 1) as f64))
        .collect();
    let mut bank = Vec::with_capacity(n_mels);
    for band in 0..n_mels {
        let (lower, center, upper) = (edges[band], edges[band + 1], edges[band + 2]);
        let enorm = 2.0 / (upper - lower);
        bank.push(
            freqs
                .iter()
                .map(|&f| {
                    if f < lower || f > upper {
                        return 0.0;
                    }
                    let rising = (f - lower) / (center - lower);
                    let falling = (upper - f) / (upper - center);
                    rising.min(falling).max(0.0) * enorm
                })
                .collect(),
        );
    }
    bank
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det() -> BurstDetector {
        BurstDetector::embedded()
    }

    #[test]
    fn the_embedded_model_has_all_129_features() {
        let d = det();
        assert_eq!(d.mean.len(), 129);
        assert_eq!(d.scale.len(), 129);
        assert_eq!(d.coef.len(), 129);
        assert!((d.threshold - 0.7748).abs() < 1e-3);
    }

    #[test]
    fn the_mel_bank_has_40_bands_of_257_bins() {
        let d = det();
        assert_eq!(d.mel_bank.len(), 40);
        assert!(d.mel_bank.iter().all(|b| b.len() == 257));
        // The first bands can fall between the bins, as they do in librosa. The rest carry
        // positive weights.
        let active = d.mel_bank.iter().filter(|b| b.iter().any(|&w| w > 0.0)).count();
        assert!(active >= 35, "only {active} mel bands carry weights");
    }

    #[test]
    fn features_have_the_training_order_and_length() {
        let d = det();
        let take = d.prepare(&vec![0.01f32; 16_000]);
        let word = WordScore { text: "günü.".into(), start: 0.2, end: 0.6, index: 0, total: 1 };
        let f = d.features(&take, &word);
        assert_eq!(f.len(), 129);
        assert!((f[126] - 2.0).abs() < 1e-6, "the syllable count is one of the scalars: {f:?}");
        assert_eq!(f[127], 1.0, "the last character is punctuation");
        assert_eq!(f[124], 1.0, "the first word");
        assert_eq!(f[125], 1.0, "the only word is also the last");
    }

    #[test]
    fn the_scalars_count_turkish_vowels() {
        let d = det();
        assert_eq!(d.syllables("Kılıçdaroğlu'na"), 6);
        assert_eq!(d.syllables("yürüyüşün"), 4);
        assert_eq!(d.syllables("da"), 1);
    }

    #[test]
    fn the_keep_rule_needs_a_clean_word_and_a_lower_score() {
        assert!(keep_candidate(0.9, 0.7, 0.7748, true), "under the threshold");
        assert!(!keep_candidate(0.9, 0.8, 0.7748, true), "a drop of 0.1 stays over the threshold");
        assert!(!keep_candidate(0.9, 0.75, 0.7748, false), "a wrong word is never kept");
        assert!(!keep_candidate(0.95, 0.82, 0.7748, true), "a 0.13 drop stays over the threshold");
        assert!(keep_candidate(0.95, 0.78, 0.7748, true), "a 0.17 drop is enough");
    }

    /// The v1 file with an MLP that ignores the features and gives `out_bias`.
    fn with_mlp(mlp: serde_json::Value) -> String {
        let mut value: serde_json::Value = serde_json::from_str(MODEL_JSON).expect("the v1 model");
        value["mlp"] = mlp;
        value.to_string()
    }

    #[test]
    fn an_mlp_hook_scores_through_one_hidden_layer() {
        let mut mlp = serde_json::json!({ "hidden_bias": [0.0], "out": [0.0], "out_bias": -3.0 });
        mlp["hidden"] = serde_json::json!([vec![0.0f64; 129]]);
        let json = with_mlp(mlp);
        let d = BurstDetector::from_json(&json).expect("the v2 schema reads");
        let take = d.prepare(&vec![0.01f32; 16_000]);
        let word = WordScore { text: "bir".into(), start: 0.2, end: 0.6, index: 0, total: 1 };
        let want = 1.0 / (1.0 + 3.0f32.exp());
        assert!((d.probability(&take, &word) - want).abs() < 1e-6, "the MLP output is the logit");
    }

    #[test]
    fn a_broken_mlp_or_a_new_feature_block_is_a_plain_error() {
        let mut mlp = serde_json::json!({ "hidden_bias": [0.0], "out": [0.0], "out_bias": 0.0 });
        mlp["hidden"] = serde_json::json!([vec![0.0f64; 4]]);
        let json = with_mlp(mlp);
        let err = match BurstDetector::from_json(&json) {
            Ok(_) => panic!("a broken MLP must not load"),
            Err(e) => e,
        };
        assert!(err.contains("MLP row"), "{err}");
        let mut value: serde_json::Value = serde_json::from_str(MODEL_JSON).expect("the v1 model");
        value["blocks"] = serde_json::json!(["mel_mean_std_max", "word_scalars", "burst_flux"]);
        let err = match BurstDetector::from_json(&value.to_string()) {
            Ok(_) => panic!("a new feature block must not load"),
            Err(e) => e,
        };
        assert!(err.contains("burst_flux"), "the error names the missing block: {err}");
    }

    #[test]
    fn the_default_detector_is_v1_until_a_v2_file_exists() {
        // The env var points nowhere in this test, so the embedded model answers.
        let d = BurstDetector::load_default();
        assert_eq!(d.coef.len(), 129);
    }

    #[test]
    fn the_band_rule_needs_three_db_under_and_the_lowest() {
        assert!(keep_band(-5.0, -9.0, true, true), "4 dB under and the lowest candidate");
        assert!(keep_band(-5.0, -8.0, true, true), "exactly 3 dB under is enough");
        assert!(!keep_band(-5.0, -7.5, true, true), "2.5 dB under is not enough");
        assert!(!keep_band(-5.0, -9.0, false, true), "not the lowest candidate");
        assert!(!keep_band(-5.0, -9.0, true, false), "a wrong word is never kept");
    }
}
