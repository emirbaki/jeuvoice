//! Loudness measurement and normalization for the video export.
//!
//! The measurement follows ITU-R BS.1770: K-weighting, 400 ms blocks with a 100 ms
//! step, an absolute gate at -70 LUFS and a relative gate 10 LU below the ungated
//! level. The true peak is a 4x oversampled estimate.

use crate::audio::Audio;

/// The default export target, in LUFS.
pub const DEFAULT_LUFS: f64 = -16.0;
/// The other export target, in LUFS.
pub const LOUD_LUFS: f64 = -14.0;
/// The true-peak ceiling of every export, in dBTP.
pub const TRUE_PEAK_DBTP: f64 = -1.0;

/// A direct-form II transposed biquad, in f64.
#[derive(Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    fn new(b: [f64; 3], a: [f64; 3]) -> Self {
        Self { b0: b[0], b1: b[1], b2: b[2], a1: a[1], a2: a[2], z1: 0.0, z2: 0.0 }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// The two K-weighting stages of BS.1770 for sample rate `fs`.
fn k_weighting(fs: f64) -> (Biquad, Biquad) {
    // Stage 1: the high shelf.
    let (f0, gain_db, q) = (1_681.974_450_955_533, 3.999_843_853_973_347, 0.707_175_236_955_419_6);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let vh = 10f64.powf(gain_db / 20.0);
    let vb = vh.powf(0.499_666_774_154_541_6);
    let a0 = 1.0 + k / q + k * k;
    let shelf = Biquad::new(
        [(vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0],
        [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0],
    );

    // Stage 2: the high-pass.
    let (f0, q) = (38.135_470_876_024_44, 0.500_327_037_323_877_3);
    let k = (std::f64::consts::PI * f0 / fs).tan();
    let a0 = 1.0 + k / q + k * k;
    let high_pass = Biquad::new([1.0 / a0, -2.0 / a0, 1.0 / a0], [1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0]);
    (shelf, high_pass)
}

fn energy_to_lufs(energy: f64) -> f64 {
    if energy <= 0.0 { f64::NEG_INFINITY } else { -0.691 + 10.0 * energy.log10() }
}

/// The integrated loudness in LUFS, or `None` when the audio is silent or empty.
pub fn measure_lufs(audio: &Audio) -> Option<f64> {
    let fs = f64::from(audio.rate.max(1));
    let (mut shelf, mut high_pass) = k_weighting(fs);
    let filtered: Vec<f64> = audio.samples.iter().map(|&x| high_pass.process(shelf.process(f64::from(x)))).collect();
    if filtered.is_empty() {
        return None;
    }

    let block = ((0.4 * fs).round() as usize).max(1).min(filtered.len());
    let hop = ((0.1 * fs).round() as usize).max(1).min(block);
    let mut energies = Vec::new();
    let mut start = 0;
    while start + block <= filtered.len() {
        let sum: f64 = filtered[start..start + block].iter().map(|x| x * x).sum();
        energies.push(sum / block as f64);
        start += hop;
    }
    if energies.is_empty() {
        let sum: f64 = filtered.iter().map(|x| x * x).sum();
        energies.push(sum / filtered.len() as f64);
    }

    // The absolute gate, then the relative gate over the blocks that passed it.
    let absolute: Vec<f64> = energies.iter().copied().filter(|&e| energy_to_lufs(e) > -70.0).collect();
    if absolute.is_empty() {
        return None;
    }
    let mean = absolute.iter().sum::<f64>() / absolute.len() as f64;
    let relative_gate = energy_to_lufs(mean) - 10.0;
    let gated: Vec<f64> = absolute.iter().copied().filter(|&e| energy_to_lufs(e) > relative_gate).collect();
    if gated.is_empty() {
        return None;
    }
    let loudness = energy_to_lufs(gated.iter().sum::<f64>() / gated.len() as f64);
    loudness.is_finite().then_some(loudness)
}

fn catmull_rom(y0: f64, y1: f64, y2: f64, y3: f64, t: f64) -> f64 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * (2.0 * y1 + (-y0 + y2) * t + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2 + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

/// The true peak in dBTP, estimated with 4x Catmull-Rom oversampling.
pub fn true_peak_dbtp(audio: &Audio) -> f64 {
    let s = &audio.samples;
    if s.is_empty() {
        return f64::NEG_INFINITY;
    }
    let mut peak = s.iter().map(|x| f64::from(x.abs())).fold(0.0, f64::max);
    for i in 0..s.len().saturating_sub(1) {
        let y0 = f64::from(if i > 0 { s[i - 1] } else { s[i] });
        let y1 = f64::from(s[i]);
        let y2 = f64::from(s[i + 1]);
        let y3 = f64::from(if i + 2 < s.len() { s[i + 2] } else { s[i + 1] });
        for t in [0.25, 0.5, 0.75] {
            peak = peak.max(catmull_rom(y0, y1, y2, y3, t).abs());
        }
    }
    if peak <= 0.0 { f64::NEG_INFINITY } else { 20.0 * peak.log10() }
}

fn scaled(audio: &Audio, gain_db: f64) -> Audio {
    let gain = 10f64.powf(gain_db / 20.0);
    Audio { samples: audio.samples.iter().map(|&x| (f64::from(x) * gain) as f32).collect(), rate: audio.rate }
}

/// `audio` at `target_lufs`, with the true peak under `true_peak_db`.
///
/// A signal that is already at the target keeps its samples. When the peak gain would
/// cross the ceiling, the whole file turns down by the difference, so the ceiling
/// always holds. The input audio is never changed.
pub fn normalize(audio: &Audio, target_lufs: f64, true_peak_db: f64) -> Audio {
    let Some(loudness) = measure_lufs(audio) else {
        return audio.clone();
    };
    let mut out = scaled(audio, target_lufs - loudness);
    let peak = true_peak_dbtp(&out);
    if peak > true_peak_db {
        out = scaled(&out, true_peak_db - peak);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(seconds: f64, freq: f64, amp: f32, rate: u32) -> Audio {
        let n = (seconds * f64::from(rate)).round() as usize;
        let samples = (0..n).map(|i| amp * (2.0 * std::f32::consts::PI * freq as f32 * i as f32 / rate as f32).sin()).collect();
        Audio { samples, rate }
    }

    #[test]
    fn a_known_sine_measures_its_level() {
        // A -20 dBFS sine has an RMS of -23 dBFS: -23 LUFS on the K-weighting scale.
        let audio = sine(10.0, 997.0, 0.1, 48_000);
        let measured = measure_lufs(&audio).expect("a full sine has a level");
        assert!((measured + 23.0).abs() < 0.1, "measured {measured} LUFS");
    }

    #[test]
    fn normalization_reaches_the_target() {
        let audio = sine(10.0, 997.0, 0.1, 24_000);
        for target in [DEFAULT_LUFS, LOUD_LUFS] {
            let out = normalize(&audio, target, TRUE_PEAK_DBTP);
            let measured = measure_lufs(&out).expect("the output has a level");
            assert!((measured - target).abs() < 0.5, "target {target}, measured {measured}");
            assert!(true_peak_dbtp(&out) < TRUE_PEAK_DBTP, "true peak {} dBTP", true_peak_dbtp(&out));
        }
    }

    #[test]
    fn the_true_peak_stays_under_the_ceiling() {
        // A short impulse with a quiet tail: a plain gain to -16 LUFS would clip.
        let mut samples = vec![0.0f32; 48_000];
        samples[100] = 0.95;
        for (i, s) in samples.iter_mut().enumerate().skip(1000) {
            *s = 0.0005 * ((i % 97) as f32 / 97.0);
        }
        let audio = Audio { samples, rate: 24_000 };
        let out = normalize(&audio, DEFAULT_LUFS, TRUE_PEAK_DBTP);
        let peak = true_peak_dbtp(&out);
        assert!(peak < TRUE_PEAK_DBTP, "true peak {peak} dBTP");
    }

    #[test]
    fn silence_has_no_level_and_stays_silent() {
        let audio = Audio { samples: vec![0.0; 24_000], rate: 24_000 };
        assert_eq!(measure_lufs(&audio), None);
        let out = normalize(&audio, DEFAULT_LUFS, TRUE_PEAK_DBTP);
        assert!(out.samples.iter().all(|&s| s == 0.0));
    }
}
