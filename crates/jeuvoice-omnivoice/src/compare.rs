//! A plain comparison of two rendered waves at 24 kHz (Phase 5, criterion 4).
//!
//! The tool `examples/compare_voice.rs` renders a script twice: once with the Rust service and
//! once with the Python engine. This module turns the two waves into the three numbers the
//! criterion asks for: the duration difference in percent, the RMS difference in dB, and the
//! length of the silence at each end in seconds. It holds no GPU code and no model code, so the
//! plain tests run anywhere.

/// The sample rate of a rendered part.
pub const RATE: u32 = 24_000;

/// The level under which a sample counts as silence: pydub's -50 dBFS floor
/// (`audio_prep.rs`, `remove_silence`).
pub const SILENCE: f32 = 0.003_162_277_7;

/// The criterion for the duration: within 2 percent.
pub const DURATION_LIMIT_PCT: f64 = 2.0;

/// The criterion for the level: within 1 dB.
pub const RMS_LIMIT_DB: f64 = 1.0;

/// What one wave measures on its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaveStats {
    pub samples: usize,
    /// `samples / RATE`.
    pub seconds: f64,
    /// The root mean square of the whole wave, in full-scale units.
    pub rms: f64,
    /// `20·log10(rms)`, in dBFS. Minus infinity for a silent wave.
    pub rms_db: f64,
    /// The silence before the first sample at or over the floor, in seconds.
    pub lead_silence: f64,
    /// The silence after the last sample at or over the floor, in seconds.
    pub trail_silence: f64,
}

/// Two waves against each other: the candidate first, the reference second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Comparison {
    pub candidate: WaveStats,
    pub reference: WaveStats,
    /// `(candidate.seconds - reference.seconds) / reference.seconds · 100`.
    pub duration_pct: f64,
    /// `20·log10(candidate.rms / reference.rms)`.
    pub rms_db: f64,
    /// `candidate.lead_silence - reference.lead_silence`, in seconds.
    pub lead_silence_diff: f64,
    /// `candidate.trail_silence - reference.trail_silence`, in seconds.
    pub trail_silence_diff: f64,
    pub duration_ok: bool,
    pub rms_ok: bool,
}

/// Measure one wave.
pub fn stats(wave: &[f32]) -> WaveStats {
    let samples = wave.len();
    let seconds = samples as f64 / RATE as f64;
    let rms = if samples == 0 {
        0.0
    } else {
        let sum: f64 = wave.iter().map(|&v| (v as f64) * (v as f64)).sum();
        (sum / samples as f64).sqrt()
    };
    let rms_db = if rms > 0.0 { 20.0 * rms.log10() } else { f64::NEG_INFINITY };
    let frame = 1.0 / RATE as f64;
    let (lead_silence, trail_silence) = match wave.iter().position(|v| v.abs() >= SILENCE) {
        Some(first) => {
            let last = wave.iter().rposition(|v| v.abs() >= SILENCE).unwrap_or(first);
            (first as f64 * frame, (samples - 1 - last) as f64 * frame)
        }
        // A silent wave is silence at both ends, so the two lengths are the whole wave.
        None => (seconds, seconds),
    };
    WaveStats { samples, seconds, rms, rms_db, lead_silence, trail_silence }
}

/// Compare the candidate wave with the reference wave.
pub fn compare(candidate: &[f32], reference: &[f32]) -> Comparison {
    let a = stats(candidate);
    let b = stats(reference);
    let duration_pct = if b.seconds > 0.0 {
        (a.seconds - b.seconds) / b.seconds * 100.0
    } else if a.seconds == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    let rms_db = match (a.rms > 0.0, b.rms > 0.0) {
        (true, true) => 20.0 * (a.rms / b.rms).log10(),
        (false, false) => 0.0,
        (true, false) => f64::INFINITY,
        (false, true) => f64::NEG_INFINITY,
    };
    Comparison {
        candidate: a,
        reference: b,
        duration_pct,
        rms_db,
        lead_silence_diff: a.lead_silence - b.lead_silence,
        trail_silence_diff: a.trail_silence - b.trail_silence,
        duration_ok: duration_pct.abs() <= DURATION_LIMIT_PCT,
        rms_ok: rms_db.abs() <= RMS_LIMIT_DB,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 440 Hz sine at `amplitude`, `seconds` long.
    fn tone(seconds: f64, amplitude: f32) -> Vec<f32> {
        (0..(seconds * RATE as f64) as usize)
            .map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / RATE as f32).sin() * amplitude)
            .collect()
    }

    #[test]
    fn a_second_is_the_rate_in_samples() {
        let s = stats(&tone(1.0, 0.5));
        assert_eq!(s.samples, RATE as usize);
        assert!((s.seconds - 1.0).abs() < 1e-12);
        // A sine of amplitude a has an RMS of a/√2.
        assert!((s.rms - 0.5 / 2.0f64.sqrt()).abs() < 1e-3, "rms {}", s.rms);
        assert!((s.rms_db - 20.0 * (0.5 / 2.0f64.sqrt()).log10()).abs() < 1e-2);
    }

    #[test]
    fn an_equal_wave_matches_itself() {
        let wave = tone(1.0, 0.5);
        let c = compare(&wave, &wave);
        assert_eq!(c.duration_pct, 0.0);
        assert_eq!(c.rms_db, 0.0);
        assert_eq!(c.lead_silence_diff, 0.0);
        assert_eq!(c.trail_silence_diff, 0.0);
        assert!(c.duration_ok && c.rms_ok);
    }

    #[test]
    fn a_shorter_wave_reports_the_duration_gap() {
        let reference = tone(2.0, 0.5);
        let candidate = reference[..reference.len() * 9 / 10].to_vec();
        let c = compare(&candidate, &reference);
        assert!((c.duration_pct + 10.0).abs() < 1e-9, "duration {} percent", c.duration_pct);
        assert!(!c.duration_ok, "10 percent is over the 2 percent limit");
        assert!(c.rms_ok, "the level is unchanged");
    }

    #[test]
    fn a_louder_wave_reports_the_level_gap() {
        let reference = tone(1.0, 0.25);
        let candidate = tone(1.0, 0.5);
        let c = compare(&candidate, &reference);
        assert!((c.rms_db - 6.0206).abs() < 1e-3, "level {} dB", c.rms_db);
        assert!(!c.rms_ok, "6 dB is over the 1 dB limit");
        assert!(c.duration_ok, "the duration is unchanged");
    }

    #[test]
    fn the_silence_at_the_ends_is_measured() {
        let body = tone(1.0, 0.5);
        let lead = (0.5 * RATE as f64) as usize;
        let trail = (0.25 * RATE as f64) as usize;
        let mut reference = vec![0.0f32; lead];
        reference.extend_from_slice(&body);
        reference.extend(std::iter::repeat_n(0.0f32, trail));

        let c = compare(&body, &reference);
        // The tone opens on a zero sample, so the first audible sample is one frame late.
        assert!((c.reference.lead_silence - 0.5).abs() < 1e-4, "lead {}", c.reference.lead_silence);
        assert!((c.reference.trail_silence - 0.25).abs() < 1e-4, "trail {}", c.reference.trail_silence);
        assert!(c.candidate.lead_silence < 1e-4, "lead {}", c.candidate.lead_silence);
        assert!(c.candidate.trail_silence < 1e-4, "trail {}", c.candidate.trail_silence);
        assert!((c.lead_silence_diff + 0.5).abs() < 1e-9);
        assert!((c.trail_silence_diff + 0.25).abs() < 1e-9);
    }

    #[test]
    fn a_quiet_sample_under_the_floor_counts_as_silence() {
        let mut wave = vec![0.001f32; (0.3 * RATE as f64) as usize];
        wave.extend(tone(0.5, 0.5));
        let s = stats(&wave);
        assert!((s.lead_silence - 0.3).abs() < 1e-4, "lead {}", s.lead_silence);
    }

    #[test]
    fn a_silent_wave_has_no_level_and_no_nan() {
        let silent = vec![0.0f32; RATE as usize];
        let s = stats(&silent);
        assert_eq!(s.rms_db, f64::NEG_INFINITY);
        assert!((s.lead_silence - 1.0).abs() < 1e-12, "the whole wave is silence at the start");
        assert!((s.trail_silence - 1.0).abs() < 1e-12, "the whole wave is silence at the end");

        let c = compare(&silent, &silent);
        assert_eq!(c.rms_db, 0.0, "two silent waves have the same level");
        assert!(c.rms_ok && c.duration_ok, "a comparison of two silent waves has no NaN");
    }

    #[test]
    fn an_empty_wave_is_empty() {
        let s = stats(&[]);
        assert_eq!(s.samples, 0);
        assert_eq!(s.seconds, 0.0);
        assert_eq!(s.rms, 0.0);
        let c = compare(&[], &[]);
        assert_eq!(c.duration_pct, 0.0);
        assert!(c.duration_ok && c.rms_ok);
    }
}
