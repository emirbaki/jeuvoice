//! The pitch shift against `librosa.effects.pitch_shift` with `res_type="scipy"` (Phase 5, P4).
//!
//! The tone fixtures in `tests/data/` come from `tools/reference/pitch_reference.py`. The tool
//! applies the engine's `shift_pitch` rule (`jobs.py`, line 204): 0 semitones returns the input
//! untouched, and every other count runs librosa. The real part case is
//! `target/compare/voice/pitch_s1.safetensors`, written by the same tool.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use jeuvoice_omnivoice::pitch;

const RATE: u32 = 24_000;

fn data_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The float32 tensors of a safetensors file, by name.
fn reference(path: &Path) -> HashMap<String, Vec<f32>> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = HashMap::new();
    for name in tensors.names() {
        let t = tensors.tensor(name).unwrap_or_else(|e| panic!("{}:{name}: {e}", path.display()));
        let v: Vec<f32> = t.data().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        out.insert(name.to_string(), v);
    }
    out
}

/// The strongest frequency of a steady tone, by a fine DFT scan over the middle half.
fn peak_frequency(wave: &[f32], rate: u32) -> f32 {
    let middle = &wave[wave.len() / 4..3 * wave.len() / 4];
    let mut best = (0.0f32, 0.0f32);
    let mut hz = 200.0f32;
    while hz <= 1200.0 {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (n, v) in middle.iter().enumerate() {
            let angle = -2.0 * std::f64::consts::PI * hz as f64 * n as f64 / rate as f64;
            re += *v as f64 * angle.cos();
            im += *v as f64 * angle.sin();
        }
        let magnitude = (re * re + im * im).sqrt() as f32;
        if magnitude > best.1 {
            best = (hz, magnitude);
        }
        hz += 0.5;
    }
    best.0
}

/// The largest sample difference against a reference tensor of the same length.
fn max_error(wave: &[f32], want: &[f32]) -> f32 {
    assert_eq!(wave.len(), want.len(), "the length must match");
    wave.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max)
}

fn fixture(name: &str) -> HashMap<String, Vec<f32>> {
    reference(&data_dir().join(name))
}

#[test]
fn a_440_hz_tone_rises_three_semitones() {
    let r = fixture("pitch_tone.safetensors");
    let wave = &r["wave"];
    let out = pitch::shift(wave, RATE, 3.0);
    assert!((out.len() as i64 - wave.len() as i64).abs() <= 1, "length {} against {}", out.len(), wave.len());
    let want = 440.0 * 2.0f32.powf(3.0 / 12.0);
    let got = peak_frequency(&out, RATE);
    let error = (got - want).abs() / want;
    eprintln!("+3 semitones: {want:.2} Hz wanted, {got:.2} Hz measured, {:.3}% error", error * 100.0);
    assert!(error < 0.01, "the peak is {got:.2} Hz, not {want:.2} Hz");
}

#[test]
fn a_440_hz_tone_falls_three_semitones() {
    let r = fixture("pitch_tone.safetensors");
    let out = pitch::shift(&r["wave"], RATE, -3.0);
    let want = 440.0 * 2.0f32.powf(-3.0 / 12.0);
    let got = peak_frequency(&out, RATE);
    let error = (got - want).abs() / want;
    eprintln!("-3 semitones: {want:.2} Hz wanted, {got:.2} Hz measured, {:.3}% error", error * 100.0);
    assert!(error < 0.01, "the peak is {got:.2} Hz, not {want:.2} Hz");
}

#[test]
fn zero_semitones_returns_the_input_bit_for_bit() {
    let r = fixture("pitch_tone.safetensors");
    let out = pitch::shift(&r["wave"], RATE, 0.0);
    assert_eq!(out.len(), r["wave"].len());
    let same = out.iter().zip(&r["wave"]).all(|(a, b)| a.to_bits() == b.to_bits());
    assert!(same, "0 semitones changed a sample");
}

#[test]
fn the_tone_matches_the_librosa_reference() {
    let r = fixture("pitch_tone.safetensors");
    for (key, semitones) in [("plus3", 3.0), ("minus3", -3.0)] {
        let out = pitch::shift(&r["wave"], RATE, semitones);
        let error = max_error(&out, &r[key]);
        eprintln!("tone {semitones:+.0} semitones: max |error| {error:.2e}");
        assert!(error <= 1e-3, "{semitones:+.0} semitones: max |error| {error:.2e}");
    }
}

#[test]
fn the_two_tones_match_the_librosa_reference() {
    let r = fixture("pitch_two_tone.safetensors");
    for (key, semitones) in [("plus3", 3.0), ("minus3", -3.0)] {
        let out = pitch::shift(&r["wave"], RATE, semitones);
        let error = max_error(&out, &r[key]);
        eprintln!("two tones {semitones:+.0} semitones: max |error| {error:.2e}");
        assert!(error <= 1e-3, "{semitones:+.0} semitones: max |error| {error:.2e}");
    }
}

/// A rendered part against librosa. The tool writes the file with
/// `tools\\reference\\pitch_reference.py`; without it, the test says what to run.
#[test]
#[ignore = "needs target/compare/voice/pitch_s1.safetensors from tools\\reference\\pitch_reference.py"]
fn the_rendered_part_matches_the_librosa_reference() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/compare/voice/pitch_s1.safetensors");
    assert!(path.is_file(), "{} is missing: run tools\\reference\\pitch_reference.py", path.display());
    let r = reference(&path);
    for (key, semitones) in [("plus3", 3.0), ("minus3", -3.0)] {
        let started = std::time::Instant::now();
        let out = pitch::shift(&r["wave"], RATE, semitones);
        let elapsed = started.elapsed().as_secs_f64();
        let error = max_error(&out, &r[key]);
        eprintln!(
            "part {semitones:+.0} semitones: {:.2} s of audio in {elapsed:.3} s, max |error| {error:.2e}",
            r["wave"].len() as f64 / RATE as f64
        );
        assert!(error <= 1e-3, "{semitones:+.0} semitones: max |error| {error:.2e}");
    }
}
