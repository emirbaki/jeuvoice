//! The engine's waveform preparation on synthetic clips.

use jeuvoice_omnivoice::audio_prep::{HOP, prepare_wave};

const RATE: u32 = 24_000;

fn tone(amp: f32, seconds: f64) -> Vec<f32> {
    let n = (seconds * RATE as f64) as usize;
    (0..n).map(|i| amp * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / RATE as f32).sin()).collect()
}

fn rms(x: &[f32]) -> f32 {
    (x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32).sqrt()
}

#[test]
fn a_silent_clip_gives_nothing() {
    assert!(prepare_wave(&vec![0.0; RATE as usize], RATE).is_empty());
    assert!(prepare_wave(&[], RATE).is_empty());
}

#[test]
fn the_result_is_whole_hops() {
    let mut clip = vec![0.0f32; RATE as usize / 2];
    clip.extend(tone(0.3, 1.0));
    clip.extend(vec![0.0f32; RATE as usize / 2]);
    let out = prepare_wave(&clip, RATE);
    assert!(!out.is_empty(), "the tone was trimmed away");
    assert_eq!(out.len() % HOP, 0, "length {} is not whole hops", out.len());
}

#[test]
fn the_edges_keep_a_short_margin() {
    // Half a second of silence on each side of one second of tone. The engine keeps 100 ms of
    // lead silence and 200 ms of trail silence, and the hop cut then drops the rest.
    let mut clip = vec![0.0f32; RATE as usize / 2];
    clip.extend(tone(0.3, 1.0));
    clip.extend(vec![0.0f32; RATE as usize / 2]);
    let out = prepare_wave(&clip, RATE);
    let seconds = out.len() as f64 / RATE as f64;
    assert!((1.2..=1.35).contains(&seconds), "kept {seconds} s");
}

#[test]
fn a_quiet_clip_is_scaled_to_an_rms_of_point_one() {
    let out = prepare_wave(&tone(0.05, 1.0), RATE);
    let level = rms(&out);
    assert!((level - 0.1).abs() < 0.01, "rms {level}");
}

#[test]
fn a_loud_clip_is_left_alone() {
    let clip = tone(0.5, 1.0);
    let before = rms(&clip);
    let out = prepare_wave(&clip, RATE);
    let after = rms(&out);
    assert!((after - before).abs() < 0.02, "{before} became {after}");
}
