//! Parity with Python on real words: probability within 0.02 for 95%, flag agreement 98%.
//!
//! The fixture is `tests/data/burst_fixture/`: one int16 16 kHz blob and a JSON manifest.
//! `scripts/make_burst_fixture.py` writes it from `outputs/autofix_base` in the Python lab.

use std::path::Path;

use jeuvoice_core::burst::{BurstDetector, WordScore};

#[derive(serde::Deserialize)]
struct Fixture {
    threshold: f32,
    takes: Vec<Take>,
}

#[derive(serde::Deserialize)]
struct Take {
    file: String,
    offset: usize,
    samples: usize,
    words: Vec<FixtureWord>,
}

#[derive(serde::Deserialize)]
struct FixtureWord {
    text: String,
    start: f64,
    end: f64,
    p: f32,
}

#[test]
fn rust_matches_python_on_real_words() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/burst_fixture");
    let bytes = std::fs::read(dir.join("audio.i16")).expect("the fixture audio");
    let manifest: Fixture =
        serde_json::from_slice(&std::fs::read(dir.join("fixture.json")).expect("the fixture manifest"))
            .expect("the fixture manifest reads");
    let all: Vec<f32> = bytes
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    let detector = BurstDetector::embedded();
    assert!((manifest.threshold - detector.threshold()).abs() < 1e-6);

    let (mut n, mut close, mut flags_ok, mut flagged) = (0usize, 0usize, 0usize, 0usize);
    let mut worst = 0.0f32;
    for take in &manifest.takes {
        let samples = &all[take.offset..take.offset + take.samples];
        let features = detector.prepare(samples);
        for (i, w) in take.words.iter().enumerate() {
            let word = WordScore {
                text: w.text.clone(),
                start: w.start,
                end: w.end,
                index: i,
                total: take.words.len(),
            };
            let p = detector.probability(&features, &word);
            let diff = (p - w.p).abs();
            worst = worst.max(diff);
            n += 1;
            if diff <= 0.02 {
                close += 1;
            }
            let py_flag = w.p >= manifest.threshold;
            if py_flag {
                flagged += 1;
            }
            if py_flag == (p >= manifest.threshold) {
                flags_ok += 1;
            }
            if diff > 0.02 {
                eprintln!("{} w{i} {}: rust {p:.4} python {:.4}", take.file, w.text, w.p);
            }
        }
    }
    let close_share = close as f64 / n as f64;
    let flag_share = flags_ok as f64 / n as f64;
    eprintln!(
        "parity: {n} words, {close} within 0.02 ({:.1}%), flags {flags_ok}/{n} ({:.1}%), \
         {flagged} python flags, worst |dp| {worst:.4}",
        close_share * 100.0,
        flag_share * 100.0
    );
    assert!(n >= 200, "the fixture has {n} words");
    assert!(close_share >= 0.95, "only {:.1}% of the words are within 0.02", close_share * 100.0);
    assert!(flag_share >= 0.98, "the flag agrees on only {:.1}% of the words", flag_share * 100.0);
}
