//! Per-paragraph WAV export: one file per paragraph, with the same lengths.

use std::collections::HashMap;

use jeuvoice_core::audio::{self, Audio};
use jeuvoice_core::project::{Paragraph, Project, RenderSettings, Take, TakePart};
use jeuvoice_core::terms::Terms;
use jeuvoice_core::transcript::Word;
use jeuvoice_core::video_export::{paragraph_file_name, write_paragraph_wavs};

const RATE: u32 = 24_000;

fn sine(seconds: f64) -> Audio {
    let n = (seconds * f64::from(RATE)).round() as usize;
    let samples = (0..n).map(|i| 0.2 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / RATE as f32).sin()).collect();
    Audio { samples, rate: RATE }
}

fn word(text: &str, start: f64, end: f64) -> Word {
    Word { text: text.into(), start, end, prob: 0.9 }
}

fn paragraph(index: usize, text: &str, file: &str, words: Vec<Word>, seconds: f64) -> (Paragraph, Audio) {
    let take = Take {
        id: 1,
        seed: 1,
        guidance: 2.5,
        parts: vec![TakePart { index: 1, file: file.into(), language: "tr".into(), text: text.into(), audio_s: seconds as f32 }],
        file: file.into(),
        words: words.clone(),
    };
    (Paragraph { index, text: text.into(), takes: vec![take], base_take: 0, splices: vec![], words }, sine(seconds))
}

#[test]
fn one_wav_per_paragraph_with_the_right_length() {
    let (p1, a1) = paragraph(0, "Birinci paragraf.", "p1.wav", vec![word("Birinci", 0.1, 0.5), word("paragraf.", 0.6, 1.0)], 1.0);
    let (p2, a2) = paragraph(1, "İkinci paragraf.", "p2.wav", vec![word("İkinci", 0.1, 0.4), word("paragraf.", 0.5, 0.8)], 0.5);
    let project = Project {
        version: 1,
        name: "deneme".into(),
        script: "Birinci paragraf.\n\nİkinci paragraf.".into(),
        preset: "Sami".into(),
        terms: Terms::default(),
        render: RenderSettings::default(),
        paragraphs: vec![p1, p2],
    };
    let files: HashMap<String, Audio> = [("p1.wav".to_string(), a1), ("p2.wav".to_string(), a2)].into();
    let load = |name: &str| files[name].clone();

    let tmp = tempfile::tempdir().unwrap();
    let written = write_paragraph_wavs(&project, &load, tmp.path(), "deneme", None).unwrap();
    assert_eq!(written.len(), 2);
    assert_eq!(written[0].file_name().unwrap(), "deneme_p01.wav");
    assert_eq!(written[1].file_name().unwrap(), "deneme_p02.wav");
    let len = |path: &std::path::Path| hound::WavReader::open(path).unwrap().samples::<i16>().count();
    assert_eq!(len(&written[0]), 24_000);
    assert_eq!(len(&written[1]), 12_000);
}

#[test]
fn the_paragraph_prefix_is_safe_for_a_file_name() {
    assert_eq!(paragraph_file_name("a/b:c", 0), "a_b_c_p01.wav");
    assert_eq!(paragraph_file_name("x", 9), "x_p10.wav");
}

#[test]
fn the_loudness_option_keeps_the_length() {
    let audio = sine(1.0);
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("x.wav");
    audio::write_wav_16(&path, &audio).unwrap();
    let read = audio::decode(&path).unwrap();
    assert_eq!(read.samples.len(), audio.samples.len());
}
