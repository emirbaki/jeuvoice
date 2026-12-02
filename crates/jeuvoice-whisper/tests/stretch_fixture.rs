//! The stretch score against the user's labelled fixture (`tts_lab`, part 9).
//!
//! The fixture folder holds 15 renders of one Turkish paragraph, `labels.tsv` with the
//! user's good/bad mark, and `text.txt`. The test transcribes every file with the app's
//! Whisper on the GPU path and scores the word "damara": seconds per syllable from the
//! word's times. It passes when every good take scores lower than every stretched take
//! that Whisper heard.
//!
//!     $env:JEUVOICE_STRETCH_FIXTURE="D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9"
//!     $env:JEUVOICE_WHISPER_MODEL="C:\path\to\ggml-large-v3-turbo.bin"   (optional)
//!     $env:JEUVOICE_STRETCH_CPU="1"                                      (optional, whisper.cpp)
//!     scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels --release --test stretch_fixture -- --ignored --nocapture
//!
//! The threshold is not fitted here. A failure prints the table and stops.
#![cfg(feature = "cuda-kernels")]

use std::path::PathBuf;

use jeuvoice_core::audio;
use jeuvoice_core::transcript::word_stretch;
use jeuvoice_whisper::cuda::transcriber::CudaWhisper;
use jeuvoice_whisper::{TranscribeOptions, Transcriber, WhisperRs, model_path};

/// The word the user hears stretched.
const WORD: &str = "damara";

struct Row {
    file: String,
    good: bool,
    score: Option<f64>,
    text: String,
}

#[test]
#[ignore = "needs the GPU, the whisper model and the labelled tts_lab fixture"]
fn the_good_part9_takes_score_below_the_stretched_ones() {
    let Ok(dir) = std::env::var("JEUVOICE_STRETCH_FIXTURE") else {
        eprintln!("SKIP: set JEUVOICE_STRETCH_FIXTURE to the stretch_part9 folder");
        return;
    };
    let dir = PathBuf::from(dir);
    let labels = std::fs::read_to_string(dir.join("labels.tsv"))
        .unwrap_or_else(|e| panic!("{}: {e}", dir.join("labels.tsv").display()));
    let model = std::env::var_os("JEUVOICE_WHISPER_MODEL")
        .map(PathBuf::from)
        .unwrap_or_else(model_path);
    assert!(model.exists(), "the whisper model is missing at {}", model.display());
    let cpu = std::env::var("JEUVOICE_STRETCH_CPU").ok().as_deref() == Some("1");
    let whisper: Box<dyn Transcriber> = if cpu {
        Box::new(WhisperRs::load(&model, false).expect("whisper.cpp loads"))
    } else {
        Box::new(CudaWhisper::load(&model).expect("the GPU whisper loads"))
    };
    eprintln!("the whisper path: {}", if cpu { "whisper.cpp (CPU)" } else { "CudaWhisper (GPU)" });
    let opts = TranscribeOptions { language: "tr".into(), use_gpu: !cpu };

    let mut rows = Vec::new();
    for line in labels.lines().skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 2 || fields[0].trim().is_empty() {
            continue;
        }
        let file = fields[0].trim();
        let good = fields[1].trim() == "1";
        let path = dir.join(file);
        let a = audio::decode(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let t = whisper
            .transcribe(&audio::to_whisper(&a), &opts, &mut |_| {})
            .unwrap_or_else(|e| panic!("{file}: {e:?}"));
        let score = word_stretch(&t.words, WORD);
        eprintln!(
            "{file} | good {} | {} | {}",
            u8::from(good),
            score.map(|s| format!("{s:.3}")).unwrap_or_else(|| "missing".into()),
            t.text()
        );
        rows.push(Row { file: file.to_string(), good, score, text: t.text() });
    }
    assert!(!rows.is_empty(), "the labels file has no rows");

    let mut best_good = f64::NEG_INFINITY;
    let mut worst_bad = f64::INFINITY;
    for row in &rows {
        match (row.good, row.score) {
            (true, Some(score)) => best_good = best_good.max(score),
            (true, None) => panic!(
                "the good take {} has no {WORD} in its words, so the score cannot rank it: {}",
                row.file, row.text
            ),
            (false, Some(score)) => worst_bad = worst_bad.min(score),
            // Whisper merged this word into its neighbour: it has no value to compare.
            (false, None) => {}
        }
    }
    eprintln!("worst good {best_good:.3} s/syllable against best stretched {worst_bad:.3}");
    assert!(
        best_good < worst_bad,
        "the score does not separate the good takes from the stretched ones: worst good {best_good:.3}, best stretched {worst_bad:.3}"
    );
}
