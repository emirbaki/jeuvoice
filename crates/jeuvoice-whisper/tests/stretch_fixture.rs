//! The stretch score against the user's labelled fixture (`tts_lab`, part 9).
//!
//! The fixture folder holds 15 renders of one Turkish paragraph, `labels.tsv` with the
//! user's good/bad mark, and `text.txt`. The test transcribes every file with the app's
//! Whisper on the GPU path and scores the word "damara": seconds per syllable from the
//! word's times. It passes when the score ranks the takes with an AUC of at least
//! `MIN_AUC` (a stretched take scores higher than a good one) and no good take is above
//! `STRETCH_WARN`. A stretched take that Whisper merged into a neighbour has no score.
//!
//!     $env:JEUVOICE_STRETCH_FIXTURE="D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9"
//!     $env:JEUVOICE_WHISPER_MODEL="C:\path\to\ggml-large-v3-turbo.bin"   (optional)
//!     $env:JEUVOICE_STRETCH_CPU="1"                                      (optional, whisper.cpp)
//!     scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels --release --test stretch_fixture -- --ignored --nocapture
//!
//! The user set the warning and the AUC minimum on 2026-12-02 from this fixture. A failure prints the table.
#![cfg(feature = "cuda-kernels")]

use std::path::PathBuf;

use jeuvoice_core::audio;
use jeuvoice_core::transcript::{STRETCH_WARN, word_stretch};
use jeuvoice_whisper::cuda::transcriber::CudaWhisper;
use jeuvoice_whisper::{TranscribeOptions, Transcriber, WhisperRs, model_path};

/// The word the user hears stretched.
const WORD: &str = "damara";

/// The lowest ranking quality the feature accepts. The user chose it on 2026-12-02: the takes
/// are sorted, the best one is picked, and the user listens last, so a rare tie is acceptable.
const MIN_AUC: f64 = 0.9;

struct Row {
    file: String,
    good: bool,
    score: Option<f64>,
    text: String,
}

#[test]
#[ignore = "needs the GPU, the whisper model and the labelled tts_lab fixture"]
fn the_stretch_score_ranks_the_part9_takes() {
    let Ok(dir) = std::env::var("JEUVOICE_STRETCH_FIXTURE") else {
        eprintln!("SKIP: set JEUVOICE_STRETCH_FIXTURE to the stretch_part9 folder");
        return;
    };
    let dir = PathBuf::from(dir);
    let labels = std::fs::read_to_string(dir.join("labels.tsv")).unwrap_or_else(|e| panic!("{}: {e}", dir.join("labels.tsv").display()));
    let model = std::env::var_os("JEUVOICE_WHISPER_MODEL").map(PathBuf::from).unwrap_or_else(model_path);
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
        let t = whisper.transcribe(&audio::to_whisper(&a), &opts, &mut |_| {}).unwrap_or_else(|e| panic!("{file}: {e:?}"));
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

    let mut good = Vec::new();
    let mut bad = Vec::new();
    for row in &rows {
        match (row.good, row.score) {
            (true, Some(score)) => good.push(score),
            (true, None) => panic!("the good take {} has no {WORD} in its words, so the score cannot rank it: {}", row.file, row.text),
            (false, Some(score)) => bad.push(score),
            // Whisper merged this word into its neighbour: it has no value to compare.
            (false, None) => {}
        }
    }
    assert!(!good.is_empty() && !bad.is_empty(), "the fixture needs good and stretched takes with a score");
    // AUC: the chance that a stretched take scores higher than a good one; a tie counts half.
    let pairs = (good.len() * bad.len()) as f64;
    let wins: f64 = bad
        .iter()
        .flat_map(|b| {
            good.iter().map(move |g| {
                if b > g {
                    1.0
                } else if b == g {
                    0.5
                } else {
                    0.0
                }
            })
        })
        .sum();
    let auc = wins / pairs;
    let warned_bad = bad.iter().filter(|&&b| b > STRETCH_WARN).count();
    eprintln!("AUC {auc:.3}; the warning ({STRETCH_WARN}) marks {warned_bad} of {} stretched takes", bad.len());
    assert!(auc >= MIN_AUC, "the score ranks the takes too badly: AUC {auc:.3}, the minimum is {MIN_AUC}");
    // A warning on a good take sends the user away from it: that is the worse error.
    for g in &good {
        assert!(*g <= STRETCH_WARN, "a good take scores {g:.3}, above the warning {STRETCH_WARN}");
    }
}
