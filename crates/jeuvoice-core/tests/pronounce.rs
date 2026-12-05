//! The pronunciation dictionary against 200 ordinary Turkish sentences.
//!
//! The fixture comes from `tts_lab/data/scripts/*.txt`; see
//! `crates/jeuvoice-core/tests/data/turkish_sentences_200.txt`.

use jeuvoice_core::pronounce::{FlagKind, analyze, apply};

const SENTENCES: &str = include_str!("data/turkish_sentences_200.txt");

fn sentences() -> Vec<&'static str> {
    SENTENCES.lines().filter(|line| !line.is_empty() && !line.starts_with('#')).collect()
}

#[test]
fn two_hundred_turkish_sentences_get_no_foreign_flag() {
    let all = sentences();
    assert_eq!(all.len(), 200, "the fixture holds 200 sentences");
    let mut flagged = Vec::new();
    for sentence in &all {
        for flag in analyze(sentence, &[]) {
            if flag.kind == FlagKind::Foreign {
                flagged.push((flag.word, sentence.to_string()));
            }
        }
    }
    for (word, sentence) in &flagged {
        eprintln!("false foreign flag: {word} — {sentence}");
    }
    eprintln!("false foreign flags: {}", flagged.len());
    assert_eq!(flagged.len(), 0);
}

#[test]
fn the_render_check_sentence_is_transformed() {
    let user = vec![("Beethoven".to_string(), "Betovın".to_string())];
    assert_eq!(apply("Beethoven'ın hikayesi", &user), "Betovın'ın hikâyesi");
}
