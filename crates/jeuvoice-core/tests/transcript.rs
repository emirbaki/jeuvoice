use jeuvoice_core::transcript::{Transcript, Word, word_stretch};

fn w(text: &str, start: f64, end: f64) -> Word {
    Word { text: text.into(), start, end, prob: 0.9 }
}

#[test]
fn text_joins_words_with_space() {
    let t = Transcript { language: "tr".into(), words: vec![w("Merhaba.", 0.0, 0.6), w("Bugün", 1.0, 1.4)] };
    assert_eq!(t.text(), "Merhaba. Bugün");
}

#[test]
fn set_word_keeps_times() {
    let mut t = Transcript { language: "tr".into(), words: vec![w("Merhaba.", 0.0, 0.6)] };
    t.set_word(0, "Selam.");
    assert_eq!(t.words[0].text, "Selam.");
    assert_eq!(t.words[0].start, 0.0);
    assert_eq!(t.words[0].end, 0.6);
    assert_eq!(t.words[0].prob, 0.9);
}

#[test]
fn json_round_trip() {
    let t = Transcript { language: "tr".into(), words: vec![w("a", 0.0, 0.1)] };
    let s = serde_json::to_string(&t).unwrap();
    assert_eq!(serde_json::from_str::<Transcript>(&s).unwrap(), t);
}

#[test]
fn word_stretch_scores_the_named_word() {
    let words = vec![w("çenesiyle", 0.0, 0.6), w("damara", 0.6, 1.0), w("tutunur", 1.0, 1.4)];
    let score = word_stretch(&words, "damara").expect("the word is there");
    // 0.4 s over three syllables.
    assert!((score - 0.4 / 3.0).abs() < 1e-9, "score {score}");
}

#[test]
fn word_stretch_ignores_case_and_punctuation() {
    let words = vec![w("Damara,", 1.0, 1.24), w("tutunur", 1.24, 1.6)];
    let score = word_stretch(&words, "damara").expect("the word is there");
    assert!((score - 0.08).abs() < 1e-9, "score {score}");
}

#[test]
fn word_stretch_is_none_when_the_word_is_missing() {
    let words = vec![w("çenesiyle", 0.0, 0.6), w("tutunur", 0.6, 1.0)];
    assert_eq!(word_stretch(&words, "damara"), None);
}

#[test]
fn word_stretch_skips_a_word_with_no_time() {
    let words = vec![w("damara", 1.0, 1.0)];
    assert_eq!(word_stretch(&words, "damara"), None);
}
