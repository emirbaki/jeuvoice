use jeuvoice_core::subtitles::{script_texts, to_srt, to_srt_scripted, to_txt, to_vtt, to_vtt_scripted};
use jeuvoice_core::transcript::{Transcript, Word};

fn w(text: &str, start: f64, end: f64) -> Word {
    Word { text: text.into(), start, end, prob: 0.9 }
}

fn two_sentences() -> Transcript {
    Transcript {
        language: "tr".into(),
        words: vec![w("Merhaba.", 0.0, 0.6), w("Bugün", 1.5, 1.9), w("oyun", 1.9, 2.2), w("konuşuyoruz.", 2.2, 3.0)],
    }
}

#[test]
fn srt_of_two_sentences() {
    // The first cue grows to the 0.8 s minimum for reading time.
    let expected = "1\n00:00:00,000 --> 00:00:00,800\nMerhaba.\n\n2\n00:00:01,500 --> 00:00:03,000\nBugün oyun konuşuyoruz.\n\n";
    assert_eq!(to_srt(&two_sentences()), expected);
}

#[test]
fn vtt_has_header_and_dot_millis() {
    let v = to_vtt(&two_sentences());
    assert!(v.starts_with("WEBVTT\n\n"));
    assert!(v.contains("00:00:01.500 --> 00:00:03.000"));
    assert!(!v.contains(','));
}

#[test]
fn txt_is_one_line_per_cue() {
    assert_eq!(to_txt(&two_sentences()), "Merhaba.\nBugün oyun konuşuyoruz.\n");
    assert_eq!(to_txt(&Transcript::default()), "");
}

fn secs(t: &str) -> f64 {
    let t = t.replace(',', ".");
    let p: Vec<f64> = t.split(':').map(|x| x.parse().unwrap()).collect();
    p[0] * 3600.0 + p[1] * 60.0 + p[2]
}

#[test]
fn long_text_wraps_at_42_and_splits_cues() {
    let words = (0..30).map(|i| w("abcçde", i as f64 * 0.3, i as f64 * 0.3 + 0.3)).collect();
    let t = Transcript { language: "tr".into(), words };
    let srt = to_srt(&t);
    let mut cues = 0;
    for block in srt.trim_end().split("\n\n") {
        cues += 1;
        let lines: Vec<&str> = block.lines().collect();
        let (a, b) = lines[1].split_once(" --> ").unwrap();
        assert!(secs(b) - secs(a) <= 6.0);
        let text = &lines[2..];
        assert!(text.len() <= 2, "too many lines: {block}");
        for l in text {
            assert!(l.chars().count() <= 42, "line too long: {l}");
        }
    }
    assert!(cues >= 3);
}

#[test]
fn gap_starts_new_cue_and_long_word_stands_alone() {
    let long = "a".repeat(50);
    let t = Transcript { language: "tr".into(), words: vec![w("bir", 0.0, 0.2), w("iki", 0.9, 1.1), w(&long, 1.1, 1.5), w("x", 1.5, 1.6)] };
    let txt = to_txt(&t);
    assert_eq!(
        txt,
        format!(
            "bir
iki {long}
x
"
        )
    );
    let srt = to_srt(&t);
    assert!(srt.contains(&format!(
        "iki
{long}

"
    )));
}

#[test]
fn empty_transcript_gives_empty_srt() {
    assert_eq!(to_srt(&Transcript::default()), "");
    assert_eq!(to_vtt(&Transcript::default()), "WEBVTT\n\n");
}

#[test]
fn a_pause_or_a_sentence_end_starts_a_new_cue() {
    let pause = Transcript { language: "tr".into(), words: vec![w("Bir", 0.0, 0.4), w("iki", 0.4, 0.8), w("üç", 1.5, 1.9)] };
    assert_eq!(to_txt(&pause), "Bir iki\nüç\n");

    let sentence = Transcript { language: "tr".into(), words: vec![w("Bir.", 0.0, 0.5), w("İki", 0.6, 1.0)] };
    assert_eq!(to_txt(&sentence), "Bir.\nİki\n");
}

#[test]
fn a_cue_is_capped_at_six_seconds() {
    let words = (0..30).map(|i| w("kelime", i as f64 * 0.4, i as f64 * 0.4 + 0.4)).collect();
    let srt = to_srt(&Transcript { language: "tr".into(), words });
    for block in srt.trim_end().split("\n\n") {
        let lines: Vec<&str> = block.lines().collect();
        let (a, b) = lines[1].split_once(" --> ").unwrap();
        assert!(secs(b) - secs(a) <= 6.0, "cue longer than six seconds: {block}");
    }
}

#[test]
fn the_time_format_is_srt_with_comma_and_vtt_with_dot() {
    let t = Transcript { language: "tr".into(), words: vec![w("Bir", 1.234, 2.0)] };
    assert!(to_srt(&t).contains("00:00:01,234 --> 00:00:02,000"));
    assert!(to_vtt(&t).contains("00:00:01.234 --> 00:00:02.000"));
    assert!(!to_vtt(&t).contains(','));
}

#[test]
fn a_short_cue_grows_but_the_last_cue_may_stay_short() {
    let t = Transcript { language: "tr".into(), words: vec![w("Bir", 0.0, 0.2), w("İki", 1.0, 1.2)] };
    let srt = to_srt(&t);
    let first = srt.split("\n\n").next().unwrap();
    let (a, b) = first.lines().nth(1).unwrap().split_once(" --> ").unwrap();
    assert!((secs(b) - secs(a) - 0.8).abs() < 0.001, "the first cue is 0.8 s: {first}");
    let last = srt.trim_end().split("\n\n").last().unwrap();
    let (a, b) = last.lines().nth(1).unwrap().split_once(" --> ").unwrap();
    assert!((secs(b) - secs(a) - 0.2).abs() < 0.001, "the last cue keeps its short end: {last}");
}

#[test]
fn the_script_spelling_wins_where_the_words_match() {
    let t = Transcript {
        language: "tr".into(),
        words: vec![w("joel", 0.0, 0.4), w("ve", 0.4, 0.6), w("ellie", 0.6, 1.0), w("geldi", 1.0, 1.4)],
    };
    let script = "Joel ve Ellie geldi.";
    assert_eq!(script_texts(script, &t), ["Joel", "ve", "Ellie", "geldi."]);
    assert!(to_srt_scripted(&t, script).contains("Joel ve Ellie geldi."));
    assert!(to_vtt_scripted(&t, script).contains("Joel ve Ellie geldi."));
}

#[test]
fn a_changed_word_keeps_the_heard_text() {
    let t = Transcript { language: "tr".into(), words: vec![w("joel", 0.0, 0.4), w("köpek", 0.4, 0.8), w("gördü", 0.8, 1.2)] };
    let srt = to_srt_scripted(&t, "Joel kedi gördü.");
    assert!(srt.contains("köpek"), "the heard word stays: {srt}");
    assert!(!srt.contains("kedi"), "the changed script word does not replace the heard one: {srt}");
}
