//! The frame estimate of the engine: `RuleDurationEstimator` (`utils/duration.py`). The model
//! turns the text into a frame count from per-character weights: one Latin letter is 1.0, a
//! space 0.2, a punctuation mark 0.5, a digit 3.5. The reference text and its frame count give
//! the speed of the voice, so the same text at another speed scales the count.

use unicode_general_category::{GeneralCategory, get_general_category};

use jeuvoice_core::turkish::{consonant_count, syllable_count};

use crate::duration_table::{RANGES, weight_of};

/// The weight of one character, as `_get_char_weight` (duration.py:145).
fn char_weight(c: char) -> f64 {
    let code = c as u32;
    if (0x41..=0x5A).contains(&code) || (0x61..=0x7A).contains(&code) {
        return weight_of("latin");
    }
    if code == 0x20 {
        return weight_of("space");
    }
    // The Arabic tatweel is a mark with no sound.
    if code == 0x0640 {
        return weight_of("mark");
    }
    use GeneralCategory::*;
    match get_general_category(c) {
        NonspacingMark | SpacingMark | EnclosingMark => return weight_of("mark"),
        ConnectorPunctuation | DashPunctuation | OpenPunctuation | ClosePunctuation | InitialPunctuation
        | FinalPunctuation | OtherPunctuation | MathSymbol | CurrencySymbol | ModifierSymbol | OtherSymbol => {
            return weight_of("punctuation");
        }
        SpaceSeparator | LineSeparator | ParagraphSeparator => return weight_of("space"),
        DecimalNumber | LetterNumber | OtherNumber => return weight_of("digit"),
        _ => {}
    }
    // The block table: the first range whose end is not below this code point.
    let index = RANGES.partition_point(|(end, _)| *end < code);
    if let Some((_, script)) = RANGES.get(index) {
        weight_of(script)
    } else if code > 0x20000 {
        weight_of("cjk")
    } else {
        weight_of("default")
    }
}

/// The sum of the weights of every character of `text`.
pub fn total_weight(text: &str) -> f64 {
    text.chars().map(char_weight).sum()
}

/// The estimated duration, in the same unit as `ref_frames` (frames of 25 per second).
///
/// The engine boosts a very short estimate with a cube root, so a one-word line does not
/// become five frames of audio.
pub fn estimate_duration(text: &str, ref_text: &str, ref_frames: usize) -> f64 {
    if ref_frames == 0 || ref_text.is_empty() {
        return 0.0;
    }
    let ref_weight = total_weight(ref_text);
    if ref_weight == 0.0 {
        return 0.0;
    }
    let speed_factor = ref_weight / ref_frames as f64;
    let estimate = total_weight(text) / speed_factor;
    if estimate < 50.0 {
        50.0 * (estimate / 50.0).powf(1.0 / 3.0)
    } else {
        estimate
    }
}

/// The frame count of `text`, as `_estimate_target_tokens` (`omnivoice.py:1198`).
///
/// Without a reference text the engine falls back to "Nice to meet you." and 25 frames.
/// `speed` above 1.0 makes the speech faster and the count shorter.
pub fn estimate_frames(text: &str, ref_text: Option<&str>, ref_frames: Option<usize>, speed: f32) -> usize {
    let (ref_text, ref_frames) = match (ref_text, ref_frames) {
        (Some(t), Some(n)) if !t.is_empty() => (t, n),
        _ => ("Nice to meet you.", 25),
    };
    let mut estimate = estimate_duration(text, ref_text, ref_frames);
    if speed > 0.0 && speed != 1.0 {
        estimate /= speed as f64;
    }
    (estimate.max(0.0) as usize).max(1)
}

/// The model's frames per second.
pub const FPS: f64 = 25.0;

/// The Turkish articulation rate in syllables per second, fitted on the user's clips.
pub const TR_RATE: f32 = 7.55;

/// The Turkish length rule, for a part in Turkish.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrLength {
    /// Whether the rule is on. Off falls back to [`estimate_frames`].
    pub on: bool,
    /// Syllables per second. `None` uses [`TR_RATE`].
    pub rate: Option<f32>,
}

impl Default for TrLength {
    fn default() -> Self {
        Self { on: true, rate: None }
    }
}

/// The commas and the inner sentence ends of `text`: the pause markers of the Turkish rule.
///
/// A run of end marks is one sentence end, and the end at the very end of the text is not a
/// pause, so the caller drops one end.
fn pause_counts(text: &str) -> (usize, usize) {
    let chars: Vec<char> = text.trim().chars().collect();
    let (mut commas, mut ends) = (0usize, 0usize);
    for (i, &c) in chars.iter().enumerate() {
        match c {
            ',' | ';' | ':' => commas += 1,
            '.' | '!' | '?' | '…' => {
                // One run of end marks is one sentence end.
                if chars.get(i + 1).is_none_or(|next| next.is_whitespace()) {
                    ends += 1;
                }
            }
            _ => {}
        }
    }
    (commas, ends)
}

/// The seconds of a Turkish part: one syllable per vowel at `rate`, plus short pauses.
///
/// The user's clips speak at 7.54 syllables per second without pauses, and the takes the
/// user liked hold 0.15 to 0.30 s of pauses, so a comma gets 0.12 s and an inner sentence
/// end 0.15 s. A sentence end at the very end of the text is not a pause.
pub fn tr_duration(text: &str, rate: f32) -> f64 {
    let rate = if rate.is_finite() && rate > 0.0 { f64::from(rate) } else { f64::from(TR_RATE) };
    let syllables = syllable_count(text) as f64;
    let (commas, ends) = pause_counts(text);
    syllables / rate + 0.12 * commas as f64 + 0.15 * ends.saturating_sub(1) as f64
}

/// The speech time of one Turkish syllable in the consonant rule, fitted on the clips on
/// 2026-12-03 (`try_omnivoice.py`, `tr_duration(..., consonants=True)`).
pub const TR_SEC_PER_SYLLABLE: f64 = 0.0317;

/// The speech time of one Turkish consonant in the consonant rule, from the same fit.
pub const TR_SEC_PER_CONSONANT: f64 = 0.0767;

/// The seconds of a Turkish text with the consonant term: 0.0317 s per syllable plus
/// 0.0767 s per consonant, plus the pauses of [`tr_duration`].
///
/// The fit on 2026-12-03 gave a median error of 6.3% against 8.3% for the syllable rule. Use
/// it for an inpaint span only: a user A/B test on 2026-12-03 showed that it helps a short
/// part with many consonants and hurts a long part, such as "damara".
pub fn tr_duration_with_consonants(text: &str) -> f64 {
    let syllables = syllable_count(text) as f64;
    let consonants = consonant_count(text) as f64;
    let (commas, ends) = pause_counts(text);
    let speech = TR_SEC_PER_SYLLABLE * syllables + TR_SEC_PER_CONSONANT * consonants;
    speech + 0.12 * commas as f64 + 0.15 * ends.saturating_sub(1) as f64
}

/// The frame count of a Turkish text from [`tr_duration_with_consonants`], rounded up.
///
/// The rule gives 19.3 frames for "tam üç gün sürdü", and the take the user liked held 20
/// frames. A frame count therefore rounds up: the span then never speaks faster than the fit.
pub fn estimate_frames_tr_consonants(text: &str) -> usize {
    (tr_duration_with_consonants(text).max(0.0) * FPS).ceil().max(1.0) as usize
}

/// The frame count of a Turkish part, from [`tr_duration`] at [`FPS`].
pub fn estimate_frames_tr(text: &str, speed: f32, rate: f32) -> usize {
    let mut seconds = tr_duration(text, rate);
    if speed > 0.0 && speed != 1.0 {
        seconds /= speed as f64;
    }
    (seconds.max(0.0) * FPS).round().max(1.0) as usize
}

/// The frame count of a part in `language`: the Turkish rule for `tr`, otherwise the
/// engine's estimate.
pub fn estimate_frames_for(
    text: &str,
    language: Option<&str>,
    ref_text: Option<&str>,
    ref_frames: Option<usize>,
    speed: f32,
    tr: TrLength,
) -> usize {
    if tr.on && language.is_some_and(|l| l.eq_ignore_ascii_case("tr")) {
        estimate_frames_tr(text, speed, tr.rate.unwrap_or(TR_RATE))
    } else {
        estimate_frames(text, ref_text, ref_frames, speed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_follow_the_script() {
        assert_eq!(total_weight("ab"), 2.0);
        assert_eq!(total_weight("a b"), 2.2);
        assert_eq!(total_weight("a, b"), 2.7);
        assert_eq!(total_weight("7"), 3.5);
        // The Turkish letters are Latin: they all sit under the first block end (0x02AF).
        assert_eq!(total_weight("ğışçöüİ"), 7.0);
        // A combining mark is silent.
        assert_eq!(total_weight("a\u{0301}"), 1.0);
    }

    #[test]
    fn a_short_line_is_boosted_and_a_zero_frame_reference_gives_one() {
        assert!(estimate_duration("hi", "a much longer reference line", 100) < 50.0);
        assert_eq!(estimate_frames("hi", Some("reference"), Some(0), 1.0), 1);
        // Without a reference the engine falls back to "Nice to meet you." and 25 frames,
        // and the cube-root boost turns 3.5 frames into 20.
        assert_eq!(estimate_frames("hi", None, None, 1.0), 20);
    }

    #[test]
    fn speed_scales_the_count_down() {
        let base = estimate_frames("bu bir deneme cümlesidir", Some("kısa bir metin"), Some(40), 1.0);
        let fast = estimate_frames("bu bir deneme cümlesidir", Some("kısa bir metin"), Some(40), 2.0);
        assert!(fast < base);
    }

    /// The part 9 text of the fixture (`tts_lab/data/fixtures/stretch_part9/text.txt`).
    const PART9: &str = "enfekte karınca yerden yirmi beş santim yükseklikteki bir yaprağa tırmanır, çenesiyle damara tutunur ve ölür. mantar onun kafasından çıkar.";

    #[test]
    fn the_turkish_rule_matches_the_fitted_length() {
        let seconds = tr_duration(PART9, TR_RATE);
        assert!((seconds - 6.63).abs() < 0.01, "seconds {seconds}");
        let frames = estimate_frames_tr(PART9, 1.0, TR_RATE);
        assert!((frames as i64 - 166).abs() <= 1, "frames {frames}");
    }

    #[test]
    fn a_short_turkish_question_fits_the_rule() {
        let seconds = tr_duration("zombiler gerçek olabilir mi?", TR_RATE);
        assert!((seconds - 1.32).abs() < 0.01, "seconds {seconds}");
    }

    #[test]
    fn the_dotted_and_dotless_i_count_the_same() {
        assert_eq!(tr_duration("IŞIK", TR_RATE), tr_duration("ışık", TR_RATE));
        assert_eq!(tr_duration("İSTANBUL", TR_RATE), tr_duration("istanbul", TR_RATE));
    }

    #[test]
    fn an_english_part_keeps_the_old_estimate() {
        let old = estimate_frames("hello there", Some("reference"), Some(40), 1.0);
        let now = estimate_frames_for("hello there", Some("en"), Some("reference"), Some(40), 1.0, TrLength::default());
        assert_eq!(now, old);
    }

    #[test]
    fn the_rule_off_keeps_the_old_estimate() {
        let old = estimate_frames(PART9, Some("reference"), Some(40), 1.0);
        let off = estimate_frames_for(PART9, Some("tr"), Some("reference"), Some(40), 1.0, TrLength { on: false, rate: None });
        assert_eq!(off, old);
    }

    #[test]
    fn speed_halves_the_turkish_frames() {
        assert_eq!(estimate_frames_tr(PART9, 1.0, TR_RATE), 166);
        assert_eq!(estimate_frames_tr(PART9, 2.0, TR_RATE), 83);
    }

    #[test]
    fn the_consonant_rule_matches_the_liked_take() {
        // 5 syllables and 8 consonants: 0.0317 * 5 + 0.0767 * 8 = 0.772 s.
        let seconds = tr_duration_with_consonants("tam üç gün sürdü");
        assert!((seconds - 0.772).abs() < 0.001, "seconds {seconds}");
        // 19.3 frames, and the take the user liked held 20 frames: the rule rounds up.
        assert_eq!(estimate_frames_tr_consonants("tam üç gün sürdü"), 20);
    }

    #[test]
    fn the_consonant_rule_counts_the_pauses() {
        // The same words with one comma add 0.12 s: a sentence end at the end is no pause.
        let seconds = tr_duration_with_consonants("tam üç gün, sürdü.");
        assert!((seconds - 0.8921).abs() < 1e-9, "seconds {seconds}");
    }

    #[test]
    fn many_consonants_take_more_time_than_the_syllable_rule() {
        // 5 syllables and 10 consonants: 0.9255 s, against 0.66 s at the syllable rate.
        let text = "Trabzon'dan Kars'a";
        assert!(tr_duration_with_consonants(text) > tr_duration(text, TR_RATE));
    }
}
