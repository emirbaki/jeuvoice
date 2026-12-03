//! The inpaint span of one word: which words, which frames, and the target of the decode.
//!
//! Handoff 2026-12-04. An inpaint decode starts from the known tokens of a take and masks only
//! the frames of the bad word, so every other token stays the same. This module holds the two
//! pure steps of that path, which a test can check with no model:
//!
//! 1. [`pick_span`]: the word the user clicked plus its neighbours, in frames of the take.
//! 2. [`build_target`]: the left context, the masked new span, the right context and, at a
//!    sentence end, the fixed silence tail.
//!
//! The model call is [`crate::service::Voice::render_inpaint`].

use std::ops::Range;

use crate::decode::Tokens;
use crate::duration::{FPS, estimate_frames_tr_consonants};
use crate::silence::{SILENCE_CODEBOOKS, SILENCE_FRAMES, silence_tokens};

/// The silence the model puts on each side of a rendered take, in seconds.
///
/// The audio tokens cover the take without this pad, so a word time from the take is
/// [`PAD_S`] later than the same moment in the tokens.
pub const PAD_S: f64 = 0.1;

/// The frames per second of the audio tokens: 24 kHz / 960 samples.
pub const FRAME_RATE: f64 = FPS;

/// The margin on each side of the picked span, in frames. One frame is 40 ms.
pub const MARGIN_FRAMES: i64 = 1;

/// The most words before a last word the span takes. The prototype showed that a sentence end
/// needs two words of context: "tam üç gün sürdü" from "tam".
pub const TAIL_CONTEXT_WORDS: usize = 2;

/// One word of a take: its text and its times in the take, in seconds.
#[derive(Debug, Clone, PartialEq)]
pub struct TimedWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
}

/// The words of a take to render again, and how.
#[derive(Debug, Clone, PartialEq)]
pub struct SpanPick {
    /// The first word of the span.
    pub first: usize,
    /// The last word of the span, inclusive.
    pub last: usize,
    /// The frames to mask in the take's tokens.
    pub frames: Range<usize>,
    /// The new length of the span, from the Turkish length rule with consonants.
    pub new_frames: usize,
    /// The clicked word is the last word of the take: add the silence tail.
    pub tail: bool,
    /// The text of the span words, separated by one space.
    pub text: String,
}

/// The target of an inpaint decode: the known tokens around the new span, and the span.
#[derive(Debug, Clone, PartialEq)]
pub struct Target {
    /// Codebook-major `codebooks * len` tokens, as [`crate::decode::Inpaint::known`] wants them.
    /// The new span frames hold `0`, which the decode overwrites with the mask id.
    pub known: Vec<i32>,
    /// The frames to render again, in the target.
    pub span: Range<usize>,
    /// The frames of the target.
    pub len: usize,
    /// The frames of the fixed silence tail at the end. `0` without a tail.
    pub tail_frames: usize,
}

/// The frame span of a word: `seconds × 25` with one frame of margin on each side, clamped
/// inside the take.
///
/// `pad_s` is [`PAD_S`] for a rendered take, whose word times sit after the 0.1 s pad, and
/// `0.0` for times that already count from the first token.
pub fn span_frames(start_s: f64, end_s: f64, pad_s: f64, frames: usize) -> Option<Range<usize>> {
    if frames == 0 || !start_s.is_finite() || !end_s.is_finite() {
        return None;
    }
    let margin = MARGIN_FRAMES as f64;
    let start = ((start_s - pad_s) * FRAME_RATE).floor() - margin;
    let end = ((end_s - pad_s) * FRAME_RATE).ceil() + margin;
    // Clamp inside the take, and keep at least one frame.
    let start = start.max(0.0).min((frames - 1) as f64) as usize;
    let end = end.max((start + 1) as f64).min(frames as f64) as usize;
    Some(start..end)
}

/// The words to render again for a click on `clicked`.
///
/// A middle word takes one neighbour on each side. The last word of the take takes up to
/// [`TAIL_CONTEXT_WORDS`] words before it and sets the tail flag. The span never leaves the
/// take.
pub fn pick_span(words: &[TimedWord], clicked: usize, frames: usize, pad_s: f64) -> Option<SpanPick> {
    let last = words.len().checked_sub(1)?;
    if clicked > last {
        return None;
    }
    // A sentence end needs the words before it: the model must hear how the sentence ran.
    let (first, end, tail) = if clicked == last {
        (clicked.saturating_sub(TAIL_CONTEXT_WORDS), last, true)
    } else {
        (clicked.saturating_sub(1), (clicked + 1).min(last), false)
    };
    let text = words[first..=end].iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
    let frames = span_frames(words[first].start, words[end].end, pad_s, frames)?;
    Some(SpanPick {
        first,
        last: end,
        frames,
        new_frames: estimate_frames_tr_consonants(&text),
        tail,
        text,
    })
}

/// The frames of a rendered take: the samples without the [`PAD_S`] pad on each side, cut to
/// whole hops of 960 samples. This is what the audio encoder sees (`omni_inpaint.py`,
/// `encode_take`).
pub fn take_frames(samples: usize) -> usize {
    let pad = (PAD_S * 24_000.0) as usize;
    let body = samples.saturating_sub(2 * pad);
    body / crate::audio_prep::HOP
}

/// Wrap the flat ids of the audio encoder into a token row of `codebooks` codebooks.
pub fn tokens_from_ids(codebooks: usize, ids: Vec<i32>) -> crate::Result<Tokens> {
    if codebooks == 0 || ids.is_empty() || ids.len() % codebooks != 0 {
        return Err(crate::TtsError::Render(format!(
            "the audio encoder gave {} ids, which is not {codebooks} codebooks of whole frames",
            ids.len()
        )));
    }
    Ok(Tokens { codebooks, len: ids.len() / codebooks, ids })
}

/// The target of the inpaint decode: the left context, `new_frames` masked frames, the right
/// context, and the silence tail when `tail` is set.
///
/// The span must lie inside the take and the new span must hold at least one frame.
pub fn build_target(tokens: &Tokens, span: Range<usize>, new_frames: usize, tail: bool) -> crate::Result<Target> {
    use crate::TtsError;

    let frames = tokens.len;
    if span.start >= span.end {
        return Err(TtsError::Render(format!("the inpaint span {}..{} is empty", span.start, span.end)));
    }
    if span.end > frames {
        return Err(TtsError::Render(format!(
            "the inpaint span {}..{} ends past the {frames} frames of the take",
            span.start, span.end
        )));
    }
    if new_frames == 0 {
        return Err(TtsError::Render("the new inpaint span needs at least one frame".into()));
    }
    let codebooks = tokens.codebooks;
    if tokens.ids.len() != codebooks * frames {
        return Err(TtsError::Render(format!(
            "the take has {} tokens, not {codebooks} codebooks of {frames} frames",
            tokens.ids.len()
        )));
    }
    let tail_frames = if tail { SILENCE_FRAMES } else { 0 };
    let left = span.start;
    let right = frames - span.end;
    let len = left + new_frames + right + tail_frames;
    let mut known = Vec::with_capacity(codebooks * len);
    for c in 0..codebooks {
        let row = &tokens.ids[c * frames..(c + 1) * frames];
        known.extend_from_slice(&row[..left]);
        // The new span: the decode sets every codebook of it to the mask id, so the value here
        // is a placeholder. 0 is a real code, which keeps the input check happy.
        known.extend(std::iter::repeat_n(0, new_frames));
        known.extend_from_slice(&row[span.end..]);
        if tail_frames > 0 {
            // The silence tokens are codebook-major with the same eight codebooks. The decode
            // never changes them: they sit outside the span.
            let at = if c < SILENCE_CODEBOOKS { c * SILENCE_FRAMES } else { 0 };
            let silence = &silence_tokens()[at..at + tail_frames];
            known.extend_from_slice(silence);
        }
    }
    Ok(Target { known, span: left..left + new_frames, len, tail_frames })
}

/// `tokens` without its last `frames` frames, codebook by codebook.
pub fn strip_tail(tokens: &Tokens, frames: usize) -> Tokens {
    if frames == 0 || frames >= tokens.len {
        return tokens.clone();
    }
    let len = tokens.len - frames;
    let mut ids = Vec::with_capacity(tokens.codebooks * len);
    for c in 0..tokens.codebooks {
        ids.extend_from_slice(&tokens.ids[c * tokens.len..c * tokens.len + len]);
    }
    Tokens { codebooks: tokens.codebooks, len, ids }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::Tokens;

    /// A part9 word table: "enfekte karınca ... çenesiyle damara tutunur", the times of the
    /// prototype (`inpaint_part9_14/info.json`, span 95..108 for "damara").
    fn part9_words() -> Vec<TimedWord> {
        vec![
            TimedWord { text: "enfekte".into(), start: 0.18, end: 0.72 },
            TimedWord { text: "karınca".into(), start: 0.78, end: 1.34 },
            TimedWord { text: "çenesiyle".into(), start: 3.24, end: 3.84 },
            TimedWord { text: "damara".into(), start: 3.96, end: 4.38 },
            TimedWord { text: "tutunur".into(), start: 4.44, end: 5.04 },
        ]
    }

    #[test]
    fn the_span_frames_add_one_frame_of_margin() {
        // 1.0..1.4 s are frames 25..35, plus one on each side.
        assert_eq!(span_frames(1.0, 1.4, 0.0, 100), Some(24..36));
        // The pad moves the words back: 0.1 s is 2.5 frames.
        assert_eq!(span_frames(3.96, 4.38, PAD_S, 165), Some(95..108), "the prototype's damara span");
    }

    #[test]
    fn a_span_is_clamped_inside_the_take() {
        // A word at the very start cannot start before frame 0.
        assert_eq!(span_frames(0.0, 0.2, 0.0, 100), Some(0..6));
        // A word that ends with the take cannot end after the last frame.
        assert_eq!(span_frames(3.8, 4.0, 0.0, 100), Some(94..100));
        // A word past the end still gives one frame inside the take.
        assert_eq!(span_frames(9.0, 9.4, 0.0, 50), Some(49..50));
        assert_eq!(span_frames(1.0, 1.4, 0.0, 0), None, "a take with no frames has no span");
    }

    #[test]
    fn a_middle_word_takes_one_neighbour_on_each_side() {
        let pick = pick_span(&part9_words(), 3, 165, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (2, 4), "çenesiyle damara tutunur");
        // 3.24 s to 5.04 s without the 0.1 s pad is frames 78.5 to 123.5, plus one each side.
        assert_eq!(pick.frames, 77..125);
        assert!(!pick.tail, "a middle word needs no tail");
        assert_eq!(pick.text, "çenesiyle damara tutunur");
    }

    #[test]
    fn the_new_span_length_is_the_consonant_rule_of_the_span_words() {
        // The sentence-end fixture: "tam üç gün sürdü" is 20 frames, the take the user liked.
        let words = vec![
            TimedWord { text: "tam".into(), start: 1.9, end: 2.1 },
            TimedWord { text: "üç".into(), start: 2.15, end: 2.3 },
            TimedWord { text: "gün".into(), start: 2.35, end: 2.6 },
            TimedWord { text: "sürdü".into(), start: 2.64, end: 3.0 },
        ];
        let pick = pick_span(&words, 3, 62, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (1, 3));
        assert_eq!(pick.text, "üç gün sürdü");
        assert_eq!(pick.new_frames, crate::duration::estimate_frames_tr_consonants(&pick.text));
        assert!(pick.tail);
        // Two words before the last one is the prototype's context, but its span started at
        // "tam". The rule of the section 2 keeps two words, and the length rule does the rest.
        let all = vec![
            TimedWord { text: "tam".into(), start: 1.9, end: 2.1 },
            TimedWord { text: "üç".into(), start: 2.15, end: 2.3 },
            TimedWord { text: "gün".into(), start: 2.35, end: 2.6 },
            TimedWord { text: "sürdü".into(), start: 2.64, end: 3.0 },
        ];
        let pick = pick_span(&all, 1, 62, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (0, 2), "a middle word takes its neighbour on each side");
        assert_eq!(pick.text, "tam üç gün");
    }

    #[test]
    fn the_last_word_takes_the_words_before_it_and_the_tail() {
        let words = part9_words();
        let pick = pick_span(&words, 4, 165, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (2, 4), "two words before the last one");
        assert!(pick.tail, "the last word needs the tail");
    }

    #[test]
    fn the_first_word_takes_the_second_one() {
        let words = part9_words();
        let pick = pick_span(&words, 0, 165, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (0, 1), "enfekte karınca");
        assert!(!pick.tail);
        let one = vec![TimedWord { text: "tek".into(), start: 0.2, end: 0.5 }];
        let pick = pick_span(&one, 0, 20, 0.0).expect("a span");
        assert_eq!((pick.first, pick.last), (0, 0), "a one-word take keeps the one word");
        assert!(pick.tail, "the only word is the last word");
        assert_eq!(pick_span(&words, 9, 165, PAD_S), None, "a click past the words has no span");
    }

    /// Known tokens of three codebooks and six frames: `codebook * 100 + frame`.
    fn known(codebooks: usize, frames: usize) -> Tokens {
        let ids = (0..codebooks).flat_map(|c| (0..frames).map(move |p| (c * 100 + p) as i32)).collect();
        Tokens { codebooks, len: frames, ids }
    }

    #[test]
    fn the_target_is_the_left_the_new_span_and_the_right() {
        let tokens = known(2, 6);
        let target = build_target(&tokens, 2..4, 3, false).expect("a target");
        assert_eq!(target.len, 2 + 3 + 2, "left 2, new 3, right 2");
        assert_eq!(target.span, 2..5);
        assert_eq!(target.tail_frames, 0);
        for c in 0..2 {
            let row = &target.known[c * target.len..(c + 1) * target.len];
            let left = &tokens.ids[c * 6..c * 6 + 2];
            let right = &tokens.ids[c * 6 + 4..c * 6 + 6];
            assert_eq!(&row[..2], left, "codebook {c} keeps the left context");
            assert_eq!(&row[5..], right, "codebook {c} keeps the right context");
        }
    }

    #[test]
    fn a_tail_adds_the_silence_tokens_as_the_right_context() {
        let tokens = known(8, 10);
        let target = build_target(&tokens, 4..10, 4, true).expect("a target");
        assert_eq!(target.tail_frames, SILENCE_FRAMES);
        assert_eq!(target.len, 4 + 4 + 0 + SILENCE_FRAMES);
        assert_eq!(target.span, 4..8);
        for c in 0..SILENCE_CODEBOOKS {
            let row = &target.known[c * target.len..(c + 1) * target.len];
            let want = &silence_tokens()[c * SILENCE_FRAMES..(c + 1) * SILENCE_FRAMES];
            assert_eq!(&row[target.len - SILENCE_FRAMES..], want, "codebook {c} ends with the silence");
            assert_eq!(&row[..4], &tokens.ids[c * 10..c * 10 + 4], "codebook {c} keeps the left");
        }
    }

    #[test]
    fn a_bad_span_is_a_plain_error() {
        let tokens = known(2, 6);
        assert!(build_target(&tokens, 3..3, 2, false).is_err(), "an empty span has nothing to render");
        assert!(build_target(&tokens, 4..7, 2, false).is_err(), "a span past the end");
        assert!(build_target(&tokens, 1..3, 0, false).is_err(), "a new span needs a frame");
        let err = build_target(&tokens, 4..7, 2, false).unwrap_err().to_string();
        assert!(err.contains('6'), "the message names the frame count: {err}");
    }

    #[test]
    fn the_tail_frames_leave_the_returned_tokens() {
        let tokens = Tokens { codebooks: 2, len: 6, ids: (0..12).map(|i| i as i32).collect() };
        let cut = strip_tail(&tokens, 2);
        assert_eq!(cut.len, 4);
        assert_eq!(cut.ids, vec![0, 1, 2, 3, 6, 7, 8, 9], "each codebook loses its last two frames");
        assert_eq!(strip_tail(&tokens, 0), tokens, "no tail leaves the tokens");
    }

    #[test]
    fn a_take_loses_its_pad_before_the_frames_count() {
        // part9_14.wav is 163 200 samples: 6.8 s, 165 frames without the two 0.1 s pads.
        assert_eq!(take_frames(163_200), 165);
        // 4800 samples are all pad: no frames. A short take is never negative.
        assert_eq!(take_frames(4800), 0);
        assert_eq!(take_frames(0), 0);
        // A leftover under one hop is cut, as `encode_take` cuts it.
        assert_eq!(take_frames(4800 + 1920 + 500), 2);
    }

    #[test]
    fn the_encoder_ids_wrap_into_codebook_rows() {
        let t = tokens_from_ids(8, (0..8 * 5).collect()).expect("whole frames");
        assert_eq!(t.len, 5);
        assert_eq!(t.codebooks, 8);
        assert!(tokens_from_ids(8, vec![1, 2, 3]).is_err(), "a part frame is not a frame");
        assert!(tokens_from_ids(0, vec![1]).is_err());
        assert!(tokens_from_ids(8, vec![]).is_err());
    }
}
