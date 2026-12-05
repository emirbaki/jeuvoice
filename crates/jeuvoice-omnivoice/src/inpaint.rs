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

/// The most words before a last word the span takes. The prototype span the user liked was
/// "tam üç gün sürdü" for a click on "sürdü", so a sentence end takes three words of context.
pub const TAIL_CONTEXT_WORDS: usize = 3;

/// The known context on each side of the span, in seconds. A decode attends over the whole
/// take, so a shorter window makes the decode cheaper. The window is cut at word edges.
pub const CONTEXT_S: f64 = 3.5;

/// The samples of one audio frame at 24 kHz.
pub const FRAME_SAMPLES: usize = 960;

/// The crossfade at each join of a spliced window, in samples. 10 ms is 240 samples.
pub const JOIN_FADE_SAMPLES: usize = 240;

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

/// The frames of the known context around `span`: at most `context_s` on each side, cut at
/// the start of a word on the left and at the end of a word on the right.
///
/// The words are the words of the part in part seconds. The window always covers the span,
/// and it covers the whole part when the part is short. `context_s` of 0 gives the whole part.
pub fn context_window(
    words: &[TimedWord],
    span: Range<usize>,
    frames: usize,
    pad_s: f64,
    context_s: f64,
) -> Range<usize> {
    if frames == 0 || span.start >= frames || context_s <= 0.0 {
        return 0..frames;
    }
    let span_end = span.end.min(frames);
    let span_start_s = span.start as f64 / FRAME_RATE + pad_s;
    let span_end_s = span_end as f64 / FRAME_RATE + pad_s;
    let left_limit = span_start_s - context_s;
    let right_limit = span_end_s + context_s;
    // The words that end before the span can be the left context. The last one that starts
    // at or before the limit starts the window: a word is never cut in half.
    let mut window_start_s = span_start_s;
    for word in words {
        if word.end <= span_start_s + 1e-6 && word.start <= left_limit {
            window_start_s = word.start;
        }
    }
    let mut window_end_s = span_end_s;
    for word in words {
        if word.start >= span_end_s - 1e-6 && word.end <= right_limit {
            window_end_s = word.end;
        }
    }
    let start = ((window_start_s - pad_s) * FRAME_RATE).floor().max(0.0) as usize;
    let end = ((window_end_s - pad_s) * FRAME_RATE).ceil().max(0.0) as usize;
    start.min(span.start)..end.clamp(span_end, frames)
}

/// `tokens` cut to `range`, codebook by codebook.
pub fn slice_tokens(tokens: &Tokens, range: Range<usize>) -> crate::Result<Tokens> {
    if range.start >= range.end || range.end > tokens.len {
        return Err(crate::TtsError::Render(format!(
            "the token window {}..{} is not inside the {} frames of the take",
            range.start, range.end, tokens.len
        )));
    }
    let len = range.end - range.start;
    let mut ids = Vec::with_capacity(tokens.codebooks * len);
    for c in 0..tokens.codebooks {
        ids.extend_from_slice(&tokens.ids[c * tokens.len + range.start..c * tokens.len + range.end]);
    }
    Ok(Tokens { codebooks: tokens.codebooks, len, ids })
}

/// `tokens` with the frames of `window` replaced by `generated`.
///
/// `generated` holds the left context, the new span and the right context of that window, so
/// its length may differ from the window. The tail frames are already cut from it.
pub fn replace_window(tokens: &Tokens, window: Range<usize>, generated: &Tokens) -> crate::Result<Tokens> {
    if generated.codebooks != tokens.codebooks {
        return Err(crate::TtsError::Render(format!(
            "the generated tokens have {} codebooks, the take has {}",
            generated.codebooks, tokens.codebooks
        )));
    }
    if window.start >= window.end || window.end > tokens.len {
        return Err(crate::TtsError::Render(format!(
            "the token window {}..{} is not inside the {} frames of the take",
            window.start, window.end, tokens.len
        )));
    }
    let len = tokens.len - (window.end - window.start) + generated.len;
    let mut ids = Vec::with_capacity(tokens.codebooks * len);
    for c in 0..tokens.codebooks {
        let row = &tokens.ids[c * tokens.len..(c + 1) * tokens.len];
        ids.extend_from_slice(&row[..window.start]);
        ids.extend_from_slice(&generated.ids[c * generated.len..(c + 1) * generated.len]);
        ids.extend_from_slice(&row[window.end..]);
    }
    Ok(Tokens { codebooks: tokens.codebooks, len, ids })
}

/// The samples of a frame range in a part wave: the 0.1 s pad, then one hop per frame.
pub fn window_samples(window: Range<usize>, rate: u32) -> Range<usize> {
    let pad = (PAD_S * f64::from(rate)) as usize;
    pad + window.start * FRAME_SAMPLES..pad + window.end * FRAME_SAMPLES
}

/// The level of `window` against the context of the span in `part`: the gain that keeps the
/// voice at one level across the join.
///
/// The comparison leaves the old word out: a burst word is loud, and matching its level would
/// make the new word quiet. The value is clamped, so a quiet window cannot blow up.
pub fn level_gain(part: &[f32], window: &[f32], frames: Range<usize>, span: Range<usize>, rate: u32) -> f32 {
    let range = window_samples(frames.clone(), rate);
    if window.is_empty() || range.start >= part.len() {
        return 1.0;
    }
    let pad = (PAD_S * f64::from(rate)) as usize;
    let span_start = (pad + span.start * FRAME_SAMPLES).clamp(range.start, range.end);
    let span_end = (pad + span.end * FRAME_SAMPLES).clamp(range.start, range.end);
    let part_context: Vec<f32> = part[range.start.min(part.len())..span_start.min(part.len())]
        .iter()
        .chain(part[span_end.min(part.len())..range.end.min(part.len())].iter())
        .copied()
        .collect();
    // The window starts at the same frame, so its right context is the same number of frames
    // at the end of the wave. The new span sits between them.
    let left = (span.start.saturating_sub(frames.start)) * FRAME_SAMPLES;
    let right = (frames.end.saturating_sub(span.end)) * FRAME_SAMPLES;
    let right_from = window.len().saturating_sub(right);
    let window_context: Vec<f32> =
        window[..left.min(window.len())].iter().chain(window[right_from.min(window.len())..].iter()).copied().collect();
    let (part_rms, new_rms) = (rms(&part_context), rms(&window_context));
    if part_rms <= 1e-6 || new_rms <= 1e-6 {
        return 1.0;
    }
    (part_rms / new_rms).clamp(0.25, 4.0)
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

/// Splice `window` into `part` at its frame range, with a short crossfade at each join.
///
/// The window holds the samples of every frame in `frames`, so the result changes length by
/// the length change of the new span. The old samples at the two joins blend into the window
/// over [`JOIN_FADE_SAMPLES`], so a decode with another phase cannot click.
pub fn splice_window(part: &[f32], window: &[f32], frames: Range<usize>, rate: u32) -> Vec<f32> {
    let range = window_samples(frames, rate);
    let start = range.start.min(part.len());
    let end = range.end.min(part.len());
    if window.is_empty() {
        return part.to_vec();
    }
    let mut window = window.to_vec();
    let fade = JOIN_FADE_SAMPLES.min(window.len() / 2);
    for i in 0..fade {
        let t = (i + 1) as f32 / fade as f32;
        // The left join: the old sample just after the start fades into the window.
        if let Some(&old) = part.get(start + i) {
            window[i] = old * (1.0 - t) + window[i] * t;
        }
        // The right join: the last window samples fade back into the old audio.
        let j = window.len() - 1 - i;
        if let Some(&old) = end.checked_sub(1 + i).and_then(|k| part.get(k)) {
            window[j] = old * (1.0 - t) + window[j] * t;
        }
    }
    let mut out = Vec::with_capacity(part.len() - (end - start) + window.len());
    out.extend_from_slice(&part[..start]);
    out.extend_from_slice(&window);
    out.extend_from_slice(&part[end..]);
    out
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
        // The sentence-end fixture: the span of the click on "sürdü" is "tam üç gün sürdü",
        // the span the user liked, and the consonant rule gives it 20 frames.
        let words = vec![
            TimedWord { text: "tam".into(), start: 1.9, end: 2.1 },
            TimedWord { text: "üç".into(), start: 2.15, end: 2.3 },
            TimedWord { text: "gün".into(), start: 2.35, end: 2.6 },
            TimedWord { text: "sürdü".into(), start: 2.64, end: 3.0 },
        ];
        let pick = pick_span(&words, 3, 62, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (0, 3));
        assert_eq!(pick.text, "tam üç gün sürdü");
        assert_eq!(pick.new_frames, 20, "0.772 s is 19.3 frames, rounded up");
        assert!(pick.tail);
        // A middle word keeps the one-word-on-each-side rule.
        let pick = pick_span(&words, 1, 62, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (0, 2), "a middle word takes its neighbour on each side");
        assert_eq!(pick.text, "tam üç gün");
    }

    #[test]
    fn the_last_word_takes_three_words_before_it_and_the_tail() {
        let words = part9_words();
        let pick = pick_span(&words, 4, 165, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (1, 4), "three words before the last one");
        assert_eq!(pick.text, "karınca çenesiyle damara tutunur");
        assert!(pick.tail, "the last word needs the tail");
        // A part with fewer words keeps what it has.
        let short = &part9_words()[..2];
        let pick = pick_span(short, 1, 165, PAD_S).expect("a span");
        assert_eq!((pick.first, pick.last), (0, 1), "two words are the whole part");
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

    /// A long part: twenty words of 0.5 s with a 0.1 s gap, so the part runs 11.9 s.
    fn long_words() -> Vec<TimedWord> {
        (0..20)
            .map(|i| TimedWord {
                text: format!("w{i}"),
                start: 0.2 + i as f64 * 0.6,
                end: 0.7 + i as f64 * 0.6,
            })
            .collect()
    }

    #[test]
    fn the_context_window_stops_at_word_edges() {
        let words = long_words();
        // A click on w10: its span is w9..w11, frames (9.0-0.1)*25-1 .. (7.0? no: w11 ends 7.3)
        // The words run to 11.9 s, so the take has 297 frames.
        let frames = take_frames((11.9 + 0.2) as usize * 24_000);
        let span = span_frames(words[9].start, words[11].end, PAD_S, frames).expect("a span");
        let window = context_window(&words, span.clone(), frames, PAD_S, CONTEXT_S);
        assert!(window.start <= span.start && window.end >= span.end, "the window covers the span");
        // The span starts at 5.54 s. 3.5 s before is 2.04 s, and w3 starts at 2.0 s: the
        // window starts at w3 and not in the middle of it.
        let start_s = window.start as f64 / FRAME_RATE + PAD_S;
        assert!((start_s - (words[3].start - 0.02)).abs() < 0.05, "the window starts at w3: {start_s}");
        let end_s = window.end as f64 / FRAME_RATE + PAD_S;
        assert!((end_s - (words[16].end + 0.04)).abs() < 0.06, "the window ends at w16: {end_s}");
        // The window is much shorter than the part.
        assert!(window.end - window.start < frames * 3 / 4, "{window:?} of {frames}");
        // A zero context keeps the whole part.
        assert_eq!(context_window(&words, span, frames, PAD_S, 0.0), 0..frames);
    }

    #[test]
    fn a_short_part_keeps_its_word_context() {
        let words = part9_words();
        let frames = 165;
        let window = context_window(&words, 95..108, frames, PAD_S, CONTEXT_S);
        // The words run from 0.18 s to 5.04 s; the silence after them is not context.
        assert_eq!(window.start, 1, "the window starts at the first word");
        assert_eq!(window.end, 124, "the window ends at the last word");
        assert!(window.start <= 95 && window.end >= 108, "the window covers the span");
    }

    #[test]
    fn a_window_never_starts_inside_the_span() {
        let words = long_words();
        let frames = 300;
        // A span that begins where the left limit falls inside the previous word: the word
        // that holds the limit is not a context word here, so the window starts at the span.
        let span = 150..160;
        let window = context_window(&words, span.clone(), frames, PAD_S, 0.4);
        assert!(window.start <= span.start, "{window:?}");
        assert!(window.end >= span.end, "{window:?}");
        assert!(window.start < span.end && window.end > span.start);
    }

    #[test]
    fn a_token_window_keeps_the_other_frames() {
        let tokens = Tokens { codebooks: 2, len: 10, ids: (0..20).collect() };
        let cut = slice_tokens(&tokens, 3..7).expect("a window");
        assert_eq!(cut.len, 4);
        assert_eq!(cut.ids, vec![3, 4, 5, 6, 13, 14, 15, 16]);
        assert!(slice_tokens(&tokens, 8..11).is_err(), "a window past the end");
    }

    #[test]
    fn a_generated_window_replaces_its_frames() {
        let tokens = Tokens { codebooks: 2, len: 10, ids: (0..20).collect() };
        // The window 3..7 comes back one frame shorter: 6 new frames? Use 5 frames.
        let generated = Tokens { codebooks: 2, len: 5, ids: vec![30, 31, 32, 33, 34, 40, 41, 42, 43, 44] };
        let out = replace_window(&tokens, 3..7, &generated).expect("a new row");
        assert_eq!(out.len, 10 - 4 + 5);
        assert_eq!(&out.ids[..3], &[0, 1, 2]);
        assert_eq!(&out.ids[3..8], &[30, 31, 32, 33, 34]);
        assert_eq!(&out.ids[8..11], &[7, 8, 9]);
        assert_eq!(&out.ids[out.len..out.len + 3], &[10, 11, 12]);
        assert_eq!(&out.ids[out.len + 3..out.len + 8], &[40, 41, 42, 43, 44]);
        assert_eq!(&out.ids[out.len + 8..], &[17, 18, 19]);
    }

    #[test]
    fn a_splice_has_no_jump_at_the_joins() {
        // A part of 0.1 s pad and 2 s of a 440 Hz tone. The window is the same tone at the
        // same phase, so a perfect splice is the original signal.
        let rate = 24_000u32;
        let pad = (PAD_S * f64::from(rate)) as usize;
        let frames = 50;
        let mut part = vec![0.0f32; pad];
        for i in 0..frames * FRAME_SAMPLES {
            part.push(0.3 * (i as f32 * 440.0 * std::f32::consts::TAU / rate as f32).sin());
        }
        part.extend(std::iter::repeat_n(0.0f32, pad));
        let window_frames = 10..40;
        let range = window_samples(window_frames.clone(), rate);
        let window: Vec<f32> = part[range.clone()].to_vec();
        let out = splice_window(&part, &window, window_frames.clone(), rate);
        assert_eq!(out.len(), part.len(), "a splice does not change the length");
        let mut worst = 0.0f32;
        for i in 1..out.len() {
            worst = worst.max((out[i] - out[i - 1]).abs());
        }
        let natural = 0.3 * 440.0 * std::f32::consts::TAU / rate as f32;
        assert!(worst < natural * 1.5 + 1e-4, "the biggest sample step is {worst}, the tone's is {natural}");
        for i in range {
            assert!((out[i] - part[i]).abs() < 1e-6, "the window sits at sample {i}");
        }
        // The level match is 1 for the same signal.
        assert!((level_gain(&part, &window, window_frames.clone(), 15..35, rate) - 1.0).abs() < 1e-5);
    }

    #[test]
    fn a_window_with_a_different_phase_crossfades_instead_of_clicking() {
        let rate = 24_000u32;
        let pad = (PAD_S * f64::from(rate)) as usize;
        let frames = 50;
        let tone = |offset: usize, i: usize| 0.3 * (((i + offset) as f32) * 440.0 * std::f32::consts::TAU / rate as f32).sin();
        let mut part = vec![0.0f32; pad];
        part.extend((0..frames * FRAME_SAMPLES).map(|i| tone(0, i)));
        part.extend(std::iter::repeat_n(0.0f32, pad));
        let window_frames = 10..40;
        let range = window_samples(window_frames.clone(), rate);
        // The decode starts at another phase, as a real decode does. The crossfade must keep
        // the seam quiet even then.
        let window: Vec<f32> = range.clone().map(|i| tone(range.start * 3, i - range.start)).collect();
        let out = splice_window(&part, &window, window_frames, rate);
        let natural = 0.3 * 440.0 * std::f32::consts::TAU / rate as f32;
        for seam in [range.start, range.end - 1] {
            let around: f32 = (seam.saturating_sub(20)..(seam + 20).min(out.len()))
                .map(|i| (out[i] - out[i + 1]).abs())
                .fold(0.0, f32::max);
            assert!(around < natural * 3.0, "the seam at {seam} jumps {around} against {natural}");
        }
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
