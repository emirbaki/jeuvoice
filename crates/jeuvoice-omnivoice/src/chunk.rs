//! The engine's long-text chunking rule (plan P8, work package WP-6).
//!
//! A part whose estimated audio passes 30 s is not rendered in one call. The engine
//! (`omnivoice/models/omnivoice.py`, `_generate_chunked`) splits the text into pieces of about
//! 15 s at the punctuation, renders every piece with the same voice prompt, and joins the
//! decoded pieces with a fade and a short pause. This module holds the text rule and the join.
//! It has no model code, so the plain tests run anywhere.
//!
//! The numbers and the algorithm are the engine's: `audio_chunk_duration` 15.0,
//! `audio_chunk_threshold` 30.0, the frame rate 25, `chunk_text_punctuation` with
//! `min_chunk_len` 3, and `cross_fade_chunks` with `silence_duration` 0.3.

/// The frame rate of the audio tokens: 25 frames per second.
pub const FRAME_RATE: f64 = 25.0;

/// The length of one chunk, in seconds: `audio_chunk_duration`.
pub const CHUNK_DURATION_S: f64 = 15.0;

/// The threshold over which a part is chunked, in seconds: `audio_chunk_threshold`.
pub const CHUNK_THRESHOLD_S: f64 = 30.0;

/// The shortest chunk that the engine keeps apart, in characters.
pub const MIN_CHUNK_LEN: usize = 3;

/// The total silence that the join puts between two chunks, in seconds.
pub const JOIN_GAP_S: f32 = 0.3;

/// The punctuation that ends a sentence, as `SPLIT_PUNCTUATION` (`utils/text.py:35`).
const SPLIT: [char; 12] = ['.', ',', ';', ':', '!', '?', '。', '，', '；', '：', '！', '？'];

/// The closing marks that stay with the sentence before them, as `CLOSING_MARKS`.
const CLOSING: [char; 12] = ['"', '\'', '>', ']', '‘', '’', '“', '”', '》', '」', '】', '）'];

/// The words after which a `.` does not end a sentence, as `ABBREVIATIONS` (`utils/text.py:68`).
///
/// The engine compares the last word with this list without a change of case. The app cleans a
/// part to lowercase first, so only the lowercase entries can match in practice.
const ABBREVIATIONS: [&str; 53] = [
    "Apr.", "Aug.", "Ave.", "Blvd.", "Capt.", "Cmdr.", "Co.", "Col.", "Corp.", "Cpl.", "Dec.",
    "Dept.", "Dr.", "Est.", "Etc.", "Feb.", "Fr.", "Ft.", "Gen.", "Gov.", "Hon.", "Inc.", "Jan.",
    "Jr.", "Lt.", "Ltd.", "Maj.", "Mar.", "Mr.", "Mrs.", "Ms.", "Mt.", "No.", "Nov.", "Oct.",
    "Pres.", "Prof.", "Rd.", "Rep.", "Rev.", "Sen.", "Sep.", "Sept.", "Sgt.", "Sr.", "St.", "Vs.",
    "approx.", "def.", "e.g.", "fig.", "i.e.", "vs.",
];

/// The frame count of the threshold: `int(audio_chunk_threshold · frame_rate)`.
pub fn threshold_frames() -> usize {
    (CHUNK_THRESHOLD_S * FRAME_RATE) as usize
}

/// True when a part of `frames` frames is long enough for the chunked path.
pub fn needs_chunking(frames: usize) -> bool {
    frames > threshold_frames()
}

/// The number of characters of one chunk, as `_generate_chunked` computes it:
/// `int(audio_chunk_duration · frame_rate / (frames / chars))`.
pub fn text_chunk_len(chars: usize, frames: usize) -> usize {
    // The engine divides by zero on an empty text. Such a text has no chunk, so one character
    // keeps the rule total and gives one chunk.
    if chars == 0 || frames == 0 {
        return 1;
    }
    let avg_tokens_per_char = frames as f64 / chars as f64;
    (CHUNK_DURATION_S * FRAME_RATE / avg_tokens_per_char) as usize
}

fn is_split(c: char) -> bool {
    SPLIT.contains(&c)
}

fn is_closing(c: char) -> bool {
    CLOSING.contains(&c)
}

/// The sentences of `text`, as step 1 of `chunk_text_punctuation`.
fn sentences(text: &str) -> Vec<String> {
    let mut done: Vec<String> = Vec::new();
    let mut current = String::new();
    for c in text.chars() {
        // A mark that opens a piece belongs to the sentence before it.
        if current.is_empty() && !done.is_empty() && (is_split(c) || is_closing(c)) {
            if let Some(last) = done.last_mut() {
                last.push(c);
            }
            continue;
        }
        current.push(c);
        if !is_split(c) {
            continue;
        }
        let abbreviation = c == '.'
            && current
                .trim()
                .split_whitespace()
                .next_back()
                .is_some_and(|word| ABBREVIATIONS.contains(&word));
        if !abbreviation {
            done.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        done.push(current);
    }
    done
}

/// Split `text` into chunks of at most `chunk_len` characters, at the punctuation.
///
/// This is `chunk_text_punctuation` with `min_chunk_len` 3: the sentence pass, the greedy merge,
/// the merge of a piece under 3 characters, and the strip.
pub fn split_text(text: &str, chunk_len: usize) -> Vec<String> {
    let mut merged: Vec<String> = Vec::new();
    let mut current = String::new();
    for sentence in sentences(text) {
        if current.chars().count() + sentence.chars().count() <= chunk_len {
            current.push_str(&sentence);
        } else {
            if !current.is_empty() {
                merged.push(std::mem::take(&mut current));
            }
            current.push_str(&sentence);
        }
    }
    if !current.is_empty() {
        merged.push(current);
    }

    // A piece under `MIN_CHUNK_LEN` joins the one before it. The first piece has no piece before
    // it, so it joins the second one.
    let first_short = merged.first().is_some_and(|chunk| chunk.chars().count() < MIN_CHUNK_LEN);
    let mut kept: Vec<String> = Vec::new();
    for (index, chunk) in merged.into_iter().enumerate() {
        if index == 1 && first_short {
            if let Some(last) = kept.last_mut() {
                last.push_str(&chunk);
            }
        } else if chunk.chars().count() >= MIN_CHUNK_LEN {
            kept.push(chunk);
        } else if kept.is_empty() {
            kept.push(chunk);
        } else if let Some(last) = kept.last_mut() {
            last.push_str(&chunk);
        }
    }

    kept.into_iter()
        .map(|chunk| chunk.trim().to_string())
        .filter(|chunk| !chunk.is_empty())
        .collect()
}

/// The chunks of one part, or `None` when the part takes the single-call path.
///
/// A part under the threshold has no chunks. A part over it that holds one sentence with no
/// punctuation gives one chunk, which is the same audio as one call: the engine renders it as a
/// list of one, and this service keeps the plain path for it.
pub fn split_part(text: &str, frames: usize) -> Option<Vec<String>> {
    if !needs_chunking(frames) {
        return None;
    }
    let chunks = split_text(text, text_chunk_len(text.chars().count(), frames));
    if chunks.len() < 2 {
        None
    } else {
        Some(chunks)
    }
}

/// `linspace(start, stop, n)` in f32, as numpy gives it for the engine's fade weights.
fn linspace(start: f32, stop: f32, n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![start];
    }
    let step = (stop - start) / (n - 1) as f32;
    (0..n).map(|i| start + step * i as f32).collect()
}

/// The progress of a chunked part as one bar: step `step` of `steps` in chunk `index` of `count`
/// becomes `(done, total)` over all chunks. Each chunk is one decode with its own steps, so
/// without this the bar of a long part runs from 0 to the end once for each chunk.
pub fn chunk_progress(index: usize, count: usize, step: usize, steps: usize) -> (usize, usize) {
    (index * steps + step.min(steps), count * steps)
}

/// Join decoded chunks as `cross_fade_chunks` (`utils/audio.py:301`) does with 0.3 s of gap.
///
/// The gap is 0.3 s: 0.1 s of fade out, 0.1 s of silence and 0.1 s of fade in. The chunks do not
/// overlap.
pub fn cross_fade(chunks: &[Vec<f32>], rate: u32) -> Vec<f32> {
    let Some((first, rest)) = chunks.split_first() else {
        return Vec::new();
    };
    let total_n = (JOIN_GAP_S * rate as f32) as usize;
    let fade_n = total_n / 3;
    let silence_n = fade_n;
    let mut merged = first.clone();
    for chunk in rest {
        let out_n = fade_n.min(merged.len());
        if out_n > 0 {
            let weights = linspace(1.0, 0.0, out_n);
            let start = merged.len() - out_n;
            for (sample, weight) in merged[start..].iter_mut().zip(weights) {
                *sample *= weight;
            }
        }
        merged.extend(std::iter::repeat_n(0.0, silence_n));
        let in_n = fade_n.min(chunk.len());
        if in_n > 0 {
            let weights = linspace(0.0, 1.0, in_n);
            merged.extend(chunk[..in_n].iter().zip(weights).map(|(sample, weight)| sample * weight));
        }
        merged.extend_from_slice(&chunk[in_n..]);
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_progress_of_a_chunked_part_only_goes_forward() {
        // Three chunks of 32 steps: one bar from 0 to 96, not three bars from 0 to 32.
        assert_eq!(chunk_progress(0, 3, 0, 32), (0, 96));
        assert_eq!(chunk_progress(0, 3, 32, 32), (32, 96));
        assert_eq!(chunk_progress(1, 3, 0, 32), (32, 96));
        assert_eq!(chunk_progress(2, 3, 32, 32), (96, 96));
        let mut last = 0;
        for chunk in 0..3 {
            for step in 0..=32 {
                let (done, _) = chunk_progress(chunk, 3, step, 32);
                assert!(done >= last, "the bar went back at chunk {chunk}, step {step}");
                last = done;
            }
        }
    }

    /// The long script of `tests/data/long_script.json`: 562 characters and 1005 frames.
    const LONG: &str = "kitabın kapağını açtı ve ilk sayfayı okumaya başladı. odanın sessizliğinde yalnızca sayfaların hışırtısı duyuluyordu. sabah erkenden kalkıp sahile indi. dalgaların sesi bütün şehri uyandırıyor, martılar rüzgârda süzülüyordu. yıllarca biriktirdiği notları masaya yaydı. her birinin üstünde eski bir tarih, birkaç satır ve bir isim vardı. joel sabah tünele giriyor. ellie onu bekliyor. joel ve ellie şehirden çıkmak için eski bir tünele giriyor. ikinci paragrafta hava kararıyor ve yağmur başlıyor. kısa bir süre sonra yağmur dindi ve sokaklar yeniden sessizleşti.";

    /// The three chunks that `tools/reference/chunk_reference.py` recorded on 2026-11-30 in
    /// `target\compare\voice\chunk_long.json`. Chunk 0 ends at a comma.
    const CHUNK_0: &str = "kitabın kapağını açtı ve ilk sayfayı okumaya başladı. odanın sessizliğinde yalnızca sayfaların hışırtısı duyuluyordu. sabah erkenden kalkıp sahile indi. dalgaların sesi bütün şehri uyandırıyor,";
    const CHUNK_1: &str = "martılar rüzgârda süzülüyordu. yıllarca biriktirdiği notları masaya yaydı. her birinin üstünde eski bir tarih, birkaç satır ve bir isim vardı. joel sabah tünele giriyor. ellie onu bekliyor.";
    const CHUNK_2: &str = "joel ve ellie şehirden çıkmak için eski bir tünele giriyor. ikinci paragrafta hava kararıyor ve yağmur başlıyor. kısa bir süre sonra yağmur dindi ve sokaklar yeniden sessizleşti.";

    #[test]
    fn the_threshold_is_thirty_seconds_of_frames() {
        assert_eq!(threshold_frames(), 750);
        assert!(!needs_chunking(100), "a short part takes the plain path");
        assert!(!needs_chunking(750), "the engine chunks only above the threshold");
        assert!(needs_chunking(751), "one frame over the threshold is chunked");
    }

    #[test]
    fn a_part_under_the_threshold_takes_the_plain_path() {
        // The s1 fixture: 193 frames.
        assert!(split_part("kitabın kapağını açtı ve ilk sayfayı okumaya başladı.", 193).is_none());
    }

    #[test]
    fn a_part_just_over_the_threshold_splits() {
        // 751 frames: chunk_len = int(375 · 562 / 751) = 280 characters.
        assert_eq!(text_chunk_len(562, 751), 280);
        let chunks = split_part(LONG, 751).expect("a part over the threshold has chunks");
        assert!(chunks.len() > 1, "the part is split");
        assert_eq!(chunks.join(" "), LONG, "the chunks are the whole text in order");
    }

    #[test]
    fn a_long_sentence_with_no_split_point_is_one_chunk() {
        let sentence: String = std::iter::repeat_n("kelime ", 50).collect();
        let sentence = sentence.trim().to_string();
        assert!(sentence.chars().count() > 260);
        assert_eq!(split_text(&sentence, 100), vec![sentence.clone()], "the rule never cuts inside a sentence");
        assert!(
            split_part(&sentence, 9_000).is_none(),
            "one chunk means no chunked path, even over the threshold"
        );
    }

    #[test]
    fn the_long_script_gives_the_engine_chunks() {
        assert_eq!(LONG.chars().count(), 562);
        assert_eq!(text_chunk_len(562, 1_005), 209);
        let chunks = split_part(LONG, 1_005).expect("the part has chunks");
        assert_eq!(chunks, vec![CHUNK_0.to_string(), CHUNK_1.to_string(), CHUNK_2.to_string()]);
        assert_eq!(chunks.join(" "), LONG, "the chunks keep every character");
        assert!(CHUNK_0.ends_with(','), "the rule splits at a comma, not only at a full stop");
    }

    #[test]
    fn a_lowercase_abbreviation_does_not_split() {
        // "vs." is in the engine's list, so the full stop after it stays in the sentence.
        let chunks = split_text("bu bir vs. deneme cümlesi.", 1);
        assert_eq!(chunks, vec!["bu bir vs. deneme cümlesi.".to_string()]);
    }

    #[test]
    fn a_text_with_digits_is_chunked_after_the_normalizer() {
        // The normalizer turns the digits into words before the cleaning, so the chunker and
        // the frame estimate see words only.
        let parts = crate::parts::plan_parts(
            "2024 yılında elli iki hafta vardı. her hafta bir kitap okudu. bu yıl yüz otuz kitap oldu. 5 kitap da armağan geldi. raf yetmedi.",
            &[],
            &[],
            &[],
        );
        assert_eq!(parts.len(), 1, "one paragraph is one part");
        let text = &parts[0].text;
        assert!(!text.chars().any(|c| c.is_ascii_digit()), "no digit reaches the chunker: {text}");
        let chunks = split_text(text, 60);
        assert!(chunks.len() > 1);
        assert_eq!(chunks.join(" "), *text);
        assert!(chunks.iter().all(|c| !c.chars().any(|d| d.is_ascii_digit())));
    }

    #[test]
    fn a_paragraph_boundary_is_a_part_boundary() {
        // The paragraph split runs before the chunk split, so no chunk crosses a paragraph.
        let parts = crate::parts::plan_parts("bir iki. üç dört.\n\nbeş altı. yedi sekiz.", &[], &[], &[]);
        assert_eq!(parts.len(), 2);
        for part in &parts {
            let chunks = split_text(&part.text, 4);
            assert!(chunks.len() >= 2);
            assert!(chunks.iter().all(|c| part.text.contains(c.as_str())), "every chunk stays in its part");
            assert_eq!(chunks.join(" "), part.text);
        }
    }

    #[test]
    fn a_closing_quote_stays_with_the_sentence() {
        let chunks = split_text("bir \"iki.\" üç.", 100);
        assert_eq!(chunks, vec!["bir \"iki.\" üç.".to_string()]);
    }

    #[test]
    fn a_piece_under_three_characters_joins_its_neighbour() {
        // "a." is two characters, so it joins the sentence after it as the first chunk.
        let chunks = split_text("a. uzun bir cümle.", 2);
        assert_eq!(chunks, vec!["a. uzun bir cümle.".to_string()]);
    }

    #[test]
    fn the_join_fades_the_edges_and_adds_a_tenth_of_a_second() {
        let rate = 24_000;
        let a = vec![0.5f32; 12_000];
        let b = vec![0.25f32; 12_000];
        let out = cross_fade(&[a.clone(), b.clone()], rate);
        // 0.3 s of gap: 0.1 s of fade out, 0.1 s of silence, 0.1 s of fade in.
        assert_eq!(out.len(), 12_000 + 2_400 + 12_000);
        assert_eq!(out[0], 0.5, "the body of the first chunk keeps its level");
        assert_eq!(out[12_000 - 2_401], 0.5);
        assert!(out[12_000 - 1].abs() < 1e-6, "the first chunk fades to zero");
        assert_eq!(out[12_000], 0.0, "the pause is silent");
        assert_eq!(out[12_000 + 2_399], 0.0);
        assert!(out[12_000 + 2_400].abs() < 1e-6, "the second chunk fades in from zero");
        assert_eq!(out[out.len() - 1], 0.25, "the body of the second chunk keeps its level");
        let mid = out[12_000 + 2_400 + 1_200];
        assert!((mid - 0.125).abs() < 1e-3, "halfway up the fade: {mid}");
    }

    #[test]
    fn one_chunk_and_no_chunk_join_to_themselves() {
        assert!(cross_fade(&[], 24_000).is_empty());
        let one = vec![0.1f32; 480];
        assert_eq!(cross_fade(&[one.clone()], 24_000), one);
    }

    #[test]
    fn a_chunk_shorter_than_the_fade_is_faded_whole() {
        let rate = 24_000;
        let a = vec![0.5f32; 12_000];
        let b = vec![0.25f32; 1_200]; // 0.05 s, under the 0.1 s fade
        let out = cross_fade(&[a, b], rate);
        assert_eq!(out.len(), 12_000 + 2_400 + 1_200);
        let chunk = &out[12_000 + 2_400..];
        assert!(chunk[0].abs() < 1e-6, "the short chunk starts at zero");
        assert!((chunk[600] - 0.125).abs() < 1e-3, "the whole chunk is one fade");
        assert_eq!(chunk[1_199], 0.25, "the fade reaches the chunk's level at its last sample");
    }
}
