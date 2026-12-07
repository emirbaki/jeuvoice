//! The parts of one take: their audio span, their tokens and the pause after each.
//!
//! A take is a join of the engine's parts. The render deletes its `.parts` folder, so the app
//! keeps what a word fix needs next to the take WAV, in a folder of the same name:
//!
//! ```text
//! audio/p00_t3.wav                  the joined take
//! audio/p00_t3.parts/parts.json     one row per part: text, language, offset, samples, pause
//! audio/p00_t3.parts/part_7.tokens  the audio tokens of part 7
//! ```
//!
//! An inpaint then renders one part again from its own tokens, and the take is rebuilt with the
//! other parts as they were (handoff 2026-12-04, follow-up J1b).

use std::path::{Path, PathBuf};

use jeuvoice_core::transcript::Word;
use serde::{Deserialize, Serialize};

/// The manifest format this build writes and reads.
pub const VERSION: u32 = 1;
/// The manifest file inside a part folder.
pub const MANIFEST: &str = "parts.json";
/// The extension of a part folder: `p00_t3.wav` gives `p00_t3.parts`.
pub const FOLDER_EXT: &str = "parts";

/// One part of a take.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PartSpan {
    /// The engine's part index in the script.
    pub index: usize,
    pub text: String,
    pub language: String,
    /// The first sample of the part in the take WAV.
    pub offset: usize,
    /// The samples of the part.
    pub samples: usize,
    /// The silence after the part, in seconds. The last part has 0.
    pub pause_after: f64,
    /// The token file inside the part folder. `None` for a chunked long part, which has no
    /// single token row.
    pub tokens: Option<String>,
}

/// The parts of one take, as `parts.json` keeps them.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakeParts {
    pub version: u32,
    pub rate: u32,
    pub parts: Vec<PartSpan>,
}

/// One part as the app hands it to [`save_take`].
pub struct NewPart<'a> {
    pub index: usize,
    pub text: String,
    pub language: String,
    /// The part audio.
    pub samples: &'a [f32],
    /// The token file the engine wrote for this part, when it kept one.
    pub tokens: Option<PathBuf>,
}

/// The parts folder of `take`: `p00_t3.wav` gives `p00_t3.parts`.
pub fn folder(take: &Path) -> PathBuf {
    let stem = take.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    take.with_file_name(format!("{stem}.{FOLDER_EXT}"))
}

/// The token file of `part`, when the folder holds one.
pub fn tokens_path(take: &Path, part: &PartSpan) -> Option<PathBuf> {
    part.tokens.as_ref().map(|name| folder(take).join(name))
}

/// Read the parts of `take`. `None` when the take has no manifest, or when the manifest does not
/// read: an old take then falls back to encoding its WAV.
pub fn load(take: &Path) -> Option<TakeParts> {
    let bytes = std::fs::read(folder(take).join(MANIFEST)).ok()?;
    let parts: TakeParts = serde_json::from_slice(&bytes).ok()?;
    (parts.version == VERSION && parts.rate > 0 && !parts.parts.is_empty()).then_some(parts)
}

impl TakeParts {
    /// Write the manifest into the part folder.
    pub fn save(&self, take: &Path) -> std::io::Result<()> {
        let dir = folder(take);
        std::fs::create_dir_all(&dir)?;
        let bytes = serde_json::to_vec_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(dir.join(MANIFEST), bytes)
    }

    /// The samples of the joined take: every part and every pause after it.
    pub fn total_samples(&self) -> usize {
        self.parts.last().map(|p| p.offset + p.samples).unwrap_or(0)
    }

    /// The part that holds `seconds` of the take. A time in a pause goes to the next part.
    pub fn part_at(&self, seconds: f64) -> Option<usize> {
        let sample = (seconds.max(0.0) * f64::from(self.rate)) as usize;
        self.parts.iter().position(|p| sample < p.offset + p.samples).or_else(|| self.parts.len().checked_sub(1))
    }

    /// The start and the end of part `i` in take seconds.
    pub fn span_seconds(&self, i: usize) -> Option<(f64, f64)> {
        let part = self.parts.get(i)?;
        let rate = f64::from(self.rate);
        Some((part.offset as f64 / rate, (part.offset + part.samples) as f64 / rate))
    }

    /// The take with part `i` replaced by a part of `samples`, and the offsets after it moved.
    /// The new token file name is `tokens`, or `None` when the new part kept none.
    pub fn replace_part(&self, i: usize, samples: usize, tokens: Option<String>) -> Option<TakeParts> {
        let mut out = self.clone();
        let rate = out.rate;
        let part = out.parts.get_mut(i)?;
        part.samples = samples;
        part.tokens = tokens;
        // The parts from `i` on move; the parts before it keep their place.
        let mut offset = self.parts.get(i)?.offset;
        for part in out.parts.iter_mut().skip(i) {
            part.offset = offset;
            offset += part.samples + jeuvoice_core::audio::gap_samples(part.pause_after, rate);
        }
        Some(out)
    }
}

/// Write the part folder of `take` from the parts of one render, and answer its manifest.
///
/// The offsets count the pauses the render put between the parts, so a rebuild with
/// [`jeuvoice_omnivoice::service::join_parts`] gives the same wave length.
pub fn save_take(take: &Path, parts: &[NewPart<'_>], pause: f64, rate: u32) -> std::io::Result<TakeParts> {
    let dir = folder(take);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir)?;
    let mut spans = Vec::with_capacity(parts.len());
    let mut offset = 0usize;
    for (i, part) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        let pause_after = if last { 0.0 } else { pause.max(0.0) };
        let tokens = match &part.tokens {
            Some(src) => {
                let name = format!("part_{}.tokens", part.index);
                std::fs::copy(src, dir.join(&name))?;
                Some(name)
            }
            None => None,
        };
        spans.push(PartSpan {
            index: part.index,
            text: part.text.clone(),
            language: part.language.clone(),
            offset,
            samples: part.samples.len(),
            pause_after,
            tokens,
        });
        offset += part.samples.len() + jeuvoice_core::audio::gap_samples(pause_after, rate);
    }
    let manifest = TakeParts { version: VERSION, rate, parts: spans };
    manifest.save(take)?;
    Ok(manifest)
}

/// The words of a take after one part was rendered again.
///
/// The words before the part stay. The words after it move by the length change `delta`. The
/// words inside the part come from its new audio, already moved by the caller. A word that
/// straddles the part boundary is dropped: it has no clean time on either side.
pub fn merge_words(old: &[Word], part_start: f64, part_end: f64, delta: f64, new: &[Word]) -> Vec<Word> {
    let eps = 1e-6;
    let mut out = Vec::with_capacity(old.len() + new.len());
    out.extend(old.iter().filter(|w| w.end <= part_start + eps).cloned());
    out.extend(new.iter().cloned());
    out.extend(old.iter().filter(|w| w.start >= part_end - eps).map(|w| Word { start: w.start + delta, end: w.end + delta, ..w.clone() }));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(seconds: f64) -> Vec<f32> {
        vec![0.25f32; (seconds * 24_000.0).round() as usize]
    }

    fn word(text: &str, start: f64, end: f64) -> Word {
        Word { text: text.into(), start, end, prob: 1.0 }
    }

    fn token_file(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        let tokens = jeuvoice_omnivoice::decode::Tokens { codebooks: 8, len: 12, ids: vec![5; 96] };
        jeuvoice_omnivoice::token_file::write(&path, &tokens).unwrap();
        path
    }

    #[test]
    fn a_take_saves_its_parts_next_to_the_wav() {
        let dir = tempfile::tempdir().unwrap();
        let take = dir.path().join("p00_t3.wav");
        let src = token_file(dir.path(), "engine_part_7.tokens");
        let a = wave(1.0);
        let b = wave(0.5);
        let parts = [
            NewPart { index: 7, text: "birinci.".into(), language: "tr".into(), samples: &a, tokens: Some(src.clone()) },
            NewPart { index: 8, text: "ikinci.".into(), language: "tr".into(), samples: &b, tokens: None },
        ];
        let saved = save_take(&take, &parts, 0.1, 24_000).unwrap();
        assert_eq!(folder(&take), dir.path().join("p00_t3.parts"));
        assert_eq!(saved.parts.len(), 2);
        assert_eq!(saved.parts[0].offset, 0);
        assert_eq!(saved.parts[0].samples, 24_000);
        assert_eq!(saved.parts[0].pause_after, 0.1);
        assert_eq!(saved.parts[0].tokens.as_deref(), Some("part_7.tokens"));
        assert_eq!(saved.parts[1].offset, 24_000 + 2_400, "the pause counts in the offset");
        assert_eq!(saved.parts[1].pause_after, 0.0, "nothing follows the last part");
        assert!(tokens_path(&take, &saved.parts[0]).unwrap().is_file(), "the token file is copied");
        assert!(tokens_path(&take, &saved.parts[1]).is_none(), "a part without tokens keeps none");
        assert_eq!(load(&take).unwrap(), saved, "the manifest reads back");
        assert_eq!(saved.total_samples(), 24_000 + 2_400 + 12_000, "the joined length");
    }

    #[test]
    fn a_take_without_a_manifest_loads_as_none() {
        let dir = tempfile::tempdir().unwrap();
        let take = dir.path().join("p01_t1.wav");
        assert_eq!(load(&take), None, "an old take has no part folder");
        // A broken manifest is no manifest: the caller falls back to the take WAV.
        std::fs::create_dir_all(folder(&take)).unwrap();
        std::fs::write(folder(&take).join(MANIFEST), b"{not json").unwrap();
        assert_eq!(load(&take), None);
    }

    #[test]
    fn the_part_that_holds_a_word_is_picked() {
        let parts = TakeParts {
            version: VERSION,
            rate: 24_000,
            parts: vec![
                PartSpan {
                    index: 1,
                    text: "bir".into(),
                    language: "tr".into(),
                    offset: 0,
                    samples: 24_000,
                    pause_after: 0.1,
                    tokens: None,
                },
                PartSpan {
                    index: 2,
                    text: "iki".into(),
                    language: "tr".into(),
                    offset: 26_400,
                    samples: 48_000,
                    pause_after: 0.0,
                    tokens: None,
                },
            ],
        };
        assert_eq!(parts.part_at(0.0), Some(0));
        assert_eq!(parts.part_at(0.9), Some(0), "the last sample of part 1");
        assert_eq!(parts.part_at(1.05), Some(1), "a word in the pause goes to the next part");
        assert_eq!(parts.part_at(2.0), Some(1));
        assert_eq!(parts.part_at(99.0), Some(1), "past the end is the last part");
        assert_eq!(parts.part_at(-1.0), Some(0));
        assert_eq!(parts.span_seconds(1), Some((1.1, 3.1)));
        assert_eq!(parts.total_samples(), 74_400);
    }

    #[test]
    fn the_rebuilt_take_has_the_old_length_plus_the_change() {
        use jeuvoice_omnivoice::join::join_parts;

        let dir = tempfile::tempdir().unwrap();
        let take = dir.path().join("p00_t9.wav");
        let (a, b, c) = (wave(1.0), wave(2.0), wave(0.5));
        let parts = [
            NewPart { index: 1, text: "bir".into(), language: "tr".into(), samples: &a, tokens: None },
            NewPart { index: 2, text: "iki".into(), language: "tr".into(), samples: &b, tokens: None },
            NewPart { index: 3, text: "üç".into(), language: "tr".into(), samples: &c, tokens: None },
        ];
        let pause = 0.1;
        let saved = save_take(&take, &parts, pause, 24_000).unwrap();
        let old = join_parts(&[(0, a.clone()), (0, b.clone()), (0, c.clone())], pause as f32, pause as f32, 24_000);
        assert_eq!(saved.total_samples(), old.len(), "the manifest counts the joined length");

        // Part 2 renders again 0.48 s longer.
        let longer = wave(2.48);
        let rebuilt = join_parts(&[(0, a.clone()), (0, longer.clone()), (0, c.clone())], pause as f32, pause as f32, 24_000);
        let delta = longer.len() - b.len();
        assert_eq!(rebuilt.len(), old.len() + delta);
        let moved = saved.replace_part(1, longer.len(), Some("part_2.tokens".into())).unwrap();
        assert_eq!(moved.total_samples(), rebuilt.len(), "the manifest follows the change");
        assert_eq!(moved.parts[1].offset, saved.parts[1].offset, "the part before keeps its place");
        assert_eq!(moved.parts[2].offset, saved.parts[2].offset + delta, "the part after moves");
        assert_eq!(moved.parts[1].tokens.as_deref(), Some("part_2.tokens"));
    }

    #[test]
    fn a_pause_over_five_seconds_keeps_join_and_manifest_equal() {
        use jeuvoice_omnivoice::join::join_parts;

        let dir = tempfile::tempdir().unwrap();
        let take = dir.path().join("p00_t9.wav");
        let (a, b) = (wave(0.5), wave(0.5));
        let parts = [
            NewPart { index: 1, text: "bir".into(), language: "tr".into(), samples: &a, tokens: None },
            NewPart { index: 2, text: "iki".into(), language: "tr".into(), samples: &b, tokens: None },
        ];
        // The Advanced field accepts any positive pause: 60 s is capped at 5 s in both places.
        let pause = 60.0;
        let saved = save_take(&take, &parts, pause, 24_000).unwrap();
        let joined = join_parts(&[(0, a.clone()), (0, b.clone())], pause as f32, pause as f32, 24_000);
        assert_eq!(saved.total_samples(), joined.len(), "the manifest offsets follow the joined wave");
        assert_eq!(saved.parts[1].offset, a.len() + 24_000 * 5);
    }

    #[test]
    fn the_words_after_the_new_part_move() {
        let old = [word("bir", 0.0, 0.3), word("iki", 0.4, 0.7), word("üç", 1.2, 1.5)];
        // Part 2 (0.3..1.0 s) renders again and its words come back 0.2 s shorter.
        let new = [word("yeni", 0.05, 0.4)];
        let words = merge_words(&old, 0.3, 1.0, -0.2, &new);
        assert_eq!(words.len(), 3);
        assert_eq!(words[0].text, "bir", "the word before the part stays");
        assert_eq!(words[1].text, "yeni");
        assert_eq!(words[2].text, "üç");
        assert!((words[2].start - 1.0).abs() < 1e-9, "the word after moves by -0.2 s");
        // A word that straddles the boundary is dropped, the new part's words stay.
        let straddle = [word("bir", 0.0, 0.3), word("orta", 0.2, 0.5)];
        let words = merge_words(&straddle, 0.3, 1.0, 0.1, &new);
        assert_eq!(words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>(), vec!["bir", "yeni"]);
    }
}
