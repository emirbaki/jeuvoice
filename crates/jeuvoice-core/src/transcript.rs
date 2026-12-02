//! Transcript model: words with times, edited by the user, saved to JSON.
use serde::{Deserialize, Serialize};

use crate::turkish::{syllable_count, tr_lower};

/// The seconds per syllable above which a take sounds stretched. The value comes from the
/// part 9 fixture with the Hugging Face Whisper: the good takes were 0.087 to 0.107 and the
/// stretched ones 0.113 and up. The app's own Whisper word spans are about half as long, so
/// the warning is a first guide, not a fixed boundary (see the 2026-12-02 result).
pub const STRETCH_WARN: f64 = 0.110;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub prob: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Transcript {
    pub language: String,
    pub words: Vec<Word>,
}

impl Transcript {
    /// All word texts joined with one space.
    pub fn text(&self) -> String {
        self.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ")
    }

    /// Replace the text of word `i`; the times stay. Out-of-range `i` does nothing.
    pub fn set_word(&mut self, i: usize, text: &str) {
        if let Some(w) = self.words.get_mut(i) {
            w.text = text.to_string();
        }
    }
}

/// `text` as it is compared: lowercase, letters and digits only.
fn clean_word(text: &str) -> String {
    tr_lower(text).chars().filter(|c| c.is_alphanumeric()).collect()
}

/// Seconds per syllable of `word` in `words`, or `None` when the word is not there.
///
/// The compare reads the cleaned text (lowercase, no punctuation) on both sides, so a
/// heard `Damara,` matches the script word `damara`. The syllable count comes from the
/// script word. A word with no time gives `None`.
pub fn word_stretch(words: &[Word], word: &str) -> Option<f64> {
    let key = clean_word(word);
    let syllables = syllable_count(word);
    if key.is_empty() || syllables == 0 {
        return None;
    }
    let heard = words.iter().find(|w| clean_word(&w.text) == key)?;
    let seconds = heard.end - heard.start;
    (seconds > 0.0).then(|| seconds / syllables as f64)
}
