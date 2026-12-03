//! Transcript model: words with times, edited by the user, saved to JSON.
use serde::{Deserialize, Serialize};

use crate::turkish::{syllable_count, tr_lower};

/// The seconds per syllable above which a take sounds stretched, for the app's own Whisper.
///
/// The value comes from the part 9 fixture (one word, "damara", 15 takes the user marked):
/// the good takes scored 0.037 to 0.047 and 9 of the 10 stretched takes 0.053 to 0.060.
/// The Hugging Face Whisper gives word spans about twice as long (good 0.087 to 0.107), so the
/// value is only valid for this Whisper. It is a hint, not a gate: the user listens last.
/// The user chose this value on 2026-12-02.
pub const STRETCH_WARN: f64 = 0.050;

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
