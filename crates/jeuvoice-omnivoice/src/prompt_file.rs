//! The clone prompt file: the RVQ ids of a reference clip, its text and its RMS.
//!
//! The engine reads this file with numpy when a preset carries a precomputed prompt, so the
//! audio tokenizer does not run in Python. The layout is little-endian:
//!
//! ```text
//! magic "JVPR" | version u32 | codes u32 | frames u32 | rms f32 | text_len u32 | text | ids
//! ```
//!
//! `ids` holds `codes * frames` i32 values in codebook-major order, the same order the engine's
//! `audio_codes` uses.

use std::path::Path;

/// The number of RVQ codebooks. One id per codebook per frame.
pub const CODES: usize = 8;
const MAGIC: &[u8; 4] = b"JVPR";
const VERSION: u32 = 1;

/// A voice clone prompt, ready to hand to the engine or to write to disk.
#[derive(Clone, Debug, PartialEq)]
pub struct ClonePrompt {
    /// RVQ ids, codebook-major `[CODES, frames]`.
    pub ids: Vec<i32>,
    /// The RMS of the 24 kHz reference before the engine's scale to 0.1.
    pub rms: f32,
    /// The text the reference clip speaks.
    pub text: String,
}

impl ClonePrompt {
    /// A prompt from the ids and the reference text. The ids must hold whole frames.
    pub fn new(ids: Vec<i32>, rms: f32, text: String) -> Result<Self, String> {
        if ids.is_empty() || !ids.len().is_multiple_of(CODES) {
            return Err(format!("the prompt needs a whole number of {CODES} id frames, got {}", ids.len()));
        }
        if !rms.is_finite() {
            return Err("the prompt RMS is not a finite number".into());
        }
        Ok(Self { ids, rms, text })
    }

    /// The number of frames, one id per codebook per frame.
    pub fn frames(&self) -> usize {
        self.ids.len() / CODES
    }

    /// The file bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let text = self.text.as_bytes();
        let mut out = Vec::with_capacity(28 + text.len() + self.ids.len() * 4);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&(CODES as u32).to_le_bytes());
        out.extend_from_slice(&(self.frames() as u32).to_le_bytes());
        out.extend_from_slice(&self.rms.to_le_bytes());
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out.extend_from_slice(text);
        for id in &self.ids {
            out.extend_from_slice(&id.to_le_bytes());
        }
        out
    }

    /// Parse the file bytes. The message says what is wrong in words.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < 28 {
            return Err("the prompt file is too short".into());
        }
        if &bytes[..4] != MAGIC {
            return Err("this is not a JeuVoice prompt file".into());
        }
        let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        let version = word(4);
        if version != VERSION {
            return Err(format!("the prompt file has version {version}; this build reads version {VERSION}"));
        }
        let codes = word(8) as usize;
        let frames = word(12) as usize;
        let rms = f32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let text_len = word(20) as usize;
        if codes != CODES {
            return Err(format!("the prompt file has {codes} codebooks; this build needs {CODES}"));
        }
        let start = 24 + text_len;
        let need = start + codes * frames * 4;
        if bytes.len() < need {
            return Err(format!("the prompt file is too short: {need} bytes at least, got {}", bytes.len()));
        }
        let text = String::from_utf8(bytes[24..start].to_vec()).map_err(|_| "the prompt text is not UTF-8".to_string())?;
        let ids = bytes[start..need].as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        ClonePrompt::new(ids, rms, text)
    }

    /// Write the prompt to `path`.
    pub fn write(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, self.to_bytes())
    }

    /// Read a prompt from `path`. The message says what is wrong in words.
    pub fn read(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        ClonePrompt::from_bytes(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn prompt() -> ClonePrompt {
        let ids: Vec<i32> = (0..CODES * 3).map(|i| (i * 7 % 1024) as i32).collect();
        ClonePrompt::new(ids, 0.125, "merhaba dünya".into()).unwrap()
    }

    #[test]
    fn a_prompt_survives_the_round_trip() {
        let p = prompt();
        let back = ClonePrompt::from_bytes(&p.to_bytes()).unwrap();
        assert_eq!(back, p);
        assert_eq!(back.frames(), 3);
    }

    #[test]
    fn a_short_file_is_refused() {
        assert!(ClonePrompt::from_bytes(b"JVPR").unwrap_err().contains("too short"));
    }

    #[test]
    fn another_file_is_refused() {
        let mut bytes = prompt().to_bytes();
        bytes[0] = b'X';
        assert!(ClonePrompt::from_bytes(&bytes).unwrap_err().contains("not a JeuVoice"));
    }

    #[test]
    fn a_truncated_file_is_refused() {
        let bytes = prompt().to_bytes();
        let err = ClonePrompt::from_bytes(&bytes[..bytes.len() - 4]).unwrap_err();
        assert!(err.contains("short"), "{err}");
    }

    #[test]
    fn a_partial_frame_is_refused() {
        assert!(ClonePrompt::new(vec![1, 2, 3], 0.1, String::new()).is_err());
        assert!(ClonePrompt::new(Vec::new(), 0.1, String::new()).is_err());
    }

    #[test]
    fn a_negative_id_survives() {
        let mut p = prompt();
        p.ids[0] = -5;
        assert_eq!(ClonePrompt::from_bytes(&p.to_bytes()).unwrap().ids[0], -5);
    }
}
