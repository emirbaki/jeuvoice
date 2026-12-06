//! The audio tokens of one rendered part: the `part_<index>.tokens` file next to the WAV.
//!
//! Inpainting starts from the tokens of the take, so every rendered part keeps them
//! (handoff 2026-12-04, section 5). The layout is little-endian:
//!
//! ```text
//! magic "JVTK" | version u32 | codebooks u32 | frames u32 | ids
//! ```
//!
//! `ids` holds `codebooks * frames` i32 values in codebook-major order, the same order
//! `Tokens::ids` uses.

use std::path::{Path, PathBuf};

use crate::decode::Tokens;

/// The magic bytes at the start of a part token file.
pub const MAGIC: &[u8; 4] = b"JVTK";
/// The format version this build writes and reads.
pub const VERSION: u32 = 1;
/// The bytes of the header: magic, version, codebooks, frames.
pub const HEADER_BYTES: usize = 16;

/// The token file of part `index` in `out_dir`.
pub fn part_path(out_dir: &Path, index: usize) -> PathBuf {
    out_dir.join(format!("part_{index}.tokens"))
}

/// The file bytes of `tokens`.
pub fn to_bytes(tokens: &Tokens) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_BYTES + tokens.ids.len() * 4);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(tokens.codebooks as u32).to_le_bytes());
    out.extend_from_slice(&(tokens.len as u32).to_le_bytes());
    for id in &tokens.ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

/// Parse the file bytes. The message says what is wrong in words.
pub fn from_bytes(bytes: &[u8]) -> Result<Tokens, String> {
    if bytes.len() < HEADER_BYTES {
        return Err(format!("the token file is short: {} bytes, but its header needs {HEADER_BYTES}", bytes.len()));
    }
    if &bytes[..4] != MAGIC {
        return Err("this is not a JeuVoice part token file: it does not start with JVTK".into());
    }
    let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
    let version = word(4);
    if version != VERSION {
        return Err(format!("the token file has version {version}; this build reads version {VERSION}"));
    }
    let codebooks = word(8) as usize;
    let frames = word(12) as usize;
    if codebooks == 0 || frames == 0 {
        return Err(format!("the token file says {codebooks} codebooks and {frames} frames; both must be above zero"));
    }
    let ids_bytes = codebooks.checked_mul(frames).and_then(|n| n.checked_mul(4));
    let Some(ids_bytes) = ids_bytes else {
        return Err(format!("the token file header is too big: {codebooks} codebooks by {frames} frames"));
    };
    let need = HEADER_BYTES + ids_bytes;
    if bytes.len() < need {
        return Err(format!("the token file is short: {need} bytes for {codebooks} codebooks by {frames} frames, got {}", bytes.len()));
    }
    if bytes.len() > need {
        return Err(format!("the token file has {} bytes, but {codebooks} codebooks by {frames} frames need {need}", bytes.len()));
    }
    let ids = bytes[HEADER_BYTES..need].as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok(Tokens { codebooks, len: frames, ids })
}

/// Write the tokens to `path`.
pub fn write(path: &Path, tokens: &Tokens) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(path, to_bytes(tokens))
}

/// Read the tokens from `path`. The message says what is wrong in words.
pub fn read(path: &Path) -> Result<Tokens, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens() -> Tokens {
        Tokens { codebooks: 8, len: 3, ids: (0..24).map(|i| i * 11 % 1024).collect() }
    }

    #[test]
    fn the_tokens_survive_the_round_trip() {
        let t = tokens();
        assert_eq!(from_bytes(&to_bytes(&t)).unwrap(), t);
    }

    #[test]
    fn the_file_holds_the_header_then_the_ids() {
        let bytes = to_bytes(&tokens());
        assert_eq!(&bytes[..4], MAGIC);
        let word = |at: usize| u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]]);
        assert_eq!(word(4), VERSION);
        assert_eq!(word(8), 8, "the codebooks");
        assert_eq!(word(12), 3, "the frames");
        assert_eq!(bytes.len(), HEADER_BYTES + 24 * 4);
        assert_eq!(i32::from_le_bytes(bytes[16..20].try_into().unwrap()), tokens().ids[0]);
    }

    #[test]
    fn a_negative_id_survives() {
        let mut t = tokens();
        t.ids[5] = -7;
        assert_eq!(from_bytes(&to_bytes(&t)).unwrap().ids[5], -7);
    }

    #[test]
    fn a_bad_magic_is_refused() {
        let mut bytes = to_bytes(&tokens());
        bytes[0] = b'X';
        let err = from_bytes(&bytes).unwrap_err();
        assert!(err.contains("JVTK"), "{err}");
    }

    #[test]
    fn a_short_header_is_refused() {
        let err = from_bytes(b"JVTK\x01\x00\x00\x00").unwrap_err();
        assert!(err.contains("short"), "{err}");
    }

    #[test]
    fn a_short_payload_is_refused() {
        let mut bytes = to_bytes(&tokens());
        bytes.truncate(bytes.len() - 4);
        let err = from_bytes(&bytes).unwrap_err();
        assert!(err.contains("short"), "{err}");
    }

    #[test]
    fn a_file_with_no_frames_is_refused() {
        let mut bytes = to_bytes(&tokens());
        bytes[12..16].copy_from_slice(&0u32.to_le_bytes());
        let err = from_bytes(&bytes).unwrap_err();
        assert!(err.contains("above zero"), "{err}");
    }

    #[test]
    fn a_written_file_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = part_path(dir.path(), 2);
        assert_eq!(path, dir.path().join("part_2.tokens"));
        write(&path, &tokens()).unwrap();
        assert_eq!(read(&path).unwrap(), tokens());
    }
}
