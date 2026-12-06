//! Audio files for video work: one WAV for the whole timeline and one WAV for each
//! paragraph. The loudness option changes only the written files.

use std::path::{Path, PathBuf};

use crate::audio::{self, Audio};
use crate::loudness;
use crate::project::Project;
use crate::splice::paragraph_audio;

/// The file name of paragraph `index` (0-based): `<prefix>_p01.wav`, `<prefix>_p02.wav`.
pub fn paragraph_file_name(prefix: &str, index: usize) -> String {
    let safe: String =
        prefix.chars().map(|c| if matches!(c, '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|') { '_' } else { c }).collect();
    format!("{safe}_p{:02}.wav", index + 1)
}

/// Write one WAV for each paragraph (`<prefix>_p01.wav` and so on) into `out_dir`.
///
/// `load` reads a take file by its name. `target_lufs` applies the same loudness
/// normalization as the main export, and `None` writes the paragraph as it sounds.
pub fn write_paragraph_wavs(
    project: &Project,
    load: &impl Fn(&str) -> Audio,
    out_dir: &Path,
    prefix: &str,
    target_lufs: Option<f64>,
) -> std::io::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)?;
    let mut written = Vec::with_capacity(project.paragraphs.len());
    for (index, paragraph) in project.paragraphs.iter().enumerate() {
        let audio = paragraph_audio(paragraph, load);
        let audio = match target_lufs {
            Some(target) => loudness::normalize(&audio, target, loudness::TRUE_PEAK_DBTP),
            None => audio,
        };
        let path = out_dir.join(paragraph_file_name(prefix, index));
        audio::write_wav_16(&path, &audio)?;
        written.push(path);
    }
    Ok(written)
}
