//! The clone prompt: the Rust encoder turns the reference clip into the ids the engine renders
//! with, so the audio tokenizer does not run in Python.
//!
//! The prompt is written to a small file. A saved voice keeps it as `ref.bin` next to its
//! `ref.wav`, and the render request carries its path.

use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Turns a reference clip into the prompt file the engine reads.
pub trait PromptMaker: Send + Sync {
    /// Write the prompt for `clip` into `dir` and return its path.
    ///
    /// `Ok(None)` means this build has no encoder and the engine tokenizes the clip itself.
    fn make(&self, clip: &Path, text: &str, dir: &Path) -> Result<Option<PathBuf>, String>;
}

/// A build without the GPU kernels: the engine keeps doing the tokenizing.
pub struct EngineTokenizes;

impl PromptMaker for EngineTokenizes {
    fn make(&self, _clip: &Path, _text: &str, _dir: &Path) -> Result<Option<PathBuf>, String> {
        Ok(None)
    }
}

/// The app's maker: the Rust encoder when the `cuda-kernels` feature is on.
pub fn default_maker() -> Arc<dyn PromptMaker> {
    #[cfg(feature = "cuda-kernels")]
    {
        Arc::new(RustEncoder)
    }
    #[cfg(not(feature = "cuda-kernels"))]
    {
        Arc::new(EngineTokenizes)
    }
}

/// The Rust encoder on the first graphics card.
#[cfg(feature = "cuda-kernels")]
pub struct RustEncoder;

#[cfg(feature = "cuda-kernels")]
impl PromptMaker for RustEncoder {
    fn make(&self, clip: &Path, text: &str, dir: &Path) -> Result<Option<PathBuf>, String> {
        use jeuvoice_core::audio;
        use jeuvoice_omnivoice::audio_prep::{HOP, prepare_wave, rms};
        use jeuvoice_omnivoice::prompt_file::ClonePrompt;

        let decoded = audio::decode(clip).map_err(|e| crate::core_text::audio_error(&e))?;
        let wav24 = audio::resample_sinc(&decoded, 24_000);
        let level = rms(&wav24.samples);
        let samples = prepare_wave(&wav24.samples, 24_000);
        if samples.len() < 2 * HOP {
            return Err(crate::i18n::tr!(
                "The clip has no clear speech in it after the silence is removed. Use another clip.",
                "Sessizlik ayıklandıktan sonra klipte net konuşma kalmadı. Başka bir klip kullanın."
            )
            .into());
        }
        let wav16 = audio::resample_sinc(&audio::Audio { samples: samples.clone(), rate: 24_000 }, 16_000);
        let ids = jeuvoice_omnivoice::audio_encode::encode_reference(&samples, &wav16.samples)
            .map_err(|e| crate::i18n::trf!("The voice prompt could not be prepared: {e}", "Ses istemi hazırlanamadı: {e}"))?;
        let prompt = ClonePrompt::new(ids, level, text.to_string())?;
        let path = dir.join(format!("prompt-{}-{}.bin", std::process::id(), stamp()));
        prompt
            .write(&path)
            .map_err(|e| crate::i18n::trf!("The voice prompt file could not be written: {e}", "Ses istemi dosyası yazılamadı: {e}"))?;
        Ok(Some(path))
    }
}

/// A unique tag for a prompt file name, in milliseconds since the epoch.
#[cfg(feature = "cuda-kernels")]
fn stamp() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_without_the_kernels_leaves_the_engine_alone() {
        assert_eq!(EngineTokenizes.make(Path::new("a.wav"), "metin", Path::new(".")), Ok(None));
    }

    /// The real encoder on the 8 second prompt fixture. Slow: it loads the tokenizer.
    /// `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels -- --ignored the_rust_encoder`
    #[cfg(feature = "cuda-kernels")]
    #[test]
    #[ignore = "needs the GPU, the audio tokenizer weights and the prompt fixture"]
    fn the_rust_encoder_writes_a_prompt_the_engine_can_read() {
        use jeuvoice_omnivoice::prompt_file::ClonePrompt;
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice");
        let clip = root.join("prompt8.wav");
        assert!(clip.is_file(), "{} is missing", clip.display());
        let dir = std::env::temp_dir().join("jeuvoice-clone-prompt-test");
        let path = RustEncoder.make(&clip, "referans", &dir).unwrap().expect("a prompt file");
        let prompt = ClonePrompt::read(&path).unwrap();
        eprintln!("prompt: {} frames, rms {:.4}", prompt.frames(), prompt.rms);
        assert_eq!(prompt.frames(), 186, "the fixture is 7.44 s");
        assert!(prompt.rms > 0.0 && prompt.rms < 1.0, "rms {}", prompt.rms);
        assert_eq!(prompt.text, "referans");
        std::fs::remove_file(&path).ok();
    }
}
