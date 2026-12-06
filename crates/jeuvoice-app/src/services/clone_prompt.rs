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

/// Free the encoder's video memory before a render, so the main model fits on a 4 GB card.
/// The next dropped clip loads the encoder again.
///
/// The call waits until the encoder thread has dropped its model, so a render that follows
/// finds the memory free. A failure says what the user can do.
pub fn release() -> Result<(), String> {
    #[cfg(feature = "cuda-kernels")]
    {
        jeuvoice_omnivoice::audio_encode::release_encoder().map_err(|e| {
            crate::i18n::trf!(
                "The graphics card could not be freed before the render: {e}",
                "Seslendirmeden önce ekran kartı boşaltılamadı: {e}"
            )
        })
    }
    #[cfg(not(feature = "cuda-kernels"))]
    {
        Ok(())
    }
}

/// The Rust encoder on the first graphics card.
#[cfg(feature = "cuda-kernels")]
pub struct RustEncoder;

/// The clone encoder as one model family of the card owner.
#[cfg(feature = "cuda-kernels")]
struct EncoderCard;

#[cfg(feature = "cuda-kernels")]
impl crate::services::card::CardFamily for EncoderCard {
    fn family(&self) -> crate::services::card::Family {
        crate::services::card::Family::Encoder
    }

    /// The encoder thread has the model while `encoder_holds_card` is true.
    fn holds_card(&self) -> bool {
        jeuvoice_omnivoice::audio_encode::encoder_holds_card()
    }

    fn unload(&self) -> Result<(), String> {
        release()
    }
}

/// Put the clone encoder under the card owner's rule. A build without the GPU kernels loads no
/// encoder, so it registers nothing.
pub fn register_card_family() {
    #[cfg(feature = "cuda-kernels")]
    crate::services::card::owner().register(std::sync::Arc::new(EncoderCard));
}

/// The clone prompt of `clip` at `text`: decode, resample to 24 kHz, trim the silence,
/// resample to 16 kHz, then run the encoder.
///
/// The caller must already own the card for the encoder. The Voices tab acquires it first;
/// the Voice worker frees its own model before it calls this, so both paths run the same
/// preprocessing and the same encode.
#[cfg(feature = "cuda-kernels")]
pub(crate) fn make_prompt(clip: &Path, text: &str) -> Result<jeuvoice_omnivoice::prompt_file::ClonePrompt, String> {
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
    ClonePrompt::new(ids, level, text.to_string())
}

#[cfg(feature = "cuda-kernels")]
impl PromptMaker for RustEncoder {
    fn make(&self, clip: &Path, text: &str, dir: &Path) -> Result<Option<PathBuf>, String> {
        // One model family on the card: a loaded voice model goes before the encoder loads.
        crate::services::card::owner().acquire(crate::services::card::Family::Encoder)?;
        let prompt = make_prompt(clip, text);
        crate::services::card::owner().release(crate::services::card::Family::Encoder);
        let prompt = prompt?;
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
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_build_without_the_kernels_leaves_the_engine_alone() {
        assert_eq!(EngineTokenizes.make(Path::new("a.wav"), "metin", Path::new(".")), Ok(None));
    }

    /// The real encoder on the 8 second prompt fixture, twice, to check the model stays loaded.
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

        let started = std::time::Instant::now();
        let first = RustEncoder.make(&clip, "referans", &dir).unwrap().expect("a prompt file");
        let first_secs = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        let second = RustEncoder.make(&clip, "referans", &dir).unwrap().expect("a second prompt file");
        let second_secs = started.elapsed().as_secs_f64();

        let prompt = ClonePrompt::read(&first).unwrap();
        eprintln!("prompt: {} frames, rms {:.4}; first {first_secs:.2} s, second {second_secs:.2} s", prompt.frames(), prompt.rms);
        assert_eq!(prompt.frames(), 186, "the fixture is 7.44 s");
        assert!(prompt.rms > 0.0 && prompt.rms < 1.0, "rms {}", prompt.rms);
        assert_eq!(prompt.text, "referans");
        assert_eq!(ClonePrompt::read(&second).unwrap().ids, prompt.ids, "the same clip gives the same ids");
        assert!(second_secs < first_secs / 2.0, "the second call still loads the model: {first_secs:.2} s then {second_secs:.2} s");

        // A release frees the memory, so the next call pays the load again.
        release().expect("the release waits for the free");
        let started = std::time::Instant::now();
        let third = RustEncoder.make(&clip, "referans", &dir).unwrap().expect("a third prompt file");
        let third_secs = started.elapsed().as_secs_f64();
        eprintln!("after a release {third_secs:.2} s");
        assert!(third_secs > second_secs * 1.5, "the release did not free the model: {second_secs:.2} s then {third_secs:.2} s");
        std::fs::remove_file(&first).ok();
        std::fs::remove_file(&second).ok();
        std::fs::remove_file(&third).ok();
    }
}
