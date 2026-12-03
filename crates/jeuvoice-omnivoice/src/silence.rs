//! The audio tokens of a silence tail: the fixed right context of an inpaint at a sentence end.
//!
//! Handoff 2026-12-04, section 2, rule 3: after the new span of a sentence end, the decode gets
//! 0.3 s of real silence as fixed tokens, and the samples of that silence are cut from the
//! wave. The tokens are encoded once here, so the app never invents token ids.

/// The codebooks of one audio frame.
pub const SILENCE_CODEBOOKS: usize = 8;
/// The frames of the 0.3 s tail. At 25 frames per second, 0.3 s is 7.5 frames, and the codec
/// gives 8.
pub const SILENCE_FRAMES: usize = 8;
/// The samples of the tail: 8 frames x 960 samples. At 24 kHz that is 0.32 s.
pub const SILENCE_SAMPLES: usize = 7680;

/// The audio tokens of 0.3 s of silence, codebook-major `[8, 8]`.
///
/// The values come from the Python audio tokenizer of the OmniVoice codec, the same codec as
/// the app's encoder: 7680 samples (8 frames x 960) of zeros at 24 kHz give them. They are the
/// `codes` rows of `tts_lab/data/fixtures/inpaint_end/silence_0.3s_tokens.json` unchanged.
pub const SILENCE_TOKENS: [i32; SILENCE_CODEBOOKS * SILENCE_FRAMES] = [
    // Codebook 0.
    989, 244, 244, 244, 244, 244, 244, 244, //
    // Codebook 1.
    873, 478, 354, 354, 354, 354, 354, 478, //
    // Codebook 2.
    553, 468, 468, 468, 468, 998, 468, 468, //
    // Codebook 3.
    865, 351, 351, 351, 351, 351, 351, 351, //
    // Codebook 4.
    433, 433, 433, 433, 433, 433, 433, 433, //
    // Codebook 5.
    552, 552, 764, 325, 325, 764, 764, 764, //
    // Codebook 6.
    926, 926, 926, 926, 926, 581, 926, 581, //
    // Codebook 7.
    858, 858, 419, 858, 858, 858, 858, 858,
];

/// The tokens of the silence tail, codebook-major.
pub fn silence_tokens() -> &'static [i32] {
    &SILENCE_TOKENS
}

/// The samples to cut from the wave after an inpaint decode with the silence tail.
pub fn silence_samples() -> usize {
    SILENCE_SAMPLES
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tail_has_eight_codebooks_of_eight_frames() {
        assert_eq!(SILENCE_CODEBOOKS, 8);
        assert_eq!(SILENCE_FRAMES, 8);
        assert_eq!(silence_tokens().len(), 64);
    }

    #[test]
    fn every_id_is_a_code_below_the_audio_vocabulary() {
        // config.json holds an audio vocab of 1025 ids: 1024 codes plus the mask at 1024.
        for &id in silence_tokens() {
            assert!((0..1024).contains(&id), "id {id} is not a code below 1024");
        }
    }

    #[test]
    fn the_samples_are_the_frames_at_24_khz() {
        assert_eq!(silence_samples(), SILENCE_FRAMES * 960);
        assert_eq!(silence_samples(), 7680);
    }
}
