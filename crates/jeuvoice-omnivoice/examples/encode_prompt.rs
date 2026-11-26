//! Encode a reference voice WAV into the `[8, T]` prompt token file (Phase 4).
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example encode_prompt
//!     target\release\examples\encode_prompt.exe ref.wav out\prompt.bin
//!
//! The output is the little-endian i32 file that `render_tokens` and `render_wav` read.
//!
//! The example runs the engine's own front end: torchaudio's windowed-sinc resampler, the RMS
//! scale to 0.1, and the pydub silence removal. The encoder still has one length, 186 frames,
//! so a longer clip is cropped and a shorter one is rejected.

use std::path::PathBuf;
use std::time::Instant;

use jeuvoice_core::audio;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::Gpu;
use jeuvoice_omnivoice::audio_encode::encode_wav;
use jeuvoice_omnivoice::audio_encode_weights::EncoderWeights;
use jeuvoice_omnivoice::audio_prep::{prepare_wave, HOP};
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

/// The only length the encoder supports today.
const FRAMES: usize = 186;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = PathBuf::from(std::env::args().nth(1).ok_or("usage: encode_prompt <ref.wav> <out.bin>")?);
    let out = PathBuf::from(std::env::args().nth(2).ok_or("usage: encode_prompt <ref.wav> <out.bin>")?);
    let clip = audio::decode(&input)?;
    let wav24 = audio::resample_sinc(&clip, 24_000);
    let mut samples = prepare_wave(&wav24.samples, 24_000);
    eprintln!("{}: {:.2} s of speech after the trim", input.display(), samples.len() as f64 / 24_000.0);

    let need = FRAMES * HOP;
    if samples.len() < need {
        return Err(format!(
            "{} has {:.2} s of speech after the trim; the encoder needs at least {:.2} s",
            input.display(),
            samples.len() as f64 / 24_000.0,
            need as f64 / 24_000.0
        )
        .into());
    }
    samples.truncate(need);
    let wav16 = audio::resample_sinc(&audio::Audio { samples: samples.clone(), rate: 24_000 }, 16_000);

    let gpu = Gpu::open(0)?;
    let blas = Blas::load(&gpu)?;
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
    let w = EncoderWeights::load(&gpu, &dir)?;
    let started = Instant::now();
    let ids = encode_wav(&gpu, &blas, &w, &samples, &wav16.samples)?;
    let frames = ids.len() / 8;
    eprintln!("encoded {frames} frames in {:.2} s", started.elapsed().as_secs_f64());

    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out, &bytes)?;
    println!("{}: {} frames, {:.2} s of audio", out.display(), frames, frames as f64 / 25.0);
    Ok(())
}
