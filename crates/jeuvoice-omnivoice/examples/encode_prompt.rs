//! Encode a reference voice WAV into the `[8, T]` prompt token file (Phase 4).
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example encode_prompt
//!     target\release\examples\encode_prompt.exe ref.wav out\prompt.bin
//!
//! The output is the little-endian i32 file that `render_tokens` and `render_wav` read.
//!
//! Pass a clip that is already prepared the way the engine prepares it: RMS scaled to 0.1,
//! leading and trailing silence trimmed, middle silences over 200 ms removed, and the length
//! a whole multiple of 960 samples. The Rust port of that preprocessing is not written yet, so
//! a raw recording gives different ids. The example also crops to the one length the encoder
//! supports today, 186 frames.

use std::path::PathBuf;
use std::time::Instant;

use jeuvoice_core::audio;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::Gpu;
use jeuvoice_omnivoice::audio_encode::encode_wav;
use jeuvoice_omnivoice::audio_encode_weights::EncoderWeights;
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = PathBuf::from(std::env::args().nth(1).ok_or("usage: encode_prompt <ref.wav> <out.bin>")?);
    let out = PathBuf::from(std::env::args().nth(2).ok_or("usage: encode_prompt <ref.wav> <out.bin>")?);
    let clip = audio::decode(&input)?;
    let mut wav24 = audio::resample(&clip, 24_000);
    // The encoder currently has one fixed length: 186 frames of 960 samples.
    const FRAMES: usize = 186;
    let samples = FRAMES * 960;
    if wav24.samples.len() < samples {
        return Err(format!("{} has {:.2} s of audio; the encoder needs at least {:.2} s", input.display(), wav24.samples.len() as f64 / 24000.0, samples as f64 / 24000.0).into());
    }
    // Crop to whole frames. Silence removal is not ported yet; pass a trimmed clip.
    wav24.samples.truncate(samples);
    let wav16 = audio::resample(&wav24, 16_000);

    let gpu = Gpu::open(0)?;
    let blas = Blas::load(&gpu)?;
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
    let w = EncoderWeights::load(&gpu, &dir)?;
    let started = Instant::now();
    let ids = encode_wav(&gpu, &blas, &w, &wav24.samples, &wav16.samples)?;
    let frames = ids.len() / 8;
    eprintln!("encoded {frames} frames in {:.2} s", started.elapsed().as_secs_f64());

    let bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&out, &bytes)?;
    println!("{}: {} frames, {:.2} s of audio", out.display(), frames, frames as f64 / 25.0);
    Ok(())
}
