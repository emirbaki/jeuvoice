//! Turn the token file of `render_tokens` into a 24 kHz WAV on the Rust kernels (Phase 3).
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example render_wav
//!     target\release\examples\render_wav.exe out\s1.bin out\s1.wav [semitones]
//!
//! The token file is little-endian i32, 8 codebooks by the number of frames. The decoder
//! weights come from the `audio_tokenizer` folder of the OmniVoice checkpoint. The optional
//! semitone count runs the engine's pitch shift (P4); the default 0 leaves the wave as it is.

use std::path::PathBuf;
use std::time::Instant;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::Gpu;
use jeuvoice_omnivoice::audio_decode::{decode_wave, post_process};
use jeuvoice_omnivoice::audio_weights::AudioWeights;
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let tokens_path = PathBuf::from(std::env::args().nth(1).ok_or("usage: render_wav <tokens.bin> <out.wav>")?);
    let out = PathBuf::from(std::env::args().nth(2).ok_or("usage: render_wav <tokens.bin> <out.wav>")?);
    let bytes = std::fs::read(&tokens_path)?;
    let tokens: Vec<i32> = bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let frames = tokens.len() / 8;
    if frames == 0 || tokens.len() != frames * 8 {
        return Err(format!("{} does not hold whole codebook rows", tokens_path.display()).into());
    }

    let gpu = Gpu::open(0)?;
    let blas = Blas::load(&gpu)?;
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
    let weights = AudioWeights::load(&gpu, &dir)?;
    let started = Instant::now();
    let wave = decode_wave(&gpu, &blas, &weights, &tokens, frames)?;
    eprintln!("decoded {frames} frames in {:.2} s", started.elapsed().as_secs_f64());
    let wave = post_process(&wave, None);
    let semitones: f32 = match std::env::args().nth(3) {
        Some(text) => text.parse().map_err(|_| format!("{text} is not a number of semitones"))?,
        None => 0.0,
    };
    let wave = jeuvoice_omnivoice::pitch::shift(&wave, 24_000, semitones);

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: 24_000,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(&out, spec)?;
    for v in &wave {
        let clipped = v.clamp(-1.0, 1.0);
        writer.write_sample((clipped * 32767.0) as i16)?;
    }
    writer.finalize()?;
    println!("{}: {} samples, {:.2} s", out.display(), wave.len(), wave.len() as f64 / 24_000.0);
    Ok(())
}
