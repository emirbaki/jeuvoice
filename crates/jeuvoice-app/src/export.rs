//! MP3 encoding for the video export. LAME writes the file; the source audio stays.

use std::path::Path;

use jeuvoice_core::audio::Audio;
use mp3lame_encoder::{Bitrate, Builder, FlushNoGap, MonoPcm, Quality, max_required_buffer_size};

/// Encode mono `audio` as a 192 kbps MP3 at its own sample rate.
///
/// The error text is plain words for the export notice.
pub fn write_mp3(path: &Path, audio: &Audio) -> Result<(), String> {
    let mut builder = Builder::new().ok_or_else(|| "The MP3 encoder did not start.".to_string())?;
    builder.set_num_channels(1).map_err(|e| format!("The MP3 encoder rejected one channel: {e}"))?;
    builder.set_sample_rate(audio.rate).map_err(|e| format!("The MP3 encoder rejected the sample rate: {e}"))?;
    builder.set_brate(Bitrate::Kbps192).map_err(|e| format!("The MP3 encoder rejected 192 kbps: {e}"))?;
    builder.set_quality(Quality::Best).map_err(|e| format!("The MP3 encoder rejected the quality: {e}"))?;
    let mut encoder = builder.build().map_err(|e| format!("The MP3 encoder did not start: {e}"))?;

    let pcm: Vec<f32> = audio.samples.iter().map(|s| s.clamp(-1.0, 1.0)).collect();
    // The encode call takes the whole signal. The extra room holds the flush block.
    let mut out: Vec<u8> = Vec::with_capacity(max_required_buffer_size(pcm.len()) + 8192);
    let encoded = encoder.encode(MonoPcm(pcm.as_slice()), out.spare_capacity_mut()).map_err(|e| format!("The MP3 encode failed: {e}"))?;
    // SAFETY: the encoder wrote `encoded` bytes into the spare capacity, and `encoded` is
    // at most the reserved length.
    unsafe {
        out.set_len(encoded);
    }
    let flushed = encoder.flush::<FlushNoGap>(out.spare_capacity_mut()).map_err(|e| format!("The MP3 flush failed: {e}"))?;
    // SAFETY: the flush wrote `flushed` bytes into the spare capacity.
    unsafe {
        out.set_len(out.len() + flushed);
    }
    std::fs::write(path, out).map_err(|e| format!("The MP3 file could not be written: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_encoder_writes_an_mp3_file() {
        let rate = 24_000;
        let samples: Vec<f32> = (0..rate / 5).map(|i| 0.2 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / rate as f32).sin()).collect();
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("out.mp3");
        write_mp3(&path, &Audio { samples, rate }).unwrap();
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() > 100, "the file holds the encoded data");
        assert!(bytes.windows(2).any(|w| w[0] == 0xFF && w[1] & 0xE0 == 0xE0), "an MP3 frame sync is there");
    }
}
