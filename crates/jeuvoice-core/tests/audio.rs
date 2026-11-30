use jeuvoice_core::audio::{AudioError, decode, to_whisper};
use std::path::Path;

fn write_wav(path: &Path, rate: u32, channels: u16, frames: usize, f: impl Fn(usize, u16) -> f32) {
    let spec = hound::WavSpec {
        channels,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).unwrap();
    for i in 0..frames {
        for c in 0..channels {
            w.write_sample(f(i, c)).unwrap();
        }
    }
    w.finalize().unwrap();
}

#[test]
fn decodes_stereo_wav_to_mono() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("a.wav");
    write_wav(&p, 48000, 2, 48000, |_, c| if c == 0 { 0.5 } else { -0.5 });
    let a = decode(&p).unwrap();
    assert_eq!(a.rate, 48000);
    assert_eq!(a.samples.len(), 48000);
    assert!(a.samples.iter().all(|s| s.abs() < 1e-3));
}

#[test]
fn resamples_to_16k() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("a.wav");
    write_wav(&p, 48000, 1, 48000, |i, _| {
        (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48000.0).sin() * 0.5
    });
    let a = decode(&p).unwrap();
    let out = to_whisper(&a);
    assert!((out.len() as i64 - 16000).abs() <= 16, "got {}", out.len());
}

#[test]
fn sinc_resample_keeps_a_constant_and_the_length() {
    use jeuvoice_core::audio::resample_sinc;
    // 48 kHz to 16 kHz, a ratio of 3. A constant 0.25 must stay 0.25 away from the edges,
    // and the length must be ceil(new * len / orig).
    let a = jeuvoice_core::audio::Audio { samples: vec![0.25; 4800], rate: 48_000 };
    let out = resample_sinc(&a, 16_000).samples;
    assert_eq!(out.len(), 1600, "length");
    for (i, v) in out.iter().enumerate().skip(10).take(1580) {
        assert!((v - 0.25).abs() < 5e-4, "value {i}: {v}");
    }
    // A rate that the gcd leaves at odd ratios, 24 kHz to 16 kHz.
    let b = jeuvoice_core::audio::Audio { samples: vec![0.1; 2400], rate: 24_000 };
    let out = resample_sinc(&b, 16_000).samples;
    assert_eq!(out.len(), 1600, "length at 24 to 16 kHz");
    for (i, v) in out.iter().enumerate().skip(10).take(1580) {
        assert!((v - 0.1).abs() < 5e-4, "value {i}: {v}");
    }
}

#[test]
fn reads_paths_with_turkish_letters() {
    let dir = tempfile::tempdir().unwrap();
    let sub = dir.path().join("Masaüstü");
    std::fs::create_dir_all(&sub).unwrap();
    let p = sub.join("çekim 1.wav");
    write_wav(&p, 16000, 1, 1600, |_, _| 0.1);
    assert_eq!(decode(&p).unwrap().samples.len(), 1600);
}

#[test]
fn missing_file_is_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let err = decode(&dir.path().join("yok.wav")).unwrap_err();
    assert!(matches!(err, AudioError::NotFound(_)));
    assert!(err.to_string().starts_with("Cannot find the file"));
}

#[test]
fn decodes_ogg_opus() {
    // 0.5 s of a 440 Hz sine, mono, made with ffmpeg.
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/sine-opus.ogg");
    let a = decode(&p).unwrap();
    assert_eq!(a.rate, 48000);
    assert_eq!(a.samples.len(), 24_000, "pre-skip and end trim applied once");
    let mid = &a.samples[6000..18000];
    let rms = (mid.iter().map(|s| s * s).sum::<f32>() / mid.len() as f32).sqrt();
    assert!((0.05..0.6).contains(&rms), "rms {rms}");
}

fn fixture(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

#[test]
fn decodes_webm_opus() {
    // The same 0.5 s sine as sine-opus.ogg, copied into WebM with ffmpeg (-c:a copy).
    let a = decode(&fixture("sine-opus.webm")).unwrap();
    assert_eq!(a.rate, 48000);
    // WebM keeps the length in whole milliseconds, so allow 2 ms.
    assert!((a.samples.len() as i64 - 24_000).abs() <= 96, "got {}", a.samples.len());
    let mid = &a.samples[6000..18000];
    let rms = (mid.iter().map(|s| s * s).sum::<f32>() / mid.len() as f32).sqrt();
    assert!((0.05..0.6).contains(&rms), "rms {rms}");
}

#[test]
fn garbage_bytes_give_the_file_type_text() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path().join("bozuk.mp4");
    std::fs::write(&p, b"this is not audio at all, just garbage bytes 0123456789").unwrap();
    let err = decode(&p).unwrap_err();
    assert!(matches!(err, AudioError::UnknownFormat { .. }), "{err:?}");
    assert_eq!(
        err.to_string(),
        "JeuVoice cannot read this file type: bozuk.mp4. Try a supported audio or video file and drop it again."
    );
}

#[test]
fn video_without_sound_is_no_audio_track() {
    // 0.2 s of black video with no audio stream, made with ffmpeg.
    let err = decode(&fixture("video-only.mp4")).unwrap_err();
    assert!(matches!(err, AudioError::NoAudioTrack(_)), "{err:?}");
    assert_eq!(err.to_string(), "The file video-only.mp4 has no sound track.");
}

#[test]
fn damaged_sound_text_has_no_technical_detail() {
    let err = AudioError::Damaged { path: "a/b.wav".into(), detail: "malformed stream: bad header".into() };
    assert_eq!(err.to_string(), "The sound in b.wav is damaged. Export it again and drop it again.");
}
