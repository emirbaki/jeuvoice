//! RVQ and `fc2` of the Higgs decoder against the Python reference (Phase 3, Task 3).
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_decode -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use std::collections::HashMap;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::{Arena, ArenaPlan, Gpu};
use jeuvoice_omnivoice::audio_decode::{AudioBuffers, decode_wave, post_process, rvq_and_fc2};
use jeuvoice_omnivoice::audio_weights::AudioWeights;
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

fn reference(path: &str) -> HashMap<String, Vec<f32>> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let tensors = safetensors::SafeTensors::deserialize(&bytes).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut out = HashMap::new();
    for name in tensors.names() {
        let t = tensors.tensor(name).unwrap();
        let v: Vec<f32> = match t.dtype() {
            safetensors::Dtype::F32 => t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            safetensors::Dtype::I32 => t.data().chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect(),
            other => panic!("{name}: {other:?}"),
        };
        out.insert(name.to_string(), v);
    }
    out
}

#[test]
fn post_process_normalises_fades_and_pads() {
    let wave: Vec<f32> = (0..4800).map(|i| f32::sin(i as f32 * 0.01)).collect();
    let out = post_process(&wave, None);
    assert_eq!(out.len(), wave.len() + 4800, "0.1 s of silence on each side");
    assert!(out[..2400].iter().all(|v| *v == 0.0), "the leading pad is silent");
    assert!(out[out.len() - 2400..].iter().all(|v| *v == 0.0), "the trailing pad is silent");
    assert_eq!(out[2400], 0.0, "the fade starts at zero");
    let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(peak <= 0.5 && peak > 0.4, "the peak after the fade is {peak}");
}

#[test]
fn post_process_matches_the_reference_level() {
    let wave: Vec<f32> = (0..24_000).map(|i| 0.4 * f32::sin(i as f32 * 0.05)).collect();
    // A reference under 0.1 scales the whole part by ref / 0.1, so 0.4 becomes 0.2.
    let out = post_process(&wave, Some(0.05));
    let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!((peak - 0.2).abs() < 0.01, "peak {peak}");
    // A reference at or over 0.1 leaves the level alone.
    let out = post_process(&wave, Some(0.2));
    let peak = out.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!((peak - 0.4).abs() < 0.01, "peak {peak}");
}

#[test]
fn post_process_cuts_a_long_middle_silence() {
    let tone = |seconds: f32| -> Vec<f32> {
        (0..(seconds * 24_000.0) as usize).map(|i| 0.4 * f32::sin(i as f32 * 0.057_6)).collect()
    };
    let mut wave = vec![0.0f32; 6000]; // 0.25 s of lead silence
    wave.extend(tone(0.5));
    wave.extend(vec![0.0f32; 16_800]); // 0.7 s of middle silence
    wave.extend(tone(0.5));
    wave.extend(vec![0.0f32; 7200]); // 0.3 s of trail silence
    let out = post_process(&wave, None);
    // The engine's fixture for this clip is 2.1 s of body plus 0.2 s of pad.
    assert_eq!(out.len(), 50_400, "the trimmed body and the pad");
    let body = &out[2400..out.len() - 2400];
    let silent = body.iter().filter(|v| **v == 0.0).count();
    assert!(silent > 2000, "the middle silence is shortened, not kept: {silent} silent samples");
}

#[test]
#[ignore = "needs target/reference/omnivoice/audio/post.f32.safetensors from tools/reference/audio_post_reference.py"]
fn post_process_matches_the_engine() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/audio/post.f32.safetensors");
    let r = reference(path.to_str().unwrap());
    let max_of = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);

    let got = post_process(&r["wave"], Some(r["ref_rms"][0]));
    assert_eq!(got.len(), r["processed"].len(), "the reference-level case length");
    let max = max_of(&got, &r["processed"]);
    eprintln!("post-process, reference level: max {max:.8} of {} samples", got.len());
    assert!(max < 1e-6, "the reference-level case differs by {max}");

    let got = post_process(&r["wave_peak"], None);
    assert_eq!(got.len(), r["processed_peak"].len(), "the peak case length");
    let max = max_of(&got, &r["processed_peak"]);
    eprintln!("post-process, peak: max {max:.8} of {} samples", got.len());
    assert!(max < 1e-6, "the peak case differs by {max}");
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the decoder fixture"]
fn rvq_and_fc2_match_the_reference() {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let w = AudioWeights::load(&gpu, &dir).unwrap();

    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/audio/s1.decoder.");
    let ref32 = reference(&format!("{}f32.safetensors", base.display()));
    let ref16 = reference(&format!("{}fp16.safetensors", base.display()));

    let t = ref32["tokens"].len() / 8;
    let tokens: Vec<i32> = ref32["tokens"].iter().map(|&v| v as i32).collect();
    let mut plan = ArenaPlan::new();
    let buf = AudioBuffers::plan(&mut plan, t);
    let arena = Arena::new(&gpu, &plan).unwrap();
    rvq_and_fc2(&gpu, &blas, &w, &arena, &buf, &tokens, t).unwrap();

    let got_rvq = arena.download::<half::f16>(&gpu, &buf.rvq).unwrap();
    let got_fc2 = arena.download::<half::f16>(&gpu, &buf.fc2).unwrap();
    // Our output is channel-major `[channels, t]`. The reference tensors hold positions first
    // in their flat data, so compare `got[c·t + pos]` with `ref[pos·channels + c]`.
    // The reference tool records `rvq` straight from the quantizer, whose output is a
    // non-contiguous transpose view. The saved flat data is therefore position-major.
    // `fc2` is made contiguous in the tool and keeps its channel-major flat order.
    for (name, got, channels, position_major) in [
        ("rvq", got_rvq, 1024usize, true),
        ("fc2", got_fc2, 256usize, false),
    ] {
        let r32 = &ref32[name];
        let r16 = &ref16[name];
        let at = |i: usize| {
            if position_major {
                r32[(i % t) * channels + i / t]
            } else {
                r32[i]
            }
        };
        let err32 = (0..got.len()).map(|i| (got[i].to_f32() - at(i)).abs()).fold(0.0f32, f32::max);
        let mean32: f32 = (0..got.len()).map(|i| (got[i].to_f32() - at(i)).abs()).sum::<f32>() / got.len() as f32;
        let err16 = r32.iter().zip(r16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("{name}: ours max {err32:.6}, mean {mean32:.6}; engine fp16 max {err16:.6}");
        assert!(err32 <= 2.0 * err16 + 1e-3, "{name}: our error {err32} exceeds the engine fp16 error {err16}");
    }
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the decoder fixture"]
fn the_full_waveform_matches_the_reference() {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let w = AudioWeights::load(&gpu, &dir).unwrap();
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/audio/s1.decoder.f32.safetensors");
    let r = reference(base.to_str().unwrap());
    let t = r["tokens"].len() / 8;
    let tokens: Vec<i32> = r["tokens"].iter().map(|&v| v as i32).collect();

    let started = std::time::Instant::now();
    let wave = decode_wave(&gpu, &blas, &w, &tokens, t).unwrap();
    eprintln!("decode: {} samples in {:.2} s", wave.len(), started.elapsed().as_secs_f64());
    assert_eq!(wave.len(), 960 * t, "one frame is 960 samples");
    assert!(wave.iter().all(|v| v.is_finite()), "the waveform must be finite");

    let want = &r["wave"];
    let max = wave.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mean: f32 = wave.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / wave.len() as f32;
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let dot: f32 = wave.iter().zip(want).map(|(a, b)| a * b).sum();
    let na: f32 = wave.iter().map(|v| v * v).sum();
    let nb: f32 = want.iter().map(|v| v * v).sum();
    eprintln!("wave: max abs {max:.6}, mean {mean:.6}, reference peak {peak:.6}");
    eprintln!("correlation: {:.4}, dot {dot:.3}, norms {} {}", dot / (na * nb).sqrt(), na.sqrt(), nb.sqrt());
    assert!(max < 0.01 * peak, "the waveform differs by {max} against a peak of {peak}");
}
