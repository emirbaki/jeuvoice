//! RVQ and `fc2` of the Higgs decoder against the Python reference (Phase 3, Task 3).
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_decode -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use std::collections::HashMap;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::{Arena, ArenaPlan, Gpu};
use jeuvoice_omnivoice::audio_decode::{AudioBuffers, rvq_and_fc2};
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
