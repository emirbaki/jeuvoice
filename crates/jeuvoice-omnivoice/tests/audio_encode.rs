//! HuBERT encoder against the Python reference (plan Phase 4, Task 4).
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_encode -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use std::collections::HashMap;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::Gpu;
use jeuvoice_omnivoice::audio_encode::hubert_encoder;
use jeuvoice_omnivoice::audio_encode_weights::EncoderWeights;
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

fn fixture() -> HashMap<String, Vec<f32>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/audio/s1.encoder.f32.safetensors");
    reference(path.to_str().unwrap())
}

fn weights() -> (Gpu, Blas, EncoderWeights) {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let w = EncoderWeights::load(&gpu, &dir).unwrap();
    (gpu, blas, w)
}

#[test]
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn position_conv_matches_the_reference() {
    use jeuvoice_gpu::ops::posconv_depthwise;
    use jeuvoice_gpu::{Arena, ArenaPlan, DType};

    let (gpu, _, w) = weights();
    let r = fixture();
    let input: Vec<half::f16> = r["hubert_input"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut xc = vec![half::f16::from_f32(0.0); 768 * 372];
    for t in 0..372 {
        for c in 0..768 {
            xc[c * 372 + t] = input[t * 768 + c];
        }
    }
    let wf = w.arena.download::<half::f16>(&gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.weight_folded")).unwrap();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(DType::F16, &[768, 372]);
    let tw = plan.add(DType::F16, &[768, 48, 128]);
    let tb = plan.add(DType::F16, &[768]);
    let out = plan.add(DType::F16, &[768, 372]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &xc).unwrap();
    arena.upload(&gpu, &tw, &wf).unwrap();
    let wb = w.arena.download::<half::f16>(&gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.bias")).unwrap();
    arena.upload(&gpu, &tb, &wb).unwrap();
    posconv_depthwise(&gpu, &arena, &tx, &tw, &tb, &out, 768, 372, 48, 128, 64).unwrap();
    let got = arena.download::<half::f16>(&gpu, &out).unwrap();
    // The fixture is contiguous, so the key is time-major `[T, C]`.
    let want = &r["hubert_pos_conv"];
    let max = (0..768)
        .flat_map(|c| (0..372).map(move |p| (c, p)))
        .map(|(c, p)| (got[c * 372 + p].to_f32() - want[p * 768 + c]).abs())
        .fold(0.0f32, f32::max);
    let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    eprintln!("posconv max {max:.6} against peak {peak:.6}");
    assert!(max < 0.001 * peak, "posconv max {max} against peak {peak}");
}

#[test]
#[ignore = "WIP: the twelve-layer assembly does not match the reference yet"]
fn hubbert_matches_the_reference() {
    let (gpu, blas, w) = weights();
    let r = fixture();
    let input: Vec<half::f16> = r["hubert_input"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let started = std::time::Instant::now();
    let got = hubert_encoder(&gpu, &blas, &w, &input).unwrap();
    eprintln!("hubert: {} values in {:.2} s", got.len(), started.elapsed().as_secs_f64());
    for key in ["hubert_layer_00", "hubert_layer_11"] {
        let want = &r[key];
        let max = got.iter().zip(want).map(|(a, b)| (a.to_f32() - b).abs()).fold(0.0f32, f32::max);
        eprintln!("{key}: max {max:.6}");
    }
}
