//! HuBERT encoder against the Python reference (plan Phase 4, Task 4).
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_encode -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use std::collections::HashMap;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::{Arena, Gpu, Tensor};
use jeuvoice_omnivoice::audio_encode::hubert_encoder_with_taps;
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
    use jeuvoice_gpu::{ArenaPlan, DType};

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
    let wb = w.arena.download::<half::f16>(&gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.bias")).unwrap();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(DType::F16, &[768, 372]);
    let tw = plan.add(DType::F16, &[768, 48, 128]);
    let tb = plan.add(DType::F16, &[768]);
    let out = plan.add(DType::F16, &[768, 372]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &xc).unwrap();
    arena.upload(&gpu, &tw, &wf).unwrap();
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
#[ignore = "needs the GPU, the audio tokenizer and the encoder fixture"]
fn hubert_matches_the_reference() {
    let (gpu, blas, w) = weights();
    let r = fixture();
    let input: Vec<half::f16> = r["hubert_input"].iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut got: HashMap<String, Vec<f32>> = HashMap::new();
    let started = std::time::Instant::now();
    let last = hubert_encoder_with_taps(&gpu, &blas, &w, &input, &mut |name: &str, ar: &Arena, t: &Tensor| {
        let v = ar.download::<half::f16>(&gpu, t).unwrap();
        got.insert(name.to_string(), v.into_iter().map(|x| x.to_f32()).collect());
    })
    .unwrap();
    eprintln!("hubert: {} values in {:.2} s, {} taps", last.len(), started.elapsed().as_secs_f64(), got.len());

    // Check the stages in order, so the first wrong one names itself.
    for key in [
        "hubert_initial_norm",
        "hubert_l0_attention",
        "hubert_l0_inter",
        "hubert_l0_out",
        "hubert_layer_00",
        "hubert_layer_11",
    ] {
        let ours = &got[key];
        let want = &r[key];
        let max = ours.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mean: f32 = ours.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / ours.len() as f32;
        let peak = want.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let outside = ours.iter().zip(want).filter(|(a, b)| (*a - *b).abs() > 0.05 * peak).count();
        eprintln!("{key}: max {max:.6}, mean {mean:.6}, peak {peak:.6}, outside 5% {outside}/{}", ours.len());
        assert!(max < 0.02 * peak, "{key}: max {max} against peak {peak}");
    }
}
