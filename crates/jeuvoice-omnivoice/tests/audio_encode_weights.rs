//! Loading the Higgs encoder weights (plan Phase 4, Task 2).
//! Needs the GPU and the `audio_tokenizer` folder of the OmniVoice checkpoint.
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_encode_weights -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use jeuvoice_gpu::Gpu;
use jeuvoice_omnivoice::audio_encode_weights::EncoderWeights;
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};

fn model() -> std::path::PathBuf {
    model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap()
}

#[test]
#[ignore = "needs the GPU and the OmniVoice audio_tokenizer checkpoint"]
fn the_encoder_weights_load_and_the_weight_norm_is_folded() {
    let gpu = Gpu::open(0).unwrap();
    let dir = model();
    let w = EncoderWeights::load(&gpu, &dir).unwrap();
    eprintln!(
        "encoder: {} tensors, {:.1} MB, loaded in {:.2} s",
        w.len(),
        w.weight_bytes as f64 / 1e6,
        w.load_seconds
    );
    assert_eq!(w.len(), 376, "the encoder tensor count changed");
    assert!(w.weight_bytes < 600_000_000, "the encoder took {} bytes", w.weight_bytes);

    let folded = w.arena.download::<half::f16>(
        &gpu,
        w.get("semantic_model.encoder.pos_conv_embed.conv.weight_folded"),
    ).unwrap();
    let expect = [
        -0.0023606662f32,
        0.0012629046,
        0.0008990953,
        -0.0012786894,
        -0.0017356289,
        -0.0020006236,
    ];
    for (i, want) in expect.iter().enumerate() {
        let got = folded[i].to_f32();
        assert!((got - want).abs() < 2e-5, "folded weight {i}: {got} vs {want}");
    }
    let alpha = w.arena.download::<f32>(&gpu, w.get("acoustic_encoder.snake1.alpha")).unwrap();
    assert_eq!(alpha.len(), 2048, "the final Snake alpha keeps F32");
}
