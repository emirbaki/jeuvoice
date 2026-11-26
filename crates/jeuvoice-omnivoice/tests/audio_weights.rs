//! Loading the Higgs audio decoder weights (plan Phase 3, Task 2).
//! Needs the GPU and the `audio_tokenizer` folder of the OmniVoice checkpoint.
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_weights -- --ignored --nocapture --test-threads 1
#![cfg(feature = "cuda-kernels")]

use jeuvoice_gpu::{DType, Gpu};
use jeuvoice_omnivoice::audio_weights::AudioWeights;
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
use jeuvoice_omnivoice::index::TensorIndex;

fn model() -> std::path::PathBuf {
    model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap()
}

#[test]
#[ignore = "needs the GPU and the OmniVoice audio_tokenizer checkpoint"]
fn the_decoder_weights_load_and_match_the_file() {
    let gpu = Gpu::open(0).unwrap();
    let dir = model();
    let w = AudioWeights::load(&gpu, &dir).unwrap();
    eprintln!(
        "decoder: {} tensors, {:.1} MB, loaded in {:.2} s",
        w.tensors_len(),
        w.weight_bytes as f64 / 1e6,
        w.load_seconds
    );
    assert_eq!(w.tensors_len(), 139, "the decoder tensor count changed");
    assert!(w.weight_bytes < 100_000_000, "the decoder took {} bytes", w.weight_bytes);

    let index = TensorIndex::open(&dir.join("audio_tokenizer").join("model.safetensors")).unwrap();
    for name in [
        "quantizer.quantizers.0.codebook.embed",
        "quantizer.quantizers.7.project_out.bias",
        "fc2.weight",
        "acoustic_decoder.conv1.weight",
        "acoustic_decoder.block.4.conv_t1.weight",
        "acoustic_decoder.conv2.weight",
    ] {
        let t = w.get(name);
        let e = index.entry(name).unwrap();
        assert_eq!(t.shape(), &e.shape, "{name} shape");
        let expect_dtype = if name.ends_with(".alpha") { DType::F32 } else { DType::F16 };
        assert_eq!(t.dtype(), expect_dtype, "{name} dtype");
    }

    // One exact value from the file, widened from F16, checks the dtype conversion and the
    // upload. A block-4 snake alpha stays F32 and must match the file bit for bit.
    let conv = index.read_f32("acoustic_decoder.conv1.weight").unwrap();
    let got = w.arena.download::<half::f16>(&gpu, w.get("acoustic_decoder.conv1.weight")).unwrap();
    assert_eq!(half::f16::from_f32(conv[0]).to_f32(), got[0].to_f32(), "conv1 first weight");
    let alpha = index.read_f32("acoustic_decoder.snake1.alpha").unwrap();
    let got_alpha = w.arena.download::<f32>(&gpu, w.get("acoustic_decoder.snake1.alpha")).unwrap();
    assert_eq!(alpha[0], got_alpha[0], "final snake alpha");
}
