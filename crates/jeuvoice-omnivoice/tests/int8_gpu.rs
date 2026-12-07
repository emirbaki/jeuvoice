//! The int8 block weights against f16 on the whole model: the logits of one fixed input.
//!
//! The test loads the base model twice (f16 and int8), runs one forward pass over the same
//! layout, and compares the logits of the masked frames: the largest and the mean difference,
//! and the share of (frame, codebook) pairs where the top-1 token is the same.
//!
//!     scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test int8_gpu -- --ignored --nocapture

#![cfg(feature = "cuda-kernels")]

use jeuvoice_gpu::Gpu;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_omnivoice::config::{OmniVoiceConfig, default_cache_root, model_dir};
use jeuvoice_omnivoice::duration::{TrLength, estimate_frames_for};
use jeuvoice_omnivoice::forward::forward;
use jeuvoice_omnivoice::text::{Bpe, build_layout};
use jeuvoice_omnivoice::weights::{OmniVoiceWeights, WeightFormat};

const TEXT: &str = "merhaba dünya";

#[test]
#[ignore = "needs the GPU and the base OmniVoice model"]
fn the_int8_logits_stay_close_to_f16() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for(TEXT, Some("tr"), None, None, 1.0, tr);
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, TEXT, None, Some("tr"), None, &[], 0, frames).unwrap();

    let (f16, _) =
        OmniVoiceWeights::load_cached_with(&gpu, &dir, None, 1.0, &cfg, None, false, WeightFormat::F16, &Default::default(), None).unwrap();
    let (int8, _) =
        OmniVoiceWeights::load_cached_with(&gpu, &dir, None, 1.0, &cfg, None, false, WeightFormat::Int8, &Default::default(), None)
            .unwrap();
    assert_eq!(f16.format, WeightFormat::F16);
    assert_eq!(int8.format, WeightFormat::Int8);
    eprintln!(
        "weights: f16 {} MB, int8 {} MB; activations {} MB",
        f16.weight_bytes / (1024 * 1024),
        int8.weight_bytes / (1024 * 1024),
        f16.activation_bytes / (1024 * 1024)
    );
    assert!(int8.weight_bytes < f16.weight_bytes, "the int8 weights must be smaller");

    let mut run = |w: &OmniVoiceWeights| -> Vec<f32> {
        forward(w, &cfg, &gpu, &blas, &layout.ids, &layout.audio_mask, 1, layout.len, None, None, 0, &mut |_, _, _| {}).unwrap();
        let rows = w.act.logits.rows(0, layout.len);
        gpu.stream().synchronize().unwrap();
        w.arena.download::<f32>(&gpu, &rows).unwrap()
    };
    let a = run(&f16);
    let b = run(&int8);

    let head = cfg.audio_head_rows();
    assert_eq!(a.len(), layout.len * head);
    let mut max = 0.0f32;
    let mut sum = 0.0f64;
    let mut peak = 0.0f32;
    let mut agree = 0usize;
    let mut pairs = 0usize;
    for t in 0..layout.len {
        for c in 0..cfg.num_audio_codebook {
            let base = t * head + c * cfg.audio_vocab_size;
            let row_a = &a[base..base + cfg.audio_vocab_size];
            let row_b = &b[base..base + cfg.audio_vocab_size];
            for (&x, &y) in row_a.iter().zip(row_b) {
                max = max.max((x - y).abs());
                sum += (x - y).abs() as f64;
                peak = peak.max(x.abs());
            }
            let top_a = row_a.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            let top_b = row_b.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
            agree += usize::from(top_a == top_b);
            pairs += 1;
        }
    }
    let mean = sum / (layout.len * head) as f64;
    let share = agree as f64 / pairs as f64;
    eprintln!(
        "logits over {} frames: max |int8 - f16| = {max:.4}, mean = {mean:.5}, peak |logit| = {peak:.2}, top-1 agreement {agree}/{pairs} = {:.1}%",
        layout.len,
        share * 100.0
    );
    // The int8 rounding of the weights moves the logits a little; the top-1 token must stay.
    assert!(share >= 0.95, "the top-1 token agrees on only {:.1}% of the pairs", share * 100.0);
    assert!(mean < (0.05 * peak.max(1.0)) as f64, "the mean logit difference {mean} is large next to the peak {peak}");
}
