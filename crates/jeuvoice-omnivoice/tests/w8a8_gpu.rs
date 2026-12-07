//! The W8A8 weights against f16 on the whole model: the logits of one fixed input.
//!
//! The test loads the base model twice (f16 and W8A8) and compares the logits of the masked
//! frames: the largest and the mean difference, and the share of (frame, codebook) pairs where the
//! top-1 token is the same. The W8A8 load reads the SmoothQuant stats of `bench calibrate`, which
//! live next to the weight cache.
//!
//!     scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test w8a8_gpu -- --ignored --nocapture

#![cfg(feature = "cuda-kernels")]

use jeuvoice_gpu::Gpu;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_omnivoice::config::{OmniVoiceConfig, default_cache_root, model_dir};
use jeuvoice_omnivoice::duration::{TrLength, estimate_frames_for};
use jeuvoice_omnivoice::forward::forward;
use jeuvoice_omnivoice::paths::data_models_dir;
use jeuvoice_omnivoice::text::{Bpe, build_layout};
use jeuvoice_omnivoice::weights::{OmniVoiceWeights, WeightFormat};

const TEXT: &str = "merhaba dünya";

#[test]
#[ignore = "needs the GPU and the base OmniVoice model; the stats calibrate when missing"]
fn the_w8a8_logits_stay_close_to_f16() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let models = data_models_dir(None, std::env::var("APPDATA").ok().as_deref()).unwrap();
    let cache = models.parent().map(|p| p.join("weights-cache"));
    // The 8-bit load needs the SmoothQuant stats; the service calibrates them once when the file
    // is missing, so this test also covers the fresh-install path.
    jeuvoice_omnivoice::service::Voice::ensure_smooth_stats(&dir, None, 1.0, cache.as_deref()).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for(TEXT, Some("tr"), None, None, 1.0, tr);
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, TEXT, None, Some("tr"), None, &[], 0, frames).unwrap();

    let (f16, _) = OmniVoiceWeights::load_cached_with(
        &gpu,
        &dir,
        None,
        1.0,
        &cfg,
        cache.as_deref(),
        false,
        WeightFormat::F16,
        &Default::default(),
        None,
    )
    .unwrap();
    let (w8a8, _) = OmniVoiceWeights::load_cached_with(
        &gpu,
        &dir,
        None,
        1.0,
        &cfg,
        cache.as_deref(),
        false,
        WeightFormat::W8A8,
        &Default::default(),
        None,
    )
    .unwrap();
    assert_eq!(f16.format, WeightFormat::F16);
    assert_eq!(w8a8.format, WeightFormat::W8A8);
    eprintln!("weights: f16 {} MB, w8a8 {} MB", f16.weight_bytes / (1024 * 1024), w8a8.weight_bytes / (1024 * 1024));

    let run = |w: &OmniVoiceWeights| -> Vec<f32> {
        forward(w, &cfg, &gpu, &blas, &layout.ids, &layout.audio_mask, 1, layout.len, None, None, 0, &mut |_, _, _| {}).unwrap();
        let rows = w.act.logits.rows(0, layout.len);
        gpu.stream().synchronize().unwrap();
        w.arena.download::<f32>(&gpu, &rows).unwrap()
    };
    let a = run(&f16);
    let b = run(&w8a8);

    let head = cfg.audio_head_rows();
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
    // The shape of the error: a constant factor means a fold is missing, a random spread means
    // the quantization itself is wrong.
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    for (&x, &y) in a.iter().zip(&b) {
        dot += x as f64 * y as f64;
        norm_a += x as f64 * x as f64;
    }
    eprintln!("scale of w8a8 against f16: {:.4}", dot / norm_a.max(1e-9));
    for (x, y) in a.iter().zip(&b).take(5) {
        eprintln!("  f16 {x:.3} w8a8 {y:.3}");
    }
    eprintln!(
        "logits over {} frames: max |w8a8 - f16| = {max:.4}, mean = {mean:.5}, peak |logit| = {peak:.2}, top-1 agreement {agree}/{pairs} = {:.1}%",
        layout.len,
        share * 100.0
    );
    assert!(share >= 0.90, "the top-1 token agrees on only {:.1}% of the pairs", share * 100.0);
}
