//! Where does the batched decode part from the single one? A diagnostic, not a test.

#![cfg(feature = "cuda-kernels")]

use jeuvoice_gpu::Gpu;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_omnivoice::config::{OmniVoiceConfig, default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params, decode, decode_many};
use jeuvoice_omnivoice::duration::{TrLength, estimate_frames_for};
use jeuvoice_omnivoice::text::{Bpe, build_layout};
use jeuvoice_omnivoice::weights::OmniVoiceWeights;

#[test]
#[ignore = "diagnostic"]
fn where_does_the_batch_part() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let (weights, _) = OmniVoiceWeights::load_cached(&gpu, &dir, None, 1.0, &cfg, None, false).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for("merhaba dünya", Some("tr"), None, None, 1.0, tr);
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, "merhaba dünya", None, Some("tr"), None, &[], 0, frames)
            .unwrap();
    let params = |seed: u64, steps: usize| Params {
        mode: Mode::Product,
        guidance: 2.5,
        num_step: steps,
        t_shift: 0.1,
        layer_penalty: 5.0,
        position_temperature: 5.0,
        class_temperature: 0.0,
        seed,
        cfg_steps: None,
    };
    for steps in [1usize, 2, 3, 4, 6, 8, 12, 16, 24, 32] {
        let one = decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &params(1, steps), &mut |_, _| {}, None).unwrap();
        let bat =
            decode_many(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &params(1, steps), &[1, 101, 2001], None, &mut |_, _| {}, None)
                .unwrap();
        let diff = one.ids.iter().zip(&bat[0].ids).filter(|(a, b)| a != b).count();
        let masked = one.ids.iter().filter(|&&v| v == cfg.audio_mask_id as i32).count();
        eprintln!("{steps:2} steps: {diff:3} of {} differ ({masked} still masked)", one.ids.len());
    }
}
