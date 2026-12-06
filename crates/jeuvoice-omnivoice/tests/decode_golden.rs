//! The default decode path gives the tokens of 2026-12-06 for a fixed seed.
//!
//! The fixture `tests/data/decode_golden.bin` holds the `[8, T]` ids of the base model rendering
//! "merhaba dünya" with the app's product mode (32 steps, guidance 2.5, t_shift 0.1, position
//! temperature 5.0, seed 42), no prompt, no adapter. It was written by `examples/bench.exe
//! golden` on the commit before the `cfg_steps` knob, so a change of the default path shows up
//! here as a different token.
//!
//! The test needs the GPU and the base OmniVoice checkpoint:
//!
//!     scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --test decode_golden -- --ignored --nocapture

#![cfg(feature = "cuda-kernels")]

use std::path::{Path, PathBuf};

use jeuvoice_gpu::Gpu;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_omnivoice::config::{OmniVoiceConfig, default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params, StepTimes, decode, decode_inpaint_timed};
use jeuvoice_omnivoice::duration::{TrLength, estimate_frames_for};
use jeuvoice_omnivoice::text::{Bpe, build_layout};
use jeuvoice_omnivoice::weights::OmniVoiceWeights;

const TEXT: &str = "merhaba dünya";
const FRAMES: usize = 17;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/decode_golden.json")
}

fn app_params() -> Params {
    Params {
        mode: Mode::Product,
        guidance: 2.5,
        num_step: 32,
        t_shift: 0.1,
        layer_penalty: 5.0,
        position_temperature: 5.0,
        class_temperature: 0.0,
        seed: 42,
        cfg_steps: None,
    }
}

#[test]
#[ignore = "needs the GPU and the base OmniVoice model"]
fn the_default_decode_gives_the_2026_12_06_tokens() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    // No adapter and no cache: the test must not depend on the app data folder.
    let weights = OmniVoiceWeights::load(&gpu, &dir, None, &cfg).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for(TEXT, Some("tr"), None, None, 1.0, tr);
    assert_eq!(frames, FRAMES, "the frame estimate moved");
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, TEXT, None, Some("tr"), None, &[], 0, frames).unwrap();

    let params = app_params();
    assert_eq!(params.cfg_steps, None, "the default path must guide on every step");
    let today = decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &params, &mut |_, _| {}, None).unwrap();

    let want: Vec<i32> = {
        let bytes = std::fs::read(fixture()).unwrap();
        let json: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(json["text"], TEXT, "the fixture is another text");
        assert_eq!(json["frames"].as_u64(), Some(FRAMES as u64), "the fixture is another frame count");
        json["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect()
    };
    assert_eq!(want.len(), 8 * FRAMES, "{}: the fixture is not 8 codebooks of {FRAMES} frames", fixture().display());
    assert_eq!(today.ids, want, "the default decode no longer gives the tokens of 2026-12-06");

    // A range that covers every step is the same path, and the timed decode must agree with the
    // plain one: the sync after each pass may not move a token.
    let full = Params { cfg_steps: Some((0, 32)), ..params };
    let ranged = decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &full, &mut |_, _| {}, None).unwrap();
    assert_eq!(ranged.ids, want, "cfg_steps 0..32 must guide like the default");
    let mut times = StepTimes::default();
    let timed =
        decode_inpaint_timed(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &params, None, &mut |_, _| {}, None, &mut times).unwrap();
    assert_eq!(timed.ids, want, "the timed decode must give the same tokens");
    assert_eq!(times.steps.len(), 32, "one row per step");
    assert!(times.steps.iter().all(|s| s.guided), "every step ran the two rows");
    assert!(times.cond_s() > 0.0 && times.uncond_s() > 0.0, "both passes were timed");
}

#[test]
#[ignore = "needs the GPU and the base OmniVoice model"]
fn a_conditioned_only_step_gives_the_tokens_of_guidance_zero() {
    // The point of `--cfg-steps 4..24`: outside the range a step runs the conditioned row alone.
    // That is the guidance-0 mix, so a decode that skips every step must give exactly the tokens
    // of the same decode with guidance 0 on every step.
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let weights = OmniVoiceWeights::load(&gpu, &dir, None, &cfg).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for(TEXT, Some("tr"), None, None, 1.0, tr);
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, TEXT, None, Some("tr"), None, &[], 0, frames).unwrap();

    let params = app_params();
    let zero = Params { guidance: 0.0, ..params };
    let skipped = Params { cfg_steps: Some((0, 0)), ..params };
    assert!((0..32).all(|step| !skipped.guides(step)), "the empty range guides no step");

    let mut zero_times = StepTimes::default();
    let a =
        decode_inpaint_timed(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &zero, None, &mut |_, _| {}, None, &mut zero_times).unwrap();
    let mut skip_times = StepTimes::default();
    let b = decode_inpaint_timed(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &skipped, None, &mut |_, _| {}, None, &mut skip_times)
        .unwrap();
    assert_eq!(a.ids, b.ids, "a conditioned-only step moved a token");
    assert!(zero_times.steps.iter().all(|s| s.guided && s.uncond_s > 0.0), "guidance 0 still runs both rows");
    assert!(skip_times.steps.iter().all(|s| !s.guided && s.uncond_s == 0.0), "a skipped step launches no second pass");
    assert_eq!(a.len, frames);
    assert!(a.ids.iter().all(|&id| id != cfg.audio_mask_id as i32));
}
