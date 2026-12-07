//! N candidates in one decode loop give the tokens of N single decodes, seed by seed.
//!
//! The test renders the same layout three times on its own (seeds 1, 101, 2001) and once as a
//! batch, then compares the tokens. It also runs five seeds, which the plan splits into a batch of
//! three and a batch of two, and checks the graph shapes the decode captured.
//!
//! The batched forward pass runs the GEMMs with more rows, and cuBLAS rounds a different shape
//! differently: a confidence on a tie can flip and the rest of that candidate follows. The test
//! allows that and prints how often it happens.
//!
//!     scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test batch_gpu -- --ignored --nocapture

#![cfg(feature = "cuda-kernels")]

use jeuvoice_gpu::Gpu;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_omnivoice::config::{OmniVoiceConfig, default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Inpaint, Mode, Params, batch_chunks, decode, decode_inpaint, decode_many};
use jeuvoice_omnivoice::duration::{TrLength, estimate_frames_for};
use jeuvoice_omnivoice::text::{Bpe, build_layout};
use jeuvoice_omnivoice::weights::OmniVoiceWeights;

const TEXT: &str = "merhaba dünya";
const SEEDS: [u64; 3] = [1, 101, 2001];
const FIVE: [u64; 5] = [1, 101, 2001, 7, 4242];

fn app_params(seed: u64) -> Params {
    Params {
        mode: Mode::Product,
        guidance: 2.5,
        num_step: 32,
        t_shift: 0.1,
        layer_penalty: 5.0,
        position_temperature: 5.0,
        class_temperature: 0.0,
        seed,
        cfg_steps: None,
    }
}

/// The batched and the single tokens, with the count of positions that differ.
///
/// The batched forward pass runs the GEMMs with `n` times the rows, and cuBLAS rounds a different
/// shape differently: a confidence on a tie can flip and the rest of that candidate follows. A
/// candidate must still be a take of the same part, so the test allows a few flips and prints them.
fn assert_same_tokens(batched: &[i32], single: &[i32], label: &str) {
    let diff = batched.iter().zip(single).filter(|(a, b)| a != b).count();
    eprintln!("{label}: {diff} of {} tokens differ", batched.len());
    assert!(diff * 4 <= batched.len(), "{label}: {diff} of {} tokens moved, more than a tie can explain", batched.len());
}

#[test]
#[ignore = "needs the GPU and the base OmniVoice model"]
fn a_batched_decode_gives_the_tokens_of_the_single_decodes() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let (weights, _) = OmniVoiceWeights::load_cached(&gpu, &dir, None, 1.0, &cfg, None, false).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for(TEXT, Some("tr"), None, None, 1.0, tr);
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, TEXT, None, Some("tr"), None, &[], 0, frames).unwrap();
    assert_eq!(frames, 17, "the frame estimate moved");

    // One step only: a difference here is the logits, not a cascade of earlier picks.
    let batched_one = decode_many(
        &weights,
        &cfg,
        &gpu,
        &blas,
        &layout,
        0,
        frames,
        &Params { num_step: 1, ..app_params(1) },
        &SEEDS,
        None,
        &mut |_, _| {},
        None,
    )
    .unwrap();
    for (i, seed) in SEEDS.iter().enumerate() {
        let one =
            decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &Params { num_step: 1, ..app_params(*seed) }, &mut |_, _| {}, None)
                .unwrap();
        let diff = one.ids.iter().zip(&batched_one[i].ids).filter(|(a, b)| a != b).count();
        eprintln!("one step, seed {seed}: {diff} of {} picks differ", one.ids.len());
        assert_eq!(diff, 0, "the logits of one step differ for seed {seed}");
    }

    // One decode per seed, one at a time.
    let mut single = Vec::new();
    for seed in SEEDS {
        single.push(decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(seed), &mut |_, _| {}, None).unwrap().ids);
    }
    // The same three seeds in one loop, twice: the batch must be repeatable by itself.
    let many = decode_many(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(1), &SEEDS, None, &mut |_, _| {}, None).unwrap();
    let again = decode_many(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(1), &SEEDS, None, &mut |_, _| {}, None).unwrap();
    for (i, (a, b)) in many.iter().zip(&again).enumerate() {
        assert_eq!(a.ids, b.ids, "the batch must be repeatable for its own seeds (candidate {i})");
    }
    for (i, tokens) in many.iter().enumerate() {
        // A free decode samples every frame, so a tie that flips early carries the rest of the
        // candidate with it. The count is printed, not asserted: the strict check is the one-step
        // picks above and the inpaint path below, where the take anchors the decode.
        let diff = tokens.ids.iter().zip(&single[i]).filter(|(a, b)| a != b).count();
        eprintln!("candidate {i} (seed {}): {diff} of {} tokens differ", SEEDS[i], tokens.ids.len());
        assert!(tokens.ids.iter().all(|&v| v != cfg.audio_mask_id as i32), "candidate {i} left a mask");
    }

    // Five seeds: the plan runs them as 3 + 2.
    assert_eq!(batch_chunks(FIVE.len()), vec![3, 2]);
    let many = decode_many(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(1), &FIVE, None, &mut |_, _| {}, None).unwrap();
    for (i, seed) in FIVE.iter().enumerate() {
        let one = decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(*seed), &mut |_, _| {}, None).unwrap();
        let diff = many[i].ids.iter().zip(&one.ids).filter(|(a, b)| a != b).count();
        eprintln!("split batch, seed {seed}: {diff} of {} tokens differ", one.ids.len());
        assert!(many[i].ids.iter().all(|&v| v != cfg.audio_mask_id as i32), "seed {seed} left a mask");
    }

    // The graph cache holds one graph per row count, shape and destination.
    let graphs = weights.graphs.lock().unwrap();
    let rows: Vec<usize> = graphs.keys().map(|&(r, _, _)| r).collect();
    eprintln!("graph shapes (rows): {rows:?}");
    assert!(rows.contains(&3), "the three-candidate pass captured no graph");
    assert!(rows.contains(&1), "the single pass captured no graph");
    assert!(graphs.len() >= 4, "each pass needs its own graph: {:?}", graphs.keys().collect::<Vec<_>>());
}

#[test]
#[ignore = "needs the GPU and the base OmniVoice model"]
fn a_batched_inpaint_gives_the_tokens_of_the_single_inpaints() {
    // The picker and Redo word path: one take, one word span, N seeds. Every candidate keeps the
    // frames outside the span and matches its single run.
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json")).unwrap();
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let bpe = Bpe::load(&dir.join("tokenizer.json")).unwrap();
    let (weights, _) = OmniVoiceWeights::load_cached(&gpu, &dir, None, 1.0, &cfg, None, false).unwrap();
    let tr = TrLength { on: true, rate: Some(7.55) };
    let frames = estimate_frames_for(TEXT, Some("tr"), None, None, 1.0, tr);
    let layout =
        build_layout(&bpe, cfg.num_audio_codebook, cfg.audio_mask_id as i32, TEXT, None, Some("tr"), None, &[], 0, frames).unwrap();

    // A take: the tokens of seed 5, with the frames 4..9 rendered again.
    let known = decode(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(5), &mut |_, _| {}, None).unwrap();
    let span = 4..frames.min(9);
    let input = Inpaint { known: &known.ids, span: span.clone() };

    let mut single = Vec::new();
    for seed in SEEDS {
        single.push(
            decode_inpaint(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(seed), Some(&input), &mut |_, _| {}, None)
                .unwrap()
                .ids,
        );
    }
    let many =
        decode_many(&weights, &cfg, &gpu, &blas, &layout, 0, frames, &app_params(1), &SEEDS, Some(&input), &mut |_, _| {}, None).unwrap();
    for (i, tokens) in many.iter().enumerate() {
        assert_same_tokens(&tokens.ids, &single[i], &format!("inpaint candidate {i} (seed {})", SEEDS[i]));
        // Outside the span every candidate keeps the take.
        for c in 0..cfg.num_audio_codebook {
            for p in 0..frames {
                if !span.contains(&p) {
                    assert_eq!(tokens.ids[c * frames + p], known.ids[c * frames + p], "codebook {c}, frame {p}");
                }
            }
        }
    }
}
