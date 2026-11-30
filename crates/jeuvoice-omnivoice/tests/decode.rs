//! The decode schedule (plan Phase 2, Task 9), against the engine's own counts.
//!
//! `tests/data/text_vectors.json` holds the schedule of the three scripts, computed by the
//! engine's `_get_time_steps` and the `ceil` loop of `_generate_iterative`.

use std::path::PathBuf;

use jeuvoice_omnivoice::decode::{Params, sample_row_with_noise, schedule};

fn vectors() -> serde_json::Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/text_vectors.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("the vectors are valid JSON")
}

#[test]
fn the_schedule_matches_the_engine() {
    let v = vectors();
    let num_step = v["num_step"].as_u64().expect("the step count") as usize;
    let t_shift = v["t_shift"].as_f64().expect("the shift") as f32;
    let params = Params { num_step, t_shift, ..Params::default() };
    for script in v["scripts"].as_array().expect("the scripts") {
        let target_len = script["target_len"].as_u64().expect("the target length") as usize;
        let want: Vec<usize> = script["schedule"]
            .as_array()
            .expect("the schedule")
            .iter()
            .map(|v| v.as_u64().expect("a count") as usize)
            .collect();
        let got = schedule(target_len, 8, &params);
        assert_eq!(got, want, "{}: the schedule", script["id"]);
        assert_eq!(got.iter().sum::<usize>(), target_len * 8, "{}: every pair", script["id"]);
    }
}

#[test]
fn the_shift_gives_the_early_steps_fewer_pairs() {
    let params = Params { num_step: 32, t_shift: 0.1, ..Params::default() };
    let counts = schedule(214, 8, &params);
    assert!(counts[0] < counts[16], "the shifted curve unmask more later: {counts:?}");
    assert_eq!(counts.len(), 32);
}

/// The product sampler with a fixed noise vector checks the top-k filter and Gumbel formula
/// without the engine's unreproducible Philox stream.
#[test]
fn product_sampling_matches_a_fixed_noise_vector() {
    let c: Vec<f32> = (0..20).map(|v| v as f32).collect();
    let u = vec![0.0f32; 20];
    let mask_id = 19usize;
    let mut y = vec![0.0f32; 20];
    let mut noise = vec![0.0f32; 20];
    noise[18] = 0.5;
    let (confidence, token) = sample_row_with_noise(&c, &u, 0.0, mask_id, 1.0, &mut y, &noise);
    // The kept ids are 18 and 17, and the noise is per token id: 18 gets 0.5, 17 gets 0.0.
    // Their noisy values are 18.5 and 17.0.
    assert_eq!(token, 18, "the fixed-noise sample must pick token 18");
    // The normalizer includes the mask id, as in the engine's log_softmax before masking.
    let top = 19.0f32;
    let sum: f32 = c.iter().map(|v| (v - top).exp()).sum();
    let want = 18.0 - (top + sum.ln());
    assert!((confidence - want).abs() < 1e-4, "confidence {confidence} differs from {want}");
}

/// A one-frame target needs eight pairs in 32 steps, so most steps have nothing to unmask.
/// The decode skips the pass of such a step; this proves the schedule can produce it.
#[test]
fn a_short_target_has_zero_count_steps() {
    let params = Params { num_step: 32, t_shift: 0.1, ..Params::default() };
    let counts = schedule(1, 8, &params);
    assert_eq!(counts.iter().sum::<usize>(), 8, "every pair is unmasked once: {counts:?}");
    assert!(counts.contains(&0), "a one-frame target leaves empty steps: {counts:?}");
}
