//! The LoRA merge and the adapter names (plan Phase 2, Task 6). No GPU needed.

use jeuvoice_omnivoice::lora::{AdapterScale, base_name, check_adapter, interpolate_into, merge_into, other_half, replaced_name, scale_of};

/// A 2x2 merge that a reader can check by hand.
#[test]
fn merging_the_lora_into_a_2x2_matrix() {
    // W = I, A = [1, 2] (r = 1, in = 2), B = [3, 4] (out = 2, r = 1), scale 2.
    let mut w = vec![1.0, 0.0, 0.0, 1.0];
    let a = vec![1.0, 2.0];
    let b = vec![3.0, 4.0];
    merge_into(&mut w, &a, &b, 2, 2, 1, 2.0);
    // B·A = [[3, 6], [4, 8]], times 2 is [[6, 12], [8, 16]].
    assert_eq!(w, vec![7.0, 12.0, 8.0, 17.0]);
}

#[test]
fn a_rank_two_merge_with_a_bias_like_second_row() {
    // out = 2, in = 3, r = 2: B·A with distinct values, so a wrong index order shows.
    let mut w = vec![0.0; 6];
    let a = vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0]; // A = [[1,0,1],[0,1,1]]
    let b = vec![1.0, 10.0, 5.0, 5.0]; // B = [[1,10],[5,5]]
    merge_into(&mut w, &a, &b, 2, 3, 2, 1.0);
    // Row 0: 1·[1,0,1] + 10·[0,1,1] = [1, 10, 11]. Row 1: 5·[1,0,1] + 5·[0,1,1] = [5, 5, 10].
    assert_eq!(w, vec![1.0, 10.0, 11.0, 5.0, 5.0, 10.0]);
}

#[test]
fn a_zero_b_block_leaves_the_weight_alone() {
    let mut w = vec![0.5, -0.5, 1.0, 2.0];
    let before = w.clone();
    merge_into(&mut w, &[1.0, 1.0], &[0.0, 0.0], 2, 2, 1, 2.0);
    assert_eq!(w, before);
}

#[test]
fn the_scale_is_alpha_over_r() {
    assert_eq!(scale_of(64.0, 32), 2.0);
    assert_eq!(scale_of(16.0, 16), 1.0);
    let r = std::panic::catch_unwind(|| scale_of(8.0, 0));
    assert!(r.is_err(), "r = 0 must panic with a message");
}

#[test]
fn adapter_names_map_to_the_base_names() {
    let key = "base_model.model.llm.layers.3.mlp.down_proj.lora_A.weight";
    assert_eq!(base_name(key).unwrap(), "llm.layers.3.mlp.down_proj.weight");
    assert_eq!(other_half(key).unwrap(), "base_model.model.llm.layers.3.mlp.down_proj.lora_B.weight");
    let b = "base_model.model.llm.layers.0.self_attn.q_proj.lora_B.weight";
    assert_eq!(base_name(b).unwrap(), "llm.layers.0.self_attn.q_proj.weight");
    assert_eq!(other_half(b).unwrap(), "base_model.model.llm.layers.0.self_attn.q_proj.lora_A.weight");

    // A tensors that are not LoRA halves.
    assert!(base_name("base_model.model.audio_embeddings.weight").is_none());
    assert!(base_name("llm.layers.0.self_attn.q_proj.weight").is_none());
    assert!(other_half("base_model.model.audio_heads.weight").is_none());
}

#[test]
fn the_two_modules_to_save_tables_replace_the_base_ones() {
    assert_eq!(replaced_name("base_model.model.audio_embeddings.weight").unwrap(), "audio_embeddings.weight");
    assert_eq!(replaced_name("base_model.model.audio_heads.weight").unwrap(), "audio_heads.weight");
    assert!(replaced_name("base_model.model.llm.layers.0.mlp.up_proj.lora_A.weight").is_none());
    assert!(replaced_name("base_model.model.llm.embed_tokens.weight").is_none());
}

/// A two-layer toy model: the two replaced tables and the seven LoRA pairs of each layer.
type ToyTensors = Vec<(String, Vec<usize>)>;

fn toy() -> (ToyTensors, ToyTensors) {
    let mut base = vec![
        ("llm.embed_tokens.weight".to_string(), vec![100, 8]),
        ("llm.norm.weight".to_string(), vec![8]),
        ("audio_embeddings.weight".to_string(), vec![20, 8]),
        ("audio_heads.weight".to_string(), vec![20, 8]),
    ];
    let mut adapter = vec![
        ("base_model.model.audio_embeddings.weight".to_string(), vec![20, 8]),
        ("base_model.model.audio_heads.weight".to_string(), vec![20, 8]),
    ];
    let modules =
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
    for layer in 0..2 {
        for module in modules {
            base.push((format!("llm.layers.{layer}.{module}.weight"), vec![16, 8]));
            adapter.push((format!("base_model.model.llm.layers.{layer}.{module}.lora_A.weight"), vec![2, 8]));
            adapter.push((format!("base_model.model.llm.layers.{layer}.{module}.lora_B.weight"), vec![16, 2]));
        }
    }
    (base, adapter)
}

fn drop_key(adapter: &mut Vec<(String, Vec<usize>)>, key: &str) {
    adapter.retain(|(name, _)| name != key);
}

#[test]
fn a_complete_adapter_passes_the_preflight() {
    let (base, adapter) = toy();
    check_adapter(&base, &adapter).unwrap();
}

#[test]
fn a_missing_lora_a_or_b_is_an_error() {
    let (base, mut adapter) = toy();
    drop_key(&mut adapter, "base_model.model.llm.layers.1.mlp.up_proj.lora_A.weight");
    let e = check_adapter(&base, &adapter).unwrap_err().to_string();
    assert!(e.contains("lora_A"), "{e}");

    let (base, mut adapter) = toy();
    drop_key(&mut adapter, "base_model.model.llm.layers.0.self_attn.q_proj.lora_B.weight");
    let e = check_adapter(&base, &adapter).unwrap_err().to_string();
    assert!(e.contains("lora_B"), "{e}");
}

#[test]
fn a_missing_replacement_table_is_an_error() {
    for key in ["base_model.model.audio_embeddings.weight", "base_model.model.audio_heads.weight"] {
        let (base, mut adapter) = toy();
        drop_key(&mut adapter, key);
        let e = check_adapter(&base, &adapter).unwrap_err().to_string();
        assert!(e.contains("audio_"), "{e}");
    }
}

#[test]
fn a_replacement_of_the_wrong_shape_is_an_error() {
    let (base, mut adapter) = toy();
    for (name, shape) in adapter.iter_mut() {
        if name.ends_with("audio_heads.weight") {
            *shape = vec![160, 1]; // the same element count, the wrong shape
        }
    }
    assert!(check_adapter(&base, &adapter).is_err());
}

#[test]
fn a_zero_rank_is_an_error() {
    let (base, mut adapter) = toy();
    for (name, shape) in adapter.iter_mut() {
        if name.ends_with("lora_A.weight") {
            shape[0] = 0;
        }
        if name.ends_with("lora_B.weight") {
            shape[1] = 0;
        }
    }
    let e = check_adapter(&base, &adapter).unwrap_err().to_string();
    assert!(e.contains("rank 0"), "{e}");
}

#[test]
fn an_adapter_key_without_a_base_tensor_is_an_error() {
    let (base, mut adapter) = toy();
    adapter.push(("base_model.model.llm.layers.9.mlp.up_proj.lora_A.weight".to_string(), vec![2, 8]));
    adapter.push(("base_model.model.llm.layers.9.mlp.up_proj.lora_B.weight".to_string(), vec![16, 2]));
    let e = check_adapter(&base, &adapter).unwrap_err().to_string();
    assert!(e.contains("layers.9"), "{e}");

    let (base, mut adapter) = toy();
    adapter.push(("base_model.model.something.else".to_string(), vec![1]));
    assert!(check_adapter(&base, &adapter).is_err());
}

// -- The adapter strength (LoRA scale) of a preset --

/// The strength multiplies the LoRA factor only: `alpha / r` at strength 1.0 is today's merge.
#[test]
fn a_strength_of_one_keeps_todays_lora_factor() {
    let (a, b) = (vec![0.25f32, -0.5, 0.75], vec![1.5f32, -2.5]);
    let (mut plain, mut scaled) = (vec![0.5f32, -1.0, 2.0, 3.0, -4.0, 5.0], vec![0.5f32, -1.0, 2.0, 3.0, -4.0, 5.0]);
    merge_into(&mut plain, &a, &b, 2, 3, 1, scale_of(64.0, 32));
    merge_into(&mut scaled, &a, &b, 2, 3, 1, AdapterScale::new(64.0, 32, 1.0).factor);
    assert_eq!(plain, scaled, "strength 1.0 must give the same bits as today");

    // The factor of a strength: alpha / r times the strength.
    assert_eq!(AdapterScale::new(64.0, 32, 1.0).factor, 2.0);
    assert_eq!(AdapterScale::new(64.0, 32, 1.15).factor, 2.3);
    assert_eq!(AdapterScale::new(64.0, 32, 0.0).factor, 0.0);
}

/// Strength 0 drops the fine-tune and leaves the base weights.
#[test]
fn a_strength_of_zero_gives_the_base_weights() {
    let base = vec![1.0f32, 2.0, 3.0, 4.0];
    let mut w = base.clone();
    merge_into(&mut w, &[1.0, 2.0], &[3.0, 4.0], 2, 2, 1, AdapterScale::new(64.0, 32, 0.0).factor);
    assert_eq!(w, base);

    let trained = vec![9.0f32, -1.0, 0.5, 2.0];
    let mut w = base.clone();
    interpolate_into(&mut w, &trained, AdapterScale::new(64.0, 32, 0.0).strength);
    assert_eq!(w, base);
}

/// Strength 2 doubles the delta over the base.
#[test]
fn a_strength_of_two_doubles_the_lora_delta() {
    let base = vec![0.5f32, -1.0, 2.0, 3.0];
    let (a, b) = (vec![0.25f32, -0.5], vec![1.5f32, -2.5]);
    let mut one = base.clone();
    merge_into(&mut one, &a, &b, 2, 2, 1, AdapterScale::new(64.0, 32, 1.0).factor);
    let mut two = base.clone();
    merge_into(&mut two, &a, &b, 2, 2, 1, AdapterScale::new(64.0, 32, 2.0).factor);
    for i in 0..base.len() {
        let delta = one[i] - base[i];
        assert!((two[i] - base[i] - 2.0 * delta).abs() < 1e-6, "value {i}: {} against {}", two[i], base[i] + 2.0 * delta);
    }
}

/// The `modules_to_save` tables have no low-rank delta, so they are interpolated:
/// `base + strength · (trained - base)`. Strength 1.0 is the trained table, bit for bit.
#[test]
fn the_saved_tables_are_interpolated() {
    let base = vec![1.0f32, 2.0, 3.0];
    let trained = vec![3.0f32, 2.0, 1.0];

    let mut w = base.clone();
    interpolate_into(&mut w, &trained, 1.0);
    assert_eq!(w, trained, "strength 1.0 replaces the table exactly as today");

    let mut w = base.clone();
    interpolate_into(&mut w, &trained, 0.5);
    assert_eq!(w, vec![2.0, 2.0, 2.0]);

    let mut w = base.clone();
    interpolate_into(&mut w, &trained, 1.5);
    assert_eq!(w, vec![4.0, 2.0, 0.0], "above 1.0 goes past the trained table");

    // A length mismatch is a broken adapter, not user input.
    let r = std::panic::catch_unwind(|| {
        let mut w = vec![0.0f32];
        let trained = vec![1.0f32, 2.0];
        interpolate_into(&mut w, &trained, 1.0);
    });
    assert!(r.is_err(), "a table of the wrong length must panic");
}

/// The tr3 adapter on this machine, through `JEUVOICE_TR3_ADAPTER` or the tts_lab folder.
fn tr3_adapter_dir() -> Option<std::path::PathBuf> {
    let dir = match std::env::var("JEUVOICE_TR3_ADAPTER") {
        Ok(dir) => std::path::PathBuf::from(dir),
        Err(_) => std::path::PathBuf::from(r"D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3\checkpoint-10000"),
    };
    (dir.join("adapter_config.json").is_file() && dir.join("adapter_model.safetensors").is_file()).then_some(dir)
}

/// A real `modules_to_save` table of the tr3 adapter goes through the interpolation.
///
/// The base values are zeros here, so the three strengths are easy to check: 0 is zeros,
/// 1.0 is the trained table bit for bit, and 2.0 is twice the table.
#[test]
#[ignore = "needs the tr3 adapter from tts_lab: set JEUVOICE_TR3_ADAPTER"]
fn a_real_tr3_table_interpolates() {
    let dir = tr3_adapter_dir().expect("set JEUVOICE_TR3_ADAPTER to the tr3 adapter folder");
    let idx = jeuvoice_omnivoice::TensorIndex::open(&dir.join("adapter_model.safetensors")).unwrap();
    let key = "base_model.model.audio_heads.weight";
    let trained = idx.read_f32(key).unwrap();
    assert!(!trained.is_empty(), "{key} has no values");
    let zeros = vec![0.0f32; trained.len()];

    let mut at_one = zeros.clone();
    interpolate_into(&mut at_one, &trained, 1.0);
    assert_eq!(at_one, trained, "strength 1.0 is the trained table");

    let mut at_zero = zeros.clone();
    interpolate_into(&mut at_zero, &trained, 0.0);
    assert_eq!(at_zero, zeros);

    let mut at_two = zeros.clone();
    interpolate_into(&mut at_two, &trained, 2.0);
    for (i, (&two, &one)) in at_two.iter().zip(&trained).enumerate() {
        assert!((two - 2.0 * one).abs() < 1e-5, "value {i}: {two} against {}", 2.0 * one);
    }
    eprintln!("the tr3 {key} holds {} values", trained.len());
}
