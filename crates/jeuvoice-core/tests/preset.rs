//! Preset tests: JSON round trip, one-time default install.

use std::fs;

use jeuvoice_core::preset::{
    AdapterRef, ModelRef, Preset, PresetKind, default_preset, install_default_presets, list_presets, save_preset,
};

fn clone_preset() -> Preset {
    Preset {
        name: "klon".into(),
        kind: PresetKind::Clone,
        ref_audio: Some("ref.wav".into()),
        ref_text: Some("Bugün size kısa bir hikâye anlatacağım.".into()),
        ref_prompt: None,
        seed: 1,
        instruct: None,
        model: ModelRef {
            base: "k2-fsa/OmniVoice".into(),
            adapter: AdapterRef::HfRepo { repo: "emirbakid/jeuvoice-omnivoice-tr2".into(), subfolder: "checkpoint-6000".into() },
        },
        guidance: 2.5,
        pause: 0.1,
        para_pause: 0.3,
        num_step: 32,
        speed: 1.0,
        pitch_shift: 0.0,
        variety: 0.0,
        tr_rate: None,
        adapter_scale: None,
    }
}

#[test]
fn preset_json_round_trip() {
    let seed = Preset {
        name: "tohum".into(),
        kind: PresetKind::Seed,
        ref_audio: None,
        ref_text: None,
        seed: 42,
        instruct: Some("warm, young".into()),
        model: ModelRef { base: "k2-fsa/OmniVoice".into(), adapter: AdapterRef::Local { dir: "D:/ckpt".into() } },
        ..clone_preset()
    };
    for p in [clone_preset(), seed, default_preset()] {
        let json = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<Preset>(&json).unwrap(), p);
    }
    // No adapter serializes too.
    let mut plain = clone_preset();
    plain.model.adapter = AdapterRef::None;
    let json = serde_json::to_string(&plain).unwrap();
    assert_eq!(serde_json::from_str::<Preset>(&json).unwrap(), plain);
}

#[test]
fn default_preset_matches_the_chosen_sound() {
    let p = default_preset();
    assert_eq!(p.name, "Sami");
    assert_eq!(p.kind, PresetKind::Clone);
    assert_eq!(
        p.model.adapter,
        AdapterRef::HfRepo {
            repo: jeuvoice_core::preset::BURST1_ADAPTER_REPO.into(),
            subfolder: String::new()
        }
    );
    assert_eq!(jeuvoice_core::preset::BURST1_ADAPTER_REPO, "emirbakid/jeuvoice-omnivoice-tr3-burst1");
    assert_eq!(p.adapter_scale, Some(1.0), "the combined adapter renders as trained");
    assert_eq!(p.adapter_strength(), 1.0);
    assert_eq!((p.guidance, p.pause, p.para_pause, p.num_step, p.speed), (2.5, 0.1, 0.3, 32, 1.0));
}

/// A preset that names tr2 still loads: the repo and its checkpoint subfolder are plain data.
#[test]
fn a_tr2_preset_still_loads() {
    let mut p = clone_preset();
    p.adapter_scale = Some(1.0);
    let json = serde_json::to_value(&p).unwrap();
    let back: Preset = serde_json::from_value(json).unwrap();
    assert_eq!(
        back.model.adapter,
        AdapterRef::HfRepo { repo: "emirbakid/jeuvoice-omnivoice-tr2".into(), subfolder: "checkpoint-6000".into() }
    );
    assert_eq!(back.adapter_strength(), 1.0);
}

/// An old preset file has no `adapter_scale`: the adapter then applies as trained.
#[test]
fn an_old_preset_reads_the_adapter_at_full_strength() {
    let mut old = serde_json::to_value(default_preset()).unwrap();
    old.as_object_mut().unwrap().remove("adapter_scale");
    let parsed: Preset = serde_json::from_value(old).unwrap();
    assert_eq!(parsed.adapter_scale, None);
    assert_eq!(parsed.adapter_strength(), 1.0);
}

/// The shipped Sami asset matches the built-in preset: the combined adapter from Hugging Face.
#[test]
fn the_shipped_sami_preset_names_the_combined_adapter() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/presets/Sami/preset.json");
    let p: Preset = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(
        p.model.adapter,
        AdapterRef::HfRepo {
            repo: jeuvoice_core::preset::BURST1_ADAPTER_REPO.into(),
            subfolder: String::new()
        }
    );
    assert_eq!(p.adapter_scale, Some(1.0));
    assert_eq!(p.adapter_strength(), 1.0);
    assert_eq!(p.name, default_preset().name);
}

/// tr3 at 1.15 stays a selectable preset next to the new default.
#[test]
fn the_shipped_tr3_preset_stays_selectable_at_1_15() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/presets/tr3/preset.json");
    let p: Preset = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    assert_eq!(
        p.model.adapter,
        AdapterRef::HfRepo { repo: "emirbakid/jeuvoice-omnivoice-tr3".into(), subfolder: String::new() }
    );
    assert_eq!(p.adapter_scale, Some(1.15));
    assert_eq!(p.adapter_strength(), 1.15);
    assert_eq!(p.name, "tr3");
}

#[test]
fn the_adapter_scale_round_trips() {
    let p = Preset { adapter_scale: Some(0.0), ..default_preset() };
    let json = serde_json::to_value(&p).unwrap();
    assert_eq!(json["adapter_scale"].as_f64().unwrap(), 0.0);
    let back: Preset = serde_json::from_value(json).unwrap();
    assert_eq!(back.adapter_scale, Some(0.0));
    assert_eq!(back.adapter_strength(), 0.0);
}

#[test]
fn install_default_presets_copies_once_and_keeps_user_edits() {
    let tmp = tempfile::tempdir().unwrap();
    let assets = tmp.path().join("assets");
    let presets = tmp.path().join("presets");
    // Fake app assets with one preset.
    fs::create_dir_all(assets.join("presets").join("Sami")).unwrap();
    let wav = tmp.path().join("ref.wav");
    fs::write(&wav, b"RIFFfake").unwrap();
    save_preset(&assets.join("presets"), &default_preset(), Some(&wav)).unwrap();

    install_default_presets(&assets, &presets).unwrap();
    assert_eq!(list_presets(&presets).len(), 1);
    assert_eq!(list_presets(&presets)[0].name, "Sami");
    assert!(presets.join("Sami").join("ref.wav").exists());

    // The user edits the preset; installing again keeps the edit.
    let mut edited = default_preset();
    edited.guidance = 3.0;
    save_preset(&presets, &edited, None).unwrap();
    install_default_presets(&assets, &presets).unwrap();
    assert_eq!(list_presets(&presets)[0].guidance, 3.0);
    // Broken files are skipped, not fatal.
    fs::create_dir_all(presets.join("bozuk")).unwrap();
    fs::write(presets.join("bozuk").join("preset.json"), b"{ nope").unwrap();
    assert_eq!(list_presets(&presets).len(), 1);
}

// -- Sami, the built-in voice --

use jeuvoice_core::preset::{PresetDeleteError, canonical_preset_name, delete_preset, migrate_legacy_builtin};

#[test]
fn the_builtin_voice_is_sami() {
    assert_eq!(default_preset().name, "Sami");
    assert_eq!(canonical_preset_name("ses_0007"), "Sami");
    assert_eq!(canonical_preset_name("Ece"), "Ece");
}

#[test]
fn an_old_install_moves_to_sami() {
    let tmp = tempfile::tempdir().unwrap();
    let wav = tmp.path().join("clip.wav");
    fs::write(&wav, b"RIFF").unwrap();
    let old = Preset { name: "ses_0007".into(), ..default_preset() };
    save_preset(tmp.path(), &old, Some(&wav)).unwrap();
    assert!(migrate_legacy_builtin(tmp.path()).unwrap());
    let names: Vec<String> = list_presets(tmp.path()).into_iter().map(|p| p.name).collect();
    assert_eq!(names, vec!["Sami".to_string()]);
    assert!(tmp.path().join("Sami").join("ref.wav").is_file());
    assert!(!tmp.path().join("ses_0007").exists());
}

#[test]
fn both_folders_stay_when_sami_exists() {
    let tmp = tempfile::tempdir().unwrap();
    save_preset(tmp.path(), &Preset { name: "ses_0007".into(), seed: 7, ..default_preset() }, None).unwrap();
    save_preset(tmp.path(), &Preset { name: "Sami".into(), seed: 9, ..default_preset() }, None).unwrap();
    let before_old = fs::read(tmp.path().join("ses_0007").join("preset.json")).unwrap();
    let before_new = fs::read(tmp.path().join("Sami").join("preset.json")).unwrap();
    assert!(!migrate_legacy_builtin(tmp.path()).unwrap());
    assert_eq!(fs::read(tmp.path().join("ses_0007").join("preset.json")).unwrap(), before_old);
    assert_eq!(fs::read(tmp.path().join("Sami").join("preset.json")).unwrap(), before_new);
}

#[test]
fn sami_cannot_be_deleted() {
    let tmp = tempfile::tempdir().unwrap();
    save_preset(tmp.path(), &default_preset(), None).unwrap();
    assert!(matches!(delete_preset(tmp.path(), "Sami"), Err(PresetDeleteError::Builtin)));
    assert!(tmp.path().join("Sami").join("preset.json").is_file());
}

#[test]
fn delete_removes_the_folder() {
    let tmp = tempfile::tempdir().unwrap();
    save_preset(tmp.path(), &Preset { name: "Ece".into(), ..default_preset() }, None).unwrap();
    assert!(delete_preset(tmp.path(), "Ece").is_ok());
    assert!(!tmp.path().join("Ece").exists());
    assert!(matches!(delete_preset(tmp.path(), "Ece"), Err(PresetDeleteError::Missing)));
}

#[test]
fn delete_never_leaves_the_presets_folder() {
    let tmp = tempfile::tempdir().unwrap();
    let presets = tmp.path().join("presets");
    let outside = tmp.path().join("outside");
    save_preset(tmp.path(), &Preset { name: "outside".into(), ..default_preset() }, None).unwrap();
    fs::create_dir_all(&presets).unwrap();
    for name in ["../outside", r"..\outside", outside.to_str().unwrap()] {
        assert!(delete_preset(&presets, name).is_err(), "{name} is refused");
    }
    assert!(outside.join("preset.json").is_file(), "the folder outside stays");
}

#[test]
fn an_old_preset_without_shape_settings_loads_with_none() {
    let mut json = serde_json::to_value(default_preset()).unwrap();
    let map = json.as_object_mut().unwrap();
    map.remove("pitch_shift");
    map.remove("variety");
    let p: Preset = serde_json::from_value(json).unwrap();
    assert_eq!((p.pitch_shift, p.variety), (0.0, 0.0));
}

#[test]
fn the_engine_gets_the_shape_settings() {
    let p = Preset { pitch_shift: -3.0, variety: 0.4, ..default_preset() };
    let json = jeuvoice_core::preset::to_engine_json(&p, None, None);
    assert_eq!(json["pitch_shift"], -3.0);
    assert_eq!(json["variety"].as_f64().unwrap() as f32, 0.4);
}

#[test]
fn the_tr_rate_round_trips_and_an_old_preset_reads_none() {
    let p = Preset { tr_rate: Some(8.2), ..default_preset() };
    let json = serde_json::to_value(&p).unwrap();
    assert_eq!(json["tr_rate"].as_f64().unwrap() as f32, 8.2);
    let back: Preset = serde_json::from_value(json).unwrap();
    assert_eq!(back.tr_rate, Some(8.2));
    let mut old = serde_json::to_value(default_preset()).unwrap();
    old.as_object_mut().unwrap().remove("tr_rate");
    let parsed: Preset = serde_json::from_value(old).unwrap();
    assert_eq!(parsed.tr_rate, None);
    let wire = jeuvoice_core::preset::to_engine_json(&p, None, None);
    assert_eq!(wire["tr_rate"].as_f64().unwrap() as f32, 8.2);
}
