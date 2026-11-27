//! Local training data preparation: the Rust port of the engine's `/prep/*` and
//! `/fetch_adapter` calls.
//!
//! The Train tab sends these jobs to the Python engine today. Phase 5 keeps the trait and
//! the calls, and the local engine answers them from here, so no tab changes. Everything
//! below is `jeuvoice_core::train_prep` plus the app's own job shapes
//! ([`jeuvoice_engine_client::PrepClip`]).
//!
//! The P5 follow-up overrides `EngineApi::prep_clean`, `EngineApi::prep_hf`,
//! `EngineApi::prep_manifest` and `EngineApi::fetch_adapter` with these calls and wraps each
//! in a job, as the Python engine does.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use jeuvoice_core::train_prep as prep;
use jeuvoice_engine_client::PrepClip;

/// Clean the clips of a `/prep/clean` request. Answers the engine's clip list.
pub fn clean(clips: &[prep::ClipSpec], out_dir: &Path) -> Result<Vec<PrepClip>, String> {
    prep::prep_clean(clips, out_dir).map(|clips| clips.into_iter().map(to_prep_clip).collect()).map_err(|e| e.to_string())
}

/// Write `train.jsonl` and `dev.jsonl` from the cleaned clips. Answers `(train, dev)`.
pub fn manifest(
    clips: &[PrepClip],
    sources: &[(String, u32)],
    dev_ratio: f64,
    out_dir: &Path,
) -> Result<(usize, usize), String> {
    let clips: Vec<prep::ManifestClip> = clips
        .iter()
        .map(|c| prep::ManifestClip {
            id: c.id.clone(),
            audio: c.audio.clone(),
            text: c.text.clone(),
            // The engine's `PrepClip` carries no source, so every app row has weight 1.
            source: None,
            excluded: c.excluded.clone(),
        })
        .collect();
    prep::prep_manifest(&clips, sources, dev_ratio, out_dir).map_err(|e| e.to_string())
}

/// Turn Hugging Face rows into clips. Answers the engine's clip list.
pub fn hf(rows: &[prep::HfRow], repo: &str, out_dir: &Path) -> Result<Vec<PrepClip>, String> {
    prep::prep_hf(rows, repo, out_dir).map(|clips| clips.into_iter().map(to_prep_clip).collect()).map_err(|e| e.to_string())
}

/// Download a Hugging Face adapter into `data_dir` and answer the folder with
/// `adapter_config.json`.
pub fn fetch_adapter(data_dir: &Path, repo: &str, subfolder: Option<&str>, token: Option<&str>) -> Result<PathBuf, String> {
    prep::fetch_adapter(data_dir, repo, subfolder, token).map_err(|e| e.to_string())
}

fn to_prep_clip(c: prep::ClipResult) -> PrepClip {
    PrepClip {
        id: c.id,
        audio: c.audio,
        duration_s: c.duration_s,
        band_khz: c.band_khz,
        text: c.text,
        excluded: c.excluded,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav(path: &Path) {
        let spec = hound::WavSpec { channels: 1, sample_rate: 24_000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::create(path, spec).expect("wav");
        for i in 0..24_000 {
            let v = 0.3 * (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 24_000.0).sin();
            w.write_sample((v * 32768.0) as i16).expect("sample");
        }
        w.finalize().expect("finalize");
    }

    #[test]
    fn clean_answers_the_engine_clip_shape() {
        let tmp = tempfile::tempdir().unwrap();
        let src = tmp.path().join("a.wav");
        write_wav(&src);
        let clips = vec![prep::ClipSpec { id: "a".into(), audio: src.display().to_string() }];
        let out = clean(&clips, &tmp.path().join("out")).expect("clean");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].id, "a");
        assert_eq!(out[0].duration_s, 1.0);
        assert_eq!(out[0].excluded, None);
        assert!(Path::new(&out[0].audio).is_file());
    }

    #[test]
    fn a_missing_file_is_an_engine_exclusion() {
        let tmp = tempfile::tempdir().unwrap();
        let clips = vec![prep::ClipSpec { id: "yok".into(), audio: tmp.path().join("yok.wav").display().to_string() }];
        let out = clean(&clips, &tmp.path().join("out")).expect("clean");
        assert_eq!(out[0].excluded.as_deref(), Some("The clip could not be read."));
    }

    #[test]
    fn manifest_writes_both_files() {
        let tmp = tempfile::tempdir().unwrap();
        let clips: Vec<PrepClip> = (0..4)
            .map(|i| PrepClip {
                id: format!("c{i}"),
                audio: format!("c{i}.wav"),
                duration_s: 2.0,
                band_khz: 11.0,
                text: "merhaba".into(),
                excluded: None,
            })
            .collect();
        let (train, dev) = manifest(&clips, &[], 0.5, tmp.path()).expect("manifest");
        assert_eq!((train, dev), (2, 2));
        assert!(tmp.path().join("train.jsonl").is_file());
        assert!(tmp.path().join("dev.jsonl").is_file());
    }

    #[test]
    fn an_excluded_clip_stays_out_of_the_manifest() {
        let tmp = tempfile::tempdir().unwrap();
        let clips = vec![PrepClip {
            id: "c".into(),
            audio: String::new(),
            duration_s: 0.0,
            band_khz: 0.0,
            text: String::new(),
            excluded: Some("The clip is clipped.".into()),
        }];
        let (train, dev) = manifest(&clips, &[], 0.0, tmp.path()).expect("manifest");
        assert_eq!((train, dev), (0, 0));
    }

    #[test]
    fn hf_rows_become_clips() {
        let tmp = tempfile::tempdir().unwrap();
        let rows = vec![prep::HfRow { samples: vec![0.1; 24_000], rate: 24_000, text: "satır".into() }];
        let out = hf(&rows, "org/veri", tmp.path()).expect("hf");
        assert_eq!(out[0].id, "org__veri-00001");
        assert_eq!(out[0].text, "satır");
    }
}
