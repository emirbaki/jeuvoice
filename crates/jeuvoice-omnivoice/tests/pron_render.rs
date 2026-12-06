//! The pronunciation dictionary through the real engine path.
//!
//! The test plans the parts of "Beethoven'ın hikayesi" with the project dictionary, checks the
//! cleaned text the engine reads, renders it with the real model and writes a WAV.
//!
//! Run it alone (the model and the decoder need the 4 GB card):
//!
//! ```text
//! scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release ^
//!     --test pron_render -- --ignored --nocapture --test-threads 1
//! ```
#![cfg(feature = "cuda-kernels")]

use std::path::{Path, PathBuf};

use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::Params;
use jeuvoice_omnivoice::duration::TrLength;
use jeuvoice_omnivoice::parts::plan_parts_pron;
use jeuvoice_omnivoice::service::{PartRequest, Voice, write_wav};

/// The combined adapter of the burst1 default preset, when the local copy exists.
const LOCAL_ADAPTER: &str = r"D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3_burst1";

#[test]
#[ignore]
fn the_pronunciation_reaches_a_real_render() {
    let pronounce = vec![("Beethoven".to_string(), "Betovın".to_string())];
    let parts = plan_parts_pron("Beethoven'ın hikayesi", &[], &[], &[], &pronounce);
    // The pronunciation layer gives Betovın'ın hikâyesi; the engine clean lowercases and drops
    // the Turkish apostrophe, as everywhere else.
    assert_eq!(parts[0].text, "betovının hikâyesi");
    eprintln!("the engine text is {:?}", parts[0].text);

    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let adapter = std::env::var("JEUVOICE_OMNIVOICE_ADAPTER_DIR")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.join("adapter_config.json").is_file())
        .or_else(|| {
            let p = Path::new(LOCAL_ADAPTER);
            p.join("adapter_config.json").is_file().then(|| p.to_path_buf())
        });
    let voice = Voice::load(&dir, adapter.as_deref()).unwrap();
    let req = PartRequest {
        text: &parts[0].text,
        language: Some("tr"),
        instruct: None,
        prompt: None,
        params: Params { seed: 21, guidance: 2.5, num_step: 32, ..Params::default() },
        speed: 1.0,
        tr: TrLength { on: true, rate: Some(7.55) },
    };
    let frames = voice.expected_frames(&req);
    eprintln!("{frames} frames ({:.1} s)", frames as f64 / 25.0);
    let tokens = voice.render_tokens(&req, &mut |_, _| {}, None).unwrap();
    let wave = voice.wave_from_tokens(&tokens, None).unwrap();
    let out = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/pron_render/beethoven.wav");
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    write_wav(&out, &wave, 24_000).unwrap();
    eprintln!("wrote {} ({} frames)", out.display(), tokens.len);
    assert!(tokens.len > 10, "the model rendered audio");
}
