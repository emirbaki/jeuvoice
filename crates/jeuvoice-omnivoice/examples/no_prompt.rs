//! Render one sentence with no voice prompt, for the no-prompt comparison (Phase 5).
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example no_prompt
//!     target\release\examples\no_prompt.exe [] [det|product]
//!
//! The app's settings: the product mode, `position_temperature` 5.0, `class_temperature` 0.0,
//! guidance 2.5, 32 steps and speed 1.0. The `det` mode sets both temperatures to 0. The render
//! uses `service::Voice` with `prompt: None`, so it takes the same path as the app.
//!
//! It writes `<out>\noprompt_rust_<mode>.wav`, `<out>\noprompt_rust_<mode>.tokens` (the `[8, T]`
//! ids as little-endian i32, codebook-major) and `<out>\noprompt_rust_<mode>.layout.json` (the
//! style ids, the text ids, the combined text and the frame count), so the engine side can be
//! compared piece by piece.

use std::path::PathBuf;
use std::time::Instant;

use jeuvoice_omnivoice::compare::{RATE, stats};
use jeuvoice_omnivoice::config::{OmniVoiceConfig, default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params};
use jeuvoice_omnivoice::duration::TrLength;
use jeuvoice_omnivoice::paths::{ADAPTER_DIR_NAME_TR2, adapter_dir_of, data_models_dir};
use jeuvoice_omnivoice::service::{PartRequest, Voice, write_wav};
use jeuvoice_omnivoice::text::{Bpe, combine_text, style_ids};

/// The sentence of the comparison: short, Turkish and everyday.
const TEXT: &str = "Bugün hava çok güzeldi ve parkta yürüdük.";

/// The seed of the comparison. The engine side uses the same one.
const SEED: u64 = 42;

/// The language of the sentence, as the app passes it.
const LANGUAGE: Option<&str> = Some("tr");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out = PathBuf::from(args.first().cloned().unwrap_or_else(|| "target/compare/voice".into()));
    let mode = args.get(1).cloned().unwrap_or_else(|| "product".into());
    let params = match mode.as_str() {
        "det" => Params { mode: Mode::Deterministic, position_temperature: 0.0, class_temperature: 0.0, seed: SEED, ..Params::default() },
        "product" => Params {
            mode: Mode::Product,
            guidance: 2.5,
            num_step: 32,
            t_shift: 0.1,
            layer_penalty: 5.0,
            position_temperature: 5.0,
            class_temperature: 0.0,
            seed: SEED,
        },
        other => return Err(format!("{other} is not a mode: use det or product").into()),
    };
    std::fs::create_dir_all(&out)?;

    let started = Instant::now();
    // `JEUVOICE_OMNIVOICE_ADAPTER=0` renders the base model alone, as the engine tool's
    // missing `--adapter` does. Every other value keeps the app's adapter.
    let use_adapter = std::env::var("JEUVOICE_OMNIVOICE_ADAPTER").map_or(true, |v| v != "0");
    let voice = {
        let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
        let appdata = std::env::var("APPDATA").ok();
        let models = data_models_dir(None, appdata.as_deref())?;
        let adapter = if use_adapter { adapter_dir_of(&models, ADAPTER_DIR_NAME_TR2) } else { None };
        println!("adapter {}", adapter.as_ref().map_or("none".to_string(), |p| p.display().to_string()));
        Voice::load(&dir, adapter.as_deref())?
    };
    println!("load {:.2} s", started.elapsed().as_secs_f64());

    let req = PartRequest {
        text: TEXT,
        language: LANGUAGE,
        instruct: None,
        prompt: None,
        params,
        speed: 1.0,
        tr: TrLength { on: false, rate: None },
    };
    let frames = voice.expected_frames(&req);
    println!("{mode}: {frames} frames from the no-prompt estimate ({} s)", frames as f64 / 25.0);

    let started = Instant::now();
    let tokens = voice.render_tokens(&req, &mut |_, _| {}, None)?;
    println!("{mode}: {} frames decoded in {:.2} s", tokens.len, started.elapsed().as_secs_f64());
    let wave = voice.wave_from_tokens(&tokens, None)?;

    let stem = format!("noprompt_rust_{mode}");
    let wav = out.join(format!("{stem}.wav"));
    write_wav(&wav, &wave, RATE)?;
    let token_file = out.join(format!("{stem}.tokens"));
    std::fs::write(&token_file, tokens.ids.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;

    // The layout pieces, so the engine side can be compared before the decode.
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
    let cfg = OmniVoiceConfig::from_file(&dir.join("config.json"))?;
    let bpe = Bpe::load(&dir.join("tokenizer.json"))?;
    let style = style_ids(&bpe, LANGUAGE, None, false)?;
    let full = combine_text(None, TEXT);
    let text_ids = bpe.encode(&format!("<|text_start|>{full}<|text_end|>"))?;
    let layout = serde_json::json!({
        "mode": mode,
        "text": TEXT,
        "combined_text": full,
        "language": LANGUAGE,
        "style_ids": style,
        "text_ids": text_ids,
        "frames": tokens.len,
        "mask_id": cfg.audio_mask_id,
        "text_token_count": text_ids.len(),
    });
    let layout_file = out.join(format!("{stem}.layout.json"));
    std::fs::write(&layout_file, serde_json::to_string_pretty(&layout)?)?;

    let s = stats(&wave);
    println!(
        "{mode}: {:.3} s, RMS {:.2} dBFS, peak {:.2} dBFS, crest {:.2}, speech RMS {:.2} dBFS",
        s.seconds, s.rms_db, s.peak_db, s.crest, s.speech_rms_db
    );
    println!("style ids {:?}", layout["style_ids"]);
    println!("text ids {} values, first {:?}", text_ids.len(), &text_ids[..text_ids.len().min(12)]);
    println!("written to {}, {} and {}", wav.display(), token_file.display(), layout_file.display());
    Ok(())
}
