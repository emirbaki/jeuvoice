//! The render service on the real model (Phase 5, work package P5).
//!
//!   scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test service -- --ignored --nocapture --test-threads 1
//!
//! The text, the prompt ids and the frame count come from the Phase 2 fixture, so the service
//! is checked against the engine's own numbers, not only against itself.
//!
//! WP-6 adds two tests: a short part must take the single-call path unchanged, and the long
//! script must split as `tools/reference/chunk_reference.py` split it and match the engine's
//! wave under rule A2.
#![cfg(feature = "cuda-kernels")]

use std::path::Path;
use std::time::Instant;

use jeuvoice_omnivoice::chunk;
use jeuvoice_omnivoice::compare::{compare, stats};
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params};
use jeuvoice_omnivoice::duration::{TrLength, estimate_frames};
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::service::{write_wav, PartRequest, Voice, RATE};

fn vectors() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/text_vectors.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("the text vectors parse")
}

fn long_script() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/long_script.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("the long script parses")
}

/// The prompt of the fixtures: the ids of the prompt clip and its RMS.
fn fixture_prompt(script: &serde_json::Value, ref_text: &str) -> ClonePrompt {
    let ids: Vec<i32> = script["prompt_ids"]
        .as_array()
        .expect("prompt rows")
        .iter()
        .flat_map(|row| row.as_array().expect("a row").iter().map(|v| v.as_i64().expect("an id") as i32))
        .collect();
    ClonePrompt::new(ids, 0.1260, ref_text.to_string()).expect("a prompt")
}

#[test]
#[ignore = "needs the GPU, the main model and the text fixtures"]
fn the_service_renders_the_fixture_frames() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let started = Instant::now();
    let voice = Voice::load(&dir, None).unwrap();
    eprintln!("load {:.2} s", started.elapsed().as_secs_f64());

    let data = vectors();
    let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s1").expect("s1");
    let text = script["text"].as_str().expect("text");
    let ref_text = data["ref_text"].as_str().unwrap_or("");
    let language = data["language"].as_str().filter(|l| *l != "None");
    let prompt = fixture_prompt(script, ref_text);

    let req = PartRequest {
        text,
        language,
        instruct: None,
        prompt: Some(&prompt),
        params: Params { mode: Mode::Deterministic, ..Params::default() },
        speed: 1.0,
        // The fixture recorded the engine's own frame count, so the Turkish rule stays off.
        tr: TrLength { on: false, rate: None },
    };
    let want = script["target_len"].as_u64().expect("a target length") as usize;
    assert_eq!(voice.expected_frames(&req), want, "the duration estimate");

    let started = Instant::now();
    let tokens = voice.render_tokens(&req, &mut |_, _| {}, None).unwrap();
    let token_secs = started.elapsed().as_secs_f64();
    assert_eq!(tokens.len, want, "the frame count");

    let started = Instant::now();
    let wave = voice.wave_from_tokens(&tokens, Some(prompt.rms)).unwrap();
    let wave_secs = started.elapsed().as_secs_f64();
    let seconds = wave.len() as f64 / 24_000.0;
    let raw = want as f64 / 25.0;
    eprintln!("{want} frames in {token_secs:.2} s + {wave_secs:.2} s, {seconds:.2} s of audio (raw {raw:.2} s)");

    // The post-process trims silence, so the finished part is never longer than the raw audio.
    assert!(seconds > 0.0, "the part has sound");
    assert!(seconds <= raw + 0.21, "the part grew past the raw audio and the 0.2 s of padding");
    assert!(seconds >= raw * 0.5, "the part lost more than half its audio: {seconds:.2} s of {raw:.2} s");
    let peak = wave.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(peak > 0.05 && peak <= 1.0, "the part is audible and in range: {peak}");

    // The engine leaves a reference at or over 0.1 alone and scales a quieter one by rms / 0.1.
    let quiet = voice.wave_from_tokens(&tokens, Some(0.05)).unwrap();
    let quiet_peak = quiet.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!((quiet_peak / peak - 0.5).abs() < 0.02, "a quiet reference halves the level: {peak} then {quiet_peak}");
}

/// A cancel inside a part stops the decode after the current step. The progress callback asks
/// for the stop after the first step, and the decode returns at the start of the second. One
/// warm render first, so the elapsed time is the cancel delay and not the graph capture.
#[test]
#[ignore = "needs the GPU, the main model and the text fixtures"]
fn a_cancel_stops_the_render_inside_the_first_part() {
    use jeuvoice_omnivoice::TtsError;

    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let voice = Voice::load(&dir, None).unwrap();
    let data = vectors();
    let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s1").expect("s1");
    let text = script["text"].as_str().expect("text");
    let ref_text = data["ref_text"].as_str().unwrap_or("");
    let language = data["language"].as_str().filter(|l| *l != "None");
    let prompt = fixture_prompt(script, ref_text);
    let req = PartRequest {
        text,
        language,
        instruct: None,
        prompt: Some(&prompt),
        params: Params { mode: Mode::Deterministic, ..Params::default() },
        speed: 1.0,
        tr: TrLength::default(),
    };

    // The first render pays the graph capture and the kernel load.
    let warm = Instant::now();
    voice.render_tokens(&req, &mut |_, _| {}, None).unwrap();
    eprintln!("the warm render takes {:.2} s", warm.elapsed().as_secs_f64());

    let cancel = std::sync::atomic::AtomicBool::new(false);
    let mut steps = 0usize;
    let started = Instant::now();
    let err = voice
        .render_tokens(
            &req,
            &mut |_, _| {
                steps += 1;
                if steps == 1 {
                    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            },
            Some(&cancel),
        )
        .expect_err("the render stops");
    let secs = started.elapsed().as_secs_f64();
    eprintln!("the cancel ends the render {secs:.3} s after it starts, {steps} steps done");
    assert!(matches!(err, TtsError::Cancelled), "{err}");
    assert_eq!(steps, 1, "the decode stops after the step the cancel lands in");
    assert!(secs < 1.0, "a cancel must stop within one second, took {secs:.3} s");
}

/// A part under the 750 frame threshold must take today's one-call path. The wave of `render`
/// must equal the wave of `render_tokens` and `wave_from_tokens` bit for bit, with one seed.
#[test]
#[ignore = "needs the GPU, the main model and the text fixtures"]
fn a_short_part_takes_the_single_path() {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let voice = Voice::load(&dir, None).unwrap();
    let data = vectors();
    let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s2").expect("s2");
    let text = script["text"].as_str().expect("text");
    let ref_text = data["ref_text"].as_str().unwrap_or("");
    let language = data["language"].as_str().filter(|l| *l != "None");
    let prompt = fixture_prompt(script, ref_text);
    let req = PartRequest {
        text,
        language,
        instruct: None,
        prompt: Some(&prompt),
        params: Params { mode: Mode::Product, position_temperature: 5.0, class_temperature: 0.0, seed: 42, ..Params::default() },
        speed: 1.0,
        // This test is about the code path, not the length rule: keep the engine's count.
        tr: TrLength { on: false, rate: None },
    };
    let frames = voice.expected_frames(&req);
    assert!(frames < chunk::threshold_frames(), "s2 is short: {frames} frames");
    assert!(chunk::split_part(text, frames).is_none(), "no chunk plan for a short part");

    let started = Instant::now();
    let rendered = voice.render(&req, &mut |_, _| {}, None).unwrap();
    eprintln!("render: {frames} frames, {:.2} s of audio in {:.2} s", rendered.len() as f64 / RATE as f64, started.elapsed().as_secs_f64());

    // One warm call first, so the tokens call does not pay the graph capture.
    let tokens = voice.render_tokens(&req, &mut |_, _| {}, None).unwrap();
    let expected = voice.wave_from_tokens(&tokens, Some(prompt.rms)).unwrap();
    assert_eq!(rendered.len(), expected.len(), "the same sample count");
    assert_eq!(rendered, expected, "the short part takes the same code path, sample for sample");
}

/// The long script against the engine: the chunk texts of the reference tool, then rule A2
/// (duration within 5 percent and RMS within 1 dB) on the joined wave.
///
/// Run `engine\.venv\Scripts\python.exe -I tools\reference\chunk_reference.py --out target\compare\voice`
/// first. It writes `chunk_long.wav` and `chunk_long.json`.
#[test]
#[ignore = "needs the GPU, the main model and the engine reference of the long script"]
fn the_long_script_renders_in_chunks_and_matches_the_engine() {
    // The tests run in the crate folder, so the workspace target comes from the manifest path.
    let out = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/compare/voice");
    let reference_json = out.join("chunk_long.json");
    let reference_wav = out.join("chunk_long.wav");
    if !reference_json.is_file() || !reference_wav.is_file() {
        panic!(
            "{} or {} is missing: run tools\\reference\\chunk_reference.py first",
            reference_json.display(),
            reference_wav.display()
        );
    }
    let reference: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&reference_json).expect("the reference json reads")).expect("the reference json parses");
    assert_eq!(reference["skip"], serde_json::json!(false), "the reference tool rendered: {}", reference["reason"]);

    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();
    let voice = Voice::load(&dir, None).unwrap();
    let data = vectors();
    let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s1").expect("s1");
    let ref_text = data["ref_text"].as_str().unwrap_or("");
    let prompt = fixture_prompt(script, ref_text);
    let long = long_script();
    let text = long["text"].as_str().expect("the long text");

    let req = PartRequest {
        text,
        language: Some("tr"),
        instruct: None,
        prompt: Some(&prompt),
        params: Params { mode: Mode::Product, position_temperature: 5.0, class_temperature: 0.0, seed: 42, ..Params::default() },
        speed: 1.0,
        // The reference frames and the chunks come from the engine, so the Turkish rule stays off.
        tr: TrLength { on: false, rate: None },
    };
    let frames = voice.expected_frames(&req);
    assert_eq!(frames, reference["target_frames"].as_u64().unwrap_or(0) as usize, "the same frame estimate");

    // The split must equal the engine's: the tool recorded the texts that the render used.
    let chunks = chunk::split_part(text, frames).expect("the long script has chunks");
    let want: Vec<String> = reference["chunks"]
        .as_array()
        .expect("the reference chunks")
        .iter()
        .map(|row| row["text"].as_str().expect("a chunk text").to_string())
        .collect();
    assert_eq!(chunks, want, "the chunk texts match the engine");
    eprintln!("{frames} frames, chunk_len {}, {} chunks", chunk::text_chunk_len(text.chars().count(), frames), chunks.len());
    for (index, chunk_text) in chunks.iter().enumerate() {
        let chunk_frames = estimate_frames(chunk_text, Some(ref_text), Some(prompt.frames()), 1.0);
        let reference_frames = reference["chunks"][index]["frames"].as_u64().unwrap_or(0);
        eprintln!("chunk {index}: {chunk_frames} estimated frames against {reference_frames} engine frames");
    }

    let started = Instant::now();
    let wave = voice.render(&req, &mut |_, _| {}, None).unwrap();
    let render_s = started.elapsed().as_secs_f64();
    std::fs::create_dir_all(&out).unwrap();
    let rust_wav = out.join("rust_chunk_long.wav");
    write_wav(&rust_wav, &wave, RATE).unwrap();

    let reference_wave = read_wav(&reference_wav);
    let engine = stats(&reference_wave);
    let c = compare(&wave, &reference_wave);
    let mine = stats(&wave);
    eprintln!(
        "rust: {:.2} s, RMS {:.2} dBFS, crest {:.2}, render {render_s:.2} s",
        mine.seconds, mine.rms_db, mine.crest
    );
    eprintln!(
        "engine: {:.2} s, RMS {:.2} dBFS, crest {:.2}",
        engine.seconds, engine.rms_db, engine.crest
    );
    eprintln!("A2: duration {:+.2} percent, RMS {:+.2} dB", c.duration_pct, c.rms_db);
    assert!(c.duration_pct.abs() <= 5.0, "the duration is within 5 percent: {:.2}", c.duration_pct);
    assert!(c.rms_db.abs() <= 1.0, "the RMS is within 1 dB: {:.2}", c.rms_db);
    assert!(rust_wav.is_file());
}

/// Read a 16-bit mono 24 kHz WAV, as both sides write it.
fn read_wav(path: &Path) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    reader.samples::<i16>().map(|s| s.expect("a sample") as f32 / 32767.0).collect()
}

/// The first user part pays the kernel load, the cuBLAS heuristics and the graph capture.
/// This test renders a part in a fresh process, with and without the load warm-up, and prints
/// the two first-part times. Run it twice (WP-7, item 4):
///
///   $env:JEUVOICE_WARM_UP="0"; scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test service -- --ignored --nocapture --test-threads 1 first_part_time
///   $env:JEUVOICE_WARM_UP="1"; scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test service -- --ignored --nocapture --test-threads 1 first_part_time
#[test]
#[ignore = "needs the GPU, the main model and the text fixtures"]
fn the_first_part_time_with_and_without_a_warm_up() {
    let warm = std::env::var("JEUVOICE_WARM_UP").ok().as_deref() == Some("1");
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()).unwrap();

    let started = Instant::now();
    let voice = Voice::load(&dir, None).unwrap();
    let load = started.elapsed().as_secs_f64();
    let mut warm_up = 0.0f64;
    if warm {
        let started = Instant::now();
        voice.warm_up().unwrap();
        warm_up = started.elapsed().as_secs_f64();
    }

    let req = PartRequest {
        text: "Kitabın kapağını açtı ve ilk sayfayı okumaya başladı.",
        language: Some("tr"),
        instruct: None,
        prompt: None,
        params: Params { mode: Mode::Product, position_temperature: 5.0, ..Params::default() },
        speed: 1.0,
        tr: TrLength::default(),
    };
    let started = Instant::now();
    let first = voice.render(&req, &mut |_, _| {}, None).unwrap();
    let first_secs = started.elapsed().as_secs_f64();
    let started = Instant::now();
    voice.render(&req, &mut |_, _| {}, None).unwrap();
    let second_secs = started.elapsed().as_secs_f64();

    eprintln!(
        "warm_up={warm}: load {load:.2} s, warm-up {warm_up:.2} s, load+warm-up {:.2} s, first part {first_secs:.2} s, second part {second_secs:.2} s, audio {:.2} s",
        load + warm_up,
        first.len() as f64 / RATE as f64
    );
    assert!(!first.is_empty());
}
