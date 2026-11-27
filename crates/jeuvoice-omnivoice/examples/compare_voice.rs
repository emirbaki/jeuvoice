//! Measure the Phase 5 sound and speed criteria for s1, s2 and s3 (work package WP-2).
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example compare_voice
//!
//!     compare_voice.exe [runs] [out_dir]                    the render table
//!     compare_voice.exe compare <candidate.wav> <reference>  the wave comparison, as JSON
//!     compare_voice.exe probe [runs]                        the R1 probes
//!
//! The render table loads `service::Voice` once, makes one warm-up render of each script, then
//! `runs` timed renders (default 5). It prints the medians of the total, the token stage and the
//! decoder with the post-process, and the frame count against the fixture's `target_len`. It
//! writes the last wave of each script to `<out_dir>\rust_<id>.wav`.
//!
//! The app's settings: the product mode, `position_temperature` 5.0, `class_temperature` 0.0,
//! guidance 2.5 and 32 steps. The text, the prompt ids, the reference text, the language and the
//! speed come from `tests/data/text_vectors.json`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu};
use jeuvoice_omnivoice::compare::{compare, RATE};
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params};
use jeuvoice_omnivoice::paths::{adapter_dir, data_models_dir};
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::service::{write_wav, PartRequest, Voice};

/// The engine's `ref_rms` of the prompt clip, as the service test records it. It is over 0.1,
/// so the post-process keeps the level.
const PROMPT_RMS: f32 = 0.1260;

/// The decode seed. The engine side uses the same seed.
const SEED: u64 = 42;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("compare") => {
            let candidate = args.get(1).ok_or("usage: compare_voice compare <candidate.wav> <reference.wav>")?;
            let reference = args.get(2).ok_or("usage: compare_voice compare <candidate.wav> <reference.wav>")?;
            let c = compare(&read_wav(Path::new(candidate))?, &read_wav(Path::new(reference))?);
            println!("{}", comparison_json(&c));
            Ok(())
        }
        Some("probe") => {
            let runs = parse_runs(args.get(1))?;
            probe(runs)
        }
        _ => {
            let runs = parse_runs(args.first())?;
            let out = PathBuf::from(args.get(1).cloned().unwrap_or_else(|| "target/compare/voice".into()));
            render_table(runs, &out)
        }
    }
}

fn parse_runs(arg: Option<&String>) -> Result<usize, Box<dyn std::error::Error>> {
    match arg {
        None => Ok(5),
        Some(v) => match v.parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(format!("the run count must be a positive whole number, not {v}").into()),
        },
    }
}

fn vectors() -> serde_json::Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/text_vectors.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_slice(&bytes).expect("the text vectors parse")
}

/// The model folder, the adapter folder and one loaded voice.
fn load_voice() -> Result<Voice, Box<dyn std::error::Error>> {
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
    let appdata = std::env::var("APPDATA").ok();
    let models = data_models_dir(None, appdata.as_deref())?;
    Ok(Voice::load(&dir, adapter_dir(&models).as_deref())?)
}

fn prompt_of(script: &serde_json::Value, ref_text: &str) -> Result<ClonePrompt, Box<dyn std::error::Error>> {
    let ids: Vec<i32> = script["prompt_ids"]
        .as_array()
        .ok_or("the script has no prompt ids")?
        .iter()
        .flat_map(|row| row.as_array().expect("a prompt row").iter().map(|v| v.as_i64().expect("an id") as i32))
        .collect();
    ClonePrompt::new(ids, PROMPT_RMS, ref_text.to_string()).map_err(|e| e.into())
}

/// The app's decode settings, with one seed and one position temperature.
fn app_params(position_temperature: f32) -> Params {
    Params {
        mode: Mode::Product,
        guidance: 2.5,
        num_step: 32,
        t_shift: 0.1,
        layer_penalty: 5.0,
        position_temperature,
        class_temperature: 0.0,
        seed: SEED,
    }
}

fn clock() -> String {
    std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "clock unknown".into())
}

fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    sorted[sorted.len() / 2]
}

/// Render each fixture script once, then `runs` timed renders.
fn render_table(runs: usize, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(out)?;
    let data = vectors();
    let ref_text = data["ref_text"].as_str().unwrap_or("");
    let language = data["language"].as_str().filter(|l| *l != "None");
    let speed = data["speed"].as_f64().unwrap_or(1.0) as f32;

    let started = Instant::now();
    let voice = load_voice()?;
    let load_s = started.elapsed().as_secs_f64();
    println!("load {load_s:.2} s, {runs} timed runs per script, out {}", out.display());

    let mut rows = Vec::new();
    for script in data["scripts"].as_array().ok_or("no scripts")? {
        let id = script["id"].as_str().ok_or("no id")?.to_string();
        let text = script["text"].as_str().ok_or("no text")?;
        let target_len = script["target_len"].as_u64().ok_or("no target length")? as usize;
        let prompt = prompt_of(script, ref_text)?;
        let req = PartRequest {
            text,
            language,
            prompt: Some(&prompt),
            instruct: None,
            params: app_params(5.0),
            speed,
        };
        let frames = voice.expected_frames(&req);

        // One warm-up render per script: it pays the kernel load, the cuBLAS heuristics and the
        // graph capture of this sequence length. The timed runs then show the warm cost. The two
        // stages are timed apart, so the first-call cost can be attributed.
        let started = Instant::now();
        let tokens = voice.render_tokens(&req, &mut |_, _| {}, None)?;
        let warm_token_s = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut wave = voice.wave_from_tokens(&tokens, Some(prompt.rms))?;
        let warm_decode_s = started.elapsed().as_secs_f64();
        let warm_s = warm_token_s + warm_decode_s;
        println!(
            "{id}: frame estimate {frames} against target {target_len}, warm-up {warm_s:.2} s (token {warm_token_s:.2} + decoder {warm_decode_s:.2})"
        );

        let mut tokens_s = Vec::new();
        let mut decoder_s = Vec::new();
        let mut total_s = Vec::new();
        let mut clocks = Vec::new();
        for run in 1..=runs {
            let started = Instant::now();
            let tokens = voice.render_tokens(&req, &mut |_, _| {}, None)?;
            let token_s = started.elapsed().as_secs_f64();
            let started = Instant::now();
            wave = voice.wave_from_tokens(&tokens, Some(prompt.rms))?;
            let decode_s = started.elapsed().as_secs_f64();
            tokens_s.push(token_s);
            decoder_s.push(decode_s);
            total_s.push(token_s + decode_s);
            let clock = clock();
            println!("{id} run {run}: token {token_s:.2} s + decoder {decode_s:.2} s = {:.2} s [{clock}]", token_s + decode_s);
            clocks.push(clock);
        }

        let wav = out.join(format!("rust_{id}.wav"));
        write_wav(&wav, &wave, RATE)?;
        let row = serde_json::json!({
            "id": id,
            "frames": frames,
            "target_len": target_len,
            "audio_s": wave.len() as f64 / RATE as f64,
            "warm_s": warm_s,
            "warm_token_s": warm_token_s,
            "warm_decode_s": warm_decode_s,
            "token_median_s": median(&tokens_s),
            "decode_median_s": median(&decoder_s),
            "total_median_s": median(&total_s),
            "total_min_s": total_s.iter().cloned().fold(f64::INFINITY, f64::min),
            "total_max_s": total_s.iter().cloned().fold(0.0, f64::max),
            "token_runs_s": tokens_s,
            "decode_runs_s": decoder_s,
            "total_runs_s": total_s,
            "clock": clocks,
            "wav": wav.display().to_string(),
        });
        rows.push(row);
    }

    let summary = serde_json::json!({ "runs": runs, "load_s": load_s, "scripts": rows });
    let path = out.join("rust.json");
    std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;

    println!();
    println!("{:<6} {:>6} {:>6} {:>8} {:>11} {:>13} {:>11} {:>13}", "script", "frames", "target", "warm s", "token med", "decoder med", "total med", "total range");
    for row in summary["scripts"].as_array().expect("the rows") {
        println!(
            "{:<6} {:>6} {:>6} {:>8.2} {:>11.2} {:>13.2} {:>11.2} {:>13}",
            row["id"].as_str().unwrap_or("?"),
            row["frames"].as_u64().unwrap_or(0),
            row["target_len"].as_u64().unwrap_or(0),
            row["warm_s"].as_f64().unwrap_or(0.0),
            row["token_median_s"].as_f64().unwrap_or(0.0),
            row["decode_median_s"].as_f64().unwrap_or(0.0),
            row["total_median_s"].as_f64().unwrap_or(0.0),
            format!(
                "{:.2}-{:.2}",
                row["total_min_s"].as_f64().unwrap_or(0.0),
                row["total_max_s"].as_f64().unwrap_or(0.0)
            ),
        );
    }
    println!("written to {}", path.display());
    Ok(())
}

/// The R1 probes: the first call is in the table's warm-up column. This mode measures the other
/// two candidates: an arena of the product top-k plan, and the host Gumbel sampling.
fn probe(runs: usize) -> Result<(), Box<dyn std::error::Error>> {
    // 1. The arena that `decode` would allocate on every call at `class_temperature > 0`.
    //    Our settings keep the temperature at 0, so this allocation does not run today.
    let gpu = Gpu::open(0)?;
    let pairs = 8 * 214;
    let top_k = 103;
    let mut plan = ArenaPlan::new();
    plan.add(DType::F32, &[pairs]);
    plan.add(DType::I32, &[pairs, top_k]);
    plan.add(DType::F32, &[pairs, top_k]);
    println!("arena plan: {} bytes", plan.total_bytes());
    let warm = Arena::new(&gpu, &plan)?;
    drop(warm);
    let mut arena_s = Vec::new();
    for _ in 0..runs {
        let started = Instant::now();
        let arena = Arena::new(&gpu, &plan)?;
        let elapsed = started.elapsed().as_secs_f64();
        drop(arena);
        arena_s.push(elapsed);
    }
    println!("arena allocation: {:.3} ms median of {runs}", median(&arena_s) * 1e3);

    // 2. The host Gumbel sampling: the same render with and without the position noise.
    let data = vectors();
    let ref_text = data["ref_text"].as_str().unwrap_or("");
    let script = data["scripts"].as_array().ok_or("no scripts")?[0].clone();
    let language = data["language"].as_str().filter(|l| *l != "None");
    let speed = data["speed"].as_f64().unwrap_or(1.0) as f32;
    let voice = load_voice()?;
    let prompt = prompt_of(&script, ref_text)?;
    let text = script["text"].as_str().ok_or("no text")?;

    let measure = |temperature: f32, runs: usize| -> Result<f64, Box<dyn std::error::Error>> {
        let req = PartRequest {
            text,
            language,
            prompt: Some(&prompt),
            instruct: None,
            params: app_params(temperature),
            speed,
        };
        voice.render(&req, &mut |_, _| {}, None)?;
        let mut times = Vec::new();
        for _ in 0..runs {
            let started = Instant::now();
            voice.render(&req, &mut |_, _| {}, None)?;
            times.push(started.elapsed().as_secs_f64());
        }
        Ok(median(&times))
    };
    let noisy = measure(5.0, runs)?;
    let plain = measure(0.0, runs)?;
    println!("position temperature 5.0: {:.3} s, 0.0: {:.3} s, the host sampling costs {:.1} ms", noisy, plain, (noisy - plain) * 1e3);
    Ok(())
}

/// Read a 16-bit mono 24 kHz WAV, as both sides write it.
fn read_wav(path: &Path) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
    let mut reader = hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_rate != RATE || spec.bits_per_sample != 16 {
        return Err(format!(
            "{}: expected mono 16-bit {RATE} Hz, got {} channel(s), {} bit, {} Hz",
            path.display(),
            spec.channels,
            spec.bits_per_sample,
            spec.sample_rate
        )
        .into());
    }
    let mut wave = Vec::new();
    for sample in reader.samples::<i16>() {
        wave.push(sample? as f32 / 32767.0);
    }
    Ok(wave)
}

fn comparison_json(c: &jeuvoice_omnivoice::compare::Comparison) -> String {
    let stats = |s: &jeuvoice_omnivoice::compare::WaveStats| {
        serde_json::json!({
            "samples": s.samples,
            "seconds": s.seconds,
            "rms": s.rms,
            "rms_db": s.rms_db,
            "lead_silence": s.lead_silence,
            "trail_silence": s.trail_silence,
        })
    };
    serde_json::to_string(&serde_json::json!({
        "candidate": stats(&c.candidate),
        "reference": stats(&c.reference),
        "duration_pct": c.duration_pct,
        "rms_db": c.rms_db,
        "lead_silence_diff": c.lead_silence_diff,
        "trail_silence_diff": c.trail_silence_diff,
        "duration_ok": c.duration_ok,
        "rms_ok": c.rms_ok,
    }))
    .expect("the comparison is JSON")
}
