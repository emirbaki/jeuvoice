//! Measure the Phase 5 sound and speed criteria for s1, s2 and s3 (work package WP-2).
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example compare_voice
//!
//!     compare_voice.exe [runs] [out_dir]                    the render table
//!     compare_voice.exe compare <candidate.wav> <reference>  the wave comparison, as JSON
//!     compare_voice.exe stats <wave.wav>                     the level statistics, as JSON
//!     compare_voice.exe decode <tokens.bin> <out.raw>        the raw wave of a token file
//!     compare_voice.exe probe [runs]                        the R1 probes
//!     compare_voice.exe select <cases.bin> <picks.bin>       the position rule, for the parity tool
//!     compare_voice.exe sample <rows.bin> <picks.bin>        the token rule, for the parity tool
//!
//! The render table loads `service::Voice` once, makes one warm-up render of each script, then
//! `runs` timed renders (default 5). It prints the medians of the total, the token stage and the
//! decoder with the post-process, and the frame count against the fixture's `target_len`. It
//! writes the last wave of each script to `<out_dir>\rust_<id>.wav`.
//!
//! It also renders seeds 42, 43 and 44 once each, for the level-gap work package (WP-5). For
//! every seed it writes `<out_dir>\tokens_rust_<id>_s<seed>.bin` (the `[8, T]` tokens as
//! little-endian i32, codebook-major), `<out_dir>\rust_<id>_s<seed>.wav` (the finished wave) and
//! the level statistics of that wave in `rust.json`. The medians of the three seeds are the
//! Rust side of criterion 4 (rule A2).
//!
//! `select` and `sample` read the parity cases that `tools/reference/sampling_parity.py`
//! writes and answer with the rule of `decode.rs` and the fixed noise of the file. They are
//! host-only, so they need no video memory.
//!
//! `decode` reads the same token format and writes the decoder output **before the post-process**
//! as little-endian f32 samples with no header (`<out>.raw`). The swap table of WP-5 needs one
//! post-process for all four waves, so this mode must not apply it.
//!
//! The app's settings: the product mode, `position_temperature` 5.0, `class_temperature` 0.0,
//! guidance 2.5 and 32 steps. The text, the prompt ids, the reference text, the language and the
//! speed come from `tests/data/text_vectors.json`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu};
use jeuvoice_omnivoice::audio_decode::decode_wave;
use jeuvoice_omnivoice::audio_weights::AudioWeights;
use jeuvoice_omnivoice::compare::{RATE, WaveStats, compare, stats};
use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params, Tokens, sample_row_with_noise, select_positions_with_noise};
use jeuvoice_omnivoice::duration::TrLength;
use jeuvoice_omnivoice::paths::{ADAPTER_DIR_NAME_TR2, adapter_dir_of, data_models_dir};
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::service::{PartRequest, Voice, write_wav};

/// The engine's `ref_rms` of the prompt clip, as the service test records it. It is over 0.1,
/// so the post-process keeps the level.
const PROMPT_RMS: f32 = 0.1260;

/// The decode seed. The engine side uses the same seed.
const SEED: u64 = 42;

/// The seeds of the level-gap table (WP-5). The first one is the criterion seed.
const SEEDS: [u64; 3] = [42, 43, 44];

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
        Some("stats") => {
            let wave = args.get(1).ok_or("usage: compare_voice stats <wave.wav>")?;
            println!("{}", stats_json(&stats(&read_wav(Path::new(wave))?)));
            Ok(())
        }
        Some("decode") => {
            let tokens = args.get(1).ok_or("usage: compare_voice decode <tokens.bin> <out.raw>")?;
            let out = args.get(2).ok_or("usage: compare_voice decode <tokens.bin> <out.raw>")?;
            raw_decode(Path::new(tokens), Path::new(out))
        }
        Some("probe") => {
            let runs = parse_runs(args.get(1))?;
            probe(runs)
        }
        Some("select") => {
            let cases = args.get(1).ok_or("usage: compare_voice select <cases.bin> <picks.bin>")?;
            let out = args.get(2).ok_or("usage: compare_voice select <cases.bin> <picks.bin>")?;
            select_cases(Path::new(cases), Path::new(out))
        }
        Some("sample") => {
            let cases = args.get(1).ok_or("usage: compare_voice sample <cases.bin> <picks.bin>")?;
            let out = args.get(2).ok_or("usage: compare_voice sample <cases.bin> <picks.bin>")?;
            sample_cases(Path::new(cases), Path::new(out))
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
    Ok(Voice::load(&dir, adapter_dir_of(&models, ADAPTER_DIR_NAME_TR2).as_deref())?)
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
        cfg_steps: None,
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
            // The table compares the frame count with the engine's, so the Turkish rule is off.
            tr: TrLength { on: false, rate: None },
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

        // The level-gap table (WP-5): one render for each of the three seeds. The token file is
        // the `[8, T]` tokens as little-endian i32, codebook-major, so the Python side and the
        // `decode` mode read the same bytes that this render used.
        let mut seed_rows = Vec::new();
        for seed in SEEDS {
            let req = PartRequest {
                text,
                language,
                prompt: Some(&prompt),
                instruct: None,
                params: Params { seed, ..app_params(5.0) },
                speed,
                tr: TrLength { on: false, rate: None },
            };
            let seed_tokens = voice.render_tokens(&req, &mut |_, _| {}, None)?;
            let token_file = out.join(format!("tokens_rust_{id}_s{seed}.bin"));
            write_token_file(&token_file, &seed_tokens)?;
            let seed_wave = voice.wave_from_tokens(&seed_tokens, Some(prompt.rms))?;
            let seed_wav = out.join(format!("rust_{id}_s{seed}.wav"));
            write_wav(&seed_wav, &seed_wave, RATE)?;
            let s = stats(&seed_wave);
            println!(
                "{id} seed {seed}: {} frames, {:.2} s, RMS {:.2} dBFS, crest {:.2}, speech RMS {:.2} dBFS",
                seed_tokens.len, s.seconds, s.rms_db, s.crest, s.speech_rms_db
            );
            seed_rows.push(serde_json::json!({
                "seed": seed,
                "frames": seed_tokens.len,
                "audio_s": s.seconds,
                "tokens": token_file.display().to_string(),
                "wav": seed_wav.display().to_string(),
                "stats": stats_json_value(&s),
            }));
        }

        // The Rust half of criterion 4 (rule A2): the median of the three seeds. The engine
        // half and the limits live in `scripts\compare-voice.ps1` and the Python tool.
        let durations: Vec<f64> = seed_rows.iter().map(|r| r["audio_s"].as_f64().unwrap_or(0.0)).collect();
        let rms: Vec<f64> = seed_rows.iter().map(|r| r["stats"]["rms_db"].as_f64().unwrap_or(0.0)).collect();
        let crest: Vec<f64> = seed_rows.iter().map(|r| r["stats"]["crest"].as_f64().unwrap_or(0.0)).collect();
        let seed_medians = serde_json::json!({
            "audio_s": median(&durations),
            "rms_db": median(&rms),
            "crest": median(&crest),
            "frames": seed_rows.first().and_then(|r| r["frames"].as_u64()).unwrap_or(0),
        });
        println!(
            "{id} A2 medians of 3 seeds: {:.2} s, RMS {:.2} dBFS, crest {:.2}, {} frames against target {target_len}",
            seed_medians["audio_s"].as_f64().unwrap_or(0.0),
            seed_medians["rms_db"].as_f64().unwrap_or(0.0),
            seed_medians["crest"].as_f64().unwrap_or(0.0),
            seed_medians["frames"].as_u64().unwrap_or(0)
        );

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
            "seeds": seed_rows,
            "seed_medians": seed_medians,
        });
        rows.push(row);
    }

    let summary = serde_json::json!({ "runs": runs, "load_s": load_s, "scripts": rows });
    let path = out.join("rust.json");
    std::fs::write(&path, serde_json::to_string_pretty(&summary)?)?;

    println!();
    println!(
        "{:<6} {:>6} {:>6} {:>8} {:>11} {:>13} {:>11} {:>13}",
        "script", "frames", "target", "warm s", "token med", "decoder med", "total med", "total range"
    );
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
            format!("{:.2}-{:.2}", row["total_min_s"].as_f64().unwrap_or(0.0), row["total_max_s"].as_f64().unwrap_or(0.0)),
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
            tr: TrLength { on: false, rate: None },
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

/// Write the `[8, T]` tokens as little-endian i32, codebook-major: row 0 first.
fn write_token_file(path: &Path, tokens: &Tokens) -> Result<(), Box<dyn std::error::Error>> {
    if tokens.ids.len() != tokens.codebooks * tokens.len {
        return Err(format!(
            "{}: {} ids do not fill {} codebooks of {} frames",
            path.display(),
            tokens.ids.len(),
            tokens.codebooks,
            tokens.len
        )
        .into());
    }
    let bytes: Vec<u8> = tokens.ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(path, bytes)?;
    Ok(())
}

/// Decode a token file with the Rust decoder and write the raw wave: little-endian f32 samples,
/// no header, no post-process. The swap table applies one post-process to all four waves.
fn raw_decode(tokens_path: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(tokens_path).map_err(|e| format!("{}: {e}", tokens_path.display()))?;
    let ids: Vec<i32> = bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let frames = ids.len() / 8;
    if frames == 0 || ids.len() != frames * 8 {
        return Err(format!("{} does not hold whole codebook rows", tokens_path.display()).into());
    }
    let gpu = Gpu::open(0)?;
    let blas = Blas::load(&gpu)?;
    let dir = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())?;
    let weights = AudioWeights::load(&gpu, &dir)?;
    let wave = decode_wave(&gpu, &blas, &weights, &ids, frames)?;
    let bytes: Vec<u8> = wave.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{}: {frames} frames, {} raw f32 samples, written to {}", tokens_path.display(), wave.len(), out.display());
    Ok(())
}

/// The level statistics of one wave as JSON, with the step 1 numbers of WP-5.
fn stats_json_value(s: &WaveStats) -> serde_json::Value {
    serde_json::json!({
        "samples": s.samples,
        "seconds": s.seconds,
        "rms": s.rms,
        "rms_db": s.rms_db,
        "peak": s.peak,
        "peak_db": s.peak_db,
        "crest": s.crest,
        "speech_rms": s.speech_rms,
        "speech_rms_db": s.speech_rms_db,
        "lead_silence": s.lead_silence,
        "trail_silence": s.trail_silence,
    })
}

fn stats_json(s: &WaveStats) -> String {
    serde_json::to_string(&stats_json_value(s)).expect("the stats are JSON")
}

fn comparison_json(c: &jeuvoice_omnivoice::compare::Comparison) -> String {
    serde_json::to_string(&serde_json::json!({
        "candidate": stats_json_value(&c.candidate),
        "reference": stats_json_value(&c.reference),
        "duration_pct": c.duration_pct,
        "rms_db": c.rms_db,
        "lead_silence_diff": c.lead_silence_diff,
        "trail_silence_diff": c.trail_silence_diff,
        "duration_ok": c.duration_ok,
        "rms_ok": c.rms_ok,
    }))
    .expect("the comparison is JSON")
}

/// A little-endian reader for the parity case files of `sampling_parity.py`.
struct Cases {
    data: Vec<u8>,
    at: usize,
}

impl Cases {
    fn open(path: &Path) -> Result<Cases, Box<dyn std::error::Error>> {
        Ok(Cases { data: std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?, at: 0 })
    }

    fn take(&mut self, n: usize) -> Result<&[u8], Box<dyn std::error::Error>> {
        let end = self.at.checked_add(n).ok_or("the case file overflows")?;
        if end > self.data.len() {
            return Err(format!("the case file ends at {} bytes and needs {end}", self.data.len()).into());
        }
        let slice = &self.data[self.at..end];
        self.at = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, Box<dyn std::error::Error>> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn f32(&mut self) -> Result<f32, Box<dyn std::error::Error>> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, Box<dyn std::error::Error>> {
        let b = self.take(n * 4)?;
        Ok(b.chunks_exact(4).map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]]))).collect())
    }

    fn magic(&mut self, want: u32) -> Result<(), Box<dyn std::error::Error>> {
        let got = self.u32()?;
        if got != want {
            return Err(format!("the case file starts with {got:08X}, not {want:08X}").into());
        }
        Ok(())
    }
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

/// The position rule of a decode step on fixed cases. The input holds the scored pairs, the
/// masked flags and one noise value per pair. The output holds the chosen flat indices in the
/// engine's order: best noised score first, lower index on a tie.
fn select_cases(cases: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    const IN: u32 = 0x314C_4553;
    const OUT: u32 = 0x314C_4552;
    let mut reader = Cases::open(cases)?;
    reader.magic(IN)?;
    let count = reader.u32()?;
    let mut bytes = Vec::new();
    push_u32(&mut bytes, OUT);
    push_u32(&mut bytes, count);
    for case in 0..count {
        let codebooks = reader.u32()? as usize;
        let frames = reader.u32()? as usize;
        let k = reader.u32()? as usize;
        let temperature = reader.f32()?;
        let pairs = codebooks * frames;
        let scores = reader.f32s(pairs)?;
        let noise = reader.f32s(pairs)?;
        let masked: Vec<bool> = reader.take(pairs)?.iter().map(|&b| b != 0).collect();
        let picked = select_positions_with_noise(&scores, &masked, temperature, k, &noise);
        push_u32(&mut bytes, picked.len() as u32);
        for index in picked {
            push_u32(&mut bytes, index as u32);
        }
        if case == 0 {
            println!("{codebooks} codebooks, {frames} frames, k {k}, temperature {temperature}");
        }
    }
    std::fs::write(out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{count} position cases, written to {}", out.display());
    Ok(())
}

/// The token rule on fixed rows: the guided log-softmax, the top ten percent filter and the
/// Gumbel noise with one value per token id. The answer is the token and the confidence score.
fn sample_cases(cases: &Path, out: &Path) -> Result<(), Box<dyn std::error::Error>> {
    const IN: u32 = 0x3143_4C53;
    const OUT: u32 = 0x3143_4C52;
    let mut reader = Cases::open(cases)?;
    reader.magic(IN)?;
    let count = reader.u32()?;
    let mut bytes = Vec::new();
    push_u32(&mut bytes, OUT);
    push_u32(&mut bytes, count);
    for _ in 0..count {
        let vocab = reader.u32()? as usize;
        let mask_id = reader.u32()? as usize;
        let guidance = reader.f32()?;
        let temperature = reader.f32()?;
        let c = reader.f32s(vocab)?;
        let u = reader.f32s(vocab)?;
        let noise = reader.f32s(vocab)?;
        let mut y = vec![0.0f32; vocab];
        let (confidence, token) = sample_row_with_noise(&c, &u, guidance, mask_id, temperature, &mut y, &noise);
        push_u32(&mut bytes, token as u32);
        push_f32(&mut bytes, confidence);
    }
    std::fs::write(out, bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    println!("{count} token cases, written to {}", out.display());
    Ok(())
}
