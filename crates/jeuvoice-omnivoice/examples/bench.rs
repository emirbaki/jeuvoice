//! The bench runner of the OmniVoice voice path: a fixed sentence set in, WAVs and timings out.
//!
//! `bench render` loads the voice the way the app does (the base model, the tr3+burst1 adapter,
//! the Sami preset and its reference prompt), then renders every item with every seed and writes
//! one WAV per render plus `timings.jsonl`. `bench inpaint` re-does one word of a take a few
//! times, the way the Redo word picker does, and times it the same way. `bench golden` renders
//! one fixed short text so a test can compare the decode tokens of a later build with these.
//!
//! Build:
//!
//!     scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release --example bench
//!
//! Run the baseline:
//!
//!     target\release\examples\bench.exe render --sentences D:\MLProjelerim\tts_lab\data\bench\sentences.jsonl --variant baseline --out D:\MLProjelerim\tts_lab\outputs\bench\baseline
//!
//! A variant is the same call with one knob: `--cfg-steps 4..24`, `--num-step 24`, `--t-shift`,
//! `--guidance`. `--weights int8` and `--batch-candidates` are accepted today and refuse to run:
//! the int8 weights and the batched candidates come in the next phase.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use jeuvoice_omnivoice::decode::{Mode, Params, Tokens};
use jeuvoice_omnivoice::duration::TrLength;
use jeuvoice_omnivoice::parts::plan_parts_pron;
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::service::{PartRequest, RATE, Voice, write_wav};
use jeuvoice_omnivoice::token_file;

/// The seeds of the bench: three per item, so the seed spread can be scored.
const SEEDS: [u64; 3] = [1, 101, 2001];

/// The position temperature of the app (`POSITION_TEMPERATURE` of `local_engine`).
const POSITION_TEMPERATURE: f32 = 5.0;

/// The text of `bench golden`. Short, so the check costs one decode.
const GOLDEN_TEXT: &str = "merhaba dünya";
const GOLDEN_SEED: u64 = 42;

fn main() {
    if let Err(e) = run() {
        eprintln!("bench failed: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("render") => render_command(&args[1..]),
        Some("inpaint") => inpaint_command(&args[1..]),
        Some("retake") => retake_command(&args[1..]),
        Some("golden") => golden_command(&args[1..]),
        _ => Err(usage().into()),
    }
}

fn usage() -> String {
    let mut text = String::new();
    text.push_str("usage:\n");
    text.push_str("  bench render  --sentences <jsonl> --variant <name> --out <dir> [knobs] [--limit N] [--ids a,b]\n");
    text.push_str(
        "  bench inpaint --take <wav> --tokens <file> --text-file <txt> --words <json> --redo i,j --variant <name> --out <dir> [knobs]\n",
    );
    text.push_str("  bench retake  --sentences <jsonl> --ids <id> --variant <name> --out <dir> [knobs]\n");
    text.push_str("  bench golden  <out.bin> [--preset <dir>]\n");
    text.push_str("knobs: --num-step N --t-shift X --guidance G --cfg-steps a..b --weights f16|int8 --batch-candidates N\n");
    text.push_str("       --seeds 1,101,2001  --model <dir>  --adapter <dir>  --adapter-scale X\n");
    text.push_str("       --preset <dir>  --ref <wav>  --ref-text <text>  --tr-rate X  --prompt <file>\n");
    text.push_str("       --no-adapter  --no-prompt  --no-warm (skip the one-step shape warm-up)");
    text
}

/// The knobs of one variant. Every default is the app's value of 2026-12-06.
struct Knobs {
    num_step: usize,
    t_shift: f32,
    guidance: f32,
    /// Guidance only on these steps; outside them the conditioned row alone. `None` is today.
    cfg_steps: Option<(usize, usize)>,
    /// The candidates one decode loop runs. 1 is the old path: one candidate at a time.
    batch_candidates: usize,
    mode: Mode,
    position_temperature: f32,
}

impl Default for Knobs {
    fn default() -> Knobs {
        Knobs {
            num_step: 32,
            t_shift: 0.1,
            guidance: 2.5,
            cfg_steps: None,
            batch_candidates: 1,
            mode: Mode::Product,
            position_temperature: POSITION_TEMPERATURE,
        }
    }
}

impl Knobs {
    fn params(&self, seed: u64) -> Params {
        Params {
            mode: self.mode,
            guidance: self.guidance,
            num_step: self.num_step,
            t_shift: self.t_shift,
            layer_penalty: 5.0,
            position_temperature: self.position_temperature,
            class_temperature: 0.0,
            seed,
            cfg_steps: self.cfg_steps,
            ..Params::default()
        }
    }
}

/// The arguments of one command.
struct Args {
    values: Vec<String>,
}

impl Args {
    fn new(values: &[String]) -> Args {
        Args { values: values.to_vec() }
    }

    fn get(&self, name: &str) -> Option<&str> {
        let at = self.values.iter().position(|v| v == name)?;
        self.values.get(at + 1).map(String::as_str)
    }

    fn has(&self, name: &str) -> bool {
        self.values.iter().any(|v| v == name)
    }

    fn str(&self, name: &str) -> Option<String> {
        self.get(name).map(str::to_string)
    }

    fn number<T: std::str::FromStr>(&self, name: &str) -> Result<Option<T>, Box<dyn std::error::Error>> {
        match self.get(name) {
            None => Ok(None),
            Some(text) => text.parse().map(Some).map_err(|_| format!("{name} needs a number, not {text}").into()),
        }
    }

    /// `a..b`, both whole numbers. `b` may run past the step count and then does nothing.
    fn range(&self, name: &str) -> Result<Option<(usize, usize)>, Box<dyn std::error::Error>> {
        let Some(text) = self.get(name) else { return Ok(None) };
        let (a, b) = text.split_once("..").ok_or_else(|| format!("{name} needs start..end, not {text}"))?;
        let a: usize = a.trim().parse().map_err(|_| format!("{name} needs a whole number, not {a}"))?;
        let b: usize = b.trim().parse().map_err(|_| format!("{name} needs a whole number, not {b}"))?;
        if b <= a {
            return Err(format!("{name} {a}..{b} is empty").into());
        }
        Ok(Some((a, b)))
    }
}

fn knobs_of(args: &Args, preset: &Preset) -> Result<Knobs, Box<dyn std::error::Error>> {
    if let Some(weights) = args.get("--weights")
        && weights != "f16"
    {
        return Err("only --weights f16 runs today; the int8 weights are the next task".into());
    }
    let batch: usize = args.number("--batch-candidates")?.unwrap_or(1);
    if batch == 0 {
        return Err("--batch-candidates needs at least one candidate".into());
    }
    let mut knobs = Knobs { num_step: preset.num_step, guidance: preset.guidance, batch_candidates: batch, ..Knobs::default() };
    if let Some(value) = args.number("--num-step")? {
        knobs.num_step = value;
    }
    if let Some(value) = args.number("--t-shift")? {
        knobs.t_shift = value;
    }
    if let Some(value) = args.number("--guidance")? {
        knobs.guidance = value;
    }
    knobs.cfg_steps = args.range("--cfg-steps")?;
    Ok(knobs)
}

/// The render settings of the Sami preset, as the app reads them.
struct Preset {
    dir: PathBuf,
    guidance: f32,
    num_step: usize,
    adapter_scale: f32,
    adapter_repo: Option<String>,
    ref_wav: Option<String>,
    ref_text: String,
}

impl Preset {
    fn load(dir: &Path) -> Result<Preset, Box<dyn std::error::Error>> {
        let path = dir.join("preset.json");
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Preset {
            dir: dir.to_path_buf(),
            guidance: json["guidance"].as_f64().unwrap_or(2.5) as f32,
            num_step: json["num_step"].as_u64().unwrap_or(32) as usize,
            adapter_scale: json["adapter_scale"].as_f64().unwrap_or(1.0) as f32,
            adapter_repo: json["model"]["adapter"]["HfRepo"]["repo"].as_str().map(str::to_string),
            ref_wav: json["ref_audio"].as_str().map(str::to_string),
            ref_text: json["ref_text"].as_str().unwrap_or("").to_string(),
        })
    }

    /// The adapter folder of the preset repo: `owner__name` under the app data models folder.
    fn adapter_dir(&self, models: &Path) -> Option<PathBuf> {
        let repo = self.adapter_repo.as_ref()?;
        jeuvoice_omnivoice::paths::adapter_dir_of(models, &repo.replace('/', "__"))
    }

    /// The `tr_rate` of the adapter folder's `render_defaults.json`, else the app's 7.55.
    fn tr_rate(&self, models: &Path) -> f32 {
        let Some(adapter) = self.adapter_dir(models) else { return 7.55 };
        let path = adapter.join("render_defaults.json");
        std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|json| json["tr_rate"].as_f64())
            .map(|v| v as f32)
            .unwrap_or(7.55)
    }
}

/// A peak video memory sampler: the whole card, because WDDM does not report per process.
struct Vram {
    peak: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Vram {
    fn start() -> Vram {
        let peak = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let thread_peak = peak.clone();
        let thread_stop = stop.clone();
        let handle = std::thread::spawn(move || {
            while !thread_stop.load(Ordering::Relaxed) {
                if let Some(used) = used_vram_mb() {
                    thread_peak.fetch_max(used, Ordering::Relaxed);
                }
                std::thread::sleep(Duration::from_millis(200));
            }
        });
        Vram { peak, stop, handle: Some(handle) }
    }

    fn reset(&self) {
        self.peak.store(0, Ordering::Relaxed);
    }

    fn peak_mb(&self) -> u64 {
        self.peak.load(Ordering::Relaxed)
    }
}

impl Drop for Vram {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

/// The used video memory of the whole card, in MiB.
fn used_vram_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// One line of the sentence set.
#[derive(Clone)]
struct Sentence {
    id: String,
    kind: String,
    text: String,
    terms: Option<serde_json::Value>,
}

fn read_sentences(path: &Path) -> Result<Vec<Sentence>, Box<dyn std::error::Error>> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with("//") {
            continue;
        }
        let json: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{} line {}: {e}", path.display(), n + 1))?;
        let id = json["id"].as_str().ok_or_else(|| format!("{} line {}: no id", path.display(), n + 1))?;
        let text = json["text"].as_str().ok_or_else(|| format!("{} line {}: no text", path.display(), n + 1))?;
        out.push(Sentence {
            id: id.to_string(),
            kind: json["kind"].as_str().unwrap_or("other").to_string(),
            text: text.to_string(),
            terms: json.get("terms").cloned(),
        });
    }
    Ok(out)
}

fn terms_of(sentence: &Sentence, key: &str) -> Vec<String> {
    sentence
        .terms
        .as_ref()
        .and_then(|t| t[key].as_array())
        .map(|list| list.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// The model, the adapter, the preset prompt, one loaded voice, and the cold and warm load times.
struct Loaded {
    voice: Voice,
    prompt: Option<ClonePrompt>,
    tr: TrLength,
    preset: Preset,
    cold_s: f64,
    warm_s: f64,
}

fn load(args: &Args) -> Result<Loaded, Box<dyn std::error::Error>> {
    let appdata = std::env::var("APPDATA").ok();
    let models = jeuvoice_omnivoice::paths::data_models_dir(None, appdata.as_deref())?;
    let preset_dir = match args.str("--preset") {
        Some(dir) => PathBuf::from(dir),
        None => models.parent().map(|p| p.join("presets").join("Sami")).unwrap_or_else(|| PathBuf::from("presets/Sami")),
    };
    let preset = Preset::load(&preset_dir)?;

    let model_dir = match args.str("--model") {
        Some(dir) => PathBuf::from(dir),
        None => jeuvoice_omnivoice::config::model_dir(
            &jeuvoice_omnivoice::config::default_cache_root(),
            std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref(),
        )?,
    };
    let adapter = match args.str("--adapter") {
        Some(dir) => Some(PathBuf::from(dir)),
        None if args.has("--no-adapter") => None,
        None => preset.adapter_dir(&models),
    };
    let scale: f32 = args.number("--adapter-scale")?.unwrap_or(preset.adapter_scale);

    // The prompt first: the clone encoder holds about 1 GB, and the 4 GB card fits one family at
    // a time. The app releases the encoder before the voice model loads.
    let clip = args.str("--ref").map(PathBuf::from).or_else(|| preset.ref_wav.as_ref().map(|name| preset.dir.join(name)));
    let ref_text = args.str("--ref-text").unwrap_or_else(|| preset.ref_text.clone());
    let prompt = match args.str("--prompt") {
        Some(file) => Some(ClonePrompt::read(Path::new(&file))?),
        None if args.has("--no-prompt") => None,
        None => match clip {
            Some(clip) if clip.is_file() => Some(make_prompt(&clip, &ref_text)?),
            _ => None,
        },
    };

    let cache = models.parent().map(|p| p.join("weights-cache"));
    let started = Instant::now();
    let (first, host) = Voice::load_cached(&model_dir, adapter.as_deref(), scale, cache.as_deref(), true)?;
    let cold_s = started.elapsed().as_secs_f64();
    // The warm load is the app's second load: the prepared weights come straight from host RAM.
    // The first voice goes before the second opens the card, or the two do not fit on 4 GB.
    let (voice, warm_s) = match host {
        Some(host) => {
            drop(first);
            let started = Instant::now();
            let voice = Voice::load_from_host(&model_dir, &host)?;
            (voice, started.elapsed().as_secs_f64())
        }
        None => (first, cold_s),
    };
    eprintln!(
        "load: cold {cold_s:.2} s, warm {warm_s:.2} s; adapter {} at scale {scale}; prompt {}",
        adapter.as_ref().map_or("none".to_string(), |p| p.display().to_string()),
        prompt.as_ref().map_or("none".to_string(), |p| format!("{} frames", p.frames()))
    );
    let tr = TrLength { on: true, rate: Some(args.number("--tr-rate")?.unwrap_or_else(|| preset.tr_rate(&models))) };
    Ok(Loaded { voice, prompt, tr, preset, cold_s, warm_s })
}

/// The clone prompt of a reference clip, with the app's front end.
fn make_prompt(clip: &Path, text: &str) -> Result<ClonePrompt, Box<dyn std::error::Error>> {
    use jeuvoice_core::audio;
    use jeuvoice_omnivoice::audio_encode::release_encoder;
    use jeuvoice_omnivoice::audio_prep::{HOP, prepare_wave, rms};

    let decoded = audio::decode(clip).map_err(|e| format!("{}: {e}", clip.display()))?;
    let wav24 = audio::resample_sinc(&decoded, 24_000);
    let level = rms(&wav24.samples);
    let samples = prepare_wave(&wav24.samples, 24_000);
    if samples.len() < 2 * HOP {
        return Err(format!("{} has no clear speech after the trim", clip.display()).into());
    }
    let wav16 = audio::resample_sinc(&audio::Audio { samples: samples.clone(), rate: 24_000 }, 16_000);
    let ids = jeuvoice_omnivoice::audio_encode::encode_reference(&samples, &wav16.samples)?;
    // The encoder thread keeps its model otherwise, and the voice model needs the card.
    release_encoder().ok();
    Ok(ClonePrompt::new(ids, level, text.to_string())?)
}

/// Writes the `[8, T]` tokens as a part token file (little-endian i32, codebook-major).
fn write_tokens(path: &Path, tokens: &Tokens) -> Result<(), Box<dyn std::error::Error>> {
    token_file::write(path, tokens)?;
    Ok(())
}

fn render_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::new(argv);
    let sentences_path = PathBuf::from(args.get("--sentences").ok_or("render needs --sentences <jsonl>")?);
    let variant = args.str("--variant").ok_or("render needs --variant <name>")?;
    let out = PathBuf::from(args.get("--out").ok_or("render needs --out <dir>")?);
    let seeds: Vec<u64> = match args.str("--seeds") {
        Some(text) => text.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?,
        None => SEEDS.to_vec(),
    };
    let warm_up = !args.has("--no-warm");
    std::fs::create_dir_all(&out)?;

    let mut sentences = read_sentences(&sentences_path)?;
    if let Some(ids) = args.str("--ids") {
        let keep: Vec<String> = ids.split(',').map(|s| s.trim().to_string()).collect();
        sentences.retain(|s| keep.contains(&s.id));
    }
    if let Some(limit) = args.number::<usize>("--limit")? {
        sentences.truncate(limit);
    }

    // The idle level is read before the model loads: the peak of a run must be the whole card of
    // a render, model and activations, above the desktop's own use.
    let idle = used_vram_mb().unwrap_or(0);
    let loaded = load(&args)?;
    let knobs = knobs_of(&args, &loaded.preset)?;
    let vram = Vram::start();
    eprintln!("idle video memory {idle} MiB; {} items x {} seeds", sentences.len(), seeds.len());

    let mut rows: Vec<serde_json::Value> = Vec::new();
    rows.push(serde_json::json!({
        "kind": "meta",
        "variant": variant,
        "sentences": sentences_path.display().to_string(),
        "load_cold_s": loaded.cold_s,
        "load_warm_s": loaded.warm_s,
        "prompt_frames": loaded.prompt.as_ref().map(|p| p.frames()).unwrap_or(0),
        "tr_rate": loaded.tr.rate,
        "num_step": knobs.num_step,
        "t_shift": knobs.t_shift,
        "guidance": knobs.guidance,
        "cfg_steps": knobs.cfg_steps.map(|(a, b)| format!("{a}..{b}")),
        "seeds": seeds,
        "idle_vram_mb": idle,
        "started": now(),
    }));

    for sentence in &sentences {
        let parts = plan_parts_pron(&sentence.text, &terms_of(sentence, "en"), &terms_of(sentence, "quote"), &[], &[]);
        if parts.len() != 1 {
            return Err(format!("item {} gives {} parts; the bench needs one model input per item", sentence.id, parts.len()).into());
        }
        let part = &parts[0];
        let language = Some(part.language.as_str());
        // One step fills the two graphs of this sequence length and the cuBLAS heuristics, so the
        // timed seeds pay no first-call cost.
        if warm_up {
            let warm = PartRequest {
                text: &part.text,
                language,
                instruct: None,
                prompt: loaded.prompt.as_ref(),
                params: Params { num_step: 1, ..knobs.params(0) },
                speed: 1.0,
                tr: loaded.tr,
            };
            loaded.voice.render_tokens(&warm, &mut |_, _| {}, None)?;
        }
        for &seed in &seeds {
            let req = PartRequest {
                text: &part.text,
                language,
                instruct: None,
                prompt: loaded.prompt.as_ref(),
                params: knobs.params(seed),
                speed: 1.0,
                tr: loaded.tr,
            };
            vram.reset();
            let started = Instant::now();
            let (tokens, stages) = loaded.voice.render_tokens_timed(&req, &mut |_, _| {}, None, true)?;
            let wave_started = Instant::now();
            let wave = loaded.voice.wave_from_tokens(&tokens, loaded.prompt.as_ref().map(|p| p.rms))?;
            let decoder_s = wave_started.elapsed().as_secs_f64();
            let total_s = started.elapsed().as_secs_f64();
            let audio_s = wave.len() as f64 / RATE as f64;
            let wav = out.join(format!("{}_s{seed}.wav", sentence.id));
            write_wav(&wav, &wave, RATE)?;
            let tokens_path = out.join(format!("{}_s{seed}.tokens", sentence.id));
            write_tokens(&tokens_path, &tokens)?;
            let peak = vram.peak_mb().saturating_sub(idle);
            println!(
                "{} s{seed}: {} frames, {:.2} s audio, {:.2} s total, RTF {:.2}, peak +{peak} MiB",
                sentence.id,
                tokens.len,
                audio_s,
                total_s,
                total_s / audio_s.max(1e-9)
            );
            rows.push(item_row(
                sentence,
                &part.text,
                seed,
                part.language.as_str(),
                &tokens,
                &stages,
                decoder_s,
                total_s,
                audio_s,
                peak,
                &wav,
                &tokens_path,
            ));
        }
    }
    rows.push(serde_json::json!({
        "kind": "end",
        "peak_vram_mb": vram.peak_mb().saturating_sub(idle),
        "finished": now(),
    }));
    write_jsonl(&out.join("timings.jsonl"), &rows)?;
    eprintln!("wrote {}", out.join("timings.jsonl").display());
    Ok(())
}

fn inpaint_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use jeuvoice_omnivoice::inpaint::{CONTEXT_S, PAD_S, TimedWord, context_window, pick_span};
    use jeuvoice_omnivoice::service::InpaintRequest;

    let args = Args::new(argv);
    let take = PathBuf::from(args.get("--take").ok_or("inpaint needs --take <part wav>")?);
    let tokens_path = PathBuf::from(args.get("--tokens").ok_or("inpaint needs --tokens <part tokens>")?);
    let part_text = match args.str("--text-file") {
        // A Turkish text on the PowerShell command line can reach the program in the console
        // code page, so a file is the safe way to hand over the take's text.
        Some(file) => std::fs::read_to_string(&file).map_err(|e| format!("{file}: {e}"))?,
        None => args.str("--text").ok_or("inpaint needs --text <the part text> or --text-file <path>")?,
    };
    let words_path = PathBuf::from(args.get("--words").ok_or("inpaint needs --words <json>")?);
    let redo: Vec<usize> = args
        .str("--redo")
        .ok_or("inpaint needs --redo i,j (0-based word indices)")?
        .split(',')
        .map(|s| s.trim().parse())
        .collect::<Result<_, _>>()?;
    let variant = args.str("--variant").ok_or("inpaint needs --variant <name>")?;
    let out = PathBuf::from(args.get("--out").ok_or("inpaint needs --out <dir>")?);
    let seeds: Vec<u64> = match args.str("--seeds") {
        Some(text) => text.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?,
        None => vec![101, 102, 103],
    };
    let language = args.str("--language").unwrap_or_else(|| "tr".into());
    std::fs::create_dir_all(&out)?;

    let words: Vec<TimedWord> = read_words(&words_path)?;
    let known = token_file::read(&tokens_path)?;
    let part = jeuvoice_core::audio::decode(&take)?;
    let part_samples = part.samples;

    let idle = used_vram_mb().unwrap_or(0);
    let loaded = load(&args)?;
    let knobs = knobs_of(&args, &loaded.preset)?;
    let vram = Vram::start();
    let mut rows: Vec<serde_json::Value> = Vec::new();
    rows.push(serde_json::json!({
        "kind": "meta",
        "variant": variant,
        "take": take.display().to_string(),
        "part_frames": known.len,
        "words": words.len(),
        "redo": redo,
        "load_cold_s": loaded.cold_s,
        "load_warm_s": loaded.warm_s,
        "num_step": knobs.num_step,
        "cfg_steps": knobs.cfg_steps.map(|(a, b)| format!("{a}..{b}")),
        "seeds": seeds,
        "idle_vram_mb": idle,
        "started": now(),
    }));

    for &word_index in &redo {
        let pick = pick_span(&words, word_index, known.len, PAD_S)
            .ok_or_else(|| format!("the word {word_index} has no span in the {} frames of the take", known.len))?;
        let window = context_window(&words, pick.frames.clone(), known.len, PAD_S, CONTEXT_S);
        eprintln!(
            "word {word_index} {:?}: frames {}..{} of {} ({} new), window {}..{}, tail {}",
            pick.text, pick.frames.start, pick.frames.end, known.len, pick.new_frames, window.start, window.end, pick.tail
        );
        let slug: String = pick.text.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
        let make = |seed: u64| InpaintRequest {
            text: &part_text,
            language: Some(language.as_str()),
            instruct: None,
            prompt: loaded.prompt.as_ref(),
            params: knobs.params(seed),
            known: &known,
            span: pick.frames.clone(),
            new_frames: pick.new_frames,
            tail: pick.tail,
            take_samples: Some(&part_samples),
            window: Some(window.clone()),
        };
        if knobs.batch_candidates > 1 && seeds.len() > 1 {
            // The same window, every seed in one decode loop. Then each seed alone, so the
            // tokens of the batch and of the single runs can be compared.
            vram.reset();
            let started = Instant::now();
            let (audios, stages) = loaded.voice.render_inpaint_many(&make(seeds[0]), &seeds, &mut |_, _| {}, None, true)?;
            let batch_s = started.elapsed().as_secs_f64();
            let peak = vram.peak_mb().saturating_sub(idle);
            let audio_s = audios[0].wave.len() as f64 / RATE as f64;
            for (i, audio) in audios.iter().enumerate() {
                write_wav(&out.join(format!("w{word_index:02}_{slug}_b{}.wav", seeds[i])), &audio.wave, RATE)?;
            }
            let mut single_s = 0.0f64;
            let mut diffs = Vec::new();
            for (i, &seed) in seeds.iter().enumerate() {
                let started = Instant::now();
                let (one, _) = loaded.voice.render_inpaint_timed(&make(seed), &mut |_, _| {}, None, true)?;
                single_s += started.elapsed().as_secs_f64();
                let batched = audios[i].tokens.as_ref().expect("the batch keeps the tokens");
                let single = one.tokens.as_ref().expect("a single render keeps the tokens");
                diffs.push(serde_json::json!({
                    "seed": seed,
                    "tokens": single.len * single.codebooks,
                    "differ": batched.ids.iter().zip(&single.ids).filter(|(a, b)| a != b).count(),
                }));
            }
            println!(
                "word {word_index} {:?}: {} candidates batched in {:.2} s against {:.2} s one by one (x{:.2}), {:.2} s audio, peak +{peak} MiB",
                pick.text,
                seeds.len(),
                batch_s,
                single_s,
                single_s / batch_s.max(1e-9),
                audio_s
            );
            rows.push(serde_json::json!({
                "kind": "batch",
                "variant": variant,
                "word_index": word_index,
                "word": pick.text,
                "span": [pick.frames.start, pick.frames.end],
                "new_frames": pick.new_frames,
                "window": [window.start, window.end],
                "tail": pick.tail,
                "candidates": seeds.len(),
                "batch_s": batch_s,
                "single_s": single_s,
                "speedup": single_s / batch_s.max(1e-9),
                "audio_s": audio_s,
                "prep_s": stages.prep_s,
                "decode_s": stages.decode_s,
                "step_cond_s": stages.steps.cond_s(),
                "step_uncond_s": stages.steps.uncond_s(),
                "peak_vram_mb": peak,
                "identity": diffs,
            }));
            continue;
        }
        for &seed in &seeds {
            let req = make(seed);
            vram.reset();
            let started = Instant::now();
            let (audio, stages) = loaded.voice.render_inpaint_timed(&req, &mut |_, _| {}, None, true)?;
            let total_s = started.elapsed().as_secs_f64();
            let audio_s = audio.wave.len() as f64 / RATE as f64;
            let wav = out.join(format!("w{word_index:02}_{slug}_c{seed}.wav"));
            write_wav(&wav, &audio.wave, RATE)?;
            let peak = vram.peak_mb().saturating_sub(idle);
            println!(
                "word {word_index} {:?} seed {seed}: {:.2} s audio in {:.2} s, RTF {:.2}, peak +{peak} MiB",
                pick.text,
                audio_s,
                total_s,
                total_s / audio_s.max(1e-9)
            );
            rows.push(serde_json::json!({
                "kind": "item",
                "variant": variant,
                "word_index": word_index,
                "word": pick.text,
                "seed": seed,
                "span": [pick.frames.start, pick.frames.end],
                "new_frames": pick.new_frames,
                "window": [window.start, window.end],
                "tail": pick.tail,
                "frames": audio.tokens.as_ref().map(|t| t.len),
                "audio_s": audio_s,
                "prep_s": stages.prep_s,
                "decode_s": stages.decode_s,
                "decoder_s": total_s - stages.prep_s - stages.decode_s,
                "step_cond_s": stages.steps.cond_s(),
                "step_uncond_s": stages.steps.uncond_s(),
                "total_s": total_s,
                "rtf": total_s / audio_s.max(1e-9),
                "peak_vram_mb": peak,
                "wav": wav.display().to_string(),
            }));
        }
    }
    rows.push(serde_json::json!({
        "kind": "end",
        "peak_vram_mb": vram.peak_mb().saturating_sub(idle),
        "finished": now(),
    }));
    write_jsonl(&out.join("timings_inpaint.jsonl"), &rows)?;
    eprintln!("wrote {}", out.join("timings_inpaint.jsonl").display());
    Ok(())
}

/// The word list of an inpaint take: `[{"text": "damara", "start": 1.2, "end": 1.6}, ...]`.
fn read_words(path: &Path) -> Result<Vec<jeuvoice_omnivoice::inpaint::TimedWord>, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let list = json.as_array().ok_or_else(|| format!("{} is not a JSON array of words", path.display()))?;
    let mut out = Vec::with_capacity(list.len());
    for (n, word) in list.iter().enumerate() {
        out.push(jeuvoice_omnivoice::inpaint::TimedWord {
            text: word["text"].as_str().ok_or_else(|| format!("{} word {n}: no text", path.display()))?.to_string(),
            start: word["start"].as_f64().ok_or_else(|| format!("{} word {n}: no start", path.display()))?,
            end: word["end"].as_f64().ok_or_else(|| format!("{} word {n}: no end", path.display()))?,
        });
    }
    Ok(out)
}

/// The paragraph retake: N candidates of one part in one decode loop against N single runs.
///
/// This is the "Try 3 more" path: the same part text and prompt, three seeds. The batched run
/// writes `part N: <id>_b<seed>.wav`, the single runs are timed for the comparison, and the tokens
/// of each candidate are compared with its single run.
fn retake_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::new(argv);
    let sentences_path = PathBuf::from(args.get("--sentences").ok_or("retake needs --sentences <jsonl>")?);
    let variant = args.str("--variant").ok_or("retake needs --variant <name>")?;
    let out = PathBuf::from(args.get("--out").ok_or("retake needs --out <dir>")?);
    let seeds: Vec<u64> = match args.str("--seeds") {
        Some(text) => text.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?,
        None => SEEDS.to_vec(),
    };
    std::fs::create_dir_all(&out)?;
    let mut sentences = read_sentences(&sentences_path)?;
    if let Some(ids) = args.str("--ids") {
        let keep: Vec<String> = ids.split(',').map(|s| s.trim().to_string()).collect();
        sentences.retain(|s| keep.contains(&s.id));
    }
    let idle = used_vram_mb().unwrap_or(0);
    let loaded = load(&args)?;
    let knobs = knobs_of(&args, &loaded.preset)?;
    let vram = Vram::start();
    let mut rows: Vec<serde_json::Value> = Vec::new();
    for sentence in &sentences {
        let parts = plan_parts_pron(&sentence.text, &terms_of(sentence, "en"), &terms_of(sentence, "quote"), &[], &[]);
        let part = parts.first().ok_or_else(|| format!("item {} gives no part", sentence.id))?;
        let make = |seed: u64| PartRequest {
            text: &part.text,
            language: Some(part.language.as_str()),
            instruct: None,
            prompt: loaded.prompt.as_ref(),
            params: knobs.params(seed),
            speed: 1.0,
            tr: loaded.tr,
        };
        // The shape of this part is new to the graph cache: one control step fills it.
        loaded.voice.render_tokens(&PartRequest { params: Params { num_step: 1, ..knobs.params(0) }, ..make(0) }, &mut |_, _| {}, None)?;
        vram.reset();
        let started = Instant::now();
        let (audios, stages) = loaded.voice.render_many(&make(seeds[0]), &seeds, &mut |_, _| {}, None, true)?;
        let batch_s = started.elapsed().as_secs_f64();
        let peak = vram.peak_mb().saturating_sub(idle);
        let audio_s = audios[0].wave.len() as f64 / RATE as f64;
        for (i, audio) in audios.iter().enumerate() {
            let wav = out.join(format!("{}_b{}.wav", sentence.id, seeds[i]));
            write_wav(&wav, &audio.wave, RATE)?;
            // The same row shape as `bench render`, so `bench_score` and `bench_ab` read the
            // batched takes like any other folder.
            rows.push(serde_json::json!({
                "kind": "item",
                "id": sentence.id,
                "item_kind": sentence.kind,
                "seed": seeds[i],
                "language": part.language,
                "text": sentence.text,
                "text_norm": part.text,
                "frames": audio.tokens.as_ref().map(|t| t.len),
                "audio_s": audio.wave.len() as f64 / RATE as f64,
                "prep_s": stages.prep_s,
                "decode_s": stages.decode_s,
                "decoder_s": 0.0,
                "step_cond_s": stages.steps.cond_s(),
                "step_uncond_s": stages.steps.uncond_s(),
                "guided_steps": stages.steps.steps.iter().filter(|s| s.guided).count(),
                "total_s": batch_s,
                "rtf": batch_s / (audio.wave.len() as f64 / RATE as f64).max(1e-9),
                "peak_vram_mb": peak,
                "wav": wav.display().to_string(),
                "tokens": serde_json::Value::Null,
                "batch": true,
            }));
        }
        let mut single_s = 0.0f64;
        let mut identity = Vec::new();
        for (i, &seed) in seeds.iter().enumerate() {
            let started = Instant::now();
            let (one, _) = loaded.voice.render_many(&make(seed), &[seed], &mut |_, _| {}, None, true)?;
            single_s += started.elapsed().as_secs_f64();
            let batched = audios[i].tokens.as_ref().expect("the batch keeps the tokens");
            let single = one[0].tokens.as_ref().expect("a single render keeps the tokens");
            identity.push(serde_json::json!({
                "seed": seed,
                "frames": single.len,
                "differ": batched.ids.iter().zip(&single.ids).filter(|(a, b)| a != b).count(),
            }));
        }
        println!(
            "{}: {} candidates batched in {:.2} s against {:.2} s one by one (x{:.2}), {:.2} s audio, peak +{peak} MiB",
            sentence.id,
            seeds.len(),
            batch_s,
            single_s,
            single_s / batch_s.max(1e-9),
            audio_s
        );
        rows.push(serde_json::json!({
            "kind": "batch",
            "variant": variant,
            "id": sentence.id,
            "candidates": seeds.len(),
            "frames": audios[0].tokens.as_ref().map(|t| t.len),
            "batch_s": batch_s,
            "single_s": single_s,
            "speedup": single_s / batch_s.max(1e-9),
            "audio_s": audio_s,
            "prep_s": stages.prep_s,
            "decode_s": stages.decode_s,
            "step_cond_s": stages.steps.cond_s(),
            "step_uncond_s": stages.steps.uncond_s(),
            "peak_vram_mb": peak,
            "identity": identity,
        }));
    }
    rows.push(serde_json::json!({
        "kind": "end",
        "peak_vram_mb": vram.peak_mb().saturating_sub(idle),
        "finished": now(),
    }));
    write_jsonl(&out.join("timings.jsonl"), &rows)?;
    eprintln!("wrote {}", out.join("timings.jsonl").display());
    Ok(())
}

/// One item row of `timings.jsonl`.
#[allow(clippy::too_many_arguments)]
fn item_row(
    sentence: &Sentence,
    part_text: &str,
    seed: u64,
    language: &str,
    tokens: &Tokens,
    stages: &jeuvoice_omnivoice::service::TokenStages,
    decoder_s: f64,
    total_s: f64,
    audio_s: f64,
    peak_mb: u64,
    wav: &Path,
    tokens_path: &Path,
) -> serde_json::Value {
    serde_json::json!({
        "kind": "item",
        "id": sentence.id,
        "item_kind": sentence.kind,
        "seed": seed,
        "language": language,
        "text": sentence.text,
        "text_norm": part_text,
        "frames": tokens.len,
        "audio_s": audio_s,
        "prep_s": stages.prep_s,
        "decode_s": stages.decode_s,
        "decoder_s": decoder_s,
        "step_cond_s": stages.steps.cond_s(),
        "step_uncond_s": stages.steps.uncond_s(),
        "guided_steps": stages.steps.steps.iter().filter(|s| s.guided).count(),
        "total_s": total_s,
        "rtf": total_s / audio_s.max(1e-9),
        "peak_vram_mb": peak_mb,
        "wav": wav.display().to_string(),
        "tokens": tokens_path.display().to_string(),
    })
}

fn golden_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(argv.first().ok_or("golden needs an output file")?);
    let args = Args::new(argv);
    let loaded = load(&args)?;
    let params = Knobs { cfg_steps: None, ..Knobs::default() }.params(GOLDEN_SEED);
    let req = PartRequest { text: GOLDEN_TEXT, language: Some("tr"), instruct: None, prompt: None, params, speed: 1.0, tr: loaded.tr };
    let tokens = loaded.voice.render_tokens(&req, &mut |_, _| {}, None)?;
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let json = serde_json::json!({
        "note": "the tokens of the default decode path; tests/decode_golden.rs compares a later build with these",
        "text": GOLDEN_TEXT,
        "frames": tokens.len,
        "params": {
            "mode": "product",
            "guidance": params.guidance,
            "num_step": params.num_step,
            "t_shift": params.t_shift,
            "layer_penalty": params.layer_penalty,
            "position_temperature": params.position_temperature,
            "class_temperature": params.class_temperature,
            "seed": params.seed,
            "cfg_steps": serde_json::Value::Null,
        },
        "ids": tokens.ids,
    });
    std::fs::write(&out, serde_json::to_string_pretty(&json)?)?;
    println!("{}: {} codebooks x {} frames, written to {}", GOLDEN_TEXT, tokens.codebooks, tokens.len, out.display());
    Ok(())
}

fn write_jsonl(path: &Path, rows: &[serde_json::Value]) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Write;
    let mut file = std::io::BufWriter::new(std::fs::File::create(path)?);
    for row in rows {
        writeln!(file, "{}", serde_json::to_string(row)?)?;
    }
    Ok(())
}

fn now() -> String {
    let seconds = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    seconds.to_string()
}
