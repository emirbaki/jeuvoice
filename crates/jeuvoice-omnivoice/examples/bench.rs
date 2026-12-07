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
use jeuvoice_omnivoice::text::Bpe;
use jeuvoice_omnivoice::token_file;
use jeuvoice_omnivoice::weights::WeightFormat;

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
        Some("calibrate") => calibrate_command(&args[1..]),
        Some("sensitivity") => sensitivity_command(&args[1..]),
        Some("tokens") => tokens_command(&args[1..]),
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
    text.push_str("  bench calibrate --sentences <jsonl> [--alpha 0.5] [--limit N]  (writes the SmoothQuant stats)\n");
    text.push_str("  bench sensitivity --sentences <jsonl> [--limit N] [--layers a..b] [--out <dir>]\n");
    text.push_str("  bench sensitivity --sentences <jsonl> --keep-f16 <spec> [--alpha X] --variant <name>  (one variant)\n");
    text.push_str("  bench tokens  --sentences <jsonl> --ids p01,p04 [--pronounce \"a=b\"] [--words a,b] [--out <json>]\n");
    text.push_str("  bench golden  <out.bin> [--preset <dir>]\n");
    text.push_str("knobs: --num-step N --t-shift X --guidance G --cfg-steps a..b --weights f16|int8|w8a8 --batch-candidates N\n");
    text.push_str("       --keep-f16 <spec>  --alpha X  --pronounce \"from=to;from=to\"\n");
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
    /// f16 everywhere, or int8 codes for the four linear matrices of each block.
    weights: WeightFormat,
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
            weights: WeightFormat::F16,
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

/// The weight format of the run: --weights f16|int8, default f16.
fn weight_format_of(args: &Args) -> Result<WeightFormat, Box<dyn std::error::Error>> {
    match args.get("--weights") {
        None => Ok(WeightFormat::F16),
        Some(tag) => WeightFormat::from_tag(tag).ok_or_else(|| format!("--weights needs f16 or int8, not {tag}").into()),
    }
}

fn knobs_of(args: &Args, preset: &Preset, weights: WeightFormat) -> Result<Knobs, Box<dyn std::error::Error>> {
    let batch: usize = args.number("--batch-candidates")?.unwrap_or(1);
    if batch != 1 {
        return Err("--batch-candidates is a stub: batched candidates come with the int8 task".into());
    }
    let mut knobs = Knobs { num_step: preset.num_step, guidance: preset.guidance, weights, ..Knobs::default() };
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
    /// The bytes of the model weights in the arena.
    weight_bytes: usize,
    /// The SmoothQuant stats file of this model, next to the weight cache.
    smooth_path: PathBuf,
}

fn load(args: &Args, format: WeightFormat) -> Result<Loaded, Box<dyn std::error::Error>> {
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
    let keep = jeuvoice_omnivoice::weights::KeepF16::parse(args.get("--keep-f16").unwrap_or(""))?;
    let alpha: Option<f32> = args.number("--alpha")?;
    let started = Instant::now();
    let (first, host) = Voice::load_tuned(&model_dir, adapter.as_deref(), scale, cache.as_deref(), true, format, &keep, alpha)?;
    let cold_s = started.elapsed().as_secs_f64();
    let weight_bytes = first.weight_bytes();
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
        "load: cold {cold_s:.2} s, warm {warm_s:.2} s; adapter {} at scale {scale}; prompt {}; weights {} MB ({})",
        adapter.as_ref().map_or("none".to_string(), |p| p.display().to_string()),
        prompt.as_ref().map_or("none".to_string(), |p| format!("{} frames", p.frames())),
        weight_bytes / (1024 * 1024),
        format.tag()
    );
    let tr = TrLength { on: true, rate: Some(args.number("--tr-rate")?.unwrap_or_else(|| preset.tr_rate(&models))) };
    // The W8A8 load reads these stats and the calibration writes them, so both name the file the
    // same way: next to the weight cache, keyed by the model, the adapter and the strength.
    let cache_dir = models.parent().map(|p| p.join("weights-cache")).unwrap_or_else(|| PathBuf::from("."));
    let smooth_path = jeuvoice_omnivoice::weights::SmoothStats::path(&cache_dir, &model_dir, adapter.as_deref(), scale)?;
    if !keep.is_empty() || alpha.is_some() {
        eprintln!(
            "keep f16: {} (alpha {}), {} kept",
            keep.spec(),
            alpha.map(|a| format!("{a:.2}")).unwrap_or_else(|| "file".into()),
            keep.names(28).len()
        );
    }
    Ok(Loaded { voice, prompt, tr, preset, cold_s, warm_s, weight_bytes, smooth_path })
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
    let pronounce = pronounce_of(&args)?;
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
    let format = weight_format_of(&args)?;
    let loaded = load(&args, format)?;
    let knobs = knobs_of(&args, &loaded.preset, format)?;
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
        "weight_bytes": loaded.weight_bytes,
        "weights": knobs.weights.tag(),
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
        let parts = plan_parts_pron(&sentence.text, &terms_of(sentence, "en"), &terms_of(sentence, "quote"), &[], &pronounce);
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
    let format = weight_format_of(&args)?;
    let loaded = load(&args, format)?;
    let knobs = knobs_of(&args, &loaded.preset, format)?;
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
        for &seed in &seeds {
            let req = InpaintRequest {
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
            vram.reset();
            let started = Instant::now();
            let (audio, stages) = loaded.voice.render_inpaint_timed(&req, &mut |_, _| {}, None, true)?;
            let total_s = started.elapsed().as_secs_f64();
            let audio_s = audio.wave.len() as f64 / RATE as f64;
            let slug: String = pick.text.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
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

/// The SmoothQuant calibration: run the f16 model over the sentence set and keep the per-channel
/// maximum of every block linear's input.
///
/// The stats go next to the weight cache, keyed by the model, the adapter and the strength, so a
/// later `--weights w8a8` run reads the same file. `--limit` keeps the run short; 30 sentences are
/// enough for the maxima.
fn calibrate_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::new(argv);
    let sentences_path = PathBuf::from(args.get("--sentences").ok_or("calibrate needs --sentences <jsonl>")?);
    let alpha: f32 = args.number("--alpha")?.unwrap_or(0.5);
    let mut sentences = read_sentences(&sentences_path)?;
    if let Some(ids) = args.str("--ids") {
        let keep: Vec<String> = ids.split(',').map(|s| s.trim().to_string()).collect();
        sentences.retain(|s| keep.contains(&s.id));
    }
    if let Some(limit) = args.number::<usize>("--limit")? {
        sentences.truncate(limit);
    }
    let loaded = load(&args, WeightFormat::F16)?;
    let knobs = knobs_of(&args, &loaded.preset, WeightFormat::F16)?;
    let mut max_x: std::collections::BTreeMap<String, Vec<f32>> = std::collections::BTreeMap::new();
    let mut failure: Option<String> = None;
    let started = Instant::now();
    for sentence in &sentences {
        let parts = plan_parts_pron(&sentence.text, &terms_of(sentence, "en"), &terms_of(sentence, "quote"), &[], &[]);
        let part = parts.first().ok_or_else(|| format!("item {} gives no part", sentence.id))?;
        let req = PartRequest {
            text: &part.text,
            language: Some(part.language.as_str()),
            instruct: None,
            prompt: loaded.prompt.as_ref(),
            params: knobs.params(1),
            speed: 1.0,
            tr: loaded.tr,
        };
        loaded.voice.forward_taps(&req, &mut |name, _arena, t| {
            if failure.is_some() || !name.starts_with("llm.layers.") {
                return;
            }
            let (rows, cols) = (t.shape()[0], t.shape()[1]);
            match loaded.voice.read_f16(t) {
                Ok(values) => {
                    let entry = max_x.entry(name.to_string()).or_insert_with(|| vec![0.0f32; cols]);
                    if entry.len() != cols {
                        failure = Some(format!("{name} changed its width to {cols}"));
                        return;
                    }
                    for r in 0..rows {
                        for (j, &v) in values[r * cols..(r + 1) * cols].iter().enumerate() {
                            let v = v.to_f32().abs();
                            if v > entry[j] {
                                entry[j] = v;
                            }
                        }
                    }
                }
                Err(e) => failure = Some(format!("{name}: {e}")),
            }
        })?;
        if let Some(why) = &failure {
            return Err(format!("the calibration read failed: {why}").into());
        }
        eprintln!("{}: {} channels so far, {:.0} s", sentence.id, max_x.len(), started.elapsed().as_secs_f64());
    }
    let stats = jeuvoice_omnivoice::weights::SmoothStats { alpha, max_x: max_x.into_iter().collect() };
    stats.write(&loaded.smooth_path)?;
    println!("{} entries for alpha {alpha}, written to {}", stats.max_x.len(), loaded.smooth_path.display());
    Ok(())
}

/// The pronunciation rows of the command line: `--pronounce "from=to;from=to"`, the same rows the
/// app's dictionary holds. The respelling goes through `plan_parts_pron`, the app's own path.
fn pronounce_of(args: &Args) -> Result<Vec<(String, String)>, Box<dyn std::error::Error>> {
    let Some(text) = args.get("--pronounce") else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for row in text.split(';').map(str::trim).filter(|r| !r.is_empty()) {
        let (from, to) = row.split_once('=').ok_or_else(|| format!("--pronounce needs from=to, not {row:?}"))?;
        out.push((from.trim().to_string(), to.trim().to_string()));
    }
    Ok(out)
}

/// The written text with the code point of every non-ASCII character, so a report can show that
/// `s` is U+0073 and `İ` is U+0130 and not `i` plus U+0307.
fn codepoints(text: &str) -> String {
    text.chars().map(|c| if c.is_ascii() { c.to_string() } else { format!("U+{:04X}", c as u32) }).collect::<Vec<_>>().join(" ")
}

/// The token ids of one text and the tokenizer pieces they name, for the text dump.
fn token_dump(
    bpe: &Bpe,
    rev: &std::collections::HashMap<u32, String>,
    text: &str,
) -> Result<(Vec<i32>, Vec<String>), Box<dyn std::error::Error>> {
    let ids = bpe.encode(text)?;
    let pieces = ids.iter().map(|id| rev.get(&(*id as u32)).cloned().unwrap_or_else(|| format!("<{id}>"))).collect();
    Ok((ids, pieces))
}

/// The text the model receives, the ids of that text, and how the tokenizer splits it.
///
/// The command exists for the "insan" probe: it shows the written sentence, the sentence after the
/// pronunciation dictionary, the cleaned text, and the token pieces. It writes a JSON next to the
/// probe output.
fn tokens_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    use unicode_normalization::UnicodeNormalization;

    let args = Args::new(argv);
    let sentences_path = PathBuf::from(args.get("--sentences").ok_or("tokens needs --sentences <jsonl>")?);
    let out =
        PathBuf::from(args.str("--out").unwrap_or_else(|| "D:\\MLProjelerim\\tts_lab\\outputs\\bench\\insan_probe\\tokens.json".into()));
    let ids_wanted: Vec<String> =
        args.str("--ids").unwrap_or_default().split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
    let words: Vec<String> = args
        .str("--words")
        .unwrap_or_else(|| "insan,insanları,İnsanın".into())
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let pronounce = pronounce_of(&args)?;
    let model = model_dir_of(&args)?;
    let bpe = Bpe::load(&model.join("tokenizer.json"))?;
    let json: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("tokenizer.json"))?)?;
    let mut rev = std::collections::HashMap::new();
    if let Some(vocab) = json["model"]["vocab"].as_object() {
        for (piece, id) in vocab {
            if let Some(id) = id.as_u64() {
                rev.insert(id as u32, piece.clone());
            }
        }
    }

    let mut report = serde_json::Map::new();
    report.insert("pronounce".into(), serde_json::json!(pronounce));
    let mut dump_sentence = |sentence: &Sentence| -> Result<(), Box<dyn std::error::Error>> {
        let parts = plan_parts_pron(&sentence.text, &terms_of(sentence, "en"), &terms_of(sentence, "quote"), &[], &pronounce);
        let part = parts.first().ok_or_else(|| format!("item {} gives no part", sentence.id))?;
        let fed = jeuvoice_omnivoice::text::combine_text(None, &part.text);
        let (ids, pieces) = token_dump(&bpe, &rev, &format!("<|text_start|>{fed}<|text_end|>"))?;
        println!("== {}", sentence.id);
        println!("  written   {}  nfc={}", codepoints(&sentence.text), sentence.text.nfc().collect::<String>() == sentence.text);
        println!("  after dict {}  nfc={}", codepoints(&part.text), part.text.nfc().collect::<String>() == part.text);
        println!(
            "  normalize {}  nfc={}",
            codepoints(&jeuvoice_omnivoice::trnorm::normalize(&part.text)),
            jeuvoice_omnivoice::trnorm::normalize(&part.text).nfc().collect::<String>()
                == jeuvoice_omnivoice::trnorm::normalize(&part.text)
        );
        println!("  model text {}  nfc={}  len={}", codepoints(&fed), fed.nfc().collect::<String>() == fed, fed.chars().count());
        println!("  ids      {ids:?}");
        println!("  pieces   {pieces:?}");
        report.insert(
            sentence.id.clone(),
            serde_json::json!({
                "written": sentence.text,
                "written_codepoints": codepoints(&sentence.text),
                "written_nfc": sentence.text.nfc().collect::<String>() == sentence.text,
                "part": part.text,
                "part_codepoints": codepoints(&part.text),
                "part_nfc": part.text.nfc().collect::<String>() == part.text,
                "model_text": fed,
                "model_text_codepoints": codepoints(&fed),
                "model_text_nfc": fed.nfc().collect::<String>() == fed,
                "ids": ids,
                "pieces": pieces,
            }),
        );
        Ok(())
    };

    let sentences = read_sentences(&sentences_path)?;
    for sentence in &sentences {
        if ids_wanted.is_empty() || ids_wanted.iter().any(|id| id == &sentence.id) {
            dump_sentence(sentence)?;
        }
    }
    for word in &words {
        let (ids, pieces) = token_dump(&bpe, &rev, &format!("<|text_start|>{word}<|text_end|>"))?;
        println!("== word {word:?} {}", codepoints(word));
        println!("  ids      {ids:?}");
        println!("  pieces   {pieces:?}");
        report.insert(
            format!("word:{word}"),
            serde_json::json!({
                "word": word,
                "codepoints": codepoints(word),
                "nfc": word.nfc().collect::<String>() == *word,
                "ids": ids,
                "pieces": pieces,
            }),
        );
    }
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&out, serde_json::to_string_pretty(&serde_json::Value::Object(report))?)?;
    println!("wrote {}", out.display());
    Ok(())
}

/// The per-projection sensitivity table, and the check of one tuning variant.
///
/// Without `--keep-f16` it loads one model per projection with only that projection quantized
/// (a `!` keep list), runs the calibration sentences through it and records the logits error
/// against f16. With `--keep-f16` (and optionally `--alpha`) it measures that one variant, which
/// is what the variant table reports as the top-1 match.
///
/// `--limit` sets how many sentences it reads; 5 are enough to rank the projections.
fn sensitivity_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::new(argv);
    let sentences_path = PathBuf::from(args.get("--sentences").ok_or("sensitivity needs --sentences <jsonl>")?);
    let out = PathBuf::from(args.get("--out").unwrap_or_else(|| "D:\\MLProjelerim\\tts_lab\\outputs\\bench\\w8a8_tune".into()));
    let limit = args.number::<usize>("--limit")?.unwrap_or(5);
    let mut sentences = read_sentences(&sentences_path)?;
    sentences.truncate(limit);
    std::fs::create_dir_all(&out)?;

    // The f16 logits of every sentence, the reference of every row.
    let base_loaded = load(&args, WeightFormat::F16)?;
    let mut reference: Vec<(usize, Vec<f32>)> = Vec::with_capacity(sentences.len());
    for sentence in &sentences {
        reference.push(run_logits(&base_loaded, sentence)?);
    }
    eprintln!("reference: {} sentences", reference.len());

    let measure = |keep: &str, alpha: Option<f32>| -> Result<Row, Box<dyn std::error::Error>> {
        let keep = jeuvoice_omnivoice::weights::KeepF16::parse(keep)?;
        let started = Instant::now();
        let (voice, _) = Voice::load_tuned(
            &model_dir_of(&args)?,
            adapter_of(&args)?.as_deref(),
            scale_of(&args)?,
            cache_of(&args)?.as_deref(),
            false,
            WeightFormat::W8A8,
            &keep,
            alpha,
        )?;
        let load_s = started.elapsed().as_secs_f64();
        let mut row = Row::new();
        row.load_s = load_s;
        for (sentence, (len, want)) in sentences.iter().zip(&reference) {
            let (text, language) = part_of(sentence)?;
            let req = PartRequest {
                text: &text,
                language: Some(language.as_str()),
                instruct: None,
                prompt: base_loaded.prompt.as_ref(),
                params: Knobs::default().params(1),
                speed: 1.0,
                tr: base_loaded.tr,
            };
            let frames = voice.expected_frames(&req);
            let (got_len, got) = voice.forward_logits(&req)?;
            assert_eq!(got_len, *len, "the pass changed its length");
            row.add(want, &got, frames);
        }
        Ok(row)
    };

    let keep_arg = args.str("--keep-f16");
    if let Some(spec) = keep_arg {
        let alpha: Option<f32> = args.number("--alpha")?;
        let row = measure(&spec, alpha)?;
        let label = args.str("--variant").unwrap_or_else(|| spec.clone());
        println!(
            "{label}: max {:.4}, mean {:.5}, top-1 all {}/{} = {:.2}%, masked {}/{} = {:.2}%",
            row.max,
            row.mean(),
            row.agree_all,
            row.pairs_all,
            100.0 * row.share_all(),
            row.agree,
            row.pairs,
            100.0 * row.share()
        );
        let json = serde_json::json!({
            "label": label,
            "keep": spec,
            "alpha": alpha,
            "sentences": sentences.len(),
            "max": row.max,
            "mean": row.mean(),
            "top1_agree": row.agree,
            "top1_pairs": row.pairs,
            "top1_share": row.share(),
            "top1_all_agree": row.agree_all,
            "top1_all_pairs": row.pairs_all,
            "top1_all_share": row.share_all(),
            "load_s": row.load_s,
        });
        std::fs::write(out.join(format!("check_{}.json", label.replace([' ', '/', ':'], "_"))), serde_json::to_string_pretty(&json)?)?;
        return Ok(());
    }

    // The table: one projection at a time. `--layers a..b` runs a block of them, so a long
    // table can be made in pieces.
    let (first, last) = args.range("--layers")?.unwrap_or((0, 28));
    let mut rows: Vec<(String, Row)> = Vec::new();
    for layer in first..last.min(28) {
        for kind in ["qkv", "o", "gate_up", "down"] {
            let spec = format!("!layer{layer}:{kind}");
            let row = measure(&spec, None)?;
            println!("layer {layer:2} {kind:7}: max {:.4}, mean {:.5}, top-1 {:.2}%", row.max, row.mean(), 100.0 * row.share());
            rows.push((format!("{layer}:{kind}"), row));
        }
    }
    let total: f64 = rows.iter().map(|(_, r)| r.mean()).sum();
    let mut sorted = rows.clone();
    sorted.sort_by(|a, b| b.1.mean().total_cmp(&a.1.mean()));
    let mut markdown = String::from("# W8A8 per-projection sensitivity\n\nOne projection quantized, the other 111 in f16, over ");
    markdown.push_str(&format!("{} calibration sentences. The error is the logits difference against f16.\n\n", sentences.len()));
    markdown
        .push_str("| rank | projection | mean abs logit error | max abs | top-1 match | share of the total |\n|---|---|---|---|---|---|\n");
    for (i, (name, row)) in sorted.iter().enumerate() {
        markdown.push_str(&format!(
            "| {} | {} | {:.5} | {:.3} | {:.2}% | {:.1}% |\n",
            i + 1,
            name,
            row.mean(),
            row.max,
            100.0 * row.share(),
            100.0 * row.mean() / total
        ));
    }
    // The cheapest set that covers the worst 10% of the error.
    let mut cumulative = 0.0;
    let mut top = Vec::new();
    for (name, row) in &sorted {
        if cumulative >= 0.10 * total {
            break;
        }
        cumulative += row.mean();
        top.push(name.clone());
    }
    markdown.push_str(&format!("\nThe top 10% of the error sits in {} projections: `{}`.\n", top.len(), keep_spec_of(&top)));
    let name = if (first, last) == (0, 28) { "sensitivity.md".to_string() } else { format!("sensitivity_{first}_{last}.md") };
    std::fs::write(out.join(&name), &markdown)?;
    let json: Vec<serde_json::Value> = rows
        .iter()
        .map(|(name, row)| serde_json::json!({"name": name, "max": row.max, "mean": row.mean(), "top1_share": row.share()}))
        .collect();
    let json_name = if (first, last) == (0, 28) { "sensitivity.json".to_string() } else { format!("sensitivity_{first}_{last}.json") };
    std::fs::write(out.join(&json_name), serde_json::to_string_pretty(&json)?)?;
    println!("\n{}", &markdown[markdown.find("| rank").unwrap_or(0)..]);
    println!("V3 keep list: {}", keep_spec_of(&top));
    Ok(())
}

/// One row of the sensitivity table.
#[derive(Clone)]
struct Row {
    max: f32,
    sum: f64,
    agree: usize,
    pairs: usize,
    /// The same agreement over every position of the pass, prompt and text included. This is the
    /// measure of the earlier whole-model tests, so it is the one that compares with them.
    agree_all: usize,
    pairs_all: usize,
    load_s: f64,
}

impl Row {
    fn new() -> Row {
        Row { max: 0.0, sum: 0.0, agree: 0, pairs: 0, agree_all: 0, pairs_all: 0, load_s: 0.0 }
    }

    /// The error over the masked frames, the last `frames` positions of the pass, and the top-1
    /// agreement over every position.
    fn add(&mut self, want: &[f32], got: &[f32], frames: usize) {
        // The width of one position's logits: the audio head blocks of every codebook.
        let width = 8 * 1025;
        let positions = got.len() / width;
        let first = positions.saturating_sub(frames);
        for t in 0..positions {
            for c in 0..8 {
                let base = t * width + c * 1025;
                let a = &want[base..base + 1025];
                let b = &got[base..base + 1025];
                let top_a = a.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
                let top_b = b.iter().enumerate().max_by(|x, y| x.1.total_cmp(y.1)).unwrap().0;
                self.agree_all += usize::from(top_a == top_b);
                self.pairs_all += 1;
                if t < first {
                    continue;
                }
                for (&x, &y) in a.iter().zip(b) {
                    self.max = self.max.max((x - y).abs());
                    self.sum += (x - y).abs() as f64;
                }
                self.agree += usize::from(top_a == top_b);
                self.pairs += 1;
            }
        }
    }

    fn mean(&self) -> f64 {
        self.sum / (self.pairs as f64 * 1025.0).max(1.0)
    }

    fn share(&self) -> f64 {
        self.agree as f64 / self.pairs.max(1) as f64
    }

    fn share_all(&self) -> f64 {
        self.agree_all as f64 / self.pairs_all.max(1) as f64
    }
}

/// The keep spec of a list of `layer:kind` names, one item each.
fn keep_spec_of(names: &[String]) -> String {
    names.iter().map(|n| format!("layer{}", n.replace(':', ":"))).collect::<Vec<_>>().join(",")
}

fn run_logits(loaded: &Loaded, sentence: &Sentence) -> Result<(usize, Vec<f32>), Box<dyn std::error::Error>> {
    let (text, language) = part_of(sentence)?;
    let req = PartRequest {
        text: &text,
        language: Some(language.as_str()),
        instruct: None,
        prompt: loaded.prompt.as_ref(),
        params: Knobs::default().params(1),
        speed: 1.0,
        tr: loaded.tr,
    };
    Ok(loaded.voice.forward_logits(&req)?)
}

/// The text and the language of one sentence, as the model reads them.
fn part_of(sentence: &Sentence) -> Result<(String, String), Box<dyn std::error::Error>> {
    let parts = plan_parts_pron(&sentence.text, &terms_of(sentence, "en"), &terms_of(sentence, "quote"), &[], &[]);
    let part = parts.first().ok_or_else(|| format!("item {} gives no part", sentence.id))?;
    Ok((part.text.clone(), part.language.clone()))
}

fn model_dir_of(args: &Args) -> Result<PathBuf, Box<dyn std::error::Error>> {
    match args.str("--model") {
        Some(dir) => Ok(PathBuf::from(dir)),
        None => Ok(jeuvoice_omnivoice::config::model_dir(
            &jeuvoice_omnivoice::config::default_cache_root(),
            std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref(),
        )?),
    }
}

fn adapter_of(args: &Args) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let models = jeuvoice_omnivoice::paths::data_models_dir(None, std::env::var("APPDATA").ok().as_deref())?;
    if let Some(dir) = args.str("--adapter") {
        return Ok(Some(PathBuf::from(dir)));
    }
    if args.has("--no-adapter") {
        return Ok(None);
    }
    let preset_dir = match args.str("--preset") {
        Some(dir) => PathBuf::from(dir),
        None => models.parent().map(|p| p.join("presets").join("Sami")).unwrap_or_default(),
    };
    Ok(Preset::load(&preset_dir)?.adapter_dir(&models))
}

fn scale_of(args: &Args) -> Result<f32, Box<dyn std::error::Error>> {
    let models = jeuvoice_omnivoice::paths::data_models_dir(None, std::env::var("APPDATA").ok().as_deref())?;
    let preset_dir = match args.str("--preset") {
        Some(dir) => PathBuf::from(dir),
        None => models.parent().map(|p| p.join("presets").join("Sami")).unwrap_or_default(),
    };
    let preset = Preset::load(&preset_dir)?;
    Ok(args.number("--adapter-scale")?.unwrap_or(preset.adapter_scale))
}

fn cache_of(_args: &Args) -> Result<Option<PathBuf>, Box<dyn std::error::Error>> {
    let models = jeuvoice_omnivoice::paths::data_models_dir(None, std::env::var("APPDATA").ok().as_deref())?;
    Ok(models.parent().map(|p| p.join("weights-cache")))
}

fn golden_command(argv: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let out = PathBuf::from(argv.first().ok_or("golden needs an output file")?);
    let args = Args::new(argv);
    let loaded = load(&args, WeightFormat::F16)?;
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
