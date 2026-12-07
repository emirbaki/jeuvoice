//! A developer tool: render one text with several seeds in one weight format, and print the
//! memory of the load and the peak of the render.
//!
//!     scripts\cargo.cmd oxide build -- -p jeuvoice-omnivoice --release --features cuda-kernels --example engine_probe
//!     engine_probe --text-file num03.txt --weights w8a8 --seeds 1,101,2001,7,42 --out <dir>
//!
//! The model, the adapter and the prompt come from the app data folder and the Sami preset, the
//! way `bench render` loads them. `--no-prompt` renders without the clone prompt, and
//! `--prompt <file>` reads a saved one.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use jeuvoice_omnivoice::decode::{Mode, Params};
use jeuvoice_omnivoice::duration::TrLength;
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::service::{PartRequest, RATE, Voice, write_wav};
use jeuvoice_omnivoice::weights::WeightFormat;

/// The app's decode settings of 2026-12-06: the approved V1 render.
const NUM_STEP: usize = 32;
const T_SHIFT: f32 = 0.1;
const GUIDANCE: f32 = 2.5;
/// The app's position temperature (`POSITION_TEMPERATURE` of `local_engine`).
const POSITION_TEMPERATURE: f32 = 5.0;

/// A minimal logger: the crate logs through `log`, and the probe has no app logger.
struct StderrLogger;

impl log::Log for StderrLogger {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        eprintln!("[{}] {}", record.level(), record.args());
    }
    fn flush(&self) {}
}

static LOGGER: StderrLogger = StderrLogger;

fn init_log() {
    let _ = log::set_logger(&LOGGER);
    log::set_max_level(log::LevelFilter::Info);
}

fn main() {
    if let Err(e) = run() {
        eprintln!("engine_probe failed: {e}");
        std::process::exit(1);
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    let at = args.iter().position(|v| v == name)?;
    args.get(at + 1).cloned()
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    init_log();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let text = match arg(&args, "--text-file") {
        Some(path) => std::fs::read_to_string(path)?,
        None => arg(&args, "--text").ok_or("engine_probe needs --text-file <txt> or --text <text>")?,
    };
    let text = text.trim().to_string();
    let format = match arg(&args, "--weights").as_deref() {
        None | Some("w8a8") => WeightFormat::W8A8,
        Some("f16") => WeightFormat::F16,
        Some(other) => return Err(format!("--weights needs f16 or w8a8, not {other}").into()),
    };
    let seeds: Vec<u64> = match arg(&args, "--seeds") {
        Some(list) => list.split(',').map(|s| s.trim().parse()).collect::<Result<_, _>>()?,
        None => vec![1, 101, 2001, 7, 42],
    };
    let out = PathBuf::from(arg(&args, "--out").ok_or("engine_probe needs --out <dir>")?);
    std::fs::create_dir_all(&out)?;
    let label = arg(&args, "--label").unwrap_or_else(|| format.tag().to_string());

    let appdata = std::env::var("APPDATA").ok();
    let models = jeuvoice_omnivoice::paths::data_models_dir(None, appdata.as_deref())?;
    let preset_dir = match arg(&args, "--preset") {
        Some(dir) => PathBuf::from(dir),
        None => models.parent().map(|p| p.join("presets").join("Sami")).unwrap_or_else(|| PathBuf::from("presets/Sami")),
    };
    let preset = Preset::load(&preset_dir)?;
    let dir = match arg(&args, "--model") {
        Some(dir) => PathBuf::from(dir),
        None => jeuvoice_omnivoice::config::model_dir(
            &jeuvoice_omnivoice::config::default_cache_root(),
            std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref(),
        )?,
    };
    let adapter = match arg(&args, "--adapter").map(PathBuf::from) {
        Some(dir) => Some(dir),
        None if args.iter().any(|a| a == "--no-adapter") => None,
        None => preset.adapter_dir(&models),
    };
    let scale = preset.adapter_scale;

    let idle = used_vram_mb().unwrap_or(0);
    let prompt = if args.iter().any(|a| a == "--no-prompt") {
        None
    } else {
        match arg(&args, "--prompt") {
            Some(file) => Some(ClonePrompt::read(Path::new(&file))?),
            None => match preset.ref_wav.as_ref().map(|name| preset.dir.join(name)) {
                Some(clip) if clip.is_file() => Some(make_prompt(&clip, &preset.ref_text)?),
                _ => None,
            },
        }
    };
    let cache = models.parent().map(|p| p.join("weights-cache"));
    let after_prompt = used_vram_mb().unwrap_or(0);
    let started = Instant::now();
    let (voice, _) = Voice::load_cached_with(&dir, adapter.as_deref(), scale, cache.as_deref(), false, format)?;
    let load_s = started.elapsed().as_secs_f64();
    let after_load = used_vram_mb().unwrap_or(0);
    eprintln!(
        "load {:.1} s; weights {} MB, activations {} MB ({}); card {} MiB idle, +{} after the prompt, +{} after the load; prompt {}",
        load_s,
        voice.weight_bytes() / (1024 * 1024),
        voice.activation_bytes() / (1024 * 1024),
        voice.weight_format().tag(),
        idle,
        after_prompt.saturating_sub(idle),
        after_load.saturating_sub(idle),
        prompt.as_ref().map_or("none".to_string(), |p| format!("{} frames", p.frames()))
    );

    let vram = Vram::start();
    let tr = TrLength { on: true, rate: Some(preset.tr_rate) };
    for &seed in &seeds {
        let req = PartRequest {
            text: &text,
            language: Some("tr"),
            instruct: None,
            prompt: prompt.as_ref(),
            params: Params {
                mode: Mode::Product,
                guidance: GUIDANCE,
                num_step: NUM_STEP,
                t_shift: T_SHIFT,
                layer_penalty: 5.0,
                position_temperature: POSITION_TEMPERATURE,
                class_temperature: 0.0,
                seed,
                ..Params::default()
            },
            speed: 1.0,
            tr,
        };
        vram.reset();
        let t0 = Instant::now();
        let tokens = voice.render_tokens(&req, &mut |_, _| {}, None)?;
        let wave = voice.wave_from_tokens(&tokens, prompt.as_ref().map(|p| p.rms))?;
        let total_s = t0.elapsed().as_secs_f64();
        let audio_s = wave.len() as f64 / RATE as f64;
        let wav = out.join(format!("{label}_s{seed}.wav"));
        write_wav(&wav, &wave, RATE)?;
        println!(
            "{label} s{seed}: {} frames, {:.2} s audio, {:.2} s total, RTF {:.3}, peak +{} MiB",
            tokens.len,
            audio_s,
            total_s,
            total_s / audio_s.max(1e-9),
            vram.peak_mb().saturating_sub(idle)
        );
    }
    eprintln!("peak video memory during the takes: +{} MiB above idle", vram.peak_mb().saturating_sub(idle));
    Ok(())
}

/// The render settings of the Sami preset, as the app reads them.
struct Preset {
    dir: PathBuf,
    adapter_scale: f32,
    adapter_repo: Option<String>,
    ref_wav: Option<String>,
    ref_text: String,
    tr_rate: f32,
}

impl Preset {
    fn load(dir: &Path) -> Result<Preset, Box<dyn std::error::Error>> {
        let path = dir.join("preset.json");
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let json: serde_json::Value = serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        let adapter_repo = json["model"]["adapter"]["HfRepo"]["repo"].as_str().map(str::to_string);
        let tr_rate = json["tr_rate"].as_f64().unwrap_or(7.55) as f32;
        Ok(Preset {
            dir: dir.to_path_buf(),
            adapter_scale: json["adapter_scale"].as_f64().unwrap_or(1.0) as f32,
            adapter_repo,
            ref_wav: json["ref_audio"].as_str().map(str::to_string),
            ref_text: json["ref_text"].as_str().unwrap_or("").to_string(),
            tr_rate,
        })
    }

    fn adapter_dir(&self, models: &Path) -> Option<PathBuf> {
        let repo = self.adapter_repo.as_ref()?;
        jeuvoice_omnivoice::paths::adapter_dir_of(models, &repo.replace('/', "__"))
    }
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
                std::thread::sleep(Duration::from_millis(100));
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
