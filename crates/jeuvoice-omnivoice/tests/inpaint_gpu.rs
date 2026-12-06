//! The GPU acceptance tests of the inpaint path (handoff 2026-12-04, section 7).
//!
//! Three checks on the fixtures of the prototype:
//!
//! 1. Identity: every token outside the span stays as it was.
//! 2. "damara": a 13-frame span becomes 10 frames, and at least two of four seeds score
//!    `word_stretch` at or below `STRETCH_WARN` (0.050) with the app's Whisper.
//! 3. The cut sentence end: the span from "tam" to the end gets 20 frames and the 0.3 s
//!    silence tail, and the app's Whisper hears "sürdü" in at least three of four seeds.
//!
//! The spans and frame counts are the prototype's (`tts_lab/outputs/inpaint_part9_14_short` and
//! `inpaint_end_t2b/info.json`), the takes the user confirmed by ear. Nothing here is tuned to
//! pass.
//!
//! The fixtures came from the `omnivoice_tr3/checkpoint-10000` adapter at LoRA scale 1.15, the
//! strength of the app's tr3 preset (`jeuvoice_core::preset::DEFAULT_ADAPTER_SCALE`). The test
//! loads the adapter at that strength, so the numbers match the prototype.
//!
//! Run one test at a time: the model, the decoder and Whisper need the 4 GB card alone.
//!
//! ```text
//! set JEUVOICE_WHISPER_MODEL=C:\...\ggml-large-v3-turbo.bin
//! set JEUVOICE_INPAINT_OUT=D:\MLProjelerim\tts_lab\outputs\inpaint_rust_tr3
//! scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release ^
//!     --test inpaint_gpu -- --ignored --nocapture --test-threads 1
//! ```
#![cfg(feature = "cuda-kernels")]

use std::path::{Path, PathBuf};
use std::time::Instant;

use jeuvoice_core::audio;
use jeuvoice_core::transcript::{STRETCH_WARN, word_stretch};
use jeuvoice_omnivoice::audio_prep::{HOP, prepare_wave, rms};
use jeuvoice_omnivoice::config::{default_cache_root, OmniVoiceConfig, model_dir};
use jeuvoice_omnivoice::decode::{Mode, Params, Tokens};
use jeuvoice_omnivoice::duration::estimate_frames_tr_consonants;
use jeuvoice_omnivoice::inpaint::{PAD_S, take_frames, tokens_from_ids};
use jeuvoice_omnivoice::parts::plan_parts;
use jeuvoice_omnivoice::prompt_file::ClonePrompt;
use jeuvoice_omnivoice::service::{InpaintRequest, Voice};
use jeuvoice_omnivoice::silence::{SILENCE_FRAMES, silence_samples};
use jeuvoice_whisper::TranscribeOptions;
use jeuvoice_whisper::Transcriber;
use jeuvoice_whisper::cuda::transcriber::CudaWhisper;

/// The stretched "damara" take of the part 9 fixture. 165 frames of tokens.
const STRETCH_TAKE: &str = r"D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9\part9_14.wav";
/// The cut sentence end: "… tam üç gün sürdü." The take holds 62 frames of tokens.
const END_TAKE: &str = r"D:\MLProjelerim\tts_lab\data\fixtures\inpaint_end\try_009_s12.wav";
/// The reference voice of the prototype.
const REF_WAV: &str = r"D:\MLProjelerim\tts_lab\data\ref\sesim\ses_001_0007.wav";
/// The adapter of the tr3 run.
const ADAPTER: &str = r"D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3\checkpoint-10000";
/// The app's Whisper, large-v3-turbo.
const WHISPER: &str = r"C:\Users\emir-\AppData\Local\Packages\Claude_pzs8sxrjxfjjc\LocalCache\Roaming\Jeu\JeuVoice\data\models\ggml-large-v3-turbo.bin";

/// The prototype's span of "damara": frames 95 to 108 of the take, 13 frames.
const DAMARA_SPAN: (usize, usize) = (95, 108);
/// The prototype's new length of that span: 10 frames fixed the stretched word by ear.
const DAMARA_NEW: usize = 10;
/// The prototype's span from "tam" to the end of the cut take: frames 48 to 62.
const END_SPAN: (usize, usize) = (48, 62);
/// The text of the end span. The consonant rule gives it 20 frames.
const END_TEXT: &str = "tam üç gün sürdü";

/// The path of an env var, or its default.
fn path_from(name: &str, default: &str) -> PathBuf {
    std::env::var_os(name).map(PathBuf::from).unwrap_or_else(|| PathBuf::from(default))
}

/// The folder that keeps the result WAVs for the user.
fn out_dir() -> PathBuf {
    let dir = std::env::var_os("JEUVOICE_INPAINT_OUT")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/inpaint-out"));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    dir
}

/// The model folder of the OmniVoice checkpoint.
fn model_folder() -> PathBuf {
    model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref())
        .unwrap_or_else(|e| panic!("the OmniVoice model folder: {e}"))
}

/// The adapter strength of the tr3 preset: 1.15, the strength the fixtures used. A run can
/// change it with `JEUVOICE_INPAINT_ADAPTER_SCALE`.
fn adapter_scale() -> f32 {
    std::env::var("JEUVOICE_INPAINT_ADAPTER_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(jeuvoice_core::preset::DEFAULT_ADAPTER_SCALE)
}

/// The voice at the tr3 strength, with the adapter when its folder is there.
fn load_voice() -> Voice {
    let model = model_folder();
    let adapter = path_from("JEUVOICE_INPAINT_ADAPTER", ADAPTER);
    let scale = adapter_scale();
    eprintln!("the voice loads at adapter strength {scale}");
    Voice::load_with_scale(&model, adapter.is_dir().then_some(adapter.as_path()), scale).expect("the voice loads")
}

/// The cleaned text of a fixture, as the app's part planner writes it.
fn part_text(wav: &Path) -> String {
    let text_file = wav.with_file_name("text.txt");
    let text = std::fs::read_to_string(&text_file).unwrap_or_else(|e| panic!("{}: {e}", text_file.display()));
    let parts = plan_parts(&text, &[], &[], &[]);
    let first = parts.first().unwrap_or_else(|| panic!("{}: no part", text_file.display()));
    first.text.clone()
}

/// The audio tokens of a take, as the app does it: cut the 0.1 s pad, keep whole hops, then the
/// clone encoder. The caller must run this before the voice model loads.
fn encode_take(wav: &Path) -> Tokens {
    let decoded = audio::decode(wav).unwrap_or_else(|e| panic!("{}: {e}", wav.display()));
    let wav24 = audio::resample_sinc(&decoded, 24_000);
    let pad = (PAD_S * 24_000.0) as usize;
    let mut samples = wav24.samples[pad..wav24.samples.len() - pad].to_vec();
    samples.truncate(samples.len() / HOP * HOP);
    let wav16 = audio::resample_sinc(&audio::Audio { samples: samples.clone(), rate: 24_000 }, 16_000);
    let ids = jeuvoice_omnivoice::audio_encode::encode_reference(&samples, &wav16.samples)
        .unwrap_or_else(|e| panic!("{}: {e}", wav.display()));
    let tokens = tokens_from_ids(8, ids).unwrap_or_else(|e| panic!("{}: {e}", wav.display()));
    assert_eq!(tokens.len, take_frames(decoded.samples.len()), "{}: the frame count", wav.display());
    tokens
}

/// The voice prompt of the reference clip, as the app builds it from a clip.
fn reference_prompt() -> ClonePrompt {
    let wav = path_from("JEUVOICE_INPAINT_REF", REF_WAV);
    let decoded = audio::decode(&wav).unwrap_or_else(|e| panic!("{}: {e}", wav.display()));
    let wav24 = audio::resample_sinc(&decoded, 24_000);
    let level = rms(&wav24.samples);
    let samples = prepare_wave(&wav24.samples, 24_000);
    let wav16 = audio::resample_sinc(&audio::Audio { samples: samples.clone(), rate: 24_000 }, 16_000);
    let ids = jeuvoice_omnivoice::audio_encode::encode_reference(&samples, &wav16.samples)
        .unwrap_or_else(|e| panic!("{}: {e}", wav.display()));
    let text_file = wav.with_extension("txt");
    let text = std::fs::read_to_string(&text_file).unwrap_or_default().trim().to_string();
    ClonePrompt::new(ids, level, text).unwrap_or_else(|e| panic!("{}: {e}", wav.display()))
}

/// The decode settings of the app's render: the product mode with the engine's position
/// temperature, as `local_engine::part_params` builds them.
fn app_params(seed: u64) -> Params {
    Params {
        mode: Mode::Product,
        guidance: 2.5,
        num_step: 32,
        position_temperature: 5.0,
        class_temperature: 0.0,
        seed,
        ..Params::default()
    }
}

/// Write a 24 kHz mono WAV.
fn write_wave(path: &Path, wave: &[f32]) {
    jeuvoice_omnivoice::service::write_wav(path, wave, 24_000).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

/// What Whisper heard in one result.
struct Heard {
    text: String,
    /// The `word_stretch` score of `"damara"`, when the word is in the words.
    stretch: Option<f64>,
    /// Whether "sürdü" is in the words.
    surdu: bool,
}

/// Transcribe the result WAVs with the app's Whisper. The voice model must be gone first: the
/// two do not fit on the card together.
fn transcribe_all(files: &[PathBuf]) -> Vec<Heard> {
    let model = path_from("JEUVOICE_WHISPER_MODEL", WHISPER);
    assert!(model.exists(), "the whisper model is missing at {}", model.display());
    let whisper = CudaWhisper::load(&model).unwrap_or_else(|e| panic!("the GPU whisper: {e:?}"));
    let opts = TranscribeOptions { language: "tr".into(), use_gpu: true };
    files
        .iter()
        .map(|file| {
            let a = audio::decode(file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            let t = whisper
                .transcribe(&audio::to_whisper(&a), &opts, &mut |_| {})
                .unwrap_or_else(|e| panic!("{}: {e:?}", file.display()));
            let surdu = t.words.iter().any(|w| {
                let word = w.text.to_lowercase();
                let word = word.trim_matches(|c: char| !c.is_alphanumeric() && c != 'ü');
                word == "sürdü"
            });
            Heard { text: t.text(), stretch: word_stretch(&t.words, "damara"), surdu }
        })
        .collect()
}

/// One inpaint run: the tokens of the take, the span, the new length and the tail.
struct Run {
    text: String,
    tokens: Tokens,
    span: (usize, usize),
    new_frames: usize,
    tail: bool,
}

/// Render `seeds` takes of every run and write them to the output folder. The voice loads here
/// and drops before the caller asks Whisper anything.
fn render(voice: &Voice, prompt: &ClonePrompt, run: &Run, seeds: &[u64], tag: &str) -> Vec<(PathBuf, Tokens)> {
    let mut out = Vec::new();
    for &seed in seeds {
        let started = Instant::now();
        let req = InpaintRequest {
            text: &run.text,
            language: Some("tr"),
            instruct: None,
            prompt: Some(prompt),
            params: app_params(seed),
            known: &run.tokens,
            span: run.span.0..run.span.1,
            new_frames: run.new_frames,
            tail: run.tail,
            take_samples: None,
            window: None,
        };
        let audio = voice.render_inpaint(&req, &mut |_, _| {}, None).unwrap_or_else(|e| panic!("{tag} seed {seed}: {e}"));
        let file = out_dir().join(format!("{tag}_s{seed}.wav"));
        write_wave(&file, &audio.wave);
        let tokens = audio.tokens.expect("an inpaint keeps its tokens");
        eprintln!(
            "{tag} seed {seed}: {} tokens, {:.2} s audio, {:.1} s",
            tokens.len,
            audio.wave.len() as f64 / 24_000.0,
            started.elapsed().as_secs_f64()
        );
        out.push((file, tokens));
    }
    out
}

#[test]
#[ignore = "needs the GPU, the OmniVoice checkpoint, the adapter, the encoder and the fixtures"]
fn the_inpaint_keeps_every_token_outside_the_span() {
    let take = path_from("JEUVOICE_INPAINT_STRETCH", STRETCH_TAKE);
    let tokens = encode_take(&take);
    let prompt = reference_prompt();
    jeuvoice_omnivoice::audio_encode::release_encoder().expect("the encoder frees the card");

    let model = model_folder();
    let cfg = OmniVoiceConfig::from_file(&model.join("config.json")).expect("the config");
    assert_eq!(cfg.num_audio_codebook, tokens.codebooks, "the take has the model's codebooks");
    let voice = load_voice();

    // A middle span, one frame longer than the damara span, so the identity check runs on a
    // decode with a left and a right context.
    let span = (60usize, 74usize);
    let new_frames = 12;
    let run = Run { text: part_text(&take), tokens: tokens.clone(), span, new_frames, tail: false };
    let (file, out) = render(&voice, &prompt, &run, &[1], "identity").pop().expect("one result");

    // Every token outside the span must be the input token. The service checks this inside the
    // decode too, and this compares the rows the caller keeps.
    assert_eq!(out.len, tokens.len - (span.1 - span.0) + new_frames, "the result length");
    let left = span.0;
    let right = tokens.len - span.1;
    for c in 0..tokens.codebooks {
        let before = &tokens.ids[c * tokens.len..c * tokens.len + left];
        let kept = &out.ids[c * out.len..c * out.len + left];
        assert_eq!(before, kept, "codebook {c}: the left context changed");
        let before = &tokens.ids[c * tokens.len + span.1..(c + 1) * tokens.len];
        let kept = &out.ids[c * out.len + out.len - right..(c + 1) * out.len];
        assert_eq!(before, kept, "codebook {c}: the right context changed");
    }
    let wave = audio::decode(&file).expect("the result reads");
    // The post-process cuts silence and adds the model's 0.1 s pad on each side, so the wave
    // holds one hop per token plus the pad at least.
    assert!(
        wave.samples.len() >= out.len * 960,
        "the wave has {} samples for {} tokens",
        wave.samples.len(),
        out.len
    );
    eprintln!(
        "identity: {} tokens give {} samples ({} tokens, {} samples of pad)",
        out.len,
        wave.samples.len(),
        out.len * 960,
        wave.samples.len() - out.len * 960
    );
    eprintln!(
        "identity: take {} frames, span {}..{} ({} frames) to {} frames, {left} left and {right} right frames kept",
        tokens.len,
        span.0,
        span.1,
        span.1 - span.0,
        new_frames
    );
    eprintln!("identity: every token outside the span is unchanged; the result is {}", file.display());
}

/// The short-context path: the same "damara" span, decoded in a window and spliced into the
/// part. The join must stay continuous. The test prints the seconds of the whole-part and the
/// windowed decode, one seed each.
#[test]
#[ignore = "needs the GPU, the OmniVoice checkpoint, the adapter and the encoder"]
fn the_windowed_inpaint_splices_without_a_click() {
    let take = path_from("JEUVOICE_INPAINT_STRETCH", STRETCH_TAKE);
    let tokens = encode_take(&take);
    let prompt = reference_prompt();
    jeuvoice_omnivoice::audio_encode::release_encoder().expect("the encoder frees the card");
    let decoded = audio::decode(&take).expect("the fixture reads");
    let part = audio::resample_sinc(&decoded, 24_000).samples;
    let voice = load_voice();
    // The span 95..108, 3.5 s of left context, and the rest of the take on the right.
    let window = 20..150;
    // A 4 GB card with a busy desktop can run out of memory on the whole-part decode of this
    // 165-frame take. `JEUVOICE_WINDOW_ONLY=1` measures the window path alone; the whole-part
    // time then comes from an earlier run.
    let window_only = std::env::var("JEUVOICE_WINDOW_ONLY").map(|v| v == "1").unwrap_or(false);
    let mut timings = Vec::new();
    for use_window in [false, true] {
        if window_only && !use_window {
            continue;
        }
        let started = Instant::now();
        let req = InpaintRequest {
            text: &part_text(&take),
            language: Some("tr"),
            instruct: None,
            prompt: Some(&prompt),
            params: app_params(7),
            known: &tokens,
            span: DAMARA_SPAN.0..DAMARA_SPAN.1,
            new_frames: DAMARA_NEW,
            tail: false,
            take_samples: use_window.then_some(part.as_slice()),
            window: use_window.then_some(window.clone()),
        };
        let audio = voice.render_inpaint(&req, &mut |_, _| {}, None).unwrap_or_else(|e| panic!("{e}"));
        let seconds = started.elapsed().as_secs_f64();
        timings.push(seconds);
        if use_window {
            // The take loses the three frames the span lost.
            assert_eq!(audio.wave.len(), part.len() - 3 * 960, "the window path keeps the part");
        }
        let out_tokens = audio.tokens.expect("tokens");
        assert_eq!(out_tokens.len, tokens.len - 13 + DAMARA_NEW, "the token row keeps the take");
        let file = out_dir().join(format!("{}.wav", if use_window { "window_s7" } else { "whole_s7" }));
        write_wave(&file, &audio.wave);
        if use_window {
            // The join at each side of the window: the RMS just outside and just inside.
            let range = jeuvoice_omnivoice::inpaint::window_samples(window.clone(), 24_000);
            let new_frames = (window.end - window.start) - (DAMARA_SPAN.1 - DAMARA_SPAN.0) + DAMARA_NEW;
            let right_seam = range.start + new_frames * 960;
            let rms = |a: usize, b: usize| {
                let seg = &audio.wave[a.min(audio.wave.len())..b.min(audio.wave.len())];
                if seg.is_empty() {
                    return 0.0;
                }
                let sum: f64 = seg.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                (sum / seg.len() as f64).sqrt() as f32
            };
            for seam in [range.start, right_seam] {
                let before = rms(seam.saturating_sub(2400), seam);
                let after = rms(seam, seam + 2400);
                let ratio = (before / after.max(1e-6)).max(after / before.max(1e-6));
                eprintln!("window seam {seam}: RMS {before:.4} before, {after:.4} after, ratio {ratio:.2}");
                assert!(ratio < 3.0, "the level jumps at the seam {seam}: {before} and {after}");
            }
            let mut worst = 0.0f32;
            for i in 1..audio.wave.len() {
                worst = worst.max((audio.wave[i] - audio.wave[i - 1]).abs());
            }
            eprintln!("window: the biggest sample step is {worst:.4}");
            assert!(worst < 0.9, "a click at a join: the biggest sample step is {worst}");
        }
    }
    if window_only {
        eprintln!("inpaint per candidate: window of {} frames {:.2} s", window.end - window.start, timings[0]);
    } else {
        eprintln!(
            "inpaint per candidate: whole part {:.2} s, window of {} frames {:.2} s",
            timings[0],
            window.end - window.start,
            timings[1]
        );
    }
}

#[test]
#[ignore = "needs the GPU, the OmniVoice checkpoint, the adapter, the encoder, the fixture and Whisper"]
fn the_stretched_damara_comes_back_good_in_two_of_four_seeds() {
    let take = path_from("JEUVOICE_INPAINT_STRETCH", STRETCH_TAKE);
    let tokens = encode_take(&take);
    let prompt = reference_prompt();
    jeuvoice_omnivoice::audio_encode::release_encoder().expect("the encoder frees the card");
    assert_eq!(tokens.len, 165, "the fixture take is 165 frames of tokens");

    let run = Run { text: part_text(&take), tokens, span: DAMARA_SPAN, new_frames: DAMARA_NEW, tail: false };
    let files: Vec<PathBuf> = {
        let voice = load_voice();
        render(&voice, &prompt, &run, &[1, 2, 3, 4], "damara").into_iter().map(|(f, _)| f).collect()
    };

    let heard = transcribe_all(&files);
    eprintln!("damara | score | heard");
    for (file, h) in files.iter().zip(&heard) {
        let score = h.stretch.map(|s| format!("{s:.3}")).unwrap_or_else(|| "missing".into());
        eprintln!("{} | {score} | {}", file.file_name().unwrap_or_default().to_string_lossy(), h.text);
    }
    let good = heard.iter().filter(|h| h.stretch.is_some_and(|s| s <= STRETCH_WARN)).count();
    eprintln!("damara: {good} of 4 seeds score at or below the warning {STRETCH_WARN}");
    assert!(
        good >= 2,
        "only {good} of 4 seeds score at or below {STRETCH_WARN}; the table above is the result"
    );
}

#[test]
#[ignore = "needs the GPU, the OmniVoice checkpoint, the adapter, the encoder, the fixture and Whisper"]
fn the_cut_sentence_end_says_surdu_in_three_of_four_seeds() {
    let take = path_from("JEUVOICE_INPAINT_END", END_TAKE);
    let tokens = encode_take(&take);
    let prompt = reference_prompt();
    jeuvoice_omnivoice::audio_encode::release_encoder().expect("the encoder frees the card");
    assert_eq!(tokens.len, 62, "the fixture take is 62 frames of tokens");
    let new_frames = estimate_frames_tr_consonants(END_TEXT);
    assert_eq!(new_frames, 20, "the consonant rule of {END_TEXT:?}");

    let run = Run { text: part_text(&take), tokens, span: END_SPAN, new_frames, tail: true };
    let files: Vec<PathBuf> = {
        let voice = load_voice();
        render(&voice, &prompt, &run, &[1, 2, 3, 4], "end").into_iter().map(|(f, _)| f).collect()
    };

    let heard = transcribe_all(&files);
    eprintln!("end | sürdü | heard");
    for (file, h) in files.iter().zip(&heard) {
        eprintln!("{} | {} | {}", file.file_name().unwrap_or_default().to_string_lossy(), u8::from(h.surdu), h.text);
    }
    let said = heard.iter().filter(|h| h.surdu).count();
    eprintln!("end: {said} of 4 seeds say sürdü (the tail holds {SILENCE_FRAMES} frames, {} samples)", silence_samples());
    assert!(said >= 3, "only {said} of 4 seeds say sürdü; the table above is the result");
}
