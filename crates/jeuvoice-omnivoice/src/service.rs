//! The render service: one loaded voice, text in, finished part WAVs out.
//!
//! This is the Rust side of the engine's `OmniVoiceBackend` and the render loop of `jobs.py`,
//! without HTTP and without a separate process. One `Voice` holds the main model and the
//! decoder, renders a part text to a 24 kHz wave, and writes the part files the app joins.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use jeuvoice_gpu::Gpu;
use jeuvoice_gpu::blas::Blas;

use crate::Result;
use crate::TtsError;
use crate::audio_decode::{decode_wave, post_process};
use crate::audio_weights::AudioWeights;
use crate::config::OmniVoiceConfig;
use crate::decode::{Inpaint, Params, Tokens, decode, decode_inpaint_timed, decode_many, decode_many_timed};
use crate::duration::{TrLength, estimate_frames_for};
use crate::parts::{Part, seed_for};
use crate::prompt_file::ClonePrompt;
use crate::text::{Bpe, Layout, build_layout};
use crate::token_file;
use crate::weights::OmniVoiceWeights;

use std::ops::Range;

/// The sample rate of the rendered audio.
pub const RATE: u32 = 24_000;

/// One render request for one part of a script.
pub struct PartRequest<'a> {
    pub text: &'a str,
    /// The engine's language name or ISO code; `None` lets the model decide.
    pub language: Option<&'a str>,
    /// The style instruction (`preset.instruct`): it changes the style ids of the layout.
    pub instruct: Option<&'a str>,
    /// The voice prompt, from `prompt_file::ClonePrompt` or the encoder.
    pub prompt: Option<&'a ClonePrompt>,
    pub params: Params,
    /// The duration multiplier: 1 is the model's own pace.
    pub speed: f32,
    /// The Turkish length rule and its rate. Every other language ignores it.
    pub tr: TrLength,
}

/// The audio of one rendered part: the wave, and its tokens when the render kept them.
///
/// The chunks of a long part come back as one wave with no single token row, so `tokens` is
/// `None` there. An inpaint of such a part falls back to encoding the wave.
pub struct PartAudio {
    pub wave: Vec<f32>,
    pub tokens: Option<Tokens>,
}

/// One inpaint request: render `span` of a take again and keep every other token.
///
/// The take's audio tokens are the start of the decode, so the wave of the result is a full
/// part: the take with the new word in it, not a splice.
pub struct InpaintRequest<'a> {
    /// The part text of the take.
    pub text: &'a str,
    /// The engine's language name or ISO code; `None` lets the model decide.
    pub language: Option<&'a str>,
    /// The style instruction (`preset.instruct`): it changes the style ids of the layout.
    pub instruct: Option<&'a str>,
    /// The voice prompt, from `prompt_file::ClonePrompt` or the encoder.
    pub prompt: Option<&'a ClonePrompt>,
    pub params: Params,
    /// The audio tokens of the take, codebook-major `[8, frames]`.
    pub known: &'a Tokens,
    /// The frames of the take to render again.
    pub span: Range<usize>,
    /// The new length of the span, from the Turkish length rule with consonants.
    pub new_frames: usize,
    /// Add the 0.3 s silence tail as fixed right context, and cut its samples from the wave.
    pub tail: bool,
    /// The take part wave the window is spliced into. `None` or an empty wave takes the whole
    /// part path below.
    pub take_samples: Option<&'a [f32]>,
    /// The frames of the take the decode reads around the span. `None` reads the whole part,
    /// which is the old path: one decode, one post-process.
    pub window: Option<Range<usize>>,
}

impl From<Vec<f32>> for PartAudio {
    fn from(wave: Vec<f32>) -> Self {
        Self { wave, tokens: None }
    }
}

/// One finished part, ready for the app's take.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderedPart {
    pub index: usize,
    pub paragraph: usize,
    pub text: String,
    pub language: String,
    pub seed: u64,
    pub file: PathBuf,
    /// The `part_<index>.tokens` file next to the WAV, when the render kept the tokens.
    pub tokens_file: Option<PathBuf>,
    pub seconds: f64,
}

/// The stages of one token render, for a benchmark.
///
/// The app never reads these: they exist so `examples/bench.rs` can say where a render spent its
/// time. `decode_s` holds the whole step loop, including the graph capture of a new shape.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TokenStages {
    /// The duration estimate and the text layout of the request.
    pub prep_s: f64,
    /// The decode step loop.
    pub decode_s: f64,
    /// The two forward passes of every step, when the caller asked for them.
    pub steps: crate::decode::StepTimes,
}

/// A loaded voice: the main model, its text tokenizer and the audio decoder.
pub struct Voice {
    gpu: Gpu,
    blas: Blas,
    cfg: OmniVoiceConfig,
    bpe: Bpe,
    weights: OmniVoiceWeights,
    audio: AudioWeights,
}

impl Voice {
    /// Load the model folder and, when given, a LoRA adapter at its trained strength.
    pub fn load(model_dir: &Path, adapter: Option<&Path>) -> Result<Voice> {
        Self::load_with_scale(model_dir, adapter, 1.0)
    }

    /// Load the model folder and, when given, a LoRA adapter at `adapter_scale`.
    ///
    /// `adapter_scale` is the preset's strength: 1.0 is the adapter as trained, 0.0 the base
    /// model, and 1.15 the tr3 preset of the app (`preset.adapter_strength()`).
    pub fn load_with_scale(model_dir: &Path, adapter: Option<&Path>, adapter_scale: f32) -> Result<Voice> {
        Self::load_cached(model_dir, adapter, adapter_scale, None, false).map(|(voice, _)| voice)
    }

    /// Load with the disk cache of the merged weights and, when `keep_host` is set, a host
    /// copy of them. The second value is the host copy for a later [`Self::load_from_host`].
    pub fn load_cached(
        model_dir: &Path,
        adapter: Option<&Path>,
        adapter_scale: f32,
        cache_dir: Option<&Path>,
        keep_host: bool,
    ) -> Result<(Voice, Option<crate::weights::HostWeights>)> {
        let gpu = Gpu::open(0)?;
        let blas = Blas::load(&gpu)?;
        let cfg = OmniVoiceConfig::from_file(&model_dir.join("config.json"))?;
        let (weights, host) = OmniVoiceWeights::load_cached(&gpu, model_dir, adapter, adapter_scale, &cfg, cache_dir, keep_host)?;
        let bpe = Bpe::load(&model_dir.join("tokenizer.json"))?;
        let audio = AudioWeights::load(&gpu, model_dir)?;
        Ok((Voice { gpu, blas, cfg, bpe, weights, audio }, host))
    }

    /// Load from a host copy: the weights are a host-to-device copy, so no disk read of the
    /// big checkpoint and no adapter merge. The text tokenizer and the decoder still read.
    pub fn load_from_host(model_dir: &Path, host: &crate::weights::HostWeights) -> Result<Voice> {
        let gpu = Gpu::open(0)?;
        let blas = Blas::load(&gpu)?;
        let cfg = OmniVoiceConfig::from_file(&model_dir.join("config.json"))?;
        let weights = OmniVoiceWeights::from_host(&gpu, host, &cfg)?;
        let bpe = Bpe::load(&model_dir.join("tokenizer.json"))?;
        let audio = AudioWeights::load(&gpu, model_dir)?;
        Ok(Voice { gpu, blas, cfg, bpe, weights, audio })
    }

    /// Render one short text once and throw it away.
    ///
    /// The first render pays the kernel load, the cuBLAS heuristics and the CUDA graph capture.
    /// One short render moves that cost into the load, so the first user part starts faster.
    /// A test and a developer tool can skip it: it changes nothing a render depends on.
    pub fn warm_up(&self) -> Result<()> {
        let req = PartRequest {
            text: "merhaba",
            language: Some("tr"),
            instruct: None,
            prompt: None,
            // One step is enough: every layer runs and every graph is captured once.
            params: Params { num_step: 1, ..Params::default() },
            speed: 1.0,
            tr: TrLength::default(),
        };
        self.render(&req, &mut |_, _| {}, None).map(|_| ())
    }

    /// The main model: the text and the prompt in, the `[8, T]` ids out.
    pub fn render_tokens(&self, req: &PartRequest, progress: &mut dyn FnMut(usize, usize), cancel: Option<&AtomicBool>) -> Result<Tokens> {
        self.render_tokens_timed(req, progress, cancel, false).map(|(tokens, _)| tokens)
    }

    /// The main model, with the time of the text prep and of the decode step loop.
    ///
    /// `per_step` also fills the two forward passes of every step. A timed decode synchronises
    /// after each pass, which costs a little, so the app's own render leaves it off.
    pub fn render_tokens_timed(
        &self,
        req: &PartRequest,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
        per_step: bool,
    ) -> Result<(Tokens, TokenStages)> {
        let started = Instant::now();
        let (prompt_len, frames, layout) = self.prepared(req)?;
        let prep_s = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut steps = crate::decode::StepTimes::default();
        let tokens = if per_step {
            decode_inpaint_timed(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                frames,
                &req.params,
                None,
                progress,
                cancel,
                &mut steps,
            )?
        } else {
            decode(&self.weights, &self.cfg, &self.gpu, &self.blas, &layout, prompt_len, frames, &req.params, progress, cancel)?
        };
        let decode_s = started.elapsed().as_secs_f64();
        Ok((tokens, TokenStages { prep_s, decode_s, steps }))
    }

    /// The duration estimate and the text layout of one request: the prompt length, the target
    /// frames and the step-0 sequence.
    fn prepared(&self, req: &PartRequest) -> Result<(usize, usize, Layout)> {
        let (ref_text, prompt_ids, prompt_len) = match req.prompt {
            Some(p) => (Some(p.text.as_str()), p.ids.as_slice(), p.frames()),
            None => (None, &[][..], 0),
        };
        // The duration estimate reads the prompt only when the prompt text says something.
        let ref_frames = if prompt_len > 0 { Some(prompt_len) } else { None };
        let frames = estimate_frames_for(req.text, req.language, ref_text, ref_frames, req.speed, req.tr);
        let layout = build_layout(
            &self.bpe,
            self.cfg.num_audio_codebook,
            self.cfg.audio_mask_id as i32,
            req.text,
            ref_text,
            req.language,
            req.instruct,
            prompt_ids,
            prompt_len,
            frames,
        )?;
        Ok((prompt_len, frames, layout))
    }

    /// Render N candidates of one part in one decode loop, each with its own seed.
    ///
    /// The tokens of candidate `i` are the tokens a single render with `seeds[i]` gives. A part
    /// over the chunk threshold keeps the old path: its chunks decode one by one and the
    /// candidates run one after another, because a chunked part has no single token row.
    ///
    /// `per_step` also fills the timings of the two passes, as [`Self::render_tokens_timed`] does.
    pub fn render_many(
        &self,
        req: &PartRequest,
        seeds: &[u64],
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
        per_step: bool,
    ) -> Result<(Vec<PartAudio>, TokenStages)> {
        if seeds.is_empty() {
            return Err(TtsError::Render("a render of candidates needs at least one seed".into()));
        }
        if seeds.len() == 1 {
            let (audio, stages) = self.render_many_one(req, seeds, progress, cancel, per_step)?;
            return Ok((audio, stages));
        }
        if crate::chunk::split_part(req.text, self.expected_frames(req)).is_some() {
            let mut out = Vec::with_capacity(seeds.len());
            let mut stages = TokenStages::default();
            for &seed in seeds {
                let one = PartRequest { params: Params { seed, ..req.params }, ..*req };
                let (audio, s) = self.render_many_one(&one, &[seed], progress, cancel, per_step)?;
                stages.prep_s += s.prep_s;
                stages.decode_s += s.decode_s;
                out.extend(audio);
            }
            return Ok((out, stages));
        }
        let (audio, stages) = self.render_many_one(req, seeds, progress, cancel, per_step)?;
        Ok((audio, stages))
    }

    /// One decode loop over `seeds`, then the audio decoder of every candidate.
    fn render_many_one(
        &self,
        req: &PartRequest,
        seeds: &[u64],
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
        per_step: bool,
    ) -> Result<(Vec<PartAudio>, TokenStages)> {
        let started = Instant::now();
        let (prompt_len, frames, layout) = self.prepared(req)?;
        let prep_s = started.elapsed().as_secs_f64();
        let started = Instant::now();
        let mut steps = crate::decode::StepTimes::default();
        let tokens = if per_step {
            decode_many_timed(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                frames,
                &req.params,
                seeds,
                None,
                progress,
                cancel,
                &mut steps,
            )?
        } else {
            decode_many(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                frames,
                &req.params,
                seeds,
                None,
                progress,
                cancel,
            )?
        };
        let decode_s = started.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(tokens.len());
        for t in tokens {
            let wave = self.wave_from_tokens(&t, req.prompt.map(|p| p.rms))?;
            out.push(PartAudio { wave, tokens: Some(t) });
        }
        Ok((out, TokenStages { prep_s, decode_s, steps }))
    }

    /// The audio decoder and the post-process: the ids in, a finished 24 kHz part out.
    pub fn wave_from_tokens(&self, tokens: &Tokens, ref_rms: Option<f32>) -> Result<Vec<f32>> {
        let wave = decode_wave(&self.gpu, &self.blas, &self.audio, &tokens.ids, tokens.len)?;
        Ok(post_process(&wave, ref_rms))
    }

    /// Render one span of a take again and keep every other token.
    ///
    /// The target of the decode is the left context, the new span (masked), the right context
    /// and, at a sentence end, the fixed silence tail (`crate::inpaint`, handoff 2026-12-04,
    /// section 2). The wave is one part from one decode: the take with the new word, not a
    /// splice. The tokens of the result leave out the tail frames, whose samples the cut
    /// removed, so a following inpaint starts from audio that exists.
    pub fn render_inpaint(
        &self,
        req: &InpaintRequest,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
    ) -> Result<PartAudio> {
        self.render_inpaint_timed(req, progress, cancel, false).map(|(audio, _)| audio)
    }

    /// [`Self::render_inpaint`] with the stages of the render, for the bench tool.
    ///
    /// `per_step` also fills the two forward passes of every step, as
    /// [`Self::render_tokens_timed`] does.
    pub fn render_inpaint_timed(
        &self,
        req: &InpaintRequest,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
        per_step: bool,
    ) -> Result<(PartAudio, TokenStages)> {
        let (mut audio, stages) = self.render_inpaint_many(req, &[req.params.seed], progress, cancel, per_step)?;
        Ok((audio.remove(0), stages))
    }

    /// Render N candidates of one inpaint request in one decode loop, each with its own seed.
    ///
    /// Every candidate starts from the same take, masks the same span and keeps every frame
    /// outside it, so the candidates differ only by their seed and their unmask order. The
    /// window path splices each candidate into its own copy of the part.
    pub fn render_inpaint_many(
        &self,
        req: &InpaintRequest,
        seeds: &[u64],
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
        per_step: bool,
    ) -> Result<(Vec<PartAudio>, TokenStages)> {
        if seeds.is_empty() {
            return Err(TtsError::Render("an inpaint of candidates needs at least one seed".into()));
        }
        let mut stages = TokenStages::default();
        // A window that covers the whole part is the old path: one post-process on the whole
        // wave keeps the sound the user already accepted.
        let window = req.window.clone().filter(|w| {
            w.start <= req.span.start
                && w.end >= req.span.end
                && w.start < req.known.len
                && w.end <= req.known.len
                && (w.start > 0 || w.end < req.known.len)
        });
        if let Some(window) = window
            && let Some(part) = req.take_samples
            && !part.is_empty()
        {
            return self.render_inpaint_window_many(req, window, part, seeds, progress, cancel, per_step);
        }
        let started = Instant::now();
        let target = crate::inpaint::build_target(req.known, req.span.clone(), req.new_frames, req.tail)?;
        let codebooks = self.cfg.num_audio_codebook;
        let (ref_text, prompt_ids, prompt_len) = match req.prompt {
            Some(p) => (Some(p.text.as_str()), p.ids.as_slice(), p.frames()),
            None => (None, &[][..], 0),
        };
        let layout = build_layout(
            &self.bpe,
            codebooks,
            self.cfg.audio_mask_id as i32,
            req.text,
            ref_text,
            req.language,
            req.instruct,
            prompt_ids,
            prompt_len,
            target.len,
        )?;
        stages.prep_s = started.elapsed().as_secs_f64();
        let input = Inpaint { known: &target.known, span: target.span.clone() };
        let started = Instant::now();
        let tokens = if per_step {
            decode_many_timed(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                target.len,
                &req.params,
                seeds,
                Some(&input),
                progress,
                cancel,
                &mut stages.steps,
            )?
        } else {
            decode_many(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                target.len,
                &req.params,
                seeds,
                Some(&input),
                progress,
                cancel,
            )?
        };
        stages.decode_s = started.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(tokens.len());
        for tokens in tokens {
            // The wave of the target, before the post-process, so the tail samples cut cleanly.
            let mut wave = decode_wave(&self.gpu, &self.blas, &self.audio, &tokens.ids, tokens.len)?;
            if target.tail_frames > 0 {
                let cut = crate::silence::silence_samples().min(wave.len());
                wave.truncate(wave.len() - cut);
            }
            let wave = post_process(&wave, req.prompt.map(|p| p.rms));
            // The tail frames described samples that are no longer in the wave: leave them out.
            let tokens = crate::inpaint::strip_tail(&tokens, target.tail_frames);
            out.push(PartAudio { wave, tokens: Some(tokens) });
        }
        Ok((out, stages))
    }

    /// The short-context path for N candidates: decode the window once for all of them and splice
    /// each candidate into its own copy of the part.
    ///
    /// The wave comes back as the whole part, so every caller keeps the old contract. The level
    /// of the window is matched to the part before the splice, and each join gets a 10 ms
    /// crossfade. The tokens come back as the whole take row.
    #[allow(clippy::too_many_arguments)]
    fn render_inpaint_window_many(
        &self,
        req: &InpaintRequest,
        window: Range<usize>,
        part: &[f32],
        seeds: &[u64],
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
        per_step: bool,
    ) -> Result<(Vec<PartAudio>, TokenStages)> {
        let mut stages = TokenStages::default();
        let started = Instant::now();
        let known = crate::inpaint::slice_tokens(req.known, window.clone())?;
        let span = req.span.start - window.start..req.span.end - window.start;
        let target = crate::inpaint::build_target(&known, span, req.new_frames, req.tail)?;
        let codebooks = self.cfg.num_audio_codebook;
        let (ref_text, prompt_ids, prompt_len) = match req.prompt {
            Some(p) => (Some(p.text.as_str()), p.ids.as_slice(), p.frames()),
            None => (None, &[][..], 0),
        };
        let layout = build_layout(
            &self.bpe,
            codebooks,
            self.cfg.audio_mask_id as i32,
            req.text,
            ref_text,
            req.language,
            req.instruct,
            prompt_ids,
            prompt_len,
            target.len,
        )?;
        stages.prep_s = started.elapsed().as_secs_f64();
        let input = Inpaint { known: &target.known, span: target.span.clone() };
        let started = Instant::now();
        let tokens = if per_step {
            decode_many_timed(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                target.len,
                &req.params,
                seeds,
                Some(&input),
                progress,
                cancel,
                &mut stages.steps,
            )?
        } else {
            decode_many(
                &self.weights,
                &self.cfg,
                &self.gpu,
                &self.blas,
                &layout,
                prompt_len,
                target.len,
                &req.params,
                seeds,
                Some(&input),
                progress,
                cancel,
            )?
        };
        stages.decode_s = started.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(tokens.len());
        for tokens in tokens {
            let mut wave = decode_wave(&self.gpu, &self.blas, &self.audio, &tokens.ids, tokens.len)?;
            if target.tail_frames > 0 {
                let cut = crate::silence::silence_samples().min(wave.len());
                wave.truncate(wave.len() - cut);
            }
            // The whole-part path normalises a part to one level. A window sits inside a part
            // that already has that level, so match the level of the region it replaces instead.
            let gain = crate::inpaint::level_gain(part, &wave, window.clone(), req.span.clone(), RATE);
            for v in &mut wave {
                *v *= gain;
            }
            let wave = crate::inpaint::splice_window(part, &wave, window.clone(), RATE);
            let generated = crate::inpaint::strip_tail(&tokens, target.tail_frames);
            let tokens = crate::inpaint::replace_window(req.known, window.clone(), &generated)?;
            out.push(PartAudio { wave, tokens: Some(tokens) });
        }
        Ok((out, stages))
    }

    /// Tokens and audio in one call.
    ///
    /// A part over the engine's chunk threshold renders chunk by chunk (`crate::chunk`). A part
    /// under it takes the one-call path unchanged.
    pub fn render(&self, req: &PartRequest, progress: &mut dyn FnMut(usize, usize), cancel: Option<&AtomicBool>) -> Result<Vec<f32>> {
        self.render_with_tokens(req, progress, cancel).map(|audio| audio.wave)
    }

    /// Tokens and audio in one call, with the tokens when the part took the one-call path.
    ///
    /// The tokens let an inpaint decode start from the exact take. A chunked part decodes its
    /// chunks one by one and has no single token row, so it returns the wave alone.
    pub fn render_with_tokens(
        &self,
        req: &PartRequest,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
    ) -> Result<PartAudio> {
        match crate::chunk::split_part(req.text, self.expected_frames(req)) {
            None => self.render_one(req, progress, cancel),
            Some(chunks) => self.render_chunks(&chunks, req, progress, cancel).map(PartAudio::from),
        }
    }

    /// One model call: the whole part.
    fn render_one(&self, req: &PartRequest, progress: &mut dyn FnMut(usize, usize), cancel: Option<&AtomicBool>) -> Result<PartAudio> {
        let tokens = self.render_tokens(req, progress, cancel)?;
        let wave = self.wave_from_tokens(&tokens, req.prompt.map(|p| p.rms))?;
        Ok(PartAudio { wave, tokens: Some(tokens) })
    }

    /// The chunked path of the engine: every chunk with the same voice prompt, one join and one
    /// post-process.
    fn render_chunks(
        &self,
        chunks: &[String],
        req: &PartRequest,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f32>> {
        // One progress bar over all chunks: each chunk is a decode with its own steps.
        let count = chunks.len();
        let mut index = 0usize;
        let tokens = chunk_tokens_with(chunks, req, cancel, |chunk_req| {
            let i = index;
            index += 1;
            let mut scaled = |step: usize, steps: usize| {
                let (done, total) = crate::chunk::chunk_progress(i, count, step, steps);
                progress(done, total);
            };
            self.render_tokens(chunk_req, &mut scaled, cancel)
        })?;
        let mut waves = Vec::with_capacity(tokens.len());
        for chunk in &tokens {
            waves.push(decode_wave(&self.gpu, &self.blas, &self.audio, &chunk.ids, chunk.len)?);
        }
        let joined = crate::chunk::cross_fade(&waves, RATE);
        Ok(post_process(&joined, req.prompt.map(|p| p.rms)))
    }

    /// The frames a part is expected to need, for a progress bar before the render starts.
    pub fn expected_frames(&self, req: &PartRequest) -> usize {
        let (ref_text, ref_frames) = match req.prompt {
            Some(p) if p.frames() > 0 => (Some(p.text.as_str()), Some(p.frames())),
            _ => (None, None),
        };
        estimate_frames_for(req.text, req.language, ref_text, ref_frames, req.speed, req.tr)
    }
}

/// The token stage of a long part: one chunk at a time, with the cancel check between two.
///
/// The engine uses the voice prompt of the part for every chunk. Without a prompt it renders
/// chunk 0 alone and uses its tokens and its text as the prompt of the other chunks
/// (`_generate_chunked`, `first_chunk_map`).
///
/// The engine seeds torch once per render and every chunk draws from that one stream. Rust seeds
/// every decode call, so the chunk seed counts up from the part seed by one per chunk.
fn chunk_tokens_with(
    chunks: &[String],
    req: &PartRequest,
    cancel: Option<&AtomicBool>,
    mut tokens_for: impl FnMut(&PartRequest) -> Result<Tokens>,
) -> Result<Vec<Tokens>> {
    let mut out: Vec<Tokens> = Vec::with_capacity(chunks.len());
    let mut generated: Option<ClonePrompt> = None;
    for (index, text) in chunks.iter().enumerate() {
        if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return Err(TtsError::Cancelled);
        }
        let params = Params { seed: req.params.seed.wrapping_add(index as u64), ..req.params };
        let chunk_req = PartRequest { text, prompt: req.prompt.or(generated.as_ref()), params, ..*req };
        let tokens = tokens_for(&chunk_req)?;
        if index == 0 && req.prompt.is_none() {
            // The RMS is unused here: the post-process of the part reads `req.prompt`, which is
            // none for this path.
            generated = Some(ClonePrompt::new(tokens.ids.clone(), 0.0, text.clone()).map_err(TtsError::Render)?);
        }
        out.push(tokens);
    }
    Ok(out)
}

/// The render settings of one script run.
#[derive(Clone, Debug)]
pub struct ScriptSettings {
    pub params: Params,
    pub speed: f32,
    /// The silence between two parts of one paragraph, in seconds.
    pub pause: f32,
    /// The silence between two paragraphs, in seconds.
    pub para_pause: f32,
    pub base_seed: u64,
    /// The style instruction of the preset, or `None`.
    pub instruct: Option<String>,
    /// The pitch shift of the preset in semitones. 0 leaves the wave untouched.
    pub pitch: f32,
    /// The Turkish length rule and its rate. Every other language ignores it.
    pub tr: TrLength,
}

/// Render every part, write `part_<index>.wav` and `part_<index>.tokens`, and stop when
/// `cancel` is set.
///
/// The part file naming and the payload match the engine's `jobs.py`, so the app's take code
/// reads either one. A cancel returns the parts finished so far, as the engine does.
#[allow(clippy::too_many_arguments)]
pub fn render_script(
    voice: &Voice,
    parts: &[Part],
    prompt: Option<&ClonePrompt>,
    settings: &ScriptSettings,
    out_dir: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<RenderedPart>> {
    let has_prompt = prompt.is_some();
    render_parts_with(parts, settings, has_prompt, out_dir, cancel, progress, |part, seed| {
        let req = PartRequest {
            text: &part.text,
            language: Some(&part.language),
            instruct: settings.instruct.as_deref(),
            prompt,
            params: Params { seed, ..settings.params },
            speed: settings.speed,
            tr: settings.tr,
        };
        voice.render_with_tokens(&req, &mut |_, _| {}, Some(cancel))
    })
}

/// The part loop on its own, with the render as a closure, so it can be tested without a model.
///
/// The closure returns the wave and, when the render kept them, the part tokens. The loop
/// writes `part_<index>.tokens` next to the WAV.
#[allow(clippy::too_many_arguments)]
pub fn render_parts_with(
    parts: &[Part],
    settings: &ScriptSettings,
    has_prompt: bool,
    out_dir: &Path,
    cancel: &AtomicBool,
    progress: &mut dyn FnMut(usize, usize),
    mut render_one: impl FnMut(&Part, u64) -> Result<PartAudio>,
) -> Result<Vec<RenderedPart>> {
    std::fs::create_dir_all(out_dir).map_err(|e| TtsError::Render(format!("the output folder could not be made: {e}")))?;
    let total = parts.len();
    let mut done = Vec::new();
    for (n, part) in parts.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) {
            progress(n, total);
            return Ok(done);
        }
        let seed = seed_for(part.index, settings.base_seed, has_prompt);
        let audio = match render_one(part, seed) {
            Ok(audio) => audio,
            // A cancel inside a part keeps the parts finished before it, as a cancel between
            // parts does. The app shows a stopped render, not an error.
            Err(TtsError::Cancelled) => {
                progress(n, total);
                return Ok(done);
            }
            Err(e) => return Err(e),
        };
        // The engine shifts the pitch after the post-process and before the file (`jobs.py`,
        // line 180). 0 semitones returns the wave untouched.
        let wave = crate::pitch::shift(&audio.wave, RATE, settings.pitch);
        let file = out_dir.join(format!("part_{}.wav", part.index));
        write_wav(&file, &wave, RATE)?;
        // The tokens sit next to the WAV for an inpaint decode. A part with no single token row
        // removes an old file, so a stale take can never be the start of an inpaint.
        let tokens_path = token_file::part_path(out_dir, part.index);
        let tokens_file = match &audio.tokens {
            Some(tokens) => {
                token_file::write(&tokens_path, tokens).map_err(|e| TtsError::Render(format!("{}: {e}", tokens_path.display())))?;
                Some(tokens_path)
            }
            None => {
                let _ = std::fs::remove_file(&tokens_path);
                None
            }
        };
        done.push(RenderedPart {
            index: part.index,
            paragraph: part.paragraph,
            text: part.text.clone(),
            language: part.language.clone(),
            seed,
            file,
            tokens_file,
            seconds: wave.len() as f64 / RATE as f64,
        });
        progress(n + 1, total);
    }
    Ok(done)
}

/// Join the parts with the pauses: `pause` inside a paragraph and `para_pause` between two.
pub use crate::join::join_parts;

/// Write a mono 24 kHz WAV from floats.
pub fn write_wav(path: &Path, wave: &[f32], rate: u32) -> Result<()> {
    let spec = hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut writer = hound::WavWriter::create(path, spec).map_err(|e| TtsError::Render(format!("{}: {e}", path.display())))?;
    for v in wave {
        writer.write_sample((v.clamp(-1.0, 1.0) * 32767.0) as i16).map_err(|e| TtsError::Render(format!("{}: {e}", path.display())))?;
    }
    writer.finalize().map_err(|e| TtsError::Render(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> ScriptSettings {
        ScriptSettings {
            params: Params::default(),
            speed: 1.0,
            pause: 0.1,
            para_pause: 0.3,
            base_seed: 3,
            instruct: None,
            pitch: 0.0,
            tr: TrLength::default(),
        }
    }

    fn two_parts() -> Vec<Part> {
        vec![
            Part { index: 1, paragraph: 0, language: "tr".into(), text: "bir.".into() },
            Part { index: 2, paragraph: 1, language: "tr".into(), text: "iki.".into() },
        ]
    }

    #[test]
    fn the_part_loop_writes_the_engine_file_names() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let mut progress = Vec::new();
        let out = render_parts_with(
            &two_parts(),
            &settings(),
            true,
            dir.path(),
            &cancel,
            &mut |done, total| progress.push((done, total)),
            |part, seed| {
                seen.push((part.index, seed));
                Ok(vec![0.1f32; 480].into())
            },
        )
        .unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].file, dir.path().join("part_1.wav"));
        assert_eq!(out[1].file, dir.path().join("part_2.wav"));
        assert!(out.iter().all(|p| p.file.is_file()));
        assert_eq!(seen, vec![(1, 4), (2, 5)], "the seed counts up with a prompt");
        assert_eq!(progress, vec![(1, 2), (2, 2)]);
        assert!(out.iter().all(|p| p.tokens_file.is_none()), "a render without tokens writes no token file");
        assert!((out[0].seconds - 480.0 / RATE as f64).abs() < 1e-9);
    }

    #[test]
    fn the_part_tokens_write_next_to_the_part() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let tokens = Tokens { codebooks: 8, len: 3, ids: (0..24).map(|i| i * 3).collect() };
        let wanted = tokens.clone();
        let out = render_parts_with(&two_parts()[..1], &settings(), true, dir.path(), &cancel, &mut |_, _| {}, move |_, _| {
            Ok(PartAudio { wave: vec![0.0f32; 48], tokens: Some(wanted.clone()) })
        })
        .unwrap();
        let file = dir.path().join("part_1.tokens");
        assert_eq!(out[0].tokens_file.as_deref(), Some(file.as_path()));
        assert_eq!(token_file::read(&file).unwrap(), tokens, "the token file holds the same ids");
    }

    #[test]
    fn a_part_without_tokens_removes_an_old_token_file() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let stale = token_file::part_path(dir.path(), 1);
        token_file::write(&stale, &Tokens { codebooks: 8, len: 1, ids: vec![1; 8] }).unwrap();
        let out =
            render_parts_with(
                &two_parts()[..1],
                &settings(),
                true,
                dir.path(),
                &cancel,
                &mut |_, _| {},
                |_, _| Ok(vec![0.0f32; 48].into()),
            )
            .unwrap();
        assert!(out[0].tokens_file.is_none());
        assert!(!stale.exists(), "the stale token file must go, or an inpaint starts from the old take");
    }

    #[test]
    fn a_pitch_shift_of_zero_leaves_the_part_file_identical() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let tone = a_tone();
        let out =
            render_parts_with(&two_parts()[..1], &settings(), true, dir.path(), &cancel, &mut |_, _| {}, |_, _| Ok(tone.clone().into()))
                .unwrap();
        let plain = dir.path().join("plain.wav");
        write_wav(&plain, &tone, RATE).unwrap();
        assert_eq!(std::fs::read(&out[0].file).unwrap(), std::fs::read(&plain).unwrap(), "0 semitones must not change a sample");
    }

    #[test]
    fn a_pitch_shift_changes_the_part_and_keeps_its_length() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let tone = a_tone();
        let mut shifted = settings();
        shifted.pitch = 3.0;
        let out = render_parts_with(&two_parts()[..1], &shifted, true, dir.path(), &cancel, &mut |_, _| {}, |_, _| Ok(tone.clone().into()))
            .unwrap();
        let plain = dir.path().join("plain.wav");
        write_wav(&plain, &tone, RATE).unwrap();
        assert_ne!(std::fs::read(&out[0].file).unwrap(), std::fs::read(&plain).unwrap(), "+3 semitones must change the wave");
        assert_eq!(out[0].seconds, tone.len() as f64 / RATE as f64, "the length stays");
    }

    fn a_tone() -> Vec<f32> {
        (0..RATE as usize).map(|i| (2.0 * std::f64::consts::PI * 440.0 * i as f64 / RATE as f64).sin() as f32 * 0.4).collect()
    }

    #[test]
    fn a_cancel_inside_a_part_returns_the_parts_done_so_far() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let mut calls = 0;
        let mut progress = Vec::new();
        let mut report = |done: usize, total: usize| progress.push((done, total));
        let out = render_parts_with(&two_parts(), &settings(), true, dir.path(), &cancel, &mut report, |_, _| {
            calls += 1;
            if calls == 1 {
                return Ok(vec![0.1f32; 48].into());
            }
            // The second part stops inside its decode, after a step.
            Err(TtsError::Cancelled)
        })
        .unwrap();
        assert_eq!(out.len(), 1, "only the finished part comes back");
        assert_eq!(out[0].index, 1);
        assert!(out[0].file.is_file());
        assert_eq!(*progress.last().expect("a progress report"), (1, 2), "the loop reports the part it stopped in");
    }

    #[test]
    fn a_seed_only_voice_keeps_one_seed_and_a_cancel_stops_the_loop() {
        let dir = tempfile::tempdir().unwrap();
        let cancel = AtomicBool::new(false);
        let mut seeds = Vec::new();
        let mut out = render_parts_with(&two_parts(), &settings(), false, dir.path(), &cancel, &mut |_, _| {}, |_, seed| {
            seeds.push(seed);
            Ok(vec![0.0f32; 48].into())
        })
        .unwrap();
        assert_eq!(seeds, vec![3, 3], "no prompt, no count up");
        assert_eq!(out.len(), 2);

        cancel.store(true, Ordering::Relaxed);
        out = render_parts_with(&two_parts(), &settings(), true, dir.path(), &cancel, &mut |_, _| {}, |_, _| {
            panic!("a cancelled run must not render")
        })
        .unwrap();
        assert!(out.is_empty(), "a cancelled run returns no part");
    }

    #[test]
    fn a_written_wav_reads_back() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("part_1.wav");
        let wave: Vec<f32> = (0..2400).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        write_wav(&path, &wave, RATE).unwrap();
        let mut reader = hound::WavReader::open(&path).unwrap();
        assert_eq!(reader.spec().channels, 1);
        assert_eq!(reader.spec().sample_rate, RATE);
        let got: Vec<i16> = reader.samples::<i16>().map(|s| s.unwrap()).collect();
        assert_eq!(got.len(), wave.len());
        assert_eq!(got[0], 0);
        assert!((got[10] as f32 / 32767.0 - wave[10]).abs() < 1e-3);
    }

    fn chunk_request<'a>(text: &'a str, seed: u64) -> PartRequest<'a> {
        PartRequest {
            text,
            language: Some("tr"),
            instruct: None,
            prompt: None,
            params: Params { seed, ..Params::default() },
            speed: 1.0,
            tr: TrLength::default(),
        }
    }

    fn four_frames() -> Tokens {
        Tokens { codebooks: 8, len: 4, ids: vec![7; 32] }
    }

    #[test]
    fn a_chunked_part_counts_the_seed_up_and_uses_chunk_zero_as_the_prompt() {
        let chunks: Vec<String> = vec!["bir.".into(), "iki.".into(), "üç.".into()];
        let req = chunk_request("bir. iki. üç.", 3);
        let cancel = AtomicBool::new(false);
        let mut seen: Vec<(String, u64, Option<String>)> = Vec::new();
        let tokens = chunk_tokens_with(&chunks, &req, Some(&cancel), |chunk_req| {
            seen.push((chunk_req.text.to_string(), chunk_req.params.seed, chunk_req.prompt.map(|p| p.text.clone())));
            Ok(four_frames())
        })
        .unwrap();
        assert_eq!(tokens.len(), 3);
        assert_eq!(seen[0], ("bir.".to_string(), 3, None), "chunk 0 has no prompt");
        assert_eq!(seen[1], ("iki.".to_string(), 4, Some("bir.".to_string())), "chunk 0 is the reference");
        assert_eq!(seen[2], ("üç.".to_string(), 5, Some("bir.".to_string())), "every later chunk uses chunk 0");
    }

    #[test]
    fn every_chunk_gets_the_voice_prompt_of_the_part() {
        let prompt = ClonePrompt::new(vec![1; 8], 0.126, "kışa bir referans.".into()).unwrap();
        let chunks: Vec<String> = vec!["bir.".into(), "iki.".into()];
        let req = PartRequest { prompt: Some(&prompt), ..chunk_request("bir. iki.", 10) };
        let mut seen: Vec<(u64, Option<String>)> = Vec::new();
        chunk_tokens_with(&chunks, &req, None, |chunk_req| {
            seen.push((chunk_req.params.seed, chunk_req.prompt.map(|p| p.text.clone())));
            Ok(four_frames())
        })
        .unwrap();
        assert_eq!(
            seen,
            vec![(10, Some("kışa bir referans.".to_string())), (11, Some("kışa bir referans.".to_string()))],
            "the prompt is the same for both chunks and the seed counts up"
        );
    }

    #[test]
    fn a_cancel_between_two_chunks_stops_the_long_part() {
        let chunks: Vec<String> = vec!["bir.".into(), "iki.".into(), "üç.".into()];
        let req = chunk_request("bir. iki. üç.", 3);
        let cancel = AtomicBool::new(false);
        let mut calls = 0;
        let err = chunk_tokens_with(&chunks, &req, Some(&cancel), |_| {
            calls += 1;
            cancel.store(true, Ordering::Relaxed);
            Ok(four_frames())
        })
        .expect_err("the stop comes back as an error");
        assert!(matches!(err, TtsError::Cancelled), "{err}");
        assert_eq!(calls, 1, "the chunk after the stop must not render");
    }

    #[test]
    fn a_cancel_before_the_first_chunk_renders_nothing() {
        let chunks: Vec<String> = vec!["bir.".into(), "iki.".into()];
        let cancel = AtomicBool::new(true);
        let mut calls = 0;
        let err = chunk_tokens_with(&chunks, &chunk_request("bir. iki.", 3), Some(&cancel), |_| {
            calls += 1;
            Ok(four_frames())
        })
        .expect_err("a stopped run renders nothing");
        assert!(matches!(err, TtsError::Cancelled), "{err}");
        assert_eq!(calls, 0);
    }
}
