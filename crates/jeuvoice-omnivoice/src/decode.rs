//! The masked iterative decode of OmniVoice (plan Phase 2, Tasks 9 and 10).
//!
//! Every step runs one forward pass over the whole sequence: the conditioned row and the
//! unconditioned row. Classifier-free guidance mixes their logits, the model picks a token
//! for every masked position, and the `k` most confident positions are written. The engine
//! does the same in `_generate_iterative` (`omnivoice.py:1275`).
//!
//! An inpaint decode starts from the known tokens of a take and masks only the frames of the
//! bad word. The other tokens stay fixed, so the model renders the word again in place.

use std::ops::Range;

use crate::TtsError;

/// How the positions are chosen and the tokens sampled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// No noise: the plain confidence order and the argmax token. This is the mode the
    /// fixtures record, and the only one a token comparison can reach.
    Deterministic,
    /// The app's mode: Gumbel noise on the position score and on the token choice.
    Product,
}

/// The decode settings of the engine (`OmniVoiceGenerationConfig`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Params {
    pub mode: Mode,
    /// The classifier-free guidance scale; 0 turns the guidance off.
    pub guidance: f32,
    pub num_step: usize,
    pub t_shift: f32,
    /// A score penalty per codebook, so the first codebook unmasks first.
    pub layer_penalty: f32,
    /// 0 for the deterministic mode, else the engine's 5.0.
    pub position_temperature: f32,
    /// 0 means greedy; the engine's product mode uses a top-k filter with a temperature.
    pub class_temperature: f32,
    pub seed: u64,
    /// The steps that run the guidance: `(start, end)`, half open. Outside the range a step runs
    /// the conditioned row alone, so it costs half a pass and the unconditioned row is never
    /// computed. `None` is the app of 2026-12-06: guidance on every step.
    pub cfg_steps: Option<(usize, usize)>,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            mode: Mode::Deterministic,
            guidance: 2.5,
            num_step: 32,
            t_shift: 0.1,
            layer_penalty: 5.0,
            position_temperature: 0.0,
            class_temperature: 0.0,
            seed: 42,
            cfg_steps: None,
        }
    }
}

impl Params {
    /// True when step `step` mixes the two rows. A step outside `cfg_steps` runs the conditioned
    /// row alone: no unconditioned pass, and the guidance scale is 0 for that step.
    pub fn guides(&self, step: usize) -> bool {
        self.cfg_steps.is_none_or(|(start, end)| step >= start && step < end)
    }

    /// The guidance scale of step `step`: the scale on a guided step, 0 on a conditioned-only one.
    pub fn guidance_at(&self, step: usize) -> f32 {
        if self.guides(step) { self.guidance } else { 0.0 }
    }
}

/// The time of one decode step, split into its two forward passes.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StepTime {
    /// The conditioned pass: the whole layout of `seq` positions.
    pub cond_s: f64,
    /// The unconditioned pass: the target frames alone. Zero on a conditioned-only step.
    pub uncond_s: f64,
    /// True when the step mixed the two rows, so `uncond_s` is a real pass.
    pub guided: bool,
}

/// The times of one decode, one row per step, in order. The bench tool reads these to report the
/// share of a render that goes to the unconditioned pass.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepTimes {
    pub steps: Vec<StepTime>,
}

impl StepTimes {
    /// The seconds of every conditioned pass.
    pub fn cond_s(&self) -> f64 {
        self.steps.iter().map(|s| s.cond_s).sum()
    }

    /// The seconds of every unconditioned pass.
    pub fn uncond_s(&self) -> f64 {
        self.steps.iter().map(|s| s.uncond_s).sum()
    }

    /// The seconds of the whole step loop.
    pub fn total_s(&self) -> f64 {
        self.cond_s() + self.uncond_s()
    }
}

/// The times of the steps, as `_get_time_steps`: a linspace, then the shift curve. The engine
/// computes both in f32, so the numbers are f32 before they reach the schedule.
pub fn time_steps(num_step: usize, t_shift: f32) -> Vec<f32> {
    (0..=num_step)
        .map(|i| {
            let t = i as f32 / num_step as f32;
            t_shift * t / (1.0 + (t_shift - 1.0) * t)
        })
        .collect()
}

/// How many `(codebook, position)` pairs each step unmasks. The last step takes the rest.
///
/// Every pair of the target is a candidate, so the total is `codebooks * target_len`. The
/// steps do not unmask evenly: the shift curve gives the early steps fewer pairs, because a
/// wrong token early costs more.
pub fn schedule(target_len: usize, codebooks: usize, params: &Params) -> Vec<usize> {
    schedule_positions(target_len * codebooks, params)
}

/// How many of `total` masked pairs each step unmasks. The last step takes the rest.
///
/// A normal decode masks `codebooks * target_len` pairs. An inpaint decode masks only
/// `codebooks * span.len()` pairs, so it uses the same curve over that smaller total.
pub fn schedule_positions(total: usize, params: &Params) -> Vec<usize> {
    let times = time_steps(params.num_step, params.t_shift);
    let mut remaining = total;
    let mut out = Vec::with_capacity(params.num_step);
    for step in 0..params.num_step {
        let count = if step == params.num_step - 1 {
            remaining
        } else {
            let span = times[step + 1] as f64 - times[step] as f64;
            (total as f64 * span).ceil() as usize
        };
        let count = count.min(remaining);
        out.push(count);
        remaining -= count;
    }
    out
}

/// The known target tokens of a take and the frames to render again. `known` is
/// codebook-major, `codebooks * target_len`. Every codebook of the frames in `span` starts
/// masked, and every frame outside the span keeps its known token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Inpaint<'a> {
    pub known: &'a [i32],
    pub span: Range<usize>,
}

/// Checks an inpaint input before the decode reads it. Returns `TtsError::Render` with a
/// message a user can act on, never a panic.
pub fn check_inpaint(known: &[i32], codebooks: usize, target_len: usize, span: &Range<usize>, mask_id: i32) -> crate::Result<()> {
    let need = codebooks * target_len;
    if known.len() != need {
        return Err(TtsError::Render(format!(
            "the inpaint input has {} known tokens, not {need} ({codebooks} codebooks of {target_len} frames)",
            known.len()
        )));
    }
    if span.start >= span.end {
        return Err(TtsError::Render(format!("the inpaint span {}..{} is empty", span.start, span.end)));
    }
    if span.end > target_len {
        return Err(TtsError::Render(format!("the inpaint span {}..{} ends past the {target_len} target frames", span.start, span.end)));
    }
    for c in 0..codebooks {
        for p in 0..target_len {
            if !span.contains(&p) && known[c * target_len + p] == mask_id {
                return Err(TtsError::Render(format!(
                    "the known token of codebook {c}, frame {p} is the mask id, but frame {p} is outside the span"
                )));
            }
        }
    }
    Ok(())
}

/// The target tokens of the first decode step: `known`, with every codebook of the span
/// frames set to the mask id. The input is checked first.
pub fn inpaint_start(known: &[i32], codebooks: usize, target_len: usize, span: &Range<usize>, mask_id: i32) -> crate::Result<Vec<i32>> {
    check_inpaint(known, codebooks, target_len, span, mask_id)?;
    let mut tokens = known.to_vec();
    for c in 0..codebooks {
        for p in span.clone() {
            tokens[c * target_len + p] = mask_id;
        }
    }
    Ok(tokens)
}

/// Sets the score of every pair outside the span to minus infinity. The top-k and the Gumbel
/// noise then cannot pick a known frame, so it keeps its input token.
pub fn mask_outside_span(scores: &mut [f32], codebooks: usize, target_len: usize, span: &Range<usize>) {
    assert_eq!(scores.len(), codebooks * target_len, "mask_outside_span: the scores must cover every codebook and frame");
    for c in 0..codebooks {
        for p in 0..target_len {
            if !span.contains(&p) {
                scores[c * target_len + p] = f32::NEG_INFINITY;
            }
        }
    }
}

/// Checks that every token outside the span still equals `known`. Returns
/// `TtsError::Render` if the decode changed one, never a panic.
pub fn check_identity(tokens: &[i32], known: &[i32], codebooks: usize, target_len: usize, span: &Range<usize>) -> crate::Result<()> {
    if tokens.len() != known.len() {
        return Err(TtsError::Render(format!("the inpaint decode returned {} tokens, not {}", tokens.len(), known.len())));
    }
    for c in 0..codebooks {
        for p in 0..target_len {
            let index = c * target_len + p;
            if !span.contains(&p) && tokens[index] != known[index] {
                return Err(TtsError::Render(format!(
                    "the inpaint decode changed codebook {c}, frame {p} outside the span: {} became {}",
                    known[index], tokens[index]
                )));
            }
        }
    }
    Ok(())
}

/// The most positions one pass can hold. A render of 8.4 s uses 486; the prompt and the target
/// of a long take stay under this number. `weights::T_MAX` is this value.
pub const T_MAX: usize = 1024;

/// The most candidates one decode loop runs together. The picker and "Try 3 more" ask for three;
/// a larger request is split into decodes of this size (`batch_chunks`).
pub const MAX_CANDIDATES: usize = 3;

/// The arena rows where the two forward passes of one decode step write their logits: the
/// conditioned pass (the whole sequence of `seq` positions) and the unconditioned pass (the
/// `target_len` masked frames).
///
/// The conditioned target block sits inside rows `[seq - target_len, seq)`, which is small when
/// there is no prompt (25 rows of text and style, no prompt frames). The later pass writes its
/// rows from its own start, so both passes cannot start at row zero: the unconditioned one would
/// overwrite the first frames of the conditioned logits (Phase 5, the no-prompt voice).
pub fn logit_write_rows(n: usize, seq: usize, target_len: usize) -> ((usize, usize), (usize, usize)) {
    // The batched conditioned pass writes n·seq rows from row zero. The unconditioned pass
    // writes its own block after the largest conditioned block, which is MAX_CANDIDATES·T_MAX
    // rows, so the two never overlap whatever `n` and the shapes are.
    ((0, n * seq), (MAX_CANDIDATES * T_MAX, n * target_len))
}

/// The candidate counts of one request, split into decodes of at most
/// [`MAX_CANDIDATES`].
///
/// The arena is planned for `2 · MAX_CANDIDATES` rows, so a longer list never fails: it runs as
/// several decode loops, in the order the seeds came.
pub fn batch_chunks(n: usize) -> Vec<usize> {
    let max = MAX_CANDIDATES;
    let mut out = Vec::new();
    let mut left = n;
    while left > 0 {
        let take = left.min(max);
        out.push(take);
        left -= take;
    }
    out
}

/// `[codebooks, len]` tokens: one row per codebook, the frame in place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tokens {
    pub codebooks: usize,
    pub len: usize,
    pub ids: Vec<i32>,
}

/// The log-softmax peak of one row and its index, for the guided logits
/// `(1 + guidance)·c - guidance·u` with the mask id set to minus infinity.
///
/// The engine computes `log_softmax(c) + g·(log_softmax(c) - log_softmax(u))` and then one
/// more `log_softmax`. The two inner normalisers are the same constant for every value of the
/// row, and the outer `log_softmax` removes it, so the result is `log_softmax((1+g)c - g·u)`
/// exactly, without the two extra exponentials.
// Only the unit tests call this CPU reference; the GPU decode has its own kernel.
#[cfg(test)]
fn guided_peak(c: &[f32], u: &[f32], guidance: f32, mask_id: usize, y: &mut [f32]) -> (f32, usize) {
    // The mask id is part of the normaliser: the engine masks it *after* the log_softmax, so
    // its value moves every row's confidence, and with it the order of the positions.
    let mut top = f32::NEG_INFINITY;
    let mut best = f32::NEG_INFINITY;
    let mut best_at = 0usize;
    for v in 0..c.len() {
        let value = (1.0 + guidance) * c[v] - guidance * u[v];
        y[v] = value;
        if value > top {
            top = value;
        }
        if v != mask_id && value > best {
            best = value;
            best_at = v;
        }
    }
    let mut sum = 0.0f32;
    for &value in y.iter() {
        sum += (value - top).exp();
    }
    (best - (sum.ln() + top), best_at)
}

/// A small seeded generator for the product mode: xorshift64* and the Gumbel transform. The
/// engine draws from torch's global Philox stream, which cannot be reproduced; the seed only
/// makes our product mode repeatable.
#[cfg(any(feature = "cuda-kernels", test))]
struct Rng(u64);

/// The stream for a seed. Xorshift cannot start from zero, so zero becomes one and every other
/// seed is used as written. The earlier `seed | 1` made seeds 42 and 43 the same stream.
#[cfg(any(feature = "cuda-kernels", test))]
fn rng_for(seed: u64) -> Rng {
    Rng(seed.max(1))
}

#[cfg(any(feature = "cuda-kernels", test))]
impl Rng {
    fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    }

    /// A value in `(0, 1)`: 24 random bits, never exactly zero.
    fn uniform(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32 + 0.5) / (1u32 << 24) as f32
    }

    /// `-ln(-ln(u))` with the engine's 1e-10 clamp.
    fn gumbel(&mut self) -> f32 {
        let u = self.uniform().clamp(1e-10, 1.0 - 1e-10);
        -(-u.ln()).ln()
    }
}

fn sample_row_inner<F: FnMut(usize) -> f32>(
    c: &[f32],
    u: &[f32],
    guidance: f32,
    mask_id: usize,
    temperature: f32,
    y: &mut [f32],
    mut noise: F,
) -> (f32, i32) {
    // `noise` takes a token id, as the engine's `torch.rand_like` gives one draw per token.
    let mut top = f32::NEG_INFINITY;
    for (v, slot) in y.iter_mut().enumerate() {
        *slot = (1.0 + guidance) * c[v] - guidance * u[v];
        if *slot > top {
            top = *slot;
        }
    }
    let mut sum = 0.0f32;
    for &value in y.iter() {
        sum += (value - top).exp();
    }
    let lse = sum.ln() + top;
    let mut best = f32::NEG_INFINITY;
    for (v, &value) in y.iter().enumerate() {
        if v != mask_id && value > best {
            best = value;
        }
    }
    let confidence = best - lse;
    if temperature <= 0.0 {
        let at = y.iter().enumerate().filter(|(v, _)| *v != mask_id).max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        return (confidence, at as i32);
    }
    // The engine keeps the top 10% of the 1025 tokens, then samples with the Gumbel trick.
    let k = ((y.len() as f64 * 0.1).ceil() as usize).max(1);
    let mut order: Vec<usize> = (0..y.len()).filter(|&v| v != mask_id).collect();
    order.select_nth_unstable_by(k - 1, |&a, &b| y[b].total_cmp(&y[a]));
    let keep = k.min(order.len());
    order[..keep].sort_unstable_by(|&a, &b| y[b].total_cmp(&y[a]).then(a.cmp(&b)));
    let mut best = f32::NEG_INFINITY;
    let mut at = 0i32;
    for &v in &order[..keep] {
        let value = y[v] / temperature + noise(v);
        if value > best {
            best = value;
            at = v as i32;
        }
    }
    (confidence, at)
}

/// One row of the product mode: the token from the top-k filtered distribution with Gumbel
/// noise, and the confidence of the unfiltered distribution for the position score.
#[cfg(test)]
fn sample_row(c: &[f32], u: &[f32], guidance: f32, mask_id: usize, temperature: f32, y: &mut [f32], rng: &mut Rng) -> (f32, i32) {
    sample_row_inner(c, u, guidance, mask_id, temperature, y, |_| rng.gumbel())
}

/// `sample_row` with a fixed noise vector. Tests use it to check the Gumbel formula without the
/// engine's unreproducible stream. The noise has one value per token id, as the engine's
/// `torch.rand_like` draws one value per token of the filtered row.
#[doc(hidden)]
pub fn sample_row_with_noise(
    c: &[f32],
    u: &[f32],
    guidance: f32,
    mask_id: usize,
    temperature: f32,
    y: &mut [f32],
    noise: &[f32],
) -> (f32, i32) {
    sample_row_inner(c, u, guidance, mask_id, temperature, y, |v| noise[v])
}

/// The flat indices of the `k` masked pairs with the best score, best first. A tie goes to the
/// lower flat index, so the choice is repeatable. The flat index is `codebook * len + position`,
/// as in the engine's `scores.flatten()`. `masked[i]` says that pair `i` still has no token.
///
/// The decode uses this for the positions of one step, and the parity harness uses it to hold
/// the noise fixed.
pub fn pick_positions(scores: &[f32], masked: &[bool], k: usize) -> Vec<usize> {
    assert_eq!(scores.len(), masked.len(), "pick_positions: the mask must cover the scores");
    let mut candidates: Vec<usize> = (0..scores.len()).filter(|&i| masked[i]).collect();
    let k = k.min(candidates.len());
    if k == 0 {
        return Vec::new();
    }
    candidates.select_nth_unstable_by(k - 1, |&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    candidates.truncate(k);
    candidates.sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    candidates
}

/// The step's position choice with the Gumbel noise given by the caller: every pair gets
/// `score / temperature + noise`, then only the masked pairs compete, as in the engine's
/// `_gumbel_sample` and `masked_fill_`. The engine draws the noise for the whole tensor, so the
/// noise is indexed by the flat pair index.
pub fn select_positions_with_noise(scores: &[f32], masked: &[bool], temperature: f32, k: usize, noise: &[f32]) -> Vec<usize> {
    assert_eq!(scores.len(), noise.len(), "select_positions_with_noise: one noise value per pair");
    let noised: Vec<f32> = scores.iter().zip(noise).map(|(&s, &n)| if temperature > 0.0 { s / temperature + n } else { s }).collect();
    pick_positions(&noised, masked, k)
}
#[cfg(feature = "cuda-kernels")]
pub use gpu::{decode, decode_inpaint, decode_inpaint_timed, decode_many, decode_many_timed};

#[cfg(feature = "cuda-kernels")]
mod gpu {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::time::Instant;

    use crate::{Result, TtsError};
    use jeuvoice_gpu::blas::Blas;
    use jeuvoice_gpu::ops::product_topk;
    use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, GpuError, Graph, Tensor};

    use crate::config::OmniVoiceConfig;
    use crate::forward::forward_compute;
    use crate::text::Layout;
    use crate::weights::OmniVoiceWeights;

    /// The tap callback of a captured forward pass. The decode does not read taps.
    fn no_taps(_: &str, _: &Arena, _: &Tensor) {}

    /// Runs the masked decode. `layout` is the step-0 sequence of the conditioned row: the
    /// style, the text and the prompt, with the target frames masked.
    ///
    /// `cancel` stops the decode at the start of a step, so the call ends within one step
    /// (about 100 ms) and returns [`TtsError::Cancelled`]. The tokens of a stopped decode are
    /// not used.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Tokens> {
        decode_inpaint_impl(w, cfg, gpu, blas, layout, prompt_len, target_len, params, &[params.seed], None, progress, cancel, None)
            .map(|mut tokens| tokens.remove(0))
    }

    /// Runs N candidates of one decode together: `n` seeds, 2n rows per forward pass.
    ///
    /// Every candidate has the same layout, its own seed and its own unmask order. A candidate
    /// gets the tokens a single decode with that seed gives; the batched forward pass is row
    /// independent, and every candidate keeps its own Gumbel stream.
    ///
    /// More than [`MAX_CANDIDATES`] seeds run as several decodes
    #[allow(clippy::too_many_arguments)]
    pub fn decode_many(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        seeds: &[u64],
        inpaint: Option<&Inpaint<'_>>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Vec<Tokens>> {
        decode_inpaint_impl(w, cfg, gpu, blas, layout, prompt_len, target_len, params, seeds, inpaint, progress, cancel, None)
    }

    /// [`decode_many`] with the time of every pass in `times`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_many_timed(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        seeds: &[u64],
        inpaint: Option<&Inpaint<'_>>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
        times: &mut StepTimes,
    ) -> Result<Vec<Tokens>> {
        decode_inpaint_impl(w, cfg, gpu, blas, layout, prompt_len, target_len, params, seeds, inpaint, progress, cancel, Some(times))
    }

    /// Runs the masked decode with an optional inpaint input.
    ///
    /// With `inpaint`, the tokens start from the known take, only the span frames are masked,
    /// and the schedule counts only `codebooks * span.len()` pairs. Every frame outside the
    /// span keeps its known token. Without `inpaint` the call is a normal decode.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_inpaint(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        inpaint: Option<&Inpaint<'_>>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
    ) -> Result<Tokens> {
        decode_inpaint_impl(w, cfg, gpu, blas, layout, prompt_len, target_len, params, &[params.seed], inpaint, progress, cancel, None)
            .map(|mut tokens| tokens.remove(0))
    }

    /// The inpaint decode with the time of every step in `times`.
    ///
    /// A timed decode synchronises after each pass, so the time of the conditioned row and of the
    /// unconditioned row are apart. The tokens are the same as [`decode_inpaint`] gives.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_inpaint_timed(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        inpaint: Option<&Inpaint<'_>>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
        times: &mut StepTimes,
    ) -> Result<Tokens> {
        decode_inpaint_impl(
            w,
            cfg,
            gpu,
            blas,
            layout,
            prompt_len,
            target_len,
            params,
            &[params.seed],
            inpaint,
            progress,
            cancel,
            Some(times),
        )
        .map(|mut tokens| tokens.remove(0))
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_inpaint_impl(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        seeds: &[u64],
        inpaint: Option<&Inpaint<'_>>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut times: Option<&mut StepTimes>,
    ) -> Result<Vec<Tokens>> {
        if params.num_step == 0 {
            return Err(TtsError::Render("the decode needs at least one step".into()));
        }
        if seeds.is_empty() {
            return Err(TtsError::Render("the decode needs at least one candidate".into()));
        }
        // The plan holds two rows per candidate for MAX_CANDIDATES candidates. A longer list runs
        // as several decodes, so a request never fails because of its size.
        let mut out: Vec<Tokens> = Vec::with_capacity(seeds.len());
        let mut at = 0;
        for size in batch_chunks(seeds.len()) {
            let chunk = &seeds[at..at + size];
            let tokens = decode_chunk(
                w,
                cfg,
                gpu,
                blas,
                layout,
                prompt_len,
                target_len,
                params,
                chunk,
                inpaint,
                progress,
                cancel,
                times.as_deref_mut(),
            )?;
            out.extend(tokens);
            at += size;
        }
        Ok(out)
    }

    /// One decode loop over `n = seeds.len()` candidates, `n <= MAX_CANDIDATES`.
    #[allow(clippy::too_many_arguments)]
    fn decode_chunk(
        w: &OmniVoiceWeights,
        cfg: &OmniVoiceConfig,
        gpu: &Gpu,
        blas: &Blas,
        layout: &Layout,
        prompt_len: usize,
        target_len: usize,
        params: &Params,
        seeds: &[u64],
        inpaint: Option<&Inpaint<'_>>,
        progress: &mut dyn FnMut(usize, usize),
        cancel: Option<&std::sync::atomic::AtomicBool>,
        mut times: Option<&mut StepTimes>,
    ) -> Result<Vec<Tokens>> {
        let n = seeds.len();
        assert!(n >= 1 && n <= MAX_CANDIDATES, "decode_chunk: {n} candidates");
        let codebooks = cfg.num_audio_codebook;
        let vocab = cfg.audio_vocab_size;
        let mask_id = cfg.audio_mask_id as usize;
        let seq = layout.len;
        let prefix = seq
            .checked_sub(prompt_len + target_len)
            .ok_or_else(|| TtsError::Render("the layout is shorter than the prompt and the target".into()))?;
        if layout.ids.len() != codebooks * seq || layout.audio_mask.len() != seq {
            return Err(TtsError::Render("the layout does not match the codebooks".into()));
        }
        if seq > crate::weights::T_MAX {
            return Err(TtsError::Render(format!(
                "the sequence of {seq} positions is longer than the plan ({} positions)",
                crate::weights::T_MAX
            )));
        }

        // Every candidate starts from the same tokens: the inpaint take with the span masked, or
        // the whole target masked. The check runs before any GPU work.
        let start = match inpaint {
            Some(input) => inpaint_start(input.known, codebooks, target_len, &input.span, mask_id as i32)?,
            None => vec![mask_id as i32; codebooks * target_len],
        };
        let mut tokens: Vec<Vec<i32>> = (0..n).map(|_| start.clone()).collect();
        // Each candidate keeps its own Gumbel stream, so its tokens match a single decode with the
        // same seed. The stream is drawn in the same order as the single-candidate path.
        let mut rngs: Vec<Rng> = seeds.iter().map(|&seed| rng_for(seed)).collect();
        // The rows of a step: candidate `r` occupies row `r` of the conditioned pass (`seq`
        // positions) and row `r` of the unconditioned pass (`target_len` positions).
        let mut ids = vec![mask_id as i32; n * codebooks * seq];
        let mut mask = vec![0i32; n * seq];
        for r in 0..n {
            mask[r * seq..(r + 1) * seq].copy_from_slice(&layout.audio_mask);
        }

        // An inpaint decode has only the span pairs to fill, so the same curve runs over the
        // smaller total. A normal decode masks the whole target.
        let masked_total = match inpaint {
            Some(input) => codebooks * input.span.len(),
            None => codebooks * target_len,
        };
        let counts = schedule_positions(masked_total, params);
        let width = w.act.logits.shape()[1];
        let mut scores: Vec<Vec<f32>> = (0..n).map(|_| vec![f32::NEG_INFINITY; codebooks * target_len]).collect();
        let mut picks: Vec<Vec<i32>> = (0..n).map(|_| vec![0i32; codebooks * target_len]).collect();
        let target = prefix + prompt_len;
        // The two passes write their logits to their own rows of the arena. Without a prompt the
        // target starts at row 25 or lower, so a shared start of zero would let the unconditioned
        // pass overwrite the first frames of the conditioned one.
        let (cond_write, uncond_write) = logit_write_rows(n, seq, target_len);

        // The top-k filter writes these once per decode and reuses them at every step. The
        // Gumbel stream stays on the host, so one seed remains repeatable.
        let top_k = ((vocab as f64 * 0.1).ceil() as usize).max(1);
        let topk = if params.mode == Mode::Product && params.class_temperature > 0.0 {
            let pairs = codebooks * target_len;
            let mut plan = ArenaPlan::new();
            let conf = plan.add(DType::F32, &[pairs]);
            let ids = plan.add(DType::I32, &[pairs, top_k]);
            let vals = plan.add(DType::F32, &[pairs, top_k]);
            Some((Arena::new(gpu, &plan)?, conf, ids, vals))
        } else {
            None
        };

        // Both forward shapes stay fixed for the whole decode. Capture one graph per row count,
        // shape and destination rows, and replay them after each upload. The graphs keep the
        // arena addresses, never host data.
        let limits = crate::inputs::Limits { codebooks, vocab: cfg.vocab_size, audio_vocab: cfg.audio_vocab_size };
        let mut graphs = w.graphs.lock().map_err(|_| TtsError::Render("the graph cache is poisoned".into()))?;
        for (rows, t, at) in [(n, seq, cond_write.0), (n, target_len, uncond_write.0)] {
            if graphs.contains_key(&(rows, t, at)) {
                continue;
            }
            // Warm up before capture. The first use of a kernel or a cuBLAS heuristic can
            // allocate memory, which capture does not allow.
            w.arena.upload(gpu, &w.act.ids.prefix_as(&[rows * codebooks, t]), &ids[..rows * codebooks * t])?;
            w.arena.upload(gpu, &w.act.mask.prefix_as(&[rows, t]), &mask[..rows * t])?;
            forward_compute(w, cfg, gpu, blas, rows, t, None, at, &mut no_taps)?;
            gpu.stream().synchronize().map_err(|e| TtsError::Render(e.to_string()))?;
            let graph = Graph::capture(gpu, || {
                forward_compute(w, cfg, gpu, blas, rows, t, None, at, &mut no_taps).map_err(|e| GpuError::Driver(e.to_string()))
            })
            .map_err(|e| TtsError::Render(format!("could not capture the forward pass: {e}")))?;
            graphs.insert((rows, t, at), graph);
        }
        let cond_graph = &graphs[&(n, seq, cond_write.0)];
        let uncond_graph = &graphs[&(n, target_len, uncond_write.0)];

        for step in 0..params.num_step {
            // A cancel check at the start of a step keeps the stop inside one step: the work
            // of a step is one forward pass of about 100 ms, so a render can stop at once.
            if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return Err(TtsError::Cancelled);
            }
            // A step with nothing to unmask needs no pass: the schedule is monotone, so the
            // only work left for it is the progress report.
            if counts[step] == 0 {
                progress(step, params.num_step);
                continue;
            }
            // 1. The conditioned rows: the layout with the tokens of every candidate written in.
            for r in 0..n {
                for c in 0..codebooks {
                    let base = (r * codebooks + c) * seq;
                    ids[base..base + seq].copy_from_slice(&layout.ids[c * seq..(c + 1) * seq]);
                    ids[base + target..base + target + target_len].copy_from_slice(&tokens[r][c * target_len..(c + 1) * target_len]);
                }
                mask[r * seq..(r + 1) * seq].copy_from_slice(&layout.audio_mask);
            }
            crate::inputs::check(&ids[..n * codebooks * seq], &mask[..n * seq], n, seq, limits, None)?;
            w.arena.upload(gpu, &w.act.ids.prefix_as(&[n * codebooks, seq]), &ids[..n * codebooks * seq])?;
            w.arena.upload(gpu, &w.act.mask.prefix_as(&[n, seq]), &mask[..n * seq])?;
            let started = Instant::now();
            cond_graph.launch(gpu).map_err(|e| TtsError::Render(e.to_string()))?;
            // A timed decode waits for the pass, so its time is the pass and not the launch. An
            // untimed decode keeps the app's path: one sync per step, after both launches.
            let cond_s = match times.is_some() {
                true => {
                    gpu.stream().synchronize().map_err(|e| TtsError::Render(e.to_string()))?;
                    started.elapsed().as_secs_f64()
                }
                false => 0.0,
            };
            // A step outside `cfg_steps` runs the conditioned row alone: the guidance scale is 0,
            // so the unconditioned row cannot change the pick, and the pass is skipped.
            let guided = params.guides(step);
            let guidance = params.guidance_at(step);
            let mut uncond_s = 0.0;
            if guided {
                // 2. The unconditioned rows: the target frames alone, no padding to `seq`. They
                //    write rows 0..n·target_len of their block, so the conditioned target rows at
                //    `target..` stay intact.
                for r in 0..n {
                    for c in 0..codebooks {
                        let base = (r * codebooks + c) * target_len;
                        ids[base..base + target_len].copy_from_slice(&tokens[r][c * target_len..(c + 1) * target_len]);
                    }
                }
                mask[..n * target_len].fill(1);
                crate::inputs::check(&ids[..n * codebooks * target_len], &mask[..n * target_len], n, target_len, limits, None)?;
                w.arena.upload(gpu, &w.act.ids.prefix_as(&[n * codebooks, target_len]), &ids[..n * codebooks * target_len])?;
                w.arena.upload(gpu, &w.act.mask.prefix_as(&[n, target_len]), &mask[..n * target_len])?;
                let started = Instant::now();
                uncond_graph.launch(gpu).map_err(|e| TtsError::Render(e.to_string()))?;
                if times.is_some() {
                    gpu.stream().synchronize().map_err(|e| TtsError::Render(e.to_string()))?;
                    uncond_s = started.elapsed().as_secs_f64();
                }
            }
            if let Some(times) = times.as_deref_mut() {
                times.steps.push(StepTime { cond_s, uncond_s, guided });
            }

            let pairs = codebooks * target_len;
            // The logits plane of candidate `r`: its own target block in each pass.
            let cond_plane = |r: usize| w.act.logits.rows_unaligned(cond_write.0 + r * seq + target, target_len);
            let uncond_plane = |r: usize| w.act.logits.rows_unaligned(uncond_write.0 + r * target_len, target_len);
            if let Some((top_arena, tconf, tids, tvals)) = &topk {
                // Only the top-k ids and values cross the bus. The engine's Philox stream cannot
                // be reproduced, so the host applies our seeded Gumbel noise to these values.
                for r in 0..n {
                    let c_plane = cond_plane(r);
                    // A conditioned-only step has no unconditioned row: `(1 + 0)·c - 0·u` is `c`,
                    // so the conditioned plane stands in for `u` and the scale is 0.
                    let u_plane = if guided { uncond_plane(r) } else { c_plane.clone() };
                    product_topk(
                        gpu, &w.arena, &c_plane, &u_plane, top_arena, tconf, tids, tvals, pairs, width, vocab, codebooks, mask_id,
                        guidance, top_k,
                    )?;
                    let conf_values = top_arena.download::<f32>(gpu, tconf)?;
                    let token_ids = top_arena.download::<i32>(gpu, tids)?;
                    let token_vals = top_arena.download::<f32>(gpu, tvals)?;
                    for c in 0..codebooks {
                        for p in 0..target_len {
                            let index = c * target_len + p;
                            if tokens[r][index] != mask_id as i32 {
                                continue;
                            }
                            let pair = p * codebooks + c;
                            let at = pair * top_k;
                            let mut best = f32::NEG_INFINITY;
                            let mut chosen = token_ids[at];
                            for j in 0..top_k {
                                let value = token_vals[at + j] / params.class_temperature + rngs[r].gumbel();
                                if value > best {
                                    best = value;
                                    chosen = token_ids[at + j];
                                }
                            }
                            scores[r][index] = conf_values[pair] - c as f32 * params.layer_penalty;
                            picks[r][index] = chosen;
                        }
                    }
                }
            }
            // The guided peak of the kernel serves the deterministic mode and the variety-0
            // product mode: the argmax token and the unfiltered peak are the same.
            if params.mode == Mode::Deterministic || params.class_temperature <= 0.0 {
                // 2. The guided peak on the GPU: one block per (position, codebook) pair. The two
                //    logit planes stay on the device, so a step moves 13.4 KiB to the host.
                let conf = w.act.conf.prefix_as(&[pairs]);
                let pick = w.act.pick.prefix_as(&[pairs]);
                for r in 0..n {
                    let c_plane = cond_plane(r);
                    let u_plane = if guided { uncond_plane(r) } else { c_plane.clone() };
                    jeuvoice_gpu::ops::guide_peak(
                        gpu, &w.arena, &c_plane, &u_plane, &conf, &pick, pairs, width, vocab, codebooks, mask_id, guidance,
                    )?;
                    let conf_values: Vec<f32> = w.arena.download::<f32>(gpu, &conf)?;
                    let pick_values: Vec<i32> = w.arena.download::<i32>(gpu, &pick)?;
                    for c in 0..codebooks {
                        for p in 0..target_len {
                            let pair = p * codebooks + c;
                            let index = c * target_len + p;
                            scores[r][index] = conf_values[pair] - c as f32 * params.layer_penalty;
                            picks[r][index] = pick_values[pair];
                        }
                    }
                }
            }
            // The position choice of every candidate, each with its own stream. A frame outside
            // the inpaint span keeps its known token: its score is minus infinity before the
            // top-k, so neither the score nor the Gumbel noise can pick it.
            for r in 0..n {
                if let Some(input) = inpaint {
                    mask_outside_span(&mut scores[r], codebooks, target_len, &input.span);
                }
                // The position noise of the product mode, drawn once per masked pair in
                // codebook-major order, so one seed is repeatable. With temperature 0 the score
                // is untouched, and the product mode gives the deterministic tokens.
                if params.mode == Mode::Product && params.position_temperature > 0.0 {
                    for index in 0..codebooks * target_len {
                        if tokens[r][index] == mask_id as i32 {
                            scores[r][index] = scores[r][index] / params.position_temperature + rngs[r].gumbel();
                        }
                    }
                }
                // 4. The `k` most confident positions among the still masked ones.
                let masked: Vec<bool> = tokens[r].iter().map(|&t| t == mask_id as i32).collect();
                for index in pick_positions(&scores[r], &masked, counts[step]) {
                    tokens[r][index] = picks[r][index];
                }
            }
            progress(step, params.num_step);
        }

        let mut out = Vec::with_capacity(n);
        for tokens in tokens {
            if tokens.iter().any(|&t| t == mask_id as i32) {
                return Err(TtsError::Render("the decode left masked frames: the schedule did not fill them".into()));
            }
            // An inpaint decode must leave every known frame as it was. A changed token means the
            // span or the schedule was wrong, so the take is not usable.
            if let Some(input) = inpaint {
                check_identity(&tokens, input.known, codebooks, target_len, &input.span)?;
            }
            out.push(Tokens { codebooks, len: target_len, ids: tokens });
        }
        Ok(out)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::ops::Range;

    /// A target of `target_len` frames and a known token per pair: codebook * 100 + frame.
    fn known_tokens(codebooks: usize, target_len: usize) -> Vec<i32> {
        let mut known = Vec::with_capacity(codebooks * target_len);
        for c in 0..codebooks {
            for p in 0..target_len {
                known.push((c * 100 + p) as i32);
            }
        }
        known
    }

    #[test]
    fn the_inpaint_schedule_counts_only_the_span() {
        let codebooks = 8;
        let target_len = 40;
        let span = 10..13;
        let params = Params { num_step: 32, ..Params::default() };
        let counts = schedule_positions(codebooks * span.len(), &params);
        assert_eq!(counts.len(), params.num_step);
        assert_eq!(counts.iter().sum::<usize>(), codebooks * span.len());
        // Every count is a real slice of the span, never of the whole target.
        let full = schedule(target_len, codebooks, &params);
        assert!(counts.iter().sum::<usize>() < full.iter().sum::<usize>());
        assert_eq!(full, schedule_positions(codebooks * target_len, &params));
    }

    #[test]
    fn an_inpaint_position_outside_the_span_is_never_picked() {
        // Two codebooks and four frames. The span is frames 1..3, so frames 0 and 3 are
        // known. The known promises the highest scores, and a large noise value: neither may
        // win a slot, because the mask sets them to minus infinity before the top-k.
        let codebooks = 2;
        let target_len = 4;
        let span = 1..3;
        let mut scores = vec![0.0f32; codebooks * target_len];
        scores[0] = 100.0;
        scores[codebooks * 3 + 1] = 90.0;
        mask_outside_span(&mut scores, codebooks, target_len, &span);
        assert_eq!(scores[0], f32::NEG_INFINITY);
        assert_eq!(scores[codebooks * 3 + 1], f32::NEG_INFINITY);
        let masked = vec![true; codebooks * target_len];
        let picks = pick_positions(&scores, &masked, codebooks * span.len());
        assert_eq!(picks.len(), codebooks * span.len());
        for flat in picks {
            let frame = flat % target_len;
            assert!(span.contains(&frame), "frame {frame} is outside the span");
        }
        // The Gumbel noise comes after the minus infinity: a finite noise cannot lift it.
        let mut noise = vec![0.0f32; codebooks * target_len];
        noise[0] = 1e9;
        noise[codebooks * 3 + 1] = 1e9;
        let picks = select_positions_with_noise(&scores, &masked, 1.0, codebooks * span.len(), &noise);
        for flat in picks {
            let frame = flat % target_len;
            assert!(span.contains(&frame), "frame {frame} is outside the span");
        }
    }

    #[test]
    fn the_guidance_schedule_defaults_to_every_step() {
        // Today's engine guides on every step. A default decode must keep that.
        let params = Params { num_step: 32, guidance: 2.5, ..Params::default() };
        assert_eq!(params.cfg_steps, None);
        for step in 0..params.num_step {
            assert!(params.guides(step), "step {step}");
            assert_eq!(params.guidance_at(step), 2.5, "step {step}");
        }
        // `None` has no end, so even a step index that never runs is guided.
        assert!(params.guides(params.num_step));
    }

    #[test]
    fn the_cfg_range_guides_only_its_steps() {
        let params = Params { num_step: 32, guidance: 2.5, cfg_steps: Some((4, 24)), ..Params::default() };
        let guided: Vec<usize> = (0..32).filter(|&s| params.guides(s)).collect();
        assert_eq!(guided, (4..24).collect::<Vec<_>>());
        assert_eq!(params.guidance_at(3), 0.0, "a step before the range runs the conditioned row alone");
        assert_eq!(params.guidance_at(4), 2.5, "the range starts at its first step");
        assert_eq!(params.guidance_at(23), 2.5, "the range ends before its end step");
        assert_eq!(params.guidance_at(24), 0.0);
        // The whole range is today's behavior.
        let today = Params { num_step: 32, guidance: 2.5, ..Params::default() };
        let full = Params { cfg_steps: Some((0, 32)), ..today };
        for step in 0..32 {
            assert_eq!(full.guidance_at(step), today.guidance_at(step), "step {step}");
            assert_eq!(full.guides(step), today.guides(step), "step {step}");
        }
    }

    #[test]
    fn the_step_times_add_up() {
        let times = StepTimes {
            steps: vec![StepTime { cond_s: 0.5, uncond_s: 0.2, guided: true }, StepTime { cond_s: 0.4, uncond_s: 0.0, guided: false }],
        };
        assert!((times.cond_s() - 0.9).abs() < 1e-12);
        assert!((times.uncond_s() - 0.2).abs() < 1e-12);
        assert!((times.total_s() - 1.1).abs() < 1e-12);
        // A conditioned-only step spent nothing on the unconditioned row.
        assert_eq!(times.steps[1].uncond_s, 0.0);
        assert!(!times.steps[1].guided);
    }

    #[test]
    fn the_inpaint_start_keeps_the_known_tokens_and_masks_the_span() {
        let codebooks = 3;
        let target_len = 5;
        let span = 2..4;
        let mask_id = 1024;
        let known = known_tokens(codebooks, target_len);
        let start = inpaint_start(&known, codebooks, target_len, &span, mask_id).unwrap();
        assert_eq!(start.len(), known.len());
        for c in 0..codebooks {
            for p in 0..target_len {
                let index = c * target_len + p;
                if span.contains(&p) {
                    assert_eq!(start[index], mask_id, "codebook {c}, frame {p}");
                } else {
                    assert_eq!(start[index], known[index], "codebook {c}, frame {p}");
                }
            }
        }
    }

    #[test]
    fn the_inpaint_input_is_checked() {
        let codebooks = 2;
        let target_len = 4;
        let mask_id = 1024;
        let known = known_tokens(codebooks, target_len);
        let valid = |span: Range<usize>, ids: &[i32]| inpaint_start(ids, codebooks, target_len, &span, mask_id);
        // A valid input passes.
        assert!(valid(1..3, &known).is_ok());
        // An empty span has nothing to render.
        assert!(valid(2..2, &known).is_err());
        // A span past the end has no frames.
        assert!(valid(3..5, &known).is_err());
        assert!(valid(4..4, &known).is_err());
        // The known tokens must cover every codebook and frame.
        assert!(valid(1..3, &known[..known.len() - 1]).is_err());
        let mut short = known.clone();
        short.push(7);
        assert!(valid(1..3, &short).is_err());
        // A mask id inside the known context means the caller lost a token.
        let mut masked = known.clone();
        masked[0] = mask_id;
        assert!(valid(1..3, &masked).is_err());
    }

    #[test]
    fn the_identity_check_reports_a_changed_token() {
        let codebooks = 2;
        let target_len = 4;
        let span = 1..3;
        let known = known_tokens(codebooks, target_len);
        let tokens = inpaint_start(&known, codebooks, target_len, &span, 1024).unwrap();
        // The masked span may change freely.
        assert!(check_identity(&tokens, &known, codebooks, target_len, &span).is_ok());
        let mut changed = tokens.clone();
        changed[0] = 9;
        assert!(check_identity(&changed, &known, codebooks, target_len, &span).is_err());
        let mut changed = tokens.clone();
        changed[codebooks * 3 + 1] = 9;
        assert!(check_identity(&changed, &known, codebooks, target_len, &span).is_err());
    }

    /// The engine's own formula, in f64: three log_softmaxes, the mask after the last one.
    fn engine_guide(c: &[f64], u: &[f64], g: f64, mask: usize) -> (f64, usize) {
        fn log_softmax(x: &[f64]) -> Vec<f64> {
            let top = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let sum: f64 = x.iter().map(|v| (v - top).exp()).sum();
            let lse = top + sum.ln();
            x.iter().map(|v| v - lse).collect()
        }
        let lc = log_softmax(c);
        let lu = log_softmax(u);
        let z: Vec<f64> = lc.iter().zip(&lu).map(|(c, u)| c + g * (c - u)).collect();
        let mut lp = log_softmax(&z);
        lp[mask] = f64::NEG_INFINITY;
        let (at, &value) = lp.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap();
        (value, at)
    }

    #[test]
    fn the_guidance_matches_the_engine_formula() {
        let cases: [(Vec<f64>, Vec<f64>, f64, usize); 4] = [
            (vec![1.0, 2.0, 3.0, 0.5], vec![0.0, 1.0, 2.0, 0.0], 0.0, 3),
            (vec![1.0, 2.0, 3.0, 0.5], vec![0.0, 1.0, 2.0, 0.0], 2.5, 3),
            // The mask id is the maximum before it is masked.
            (vec![-5.0, 20.0, 1.0, 2.0], vec![0.0, 19.0, 1.0, 1.0], 2.5, 1),
            // Large logits: the normaliser must be stable.
            (vec![1e4, 1e4 - 3.0, -1e4, 0.0], vec![1e4 - 1.0, 1e4 - 4.0, 0.0, -1e4], 2.5, 2),
        ];
        for (c, u, g, mask) in cases {
            let (cf, uf): (Vec<f32>, Vec<f32>) = (c.iter().map(|&v| v as f32).collect(), u.iter().map(|&v| v as f32).collect());
            let mut y = vec![0.0f32; c.len()];
            let (confidence, pick) = guided_peak(&cf, &uf, g as f32, mask, &mut y);
            let (want, want_pick) = engine_guide(&c, &u, g, mask);
            assert_eq!(pick, want_pick, "g = {g}, mask = {mask}");
            let tolerance = 1e-3 * want.abs().max(1.0);
            assert!((confidence as f64 - want).abs() <= tolerance, "g = {g}: {confidence} against {want}");
        }
    }

    #[test]
    fn the_mask_stays_in_the_normaliser() {
        // Raising only the mask logit moves every confidence down, so the score of a position
        // depends on it. The engine has the same behaviour, because it masks after the softmax.
        let c = [1.0f32, 2.0, 3.0, 0.0];
        let u = [0.0f32, 0.0, 0.0, 0.0];
        let mut y = vec![0.0f32; 4];
        let (low, _) = guided_peak(&c, &u, 2.5, 3, &mut y);
        let mut c_high = c;
        c_high[3] = 10.0;
        let (high, _) = guided_peak(&c_high, &u, 2.5, 3, &mut y);
        assert!(high < low - 1.0, "the mask logit must lower every confidence: {low} -> {high}");
    }
    #[test]
    fn the_product_sampling_stays_in_the_top_ten_percent() {
        // 20 tokens: the top 2 are far above the rest, so k = ceil(2.0) = 2.
        let mut c = vec![-5.0f32; 20];
        let u = vec![0.0f32; 20];
        c[3] = 10.0;
        c[11] = 9.0;
        let mut y = vec![0.0f32; 20];
        let mut rng = Rng(7);
        let mut seen = [0usize; 20];
        for _ in 0..2000 {
            let (_, token) = sample_row(&c, &u, 0.0, 19, 0.7, &mut y, &mut rng);
            seen[token as usize] += 1;
        }
        let outside = (0..20).any(|i| seen[i] > 0 && i != 3 && i != 11);
        assert!(!outside, "a token outside the top two was drawn: {seen:?}");
        assert!(seen[3] > 0 && seen[11] > 0, "both of the top two must appear: {seen:?}");
    }
    #[test]
    fn the_gumbel_stream_is_repeatable() {
        let mut a = Rng(42);
        let mut b = Rng(42);
        for draw in 0..8 {
            assert_eq!(a.gumbel(), b.gumbel(), "draw {draw}");
        }
        assert!(Rng(1).gumbel().is_finite());
    }

    #[test]
    fn neighbouring_seeds_do_not_collapse() {
        // `seed | 1` made 42 and 43 the same stream, so the product mode offered 6 draws
        // instead of 9 on three seeds.
        let mut a = rng_for(42);
        let mut b = rng_for(43);
        let first: Vec<f32> = (0..4).map(|_| a.gumbel()).collect();
        let second: Vec<f32> = (0..4).map(|_| b.gumbel()).collect();
        assert_ne!(first, second, "seed 42 and seed 43 must not share a stream");
        assert!(rng_for(0).gumbel().is_finite(), "a zero seed still starts xorshift");
        assert!(rng_for(1).gumbel().is_finite());
    }

    #[test]
    fn the_position_order_follows_the_noised_score() {
        let scores = [0.0f32, 2.0, 1.0, 3.0];
        assert_eq!(pick_positions(&scores, &[true; 4], 2), vec![3, 1]);
        // The temperature scales the score before the noise arrives, as in `_gumbel_sample`.
        let noise = [0.0f32; 4];
        assert_eq!(select_positions_with_noise(&scores, &[true; 4], 5.0, 4, &noise), vec![3, 1, 2, 0]);
    }

    #[test]
    fn the_two_logit_blocks_of_a_step_never_overlap() {
        // Every shape and every candidate count a decode can have: the conditioned pass writes
        // `n·seq` rows, the unconditioned one `n·target_len` rows in its own block.
        for n in 1..=MAX_CANDIDATES {
            for seq in 2..=T_MAX {
                for target_len in 1..seq {
                    let ((c_at, c_rows), (u_at, u_rows)) = logit_write_rows(n, seq, target_len);
                    let target = seq - target_len;
                    assert!(
                        c_at + c_rows <= u_at || u_at + u_rows <= target,
                        "{n} rows of {seq} positions and {target_len} frames: the conditioned rows {c_at}..{} and the unconditioned rows {u_at}..{} overlap the target block at {target}",
                        c_at + c_rows,
                        u_at + u_rows
                    );
                    assert!(
                        u_at + u_rows <= 2 * MAX_CANDIDATES * T_MAX,
                        "{n} rows of {seq} positions and {target_len} frames: the unconditioned logits end at {}, past the arena",
                        u_at + u_rows
                    );
                    // The conditioned block itself must fit the logits tensor too.
                    assert!(c_at + c_rows <= 2 * MAX_CANDIDATES * T_MAX);
                }
            }
        }
    }

    #[test]
    fn a_batch_over_the_plan_runs_as_several_decodes() {
        // The plan holds two rows per candidate. A longer list is not an error: it is split.
        assert_eq!(batch_chunks(MAX_CANDIDATES), vec![MAX_CANDIDATES]);
        assert_eq!(batch_chunks(1), vec![1]);
        let many = MAX_CANDIDATES + 2;
        assert_eq!(batch_chunks(many), vec![MAX_CANDIDATES, 2]);
        assert_eq!(batch_chunks(0), Vec::<usize>::new());
    }

    #[test]
    fn a_position_tie_goes_to_the_lower_flat_index() {
        assert_eq!(pick_positions(&[1.0f32; 4], &[true; 4], 2), vec![0, 1]);
        // An unmasked pair never competes, even when its score is the highest.
        assert_eq!(pick_positions(&[9.0f32, 1.0, 2.0, 0.0], &[false, true, true, true], 2), vec![2, 1]);
    }

    #[test]
    fn the_position_noise_is_indexed_by_the_flat_pair() {
        let noise = [0.1f32, 0.0, 0.9, 0.2];
        assert_eq!(select_positions_with_noise(&[0.0f32; 4], &[true; 4], 1.0, 2, &noise), vec![2, 3]);
        // A zero temperature keeps the plain order and ignores the noise.
        let scores = [0.0f32, 1.0, 2.0, 3.0];
        assert_eq!(select_positions_with_noise(&scores, &[true; 4], 0.0, 2, &noise), vec![3, 2]);
    }
}
