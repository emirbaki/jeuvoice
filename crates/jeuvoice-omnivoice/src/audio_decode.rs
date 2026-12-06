//! The Higgs audio decoder: codebook tokens in, a 24 kHz F32 waveform out.
//!
//! RVQ and `fc2` run first. The DAC decoder then applies one k7 convolution, five upsampling
//! blocks with three residual units each, a final Snake and a k7 convolution to one channel.
//! Every GEMM uses F16 input, F32 accumulation and F16 output.

use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{
    add_into, bias_add_rows, conv1d_im2col, conv_transpose_scatter, fill_f16, rvq_gather, snake,
};
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Tensor};

use crate::audio_weights::AudioWeights;
use crate::{Result, TtsError};

/// The channel counts of the five upsampling blocks.
const CHANNELS: [usize; 6] = [1024, 512, 256, 128, 64, 32];
/// The upsampling ratios. Their product is the 960 samples of one frame.
const STRIDES: [usize; 5] = [8, 5, 4, 2, 3];

/// The activation tensors of the RVQ and `fc2` stages for a pass of `t` frames.
pub struct AudioBuffers {
    pub tokens: Tensor,
    pub gathered: Tensor,
    pub rvq: Tensor,
    pub fc2: Tensor,
}

impl AudioBuffers {
    pub fn plan(plan: &mut ArenaPlan, t: usize) -> AudioBuffers {
        AudioBuffers {
            tokens: plan.add(DType::I32, &[8, t]),
            gathered: plan.add(DType::F16, &[8 * 64, t]),
            rvq: plan.add(DType::F16, &[1024, t]),
            fc2: plan.add(DType::F16, &[256, t]),
        }
    }
}

/// Run the quantizer and `fc2` on codebook-major `tokens` of `[8, t]` I32.
pub fn rvq_and_fc2(
    gpu: &Gpu,
    blas: &Blas,
    weights: &AudioWeights,
    arena: &Arena,
    buf: &AudioBuffers,
    tokens: &[i32],
    t: usize,
) -> Result<()> {
    check_tokens(tokens, t)?;
    arena.upload(gpu, &buf.tokens, tokens)?;
    rvq_gather(
        gpu,
        arena,
        &buf.tokens,
        &weights.arena,
        weights.get("rvq_embed")?,
        arena,
        &buf.gathered,
        t,
        8,
        1024,
        64,
    )?;
    gemm(gpu, blas, weights, "rvq_weight", &buf.gathered, arena, &buf.rvq, 1024, t, 512)?;
    bias_add_rows(gpu, arena, &buf.rvq, &weights.arena, weights.get("rvq_bias")?)?;
    gemm(gpu, blas, weights, "fc2.weight", &buf.rvq, arena, &buf.fc2, 256, t, 1024)?;
    bias_add_rows(gpu, arena, &buf.fc2, &weights.arena, weights.get("fc2.bias")?)?;
    Ok(())
}

/// Normalise the peak to 0.5, or match the reference level, then fade the two edges and pad both
/// sides with 0.1 s of silence. This is the engine's `_post_process_audio`:
///
/// 1. remove the silences (middle 500 ms, edges 100 ms each),
/// 2. if the reference RMS is under 0.1, scale to it (a loud reference leaves the audio alone),
///    otherwise scale the peak to 0.5,
/// 3. fade 0.1 s in and out and pad 0.1 s on each side.
pub fn post_process(wave: &[f32], ref_rms: Option<f32>) -> Vec<f32> {
    const RATE: u32 = 24_000;
    const FADE: usize = 2400; // 0.1 s at 24 kHz
    let trimmed = crate::audio_prep::remove_silence(wave, RATE, 500, 100, 100);
    let peak = trimmed.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    let gain = match ref_rms {
        Some(r) if r < 0.1 => {
            if r > 0.0 {
                Some(r / 0.1)
            } else {
                Some(0.0)
            }
        }
        Some(_) => None,
        None => {
            if peak > 1e-6 {
                Some(0.5 / peak)
            } else {
                None
            }
        }
    };
    let mut body: Vec<f32> = match gain {
        Some(g) => trimmed.iter().map(|v| v * g).collect(),
        None => trimmed,
    };
    let k = FADE.min(body.len() / 2);
    let n = body.len();
    for i in 0..k {
        let gain = i as f32 / k as f32;
        body[i] *= gain;
        body[n - 1 - i] *= gain;
    }
    let mut out = vec![0.0f32; body.len() + 2 * FADE];
    out[FADE..FADE + body.len()].copy_from_slice(&body);
    out
}

fn check_tokens(tokens: &[i32], t: usize) -> Result<()> {
    if tokens.len() != 8 * t {
        return Err(TtsError::Render(format!("the decoder needs {} token ids, got {}", 8 * t, tokens.len())));
    }
    if let Some(id) = tokens.iter().find(|&&v| v < 0 || v >= 1024) {
        return Err(TtsError::Render(format!("the decoder got codebook id {id} outside 0..1024")));
    }
    Ok(())
}

fn gemm(
    gpu: &Gpu,
    blas: &Blas,
    w: &AudioWeights,
    name: &str,
    x: &Tensor,
    arena: &Arena,
    out: &Tensor,
    rows: usize,
    t: usize,
    k: usize,
) -> Result<()> {
    let weight = w.get(name)?.reshaped(&[rows, k]);
    blas.gemm_f16(
        gpu,
        &w.arena.slice(&weight),
        Op::N,
        &arena.slice(x),
        Op::N,
        &arena.slice(out),
        rows,
        t,
        k,
        1.0,
        0.0,
    )
    .map_err(|e| TtsError::Render(format!("decoder GEMM {name} failed: {e}")))
}

fn alpha(w: &AudioWeights, name: &str, channels: usize) -> Result<Tensor> {
    Ok(w.get(name)?.reshaped(&[channels]))
}

/// Decode `tokens` of `[8, t]` into `960·t` F32 samples at 24 kHz.
///
/// Each stage owns a small arena sized to its real shape. The stage output crosses to the next
/// arena as a host vector; the largest of those vectors is about 1 MB, far smaller than the
/// device buffers that a single arena for every stage would need.
pub fn decode_wave(gpu: &Gpu, blas: &Blas, w: &AudioWeights, tokens: &[i32], t: usize) -> Result<Vec<f32>> {
    check_tokens(tokens, t)?;

    // RVQ and fc2.
    let mut plan = ArenaPlan::new();
    let buf = AudioBuffers::plan(&mut plan, t);
    let arena = Arena::new(gpu, &plan)?;
    rvq_and_fc2(gpu, blas, w, &arena, &buf, tokens, t)?;
    let mut h = arena.download::<half::f16>(&gpu, &buf.fc2)?;

    // The first convolution: [256, t] -> [1024, t].
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[256, t]);
    let cols = plan.add(DType::F16, &[256 * 7, t]);
    let out = plan.add(DType::F16, &[1024, t]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, &h)?;
    conv1d_im2col(gpu, &arena, &x, &cols, t, 256, 1)?;
    gemm(gpu, blas, w, "acoustic_decoder.conv1.weight", &cols, &arena, &out, 1024, t, 256 * 7)?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get("acoustic_decoder.conv1.bias")?)?;
    h = arena.download::<half::f16>(&gpu, &out)?;

    // Five upsampling blocks. Each has a Snake, a transposed convolution and three residual
    // units with dilations 1, 3 and 9.
    for b in 0..STRIDES.len() {
        let (cin, co, stride) = (CHANNELS[b], CHANNELS[b + 1], STRIDES[b]);
        let tin = t * STRIDES[..b].iter().product::<usize>();
        let lout = tin * stride;
        let pad = stride.div_ceil(2);
        let base = format!("acoustic_decoder.block.{b}");
        let mut plan = ArenaPlan::new();
        let x = plan.add(DType::F16, &[cin, tin]);
        let cur = plan.add(DType::F16, &[co, lout]);
        let save = plan.add(DType::F16, &[co, lout]);
        let tmp = plan.add(DType::F16, &[co, lout]);
        let cols = plan.add(DType::F16, &[co * 7, lout]);
        let up = plan.add(DType::F16, &[cin * 2 * stride, lout]);
        let arena = Arena::new(gpu, &plan)?;
        arena.upload(gpu, &x, &h)?;

        snake(gpu, &arena, &x, &w.arena, &alpha(w, &format!("{base}.snake1.alpha"), cin)?)?;
        if b == 0 {
        }
        fill_f16(gpu, &arena, &up, 0.0)?;
        conv_transpose_scatter(gpu, &arena, &x, &up, tin, cin, stride, pad, lout)?;
        gemm(gpu, blas, w, &format!("{base}.conv_t1.weight_t"), &up, &arena, &cur, co, lout, cin * 2 * stride)?;
        bias_add_rows(gpu, &arena, &cur, &w.arena, w.get(&format!("{base}.conv_t1.bias"))?)?;
        if b == 0 {
        }

        let mut active = cur;
        let mut other = save;
        for (unit, dilation) in [(1usize, 1usize), (2, 3), (3, 9)] {
            let u = format!("{base}.res_unit{unit}");
            // `other` keeps the unit input while `active` is overwritten with the convolution.
            fill_f16(gpu, &arena, &other, 0.0)?;
            add_into(gpu, &arena, &other, &active)?;
            snake(gpu, &arena, &active, &w.arena, &alpha(w, &format!("{u}.snake1.alpha"), co)?)?;
            conv1d_im2col(gpu, &arena, &active, &cols, lout, co, dilation)?;
            gemm(gpu, blas, w, &format!("{u}.conv1.weight"), &cols, &arena, &tmp, co, lout, co * 7)?;
            bias_add_rows(gpu, &arena, &tmp, &w.arena, w.get(&format!("{u}.conv1.bias"))?)?;
            snake(gpu, &arena, &tmp, &w.arena, &alpha(w, &format!("{u}.snake2.alpha"), co)?)?;
            gemm(gpu, blas, w, &format!("{u}.conv2.weight"), &tmp, &arena, &active, co, lout, co)?;
            bias_add_rows(gpu, &arena, &active, &w.arena, w.get(&format!("{u}.conv2.bias"))?)?;
            add_into(gpu, &arena, &other, &active)?;
            std::mem::swap(&mut active, &mut other);
        }
        h = arena.download::<half::f16>(&gpu, &active)?;
    }

    // Final Snake and the k7 convolution to one channel.
    let lout = t * 960;
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[32, lout]);
    let cols = plan.add(DType::F16, &[32 * 7, lout]);
    let out = plan.add(DType::F16, &[1, lout]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, &h)?;
    snake(gpu, &arena, &x, &w.arena, &alpha(w, "acoustic_decoder.snake1.alpha", 32)?)?;
    conv1d_im2col(gpu, &arena, &x, &cols, lout, 32, 1)?;
    gemm(gpu, blas, w, "acoustic_decoder.conv2.weight", &cols, &arena, &out, 1, lout, 32 * 7)?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get("acoustic_decoder.conv2.bias")?)?;
    let half = arena.download::<half::f16>(&gpu, &out)?;
    Ok(half.into_iter().map(|v| v.to_f32()).collect())
}
