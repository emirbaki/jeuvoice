//! The Higgs audio decoder: codebook tokens in, a 24 kHz F32 waveform out.
//!
//! RVQ and `fc2` run first. The DAC decoder then applies one k7 convolution, five upsampling
//! blocks with three residual units each, a final Snake and a k7 convolution to one channel.
//! Every GEMM uses F16 input, F32 accumulation and F16 output.

use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{
    add_into, bias_add_rows, conv1d_im2col, conv_transpose_scatter, copy_f16, fill_f16, rvq_gather, snake,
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
        weights.get("rvq_embed"),
        arena,
        &buf.gathered,
        t,
        8,
        1024,
        64,
    )?;
    gemm(gpu, blas, weights, "rvq_weight", &buf.gathered, arena, &buf.rvq, 1024, t, 512)?;
    bias_add_rows(gpu, arena, &buf.rvq, &weights.arena, weights.get("rvq_bias"))?;
    gemm(gpu, blas, weights, "fc2.weight", &buf.rvq, arena, &buf.fc2, 256, t, 1024)?;
    bias_add_rows(gpu, arena, &buf.fc2, &weights.arena, weights.get("fc2.bias"))?;
    Ok(())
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
    let weight = w.get(name).reshaped(&[rows, k]);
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
