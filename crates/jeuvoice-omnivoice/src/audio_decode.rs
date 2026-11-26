//! The first stages of the Higgs audio decoder: residual vector quantization and `fc2`.
//!
//! The eight codebooks are folded into one gather and one GEMM. The host keeps the token data
//! in F16 after the gather. Every GEMM uses F32 accumulation and writes F16.

use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{bias_add_rows, rvq_gather};
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Tensor};

use crate::audio_weights::AudioWeights;
use crate::{Result, TtsError};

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
///
/// Every id must be below 1024. The mask id 1024 is a decode error, not a codebook value.
pub fn rvq_and_fc2(
    gpu: &Gpu,
    blas: &Blas,
    weights: &AudioWeights,
    arena: &Arena,
    buf: &AudioBuffers,
    tokens: &[i32],
    t: usize,
) -> Result<()> {
    if tokens.len() != 8 * t {
        return Err(TtsError::Render(format!("the decoder needs {} token ids, got {}", 8 * t, tokens.len())));
    }
    if let Some(id) = tokens.iter().find(|&&v| v < 0 || v >= 1024) {
        return Err(TtsError::Render(format!("the decoder got codebook id {id} outside 0..1024")));
    }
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
    // C[1024,t] = W[1024,512] · E[512,t]. The eight projection matrices are side by side in W.
    blas.gemm_f16(
        gpu,
        &weights.arena.slice(weights.get("rvq_weight")),
        Op::N,
        &arena.slice(&buf.gathered),
        Op::N,
        &arena.slice(&buf.rvq),
        1024,
        t,
        512,
        1.0,
        0.0,
    )?;
    bias_add_rows(gpu, arena, &buf.rvq, &weights.arena, weights.get("rvq_bias"))?;
    // Y[256,t] = fc2.weight[256,1024] · C[1024,t].
    blas.gemm_f16(
        gpu,
        &weights.arena.slice(weights.get("fc2.weight")),
        Op::N,
        &arena.slice(&buf.rvq),
        Op::N,
        &arena.slice(&buf.fc2),
        256,
        t,
        1024,
        1.0,
        0.0,
    )?;
    bias_add_rows(gpu, arena, &buf.fc2, &weights.arena, weights.get("fc2.bias"))?;
    Ok(())
}
