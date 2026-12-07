//! The weight-only int8 GEMM of the voice backbone: int8 weights times f16 activations.
//!
//! The 28 Qwen3 blocks hold their four linear matrices as int8 codes with one f16 scale per
//! output channel. The activations stay f16, so the tensor cores still take f16 operands: the
//! codes are exact in f16, and the scale goes on the f32 accumulator in the epilogue. The win is
//! memory: a matrix of `n x k` takes `n·k` bytes instead of `2·n·k`, and this card is bandwidth
//! bound at one sequence.
//!
//! There is no mixed int8-weight / f16-activation GEMM in cuBLAS (its int8 path takes int8 on
//! both sides and gives int32), so the kernel is ours: `kernels::gemm_w8a16_f16`.

use cuda_core::LaunchConfig;
use half::f16;

use super::grid_elems;
use crate::kernels::{TC_BM, TC_BN, TC_THREADS};
use crate::{Arena, DType, Gpu, GpuError, Tensor};

/// The largest code a symmetric int8 quantizer writes.
pub const Q_MAX: i32 = 127;

/// Quantize the rows of a `[rows, cols]` matrix to int8 with one scale per row.
///
/// The rule is symmetric: `scale = max|w| / 127`, then `q = round(w / scale)` clamped to
/// `-127..=127`. The scale is the f16 the card stores; the rounding of the weights is the only
/// error the int8 path adds. A row of zeros gets the scale 1.0 and codes of zero, so the
/// dequantized row is zero as well.
pub fn quantize_rows(values: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f16>) {
    assert_eq!(values.len(), rows * cols, "quantize_rows: the values do not fill {rows} rows of {cols}");
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &values[r * cols..(r + 1) * cols];
        let max = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max > 0.0 { max / Q_MAX as f32 } else { 0.0 };
        let stored = f16::from_f32(if scale > 0.0 { scale } else { 1.0 });
        scales.push(stored);
        // The codes use the scale the card will hold, not the f32 one, so `q · scale` is the
        // weight the GEMM reads.
        let inverse = if scale > 0.0 { 1.0 / stored.to_f32() } else { 0.0 };
        for &v in row {
            let q = (v * inverse).round().clamp(-(Q_MAX as f32), Q_MAX as f32) as i32;
            codes.push(q as i8);
        }
    }
    (codes, scales)
}

/// `C [m, n] = alpha · A [m, k] · Wᵀ + beta · C`, with `A` f16, `W` int8 `[n, k]` and one f16
/// scale per output channel. `C` may be F16 (`beta` 0) or F32 (the residual stream).
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a16(gpu: &Gpu, arena: &Arena, a: &Tensor, w: &Tensor, s: &Tensor, c: &Tensor, alpha: f32, beta: f32) -> Result<(), GpuError> {
    assert_eq!(a.dtype(), DType::F16, "gemm_w8a16: a must be F16");
    assert_eq!(w.dtype(), DType::I8, "gemm_w8a16: w must be I8");
    assert_eq!(s.dtype(), DType::F16, "gemm_w8a16: the scale must be F16");
    assert!(matches!(c.dtype(), DType::F16 | DType::F32), "gemm_w8a16: c must be F16 or F32");
    assert_eq!(a.shape().len(), 2, "gemm_w8a16: a must be [m, k]");
    assert_eq!(w.shape().len(), 2, "gemm_w8a16: w must be [n, k]");
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = w.shape()[0];
    assert_eq!(w.shape()[1], k, "gemm_w8a16: a is [m, {k}] but w is not [n, {k}]");
    assert_eq!(s.shape(), &[n], "gemm_w8a16: the scale needs one value per output channel");
    assert_eq!(c.shape(), &[m, n], "gemm_w8a16: c must be [m, n]");
    assert_ne!(c.offset(), a.offset(), "gemm_w8a16: c must not be a");
    assert_ne!(c.offset(), w.offset(), "gemm_w8a16: c must not be w");
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (asl, wsl, ssl) = (arena.slice::<f16>(a), arena.slice::<i8>(w), arena.slice::<f16>(s));
    let cfg = LaunchConfig {
        grid_dim: (grid_elems(n.div_ceil(TC_BN)), grid_elems(m.div_ceil(TC_BM)), 1),
        block_dim: (TC_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };
    let (m32, n32, k32) = (grid_elems(m), grid_elems(n), grid_elems(k));
    let kk = gpu.kernels()?;
    // SAFETY: the shapes are checked above, `c` is its own tensor, and the kernel masks every
    // read and write at the matrix edges.
    match c.dtype() {
        DType::F16 => {
            let csl = arena.slice::<f16>(c);
            unsafe {
                kk.gemm_w8a16_f16(
                    gpu.stream(),
                    cfg,
                    m32,
                    n32,
                    k32,
                    asl.as_ptr().cast(),
                    wsl.as_ptr().cast(),
                    ssl.as_ptr().cast(),
                    csl.as_mut_ptr().cast(),
                    alpha,
                    beta,
                )
            }?
        }
        _ => {
            let csl = arena.slice::<f32>(c);
            unsafe {
                kk.gemm_w8a16_f32(
                    gpu.stream(),
                    cfg,
                    m32,
                    n32,
                    k32,
                    asl.as_ptr().cast(),
                    wsl.as_ptr().cast(),
                    ssl.as_ptr().cast(),
                    csl.as_mut_ptr().cast(),
                    alpha,
                    beta,
                )
            }?
        }
    }
    Ok(())
}
