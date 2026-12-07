//! The W8A8 path: per-row int8 activations, an int8 x int8 GEMM through cuBLAS, and the
//! dequantize epilogue that applies the row and column scales.
//!
//! Unlike the weight-only path (`gemm_w8a16`), the tensor cores take int8 on both sides, which is
//! about twice the f16 rate on sm_86. The price is the activation quantize before the GEMM and
//! the i32 product it leaves behind; the epilogue folds the two scales into one f32 multiply per
//! output.

use cuda_core::LaunchConfig;
use half::f16;

use super::grid_elems;
use crate::blas::{Blas, Op};
use crate::kernels::ROW_BLOCK;
use crate::{Arena, DType, Gpu, GpuError, Tensor};

/// The largest code the activation quantizer writes.
pub const ACT_MAX: f32 = 127.0;

/// Quantize `x [rows, d]` f16 to int8 codes with one f16 scale per row.
///
/// `inv_s` is the SmoothQuant `1/s` of the linear whose input this is, or `None` when the
/// producer already folded it (the norm weights of `q/k/v` and `gate/up` carry it). The codes go
/// to `codes` (`I8 [rows, d]`) and the scales to `scale` (`F16 [rows]`).
pub fn quantize_act(gpu: &Gpu, arena: &Arena, x: &Tensor, inv_s: Option<&Tensor>, codes: &Tensor, scale: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype(), DType::F16, "quantize_act: x must be F16");
    assert_eq!(codes.dtype(), DType::I8, "quantize_act: the codes must be I8");
    assert_eq!(scale.dtype(), DType::F16, "quantize_act: the scale must be F16");
    assert_eq!(x.shape().len(), 2, "quantize_act: x must be [rows, d]");
    let (rows, d) = (x.shape()[0], x.shape()[1]);
    assert_eq!(codes.shape(), &[rows, d], "quantize_act: the codes must have the shape of x");
    assert_eq!(scale.shape(), &[rows], "quantize_act: one scale per row");
    if let Some(inv) = inv_s {
        assert_eq!(inv.dtype(), DType::F32, "quantize_act: inv_s must be F32");
        assert_eq!(inv.shape(), &[d], "quantize_act: inv_s needs one value per input channel");
    }
    if rows == 0 || d == 0 {
        return Ok(());
    }
    let xs = arena.slice::<f16>(x);
    let var = match inv_s {
        Some(inv) => Some(arena.slice::<f32>(inv)),
        None => None,
    };
    let (ys, ss) = (arena.slice::<i8>(codes), arena.slice::<f16>(scale));
    let cfg = LaunchConfig { grid_dim: (grid_elems(rows), 1, 1), block_dim: (ROW_BLOCK, 1, 1), shared_mem_bytes: 0 };
    let var_ptr = var.as_ref().map_or(std::ptr::null(), |v| v.as_ptr());
    // SAFETY: one block of ROW_BLOCK threads per row, the row is inside every buffer, and the
    // divisor, when present, has one value per column.
    unsafe {
        gpu.kernels()?.quantize_rows_i8(
            gpu.stream(),
            cfg,
            xs.as_ptr().cast(),
            var_ptr,
            ys.as_mut_ptr().cast(),
            ss.as_mut_ptr().cast(),
            rows as u32,
            d as u32,
        )
    }?;
    Ok(())
}

/// `y = alpha · (acc · a_scale[r] · w_scale[c]) + beta · y`, with `acc [rows, n]` i32,
/// `a_scale [rows]` and `w_scale [n]` f16. `y` is F16 (`beta` 0) or F32 (the residual stream).
#[allow(clippy::too_many_arguments)]
pub fn dequant_i32(
    gpu: &Gpu,
    arena: &Arena,
    acc: &Tensor,
    a_scale: &Tensor,
    w_scale: &Tensor,
    y: &Tensor,
    alpha: f32,
    beta: f32,
) -> Result<(), GpuError> {
    assert_eq!(acc.dtype(), DType::I32, "dequant_i32: the accumulator must be I32");
    assert_eq!(a_scale.dtype(), DType::F16, "dequant_i32: the activation scale must be F16");
    assert_eq!(w_scale.dtype(), DType::F16, "dequant_i32: the weight scale must be F16");
    assert!(matches!(y.dtype(), DType::F16 | DType::F32), "dequant_i32: y must be F16 or F32");
    assert_eq!(acc.shape().len(), 2, "dequant_i32: the accumulator must be [rows, n]");
    let (rows, n) = (acc.shape()[0], acc.shape()[1]);
    assert_eq!(y.shape(), &[rows, n], "dequant_i32: y must have the shape of the accumulator");
    assert_eq!(a_scale.shape(), &[rows], "dequant_i32: one activation scale per row");
    assert_eq!(w_scale.shape(), &[n], "dequant_i32: one weight scale per output channel");
    if rows == 0 || n == 0 {
        return Ok(());
    }
    let asl = arena.slice::<i32>(acc);
    let (ass, wss) = (arena.slice::<f16>(a_scale), arena.slice::<f16>(w_scale));
    let cfg = LaunchConfig::for_num_elems(grid_elems(rows * n));
    let k = gpu.kernels()?;
    // SAFETY: one thread per output, and every index is inside its buffer (checked above).
    match y.dtype() {
        DType::F16 => {
            let ys = arena.slice::<f16>(y);
            unsafe {
                k.dequant_i32_f16(
                    gpu.stream(),
                    cfg,
                    asl.as_ptr(),
                    ass.as_ptr().cast(),
                    wss.as_ptr().cast(),
                    ys.as_mut_ptr().cast(),
                    rows as u32,
                    n as u32,
                    alpha,
                    beta,
                )
            }?
        }
        _ => {
            let ys = arena.slice::<f32>(y);
            unsafe {
                k.dequant_i32_f32(
                    gpu.stream(),
                    cfg,
                    asl.as_ptr(),
                    ass.as_ptr().cast(),
                    wss.as_ptr().cast(),
                    ys.as_mut_ptr(),
                    rows as u32,
                    n as u32,
                    alpha,
                    beta,
                )
            }?
        }
    }
    Ok(())
}

/// The whole linear: quantize the activations, the int8 GEMM through cuBLAS, the epilogue.
///
/// `x` is `F16 [rows, k]`, `w` the int8 codes `[n, k]` with the per-channel scale `w_scale
/// [n]`, and `y` the output `F16 [rows, n]` or `F32` (the residual stream).
#[allow(clippy::too_many_arguments)]
pub fn gemm_w8a8(
    gpu: &Gpu,
    blas: &Blas,
    arena: &Arena,
    x: &Tensor,
    inv_s: Option<&Tensor>,
    codes: &Tensor,
    act_codes: &Tensor,
    act_scale: &Tensor,
    acc: &Tensor,
    w_scale: &Tensor,
    y: &Tensor,
    alpha: f32,
    beta: f32,
) -> Result<(), GpuError> {
    let (rows, k) = (x.shape()[0], x.shape()[1]);
    let n = codes.shape()[0];
    quantize_act(gpu, arena, x, inv_s, act_codes, act_scale)?;
    let xq = act_codes.prefix_as(&[rows, k]);
    let aq = arena.slice::<i8>(&xq);
    let wq = arena.slice::<i8>(codes);
    let c = acc.prefix_as(&[rows, n]);
    let ci = arena.slice::<i32>(&c);
    blas.gemm_i8_i32(gpu, &aq, Op::N, &wq, Op::T, &ci, rows, n, k)?;
    let as_ = act_scale.prefix_as(&[rows]);
    let yv = y.prefix_as(&[rows, n]);
    dequant_i32(gpu, arena, &c, &as_, w_scale, &yv, alpha, beta)
}
