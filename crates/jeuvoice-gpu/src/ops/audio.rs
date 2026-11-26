//! Host functions for the Higgs audio decoder. Each queues one kernel on the GPU stream.

use cuda_core::LaunchConfig;

use super::{fast_div, grid_elems};
use crate::{Arena, DType, Gpu, GpuError, Tensor};

/// Gather one codebook row per frame and quantizer into channels-first order:
/// `out[q·dim + k, t] = table[(q·codes + ids[q,t])·dim + k]`.
///
/// `ids` is `[codebooks, t]` I32, `table` is `[codebooks·codes, dim]` F16, and `out` is
/// `[codebooks·dim, t]` F16. The host checks the ids before this call.
pub fn rvq_gather(gpu: &Gpu, ids_arena: &Arena, ids: &Tensor, table_arena: &Arena, table: &Tensor, out_arena: &Arena, out: &Tensor, t: usize, codebooks: usize, codes: usize, dim: usize) -> Result<(), GpuError> {
    assert_eq!(ids.dtype, DType::I32, "rvq_gather: ids must be I32");
    assert_eq!(table.dtype, DType::F16, "rvq_gather: table must be F16");
    assert_eq!(out.dtype, DType::F16, "rvq_gather: out must be F16");
    assert_eq!(ids.shape(), &[codebooks, t], "rvq_gather: ids must be [codebooks, t]");
    assert_eq!(table.shape(), &[codebooks * codes, dim], "rvq_gather: table shape");
    assert_eq!(out.shape(), &[codebooks * dim, t], "rvq_gather: out shape");
    let n = out.numel();
    if n == 0 {
        return Ok(());
    }
    let (ids, table, out) = (
        ids_arena.slice::<i32>(ids),
        table_arena.slice::<half::f16>(table),
        out_arena.slice::<half::f16>(out),
    );
    // SAFETY: one thread per output value, the kernel stops at `n`, and no input overlaps `out`.
    unsafe {
        gpu.kernels()?.rvq_gather_f16(
            gpu.stream(),
            LaunchConfig::for_num_elems(grid_elems(n)),
            ids.as_ptr(),
            table.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            t,
            codebooks,
            codes,
            dim,
        )
    }?;
    Ok(())
}

/// In-place Snake activation of a `[rows, cols]` F16 tensor. `alpha` has one F32 value per
/// row, which is the channel of a channels-first decoder tensor. The sine and the sum use F32
/// and the result is rounded once on write.
pub fn snake(gpu: &Gpu, arena: &Arena, x: &Tensor, alpha: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "snake: x must be F16");
    assert_eq!(alpha.dtype, DType::F32, "snake: alpha must be F32");
    assert_eq!(x.shape().len(), 2, "snake: x must be [rows, cols]");
    assert_eq!(alpha.shape(), &[x.shape()[0]], "snake: alpha must have one value per row");
    let cols = x.shape()[1];
    let n = x.numel();
    if n == 0 {
        return Ok(());
    }
    let div = fast_div(cols, n);
    let (x, alpha) = (arena.slice::<half::f16>(x), arena.slice::<f32>(alpha));
    // SAFETY: one thread per value, the kernel stops at `n`, and `alpha` does not overlap `x`.
    unsafe {
        gpu.kernels()?.snake_f16(
            gpu.stream(),
            LaunchConfig::for_num_elems(grid_elems(n)),
            x.as_mut_ptr().cast(),
            alpha.as_ptr(),
            grid_elems(n),
            div.magic,
            div.shift,
        )
    }?;
    Ok(())
}

/// Add a per-row bias to a channels-first F16 tensor in place.
///
/// `x` is `[rows, cols]` and `bias` is `[rows]`. Both are F16. The sum uses F32 and is rounded
/// once on write.
pub fn bias_add_rows(gpu: &Gpu, x_arena: &Arena, x: &Tensor, bias_arena: &Arena, bias: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "bias_add_rows: x must be F16");
    assert_eq!(bias.dtype, DType::F16, "bias_add_rows: bias must be F16");
    assert_eq!(x.shape().len(), 2, "bias_add_rows: x must be [rows, cols]");
    assert_eq!(bias.shape(), &[x.shape()[0]], "bias_add_rows: bias must have one value per row");
    let (rows, cols) = (x.shape()[0], x.shape()[1]);
    if x.numel() == 0 {
        return Ok(());
    }
    let (x, bias) = (x_arena.slice::<half::f16>(x), bias_arena.slice::<half::f16>(bias));
    // SAFETY: one thread per value, the kernel stops at rows·cols, and `bias` does not overlap `x`.
    unsafe {
        gpu.kernels()?.bias_add_rows_f16(
            gpu.stream(),
            LaunchConfig::for_num_elems(grid_elems(x.len())),
            x.as_mut_ptr().cast(),
            bias.as_ptr().cast(),
            rows,
            cols,
        )
    }?;
    Ok(())
}
