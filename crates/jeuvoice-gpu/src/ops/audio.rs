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

/// Copy an F16 tensor into another tensor of the same element count.
pub fn copy_f16(gpu: &Gpu, arena: &Arena, src: &Tensor, dst: &Tensor) -> Result<(), GpuError> {
    assert_eq!(src.dtype, DType::F16, "copy_f16: src must be F16");
    assert_eq!(dst.dtype, DType::F16, "copy_f16: dst must be F16");
    assert_eq!(src.numel(), dst.numel(), "copy_f16: element counts differ");
    let n = src.numel();
    if n == 0 {
        return Ok(());
    }
    let (src, dst) = (arena.slice::<half::f16>(src), arena.slice::<half::f16>(dst));
    // SAFETY: one thread per value, the kernel stops at `n`, and the tensors do not overlap.
    unsafe {
        gpu.kernels()?.copy_f16(gpu.stream(), LaunchConfig::for_num_elems(grid_elems(n)), src.as_ptr().cast(), dst.as_mut_ptr().cast(), n)
    }?;
    Ok(())
}

/// Build the im2col matrix of a kernel-7 conv from a `[cin, t]` F16 tensor into `[cin·7, t]`.
/// Positions outside the row read zero, so the convolution keeps its length.
pub fn conv1d_im2col(gpu: &Gpu, arena: &Arena, x: &Tensor, cols: &Tensor, t: usize, cin: usize, dilation: usize) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "conv1d_im2col: x must be F16");
    assert_eq!(cols.dtype, DType::F16, "conv1d_im2col: cols must be F16");
    assert_eq!(x.shape(), &[cin, t], "conv1d_im2col: x must be [cin, t]");
    assert_eq!(cols.shape(), &[cin * 7, t], "conv1d_im2col: cols must be [cin·7, t]");
    if t == 0 {
        return Ok(());
    }
    let (x, cols) = (arena.slice::<half::f16>(x), arena.slice::<half::f16>(cols));
    let cfg = LaunchConfig { grid_dim: (grid_elems(cin), 7, grid_elems(t).div_ceil(256)), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: every (channel, kernel offset, position) has one owner thread. The kernel guards
    // the tail position and reads only inside `x` when the source is in range.
    unsafe {
        gpu.kernels()?.conv1d_im2col_k7_f16(gpu.stream(), cfg, x.as_ptr().cast(), cols.as_mut_ptr().cast(), t, dilation)
    }?;
    Ok(())
}

/// Scatter a `[cin, t]` F16 tensor into the im2col matrix of a transposed convolution.
/// `up` must be zeroed first. The result is `[cin·2·stride, lout]`.
#[allow(clippy::too_many_arguments)]
pub fn conv_transpose_scatter(
    gpu: &Gpu,
    arena: &Arena,
    x: &Tensor,
    up: &Tensor,
    t: usize,
    cin: usize,
    stride: usize,
    pad: usize,
    lout: usize,
) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "conv_transpose_scatter: x must be F16");
    assert_eq!(up.dtype, DType::F16, "conv_transpose_scatter: up must be F16");
    assert_eq!(x.shape(), &[cin, t], "conv_transpose_scatter: x must be [cin, t]");
    assert_eq!(up.shape(), &[cin * 2 * stride, lout], "conv_transpose_scatter: up shape");
    if t == 0 {
        return Ok(());
    }
    let (x, up) = (arena.slice::<half::f16>(x), arena.slice::<half::f16>(up));
    let cfg = LaunchConfig {
        grid_dim: (grid_elems(cin), grid_elems(2 * stride), grid_elems(t).div_ceil(256)),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: every (channel, kernel offset, position) has one owner thread. The kernel guards
    // the tail and writes only when the output index is inside `lout`.
    unsafe {
        gpu.kernels()?.conv_transpose_scatter_f16(
            gpu.stream(),
            cfg,
            x.as_ptr().cast(),
            up.as_mut_ptr().cast(),
            t,
            stride,
            pad,
            lout,
        )
    }?;
    Ok(())
}

/// HuBERT depthwise position convolution with GELU. `x` is `[channels, time]`,
/// `w` is `[channels, per_group, kernel]` and `out` is `[channels, time-1]`.
#[allow(clippy::too_many_arguments)]
pub fn posconv_depthwise(
    gpu: &Gpu,
    arena: &Arena,
    x: &Tensor,
    w: &Tensor,
    bias: &Tensor,
    out: &Tensor,
    channels: usize,
    time: usize,
    per_group: usize,
    kernel: usize,
    pad: usize,
) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "posconv_depthwise: x must be F16");
    assert_eq!(w.dtype, DType::F16, "posconv_depthwise: w must be F16");
    assert_eq!(out.dtype, DType::F16, "posconv_depthwise: out must be F16");
    assert_eq!(x.shape(), &[channels, time], "posconv_depthwise: x shape");
    assert_eq!(w.shape(), &[channels, per_group, kernel], "posconv_depthwise: w shape");
    assert_eq!(bias.dtype, DType::F16, "posconv_depthwise: bias must be F16");
    assert_eq!(bias.shape(), &[channels], "posconv_depthwise: bias shape");
    assert_eq!(out.shape(), &[channels, time], "posconv_depthwise: out shape");
    let (x, w, bias, out) = (
        arena.slice::<half::f16>(x),
        arena.slice::<half::f16>(w),
        arena.slice::<half::f16>(bias),
        arena.slice::<half::f16>(out),
    );
    let cfg = LaunchConfig {
        grid_dim: (grid_elems(channels), grid_elems(time).div_ceil(256), 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: one thread per (channel, output position), and the kernel guards the tail.
    unsafe {
        gpu.kernels()?.posconv_depthwise_f16(
            gpu.stream(), cfg, x.as_ptr().cast(), w.as_ptr().cast(), bias.as_ptr().cast(), out.as_mut_ptr().cast(),
            channels, time, per_group, kernel, pad,
        )
    }?;
    Ok(())
}

/// Generic Conv1d im2col into `[cin·k, tout]`. Out-of-range taps read zero.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_im2col_gen(
    gpu: &Gpu,
    arena: &Arena,
    x: &Tensor,
    cols: &Tensor,
    t: usize,
    tout: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "conv1d_im2col_gen: x must be F16");
    assert_eq!(cols.dtype, DType::F16, "conv1d_im2col_gen: cols must be F16");
    let cin = x.shape()[0];
    assert_eq!(x.shape(), &[cin, t], "conv1d_im2col_gen: x must be [cin, t]");
    assert_eq!(cols.shape(), &[cin * k, tout], "conv1d_im2col_gen: cols shape");
    if tout == 0 {
        return Ok(());
    }
    let (x, cols) = (arena.slice::<half::f16>(x), arena.slice::<half::f16>(cols));
    let cfg = LaunchConfig {
        grid_dim: (grid_elems(cin), grid_elems(k), grid_elems(tout).div_ceil(256)),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: every (channel, kernel offset, output position) has one owner thread. The kernel
    // guards the tail and reads only inside `x` when the source is in range.
    unsafe {
        gpu.kernels()?.conv1d_im2col_gen_f16(
            gpu.stream(), cfg, x.as_ptr().cast(), cols.as_mut_ptr().cast(), t, tout, k, stride, pad, dilation,
        )
    }?;
    Ok(())
}

/// F32 version of `conv1d_im2col_gen`, for the F32 DAC acoustic encoder.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_im2col_gen_f32(
    gpu: &Gpu,
    arena: &Arena,
    x: &Tensor,
    cols: &Tensor,
    t: usize,
    tout: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F32, "conv1d_im2col_gen_f32: x must be F32");
    assert_eq!(cols.dtype, DType::F32, "conv1d_im2col_gen_f32: cols must be F32");
    let cin = x.shape()[0];
    assert_eq!(x.shape(), &[cin, t], "conv1d_im2col_gen_f32: x shape");
    assert_eq!(cols.shape(), &[cin * k, tout], "conv1d_im2col_gen_f32: cols shape");
    if tout == 0 {
        return Ok(());
    }
    let (x, cols) = (arena.slice::<f32>(x), arena.slice::<f32>(cols));
    let cfg = LaunchConfig {
        grid_dim: (grid_elems(cin), grid_elems(k), grid_elems(tout).div_ceil(256)),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    // SAFETY: one owner thread per (channel, kernel offset, output position).
    unsafe {
        gpu.kernels()?.conv1d_im2col_gen_f32(
            gpu.stream(), cfg, x.as_ptr(), cols.as_mut_ptr(), t, tout, k, stride, pad, dilation,
        )
    }?;
    Ok(())
}

/// Per-channel GroupNorm over time with one group per channel, then GELU, in place.
pub fn groupnorm_gelu(
    gpu: &Gpu,
    arena: &Arena,
    x: &Tensor,
    weight: &Tensor,
    bias: &Tensor,
    channels: usize,
    time: usize,
    eps: f32,
) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "groupnorm_gelu: x must be F16");
    assert_eq!(x.shape(), &[channels, time], "groupnorm_gelu: x shape");
    assert_eq!(weight.dtype, DType::F32, "groupnorm_gelu: weight must be F32");
    assert_eq!(bias.dtype, DType::F32, "groupnorm_gelu: bias must be F32");
    assert_eq!(weight.shape(), &[channels], "groupnorm_gelu: weight shape");
    assert_eq!(bias.shape(), &[channels], "groupnorm_gelu: bias shape");
    if x.numel() == 0 {
        return Ok(());
    }
    let (x, weight, bias) = (
        arena.slice::<half::f16>(x),
        arena.slice::<f32>(weight),
        arena.slice::<f32>(bias),
    );
    let cfg = LaunchConfig { grid_dim: (grid_elems(channels), 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: one block owns one channel. The affine tensors have one value per channel.
    unsafe {
        gpu.kernels()?.groupnorm_gelu_f16(
            gpu.stream(),
            cfg,
            x.as_mut_ptr().cast(),
            weight.as_ptr(),
            bias.as_ptr(),
            channels,
            time,
            eps,
        )
    }?;
    Ok(())
}

/// In-place Snake activation of a `[rows, cols]` F16 tensor. `alpha` has one F32 value per
/// row, which is the channel of a channels-first decoder tensor. The sine and the sum use F32
/// and the result is rounded once on write.
pub fn snake(gpu: &Gpu, x_arena: &Arena, x: &Tensor, alpha_arena: &Arena, alpha: &Tensor) -> Result<(), GpuError> {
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
    let (x, alpha) = (x_arena.slice::<half::f16>(x), alpha_arena.slice::<f32>(alpha));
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

/// In-place Snake activation of a `[rows, cols]` F32 tensor. `alpha` has one F32 value per
/// row, which is the channel of a channels-first DAC tensor.
pub fn snake_f32(gpu: &Gpu, x_arena: &Arena, x: &Tensor, alpha_arena: &Arena, alpha: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F32, "snake_f32: x must be F32");
    assert_eq!(alpha.dtype, DType::F32, "snake_f32: alpha must be F32");
    assert_eq!(x.shape().len(), 2, "snake_f32: x must be [rows, cols]");
    assert_eq!(alpha.shape(), &[x.shape()[0]], "snake_f32: alpha must have one value per row");
    let cols = x.shape()[1];
    let n = x.numel();
    if n == 0 {
        return Ok(());
    }
    let div = fast_div(cols, n);
    let (x, alpha) = (x_arena.slice::<f32>(x), alpha_arena.slice::<f32>(alpha));
    // SAFETY: one thread per value, the kernel stops at `n`, and `alpha` does not overlap `x`.
    unsafe {
        gpu.kernels()?.snake_f32(
            gpu.stream(),
            LaunchConfig::for_num_elems(grid_elems(n)),
            x.as_mut_ptr(),
            alpha.as_ptr(),
            grid_elems(n),
            div.magic,
            div.shift,
        )
    }?;
    Ok(())
}

/// Add a per-row bias to a channels-first F32 tensor in place. `x` is `[rows, cols]` and
/// `bias` is `[rows]`.
pub fn bias_add_rows_f32(gpu: &Gpu, x_arena: &Arena, x: &Tensor, bias_arena: &Arena, bias: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F32, "bias_add_rows_f32: x must be F32");
    assert_eq!(bias.dtype, DType::F32, "bias_add_rows_f32: bias must be F32");
    assert_eq!(x.shape().len(), 2, "bias_add_rows_f32: x must be [rows, cols]");
    assert_eq!(bias.shape(), &[x.shape()[0]], "bias_add_rows_f32: bias must have one value per row");
    let (rows, cols) = (x.shape()[0], x.shape()[1]);
    if x.numel() == 0 {
        return Ok(());
    }
    let (x, bias) = (x_arena.slice::<f32>(x), bias_arena.slice::<f32>(bias));
    // SAFETY: one thread per value, the kernel stops at rows·cols, and `bias` does not overlap `x`.
    unsafe {
        gpu.kernels()?.bias_add_rows_f32(
            gpu.stream(),
            LaunchConfig::for_num_elems(grid_elems(x.len())),
            x.as_mut_ptr(),
            bias.as_ptr(),
            rows,
            cols,
        )
    }?;
    Ok(())
}

/// Euclidean nearest code for each frame. `h` is `[dim, t]` F16, `codes` `[n_codes, dim]`
/// F16, `norms` `[n_codes]` F32 and `out` `[t]` I32.
pub fn nearest_code(
    gpu: &Gpu,
    h_arena: &Arena,
    h: &Tensor,
    codes_arena: &Arena,
    codes: &Tensor,
    norms_arena: &Arena,
    norms: &Tensor,
    out_arena: &Arena,
    out: &Tensor,
) -> Result<(), GpuError> {
    assert_eq!(h.dtype, DType::F16, "nearest_code: h must be F16");
    assert_eq!(codes.dtype, DType::F16, "nearest_code: codes must be F16");
    assert_eq!(norms.dtype, DType::F32, "nearest_code: norms must be F32");
    assert_eq!(out.dtype, DType::I32, "nearest_code: out must be I32");
    let (dim, t) = (h.shape()[0], h.shape()[1]);
    let n_codes = codes.shape()[0];
    assert_eq!(codes.shape(), &[n_codes, dim], "nearest_code: codes shape");
    assert_eq!(norms.shape(), &[n_codes], "nearest_code: norms shape");
    assert_eq!(out.shape(), &[t], "nearest_code: out shape");
    if t == 0 {
        return Ok(());
    }
    let (h, codes, norms, out) = (
        h_arena.slice::<half::f16>(h),
        codes_arena.slice::<half::f16>(codes),
        norms_arena.slice::<f32>(norms),
        out_arena.slice::<i32>(out),
    );
    // SAFETY: one thread per frame, and the kernel stops at `t`.
    unsafe {
        gpu.kernels()?.nearest_code_f16(
            gpu.stream(), LaunchConfig::for_num_elems(grid_elems(t)),
            h.as_ptr().cast(), codes.as_ptr().cast(), norms.as_ptr(), out.as_mut_ptr(), t, dim, n_codes,
        )
    }?;
    Ok(())
}

/// In-place exact GELU on an F16 tensor of any shape.
pub fn gelu(gpu: &Gpu, arena: &Arena, x: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "gelu: x must be F16");
    let n = x.numel();
    if n == 0 {
        return Ok(());
    }
    let x = arena.slice::<half::f16>(x);
    // SAFETY: one thread per value, and the kernel stops at `n`.
    unsafe {
        gpu.kernels()?.gelu_f16(gpu.stream(), LaunchConfig::for_num_elems(grid_elems(n)), x.as_mut_ptr().cast(), n)
    }?;
    Ok(())
}

/// In-place ELU on an F16 tensor of any shape.
pub fn elu(gpu: &Gpu, arena: &Arena, x: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "elu: x must be F16");
    let n = x.numel();
    if n == 0 {
        return Ok(());
    }
    let x = arena.slice::<half::f16>(x);
    // SAFETY: one thread per value, and the kernel stops at `n`.
    unsafe {
        gpu.kernels()?.elu_f16(gpu.stream(), LaunchConfig::for_num_elems(grid_elems(n)), x.as_mut_ptr().cast(), n)
    }?;
    Ok(())
}

/// Add a per-column F16 bias to a time-major `[rows, cols]` tensor in place.
pub fn bias_add_cols(gpu: &Gpu, x_arena: &Arena, x: &Tensor, bias_arena: &Arena, bias: &Tensor) -> Result<(), GpuError> {
    assert_eq!(x.dtype, DType::F16, "bias_add_cols: x must be F16");
    assert_eq!(bias.dtype, DType::F16, "bias_add_cols: bias must be F16");
    assert_eq!(x.shape().len(), 2, "bias_add_cols: x must be [rows, cols]");
    assert_eq!(bias.shape(), &[x.shape()[1]], "bias_add_cols: bias must have one value per column");
    let cols = x.shape()[1];
    let n = x.numel();
    if n == 0 {
        return Ok(());
    }
    let (x, bias) = (x_arena.slice::<half::f16>(x), bias_arena.slice::<half::f16>(bias));
    // SAFETY: one thread per value, the kernel stops at `n`, and the tensors do not overlap.
    unsafe {
        gpu.kernels()?.bias_add_cols_f16(
            gpu.stream(),
            LaunchConfig::for_num_elems(grid_elems(n)),
            x.as_mut_ptr().cast(),
            bias.as_ptr().cast(),
            n,
            cols,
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
