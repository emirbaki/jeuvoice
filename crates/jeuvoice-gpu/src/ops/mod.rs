//! Host functions that launch one kernel on arena tensors. Each checks shapes and types,
//! picks the launch size, and queues the kernel on the GPU stream (no sync).

use cuda_core::LaunchConfig;

mod attention;
mod attention_decode;
mod audio;
mod conv1d;
mod elementwise;
mod embed;
mod fastdiv;
mod gemm_int8;
mod gemm_lesson;
mod guide;
mod heads;
mod layernorm;
mod llm;
mod mel;
mod rmsnorm;
mod rope;
mod softmax;
mod swiglu;
mod w8a8;
pub use attention::{
    ATTN_SCALE, AttnKind, BidirScratch, attention, attention_bidir, attention_bidir_grouped, attention_flash128, merge_heads, split_heads,
};
pub use attention_decode::{DecodeAttnKind, ProbsOut, attention_decode, attention_decode_with, decode_split_scratch};
pub use audio::{
    bias_add_cols, bias_add_rows, bias_add_rows_f32, conv_transpose_scatter, conv1d_im2col, conv1d_im2col_gen, conv1d_im2col_gen_f32,
    copy_f16, elu, gelu, groupnorm_gelu, nearest_code, posconv_depthwise, rvq_gather, snake, snake_f32,
};
pub use conv1d::{ConvKind, Layout, conv1d, conv1d_with_layout};
pub use elementwise::{Width, add_into, add_into_f32, add_into_f32_f32, add_rows, bias_add, bias_gelu, bias_gelu_with, f16_to_f32};
pub use embed::{embed, embed_audio_sum, embed_f32, embed_one, embed_one_f32, embed_with};
pub use fastdiv::{FastDiv, fast_div, fast_div_test};
pub use gemm_int8::{Q_MAX, gemm_w8a16, quantize_rows};
pub use gemm_lesson::{GemmKind, gemm_lesson, mma_probe};
pub use guide::{guide_peak, product_topk};
pub use heads::{from_heads, to_heads, to_heads_at};
pub use layernorm::{LayerNormKind, layernorm, layernorm_to_f16, layernorm_with};
pub use llm::{embed_mixed, repeat_heads, rmsnorm_to_f16};
pub use mel::{log10_max, log10_max_partials, mel_frames, mel_window, power_spectrum};
pub use rmsnorm::{rmsnorm, rmsnorm_naive};
pub use rope::{RopeKind, rmsnorm_rows, rmsnorm_rows_naive, rmsnorm_rows_warp, rope, rope_inv_freq, rope_rows, rope_with};
pub use softmax::{SoftmaxKind, softmax_rows, softmax_rows_with};
pub use swiglu::{SwigluKind, swiglu, swiglu_strided, swiglu_with};
pub use w8a8::{ACT_MAX, dequant_i32, gemm_w8a8, quantize_act};

use crate::{Arena, DType, Gpu, GpuError, Tensor};

/// Test-only launch of the approximate intrinsic probe. It writes `[rsqrt, rcp]` per index.
#[doc(hidden)]
pub fn fast_math_probe(gpu: &Gpu, arena: &Arena, out: &Tensor, n: usize) -> Result<(), GpuError> {
    assert_eq!(out.dtype(), DType::F32, "fast_math_probe: out must be F32");
    assert_eq!(out.numel(), n * 2, "fast_math_probe: out needs two values per index");
    if n == 0 {
        return Ok(());
    }
    let o = arena.slice::<f32>(out);
    let cfg = LaunchConfig::for_num_elems(grid_elems(n));
    // SAFETY: `out` has 2n values and the kernel writes one pair per index below n.
    unsafe { gpu.kernels()?.fast_math_probe_kernel(gpu.stream(), cfg, o.as_mut_ptr(), n) }?;
    Ok(())
}

/// `out = a + b`, element by element. All three are `F32` with the same element count.
pub fn add_f32(gpu: &Gpu, arena: &Arena, a: &Tensor, b: &Tensor, out: &Tensor) -> Result<(), GpuError> {
    for t in [a, b, out] {
        assert_eq!(t.dtype, DType::F32, "add_f32 takes F32 tensors");
    }
    let n = out.numel();
    assert!(a.numel() == n && b.numel() == n, "add_f32: element counts differ");
    if n == 0 {
        return Ok(());
    }
    let (a, b, out) = (arena.slice::<f32>(a), arena.slice::<f32>(b), arena.slice::<f32>(out));
    let k = gpu.kernels()?;
    // SAFETY: one thread per element, the kernel stops at `n`, and `out` does not overlap
    // `a` or `b` (they are different arena tensors).
    unsafe { k.add_f32_ptr(gpu.stream(), LaunchConfig::for_num_elems(grid_elems(n)), a.as_ptr(), b.as_ptr(), out.as_mut_ptr(), n) }?;
    Ok(())
}

/// Set every element of the `F16` tensor `out` to `v` (rounded to fp16).
pub fn fill_f16(gpu: &Gpu, arena: &Arena, out: &Tensor, v: f32) -> Result<(), GpuError> {
    assert_eq!(out.dtype, DType::F16, "fill_f16 takes an F16 tensor");
    let n = out.numel();
    if n == 0 {
        return Ok(());
    }
    let out = arena.slice::<half::f16>(out);
    let k = gpu.kernels()?;
    // SAFETY: one thread per element, and the kernel stops at `n`. Host `half::f16` and the
    // device `f16` have the same 2-byte IEEE layout.
    unsafe { k.fill_f16(gpu.stream(), LaunchConfig::for_num_elems(grid_elems(n)), out.as_mut_ptr().cast(), n, v) }?;
    Ok(())
}

/// An element count as the `u32` that `LaunchConfig::for_num_elems` takes.
///
/// # Panics
/// If `n` does not fit in `u32`: a launch that silently skipped elements would be worse.
pub(crate) fn grid_elems(n: usize) -> u32 {
    u32::try_from(n).unwrap_or_else(|_| panic!("{n} elements is too many for one launch"))
}

/// Test only: runs `block_sum_twice_f32` (two `block_sum` calls in one kernel) and writes
/// both sums to `out` (`F32`, 2 elements).
#[doc(hidden)]
pub fn block_sum_twice_test(gpu: &Gpu, arena: &Arena, out: &Tensor) -> Result<(), GpuError> {
    assert_eq!(out.dtype, DType::F32);
    assert_eq!(out.numel(), 2);
    let o = arena.slice::<f32>(out);
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (crate::kernels::ROW_BLOCK, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: one block of ROW_BLOCK threads, and `out` has 2 elements.
    unsafe { gpu.kernels()?.block_sum_twice_f32(gpu.stream(), cfg, o.as_mut_ptr()) }?;
    Ok(())
}
