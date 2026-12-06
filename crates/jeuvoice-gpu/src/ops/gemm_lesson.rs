//! The lesson GEMM kernels: row-major `C = A·B`, f16 in and out, f32 accumulate.
//! The product code uses cuBLAS (`blas::gemm_f16`). Lesson 4 compares these kernels with it.

use cuda_core::LaunchConfig;
use half::f16;

use super::grid_elems;
use crate::kernels::{GEMM_RT_TILE, GEMM_TILE, TC_BM, TC_BN, TC_THREADS};
use crate::{Arena, DType, Gpu, GpuError, Tensor};

/// Which kernel computes the product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemmKind {
    /// One thread per output element (the lesson's first version).
    Naive,
    /// Shared-memory tiles, one output element per thread.
    Tiled,
    /// A 64 x 64 shared tile and a 4 x 4 output block in registers per thread.
    RegTile,
    /// Tensor cores: `mma.sync.m16n8k8` with `ldmatrix`, 4 warps per 64 x 64 tile.
    TensorCore,
    /// `TensorCore` with 16-byte loads in the tile copy.
    TensorCoreVec,
    /// `TensorCoreVec` with a register prefetch of the next k tile.
    TensorCorePrefetch,
}

/// `c = a · b` with the chosen kernel. `a` is `[m, k]`, `b` is `[k, n]`, `c` is `[m, n]`,
/// all `F16`. Shapes come from the tensors.
pub fn gemm_lesson(gpu: &Gpu, arena: &Arena, kind: GemmKind, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), GpuError> {
    for t in [a, b, c] {
        assert_eq!(t.dtype(), DType::F16, "gemm_lesson takes F16 tensors");
    }
    assert_eq!(a.shape().len(), 2, "gemm_lesson: a must be [m, k]");
    assert_eq!(b.shape().len(), 2, "gemm_lesson: b must be [k, n]");
    assert_eq!(c.shape().len(), 2, "gemm_lesson: c must be [m, n]");
    let (m, k) = (a.shape()[0], a.shape()[1]);
    let n = b.shape()[1];
    assert_eq!(b.shape()[0], k, "gemm_lesson: a is [m, k] but b is not [k, n]");
    assert_eq!(c.shape(), &[m, n], "gemm_lesson: c must be [m, n]");
    assert_ne!(c.offset(), a.offset(), "gemm_lesson: c must not be a");
    assert_ne!(c.offset(), b.offset(), "gemm_lesson: c must not be b");
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (asl, bsl, csl) = (arena.slice::<f16>(a), arena.slice::<f16>(b), arena.slice::<f16>(c));
    let cfg = match kind {
        // One thread per output, 16 x 16 threads per block.
        GemmKind::Naive => LaunchConfig {
            grid_dim: (grid_elems(n.div_ceil(16)), grid_elems(m.div_ceil(16)), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        },
        // One output per thread, a GEMM_TILE x GEMM_TILE tile through shared memory.
        GemmKind::Tiled => LaunchConfig {
            grid_dim: (grid_elems(n.div_ceil(GEMM_TILE)), grid_elems(m.div_ceil(GEMM_TILE)), 1),
            block_dim: (GEMM_TILE as u32, GEMM_TILE as u32, 1),
            shared_mem_bytes: 0,
        },
        // 16 x 16 threads, each with a 4 x 4 block of the 64 x 64 tile.
        GemmKind::RegTile => LaunchConfig {
            grid_dim: (grid_elems(n.div_ceil(GEMM_RT_TILE)), grid_elems(m.div_ceil(GEMM_RT_TILE)), 1),
            block_dim: (16, 16, 1),
            shared_mem_bytes: 0,
        },
        // 4 warps per TC_BM x TC_BN tile.
        GemmKind::TensorCore | GemmKind::TensorCoreVec | GemmKind::TensorCorePrefetch => LaunchConfig {
            grid_dim: (grid_elems(n.div_ceil(TC_BN)), grid_elems(m.div_ceil(TC_BM)), 1),
            block_dim: (TC_THREADS, 1, 1),
            shared_mem_bytes: 0,
        },
    };
    let k32 = grid_elems(k);
    let (m32, n32) = (grid_elems(m), grid_elems(n));
    let kk = gpu.kernels()?;
    // SAFETY (all arms): the shapes are checked above, the launch covers every output, and the
    // kernels mask reads and writes at the matrix edges.
    match kind {
        GemmKind::Naive => unsafe {
            kk.gemm_naive_f16(gpu.stream(), cfg, m32, n32, k32, asl.as_ptr().cast(), bsl.as_ptr().cast(), csl.as_mut_ptr().cast())
        }?,
        GemmKind::Tiled => unsafe {
            kk.gemm_tiled_f16(gpu.stream(), cfg, m32, n32, k32, asl.as_ptr().cast(), bsl.as_ptr().cast(), csl.as_mut_ptr().cast())
        }?,
        GemmKind::RegTile => unsafe {
            kk.gemm_regtile_f16(gpu.stream(), cfg, m32, n32, k32, asl.as_ptr().cast(), bsl.as_ptr().cast(), csl.as_mut_ptr().cast())
        }?,
        GemmKind::TensorCore => {
            unsafe { kk.gemm_tc_f16(gpu.stream(), cfg, m32, n32, k32, asl.as_ptr().cast(), bsl.as_ptr().cast(), csl.as_mut_ptr().cast()) }?
        }
        GemmKind::TensorCoreVec | GemmKind::TensorCorePrefetch => unsafe {
            let prefetch = u32::from(kind == GemmKind::TensorCorePrefetch);
            kk.gemm_tc2_f16(gpu.stream(), cfg, m32, n32, k32, asl.as_ptr().cast(), bsl.as_ptr().cast(), csl.as_mut_ptr().cast(), prefetch)
        }?,
    }
    Ok(())
}

/// The tensor-core fragment probe (lessons 4 and 5): `d [16, 8] = a [16, 8] · b [8, 8]` with
/// one `mma.sync.m16n8k8`. `a` and `b` are `F16`, `d` is `F32`, all row-major.
pub fn mma_probe(gpu: &Gpu, arena: &Arena, a: &Tensor, b: &Tensor, d: &Tensor) -> Result<(), GpuError> {
    assert!(a.dtype() == DType::F16 && b.dtype() == DType::F16 && d.dtype() == DType::F32, "mma_probe: a, b are F16 and d is F32");
    assert!(a.shape() == [16, 8] && b.shape() == [8, 8] && d.shape() == [16, 8], "mma_probe: a [16, 8], b [8, 8], d [16, 8]");
    let (sa, sb, sd) = (arena.slice::<f16>(a), arena.slice::<f16>(b), arena.slice::<f32>(d));
    let cfg = LaunchConfig { grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 };
    // SAFETY: one block of 32 threads, and the shapes are checked above.
    unsafe { gpu.kernels()?.mma_probe_f16(gpu.stream(), cfg, sa.as_ptr().cast(), sb.as_ptr().cast(), sd.as_mut_ptr()) }?;
    Ok(())
}
