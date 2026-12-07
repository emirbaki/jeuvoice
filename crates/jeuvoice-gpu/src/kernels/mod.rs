//! All device kernels. `#[cuda_module]` makes cuda-oxide compile the module to PTX, put the
//! PTX into this crate, and make a host-side `device::load(&ctx)` with one typed launch
//! method for each `#[kernel]`.

use cuda_device::{DisjointSlice, SharedArray, cuda_module, device, float, kernel, thread, warp};

/// Threads per block of the row kernels (RMSNorm, LayerNorm). 256 threads = 8 warps of 32.
pub const ROW_BLOCK: u32 = 256;
/// The most columns one thread keeps in registers in the LayerNorm register kernel.
/// A row of up to `ROW_BLOCK * MAX_COLS_PER_THREAD` (2048) columns takes this path.
pub const MAX_COLS_PER_THREAD: usize = 8;
/// The same for the pair kernel: it covers `2 * ROW_BLOCK * MAX_PAIRS_PER_THREAD` (2048) columns.
pub const MAX_PAIRS_PER_THREAD: usize = 4;
/// The tile of the shared-memory GEMM (lesson 4): one output element per thread.
pub const GEMM_TILE: usize = 16;
/// The tile of the register-tile GEMM: each thread computes a 4x4 block of outputs.
pub const GEMM_RT_TILE: usize = 64;
/// The tensor-core GEMM: block tile rows and columns, the k step, and the threads.
pub const TC_BM: usize = 64;
pub const TC_BN: usize = 64;
pub const TC_BK: usize = 32;
pub const TC_THREADS: u32 = 128;
/// Shared row strides with 8 halfs of padding: 80 and 144 bytes, both multiples of 16
/// (ldmatrix rows), and the padding moves each row to other memory banks.
const TC_LDA: usize = TC_BK + 8;
const TC_LDB: usize = TC_BN + 8;
/// The shared row of the int8 weight tile: the codes keep their `[n, k]` order, so a row of the
/// tile is contiguous in `k` and the transpose happens in `ldmatrix.trans`.
const TC_LDW: usize = TC_BK + 8;
/// The head width of attention, and one row of the output: one thread per dimension.
/// Values for each block of `log10_max_f32`: 8 for each of the `ROW_BLOCK` threads.
pub const LOG_MAX_CHUNK: usize = ROW_BLOCK as usize * 8;
pub const FLASH_D: usize = 64;
/// The tensor-core flash attention: query rows per block (4 warps of 16) and keys per tile.
pub const FTC_ROWS: usize = 64;
pub const FTC_KEYS: usize = 64;
pub const FTC_THREADS: u32 = 128;
/// The shared row stride of the K and V tiles: 64 + 8 halfs (144 bytes, a multiple of 16).
const FTC_LD: usize = FLASH_D + 8;
/// The head width of the OmniVoice attention (Qwen3) and the shape of its tensor-core flash
/// kernel: 128 values per head, 64 query rows per block (4 warps of 16), 16 keys per tile.
pub const FT8_D: usize = 128;
pub const FT8_ROWS: usize = 64;
pub const FT8_KEYS: usize = 16;
pub const FT8_THREADS: u32 = 128;
/// 128 + 8 halfs is 272 bytes, a multiple of 16 (ldmatrix) and 68 words, so each row of the
/// tiles moves 4 memory banks and the eight rows of an `ldmatrix` hit eight different banks.
const FT8_LD: usize = FT8_D + 8;
/// The K/V tile copy of `flash_attn_tc128_f16` gives each thread whole 8-value chunks. The
/// `unroll!(NT in ...)` lists of that kernel follow `FT8_KEYS / 8`: change both together.
const _: () = assert!(FT8_KEYS * (FT8_D / 8) % FT8_THREADS as usize == 0);
/// The query rows one flash-attention block owns. The K and V tiles are loaded once for all
/// of them (lesson 5 shows the difference between 1 and 8).
pub const FLASH_BR: usize = 8;
/// The number of keys one flash-attention tile keeps in shared memory.
pub const FLASH_BK: usize = 64;
/// The shared-memory row stride of the K and V tiles. 66 f16 makes the 32 threads of a
/// warp read 32 different banks (`t * 33 mod 32 = t`), so the score loop has no conflicts.
pub const FLASH_LD: usize = FLASH_D + 2;
const ROW_WARPS: usize = (ROW_BLOCK / 32) as usize;
/// The most keys of one decoder attention row: the 1500 encoder positions of the
/// cross-attention, rounded up to a multiple of `ROW_BLOCK`. The scores of one row live in
/// shared memory (6 KB of f32).
pub const DEC_MAX_KEYS: usize = 1536;
/// Flash decoding: the keys of one chunk (one block), the query rows of one block, and the
/// f32 values of one partial result (64 sums, the maximum, the sum of the exponents).
pub const DEC_KC: usize = 64;
pub const DEC_RB: usize = 4;
pub const DEC_PART: usize = FLASH_D + 2;
/// The shared row stride of the K and V tiles: 66 f16, so the 32 threads of a warp that
/// read 32 key rows hit 32 different banks (as `FLASH_LD`).
const DEC_LD: usize = FLASH_D + 2;

/// Writes `$body` out once for each listed index, with `$i` a constant in each copy.
/// A register array indexed by a loop variable goes to local memory (as slow as global
/// memory) when the compiler does not unroll the loop. With constant indexes the arrays
/// stay in registers (lesson 5).
macro_rules! unroll {
    ($i:ident in [$($n:literal),*] $body:block) => {
        $( { #[allow(non_upper_case_globals)] const $i: usize = $n; $body } )*
    };
}

/// 16 bytes (8 f16 values) with 16-byte alignment. The width of a load comes from the
/// alignment of the element type: a plain `[u32; 4]` (4-byte aligned) compiles to four
/// 4-byte loads, this type to one 16-byte load (lesson 4).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct Q16(pub [u32; 4]);

#[cuda_module]
pub mod device {
    use super::*;

    /// `n / d` from a host-checked multiply-shift pair. A GPU has no integer division
    /// hardware, so this replaces a long `div`/`rem` sequence with a widening product.
    #[device]
    pub fn fast_div(n: u32, magic: u32, shift: u32) -> u32 {
        ((u64::from(n) * u64::from(magic)) >> shift) as u32
    }

    /// Test-only launch of `fast_div`. It writes `[q, r]` for each index.
    #[kernel]
    pub unsafe fn fast_div_test_kernel(out: *mut u32, n: usize, magic: u32, shift: u32, d: u32) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        let q = fast_div(i as u32, magic, shift);
        // SAFETY: `out` has two values per index, and this thread owns index `i`.
        unsafe {
            *out.add(2 * i) = q;
            *out.add(2 * i + 1) = i as u32 - q * d;
        }
    }

    /// Test-only probe of the approximate intrinsics. The inputs are fixed so the host needs
    /// no extra tensor. It writes `[rsqrt, rcp]` for each index.
    #[kernel]
    pub unsafe fn fast_math_probe_kernel(out: *mut f32, n: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        let v = match i {
            0 => 1.0f32,
            1 => 2.0,
            2 => 4.0,
            3 => 9.0,
            4 => 16.0,
            5 => 0.25,
            6 => 1e-4,
            _ => 1e4,
        };
        // SAFETY: `out` has two values per index, and this thread owns index `i`.
        unsafe {
            *out.add(2 * i) = float::rsqrt_approx_f32(v);
            *out.add(2 * i + 1) = float::rcp_approx_ftz_f32(v);
        }
    }

    /// `out[i] = a[i] + b[i]`. One thread for each element. A toolchain smoke test.
    #[kernel]
    pub fn add_f32(a: &[f32], b: &[f32], mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        // `get_mut` gives `None` for the extra threads of the last block.
        if let Some(o) = out.get_mut(idx) {
            *o = a[i] + b[i];
        }
    }

    /// `out[i] = a[i] + b[i]` on raw device pointers: the form every arena kernel uses.
    ///
    /// # Safety
    /// All three pointers are valid for `n` elements, and `out` overlaps neither input.
    #[kernel]
    pub unsafe fn add_f32_ptr(a: *const f32, b: *const f32, out: *mut f32, n: usize) {
        // The type names the default 1-D index space, so `get_mut` takes `index_1d()`.
        let mut out: DisjointSlice<f32> = unsafe { DisjointSlice::from_raw_parts(out, n) };
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            // SAFETY: `get_mut` gave `Some`, so `i < n`.
            *o = unsafe { *a.add(i) + *b.add(i) };
        }
    }

    /// `out[i] = v` for `n` fp16 elements. `v` comes in as f32 and is rounded to fp16.
    ///
    /// # Safety
    /// `out` is valid for `n` elements.
    #[kernel]
    pub unsafe fn fill_f16(out: *mut f16, n: usize, v: f32) {
        let mut out: DisjointSlice<f16> = unsafe { DisjointSlice::from_raw_parts(out, n) };
        if let Some(o) = out.get_mut(thread::index_1d()) {
            *o = v as f16;
        }
    }

    // ---- RMSNorm: y = x / sqrt(mean(x^2) + eps) * w, one row of `d` values per token. ----
    // Lesson 0 (docs/cuda-lessons/00-gpu-temelleri.md) walks through these three kernels.

    /// The naive version: one thread does a whole row. There are few threads, and each
    /// thread reads addresses `d` floats away from its neighbor, so the reads are not coalesced.
    ///
    /// # Safety
    /// `x` and `y` are valid for `rows * d` elements, `w` for `d`, and `y` overlaps neither.
    #[kernel]
    pub unsafe fn rmsnorm_naive_f32(x: *const f32, w: *const f32, y: *mut f32, rows: usize, d: usize, eps: f32) {
        let row = thread::index_1d().get();
        if row >= rows {
            return;
        }
        let base = row * d;
        let mut sum = 0.0f32;
        let mut c = 0;
        while c < d {
            // SAFETY: base + c < rows * d.
            let v = unsafe { *x.add(base + c) };
            sum += v * v;
            c += 1;
        }
        let scale = 1.0 / (sum / d as f32 + eps).sqrt();
        let mut c = 0;
        while c < d {
            // SAFETY: as above, and only this thread writes this row.
            unsafe { *y.add(base + c) = *x.add(base + c) * scale * *w.add(c) };
            c += 1;
        }
    }

    /// The sum of `v` over all `ROW_BLOCK` threads of the block. Every thread gets the sum.
    /// Step 1: a warp adds its 32 values with 5 register shuffles (16, 8, 4, 2, 1 lanes apart).
    /// Step 2: lane 0 of each warp writes its sum to shared memory, and a barrier waits.
    /// Step 3: every thread adds the 8 warp sums (all threads read one address: a broadcast).
    /// The smallest of `v` over all `ROW_BLOCK` threads of the block. As `block_max`, but with
    /// `warp::reduce_min_f32`. The block must have exactly `ROW_BLOCK` threads.
    #[device]
    pub fn block_min(v: f32) -> f32 {
        static mut WARP_MIN: SharedArray<f32, ROW_WARPS> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let warp_min = warp::reduce_min_f32(v);
        if warp::lane_id() == 0 {
            // SAFETY: only lane 0 of warp k writes slot k, and tid / 32 < ROW_WARPS.
            unsafe { WARP_MIN[tid / 32] = warp_min };
        }
        thread::sync_threads();
        let mut smallest = f32::INFINITY;
        let mut i = 0;
        while i < ROW_WARPS {
            // SAFETY: the barrier above separates these reads from the writes.
            smallest = smallest.min(unsafe { WARP_MIN[i] });
            i += 1;
        }
        thread::sync_threads();
        smallest
    }

    /// Step 4: a second barrier, so a later `block_sum` call cannot overwrite the slots while a
    /// slow warp still reads them.
    ///
    /// The block must have exactly `ROW_BLOCK` threads: more threads would write past the slots.
    #[device]
    pub fn block_sum(v: f32) -> f32 {
        static mut WARP_SUMS: SharedArray<f32, ROW_WARPS> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let warp_sum = warp::reduce_sum_f32(v);
        if warp::lane_id() == 0 {
            // SAFETY: only lane 0 of warp k writes slot k, and tid / 32 < ROW_WARPS.
            unsafe { WARP_SUMS[tid / 32] = warp_sum };
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut i = 0;
        while i < ROW_WARPS {
            // SAFETY: the barrier above separates these reads from the writes.
            total += unsafe { WARP_SUMS[i] };
            i += 1;
        }
        thread::sync_threads();
        total
    }

    /// The largest of `v` over all `ROW_BLOCK` threads of the block. Every thread gets it.
    /// As `block_sum`, but with `warp::reduce_max_f32` and its own shared slots.
    ///
    /// The block must have exactly `ROW_BLOCK` threads.
    #[device]
    pub fn block_max(v: f32) -> f32 {
        static mut WARP_MAX: SharedArray<f32, ROW_WARPS> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let warp_max = warp::reduce_max_f32(v);
        if warp::lane_id() == 0 {
            // SAFETY: only lane 0 of warp k writes slot k, and tid / 32 < ROW_WARPS.
            unsafe { WARP_MAX[tid / 32] = warp_max };
        }
        thread::sync_threads();
        let mut best = f32::NEG_INFINITY;
        let mut i = 0;
        while i < ROW_WARPS {
            // SAFETY: the barrier above separates these reads from the writes.
            best = best.max(unsafe { WARP_MAX[i] });
            i += 1;
        }
        thread::sync_threads();
        best
    }

    /// Test only: two `block_sum` calls in one kernel. Thread t adds t, then 2t.
    ///
    /// # Safety
    /// One block of `ROW_BLOCK` threads. `out` is valid for 2 elements.
    #[kernel]
    pub unsafe fn block_sum_twice_f32(out: *mut f32) {
        let t = thread::threadIdx_x() as f32;
        let first = block_sum(t);
        let second = block_sum(2.0 * t);
        if thread::threadIdx_x() == 0 {
            // SAFETY: only thread 0 writes, and `out` has 2 elements.
            unsafe {
                *out = first;
                *out.add(1) = second;
            }
        }
    }

    /// One block of `ROW_BLOCK` threads per row. Thread `t` reads columns t, t+256, t+512...,
    /// so the 32 threads of a warp read 32 neighbor floats at once (coalesced).
    ///
    /// # Safety
    /// As `rmsnorm_naive_f32`. The grid has one block per row and `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn rmsnorm_f32(x: *const f32, w: *const f32, y: *mut f32, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: c < d, and the grid has one block per row.
            let v = unsafe { *x.add(base + c) };
            sum += v * v;
            c += ROW_BLOCK as usize;
        }
        let scale = 1.0 / (block_sum(sum) / d as f32 + eps).sqrt();
        let mut c = tid;
        while c < d {
            // SAFETY: each (row, c) belongs to exactly one thread, so the writes do not overlap.
            unsafe { *y.add(base + c) = *x.add(base + c) * scale * *w.add(c) };
            c += ROW_BLOCK as usize;
        }
    }

    /// `rmsnorm_f32` for fp16 data: loads fp16, does all math in f32, stores fp16.
    /// It moves half the bytes, so this memory-bound kernel takes about half the time.
    ///
    /// # Safety
    /// As `rmsnorm_f32`.
    #[kernel]
    pub unsafe fn rmsnorm_f16(x: *const f16, w: *const f16, y: *mut f16, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: as in `rmsnorm_f32`.
            let v = unsafe { *x.add(base + c) } as f32;
            sum += v * v;
            c += ROW_BLOCK as usize;
        }
        let scale = 1.0 / (block_sum(sum) / d as f32 + eps).sqrt();
        let mut c = tid;
        while c < d {
            // SAFETY: as in `rmsnorm_f32`.
            unsafe {
                let v = *x.add(base + c) as f32 * scale * *w.add(c) as f32;
                *y.add(base + c) = v as f16;
            }
            c += ROW_BLOCK as usize;
        }
    }

    // ---- The W8A8 path: per-row int8 activations and the dequantize epilogue ----

    /// Per-row symmetric int8 quantization of an f16 activation matrix.
    ///
    /// `x` is `F16 [rows, d]`. `divisor` may be null, else `F32 [d]`: every value is divided by
    /// `divisor[c]` first, which is the SmoothQuant `s` of the linear. The row's scale is
    /// `max/127`, stored as f16, and the codes are rounded against that stored scale, so
    /// `q * scale` is the value the int8 GEMM reads.
    ///
    /// # Safety
    /// `x` is valid for `rows * d`, `y` for `rows * d` i8, `a_scale` for `rows`; `divisor`, when
    /// not null, is valid for `d`. `y` and `x` do not overlap.
    #[kernel]
    pub unsafe fn quantize_rows_i8(x: *const f16, divisor: *const f32, y: *mut i8, a_scale: *mut f16, rows: u32, d: u32) {
        let (rows, d) = (rows as usize, d as usize);
        let r = thread::blockIdx_x() as usize;
        if r >= rows || d == 0 {
            return;
        }
        let base = r * d;
        let tid = thread::threadIdx_x() as usize;
        let mut max = 0.0f32;
        let mut c = tid;
        while c < d {
            let v = unsafe { *x.add(base + c) } as f32;
            let v = if divisor.is_null() { v } else { v / unsafe { *divisor.add(c) } };
            if v.abs() > max {
                max = v.abs();
            }
            c += ROW_BLOCK as usize;
        }
        let max = block_max(max);
        let scale = (if max > 0.0 { max / 127.0 } else { 1.0 }) as f16;
        if tid == 0 {
            // SAFETY: one writer for the row's scale.
            unsafe { *a_scale.add(r) = scale };
        }
        let inverse = if max > 0.0 { 127.0 / max } else { 0.0 };
        let mut c = tid;
        while c < d {
            let v = unsafe { *x.add(base + c) } as f32;
            let v = if divisor.is_null() { v } else { v / unsafe { *divisor.add(c) } };
            let q = (v * inverse).round().clamp(-127.0, 127.0) as i32;
            // SAFETY: c < d, inside the row.
            unsafe { *y.add(base + c) = q as i8 };
            c += ROW_BLOCK as usize;
        }
    }

    /// The epilogue of the W8A8 GEMM: `y = alpha * (acc * a_scale[r] * w_scale[c]) + beta * y`.
    ///
    /// The int8 tensor cores give an i32 product; the two scales of the int8 operands meet here,
    /// once per output, so neither quantizer has to know the other. The product stays f32 until
    /// the single rounding into the output.
    ///
    /// # Safety
    /// `acc` is valid for `rows * n` i32, `a_scale` for `rows`, `w_scale` for `n`, `y` for
    /// `rows * n` f16, and `y` overlaps neither scale.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_i32_f16(
        acc: *const i32,
        a_scale: *const f16,
        w_scale: *const f16,
        y: *mut f16,
        rows: u32,
        n: u32,
        alpha: f32,
        beta: f32,
    ) {
        let i = thread::index_1d().get();
        let (rows, n) = (rows as usize, n as usize);
        if i >= rows * n || n == 0 {
            return;
        }
        let (r, c) = (i / n, i % n);
        // SAFETY: r < rows and c < n, so both scales and the accumulator are inside their buffers.
        let v = unsafe { *acc.add(i) } as f32 * unsafe { *a_scale.add(r) } as f32 * unsafe { *w_scale.add(c) } as f32 * alpha;
        let mut old = 0.0f32;
        if beta != 0.0 {
            // SAFETY: i < rows * n.
            old = unsafe { *y.add(i) } as f32;
        }
        // SAFETY: i < rows * n.
        unsafe { *y.add(i) = (v + beta * old) as f16 };
    }

    /// [`dequant_i32_f16`] into an f32 output, for a projection accumulated into the residual
    /// stream.
    ///
    /// # Safety
    /// As `dequant_i32_f16`, with `y` valid for `rows * n` f32.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dequant_i32_f32(
        acc: *const i32,
        a_scale: *const f16,
        w_scale: *const f16,
        y: *mut f32,
        rows: u32,
        n: u32,
        alpha: f32,
        beta: f32,
    ) {
        let i = thread::index_1d().get();
        let (rows, n) = (rows as usize, n as usize);
        if i >= rows * n || n == 0 {
            return;
        }
        let (r, c) = (i / n, i % n);
        // SAFETY: as in `dequant_i32_f16`.
        let v = unsafe { *acc.add(i) } as f32 * unsafe { *a_scale.add(r) } as f32 * unsafe { *w_scale.add(c) } as f32 * alpha;
        let mut old = 0.0f32;
        if beta != 0.0 {
            // SAFETY: i < rows * n.
            old = unsafe { *y.add(i) };
        }
        // SAFETY: i < rows * n.
        unsafe { *y.add(i) = v + beta * old };
    }

    // ---- Element-wise kernels (lesson 1: docs/cuda-lessons/01-eleman-eleman.md) ----

    /// Exact GELU: `0.5 v (1 + erf(v / sqrt 2))`, as `torch.nn.GELU()` in Whisper.
    #[device]
    pub fn gelu(v: f32) -> f32 {
        0.5 * v * (1.0 + libm::erff(v * core::f32::consts::FRAC_1_SQRT_2))
    }

    /// In place `x[i] = act(x[i] + bias[i % d])` with one element per thread.
    /// `act` is GELU when `use_gelu != 0`, else nothing.
    ///
    /// # Safety
    /// `x` is valid for `n` elements and `bias` for `d`. `d > 0`.
    #[kernel]
    pub unsafe fn bias_act_f16(x: *mut f16, bias: *const f16, n: usize, d: usize, use_gelu: u32) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        // SAFETY: i < n, and i % d < d.
        unsafe {
            let v = *x.add(i) as f32 + *bias.add(i % d) as f32;
            *x.add(i) = (if use_gelu != 0 { gelu(v) } else { v }) as f16;
        }
    }

    /// As `bias_act_f16`, but each thread does two neighbor elements as one `[f16; 2]`.
    /// This compiles to two 2-byte loads, and the L1 cache merges them with the neighbor
    /// threads' loads. It is the fastest form here (lesson 1). `n2` and `d2` count pairs.
    ///
    /// # Safety
    /// `x` is valid for `n2` pairs and `bias` for `d2` pairs, both 4-byte aligned. `d2 > 0`.
    #[kernel]
    pub unsafe fn bias_act_f16x2(x: *mut [f16; 2], bias: *const [f16; 2], n2: usize, d2: usize, use_gelu: u32) {
        let i = thread::index_1d().get();
        if i >= n2 {
            return;
        }
        // SAFETY: i < n2, and i % d2 < d2.
        unsafe {
            let p = *x.add(i);
            let b = *bias.add(i % d2);
            let mut v0 = p[0] as f32 + b[0] as f32;
            let mut v1 = p[1] as f32 + b[1] as f32;
            if use_gelu != 0 {
                v0 = gelu(v0);
                v1 = gelu(v1);
            }
            *x.add(i) = [v0 as f16, v1 as f16];
        }
    }

    /// Lesson variant of `bias_act_f16x2`: the pair is read as one `u32` and split into two
    /// `f16` values, so the load is one 4-byte `ld.global.b32`. Measured slower than the
    /// `[f16; 2]` form (lesson 1 explains why). `n2` and `d2` count pairs.
    ///
    /// # Safety
    /// `x` is valid for `n2` pairs and `bias` for `d2` pairs, both 4-byte aligned. `d2 > 0`.
    #[kernel]
    pub unsafe fn bias_act_f16x2_b32(x: *mut u32, bias: *const u32, n2: usize, d2: usize, use_gelu: u32) {
        let i = thread::index_1d().get();
        if i >= n2 {
            return;
        }
        // SAFETY: i < n2, and i % d2 < d2.
        unsafe {
            let (p0, p1) = unpack_f16x2(*x.add(i));
            let (b0, b1) = unpack_f16x2(*bias.add(i % d2));
            let mut v0 = p0 + b0;
            let mut v1 = p1 + b1;
            if use_gelu != 0 {
                v0 = gelu(v0);
                v1 = gelu(v1);
            }
            *x.add(i) = pack_f16x2(v0, v1);
        }
    }

    /// Two fp16 values in one `u32` (the low 16 bits are the first value) as two f32.
    #[device]
    pub fn unpack_f16x2(w: u32) -> (f32, f32) {
        (f16::from_bits(w as u16) as f32, f16::from_bits((w >> 16) as u16) as f32)
    }

    /// Two f32 values rounded to fp16 and packed into one `u32` (the first in the low bits).
    #[device]
    pub fn pack_f16x2(a: f32, b: f32) -> u32 {
        (a as f16).to_bits() as u32 | (((b as f16).to_bits() as u32) << 16)
    }

    /// In place `acc[i] += x[i]`, one element per thread.
    ///
    /// # Safety
    /// Both are valid for `n` elements and do not overlap.
    #[kernel]
    pub unsafe fn add_f16(acc: *mut f16, x: *const f16, n: usize) {
        let i = thread::index_1d().get();
        if i < n {
            // SAFETY: i < n.
            unsafe { *acc.add(i) = (*acc.add(i) as f32 + *x.add(i) as f32) as f16 };
        }
    }

    /// In place `acc[i] += x[i]`, two elements per thread with 4-byte loads.
    ///
    /// # Safety
    /// Both are valid for `n2` pairs, 4-byte aligned, and do not overlap.
    #[kernel]
    pub unsafe fn add_f16x2(acc: *mut u32, x: *const u32, n2: usize) {
        let i = thread::index_1d().get();
        if i < n2 {
            // SAFETY: i < n2.
            unsafe {
                let (a0, a1) = unpack_f16x2(*acc.add(i));
                let (b0, b1) = unpack_f16x2(*x.add(i));
                *acc.add(i) = pack_f16x2(a0 + b0, a1 + b1);
            }
        }
    }

    // ---- Token embedding (lesson 8: docs/cuda-lessons/08-decoder.md) ----
    // out[i][c] = tok[ids[i]][c] + pos[i][c]. A gather: each row reads a different row of
    // the embedding table, chosen by the token id.

    /// One element per thread: `out[i][c] = tok[ids[i]][c] + pos[i][c]` for `n` rows of
    /// `d` values. `pos` starts at the first position of the rows.
    ///
    /// # Safety
    /// `ids` is valid for `n` values, each one a row of `tok`. `tok` rows, `pos` and `out`
    /// are valid for `d` values per row. `out` does not overlap the inputs.
    #[kernel]
    pub unsafe fn embed_f16(ids: *const i32, tok: *const f16, pos: *const f32, out: *mut f16, n: usize, d: usize) {
        let i = thread::index_1d().get();
        if i >= n * d {
            return;
        }
        let (row, c) = (i / d, i % d);
        // SAFETY: row < n, c < d, and ids[row] is a row of tok (the host checked it).
        unsafe {
            let id = *ids.add(row) as usize;
            let v = *tok.add(id * d + c) as f32 + *pos.add(i);
            *out.add(i) = v as f16;
        }
    }

    /// As `embed_f16`, with two neighbor values per thread: one `[f16; 2]` of `tok`, one
    /// `[f32; 2]` of `pos` and one `[f16; 2]` of `out`. `d2` counts pairs.
    ///
    /// # Safety
    /// As `embed_f16` with `d = 2 * d2`. `tok` and `out` are 4-byte aligned, `pos` 8-byte.
    #[kernel]
    pub unsafe fn embed_f16x2(ids: *const i32, tok: *const [f16; 2], pos: *const [f32; 2], out: *mut [f16; 2], n: usize, d2: usize) {
        let i = thread::index_1d().get();
        if i >= n * d2 {
            return;
        }
        let (row, c) = (i / d2, i % d2);
        // SAFETY: row < n, c < d2, and ids[row] is a row of tok (the host checked it).
        unsafe {
            let id = *ids.add(row) as usize;
            let t = *tok.add(id * d2 + c);
            let p = *pos.add(i);
            *out.add(i) = [(t[0] as f32 + p[0]) as f16, (t[1] as f32 + p[1]) as f16];
        }
    }

    /// One row with the id as a launch argument: `out[c] = tok[id][c] + pos[c]`. A decoder
    /// step has one token, so it needs no ids upload (and no wait for that copy).
    ///
    /// # Safety
    /// `tok` is valid for row `id` of `d2` pairs, `pos` and `out` for `d2` pairs. `tok`
    /// and `out` are 4-byte aligned, `pos` 8-byte. `out` does not overlap the inputs.
    #[kernel]
    pub unsafe fn embed_one_f16x2(id: u32, tok: *const [f16; 2], pos: *const [f32; 2], out: *mut [f16; 2], d2: usize) {
        let c = thread::index_1d().get();
        if c >= d2 {
            return;
        }
        // SAFETY: c < d2, and row `id` of tok exists (the host checked it).
        unsafe {
            let t = *tok.add(id as usize * d2 + c);
            let p = *pos.add(c);
            *out.add(c) = [(t[0] as f32 + p[0]) as f16, (t[1] as f32 + p[1]) as f16];
        }
    }

    /// `embed_one_f16x2` with an f32 output: the f32 residual stream of the decoder.
    ///
    /// # Safety
    /// `tok` has the row `id` (the host checked it), `pos` and `out` have `d2` pairs.
    #[kernel]
    pub unsafe fn embed_one_f32(id: u32, tok: *const f16, pos: *const f32, out: *mut f32, d: usize) {
        let c = thread::index_1d().get() as usize;
        if c >= d {
            return;
        }
        // SAFETY: c < d, and row `id` of tok exists (the host checked it).
        unsafe { *out.add(c) = *tok.add(id as usize * d + c) as f32 + *pos.add(c) };
    }

    /// `embed_f16` with an f32 output.
    ///
    /// # Safety
    /// As `embed_f16`, with `out` f32.
    #[kernel]
    pub unsafe fn embed_f32(ids: *const i32, tok: *const f16, pos: *const f32, out: *mut f32, n: usize, d: usize) {
        let i = thread::index_1d().get();
        if i >= n * d {
            return;
        }
        let (row, c) = (i / d, i % d);
        // SAFETY: row < n, c < d, and ids[row] is a row of tok (the host checked it).
        unsafe {
            let id = *ids.add(row) as usize;
            *out.add(i) = *tok.add(id * d + c) as f32 + *pos.add(i);
        }
    }

    /// `acc[i] += x[i]` with an f32 accumulator and an f16 addend: the residual add of the
    /// f32 residual stream.
    ///
    /// # Safety
    /// `acc` is valid for `n` f32 values and `x` for `n` f16 values. They do not overlap.
    #[kernel]
    pub unsafe fn add_f16_into_f32(acc: *mut f32, x: *const f16, n: usize) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        // SAFETY: i < n, and the two tensors are different arena tensors.
        unsafe { *acc.add(i) += *x.add(i) as f32 };
    }

    /// `dst[i] = src[i]` with an f32 destination and an f16 source: the first rows of the f32
    /// residual stream, written by a kernel that produces f16 (the encoder convolutions).
    ///
    /// # Safety
    /// `dst` is valid for `n` f32 values and `src` for `n` f16 values. They do not overlap.
    #[kernel]
    pub unsafe fn f16_to_f32(dst: *mut f32, src: *const f16, n: usize) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        // SAFETY: i < n, and the two tensors are different arena tensors.
        unsafe { *dst.add(i) = *src.add(i) as f32 };
    }

    /// `acc[i] += x[i]` with both f32: the positional embedding of the encoder, which the
    /// model also keeps in f32.
    ///
    /// # Safety
    /// Both tensors are valid for `n` f32 values and do not overlap.
    #[kernel]
    pub unsafe fn add_f32_into_f32(acc: *mut f32, x: *const f32, n: usize) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        // SAFETY: i < n, and the two tensors are different arena tensors.
        unsafe { *acc.add(i) += *x.add(i) };
    }

    // ---- Decoder attention (lesson 8, part B: docs/cuda-lessons/08-decoder.md) ----    // out[r] = softmax(scale * q[r] k^T) v for each head, with q, k, v and out in the
    // [rows, ld] layout of the GEMM outputs and the KV cache. Head h is columns 64h..64h+64.

    /// The naive decoder attention: one block of `ROW_BLOCK` threads per (query row,
    /// head). The block keeps the 64 query values and the scores of its row in shared
    /// memory, computes the softmax in f32, and then `P * V`.
    ///
    /// With `causal != 0`, row `r` sees the keys `0 .. nk - nq + r + 1` (the KV cache holds
    /// `nk - nq` older rows). When bit `h` of `probs_mask` is set, the softmax of head `h`
    /// goes to slot `probs_slot0 + (the set bits below h)` of `probs` (`[slots, nq, nk]`,
    /// 0.0 for a masked key).
    ///
    /// # Safety
    /// Grid `(nq, heads)`, block `ROW_BLOCK`. `q` and `out` are valid for `nq` rows of `ld`,
    /// `k` and `v` for `nk` rows of `ld`, with `64 * heads <= ld`. `nk <= DEC_MAX_KEYS`, and
    /// `nq <= nk` when causal. `probs` is valid for the slots of `probs_mask`, or the mask
    /// is 0. `out` and `probs` do not overlap the inputs.
    #[kernel]
    pub unsafe fn attn_decode_f16(
        q: *const f16,
        k: *const f16,
        v: *const f16,
        out: *mut f16,
        probs: *mut f32,
        nq: usize,
        nk: usize,
        ld: usize,
        causal: u32,
        scale: f32,
        probs_mask: u32,
        probs_slot0: u32,
    ) {
        static mut SQ: SharedArray<f32, FLASH_D> = SharedArray::UNINIT;
        static mut SS: SharedArray<f32, DEC_MAX_KEYS> = SharedArray::UNINIT;
        static mut SO: SharedArray<f32, { ROW_BLOCK as usize }> = SharedArray::UNINIT;
        let t = thread::threadIdx_x() as usize;
        let r = thread::blockIdx_x() as usize;
        let h = thread::blockIdx_y() as usize;
        let block = ROW_BLOCK as usize;
        // The keys this row sees.
        let n = if causal != 0 { nk - nq + r + 1 } else { nk };
        let col = h * FLASH_D;
        if t < FLASH_D {
            // SAFETY: r < nq and col + t < 64 * heads <= ld.
            unsafe { SQ[t] = *q.add(r * ld + col + t) as f32 };
        }
        thread::sync_threads();

        // Scores: thread t takes the keys t, t + 256, ... and reads each key row whole.
        let mut m = f32::NEG_INFINITY;
        let mut j = t;
        while j < n {
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut dd = 0;
            while dd < FLASH_D {
                // SAFETY: j < n <= nk rows of k, and col + dd + 3 < 64 * heads <= ld. SQ has
                // 64 values.
                unsafe {
                    let kr = k.add(j * ld + col + dd);
                    d0 += SQ[dd] * (*kr as f32);
                    d1 += SQ[dd + 1] * (*kr.add(1) as f32);
                    d2 += SQ[dd + 2] * (*kr.add(2) as f32);
                    d3 += SQ[dd + 3] * (*kr.add(3) as f32);
                }
                dd += 4;
            }
            let s = (d0 + d1 + d2 + d3) * scale;
            // SAFETY: j < n <= nk <= DEC_MAX_KEYS, and only this thread writes slot j.
            unsafe { SS[j] = s };
            m = m.max(s);
            j += block;
        }
        let m = block_max(m);

        let mut sum = 0.0f32;
        let mut j = t;
        while j < n {
            // SAFETY: j < n, and this thread wrote slot j above.
            unsafe {
                let e = libm::expf(SS[j] - m);
                SS[j] = e;
                sum += e;
            }
            j += block;
        }
        // block_sum has a barrier, so after it every thread sees all the exponents.
        let inv = 1.0 / block_sum(sum);

        if probs_mask & (1u32 << h) != 0 {
            let slot = probs_slot0 as usize + (probs_mask & ((1u32 << h) - 1)).count_ones() as usize;
            let base = (slot * nq + r) * nk;
            let mut j = t;
            while j < nk {
                // SAFETY: the slot is one of probs_mask, r < nq and j < nk. SS[j] is read only
                // for j < n.
                unsafe { *probs.add(base + j) = if j < n { SS[j] * inv } else { 0.0 } };
                j += block;
            }
        }

        // P * V: thread t adds the keys grp, grp + 4, ... for dimension t % 64.
        let dim = t % FLASH_D;
        let grp = t / FLASH_D;
        let mut acc = 0.0f32;
        let mut j = grp;
        while j < n {
            // SAFETY: j < n <= nk rows of v, col + dim < ld, and SS[j] is set.
            unsafe { acc += SS[j] * (*v.add(j * ld + col + dim) as f32) };
            j += block / FLASH_D;
        }
        // SAFETY: t < ROW_BLOCK, and only this thread writes slot t.
        unsafe { SO[t] = acc };
        thread::sync_threads();
        if t < FLASH_D {
            // SAFETY: the barrier separates the writes of SO from these reads. r < nq and
            // col + t < ld.
            unsafe {
                let o = (SO[t] + SO[t + FLASH_D] + SO[t + 2 * FLASH_D] + SO[t + 3 * FLASH_D]) * inv;
                *out.add(r * ld + col + t) = o as f16;
            }
        }
    }

    /// Flash decoding, part 1: one block of `ROW_BLOCK` threads per (chunk of `DEC_KC` keys,
    /// head, group of `DEC_RB` query rows). The block loads the K and V tiles of its chunk
    /// once, with coalesced reads, and scores them for its rows from shared memory. Thread
    /// `t` is query row `t / 64` and key (later dimension) `t % 64`. For each row it writes
    /// a partial result to `part`: the 64 sums of `exp(s - m) v`, the chunk maximum `m` and
    /// the sum `l` of the exponents. For a head of `probs_mask` it writes the raw scores
    /// (or -inf for a masked key) to `probs`. `attn_decode_merge_f16` combines the chunks.
    ///
    /// # Safety
    /// Grid `(n_chunks, heads, ceil(nq / DEC_RB))` with `n_chunks = ceil(nk / DEC_KC)`,
    /// block `ROW_BLOCK`. `q` has `nq` rows of `ld`, `k` and `v` have `nk` rows of `ld`, with
    /// `64 * heads <= ld`, and `nq <= nk` when causal. `part` is valid for
    /// `heads * nq * n_chunks * DEC_PART` values. `probs` is valid for the slots of
    /// `probs_mask`, or the mask is 0. No output overlaps an input.
    #[kernel]
    pub unsafe fn attn_decode_split_f16(
        q: *const f16,
        k: *const f16,
        v: *const f16,
        part: *mut f32,
        probs: *mut f32,
        nq: usize,
        nk: usize,
        ld: usize,
        causal: u32,
        scale: f32,
        probs_mask: u32,
        probs_slot0: u32,
        n_chunks: usize,
    ) {
        static mut SQ: SharedArray<f32, { DEC_RB * FLASH_D }> = SharedArray::UNINIT;
        static mut SK: SharedArray<f16, { DEC_KC * DEC_LD }> = SharedArray::UNINIT;
        static mut SV: SharedArray<f16, { DEC_KC * DEC_LD }> = SharedArray::UNINIT;
        static mut SP: SharedArray<f32, { DEC_RB * DEC_KC }> = SharedArray::UNINIT;
        static mut SM: SharedArray<f32, { 2 * DEC_RB }> = SharedArray::UNINIT;
        static mut SL: SharedArray<f32, { 2 * DEC_RB }> = SharedArray::UNINIT;
        let t = thread::threadIdx_x() as usize;
        let c = thread::blockIdx_x() as usize;
        let h = thread::blockIdx_y() as usize;
        let r0 = thread::blockIdx_z() as usize * DEC_RB;
        let block = ROW_BLOCK as usize;
        let col = h * FLASH_D;
        let j0 = c * DEC_KC;
        let nkc = if nk - j0 < DEC_KC { nk - j0 } else { DEC_KC };

        // The K and V tiles: consecutive threads read consecutive values of one key row.
        let mut i = t;
        while i < DEC_KC * FLASH_D {
            let (jj, dd) = (i / FLASH_D, i % FLASH_D);
            if jj < nkc {
                // SAFETY: j0 + jj < nk rows, col + dd < ld, and jj * DEC_LD + dd is inside
                // the tiles.
                unsafe {
                    SK[jj * DEC_LD + dd] = *k.add((j0 + jj) * ld + col + dd);
                    SV[jj * DEC_LD + dd] = *v.add((j0 + jj) * ld + col + dd);
                }
            }
            i += block;
        }
        // The query rows of this block. A row past nq keeps 0.0.
        let mut i = t;
        while i < DEC_RB * FLASH_D {
            let (rr, dd) = (i / FLASH_D, i % FLASH_D);
            // SAFETY: the guard keeps the read inside q. i < DEC_RB * 64.
            unsafe { SQ[i] = if r0 + rr < nq { *q.add((r0 + rr) * ld + col + dd) as f32 } else { 0.0 } };
            i += block;
        }
        thread::sync_threads();

        let rr = t / FLASH_D;
        let key = t % FLASH_D;
        let r = r0 + rr;
        let j = j0 + key;
        let limit = if causal != 0 { nk - nq + r + 1 } else { nk };
        let mut s = f32::NEG_INFINITY;
        if r < nq && key < nkc && j < limit {
            let mut d0 = 0.0f32;
            let mut d1 = 0.0f32;
            let mut d2 = 0.0f32;
            let mut d3 = 0.0f32;
            let mut dd = 0;
            while dd < FLASH_D {
                // SAFETY: rr < DEC_RB, key < DEC_KC and dd + 3 < 64: inside SQ and SK.
                unsafe {
                    d0 += SQ[rr * FLASH_D + dd] * (SK[key * DEC_LD + dd] as f32);
                    d1 += SQ[rr * FLASH_D + dd + 1] * (SK[key * DEC_LD + dd + 1] as f32);
                    d2 += SQ[rr * FLASH_D + dd + 2] * (SK[key * DEC_LD + dd + 2] as f32);
                    d3 += SQ[rr * FLASH_D + dd + 3] * (SK[key * DEC_LD + dd + 3] as f32);
                }
                dd += 4;
            }
            s = (d0 + d1 + d2 + d3) * scale;
        }
        if probs_mask & (1u32 << h) != 0 && r < nq && key < nkc {
            let slot = probs_slot0 as usize + (probs_mask & ((1u32 << h) - 1)).count_ones() as usize;
            // SAFETY: the slot is one of probs_mask, r < nq and j < nk.
            unsafe { *probs.add((slot * nq + r) * nk + j) = s };
        }

        // The 64 threads of one row are two warps: a warp maximum, then the two together.
        let w = t / 32;
        let wm = warp::reduce_max_f32(s);
        if warp::lane_id() == 0 {
            // SAFETY: w < 2 * DEC_RB, and only lane 0 of warp w writes slot w.
            unsafe { SM[w] = wm };
        }
        thread::sync_threads();
        // SAFETY: the barrier separates the writes of SM from these reads.
        let m = unsafe { SM[2 * rr].max(SM[2 * rr + 1]) };
        // A masked key (s = -inf) gives 0, also when the whole chunk is masked (m = -inf).
        let e = if s == f32::NEG_INFINITY { 0.0 } else { libm::expf(s - m) };
        // SAFETY: rr < DEC_RB and key < DEC_KC, and only this thread writes the slot.
        unsafe { SP[rr * DEC_KC + key] = e };
        let ws = warp::reduce_sum_f32(e);
        if warp::lane_id() == 0 {
            // SAFETY: as for SM.
            unsafe { SL[w] = ws };
        }
        thread::sync_threads();
        // SAFETY: the barrier separates the writes of SL and SP from the reads below.
        let l = unsafe { SL[2 * rr] + SL[2 * rr + 1] };

        if r < nq {
            let dim = key;
            let mut acc = 0.0f32;
            let mut kk = 0;
            while kk < nkc {
                // SAFETY: kk < nkc <= DEC_KC and dim < 64: inside SP and SV.
                unsafe { acc += SP[rr * DEC_KC + kk] * (SV[kk * DEC_LD + dim] as f32) };
                kk += 1;
            }
            let base = ((h * nq + r) * n_chunks + c) * DEC_PART;
            // SAFETY: h < heads, r < nq and c < n_chunks, so base + DEC_PART is inside part.
            unsafe {
                *part.add(base + dim) = acc;
                if dim == 0 {
                    *part.add(base + FLASH_D) = m;
                    *part.add(base + FLASH_D + 1) = l;
                }
            }
        }
    }

    /// Flash decoding, part 2: one block of `ROW_BLOCK` threads per (query row, head)
    /// combines the `n_chunks` partial results of `attn_decode_split_f16`:
    /// `M = max m_c`, `L = sum l_c exp(m_c - M)`, `out = sum acc_c exp(m_c - M) / L`. For a
    /// head of `probs_mask` it turns the raw scores in `probs` into `exp(s - M) / L`.
    ///
    /// # Safety
    /// Grid `(nq, heads)`, block `ROW_BLOCK`. `part` is the output of
    /// `attn_decode_split_f16` with the same sizes. `out` is valid for `nq` rows of `ld` with
    /// `64 * heads <= ld`. `probs` is as in part 1. No output overlaps an input.
    #[kernel]
    pub unsafe fn attn_decode_merge_f16(
        part: *const f32,
        out: *mut f16,
        probs: *mut f32,
        nq: usize,
        nk: usize,
        ld: usize,
        n_chunks: usize,
        probs_mask: u32,
        probs_slot0: u32,
    ) {
        let t = thread::threadIdx_x() as usize;
        let r = thread::blockIdx_x() as usize;
        let h = thread::blockIdx_y() as usize;
        let base = (h * nq + r) * n_chunks * DEC_PART;
        // Every thread reads the few chunk values (the same addresses: a broadcast).
        let mut mx = f32::NEG_INFINITY;
        let mut c = 0;
        while c < n_chunks {
            // SAFETY: c < n_chunks, inside the partials of this row and head.
            mx = mx.max(unsafe { *part.add(base + c * DEC_PART + FLASH_D) });
            c += 1;
        }
        // Chunk 0 always holds key 0, which every row sees, so mx is finite.
        let mut l = 0.0f32;
        let mut c = 0;
        while c < n_chunks {
            // SAFETY: as above. A chunk with m = -inf has l = 0 and scale 0.
            unsafe {
                let p = part.add(base + c * DEC_PART);
                l += *p.add(FLASH_D + 1) * libm::expf(*p.add(FLASH_D) - mx);
            }
            c += 1;
        }
        let inv = 1.0 / l;
        if t < FLASH_D {
            let mut acc = 0.0f32;
            let mut c = 0;
            while c < n_chunks {
                // SAFETY: t < 64, inside the partial of chunk c.
                unsafe {
                    let p = part.add(base + c * DEC_PART);
                    acc += *p.add(t) * libm::expf(*p.add(FLASH_D) - mx);
                }
                c += 1;
            }
            // SAFETY: r < nq and h * 64 + t < ld.
            unsafe { *out.add(r * ld + h * FLASH_D + t) = (acc * inv) as f16 };
        }
        if probs_mask & (1u32 << h) != 0 {
            let slot = probs_slot0 as usize + (probs_mask & ((1u32 << h) - 1)).count_ones() as usize;
            let row = (slot * nq + r) * nk;
            let mut j = t;
            while j < nk {
                // SAFETY: the slot is one of probs_mask, r < nq and j < nk.
                unsafe {
                    let p = probs.add(row + j);
                    let s = *p;
                    *p = if s == f32::NEG_INFINITY { 0.0 } else { libm::expf(s - mx) * inv };
                }
                j += ROW_BLOCK as usize;
            }
        }
    }

    // ---- LayerNorm (lesson 2: docs/cuda-lessons/02-layernorm.md) ----
    // y = (x - mean) / sqrt(var + eps) * gamma + beta, one block of ROW_BLOCK threads per row.
    // Two-pass: first the mean, then the variance of (x - mean). The one-pass form
    // E[x²] - E[x]² loses all digits when the mean is large next to the spread.

    /// # Safety
    /// `x` and `y` are valid for `rows * d`, `gamma` and `beta` for `d`. `y` overlaps none of
    /// them. The grid has one block per row and `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn layernorm_f32(x: *const f32, gamma: *const f32, beta: *const f32, y: *mut f32, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        // Pass 1: the mean.
        let mut s = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: c < d, one block per row.
            s += unsafe { *x.add(base + c) };
            c += step;
        }
        let mean = block_sum(s) / d as f32;
        // Pass 2: the variance around the mean. The row is still in the L1 cache.
        let mut s = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: as above.
            let v = unsafe { *x.add(base + c) } - mean;
            s += v * v;
            c += step;
        }
        let inv = 1.0 / (block_sum(s) / d as f32 + eps).sqrt();
        // Pass 3: write.
        let mut c = tid;
        while c < d {
            // SAFETY: each (row, c) belongs to one thread.
            unsafe { *y.add(base + c) = (*x.add(base + c) - mean) * inv * *gamma.add(c) + *beta.add(c) };
            c += step;
        }
    }

    /// `layernorm_f32` for fp16 data: loads fp16, all math in f32, stores fp16.
    ///
    /// # Safety
    /// As `layernorm_f32`.
    #[kernel]
    pub unsafe fn layernorm_f16(x: *const f16, gamma: *const f16, beta: *const f16, y: *mut f16, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        let mut s = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: as in `layernorm_f32`.
            s += unsafe { *x.add(base + c) } as f32;
            c += step;
        }
        let mean = block_sum(s) / d as f32;
        let mut s = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: as in `layernorm_f32`.
            let v = unsafe { *x.add(base + c) } as f32 - mean;
            s += v * v;
            c += step;
        }
        let inv = 1.0 / (block_sum(s) / d as f32 + eps).sqrt();
        let mut c = tid;
        while c < d {
            // SAFETY: as in `layernorm_f32`.
            unsafe {
                let v = (*x.add(base + c) as f32 - mean) * inv * *gamma.add(c) as f32 + *beta.add(c) as f32;
                *y.add(base + c) = v as f16;
            }
            c += step;
        }
    }

    /// LayerNorm with the row in registers: one read of `x`, then the mean and the variance
    /// of `x - mean` from the registers, then one write of `y`. The other kernel reads `x`
    /// in all three passes, and the L1 cache serves the last two.
    ///
    /// The two-pass form stays: the variance comes from `x - mean`, not from
    /// `E[x^2] - E[x]^2`. Only the storage of `x` changes.
    ///
    /// # Safety
    /// `x` and `y` are valid for `rows * d`, `gamma` and `beta` for `d`, `y` overlaps none of
    /// them, and `d <= ROW_BLOCK * MAX_COLS_PER_THREAD`. The grid has one block per row and
    /// `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn layernorm_regs_f32(x: *const f32, gamma: *const f32, beta: *const f32, y: *mut f32, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        // Load the row once. A slot past the row end stays 0.0 and is masked below.
        let mut v = [0.0f32; MAX_COLS_PER_THREAD];
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < d {
                // SAFETY: c < d, one block per row.
                v[j] = unsafe { *x.add(base + c) };
            }
            j += 1;
        }
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            s += v[j];
            j += 1;
        }
        let mean = block_sum(s) / d as f32;
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            if tid + j * step < d {
                let t = v[j] - mean;
                s += t * t;
            }
            j += 1;
        }
        let inv = 1.0 / (block_sum(s) / d as f32 + eps).sqrt();
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < d {
                // SAFETY: each (row, c) belongs to exactly one thread.
                unsafe { *y.add(base + c) = (v[j] - mean) * inv * *gamma.add(c) + *beta.add(c) };
            }
            j += 1;
        }
    }

    /// `layernorm_regs_f32` for fp16 data: loads fp16, all math in f32, stores fp16.
    ///
    /// # Safety
    /// As `layernorm_regs_f32`.
    #[kernel]
    pub unsafe fn layernorm_regs_f16(x: *const f16, gamma: *const f16, beta: *const f16, y: *mut f16, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        let mut v = [0.0f32; MAX_COLS_PER_THREAD];
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < d {
                // SAFETY: as in `layernorm_regs_f32`.
                v[j] = unsafe { *x.add(base + c) } as f32;
            }
            j += 1;
        }
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            s += v[j];
            j += 1;
        }
        let mean = block_sum(s) / d as f32;
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            if tid + j * step < d {
                let t = v[j] - mean;
                s += t * t;
            }
            j += 1;
        }
        let inv = 1.0 / (block_sum(s) / d as f32 + eps).sqrt();
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < d {
                // SAFETY: as in `layernorm_regs_f32`.
                unsafe {
                    let o = (v[j] - mean) * inv * *gamma.add(c) as f32 + *beta.add(c) as f32;
                    *y.add(base + c) = o as f16;
                }
            }
            j += 1;
        }
    }

    /// As `layernorm_regs_f16`, but each thread takes two neighbor columns as one `[f16; 2]`.
    /// Half the loads and the stores, and the row needs half the register slots.
    /// `d2` counts pairs, so the row length must be even.
    ///
    /// # Safety
    /// `x` and `y` are valid for `rows * d2` pairs, `gamma` and `beta` for `d2` pairs, all
    /// 4-byte aligned, `y` overlaps none of them, and `d2 <= ROW_BLOCK * MAX_PAIRS_PER_THREAD`.
    /// The grid has one block per row and `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn layernorm_regs_f16x2(
        x: *const [f16; 2],
        gamma: *const [f16; 2],
        beta: *const [f16; 2],
        y: *mut [f16; 2],
        d2: usize,
        eps: f32,
    ) {
        let base = thread::blockIdx_x() as usize * d2;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        // Four pairs per thread: 8 f32 registers, and a row of up to 2048 columns.
        let mut v = [0.0f32; 2 * MAX_PAIRS_PER_THREAD];
        let mut j = 0;
        while j < MAX_PAIRS_PER_THREAD {
            let c = tid + j * step;
            if c < d2 {
                // SAFETY: c < d2, one block per row, 4-byte aligned pairs.
                let p = unsafe { *x.add(base + c) };
                v[2 * j] = p[0] as f32;
                v[2 * j + 1] = p[1] as f32;
            }
            j += 1;
        }
        let mut s = 0.0f32;
        let mut k = 0;
        while k < 2 * MAX_PAIRS_PER_THREAD {
            s += v[k];
            k += 1;
        }
        let mean = block_sum(s) / (2 * d2) as f32;
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_PAIRS_PER_THREAD {
            if tid + j * step < d2 {
                let t0 = v[2 * j] - mean;
                let t1 = v[2 * j + 1] - mean;
                s += t0 * t0 + t1 * t1;
            }
            j += 1;
        }
        let inv = 1.0 / (block_sum(s) / (2 * d2) as f32 + eps).sqrt();
        let mut j = 0;
        while j < MAX_PAIRS_PER_THREAD {
            let c = tid + j * step;
            if c < d2 {
                // SAFETY: each (row, c) pair belongs to exactly one thread.
                unsafe {
                    let g = *gamma.add(c);
                    let b = *beta.add(c);
                    let o0 = (v[2 * j] - mean) * inv * g[0] as f32 + b[0] as f32;
                    let o1 = (v[2 * j + 1] - mean) * inv * g[1] as f32 + b[1] as f32;
                    *y.add(base + c) = [o0 as f16, o1 as f16];
                }
            }
            j += 1;
        }
    }

    /// As `layernorm_regs_f32`, with an f16 output: the LayerNorm of the f32 residual stream
    /// feeds an f16 GEMM. Gamma and beta stay f32, as the model stores them.
    ///
    /// # Safety
    /// `x` is valid for `rows * d` f32, `gamma` and `beta` for `d` f32, `y` for `rows * d`
    /// f16, `y` overlaps none of them, and `d <= ROW_BLOCK * MAX_COLS_PER_THREAD`. The grid
    /// has one block per row and `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn layernorm_f32in_f16out(x: *const f32, gamma: *const f32, beta: *const f32, y: *mut f16, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        let mut v = [0.0f32; MAX_COLS_PER_THREAD];
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < d {
                // SAFETY: c < d, one block per row.
                v[j] = unsafe { *x.add(base + c) };
            }
            j += 1;
        }
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            s += v[j];
            j += 1;
        }
        let mean = block_sum(s) / d as f32;
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            if tid + j * step < d {
                let t = v[j] - mean;
                s += t * t;
            }
            j += 1;
        }
        let inv = 1.0 / (block_sum(s) / d as f32 + eps).sqrt();
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < d {
                // SAFETY: each (row, c) belongs to exactly one thread.
                unsafe {
                    let o = (v[j] - mean) * inv * *gamma.add(c) + *beta.add(c);
                    *y.add(base + c) = o as f16;
                }
            }
            j += 1;
        }
    }

    // ---- Softmax (lesson 3: docs/cuda-lessons/03-softmax.md) ----
    // In place y = exp(scale*x - max) / sum(exp(scale*x - max)) per row. All math in f32.
    // `causal >= 0` keeps only columns `j <= row + causal`; those entries become 0.

    /// In place softmax with three passes over the row: the max, the sum, then the write.
    ///
    /// # Safety
    /// `x` is valid for `rows * n`, and `n > 0`. The grid has one block per row and
    /// `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn softmax_3pass_f16(x: *mut f16, n: usize, scale: f32, causal: i32) {
        let row = thread::blockIdx_x() as usize;
        let base = row * n;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        let limit = if causal >= 0 { row as i64 + causal as i64 } else { i64::MAX };
        // Pass 1: the maximum. Masked entries stay at -inf and never become the max.
        let mut m = f32::NEG_INFINITY;
        let mut c = tid;
        while c < n {
            if (c as i64) <= limit {
                // SAFETY: c < n, one block per row.
                m = m.max(unsafe { *x.add(base + c) } as f32 * scale);
            }
            c += step;
        }
        let m = block_max(m);
        // Pass 2: the sum of the exponents. The row is still in the L1 cache.
        let mut s = 0.0f32;
        let mut c = tid;
        while c < n {
            if (c as i64) <= limit {
                // SAFETY: as above.
                s += libm::expf(unsafe { *x.add(base + c) } as f32 * scale - m);
            }
            c += step;
        }
        let inv = 1.0 / block_sum(s);
        // Pass 3: write.
        let mut c = tid;
        while c < n {
            // SAFETY: each (row, c) belongs to one thread.
            unsafe {
                let o = if (c as i64) <= limit { libm::expf(*x.add(base + c) as f32 * scale - m) * inv } else { 0.0 };
                *x.add(base + c) = o as f16;
            }
            c += step;
        }
    }

    /// In place softmax with online rescaling: one pass over the row that keeps a running max
    /// and a running sum, then the block max, then the write. Two reads of the row instead of
    /// three, but one extra `exp` per element makes it slower here (lesson 3).
    ///
    /// # Safety
    /// As `softmax_3pass_f16`.
    #[kernel]
    pub unsafe fn softmax_online_f16(x: *mut f16, n: usize, scale: f32, causal: i32) {
        let row = thread::blockIdx_x() as usize;
        let base = row * n;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        let limit = if causal >= 0 { row as i64 + causal as i64 } else { i64::MAX };
        // Pass 1: max and sum together. When a larger value arrives, the old sum is rescaled.
        let mut m = f32::NEG_INFINITY;
        let mut d = 0.0f32;
        let mut c = tid;
        while c < n {
            if (c as i64) <= limit {
                // SAFETY: c < n, one block per row.
                let v = unsafe { *x.add(base + c) } as f32 * scale;
                let m_new = m.max(v);
                d = d * libm::expf(m - m_new) + libm::expf(v - m_new);
                m = m_new;
            }
            c += step;
        }
        // Join the threads: the block max, then every thread's sum moved to that max.
        let m_block = block_max(m);
        let inv = 1.0 / block_sum(d * libm::expf(m - m_block));
        // Pass 2: write.
        let mut c = tid;
        while c < n {
            // SAFETY: each (row, c) belongs to one thread.
            unsafe {
                let o = if (c as i64) <= limit { libm::expf(*x.add(base + c) as f32 * scale - m_block) * inv } else { 0.0 };
                *x.add(base + c) = o as f16;
            }
            c += step;
        }
    }

    // ---- Lesson GEMM (lesson 4: docs/cuda-lessons/04-gemm.md) ----
    // Row-major C = A·B, f16 in and out, f32 accumulate. The product uses cuBLAS.

    /// One thread per output element, one k step at a time. The first version of lesson 4.
    ///
    /// # Safety
    /// `a` is `[m, k]`, `b` is `[k, n]`, `c` is `[m, n]`, all f16. `c` overlaps neither input.
    #[kernel]
    pub unsafe fn gemm_naive_f16(m: u32, n: u32, k: u32, a: *const f16, b: *const f16, c: *mut f16) {
        let col = thread::blockIdx_x() * thread::blockDim_x() + thread::threadIdx_x();
        let row = thread::blockIdx_y() * thread::blockDim_y() + thread::threadIdx_y();
        if row >= m || col >= n {
            return;
        }
        let mut sum = 0.0f32;
        let mut p = 0u32;
        while p < k {
            // SAFETY: row < m, col < n, p < k.
            unsafe {
                sum += (*a.add((row * k + p) as usize)) as f32 * (*b.add((p * n + col) as usize)) as f32;
            }
            p += 1;
        }
        // SAFETY: row < m and col < n.
        unsafe { *c.add((row * n + col) as usize) = sum as f16 };
    }

    /// Tiled GEMM: the block loads a `GEMM_TILE` x `GEMM_TILE` piece of A and B into shared
    /// memory once, and every thread reuses it. One output element per thread.
    ///
    /// # Safety
    /// As `gemm_naive_f16`. The block is `GEMM_TILE` x `GEMM_TILE` threads.
    #[kernel]
    pub unsafe fn gemm_tiled_f16(m: u32, n: u32, k: u32, a: *const f16, b: *const f16, c: *mut f16) {
        static mut TA: SharedArray<f16, { GEMM_TILE * GEMM_TILE }> = SharedArray::UNINIT;
        static mut TB: SharedArray<f16, { GEMM_TILE * GEMM_TILE }> = SharedArray::UNINIT;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tx = thread::threadIdx_x() as usize;
        let ty = thread::threadIdx_y() as usize;
        let row = thread::blockIdx_y() as usize * GEMM_TILE + ty;
        let col = thread::blockIdx_x() as usize * GEMM_TILE + tx;
        let mut sum = 0.0f32;
        let mut p0 = 0usize;
        while p0 < k {
            // Load the tiles. An element past the edge becomes 0, so the sum stays right.
            // SAFETY: the guards keep every read inside a, b, and the tile indices in range.
            unsafe {
                TA[ty * GEMM_TILE + tx] = if row < m && p0 + tx < k { *a.add(row * k + p0 + tx) } else { 0.0f32 as f16 };
                TB[ty * GEMM_TILE + tx] = if p0 + ty < k && col < n { *b.add((p0 + ty) * n + col) } else { 0.0f32 as f16 };
            }
            thread::sync_threads();
            let mut pp = 0;
            while pp < GEMM_TILE {
                // SAFETY: pp < GEMM_TILE and the tile slots hold loaded values.
                sum += unsafe { TA[ty * GEMM_TILE + pp] } as f32 * unsafe { TB[pp * GEMM_TILE + tx] } as f32;
                pp += 1;
            }
            thread::sync_threads();
            p0 += GEMM_TILE;
        }
        if row < m && col < n {
            // SAFETY: row < m and col < n.
            unsafe { *c.add(row * n + col) = sum as f16 };
        }
    }

    /// Register-tile GEMM: a 64 x 64 tile in shared memory, and each thread computes a 4 x 4
    /// block of outputs in 16 registers.
    ///
    /// # Safety
    /// As `gemm_naive_f16`. The block is 16 x 16 threads.
    #[kernel]
    pub unsafe fn gemm_regtile_f16(m: u32, n: u32, k: u32, a: *const f16, b: *const f16, c: *mut f16) {
        static mut RA: SharedArray<f16, { GEMM_RT_TILE * GEMM_RT_TILE }> = SharedArray::UNINIT;
        static mut RB: SharedArray<f16, { GEMM_RT_TILE * GEMM_RT_TILE }> = SharedArray::UNINIT;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tx = thread::threadIdx_x() as usize;
        let ty = thread::threadIdx_y() as usize;
        let tid = ty * 16 + tx;
        let row0 = thread::blockIdx_y() as usize * GEMM_RT_TILE;
        let col0 = thread::blockIdx_x() as usize * GEMM_RT_TILE;
        let mut acc = [[0.0f32; 4]; 4];
        let mut p0 = 0usize;
        while p0 < k {
            // 4096 tile elements, 256 threads: 16 each, consecutive within a row.
            let mut i = tid;
            while i < GEMM_RT_TILE * GEMM_RT_TILE {
                let r = i / GEMM_RT_TILE;
                let cc = i % GEMM_RT_TILE;
                // SAFETY: the guards keep every read inside a and b.
                unsafe {
                    RA[i] = if row0 + r < m && p0 + cc < k { *a.add((row0 + r) * k + p0 + cc) } else { 0.0f32 as f16 };
                    RB[i] = if p0 + r < k && col0 + cc < n { *b.add((p0 + r) * n + col0 + cc) } else { 0.0f32 as f16 };
                }
                i += 256;
            }
            thread::sync_threads();
            let mut pp = 0;
            while pp < GEMM_RT_TILE {
                // SAFETY: the tile slots hold loaded values.
                unsafe {
                    let bv = [
                        RB[pp * GEMM_RT_TILE + tx * 4] as f32,
                        RB[pp * GEMM_RT_TILE + tx * 4 + 1] as f32,
                        RB[pp * GEMM_RT_TILE + tx * 4 + 2] as f32,
                        RB[pp * GEMM_RT_TILE + tx * 4 + 3] as f32,
                    ];
                    let mut r = 0;
                    while r < 4 {
                        let av = RA[(ty * 4 + r) * GEMM_RT_TILE + pp] as f32;
                        acc[r][0] += av * bv[0];
                        acc[r][1] += av * bv[1];
                        acc[r][2] += av * bv[2];
                        acc[r][3] += av * bv[3];
                        r += 1;
                    }
                }
                pp += 1;
            }
            thread::sync_threads();
            p0 += GEMM_RT_TILE;
        }
        // SAFETY: every (row, col) pair below is checked against the matrix edges.
        unsafe {
            let mut r = 0;
            while r < 4 {
                let row = row0 + ty * 4 + r;
                if row < m {
                    let mut j = 0;
                    while j < 4 {
                        let col = col0 + tx * 4 + j;
                        if col < n {
                            *c.add(row * n + col) = acc[r][j] as f16;
                        }
                        j += 1;
                    }
                }
                r += 1;
            }
        }
    }

    /// In place softmax with the row in registers: one read of the row, the max and the sum
    /// from the registers, then the write. One `exp` per element instead of two.
    ///
    /// # Safety
    /// As `softmax_3pass_f16`, and `n <= ROW_BLOCK * MAX_COLS_PER_THREAD`.
    #[kernel]
    pub unsafe fn softmax_regs_f16(x: *mut f16, n: usize, scale: f32, causal: i32) {
        let row = thread::blockIdx_x() as usize;
        let base = row * n;
        let tid = thread::threadIdx_x() as usize;
        let step = ROW_BLOCK as usize;
        let limit = if causal >= 0 { row as i64 + causal as i64 } else { i64::MAX };
        // Load the row once, scaled. A slot past the row end or past the mask stays -inf, so
        // it never wins the max and its exponent is 0.
        let mut v = [f32::NEG_INFINITY; MAX_COLS_PER_THREAD];
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < n && (c as i64) <= limit {
                // SAFETY: c < n, one block per row.
                v[j] = unsafe { *x.add(base + c) } as f32 * scale;
            }
            j += 1;
        }
        let mut m = f32::NEG_INFINITY;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            m = m.max(v[j]);
            j += 1;
        }
        let m = block_max(m);
        // Exponentiate in place in the registers and add the same values into the sum.
        let mut s = 0.0f32;
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < n && (c as i64) <= limit {
                v[j] = libm::expf(v[j] - m);
                s += v[j];
            }
            j += 1;
        }
        let inv = float::rcp_approx_ftz_f32(block_sum(s));
        let mut j = 0;
        while j < MAX_COLS_PER_THREAD {
            let c = tid + j * step;
            if c < n {
                // SAFETY: each (row, c) belongs to one thread.
                unsafe {
                    let o = if (c as i64) <= limit { v[j] * inv } else { 0.0 };
                    *x.add(base + c) = o as f16;
                }
            }
            j += 1;
        }
    }

    /// The sum of `v` over 64 threads, for the `FLASH_BR` rows of a flash-attention block at
    /// once: one barrier pair serves all the rows.
    #[device]
    pub fn pair_sum8(v: [f32; FLASH_BR]) -> [f32; FLASH_BR] {
        static mut PAIR_S8: SharedArray<f32, { 2 * FLASH_BR }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let mut i = 0;
        while i < FLASH_BR {
            let w = warp::reduce_sum_f32(v[i]);
            if warp::lane_id() == 0 {
                // SAFETY: only lane 0 of warp 0 and 1 writes, and the slot is inside the array.
                unsafe { PAIR_S8[(tid / 32) * FLASH_BR + i] = w };
            }
            i += 1;
        }
        thread::sync_threads();
        let mut out = [0.0f32; FLASH_BR];
        let mut i = 0;
        while i < FLASH_BR {
            // SAFETY: the barrier above separates these reads from the writes.
            out[i] = unsafe { PAIR_S8[i] + PAIR_S8[FLASH_BR + i] };
            i += 1;
        }
        thread::sync_threads();
        out
    }

    /// The largest of `v` over 64 threads, for the `FLASH_BR` rows at once.
    #[device]
    pub fn pair_max8(v: [f32; FLASH_BR]) -> [f32; FLASH_BR] {
        static mut PAIR_M8: SharedArray<f32, { 2 * FLASH_BR }> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let mut i = 0;
        while i < FLASH_BR {
            let w = warp::reduce_max_f32(v[i]);
            if warp::lane_id() == 0 {
                // SAFETY: only lane 0 of warp 0 and 1 writes, and the slot is inside the array.
                unsafe { PAIR_M8[(tid / 32) * FLASH_BR + i] = w };
            }
            i += 1;
        }
        thread::sync_threads();
        let mut out = [f32::NEG_INFINITY; FLASH_BR];
        let mut i = 0;
        while i < FLASH_BR {
            // SAFETY: the barrier above separates these reads from the writes.
            out[i] = unsafe { PAIR_M8[i].max(PAIR_M8[FLASH_BR + i]) };
            i += 1;
        }
        thread::sync_threads();
        out
    }

    // ---- RoPE and the per-head RMSNorm (lesson 10: docs/cuda-lessons/10-rope-qk-norm.md) ----
    // The Qwen3 backbone rotates every query and key head with RoPE before the attention, and
    // normalises each head with its own RMSNorm. Both work on rows of 128 values.

    /// `w[i] = w[i] / sqrt(mean(x²) + eps) · w[i]` over each row of `c` columns, in place, with
    /// f32 math. One block of `ROW_BLOCK` threads per row, as `rmsnorm_f16`, but the weight is
    /// f32 (the model keeps `q_norm` and `k_norm` in f32).
    ///
    /// # Safety
    /// `x` is valid for `rows * d` f16 values, `w` for `d` f32 values. The grid has one block
    /// per row and `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn rmsnorm_rows_f16(x: *mut f16, w: *const f32, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: c < d, one block per row.
            let v = unsafe { *x.add(base + c) } as f32;
            sum += v * v;
            c += ROW_BLOCK as usize;
        }
        let scale = 1.0 / (block_sum(sum) / d as f32 + eps).sqrt();
        let mut c = tid;
        while c < d {
            // SAFETY: each (row, c) belongs to exactly one thread.
            unsafe {
                let v = *x.add(base + c) as f32 * scale * *w.add(c);
                *x.add(base + c) = v as f16;
            }
            c += ROW_BLOCK as usize;
        }
    }

    /// Rotary position embedding with the *half-split* pairs of Qwen: the pair is `(i, i + d/2)`
    /// of a head and rotates by `pos · inv_freq[i]`. One thread per pair.
    ///
    /// `inv_freq` holds `theta^(-2i/d)` for `i` in `0..d/2`, computed once on the host.
    ///
    /// # Safety
    /// `x` is valid for `rows * heads * d` f16 values, `positions` for `rows` i32 values and
    /// `inv_freq` for `d / 2` f32 values. `d` is even. `n` is `rows * heads * d/2`, the exact
    /// work-item count: the grid is rounded up and a thread at or past `n` returns.
    #[kernel]
    pub unsafe fn rope_half_f16(x: *mut f16, positions: *const i32, inv_freq: *const f32, heads: usize, d: usize, n: usize) {
        let i = thread::index_1d().get() as usize;
        // The grid is rounded up to a whole block, so this guard owns the tail.
        if i >= n {
            return;
        }
        let pairs = d / 2;
        let row = i / (heads * pairs);
        let pair = i % pairs;
        let base = i / pairs * d + pair;
        // SAFETY: every thread below `n` owns a pair, so row < rows and
        // pair < d/2. The two halves are inside the same head.
        unsafe {
            let pos = *positions.add(row) as f32;
            let angle = pos * *inv_freq.add(pair);
            let (s, c) = (libm::sinf(angle), libm::cosf(angle));
            let a = *x.add(base) as f32;
            let b = *x.add(base + pairs) as f32;
            *x.add(base) = (a * c - b * s) as f16;
            *x.add(base + pairs) = (a * s + b * c) as f16;
        }
    }

    /// As `rope_half_f16`, but the position of a row comes from its place in a run of `t`
    /// positions: `pos = row % t` (P4). The OmniVoice pass numbers its positions `0..t-1` in
    /// every sequence, so it uploads no position table and the pass has one less copy.
    ///
    /// # Safety
    /// `x` is valid for `n = rows * heads * d/2` pairs, `inv_freq` for `d / 2` f32 values,
    /// `t > 0` and `rows` is a whole number of `t` runs. `d` is even. A thread at or past `n`
    /// returns.
    #[kernel]
    pub unsafe fn rope_half_f16_rows(
        x: *mut f16,
        inv_freq: *const f32,
        d: usize,
        n: usize,
        pair_d: u32,
        pair_magic: u32,
        pair_shift: u32,
        t_d: u32,
        t_magic: u32,
        t_shift: u32,
    ) {
        let i = thread::index_1d().get() as usize;
        // The grid is rounded up to a whole block, so this guard owns the tail.
        if i >= n {
            return;
        }
        let iu = i as u32;
        let row = fast_div(iu, pair_magic, pair_shift);
        let pair = iu - row * pair_d;
        let run = fast_div(row, t_magic, t_shift);
        let pos = row - run * t_d;
        let base = row as usize * d + pair as usize;
        // SAFETY: every thread below `n` owns a pair, so row < rows and pair < d/2, and the
        // two halves are inside the same head. The magic pairs are checked by the host op.
        unsafe {
            let angle = pos as f32 * *inv_freq.add(pair as usize);
            let (s, c) = (libm::sinf(angle), libm::cosf(angle));
            let a = *x.add(base) as f32;
            let b = *x.add(base + d / 2) as f32;
            *x.add(base) = (a * c - b * s) as f16;
            *x.add(base + d / 2) = (a * s + b * c) as f16;
        }
    }

    /// Rotary position embedding on `[rows, heads, 128]` f16 in place with *interleaved* pairs:    /// the pair is `(2i, 2i+1)`, the form of GPT-J. Qwen uses `rope_half_f16` instead; this one
    /// stays for lesson 10, which compares the two layouts. One thread per pair.
    ///
    /// # Safety
    /// As `rope_half_f16`.
    #[kernel]
    pub unsafe fn rope_f16(x: *mut f16, positions: *const i32, inv_freq: *const f32, heads: usize, d: usize, n: usize) {
        let i = thread::index_1d().get() as usize;
        // The grid is rounded up to a whole block, so this guard owns the tail.
        if i >= n {
            return;
        }
        let pairs = d / 2;
        let row = i / (heads * pairs);
        let pair = i % pairs;
        // SAFETY: every thread below `n` owns a pair, so row < rows and
        // pair < pairs. The pair starts at 2 * pair inside the head.
        unsafe {
            let pos = *positions.add(row) as f32;
            let angle = pos * *inv_freq.add(pair);
            let (s, c) = (libm::sinf(angle), libm::cosf(angle));
            let base = i * 2;
            let a = *x.add(base) as f32;
            let b = *x.add(base + 1) as f32;
            *x.add(base) = (a * c - b * s) as f16;
            *x.add(base + 1) = (a * s + b * c) as f16;
        }
    }

    /// The sum of `v` over four warps (128 threads). `block_sum` needs exactly `ROW_BLOCK`
    /// threads, so a kernel with a 128 wide row uses this one.
    #[device]
    pub fn block_sum_4(v: f32) -> f32 {
        static mut SLOTS: SharedArray<f32, 4> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let w = warp::reduce_sum_f32(v);
        if warp::lane_id() == 0 {
            // SAFETY: only lane 0 of warp k writes slot k, and tid / 32 < 4.
            unsafe { SLOTS[tid / 32] = w };
        }
        thread::sync_threads();
        // SAFETY: the barrier above separates these reads from the writes.
        let total = unsafe { SLOTS[0] + SLOTS[1] + SLOTS[2] + SLOTS[3] };
        thread::sync_threads();
        total
    }

    /// The fast `rmsnorm_rows_f16` for a row of at most 128 values: one block of 128 threads
    /// per row, the value of a thread in a register, so `x` is read once and written once.
    /// `rmsnorm_rows_f16` reads `x` twice and runs 256 threads for a 128 wide row.
    ///
    /// # Safety
    /// `x` is valid for `rows * d` f16 values with `d <= 128`, `w` for `d` f32 values. The
    /// grid has one block per row and 128 threads.
    #[kernel]
    pub unsafe fn rmsnorm_rows_f16_small(x: *mut f16, w: *const f32, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let c = thread::threadIdx_x() as usize;
        // SAFETY: c < 128 and d <= 128, so either c is inside the row or this thread has no
        // value; the register keeps it for the write.
        let mut v = 0.0f32;
        let inside = c < d;
        if inside {
            v = unsafe { *x.add(base + c) } as f32;
        }
        let scale = float::rsqrt_approx_f32(block_sum_4(v * v) / d as f32 + eps);
        if inside {
            // SAFETY: as above. The value comes from the register, not a second read.
            unsafe { *x.add(base + c) = (v * scale * *w.add(c)) as f16 };
        }
    }

    /// `rmsnorm_rows_f16_small` with one warp per row and four rows per block (lesson 10,
    /// exercise 1). The 128-wide row is four values per lane, so the reduction lives in warp
    /// registers. No shared memory and no barriers are needed.
    ///
    /// # Safety
    /// `x` is valid for `rows * d` f16 values with `d <= 128`, `w` for `d` f32 values, and `x`
    /// is written in place. The grid has four warps per block and a row at or past `rows`
    /// returns before it reads or writes.
    #[kernel]
    pub unsafe fn rmsnorm_rows_f16_warp(x: *mut f16, w: *const f32, d: usize, rows: usize, eps: f32) {
        let tid = thread::threadIdx_x() as usize;
        let row = thread::blockIdx_x() as usize * 4 + tid / 32;
        let lane = tid % 32;
        if row >= rows {
            return;
        }
        let base = row * d;
        let mut v = [0.0f32; 4];
        unroll!(K in [0, 1, 2, 3] {
            let c = lane + K * 32;
            if c < d {
                // SAFETY: c < d, one block per four rows, and this lane owns c.
                v[K] = unsafe { *x.add(base + c) } as f32;
            }
        });
        let sum = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
        let scale = float::rsqrt_approx_f32(warp::reduce_sum_f32(sum) / d as f32 + eps);
        unroll!(K in [0, 1, 2, 3] {
            let c = lane + K * 32;
            if c < d {
                // SAFETY: the value comes from the register and c < d, so the write is inside
                // this row and this lane owns it.
                unsafe { *x.add(base + c) = (v[K] * scale * *w.add(c)) as f16 };
            }
        });
    }

    /// Rotary position embedding with the half-split pairs of Qwen3, and the sine and cosine of
    /// a pair computed once per row and kept in shared memory: all heads of a row share the
    /// same angles. One block of `d/2` threads per row, and each thread walks the heads.
    ///
    /// # Safety
    /// `x` is valid for `rows * heads * d` f16 values, `positions` for `rows` i32 values and
    /// `inv_freq` for `d / 2` f32 values. `d` is even and at most 128.
    #[kernel]
    pub unsafe fn rope_half_f16_shared(x: *mut f16, positions: *const i32, inv_freq: *const f32, heads: usize, d: usize) {
        static mut ANG: SharedArray<f32, 128> = SharedArray::UNINIT; // sin and cos of one pair
        let row = thread::blockIdx_x() as usize;
        let pair = thread::threadIdx_x() as usize;
        let pairs = d / 2;
        // SAFETY: row < rows and pair < d/2, so both reads are inside their tensors.
        let (pos, freq) = unsafe { (*positions.add(row) as f32, *inv_freq.add(pair)) };
        let angle = pos * freq;
        // SAFETY: two slots per pair, and pair < pairs = d/2 <= 64.
        unsafe {
            ANG[2 * pair] = libm::sinf(angle);
            ANG[2 * pair + 1] = libm::cosf(angle);
        }
        thread::sync_threads();
        // SAFETY: the barrier separates the shared writes from these reads.
        let (s, c) = unsafe { (ANG[2 * pair], ANG[2 * pair + 1]) };
        let mut h = 0;
        while h < heads {
            let base = ((row * heads + h) * d) + pair;
            // SAFETY: the head and the pair are inside the row, and this thread owns the pair.
            unsafe {
                let a = *x.add(base) as f32;
                let b = *x.add(base + pairs) as f32;
                *x.add(base) = (a * c - b * s) as f16;
                *x.add(base + pairs) = (a * s + b * c) as f16;
            }
            h += 1;
        }
    }

    // ---- The guided peak of the decode (lesson 12: docs/cuda-lessons/12-masked-decoding.md) ----
    // The engine evaluates log_softmax((1+g)c - g*u) per (position, codebook), keeps the mask
    // id in the normaliser and skips it in the argmax. A block of 256 threads owns one pair,
    // so a decode step moves 13.4 KiB to the host instead of the 13.4 MiB logits.

    /// The guided peak of every `(position, codebook)` pair, one block of 256 threads per pair.
    ///
    /// # Safety
    /// `c` and `u` are valid for `pairs / codebooks + 1` planes of `width` f32 values, `conf`
    /// for `pairs` f32 and `pick` for `pairs` i32. `width >= codebooks * vocab`, `vocab > mask_id`
    /// and the blocks of `v += 256` stay inside the `vocab` values of their pair. The kernel
    /// checks its block index and the host checks the sizes.
    #[kernel]
    pub unsafe fn guide_peak_f32(
        c: *const f32,
        u: *const f32,
        conf: *mut f32,
        pick: *mut i32,
        pairs: usize,
        width: usize,
        vocab: usize,
        codebooks: usize,
        mask_id: usize,
        guidance: f32,
    ) {
        static mut TOP: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut BEST: SharedArray<f32, 256> = SharedArray::UNINIT;
        static mut AT: SharedArray<i32, 256> = SharedArray::UNINIT;
        let pair = thread::blockIdx_x() as usize;
        if pair >= pairs {
            return;
        }
        let tid = thread::threadIdx_x() as usize;
        let base = (pair / codebooks) * width + (pair % codebooks) * vocab;
        let mut top = f32::NEG_INFINITY;
        let mut best = f32::NEG_INFINITY;
        let mut at = 0i32;
        let mut v = tid;
        // SAFETY: every `v` below `vocab` is inside the row of this pair, and the two planes
        // have the same shape.
        unsafe {
            while v < vocab {
                let value = (1.0 + guidance) * *c.add(base + v) - guidance * *u.add(base + v);
                if value > top {
                    top = value;
                }
                if v != mask_id && value > best {
                    best = value;
                    at = v as i32;
                }
                v += 256;
            }
            // SAFETY: one slot per thread, and the barriers separate the writes from the reads.
            TOP[tid] = top;
            BEST[tid] = best;
            AT[tid] = at;
        }
        thread::sync_threads();
        let mut stride = 128;
        while stride > 0 {
            if tid < stride {
                // SAFETY: `tid + stride < 256` while stride halves from 128, and the barrier
                // below separates this merge from the next round.
                unsafe {
                    let other_top = TOP[tid + stride];
                    if other_top > TOP[tid] {
                        TOP[tid] = other_top;
                    }
                    let (other_best, other_at) = (BEST[tid + stride], AT[tid + stride]);
                    if other_best > BEST[tid] || (other_best == BEST[tid] && other_at < AT[tid]) {
                        BEST[tid] = other_best;
                        AT[tid] = other_at;
                    }
                }
            }
            thread::sync_threads();
            stride /= 2;
        }
        let mut sum = 0.0f32;
        let mut v = tid;
        let top = unsafe { TOP[0] };
        // SAFETY: as the first pass: every `v` below `vocab` is inside the row.
        unsafe {
            while v < vocab {
                let value = (1.0 + guidance) * *c.add(base + v) - guidance * *u.add(base + v);
                sum += libm::expf(value - top);
                v += 256;
            }
        }
        let total = block_sum(sum);
        if tid == 0 {
            // SAFETY: `pair` is below `pairs`, and both outputs have one value per pair.
            unsafe {
                *conf.add(pair) = BEST[0] - (libm::logf(total) + top);
                *pick.add(pair) = AT[0];
            }
        }
    }
    /// Product sampling: guided log-probability, the top-k token ids and their values for one
    /// pair. The host keeps the Gumbel stream and chooses the final token from these values.
    /// One block owns one pair, with 256 threads and up to five tokens per thread.
    ///
    /// # Safety
    /// `c` and `u` hold `pairs` rows of `width` f32 values, the two halves are at most `vocab`
    /// wide, and the outputs hold `pairs` confidences and `pairs * k` ids and values. The mask
    /// id is excluded from the top-k set.
    #[kernel]
    pub unsafe fn product_topk_f32(
        c: *const f32,
        u: *const f32,
        conf: *mut f32,
        ids: *mut i32,
        vals: *mut f32,
        pairs: usize,
        width: usize,
        vocab: usize,
        codebooks: usize,
        mask_id: usize,
        guidance: f32,
        k: usize,
    ) {
        let pair = thread::blockIdx_x() as usize;
        if pair >= pairs || codebooks == 0 {
            return;
        }
        let position = pair / codebooks;
        let codebook = pair % codebooks;
        let base = position * width + codebook * vocab;
        let tid = thread::threadIdx_x() as usize;
        let mut vv = [f32::NEG_INFINITY; 5];
        let mut ix = [u32::MAX; 5];
        let mut top_all = f32::NEG_INFINITY;
        let mut best_real = f32::NEG_INFINITY;
        unroll!(J in [0, 1, 2, 3, 4] {
            let v = tid + J * 256;
            if v < vocab {
                // SAFETY: v < vocab and the block owns this pair's row.
                let value = unsafe { (1.0 + guidance) * *c.add(base + v) - guidance * *u.add(base + v) };
                vv[J] = value;
                ix[J] = v as u32;
                top_all = top_all.max(value);
                if v != mask_id {
                    best_real = best_real.max(value);
                }
            }
        });
        let top = block_max(top_all);
        let best = block_max(best_real);
        let mut local_sum = 0.0f32;
        unroll!(J in [0, 1, 2, 3, 4] {
            if vv[J] != f32::NEG_INFINITY {
                local_sum += libm::expf(vv[J] - top);
            }
        });
        let total = block_sum(local_sum);
        if tid == 0 {
            // SAFETY: pair < pairs and conf has one value per pair.
            unsafe { *conf.add(pair) = best - (libm::logf(total) + top) };
        }
        unroll!(J in [0, 1, 2, 3, 4] {
            if ix[J] == mask_id as u32 {
                vv[J] = f32::NEG_INFINITY;
            }
        });
        let mut slot = 0;
        while slot < k {
            let mut local = f32::NEG_INFINITY;
            let mut local_ix = u32::MAX;
            unroll!(J in [0, 1, 2, 3, 4] {
                if vv[J] > local {
                    local = vv[J];
                    local_ix = ix[J];
                }
            });
            let value = block_max(local);
            let candidate = if local == value { local_ix as f32 } else { f32::INFINITY };
            let chosen = block_min(candidate) as u32;
            if tid == 0 {
                // SAFETY: slot < k and both output planes have pairs * k values.
                unsafe {
                    *ids.add(pair * k + slot) = chosen as i32;
                    *vals.add(pair * k + slot) = value;
                }
            }
            unroll!(J in [0, 1, 2, 3, 4] {
                if ix[J] == chosen {
                    vv[J] = f32::NEG_INFINITY;
                }
            });
            slot += 1;
        }
    }

    // ---- SwiGLU (lesson 11: docs/cuda-lessons/11-swiglu.md) ----

    /// `silu(x) = x / (1 + exp(-x))` in f32. For a very negative `x`, `exp(-x)` is `inf` and
    /// the quotient is 0, which is the right limit and not a NaN.
    #[device]
    pub fn silu(v: f32) -> f32 {
        v * float::rcp_approx_ftz_f32(1.0 + libm::expf(-v))
    }

    /// `out[i] = silu(gate[i]) · up[i]`, one element per thread.
    ///
    /// # Safety
    /// All three pointers are valid for `n` f16 values. `out` may be `gate`: a thread reads
    /// its element before it writes it.
    #[kernel]
    pub unsafe fn swiglu_f16(gate: *const f16, up: *const f16, out: *mut f16, n: usize) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        // SAFETY: i < n for all three.
        unsafe {
            let g = *gate.add(i) as f32;
            let u = *up.add(i) as f32;
            *out.add(i) = (silu(g) * u) as f16;
        }
    }

    /// As `swiglu_f16`, with two neighbor elements per thread as one `[f16; 2]`. `n2` counts
    /// pairs.
    ///
    /// # Safety
    /// All three pointers are valid for `n2` pairs and 4-byte aligned. `out` may be `gate`.
    #[kernel]
    pub unsafe fn swiglu_f16x2(gate: *const [f16; 2], up: *const [f16; 2], out: *mut [f16; 2], n2: usize) {
        let i = thread::index_1d().get();
        if i >= n2 {
            return;
        }
        // SAFETY: i < n2 for all three, and the pair is read before it is written.
        unsafe {
            let g = *gate.add(i);
            let u = *up.add(i);
            *out.add(i) = [(silu(g[0] as f32) * u[0] as f32) as f16, (silu(g[1] as f32) * u[1] as f32) as f16];
        }
    }

    /// `out[row][col] = silu(src[row][gate_col + col]) · src[row][up_col + col]`: SwiGLU over
    /// one row of a wider row-major tensor, which is how the fused gate/up projection stores
    /// its two halves (P3). `out` is contiguous `[rows, row_width]`.
    ///
    /// # Safety
    /// `gate` and `up` point into a tensor of at least `(rows - 1) · row_stride + row_width`
    /// f16 values from the block's first column, `out` is valid for `rows · row_width`
    /// values, and the two ranges do not overlap. The grid has one thread per output value.
    #[kernel]
    pub unsafe fn swiglu_strided_f16(
        gate: *const f16,
        up: *const f16,
        out: *mut f16,
        row_width: u32,
        row_stride: usize,
        magic: u32,
        shift: u32,
        n: usize,
    ) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        let iu = i as u32;
        let row = fast_div(iu, magic, shift);
        let src = row as usize * row_stride + (iu - row * row_width) as usize;
        // SAFETY: i < rows · row_width, so the source index is inside the two blocks and out
        // has room for i.
        unsafe {
            let g = *gate.add(src) as f32;
            let u = *up.add(src) as f32;
            *out.add(i) = (silu(g) * u) as f16;
        }
    }

    /// `out[t] = Σ_c table[ids[c][t] + vocab·c]`: the audio embedding of OmniVoice, the sum of
    /// the 8 codebook embeddings of a frame. One thread per output column.
    ///
    /// # Safety
    /// `ids` is valid for `codebooks * rows` i32 values, `table` for `codebooks * vocab` rows
    /// of `d` f16 values, and `out` for `rows * d` f16 values. An id is inside `0..vocab`.
    /// The grid has one thread per output value.
    #[kernel]
    pub unsafe fn embed_audio_sum_f16(
        ids: *const i32,
        table: *const f16,
        out: *mut f16,
        rows: usize,
        d: usize,
        codebooks: usize,
        vocab: usize,
    ) {
        let i = thread::index_1d().get() as usize;
        if i >= rows * d {
            return;
        }
        let (t, col) = (i / d, i % d);
        let mut sum = 0.0f32;
        let mut c = 0;
        while c < codebooks {
            // SAFETY: c < codebooks, t < rows, and the row (id + vocab·c) is inside the table
            // because the ids come from the decode loop.
            unsafe {
                let id = *ids.add(c * rows + t) as usize;
                sum += *table.add((id + vocab * c) * d + col) as f32;
            }
            c += 1;
        }
        // SAFETY: i < rows * d and out has that many values.
        unsafe { *out.add(i) = sum as f16 };
    }

    /// `out[t] = Σ_c table[ids[c][t] + vocab·c]` where `mask[t] != 0`, else
    /// `text[ids[0][t]]`: the mixed embedding of OmniVoice, where a position is either an audio
    /// frame (the 8 codebook tables summed) or a text token.
    ///
    /// # Safety
    /// `ids` is valid for `codebooks * rows` i32 values, `mask` for `rows`, `text` for `vocab`
    /// rows of `d` values per codebook and `out` for `rows * d`. An id is inside its table.
    #[kernel]
    pub unsafe fn embed_mixed_f16(
        ids: *const i32,
        mask: *const i32,
        text: *const f16,
        audio: *const f16,
        out: *mut f16,
        rows: usize,
        d: usize,
        codebooks: usize,
        vocab: usize,
    ) {
        let i = thread::index_1d().get() as usize;
        if i >= rows * d {
            return;
        }
        let (t, col) = (i / d, i % d);
        // SAFETY: t < rows, so mask and ids are inside, and every id is inside its table.
        unsafe {
            let v = if *mask.add(t) != 0 {
                let mut sum = 0.0f32;
                let mut c = 0;
                while c < codebooks {
                    let id = *ids.add(c * rows + t) as usize;
                    sum += *audio.add((id + vocab * c) * d + col) as f32;
                    c += 1;
                }
                sum
            } else {
                *text.add(*ids.add(t) as usize * d + col) as f32
            };
            *out.add(i) = v as f16;
        }
    }

    /// `y[i] = x[i] / sqrt(mean(x_row²) + eps) · w[col]` with `x` f32 and `y` f16: the
    /// RMSNorm of Qwen3 on the f32 residual stream. One block of `ROW_BLOCK` threads per row.
    ///
    /// # Safety
    /// `x` is valid for `rows * d` f32, `w` for `d` f32 and `y` for `rows * d` f16. `y` does
    /// not overlap `x`. The grid has one block per row and `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn rmsnorm_f32in_f16out(x: *const f32, w: *const f32, y: *mut f16, d: usize, eps: f32) {
        let base = thread::blockIdx_x() as usize * d;
        let tid = thread::threadIdx_x() as usize;
        let mut sum = 0.0f32;
        let mut c = tid;
        while c < d {
            // SAFETY: c < d, one block per row.
            let v = unsafe { *x.add(base + c) };
            sum += v * v;
            c += ROW_BLOCK as usize;
        }
        let scale = float::rsqrt_approx_f32(block_sum(sum) / d as f32 + eps);
        let mut c = tid;
        while c < d {
            // SAFETY: each (row, c) belongs to exactly one thread.
            unsafe {
                let v = *x.add(base + c) * scale * *w.add(c);
                *y.add(base + c) = v as f16;
            }
            c += ROW_BLOCK as usize;
        }
    }

    /// `dst[.., h] = src[.., h / g]`: one thread per output value, for the key and value heads
    /// of the grouped-query attention (`g` query heads share one key head). The flat head
    /// index walks the batches first, so a batch keeps its own heads.
    ///
    /// # Safety
    /// `src` is valid for `batches * heads_kv * row_len` f16 values and `dst` for `n` f16
    /// values with `n == batches * heads_q * row_len` and `heads_q % heads_kv == 0`. The
    /// tensors do not overlap.
    #[kernel]
    pub unsafe fn repeat_heads_f16(src: *const f16, dst: *mut f16, n: usize, row_len: usize, heads_q: usize, heads_kv: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        // SAFETY: the source head of a batch is below heads_kv, so the read is inside src; the
        // write is inside dst.
        unsafe {
            let head = i / row_len;
            let group = heads_q / heads_kv;
            let b = head / heads_q;
            let hq = head % heads_q;
            let src_head = b * heads_kv + hq / group;
            *dst.add(i) = *src.add(src_head * row_len + i % row_len);
        }
    }

    /// The padding mask of a bidirectional attention: for the head of a batch, a score past
    /// the valid length of that batch is `-inf`, and a row that is itself past the valid
    /// length keeps only its diagonal. `score` is `[batches·heads][t][t]` f16 in place.
    ///
    /// # Safety
    /// `score` is valid for `batches * heads * t * t` f16 values and `valid` for `batches`
    /// i32 values (each at most `t`). One thread per score value.
    #[kernel]
    pub unsafe fn attn_pad_mask_f16(score: *mut f16, valid: *const i32, t: usize, heads: usize, batches: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= batches * heads * t * t {
            return;
        }
        // The score tensor holds `batches * heads * t * t` values; `heads` counts one batch.
        // SAFETY: the caller launches one thread per value of the whole tensor.
        unsafe {
            let row = (i / t) % t; // the query position
            let col = i % t; // the key position
            let bh = i / (t * t);
            let b = bh / heads;
            let valid_b = *valid.add(b) as usize;
            let keep = if row < valid_b { col < valid_b } else { col == row };
            if !keep {
                *score.add(i) = f16::from_bits(0xFC00); // -inf in f16
            }
        }
    }

    /// `dst[b][h][t] = src[(b·t + t)][h·d .. h·d + d]`: the row-major projection output into
    /// the head layout of the attention. The source row is `src_stride` values wide, so the
    /// fused QKV projection can hand one block of its row (P3).
    ///
    /// # Safety
    /// `src` is valid for `batches * t * src_stride` f16 values from its first column `h·d`,
    /// which needs `heads * d <= src_stride`, and `dst` for `n = batches * t * heads * d`
    /// values. They do not overlap. One thread per value, and a thread at or past `n` returns.
    #[kernel]
    pub unsafe fn to_heads_f16(
        src: *const f16,
        dst: *mut f16,
        src_stride: usize,
        t: u32,
        n: usize,
        total_d: u32,
        total_magic: u32,
        total_shift: u32,
        td_d: u32,
        td_magic: u32,
        td_shift: u32,
        d_d: u32,
        d_magic: u32,
        d_shift: u32,
    ) {
        let i = thread::index_1d().get() as usize;
        // The grid is rounded up to a whole block, so this guard owns the tail.
        if i >= n {
            return;
        }
        let iu = i as u32;
        let b = fast_div(iu, total_magic, total_shift);
        let rest = iu - b * total_d;
        let h = fast_div(rest, td_magic, td_shift);
        let in_head = rest - h * td_d;
        let pos = fast_div(in_head, d_magic, d_shift);
        let col = in_head - pos * d_d;
        // SAFETY: the source row (b·t + pos) and the head column h·d + col are inside src for
        // every i below batches·t·heads·d, and dst has the same size. The magic pairs are
        // checked over the index range by the host op.
        unsafe {
            let src_row = b as usize * t as usize + pos as usize;
            *dst.add(i) = *src.add(src_row * src_stride + h as usize * d_d as usize + col as usize);
        }
    }

    /// The inverse of `to_heads_f16`.
    ///
    /// # Safety
    /// As `to_heads_f16`.
    #[kernel]
    pub unsafe fn from_heads_f16(
        src: *const f16,
        dst: *mut f16,
        t: u32,
        heads: u32,
        n: usize,
        total_d: u32,
        total_magic: u32,
        total_shift: u32,
        td_d: u32,
        td_magic: u32,
        td_shift: u32,
        d_d: u32,
        d_magic: u32,
        d_shift: u32,
    ) {
        let i = thread::index_1d().get() as usize;
        // The grid is rounded up to a whole block, so this guard owns the tail.
        if i >= n {
            return;
        }
        let iu = i as u32;
        let b = fast_div(iu, total_magic, total_shift);
        let rest = iu - b * total_d;
        let h = fast_div(rest, td_magic, td_shift);
        let in_head = rest - h * td_d;
        let pos = fast_div(in_head, d_magic, d_shift);
        let col = in_head - pos * d_d;
        // SAFETY: as `to_heads_f16`, with the two pointers swapped. The magic pairs are checked
        // over the index range by the host op.
        unsafe {
            let dst_row = b as usize * t as usize + pos as usize;
            *dst.add(dst_row * heads as usize * d_d as usize + h as usize * d_d as usize + col as usize) = *src.add(i);
        }
    }

    // ---- Attention (lesson 5: docs/cuda-lessons/05-attention.md) ----

    /// Flash attention: online softmax, K and V tiles in shared memory, no score matrix in
    /// DRAM. One block owns `FLASH_BR` query rows of one head. Thread `t` owns dimension `t`
    /// of every row and key `t` of each score tile.
    ///
    /// # Safety
    /// `q`, `k`, `v` and `out` are `[heads, seq, 64]` f16. The grid is
    /// `(seq / FLASH_BR rounded up, heads)` and each block has 64 threads.
    #[kernel]
    pub unsafe fn flash_attn_f16(q: *const f16, k: *const f16, v: *const f16, out: *mut f16, seq: usize, scale: f32) {
        static mut SQ: SharedArray<f16, { FLASH_BR * FLASH_D }> = SharedArray::UNINIT;
        static mut SK: SharedArray<f16, { FLASH_BK * FLASH_LD }> = SharedArray::UNINIT;
        static mut SV: SharedArray<f16, { FLASH_BK * FLASH_LD }> = SharedArray::UNINIT;
        static mut SP: SharedArray<f32, { FLASH_BR * FLASH_BK }> = SharedArray::UNINIT;
        let t = thread::threadIdx_x() as usize;
        let head = thread::blockIdx_y() as usize;
        let row0 = thread::blockIdx_x() as usize * FLASH_BR;
        let head_base = head * seq * FLASH_D;
        // The q rows of this block go to shared memory: every score needs all 64 dimensions.
        let mut i = t;
        while i < FLASH_BR * FLASH_D {
            let r = i / FLASH_D;
            let dd = i % FLASH_D;
            // A row past the end of the sequence keeps q = 0, so its scores stay finite.
            // SAFETY: the guard keeps the read inside q.
            unsafe {
                SQ[i] = if row0 + r < seq { *q.add(head_base + (row0 + r) * FLASH_D + dd) } else { 0.0f32 as f16 };
            }
            i += FLASH_D;
        }
        let mut acc = [0.0f32; FLASH_BR]; // this thread's dimension, one slot per row
        let mut m = [f32::NEG_INFINITY; FLASH_BR]; // the running maximum of each row
        let mut l = [0.0f32; FLASH_BR]; // the running sum of the exponents
        thread::sync_threads();
        let mut k0 = 0;
        while k0 < seq {
            let n = if seq - k0 < FLASH_BK { seq - k0 } else { FLASH_BK };
            // Load the K and V tiles. Consecutive threads read consecutive elements.
            let mut i = t;
            while i < n * FLASH_D {
                let jj = i / FLASH_D;
                let dd = i % FLASH_D;
                let src = head_base + (k0 + jj) * FLASH_D + dd;
                // SAFETY: k0 + jj < seq and dd < 64, so both reads are inside the tensors.
                unsafe {
                    SK[jj * FLASH_LD + dd] = *k.add(src);
                    SV[jj * FLASH_LD + dd] = *v.add(src);
                }
                i += FLASH_D;
            }
            thread::sync_threads();
            // Thread `t` scores key `t` against all the rows of the block. A thread past the
            // last key of this tile keeps -inf, so its exponent is 0 and it adds nothing.
            let mut s = [f32::NEG_INFINITY; FLASH_BR];
            if t < n {
                let mut r = 0;
                while r < FLASH_BR {
                    // Four partial sums: one dependent chain of 64 adds would wait on every
                    // shared-memory load (lesson 5 measures this).
                    let mut dot0 = 0.0f32;
                    let mut dot1 = 0.0f32;
                    let mut dot2 = 0.0f32;
                    let mut dot3 = 0.0f32;
                    let mut dd = 0;
                    while dd < FLASH_D {
                        // SAFETY: r < FLASH_BR, dd + 3 < 64 and t < n, all inside the tiles.
                        unsafe {
                            dot0 += (SQ[r * FLASH_D + dd] as f32) * (SK[t * FLASH_LD + dd] as f32);
                            dot1 += (SQ[r * FLASH_D + dd + 1] as f32) * (SK[t * FLASH_LD + dd + 1] as f32);
                            dot2 += (SQ[r * FLASH_D + dd + 2] as f32) * (SK[t * FLASH_LD + dd + 2] as f32);
                            dot3 += (SQ[r * FLASH_D + dd + 3] as f32) * (SK[t * FLASH_LD + dd + 3] as f32);
                        }
                        dd += 4;
                    }
                    s[r] = (dot0 + dot1 + dot2 + dot3) * scale;
                    r += 1;
                }
            }
            // Online softmax for every row: the new maximum, the rescale, the new terms.
            let tile_max = pair_max8(s);
            let mut m_new = [0.0f32; FLASH_BR];
            let mut corr = [0.0f32; FLASH_BR];
            let mut p = [0.0f32; FLASH_BR];
            let mut r = 0;
            while r < FLASH_BR {
                m_new[r] = if tile_max[r] > m[r] { tile_max[r] } else { m[r] };
                corr[r] = libm::expf(m[r] - m_new[r]);
                p[r] = libm::expf(s[r] - m_new[r]);
                r += 1;
            }
            let sums = pair_sum8(p);
            r = 0;
            while r < FLASH_BR {
                l[r] = l[r] * corr[r] + sums[r];
                m[r] = m_new[r];
                r += 1;
            }
            if t < n {
                let mut r = 0;
                while r < FLASH_BR {
                    // SAFETY: r < FLASH_BR and t < n, so the slot is inside SP.
                    unsafe { SP[r * FLASH_BK + t] = p[r] };
                    r += 1;
                }
            }
            thread::sync_threads();
            // Thread `t` owns dimension `t`: rescale the accumulator, then add the tile.
            let mut r = 0;
            while r < FLASH_BR {
                // Four partial sums again, for the same reason.
                let mut a0 = acc[r] * corr[r];
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                let mut jj = 0;
                while jj + 4 <= n {
                    // SAFETY: r < FLASH_BR, jj + 3 < n and t < 64, all inside the tiles.
                    unsafe {
                        a0 += (SP[r * FLASH_BK + jj]) * (SV[jj * FLASH_LD + t] as f32);
                        a1 += (SP[r * FLASH_BK + jj + 1]) * (SV[(jj + 1) * FLASH_LD + t] as f32);
                        a2 += (SP[r * FLASH_BK + jj + 2]) * (SV[(jj + 2) * FLASH_LD + t] as f32);
                        a3 += (SP[r * FLASH_BK + jj + 3]) * (SV[(jj + 3) * FLASH_LD + t] as f32);
                    }
                    jj += 4;
                }
                while jj < n {
                    // The last tile of a short sequence leaves 0 to 3 keys for this loop.
                    // SAFETY: jj < n and t < 64, inside the tiles.
                    a0 += (unsafe { SP[r * FLASH_BK + jj] }) * (unsafe { SV[jj * FLASH_LD + t] } as f32);
                    jj += 1;
                }
                acc[r] = a0 + a1 + a2 + a3;
                r += 1;
            }
            thread::sync_threads();
            k0 += FLASH_BK;
        }
        // Store the rows that exist.
        let mut r = 0;
        while r < FLASH_BR {
            if row0 + r < seq {
                let inv = 1.0 / l[r];
                // SAFETY: row0 + r < seq and t < 64, so the write is inside `out`.
                unsafe { *out.add(head_base + (row0 + r) * FLASH_D + t) = (acc[r] * inv) as f16 };
            }
            r += 1;
        }
    }

    /// `[seq, heads * 64]` to `[heads, seq, 64]`: one element per thread.
    ///
    /// # Safety
    /// `x` is `[seq, heads * 64]`, `y` is `[heads, seq, 64]`, and `n == seq * heads * 64`.
    #[kernel]
    pub unsafe fn split_heads_f16(x: *const f16, y: *mut f16, seq: usize, heads: usize, n: usize) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        let d = i % FLASH_D;
        let s = (i / FLASH_D) % seq;
        let h = i / (FLASH_D * seq);
        // SAFETY: both indices are inside their tensors: i < n, and h, s, d come from i.
        unsafe { *y.add(i) = *x.add(s * heads * FLASH_D + h * FLASH_D + d) };
    }

    /// `[heads, seq, 64]` to `[seq, heads * 64]`: the inverse of `split_heads_f16`.
    ///
    /// # Safety
    /// As `split_heads_f16`, with the two tensors swapped.
    #[kernel]
    pub unsafe fn merge_heads_f16(y: *const f16, x: *mut f16, seq: usize, heads: usize, n: usize) {
        let i = thread::index_1d().get();
        if i >= n {
            return;
        }
        let d = i % FLASH_D;
        let s = (i / FLASH_D) % seq;
        let h = i / (FLASH_D * seq);
        // SAFETY: as in `split_heads_f16`.
        unsafe { *x.add(s * heads * FLASH_D + h * FLASH_D + d) = *y.add(i) };
    }

    // ---- conv1d with kernel size 3 and padding 1 (lesson 6: docs/cuda-lessons/06-conv1d.md) ----
    // y[co][t] = sum over ci and k of w[co][ci][k] * x[ci][t * stride + k - 1]
    // An input index outside 0..t_in reads as zero (the padding).

    /// The direct form: one thread for each output `y[co][t]`, which adds `3 * c_in` products.
    ///
    /// # Safety
    /// `x` is valid for `c_in * t_in`, `w` for `c_out * c_in * 3`, `y` for `c_out * t_out`,
    /// and `y` overlaps neither.
    #[kernel]
    pub unsafe fn conv1d_k3_direct_f16(
        x: *const f16,
        w: *const f16,
        y: *mut f16,
        c_in: usize,
        t_in: usize,
        c_out: usize,
        t_out: usize,
        stride: usize,
    ) {
        let i = thread::index_1d().get();
        if i >= c_out * t_out {
            return;
        }
        let (co, t) = (i / t_out, i % t_out);
        let mut s = 0.0f32;
        let mut ci = 0;
        while ci < c_in {
            let mut k = 0;
            while k < 3 {
                // `t * stride + k` is the padded index. Index 0 and t_in + 1 are padding.
                let p = t * stride + k;
                if p >= 1 && p <= t_in {
                    // SAFETY: co < c_out, ci < c_in, k < 3, and p - 1 < t_in.
                    unsafe { s += *w.add((co * c_in + ci) * 3 + k) as f32 * *x.add(ci * t_in + p - 1) as f32 };
                }
                k += 1;
            }
            ci += 1;
        }
        // SAFETY: i < c_out * t_out, and one thread writes each output.
        unsafe { *y.add(i) = s as f16 };
    }

    /// The im2col step: `col[ci * 3 + k][t] = x[ci][t * stride + k - 1]` (zero for padding).
    /// Then `y = w · col` is one GEMM, because `w` `[c_out, c_in, 3]` is already the matrix
    /// `[c_out, c_in * 3]` in memory.
    ///
    /// # Safety
    /// `x` is valid for `c_in * t_in`, `col` for `c_in * 3 * t_out`, and they do not overlap.
    #[kernel]
    pub unsafe fn im2col_k3_f16(x: *const f16, col: *mut f16, c_in: usize, t_in: usize, t_out: usize, stride: usize) {
        let i = thread::index_1d().get();
        if i >= c_in * 3 * t_out {
            return;
        }
        let (r, t) = (i / t_out, i % t_out);
        let (ci, k) = (r / 3, r % 3);
        let p = t * stride + k;
        // SAFETY: ci < c_in, and p - 1 < t_in in the branch that reads.
        let v = if p >= 1 && p <= t_in { unsafe { *x.add(ci * t_in + p - 1) } } else { 0.0 as f16 };
        // SAFETY: i < c_in * 3 * t_out, one thread for each element.
        unsafe { *col.add(i) = v };
    }

    /// As `im2col_k3_f16`, but `x` is time first: `[t_in, c_in]`, so
    /// `col[ci * 3 + k][t] = x[t * stride + k - 1][ci]`. The Whisper conv2 reads conv1's
    /// output in this layout.
    ///
    /// # Safety
    /// As `im2col_k3_f16`.
    #[kernel]
    pub unsafe fn im2col_k3_tc_f16(x: *const f16, col: *mut f16, c_in: usize, t_in: usize, t_out: usize, stride: usize) {
        let i = thread::index_1d().get();
        if i >= c_in * 3 * t_out {
            return;
        }
        let (r, t) = (i / t_out, i % t_out);
        let (ci, k) = (r / 3, r % 3);
        let p = t * stride + k;
        // SAFETY: ci < c_in, and p - 1 < t_in in the branch that reads.
        let v = if p >= 1 && p <= t_in { unsafe { *x.add((p - 1) * c_in + ci) } } else { 0.0 as f16 };
        // SAFETY: i < c_in * 3 * t_out, one thread for each element.
        unsafe { *col.add(i) = v };
    }

    // ---- Tensor cores: mma.sync.m16n8k8 (lessons 4 and 5) ----
    // For lane l: g = l / 4 (the group, 0..7) and t = l % 4 (the thread in the group).
    // A pair of f16 values packs into one u32, the lower column in the low 16 bits.
    //   A (16 x 8, row-major):    a[0] = A[g][2t, 2t+1]     a[1] = A[g+8][2t, 2t+1]
    //   B (8 x 8, column-major):  b    = B[2t, 2t+1][g]
    //   C, D (16 x 8, f32):       c[0], c[1] = C[g][2t, 2t+1]   c[2], c[3] = C[g+8][2t, 2t+1]

    /// Two f16 values in one `u32`, `lo` in the low 16 bits.
    #[device]
    pub fn pack_h2(lo: f16, hi: f16) -> u32 {
        lo.to_bits() as u32 | ((hi.to_bits() as u32) << 16)
    }

    /// The fragment probe: one warp computes `D [16, 8] = A [16, 8] · B [8, 8]` with one
    /// `mma.sync.m16n8k8`. Each lane reads its fragment values from global memory by the
    /// table above, so a wrong table gives a wrong result. A and B are row-major.
    ///
    /// # Safety
    /// One block of exactly 32 threads. `a` is valid for 128 values, `b` for 64, `d` for 128.
    #[kernel]
    pub unsafe fn mma_probe_f16(a: *const f16, b: *const f16, d: *mut f32) {
        let lane = thread::threadIdx_x() as usize;
        let (g, t) = (lane / 4, lane % 4);
        // SAFETY: g < 8 and 2t + 1 < 8, so every index is inside A (16 x 8) and B (8 x 8).
        // All 32 lanes reach the mma call: there is no branch before it.
        unsafe {
            let fa = [
                pack_h2(*a.add(g * 8 + 2 * t), *a.add(g * 8 + 2 * t + 1)),
                pack_h2(*a.add((g + 8) * 8 + 2 * t), *a.add((g + 8) * 8 + 2 * t + 1)),
            ];
            // B is row-major in memory: B[k][n] = b[k * 8 + n]. The fragment wants column g.
            let fb = pack_h2(*b.add(2 * t * 8 + g), *b.add((2 * t + 1) * 8 + g));
            let c = cuda_device::wmma::mma_m16n8k8_f32_f16([0.0; 4], fa, fb);
            *d.add(g * 8 + 2 * t) = c[0];
            *d.add(g * 8 + 2 * t + 1) = c[1];
            *d.add((g + 8) * 8 + 2 * t) = c[2];
            *d.add((g + 8) * 8 + 2 * t + 1) = c[3];
        }
    }

    /// The tensor-core GEMM (lesson 4): row-major `C [m, n] = A [m, k] · B [k, n]`, f16 in
    /// and out, f32 accumulate, with `mma.sync.m16n8k8`.
    ///
    /// One block of `TC_THREADS` (4 warps) computes a `TC_BM x TC_BN` tile of C. The 4 warps
    /// are 2 x 2, and each warp computes 32 x 32: 2 row tiles of 16 times 4 column tiles of 8,
    /// so 8 accumulators of 4 f32 registers. For each k step of `TC_BK`, the block copies an
    /// A tile and a B tile to shared memory (zeros past the edges), then each warp loads its
    /// fragments with `ldmatrix` and runs 4 x 8 `mma` calls.
    ///
    /// # Safety
    /// `a` is valid for `m * k`, `b` for `k * n`, `c` for `m * n`, and `c` overlaps neither.
    /// The grid is `(ceil(n / TC_BN), ceil(m / TC_BM))` with `TC_THREADS` threads.
    #[kernel]
    pub unsafe fn gemm_tc_f16(m: u32, n: u32, k: u32, a: *const f16, b: *const f16, c: *mut f16) {
        static mut SA: SharedArray<f16, { TC_BM * TC_LDA }, 16> = SharedArray::UNINIT;
        static mut SB: SharedArray<f16, { TC_BK * TC_LDB }, 16> = SharedArray::UNINIT;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let (wm, wn) = ((tid / 32) / 2, (tid / 32) % 2);
        let bm0 = thread::blockIdx_y() as usize * TC_BM;
        let bn0 = thread::blockIdx_x() as usize * TC_BN;
        // SAFETY: as_raw_mut_ptr makes the pointers from `&raw mut` without a Rust reference to
        // the statics, so the threads of the block do not hold overlapping `&mut` references.
        // Each thread writes a different part, and the barriers order the reads after the writes.
        let (sa, sb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut SA), SharedArray::as_raw_mut_ptr(&raw mut SB)) };

        let mut acc = [[0.0f32; 4]; 8];
        let mut k0 = 0;
        while k0 < k {
            // Copy the tiles. Neighbor threads read neighbor columns (coalesced).
            let mut i = tid;
            while i < TC_BM * TC_BK {
                let (r, col) = (i / TC_BK, i % TC_BK);
                let (gr, gc) = (bm0 + r, k0 + col);
                // SAFETY: the read is inside A (checked), the write is inside SA.
                unsafe { *sa.add(r * TC_LDA + col) = if gr < m && gc < k { *a.add(gr * k + gc) } else { 0.0 as f16 } };
                i += TC_THREADS as usize;
            }
            let mut i = tid;
            while i < TC_BK * TC_BN {
                let (r, col) = (i / TC_BN, i % TC_BN);
                let (gr, gc) = (k0 + r, bn0 + col);
                // SAFETY: the read is inside B (checked), the write is inside SB.
                unsafe { *sb.add(r * TC_LDB + col) = if gr < k && gc < n { *b.add(gr * n + gc) } else { 0.0 as f16 } };
                i += TC_THREADS as usize;
            }
            thread::sync_threads();

            let mut ks = 0;
            while ks < TC_BK {
                // A fragments: ldmatrix.x2. Lanes 0-15 give the 16 row addresses of a 16 x 8
                // tile (rows 0-7 make the first 8 x 8 matrix, rows 8-15 the second). Lanes
                // 16-31 repeat them: on sm_75 every lane must give a valid address.
                let mut fa = [[0u32; 2]; 2];
                let mut mi = 0;
                while mi < 2 {
                    let row = wm * 32 + mi * 16 + (lane % 16);
                    // SAFETY: row < TC_BM and ks + 8 <= TC_BK, so the 16-byte row is inside
                    // SA. Every lane reaches this call.
                    fa[mi] = unsafe { cuda_device::wmma::ldmatrix_x2(sa.add(row * TC_LDA + ks) as *const u32) };
                    mi += 1;
                }
                // B fragments: ldmatrix.x4.trans loads four 8 x 8 matrices: lanes 8j..8j+7 give
                // the k rows of column tile j. .trans gives each lane B[2t, 2t+1][g].
                let krow = ks + (lane % 8);
                let col = wn * 32 + (lane / 8) * 8;
                // SAFETY: krow < TC_BK and col + 8 <= TC_BN, so the row is inside SB.
                let fb = unsafe { cuda_device::wmma::ldmatrix_x4_trans(sb.add(krow * TC_LDB + col) as *const u32) };
                let mut mi = 0;
                while mi < 2 {
                    let mut ni = 0;
                    while ni < 4 {
                        // SAFETY: all 32 lanes run this call with their own fragments.
                        acc[mi * 4 + ni] = unsafe { cuda_device::wmma::mma_m16n8k8_f32_f16(acc[mi * 4 + ni], fa[mi], fb[ni]) };
                        ni += 1;
                    }
                    mi += 1;
                }
                ks += 8;
            }
            // The next copy overwrites the tiles: wait until every warp is done with them.
            thread::sync_threads();
            k0 += TC_BK;
        }

        // Write C by the accumulator layout: c[0], c[1] at row g, c[2], c[3] at row g + 8.
        let (g, t) = (lane / 4, lane % 4);
        let mut mi = 0;
        while mi < 2 {
            let mut ni = 0;
            while ni < 4 {
                let r0 = bm0 + wm * 32 + mi * 16 + g;
                let c0 = bn0 + wn * 32 + ni * 8 + 2 * t;
                let v = acc[mi * 4 + ni];
                let mut h = 0;
                while h < 2 {
                    let r = r0 + h * 8;
                    let mut j = 0;
                    while j < 2 {
                        if r < m && c0 + j < n {
                            // SAFETY: inside C (checked), and each output has one owner lane.
                            unsafe { *c.add(r * n + c0 + j) = v[h * 2 + j] as f16 };
                        }
                        j += 1;
                    }
                    h += 1;
                }
                ni += 1;
            }
            mi += 1;
        }
    }

    /// 8 f16 values of a row from global memory, as four `u32`: one 16-byte load when the
    /// whole chunk is inside the row and 16-byte aligned, else 8 checked 2-byte loads (zeros
    /// past the edge). `row_ok` is false for a row past the matrix.
    ///
    /// # Safety
    /// For `row_ok`, `p` points at element `col` of a row that holds `cols` values.
    #[device]
    pub unsafe fn load_chunk8(p: *const f16, row_ok: bool, col: usize, cols: usize) -> Q16 {
        if row_ok && col + 8 <= cols && (p as usize) % 16 == 0 {
            // SAFETY: the 8 values are inside the row, and the address is 16-byte aligned.
            return unsafe { *(p as *const Q16) };
        }
        let mut h = [0.0 as f16; 8];
        let mut j = 0;
        while j < 8 {
            if row_ok && col + j < cols {
                // SAFETY: col + j < cols, inside the row.
                h[j] = unsafe { *p.add(j) };
            }
            j += 1;
        }
        Q16([pack_h2(h[0], h[1]), pack_h2(h[2], h[3]), pack_h2(h[4], h[5]), pack_h2(h[6], h[7])])
    }

    /// `gemm_tc_f16` with two changes for lesson 4, one at a time:
    /// - the tile copy reads 16 bytes (8 halfs) per load (`load_chunk8`), not 2 bytes;
    /// - with `prefetch != 0`, the loads of the next k tile go into registers before the
    ///   mma loop, so they are in flight while the tensor cores work on the current tile.
    ///
    /// # Safety
    /// As `gemm_tc_f16`.
    #[kernel]
    pub unsafe fn gemm_tc2_f16(m: u32, n: u32, k: u32, a: *const f16, b: *const f16, c: *mut f16, prefetch: u32) {
        static mut SA2: SharedArray<f16, { TC_BM * TC_LDA }, 16> = SharedArray::UNINIT;
        static mut SB2: SharedArray<f16, { TC_BK * TC_LDB }, 16> = SharedArray::UNINIT;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let (wm, wn) = ((tid / 32) / 2, (tid / 32) % 2);
        let bm0 = thread::blockIdx_y() as usize * TC_BM;
        let bn0 = thread::blockIdx_x() as usize * TC_BN;
        // SAFETY: as_raw_mut_ptr makes the pointers from `&raw mut` without a Rust reference to
        // the statics, so the threads of the block do not hold overlapping `&mut` references.
        // Each thread writes a different part, and the barriers order the reads after the writes.
        let (sa, sb) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut SA2), SharedArray::as_raw_mut_ptr(&raw mut SB2)) };
        // Each thread copies 2 chunks of A (64 rows x 4 chunks) and 2 of B (32 rows x 8 chunks).
        let a_chunk = |q: usize, k0: usize| -> Q16 {
            let (r, c8) = (q / 4, (q % 4) * 8);
            let (gr, gc) = (bm0 + r, k0 + c8);
            // SAFETY: load_chunk8 reads only inside row gr of A, and only when gr < m.
            unsafe { load_chunk8(a.wrapping_add(gr * k + gc), gr < m, gc, k) }
        };
        let b_chunk = |q: usize, k0: usize| -> Q16 {
            let (r, c8) = (q / 8, (q % 8) * 8);
            let (gr, gc) = (k0 + r, bn0 + c8);
            // SAFETY: load_chunk8 reads only inside row gr of B, and only when gr < k.
            unsafe { load_chunk8(b.wrapping_add(gr * n + gc), gr < k, gc, n) }
        };
        let (q0, q1) = (tid, tid + TC_THREADS as usize);
        let mut ra = [a_chunk(q0, 0), a_chunk(q1, 0)];
        let mut rb = [b_chunk(q0, 0), b_chunk(q1, 0)];

        let mut acc = [[0.0f32; 4]; 8];
        let mut k0 = 0;
        while k0 < k {
            if prefetch == 0 && k0 > 0 {
                ra = [a_chunk(q0, k0), a_chunk(q1, k0)];
                rb = [b_chunk(q0, k0), b_chunk(q1, k0)];
            }
            // Registers to shared memory, 16 bytes per store. The row strides are multiples
            // of 16 bytes, and each chunk starts at a multiple of 8 halfs.
            let mut i = 0;
            while i < 2 {
                let q = tid + i * TC_THREADS as usize;
                // SAFETY: the A chunk (row q / 4) and the B chunk (row q / 8) are inside SA2
                // and SB2, 16-byte aligned.
                unsafe {
                    *(sa.add((q / 4) * TC_LDA + (q % 4) * 8) as *mut Q16) = ra[i];
                    *(sb.add((q / 8) * TC_LDB + (q % 8) * 8) as *mut Q16) = rb[i];
                }
                i += 1;
            }
            thread::sync_threads();
            if prefetch != 0 && k0 + TC_BK < k {
                // The next tile: these loads run while the mma loop below works.
                ra = [a_chunk(q0, k0 + TC_BK), a_chunk(q1, k0 + TC_BK)];
                rb = [b_chunk(q0, k0 + TC_BK), b_chunk(q1, k0 + TC_BK)];
            }

            let mut ks = 0;
            while ks < TC_BK {
                let mut fa = [[0u32; 2]; 2];
                let mut mi = 0;
                while mi < 2 {
                    let row = wm * 32 + mi * 16 + (lane % 16);
                    // SAFETY: as in `gemm_tc_f16`.
                    fa[mi] = unsafe { cuda_device::wmma::ldmatrix_x2(sa.add(row * TC_LDA + ks) as *const u32) };
                    mi += 1;
                }
                let krow = ks + (lane % 8);
                let col = wn * 32 + (lane / 8) * 8;
                // SAFETY: as in `gemm_tc_f16`.
                let fb = unsafe { cuda_device::wmma::ldmatrix_x4_trans(sb.add(krow * TC_LDB + col) as *const u32) };
                let mut mi = 0;
                while mi < 2 {
                    let mut ni = 0;
                    while ni < 4 {
                        // SAFETY: all 32 lanes run this call with their own fragments.
                        acc[mi * 4 + ni] = unsafe { cuda_device::wmma::mma_m16n8k8_f32_f16(acc[mi * 4 + ni], fa[mi], fb[ni]) };
                        ni += 1;
                    }
                    mi += 1;
                }
                ks += 8;
            }
            thread::sync_threads();
            k0 += TC_BK;
        }

        let (g, t) = (lane / 4, lane % 4);
        let mut mi = 0;
        while mi < 2 {
            let mut ni = 0;
            while ni < 4 {
                let r0 = bm0 + wm * 32 + mi * 16 + g;
                let c0 = bn0 + wn * 32 + ni * 8 + 2 * t;
                let v = acc[mi * 4 + ni];
                let mut h = 0;
                while h < 2 {
                    let r = r0 + h * 8;
                    let mut j = 0;
                    while j < 2 {
                        if r < m && c0 + j < n {
                            // SAFETY: inside C (checked), and each output has one owner lane.
                            unsafe { *c.add(r * n + c0 + j) = v[h * 2 + j] as f16 };
                        }
                        j += 1;
                    }
                    h += 1;
                }
                ni += 1;
            }
            mi += 1;
        }
    }

    /// 8 int8 values of a W row as f16, as one 16-byte value: the tile load of `gemm_w8a16_*`.
    ///
    /// The int8 codes are in -127..=127, and every whole number up to 2048 is exact in f16, so
    /// this conversion adds no error. The only error of the int8 path is the rounding of the
    /// weight itself, done once at load time.
    ///
    /// # Safety
    /// For `row_ok`, `p` points at element `col` of a row that holds `cols` values.
    #[device]
    pub unsafe fn w8_chunk8(p: *const i8, row_ok: bool, col: usize, cols: usize) -> Q16 {
        let mut b = [0i8; 8];
        if row_ok && col + 8 <= cols && (p as usize) % 8 == 0 {
            // SAFETY: the 8 codes are inside the row, and the address is 8-byte aligned.
            let raw = unsafe { *(p as *const u64) };
            let mut j = 0;
            while j < 8 {
                b[j] = (raw >> (8 * j)) as u8 as i8;
                j += 1;
            }
        } else {
            let mut j = 0;
            while j < 8 {
                if row_ok && col + j < cols {
                    // SAFETY: col + j < cols, inside the row.
                    b[j] = unsafe { *p.add(j) };
                }
                j += 1;
            }
        }
        Q16([
            pack_h2(b[0] as f16, b[1] as f16),
            pack_h2(b[2] as f16, b[3] as f16),
            pack_h2(b[4] as f16, b[5] as f16),
            pack_h2(b[6] as f16, b[7] as f16),
        ])
    }

    /// The weight-only int8 GEMM: row-major `C [m, n] = alpha · A [m, k] · Dᵀ + beta · C`, with
    /// `A` f16, the int8 codes `W [n, k]` and one f16 scale per output channel `S [n]`.
    ///
    /// The kernel is `gemm_tc2_f16` with two changes:
    /// - the B tile is built from the int8 codes (`w8_chunk8`). The codes keep their `[n, k]`
    ///   order in shared memory, so the copy reads 8 codes and writes one 16-byte row, and
    ///   `ldmatrix.trans` turns the tile into the fragment of `k x n`;
    /// - the per-channel scale goes on the f32 accumulator in the epilogue, so the codes enter
    ///   the tensor cores unchanged and the correction is exact.
    ///
    /// The row of `W` is one output channel, so a row's codes are contiguous in `k`: the tile
    /// copy reads 8 of them at a time and the global traffic is half of an f16 matrix.
    ///
    /// # Safety
    /// `a` is valid for `m * k` f16, `w` for `n * k` i8, `s` for `n` f16, `c` for `m * n` f16,
    /// and `c` overlaps none of them. The grid is `(ceil(n / TC_BN), ceil(m / TC_BM))` with
    /// `TC_THREADS` threads.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_w8a16_f16(m: u32, n: u32, k: u32, a: *const f16, w: *const i8, s: *const f16, c: *mut f16, alpha: f32, beta: f32) {
        static mut SA3: SharedArray<f16, { TC_BM * TC_LDA }, 16> = SharedArray::UNINIT;
        static mut SW3: SharedArray<f16, { TC_BN * TC_LDW }, 16> = SharedArray::UNINIT;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let (wm, wn) = ((tid / 32) / 2, (tid / 32) % 2);
        let bm0 = thread::blockIdx_y() as usize * TC_BM;
        let bn0 = thread::blockIdx_x() as usize * TC_BN;
        // SAFETY: as in `gemm_tc_f16`.
        let (sa, sw) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut SA3), SharedArray::as_raw_mut_ptr(&raw mut SW3)) };
        // Each thread copies 2 chunks of A (64 rows x 4 chunks) and 2 of W (64 rows x 4 chunks).
        let a_chunk = |q: usize, k0: usize| -> Q16 {
            let (r, c8) = (q / 4, (q % 4) * 8);
            let (gr, gc) = (bm0 + r, k0 + c8);
            // SAFETY: load_chunk8 reads only inside row gr of A, and only when gr < m.
            unsafe { load_chunk8(a.wrapping_add(gr * k + gc), gr < m, gc, k) }
        };
        let w_chunk = |q: usize, k0: usize| -> Q16 {
            let (r, c8) = (q / 4, (q % 4) * 8);
            let (gr, gc) = (bn0 + r, k0 + c8);
            // SAFETY: w8_chunk8 reads only inside row gr of W, and only when gr < n.
            unsafe { w8_chunk8(w.wrapping_add(gr * k + gc), gr < n, gc, k) }
        };
        let (q0, q1) = (tid, tid + TC_THREADS as usize);
        let mut ra = [a_chunk(q0, 0), a_chunk(q1, 0)];
        let mut rw = [w_chunk(q0, 0), w_chunk(q1, 0)];

        let mut acc = [[0.0f32; 4]; 8];
        let mut k0 = 0;
        while k0 < k {
            let mut i = 0;
            while i < 2 {
                let q = tid + i * TC_THREADS as usize;
                // SAFETY: the two chunks are inside SA3 and SW3, 16-byte aligned.
                unsafe {
                    *(sa.add((q / 4) * TC_LDA + (q % 4) * 8) as *mut Q16) = ra[i];
                    *(sw.add((q / 4) * TC_LDW + (q % 4) * 8) as *mut Q16) = rw[i];
                }
                i += 1;
            }
            thread::sync_threads();
            if k0 + TC_BK < k {
                // The next tile: these loads run while the mma loop below works.
                ra = [a_chunk(q0, k0 + TC_BK), a_chunk(q1, k0 + TC_BK)];
                rw = [w_chunk(q0, k0 + TC_BK), w_chunk(q1, k0 + TC_BK)];
            }

            let mut ks = 0;
            while ks < TC_BK {
                let mut fa = [[0u32; 2]; 2];
                let mut mi = 0;
                while mi < 2 {
                    let row = wm * 32 + mi * 16 + (lane % 16);
                    // SAFETY: as in `gemm_tc_f16`.
                    fa[mi] = unsafe { cuda_device::wmma::ldmatrix_x2(sa.add(row * TC_LDA + ks) as *const u32) };
                    mi += 1;
                }
                // The W tile is `[n, k]`; the four 8-row groups of the warp are the four n
                // column tiles, and the transpose gives the `k x n` fragment of `mma`.
                let nrow = wn * 32 + (lane / 8) * 8 + (lane % 8);
                let fb = unsafe { cuda_device::wmma::ldmatrix_x4(sw.add(nrow * TC_LDW + ks) as *const u32) };
                let mut mi = 0;
                while mi < 2 {
                    let mut ni = 0;
                    while ni < 4 {
                        // SAFETY: all 32 lanes run this call with their own fragments.
                        acc[mi * 4 + ni] = unsafe { cuda_device::wmma::mma_m16n8k8_f32_f16(acc[mi * 4 + ni], fa[mi], fb[ni]) };
                        ni += 1;
                    }
                    mi += 1;
                }
                ks += 8;
            }
            thread::sync_threads();
            k0 += TC_BK;
        }

        // The epilogue, by the accumulator layout: c[0], c[1] at row g, c[2], c[3] at row g + 8.
        let (g, t) = (lane / 4, lane % 4);
        let mut mi = 0;
        while mi < 2 {
            let mut ni = 0;
            while ni < 4 {
                let r0 = bm0 + wm * 32 + mi * 16 + g;
                let c0 = bn0 + wn * 32 + ni * 8 + 2 * t;
                let v = acc[mi * 4 + ni];
                let mut h = 0;
                while h < 2 {
                    let r = r0 + h * 8;
                    let mut j = 0;
                    while j < 2 {
                        let col = c0 + j;
                        if r < m && col < n {
                            // SAFETY: inside C (checked), inside S (col < n), and each output has
                            // one owner lane.
                            let scaled = unsafe { v[h * 2 + j] * (*s.add(col) as f32) * alpha };
                            unsafe {
                                let old = if beta == 0.0 { 0.0 } else { *c.add(r * n + col) as f32 };
                                *c.add(r * n + col) = (scaled + beta * old) as f16;
                            }
                        }
                        j += 1;
                    }
                    h += 1;
                }
                ni += 1;
            }
            mi += 1;
        }
    }

    /// `gemm_w8a16_f16` into an f32 output, for a projection accumulated into the residual
    /// stream. Same tile loads and mma; only the epilogue differs.
    ///
    /// # Safety
    /// As `gemm_w8a16_f16`, with `c` valid for `m * n` f32.
    #[kernel]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_w8a16_f32(m: u32, n: u32, k: u32, a: *const f16, w: *const i8, s: *const f16, c: *mut f32, alpha: f32, beta: f32) {
        static mut SA4: SharedArray<f16, { TC_BM * TC_LDA }, 16> = SharedArray::UNINIT;
        static mut SW4: SharedArray<f16, { TC_BN * TC_LDW }, 16> = SharedArray::UNINIT;
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let (wm, wn) = ((tid / 32) / 2, (tid / 32) % 2);
        let bm0 = thread::blockIdx_y() as usize * TC_BM;
        let bn0 = thread::blockIdx_x() as usize * TC_BN;
        // SAFETY: as in `gemm_w8a16_f16`.
        let (sa, sw) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut SA4), SharedArray::as_raw_mut_ptr(&raw mut SW4)) };
        let a_chunk = |q: usize, k0: usize| -> Q16 {
            let (r, c8) = (q / 4, (q % 4) * 8);
            let (gr, gc) = (bm0 + r, k0 + c8);
            unsafe { load_chunk8(a.wrapping_add(gr * k + gc), gr < m, gc, k) }
        };
        let w_chunk = |q: usize, k0: usize| -> Q16 {
            let (r, c8) = (q / 4, (q % 4) * 8);
            let (gr, gc) = (bn0 + r, k0 + c8);
            unsafe { w8_chunk8(w.wrapping_add(gr * k + gc), gr < n, gc, k) }
        };
        let (q0, q1) = (tid, tid + TC_THREADS as usize);
        let mut ra = [a_chunk(q0, 0), a_chunk(q1, 0)];
        let mut rw = [w_chunk(q0, 0), w_chunk(q1, 0)];

        let mut acc = [[0.0f32; 4]; 8];
        let mut k0 = 0;
        while k0 < k {
            let mut i = 0;
            while i < 2 {
                let q = tid + i * TC_THREADS as usize;
                // SAFETY: as in `gemm_w8a16_f16`.
                unsafe {
                    *(sa.add((q / 4) * TC_LDA + (q % 4) * 8) as *mut Q16) = ra[i];
                    *(sw.add((q / 4) * TC_LDW + (q % 4) * 8) as *mut Q16) = rw[i];
                }
                i += 1;
            }
            thread::sync_threads();
            if k0 + TC_BK < k {
                ra = [a_chunk(q0, k0 + TC_BK), a_chunk(q1, k0 + TC_BK)];
                rw = [w_chunk(q0, k0 + TC_BK), w_chunk(q1, k0 + TC_BK)];
            }

            let mut ks = 0;
            while ks < TC_BK {
                let mut fa = [[0u32; 2]; 2];
                let mut mi = 0;
                while mi < 2 {
                    let row = wm * 32 + mi * 16 + (lane % 16);
                    fa[mi] = unsafe { cuda_device::wmma::ldmatrix_x2(sa.add(row * TC_LDA + ks) as *const u32) };
                    mi += 1;
                }
                let nrow = wn * 32 + (lane / 8) * 8 + (lane % 8);
                let fb = unsafe { cuda_device::wmma::ldmatrix_x4(sw.add(nrow * TC_LDW + ks) as *const u32) };
                let mut mi = 0;
                while mi < 2 {
                    let mut ni = 0;
                    while ni < 4 {
                        acc[mi * 4 + ni] = unsafe { cuda_device::wmma::mma_m16n8k8_f32_f16(acc[mi * 4 + ni], fa[mi], fb[ni]) };
                        ni += 1;
                    }
                    mi += 1;
                }
                ks += 8;
            }
            thread::sync_threads();
            k0 += TC_BK;
        }

        let (g, t) = (lane / 4, lane % 4);
        let mut mi = 0;
        while mi < 2 {
            let mut ni = 0;
            while ni < 4 {
                let r0 = bm0 + wm * 32 + mi * 16 + g;
                let c0 = bn0 + wn * 32 + ni * 8 + 2 * t;
                let v = acc[mi * 4 + ni];
                let mut h = 0;
                while h < 2 {
                    let r = r0 + h * 8;
                    let mut j = 0;
                    while j < 2 {
                        let col = c0 + j;
                        if r < m && col < n {
                            // SAFETY: inside C (checked), inside S (col < n), one owner lane.
                            let scaled = unsafe { v[h * 2 + j] * (*s.add(col) as f32) * alpha };
                            unsafe {
                                let old = if beta == 0.0 { 0.0 } else { *c.add(r * n + col) };
                                *c.add(r * n + col) = scaled + beta * old;
                            }
                        }
                        j += 1;
                    }
                    h += 1;
                }
                ni += 1;
            }
            mi += 1;
        }
    }

    /// Flash attention on tensor cores (lesson 5): `out = softmax(scale · Q·Kᵀ) · V` for one
    /// head per `blockIdx.y`, with head size 64.
    ///
    /// One block of `FTC_THREADS` (4 warps) takes `FTC_ROWS` query rows, 16 per warp. Each warp
    /// keeps its Q slice as 8 A fragments in registers. For each tile of `FTC_KEYS` keys:
    /// 1. the block copies the K and V tiles to shared memory (zeros past `seq`);
    /// 2. `S = Q·Kᵀ` with mma: K rows are keys, so a plain `ldmatrix_x4` gives the B fragment;
    /// 3. the online softmax on the S registers: a row lives in the 4 lanes of a group, so
    ///    its max and its sum take two `shuffle_xor` steps (1 and 2);
    /// 4. `O += P·V` with mma: the S accumulator layout (rows g, g+8, columns 2t, 2t+1) is the
    ///    A fragment layout, so P goes from the S registers straight into A fragments. V uses
    ///    `ldmatrix_x4_trans`.
    ///
    /// # Safety
    /// `q`, `k`, `v`, `out` are `[heads, seq, 64]`, and `out` overlaps none of the others.
    /// The grid is `(ceil(seq / FTC_ROWS), heads)` with `FTC_THREADS` threads.
    #[kernel]
    pub unsafe fn flash_attn_tc_f16(q: *const f16, k: *const f16, v: *const f16, out: *mut f16, seq: usize, scale: f32) {
        static mut SK3: SharedArray<f16, { FTC_KEYS * FTC_LD }, 16> = SharedArray::UNINIT;
        static mut SV3: SharedArray<f16, { FTC_KEYS * FTC_LD }, 16> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let (g, t) = (lane / 4, lane % 4);
        let base = thread::blockIdx_y() as usize * seq * FLASH_D;
        let row0 = thread::blockIdx_x() as usize * FTC_ROWS + (tid / 32) * 16;
        // SAFETY: as_raw_mut_ptr makes the pointers from `&raw mut` without a Rust reference to
        // the statics, so the threads of the block do not hold overlapping `&mut` references.
        // Each thread writes a different part, and the barriers order the reads after the writes.
        let (sk, sv) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut SK3), SharedArray::as_raw_mut_ptr(&raw mut SV3)) };

        // 1. This warp's Q slice as A fragments: qa[ks] covers head dims ks*8 .. ks*8+8.
        let mut qa = [[0u32; 2]; 8];
        unroll!(KS in [0, 1, 2, 3, 4, 5, 6, 7] {
            unroll!(H in [0, 1] {
                let r = row0 + g + H * 8;
                let c = KS * 8 + 2 * t;
                if r < seq {
                    // SAFETY: r < seq and c + 1 < 64, inside this head of Q.
                    qa[KS][H] = unsafe { pack_h2(*q.add(base + r * FLASH_D + c), *q.add(base + r * FLASH_D + c + 1)) };
                }
            });
        });

        let mut o = [[0.0f32; 4]; 8];
        // The running max and sum of rows g (index 0) and g + 8 (index 1).
        let mut m = [f32::NEG_INFINITY; 2];
        let mut l = [0.0f32; 2];
        let mut key0 = 0;
        while key0 < seq {
            // 2. Copy the K and V tiles: 64 keys x 8 chunks of 8 halfs, 4 chunks per thread.
            let mut i = 0;
            while i < 4 {
                let qi = tid + i * FTC_THREADS as usize;
                let (r, c8) = (qi / 8, (qi % 8) * 8);
                let key = key0 + r;
                let off = base + key * FLASH_D + c8;
                // SAFETY: load_chunk8 reads only inside row `key` of this head when key < seq.
                // The stores are inside SK3 and SV3, 16-byte aligned.
                unsafe {
                    *(sk.add(r * FTC_LD + c8) as *mut Q16) = load_chunk8(k.wrapping_add(off), key < seq, c8, FLASH_D);
                    *(sv.add(r * FTC_LD + c8) as *mut Q16) = load_chunk8(v.wrapping_add(off), key < seq, c8, FLASH_D);
                }
                i += 1;
            }
            thread::sync_threads();

            // 3. S = Q·Kᵀ: 8 key tiles of 8, each over the 8 head-dim steps.
            let mut s = [[0.0f32; 4]; 8];
            unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
                let kr = NT * 8 + (lane % 8);
                // SAFETY: kr < 64 and the columns stay inside the 64 head dims of the row.
                // Every lane reaches these calls.
                let (b0, b1) = unsafe {
                    (
                        cuda_device::wmma::ldmatrix_x4(sk.add(kr * FTC_LD + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4(sk.add(kr * FTC_LD + 32 + (lane / 8) * 8) as *const u32),
                    )
                };
                unroll!(KS in [0, 1, 2, 3] {
                    // SAFETY: all 32 lanes run these calls with their own fragments.
                    unsafe {
                        s[NT] = cuda_device::wmma::mma_m16n8k8_f32_f16(s[NT], qa[KS], b0[KS]);
                        s[NT] = cuda_device::wmma::mma_m16n8k8_f32_f16(s[NT], qa[KS + 4], b1[KS]);
                    }
                });
            });

            // 4. The online softmax, per row half H (row g + 8H).
            unroll!(H in [0, 1] {
                let mut mx = f32::NEG_INFINITY;
                unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
                    unroll!(JJ in [0, 1] {
                        let key = key0 + NT * 8 + 2 * t + JJ;
                        let val = if key < seq { s[NT][2 * H + JJ] * scale } else { f32::NEG_INFINITY };
                        s[NT][2 * H + JJ] = val;
                        mx = mx.max(val);
                    });
                });
                mx = mx.max(f32::from_bits(warp::shuffle_xor(mx.to_bits(), 1)));
                mx = mx.max(f32::from_bits(warp::shuffle_xor(mx.to_bits(), 2)));
                let m_new = m[H].max(mx);
                // exp(-inf) = 0: the first tile drops the empty start values.
                let alpha = libm::expf(m[H] - m_new);
                let mut sum = 0.0f32;
                unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
                    unroll!(JJ in [0, 1] {
                        let p = libm::expf(s[NT][2 * H + JJ] - m_new);
                        s[NT][2 * H + JJ] = p;
                        sum += p;
                    });
                });
                sum += f32::from_bits(warp::shuffle_xor(sum.to_bits(), 1));
                sum += f32::from_bits(warp::shuffle_xor(sum.to_bits(), 2));
                l[H] = l[H] * alpha + sum;
                m[H] = m_new;
                unroll!(DT in [0, 1, 2, 3, 4, 5, 6, 7] {
                    o[DT][2 * H] *= alpha;
                    o[DT][2 * H + 1] *= alpha;
                });
            });

            // 5. O += P·V. Key tile NT is one k step: P from the S registers is its A fragment.
            unroll!(NT in [0, 1, 2, 3, 4, 5, 6, 7] {
                let pa = [pack_h2(s[NT][0] as f16, s[NT][1] as f16), pack_h2(s[NT][2] as f16, s[NT][3] as f16)];
                let vr = NT * 8 + (lane % 8);
                // SAFETY: vr < 64 and the columns stay inside the row. Every lane reaches these.
                let (vb0, vb1) = unsafe {
                    (
                        cuda_device::wmma::ldmatrix_x4_trans(sv.add(vr * FTC_LD + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4_trans(sv.add(vr * FTC_LD + 32 + (lane / 8) * 8) as *const u32),
                    )
                };
                unroll!(DT in [0, 1, 2, 3] {
                    // SAFETY: all 32 lanes run these calls with their own fragments.
                    unsafe {
                        o[DT] = cuda_device::wmma::mma_m16n8k8_f32_f16(o[DT], pa, vb0[DT]);
                        o[DT + 4] = cuda_device::wmma::mma_m16n8k8_f32_f16(o[DT + 4], pa, vb1[DT]);
                    }
                });
            });
            // The next copy overwrites the tiles: wait until every warp is done with them.
            thread::sync_threads();
            key0 += FTC_KEYS;
        }

        // Write O / l: rows g and g + 8, head dims DT*8 + 2t and + 1.
        unroll!(H in [0, 1] {
            let r = row0 + g + H * 8;
            if r < seq {
                let inv = float::rcp_approx_ftz_f32(l[H]);
                unroll!(DT in [0, 1, 2, 3, 4, 5, 6, 7] {
                    let c = DT * 8 + 2 * t;
                    // SAFETY: r < seq and c + 1 < 64, and each output has one owner lane.
                    unsafe {
                        *out.add(base + r * FLASH_D + c) = (o[DT][2 * H] * inv) as f16;
                        *out.add(base + r * FLASH_D + c + 1) = (o[DT][2 * H + 1] * inv) as f16;
                    }
                });
            }
        });
    }

    /// Flash attention on tensor cores for a head width of 128 (lesson 13): `out =
    /// softmax(scale · Q·Kᵀ) · V` with no mask. One head of Q per `blockIdx.y`, one batch per
    /// `blockIdx.z`, and `FT8_ROWS` query rows per block, 16 per warp. The contraction of a
    /// head is 16 k steps of 8 (not 4), so each warp keeps 16 Q fragments.
    ///
    /// For each tile of `FT8_KEYS` keys: the block copies K and V to shared memory (zeros past
    /// `seq`), `S = Q·Kᵀ` with mma, the online softmax on the S registers, and `O += P·V`.
    ///
    /// # Safety
    /// `q` and `out` are `[batches, heads, seq, 128]` f16, `k` and `v` are
    /// `[batches, kv_heads, seq, 128]`, `heads % kv_heads == 0`, and `out` overlaps none of the
    /// others. The grid is `(ceil(seq / FT8_ROWS), heads, batches)` with `FT8_THREADS` threads.
    #[kernel]
    pub unsafe fn flash_attn_tc128_f16(
        q: *const f16,
        k: *const f16,
        v: *const f16,
        out: *mut f16,
        seq: usize,
        heads: usize,
        kv_heads: usize,
        scale: f32,
    ) {
        static mut SK8: SharedArray<f16, { FT8_KEYS * FT8_LD }, 16> = SharedArray::UNINIT;
        static mut SV8: SharedArray<f16, { FT8_KEYS * FT8_LD }, 16> = SharedArray::UNINIT;
        let tid = thread::threadIdx_x() as usize;
        let lane = tid % 32;
        let (g, tt) = (lane / 4, lane % 4);
        let head = thread::blockIdx_y() as usize;
        let batch = thread::blockIdx_z() as usize;
        let kv_head = head / (heads / kv_heads);
        let q_base = (batch * heads + head) * seq * FT8_D;
        let kv_base = (batch * kv_heads + kv_head) * seq * FT8_D;
        let row0 = thread::blockIdx_x() as usize * FT8_ROWS + (tid / 32) * 16;
        // SAFETY: as in `flash_attn_tc_f16`: the pointers come from `&raw mut`, each thread
        // writes a different slot, and the barriers order the reads after the writes.
        let (sk, sv) = unsafe { (SharedArray::as_raw_mut_ptr(&raw mut SK8), SharedArray::as_raw_mut_ptr(&raw mut SV8)) };

        // 1. This warp's Q slice as A fragments: qa[ks] covers head dims ks*8 .. ks*8+8.
        let mut qa = [[0u32; 2]; 16];
        unroll!(KS in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            unroll!(H in [0, 1] {
                let r = row0 + g + H * 8;
                let c = KS * 8 + 2 * tt;
                if r < seq {
                    // SAFETY: r < seq and c + 1 < 128, inside this head of Q.
                    qa[KS][H] = unsafe { pack_h2(*q.add(q_base + r * FT8_D + c), *q.add(q_base + r * FT8_D + c + 1)) };
                }
            });
        });

        let mut o = [[0.0f32; 4]; 16];
        // The running max and sum of rows g (index 0) and g + 8 (index 1).
        let mut m = [f32::NEG_INFINITY; 2];
        let mut l = [0.0f32; 2];
        let chunks = FT8_D / 8; // 16 chunks of 8 halfs per row
        let per_thread = FT8_KEYS * chunks / FT8_THREADS as usize;
        let mut key0 = 0;
        while key0 < seq {
            // 2. Copy the K and V tiles: `per_thread` chunks of 8 halfs each.
            let mut i = 0;
            while i < per_thread {
                let qi = tid + i * FT8_THREADS as usize;
                let (r, c8) = (qi / chunks, (qi % chunks) * 8);
                let key = key0 + r;
                let off = kv_base + key * FT8_D + c8;
                // SAFETY: load_chunk8 reads only inside row `key` of this head when key < seq.
                // The stores are inside SK8 and SV8, 16-byte aligned.
                unsafe {
                    *(sk.add(r * FT8_LD + c8) as *mut Q16) = load_chunk8(k.wrapping_add(off), key < seq, c8, FT8_D);
                    *(sv.add(r * FT8_LD + c8) as *mut Q16) = load_chunk8(v.wrapping_add(off), key < seq, c8, FT8_D);
                }
                i += 1;
            }
            thread::sync_threads();

            // 3. S = Q·Kᵀ: FT8_KEYS / 8 key tiles of 8, each over the 16 head-dim steps.
            let mut s = [[0.0f32; 4]; FT8_KEYS / 8];
            unroll!(NT in [0, 1] {
                let kr = NT * 8 + (lane % 8);
                // SAFETY: kr < FT8_KEYS and the columns stay inside the 128 head dims of the row.
                // Every lane reaches these calls.
                let (b0, b1, b2, b3) = unsafe {
                    (
                        cuda_device::wmma::ldmatrix_x4(sk.add(kr * FT8_LD + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4(sk.add(kr * FT8_LD + 32 + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4(sk.add(kr * FT8_LD + 64 + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4(sk.add(kr * FT8_LD + 96 + (lane / 8) * 8) as *const u32),
                    )
                };
                unroll!(KS in [0, 1, 2, 3] {
                    // SAFETY: all 32 lanes run these calls with their own fragments.
                    unsafe {
                        s[NT] = cuda_device::wmma::mma_m16n8k8_f32_f16(s[NT], qa[KS], b0[KS]);
                        s[NT] = cuda_device::wmma::mma_m16n8k8_f32_f16(s[NT], qa[KS + 4], b1[KS]);
                        s[NT] = cuda_device::wmma::mma_m16n8k8_f32_f16(s[NT], qa[KS + 8], b2[KS]);
                        s[NT] = cuda_device::wmma::mma_m16n8k8_f32_f16(s[NT], qa[KS + 12], b3[KS]);
                    }
                });
            });

            // 4. The online softmax, per row half H (row g + 8H).
            unroll!(H in [0, 1] {
                let mut mx = f32::NEG_INFINITY;
                unroll!(NT in [0, 1] {
                    unroll!(JJ in [0, 1] {
                        let key = key0 + NT * 8 + 2 * tt + JJ;
                        let val = if key < seq { s[NT][2 * H + JJ] * scale } else { f32::NEG_INFINITY };
                        s[NT][2 * H + JJ] = val;
                        mx = mx.max(val);
                    });
                });
                mx = mx.max(f32::from_bits(warp::shuffle_xor(mx.to_bits(), 1)));
                mx = mx.max(f32::from_bits(warp::shuffle_xor(mx.to_bits(), 2)));
                let m_new = m[H].max(mx);
                // exp(-inf) = 0: the first tile drops the empty start values.
                let alpha = libm::expf(m[H] - m_new);
                let mut sum = 0.0f32;
                unroll!(NT in [0, 1] {
                    unroll!(JJ in [0, 1] {
                        let p = libm::expf(s[NT][2 * H + JJ] - m_new);
                        s[NT][2 * H + JJ] = p;
                        sum += p;
                    });
                });
                sum += f32::from_bits(warp::shuffle_xor(sum.to_bits(), 1));
                sum += f32::from_bits(warp::shuffle_xor(sum.to_bits(), 2));
                l[H] = l[H] * alpha + sum;
                m[H] = m_new;
                unroll!(DT in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                    o[DT][2 * H] *= alpha;
                    o[DT][2 * H + 1] *= alpha;
                });
            });

            // 5. O += P·V. Key tile NT is one k step: P from the S registers is its A fragment.
            unroll!(NT in [0, 1] {
                let pa = [pack_h2(s[NT][0] as f16, s[NT][1] as f16), pack_h2(s[NT][2] as f16, s[NT][3] as f16)];
                let vr = NT * 8 + (lane % 8);
                // SAFETY: vr < FT8_KEYS and the columns stay inside the row. Every lane reaches these.
                let (vb0, vb1, vb2, vb3) = unsafe {
                    (
                        cuda_device::wmma::ldmatrix_x4_trans(sv.add(vr * FT8_LD + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4_trans(sv.add(vr * FT8_LD + 32 + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4_trans(sv.add(vr * FT8_LD + 64 + (lane / 8) * 8) as *const u32),
                        cuda_device::wmma::ldmatrix_x4_trans(sv.add(vr * FT8_LD + 96 + (lane / 8) * 8) as *const u32),
                    )
                };
                unroll!(DT in [0, 1, 2, 3] {
                    // SAFETY: all 32 lanes run these calls with their own fragments.
                    unsafe {
                        o[DT] = cuda_device::wmma::mma_m16n8k8_f32_f16(o[DT], pa, vb0[DT]);
                        o[DT + 4] = cuda_device::wmma::mma_m16n8k8_f32_f16(o[DT + 4], pa, vb1[DT]);
                        o[DT + 8] = cuda_device::wmma::mma_m16n8k8_f32_f16(o[DT + 8], pa, vb2[DT]);
                        o[DT + 12] = cuda_device::wmma::mma_m16n8k8_f32_f16(o[DT + 12], pa, vb3[DT]);
                    }
                });
            });
            // The next copy overwrites the tiles: wait until every warp is done with them.
            thread::sync_threads();
            key0 += FT8_KEYS;
        }

        // Write O / l: rows g and g + 8, head dims DT*8 + 2t and + 1.
        unroll!(H in [0, 1] {
            let r = row0 + g + H * 8;
            if r < seq {
                let inv = float::rcp_approx_ftz_f32(l[H]);
                unroll!(DT in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
                    let c = DT * 8 + 2 * tt;
                    // SAFETY: r < seq and c + 1 < 128, and each output has one owner lane.
                    unsafe {
                        *out.add(q_base + r * FT8_D + c) = (o[DT][2 * H] * inv) as f16;
                        *out.add(q_base + r * FT8_D + c + 1) = (o[DT][2 * H + 1] * inv) as f16;
                    }
                });
            }
        });
    }

    // ---- The Higgs audio decoder (Phase 3) ----

    /// Gather one 64-value codebook row per frame and quantizer into `[codebooks·dim, t]`.
    /// The eight blocks of `table` hold one codebook each, in quantizer order. The output is
    /// channels-first, so every GEMM that follows can use two plain `Op::N` operands.
    ///
    /// # Safety
    /// `ids` has `codebooks·t` values, each in `0..codes`. `table` has `codebooks·codes·dim`
    /// values and `out` has `t·codebooks·dim`. The three do not overlap.
    #[kernel]
    pub unsafe fn rvq_gather_f16(ids: *const i32, table: *const f16, out: *mut f16, t: usize, codebooks: usize, codes: usize, dim: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= t * codebooks * dim {
            return;
        }
        let pos = i % t;
        let d = i / t;
        let k = d % dim;
        let q = d / dim;
        // SAFETY: the host checks every token id against `codes` before this launch.
        let id = unsafe { *ids.add(q * t + pos) } as usize;
        // SAFETY: q < codebooks, id < codes and k < dim, so the index is inside `table`.
        unsafe { *out.add(i) = *table.add((q * codes + id) * dim + k) };
    }

    /// Copy one F16 tensor into another of the same element count.
    ///
    /// # Safety
    /// `src` and `dst` each have `n` values and do not overlap.
    #[kernel]
    pub unsafe fn copy_f16(src: *const f16, dst: *mut f16, n: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        // SAFETY: i < n in both tensors, which do not overlap.
        unsafe { *dst.add(i) = *src.add(i) };
    }

    /// Build the im2col matrix of a kernel-7 convolution with dilation `d` and padding `3d`.
    ///
    /// `x` is `[cin, t]` and `cols` is `[cin·7, t]`. The grid is `(cin, 7, ceil(t/256))`, so a
    /// thread needs no integer division to find its channel and kernel offset.
    ///
    /// # Safety
    /// `x` has `cin·t` values and `cols` has `cin·7·t`. They do not overlap.
    #[kernel]
    pub unsafe fn conv1d_im2col_k7_f16(x: *const f16, cols: *mut f16, t: usize, dilation: usize) {
        let ci = thread::blockIdx_x() as usize;
        let j = thread::blockIdx_y() as usize;
        let pos = (thread::blockIdx_z() as usize) * 256 + thread::threadIdx_x() as usize;
        if pos >= t {
            return;
        }
        let centered = j as isize - 3;
        let src = pos as isize + centered * dilation as isize;
        // SAFETY: the destination index is inside `cols`. The source is read only when its
        // index is inside row `ci` of `x`.
        unsafe {
            *cols.add((ci * 7 + j) * t + pos) = if src >= 0 && src < t as isize { *x.add(ci * t + src as usize) } else { 0.0 as f16 };
        }
    }

    /// Depthwise position convolution of HuBERT: one output per channel and time step.
    ///
    /// `x` is `[channels, time]` F16, `w` is `[channels, channels/groups, kernel]` F16,
    /// `bias` is `[channels]` F16, and `out` is `[channels, time]` F16. One output channel
    /// sums the 48 input channels of its group over the kernel taps. The bias is added before
    /// the exact GELU. The kernel width is even, so the model drops the last output.
    ///
    /// # Safety
    /// `x` has `channels·time` values, `w` has `channels·(channels/groups)·kernel`, `bias`
    /// has `channels`, and `out` has `channels·time`. They do not overlap.
    #[kernel]
    pub unsafe fn posconv_depthwise_f16(
        x: *const f16,
        w: *const f16,
        bias: *const f16,
        out: *mut f16,
        channels: usize,
        time: usize,
        per_group: usize,
        kernel: usize,
        pad: usize,
    ) {
        let c = thread::blockIdx_x() as usize;
        let p = (thread::blockIdx_y() as usize) * 256 + thread::threadIdx_x() as usize;
        if c >= channels || p >= time {
            return;
        }
        let group = c / per_group;
        let mut acc = 0.0f32;
        let mut wi = 0;
        while wi < per_group {
            let ic = group * per_group + wi;
            let mut k = 0;
            while k < kernel {
                let src = p + k;
                if src >= pad && src - pad < time {
                    // SAFETY: source and weight indices are inside their tensors.
                    let v = unsafe { *x.add(ic * time + src - pad) } as f32;
                    let g = unsafe { *w.add((c * per_group + wi) * kernel + k) } as f32;
                    acc += v * g;
                }
                k += 1;
            }
            wi += 1;
        }
        // The bias is added before the GELU. HuBERT uses the exact erf GELU.
        // SAFETY: c < channels, so the bias exists.
        let y = gelu(acc + unsafe { *bias.add(c) } as f32);
        // SAFETY: p < time, so the output index is inside row `c`.
        unsafe { *out.add(c * time + p) = y as f16 };
    }

    /// Generic Conv1d im2col: `cols[(ic·k + j)·tout + p] = x[ic, p·stride - pad + j·dilation]`.
    ///
    /// `x` is `[cin, t]`, `cols` is `[cin·k, tout]`. The grid is `(cin, k, ceil(tout/256))`, so a
    /// thread needs no integer division. Out-of-range source positions read zero.
    ///
    /// # Safety
    /// `x` has `cin·t` values and `cols` has `cin·k·tout`. They do not overlap.
    #[kernel]
    pub unsafe fn conv1d_im2col_gen_f16(
        x: *const f16,
        cols: *mut f16,
        t: usize,
        tout: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) {
        let ic = thread::blockIdx_x() as usize;
        let j = thread::blockIdx_y() as usize;
        let p = (thread::blockIdx_z() as usize) * 256 + thread::threadIdx_x() as usize;
        if p >= tout {
            return;
        }
        let base = p * stride;
        let src = base + j * dilation;
        // SAFETY: the destination is inside `cols`. The source is read only when its index is
        // inside row `ic` of `x`.
        unsafe {
            *cols.add((ic * k + j) * tout + p) = if src >= pad && src - pad < t { *x.add(ic * t + src - pad) } else { 0.0 as f16 };
        }
    }

    /// F32 version of `conv1d_im2col_gen_f16`, for the F32 DAC acoustic encoder.
    ///
    /// # Safety
    /// `x` has `cin·t` values and `cols` has `cin·k·tout`. They do not overlap.
    #[kernel]
    pub unsafe fn conv1d_im2col_gen_f32(
        x: *const f32,
        cols: *mut f32,
        t: usize,
        tout: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
    ) {
        let ic = thread::blockIdx_x() as usize;
        let j = thread::blockIdx_y() as usize;
        let p = (thread::blockIdx_z() as usize) * 256 + thread::threadIdx_x() as usize;
        if p >= tout {
            return;
        }
        let src = p * stride + j * dilation;
        // SAFETY: the destination is inside `cols`. The source is read only when its index is
        // inside row `ic` of `x`.
        unsafe {
            *cols.add((ic * k + j) * tout + p) = if src >= pad && src - pad < t { *x.add(ic * t + src - pad) } else { 0.0f32 };
        }
    }

    /// Per-channel GroupNorm over time with one group per channel, then GELU.
    ///
    /// `x` is `[channels, time]` F16. `weight` and `bias` are F32 with one value per channel.
    /// The block covers one channel and reduces the whole time axis in two passes.
    ///
    /// # Safety
    /// `x` has `channels·time` values; `weight` and `bias` have `channels`. They do not overlap.
    #[kernel]
    pub unsafe fn groupnorm_gelu_f16(x: *mut f16, weight: *const f32, bias: *const f32, channels: usize, time: usize, eps: f32) {
        static mut SUMS: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SQS: SharedArray<f32, 8> = SharedArray::UNINIT;
        let c = thread::blockIdx_x() as usize;
        let tid = thread::threadIdx_x() as usize;
        if c >= channels {
            return;
        }
        let base = c * time;
        let mut sum = 0.0f32;
        let mut sq = 0.0f32;
        let mut p = tid;
        while p < time {
            // SAFETY: p < time, so the index is inside row `c` of `x`.
            let v = unsafe { *x.add(base + p) } as f32;
            sum += v;
            sq += v * v;
            p += 256;
        }
        let wsum = warp::reduce_sum_f32(sum);
        let wsq = warp::reduce_sum_f32(sq);
        if warp::lane_id() == 0 {
            // SAFETY: one warp per slot, and the block has exactly 256 threads.
            unsafe {
                SUMS[tid / 32] = wsum;
                SQS[tid / 32] = wsq;
            }
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut total_sq = 0.0f32;
        let mut i = 0;
        while i < 8 {
            // SAFETY: the barrier above separates these reads from the writes.
            unsafe {
                total += SUMS[i];
                total_sq += SQS[i];
            }
            i += 1;
        }
        let mean = total / time as f32;
        let var = (total_sq / time as f32 - mean * mean).max(0.0);
        let inv = 1.0 / (var + eps).sqrt();
        // SAFETY: c < channels, so the affine values exist.
        let (g, b) = unsafe { (*weight.add(c), *bias.add(c)) };
        let mut p = tid;
        while p < time {
            // SAFETY: p < time, so the index is inside row `c` of `x`.
            unsafe {
                let v = (*x.add(base + p) as f32 - mean) * inv;
                *x.add(base + p) = gelu(v * g + b) as f16;
            }
            p += 256;
        }
    }

    /// Scatter the input of a transposed convolution into its im2col matrix.
    ///
    /// `x` is `[cin, t]`, `up` is `[cin·2·stride, lout]`, and output index `o = t·stride + k - pad`.
    /// `up` must be zeroed before this kernel. The grid is `(cin, 2·stride, ceil(t/256))`.
    ///
    /// # Safety
    /// `x` has `cin·t` values and `up` has `cin·2·stride·lout`. They do not overlap.
    #[kernel]
    pub unsafe fn conv_transpose_scatter_f16(x: *const f16, up: *mut f16, t: usize, stride: usize, pad: usize, lout: usize) {
        let ci = thread::blockIdx_x() as usize;
        let k = thread::blockIdx_y() as usize;
        let pos = (thread::blockIdx_z() as usize) * 256 + thread::threadIdx_x() as usize;
        if pos >= t {
            return;
        }
        let o = pos * stride + k;
        // SAFETY: the source index is inside row `ci` of `x`. The destination is written only
        // when `o >= pad` and `o - pad` is inside `lout`.
        unsafe {
            if o >= pad && o - pad < lout {
                *up.add((ci * 2 * stride + k) * lout + o - pad) = *x.add(ci * t + pos);
            }
        }
    }

    /// In-place Snake activation: `x = x + (alpha + 1e-9)^-1 · sin(alpha·x)^2`.
    ///
    /// `x` is `[rows, cols]` F16 and `alpha` is one F32 value per column. The sine and the sum
    /// run in F32; the result is rounded once on write.
    ///
    /// # Safety
    /// `x` has `n` values and `alpha` has `cols`. They do not overlap.
    #[kernel]
    pub unsafe fn snake_f16(x: *mut f16, alpha: *const f32, n: u32, col_magic: u32, col_shift: u32) {
        let i = thread::index_1d().get() as u32;
        if i >= n {
            return;
        }
        let row = fast_div(i, col_magic, col_shift) as usize;
        // SAFETY: i < n, so the two reads stay inside `x` and `alpha`.
        let (v, a) = unsafe { (*x.add(i as usize) as f32, *alpha.add(row)) };
        let s = cuda_device::float::sin_approx_f32(a * v);
        // SAFETY: this thread owns output element i.
        unsafe { *x.add(i as usize) = (v + s * s / (a + 1.0e-9f32)) as f16 };
    }

    /// In-place Snake activation in F32: `x = x + (alpha + 1e-9)^-1 · sin(alpha·x)^2`.
    ///
    /// `x` is `[rows, cols]` F32 and `alpha` is one F32 value per row. This is the DAC encoder
    /// path, which stays F32 because F16 rounding there changes the RVQ code.
    ///
    /// # Safety
    /// `x` has `n` values and `alpha` has `cols`. They do not overlap.
    #[kernel]
    pub unsafe fn snake_f32(x: *mut f32, alpha: *const f32, n: u32, col_magic: u32, col_shift: u32) {
        let i = thread::index_1d().get() as u32;
        if i >= n {
            return;
        }
        let row = fast_div(i, col_magic, col_shift) as usize;
        // SAFETY: i < n, so the two reads stay inside `x` and `alpha`.
        let (v, a) = unsafe { (*x.add(i as usize), *alpha.add(row)) };
        let s = cuda_device::float::sin_approx_f32(a * v);
        // SAFETY: this thread owns output element i.
        unsafe { *x.add(i as usize) = v + s * s / (a + 1.0e-9f32) };
    }

    /// Add one F32 bias per row across all columns of a channels-first `[rows, cols]` tensor.
    ///
    /// # Safety
    /// `x` has `rows·cols` values and `bias` has `rows`. They do not overlap.
    #[kernel]
    pub unsafe fn bias_add_rows_f32(x: *mut f32, bias: *const f32, rows: usize, cols: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= rows * cols {
            return;
        }
        // SAFETY: i < rows·cols, so the row index is inside `bias` and the index is inside `x`.
        unsafe { *x.add(i) = *x.add(i) + *bias.add(i / cols) }
    }

    /// Euclidean nearest code for each frame: `argmax(2·h·E - ||E||²)`, lowest index on a tie.
    ///
    /// `h` is `[dim, t]` F16 (one column per frame), `codes` is `[n_codes, dim]` F16, `norms`
    /// is `[n_codes]` F32 with `||E||²`, and `out` is `[t]` I32. One thread per frame.
    ///
    /// # Safety
    /// `h` has `dim·t`, `codes` has `n_codes·dim`, `norms` has `n_codes`, `out` has `t`.
    #[kernel]
    pub unsafe fn nearest_code_f16(
        h: *const f16,
        codes: *const f16,
        norms: *const f32,
        out: *mut i32,
        t: usize,
        dim: usize,
        n_codes: usize,
    ) {
        let i = thread::index_1d().get() as usize;
        if i >= t {
            return;
        }
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        let mut c = 0;
        while c < n_codes {
            let mut dot = 0.0f32;
            let mut d = 0;
            while d < dim {
                // SAFETY: d < dim and c < n_codes, so both indices are inside their tensors.
                dot += unsafe { (*h.add(d * t + i) as f32) * (*codes.add(c * dim + d) as f32) };
                d += 1;
            }
            // SAFETY: c < n_codes, so the norm exists.
            let score = 2.0 * dot - unsafe { *norms.add(c) };
            if score > best_score {
                best_score = score;
                best = c;
            }
            c += 1;
        }
        // SAFETY: i < t, so the output index is inside.
        unsafe { *out.add(i) = best as i32 };
    }

    /// In-place exact GELU on an F16 tensor of any shape.
    ///
    /// # Safety
    /// `x` has `n` values.
    #[kernel]
    pub unsafe fn gelu_f16(x: *mut f16, n: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        // SAFETY: i < n, so the read and the write stay inside `x`.
        unsafe { *x.add(i) = gelu(*x.add(i) as f32) as f16 };
    }

    /// In-place ELU: `x` for `x > 0`, `exp(x) - 1` otherwise.
    ///
    /// # Safety
    /// `x` has `n` values.
    #[kernel]
    pub unsafe fn elu_f16(x: *mut f16, n: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        // SAFETY: i < n, so the read and the write stay inside `x`.
        unsafe {
            let v = *x.add(i) as f32;
            let y = if v > 0.0 { v } else { libm::expf(v) - 1.0 };
            *x.add(i) = y as f16;
        }
    }

    /// Add one F16 bias per column to a time-major `[rows, cols]` tensor in place.
    ///
    /// # Safety
    /// `x` has `rows·cols` values and `bias` has `cols`. They do not overlap.
    #[kernel]
    pub unsafe fn bias_add_cols_f16(x: *mut f16, bias: *const f16, n: usize, cols: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= n {
            return;
        }
        // SAFETY: i < n and i % cols < cols, so both indices are inside their tensors.
        unsafe {
            let b = *bias.add(i % cols) as f32;
            let v = *x.add(i) as f32 + b;
            *x.add(i) = v as f16;
        }
    }

    /// Add one F16 bias per row across all columns of a channels-first `[rows, cols]` tensor.
    ///
    /// # Safety
    /// `x` has `rows·cols` values and `bias` has `rows`. They do not overlap.
    #[kernel]
    pub unsafe fn bias_add_rows_f16(x: *mut f16, bias: *const f16, rows: usize, cols: usize) {
        let i = thread::index_1d().get() as usize;
        if i >= rows * cols {
            return;
        }
        // SAFETY: i < rows·cols, so the row index is inside `bias` and the index is inside `x`.
        unsafe {
            let b = *bias.add(i / cols) as f32;
            let v = *x.add(i) as f32 + b;
            *x.add(i) = v as f16;
        }
    }

    // ---- The log-mel spectrogram (lesson 7: docs/cuda-lessons/07-mel.md) ----    // The steps: frames with a Hann window, the DFT as an f32 GEMM (cuBLAS), the power,
    // the mel projection as a second f32 GEMM (cuBLAS), then log10 and the max over the
    // whole file, then one 3000-frame window clamped, normalized and transposed to f16.

    /// `frames[i][j] = hann[j] * padded[i * hop + j]`, one thread for each frame value.
    ///
    /// # Safety
    /// `frames` is valid for `n_frames * size`, `hann` for `size`, and `padded` for
    /// `(n_frames - 1) * hop + size`. `frames` overlaps neither.
    #[kernel]
    pub unsafe fn mel_frames_f32(padded: *const f32, hann: *const f32, frames: *mut f32, n_frames: usize, size: usize, hop: usize) {
        let i = thread::index_1d().get();
        if i >= n_frames * size {
            return;
        }
        let (f, j) = (i / size, i % size);
        // SAFETY: f < n_frames and j < size, so f * hop + j is inside `padded`.
        unsafe { *frames.add(i) = *hann.add(j) * *padded.add(f * hop + j) };
    }

    /// `power[r][k] = spec[r][k]² + spec[r][bins + k]²` (the real parts first, then the
    /// imaginary parts, in each row of `spec`).
    ///
    /// # Safety
    /// `spec` is valid for `n * 2 * bins`, `power` for `n * bins`, and they do not overlap.
    #[kernel]
    pub unsafe fn power_f32(spec: *const f32, power: *mut f32, n: usize, bins: usize) {
        let i = thread::index_1d().get();
        if i >= n * bins {
            return;
        }
        let (r, k) = (i / bins, i % bins);
        // SAFETY: r < n and k < bins.
        unsafe {
            let re = *spec.add(r * 2 * bins + k);
            let im = *spec.add(r * 2 * bins + bins + k);
            *power.add(i) = re * re + im * im;
        }
    }

    /// Stage 1 of the max: each block takes `LOG_MAX_CHUNK` values, replaces each value
    /// with `log10(max(v, 1e-10))`, and writes the largest result to `partial[block]`.
    ///
    /// # Safety
    /// `x` is valid for `n`, `partial` for the number of blocks. `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn log10_max_f32(x: *mut f32, partial: *mut f32, n: usize) {
        let start = thread::blockIdx_x() as usize * LOG_MAX_CHUNK;
        let end = if start + LOG_MAX_CHUNK < n { start + LOG_MAX_CHUNK } else { n };
        let mut best = f32::NEG_INFINITY;
        let mut i = start + thread::threadIdx_x() as usize;
        while i < end {
            // SAFETY: i < n, and one thread writes each value.
            unsafe {
                let v = libm::log10f(if *x.add(i) > 1e-10 { *x.add(i) } else { 1e-10 });
                *x.add(i) = v;
                best = best.max(v);
            }
            i += ROW_BLOCK as usize;
        }
        let best = block_max(best);
        if thread::threadIdx_x() == 0 {
            // SAFETY: one value for each block.
            unsafe { *partial.add(thread::blockIdx_x() as usize) = best };
        }
    }

    /// Stage 2 of the max: one block reduces `partial` to `out[0]`.
    ///
    /// # Safety
    /// `partial` is valid for `n`, `out` for 1. One block of `ROW_BLOCK` threads.
    #[kernel]
    pub unsafe fn max_f32(partial: *const f32, out: *mut f32, n: usize) {
        let mut best = f32::NEG_INFINITY;
        let mut i = thread::threadIdx_x() as usize;
        while i < n {
            // SAFETY: i < n.
            best = best.max(unsafe { *partial.add(i) });
            i += ROW_BLOCK as usize;
        }
        let best = block_max(best);
        if thread::threadIdx_x() == 0 {
            // SAFETY: `out` has one value.
            unsafe { *out = best };
        }
    }

    /// One window of the normalized mel: `out[b][t] = (max(mel_t[start + t][b], m - 8) + 4) / 4`
    /// with `m = max[0]`, as f16. A frame past `n_len` gets 0.0, as in whisper.cpp.
    /// `mel_t` has frames as rows. `out` has bands as rows (the Whisper layout).
    ///
    /// # Safety
    /// `mel_t` is valid for `n_len * n_mel`, `max` for 1, `out` for `n_mel * w`.
    #[kernel]
    pub unsafe fn mel_window_f16(mel_t: *const f32, max: *const f32, out: *mut f16, n_len: usize, n_mel: usize, start: usize, w: usize) {
        let i = thread::index_1d().get();
        if i >= n_mel * w {
            return;
        }
        let (b, t) = (i / w, i % w);
        // A frame past the end of the mel gets 0.0, the normalized value that whisper.cpp
        // writes there (it clears the encoder input and copies only the frames below n_len).
        // SAFETY: `out` has n_mel * w values and i < n_mel * w. `max` has one value. In the
        // branch that reads `mel_t`, start + t < n_len and b < n_mel.
        unsafe {
            if start + t >= n_len {
                *out.add(i) = 0.0 as f16;
                return;
            }
            let floor = *max - 8.0;
            let v = *mel_t.add((start + t) * n_mel + b);
            let v = if v > floor { v } else { floor };
            *out.add(i) = ((v + 4.0) / 4.0) as f16;
        }
    }
}
