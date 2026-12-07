//! The weight-only int8 GEMM: int8 weights with per-row f16 scales against the f16 product of
//! the same (dequantized) weights.

use half::f16;
use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::check::{Tol, assert_close};
use jeuvoice_gpu::ops::{gemm_w8a16, quantize_rows};
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu};

fn rnd(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

/// `C = A · Wᵀ` in f64 from the dequantized weights, the reference of the kernel.
fn cpu_reference(a: &[f32], codes: &[i8], scales: &[f16], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let s = scales[j].to_f32() as f64;
            let mut sum = 0.0f64;
            for p in 0..k {
                sum += a[i * k + p] as f64 * (codes[j * k + p] as f64 * s);
            }
            c[i * n + j] = sum as f32;
        }
    }
    c
}

/// One int8 GEMM against the f64 reference of the dequantized weights. Returns the largest
/// absolute error.
fn check_shape(gpu: &Gpu, m: usize, n: usize, k: usize, seed: u32) -> f32 {
    let w = rnd(n * k, seed, 0.05);
    let (codes, scales) = quantize_rows(&w, n, k);
    let dequant: Vec<f32> = (0..n * k).map(|i| codes[i] as f32 * scales[i / k].to_f32()).collect();
    let a = rnd(m * k, seed + 1, 0.05);
    let a16: Vec<f16> = a.iter().map(|&v| f16::from_f32(v)).collect();

    let mut plan = ArenaPlan::new();
    let ta = plan.add(DType::F16, &[m, k]);
    let tw = plan.add(DType::I8, &[n, k]);
    let ts = plan.add(DType::F16, &[n]);
    let tc = plan.add(DType::F16, &[m, n]);
    let plan16 = Arena::new(gpu, &plan).unwrap();
    plan16.upload(gpu, &ta, &a16).unwrap();
    plan16.upload(gpu, &tw, &codes).unwrap();
    plan16.upload(gpu, &ts, &scales).unwrap();
    gemm_w8a16(gpu, &plan16, &ta, &tw, &ts, &tc, 1.0, 0.0).unwrap();
    let got: Vec<f32> = plan16.download::<f16>(gpu, &tc).unwrap().iter().map(|v| v.to_f32()).collect();
    let want = cpu_reference(&a16.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), &codes, &scales, m, n, k);
    assert_close(&format!("int8 gemm {m}x{n}x{k}"), &got, &want, Tol { abs: 2e-2, rel: 2e-2 });
    let _ = dequant;
    got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0, f32::max)
}

#[test]
fn the_int8_gemm_matches_the_dequantized_reference() {
    let gpu = Gpu::open(0).unwrap();
    // Sizes that are not multiples of the 64 x 64 tile and of the 32 k step.
    for (m, n, k) in [(1, 1, 1), (3, 5, 7), (16, 8, 8), (17, 33, 17), (67, 129, 96)] {
        let max = check_shape(&gpu, m, n, k, 61);
        eprintln!("{m}x{n}x{k}: max |int8 - f64| = {max:e}");
        assert!(max < 2e-2, "{m}x{n}x{k}: the largest error is {max}");
    }
}

/// The encoder-shaped case against cuBLAS with the same dequantized weights in f16: two kernels,
/// one product. The report prints the largest difference.
#[test]
fn the_int8_gemm_matches_cublas_on_the_dequantized_weights() {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let (m, n, k) = (1500, 1280, 1280);
    let w = rnd(n * k, 62, 0.05);
    let (codes, scales) = quantize_rows(&w, n, k);
    let a = rnd(m * k, 63, 0.05);
    let as16: Vec<f16> = a.iter().map(|&v| f16::from_f32(v)).collect();
    let ws16: Vec<f16> = (0..n * k).map(|i| f16::from_f32(codes[i] as f32 * scales[i / k].to_f32())).collect();

    let mut plan = ArenaPlan::new();
    let ta = plan.add(DType::F16, &[m, k]);
    let tw = plan.add(DType::I8, &[n, k]);
    let ts = plan.add(DType::F16, &[n]);
    let tws = plan.add(DType::F16, &[n, k]);
    let tc = plan.add(DType::F16, &[m, n]);
    let tref = plan.add(DType::F16, &[m, n]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &ta, &as16).unwrap();
    arena.upload(&gpu, &tw, &codes).unwrap();
    arena.upload(&gpu, &ts, &scales).unwrap();
    arena.upload(&gpu, &tws, &ws16).unwrap();
    let (asl, wsl, refsl) = (arena.slice(&ta), arena.slice(&tws), arena.slice(&tref));
    blas.gemm_f16(&gpu, &asl, Op::N, &wsl, Op::T, &refsl, m, n, k, 1.0, 0.0).unwrap();
    gemm_w8a16(&gpu, &arena, &ta, &tw, &ts, &tc, 1.0, 0.0).unwrap();
    let got: Vec<f32> = arena.download::<f16>(&gpu, &tc).unwrap().iter().map(|v| v.to_f32()).collect();
    let want: Vec<f32> = arena.download::<f16>(&gpu, &tref).unwrap().iter().map(|v| v.to_f32()).collect();
    let max = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0, f32::max);
    let mean = got.iter().zip(&want).map(|(g, w)| (g - w).abs() as f64).sum::<f64>() / got.len() as f64;
    let peak = want.iter().map(|v| v.abs()).fold(0.0, f32::max);
    eprintln!("1500x1280x1280: max |int8 - cublas| = {max:e}, mean = {mean:e}, peak |c| = {peak:.3}");
    assert_close("int8 gemm big", &got, &want, Tol { abs: 3e-2, rel: 2e-2 });
}

/// The f32 output with `beta = 1` adds to the tensor it finds, as the residual stream needs.
#[test]
fn the_int8_gemm_adds_into_an_f32_residual() {
    let gpu = Gpu::open(0).unwrap();
    let (m, n, k) = (5, 7, 9);
    let w = rnd(n * k, 64, 0.05);
    let (codes, scales) = quantize_rows(&w, n, k);
    let a = rnd(m * k, 65, 0.05);
    let as16: Vec<f16> = a.iter().map(|&v| f16::from_f32(v)).collect();
    let before = rnd(m * n, 66, 1.0);
    let mut plan = ArenaPlan::new();
    let ta = plan.add(DType::F16, &[m, k]);
    let tw = plan.add(DType::I8, &[n, k]);
    let ts = plan.add(DType::F16, &[n]);
    let tc = plan.add(DType::F32, &[m, n]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &ta, &as16).unwrap();
    arena.upload(&gpu, &tw, &codes).unwrap();
    arena.upload(&gpu, &ts, &scales).unwrap();
    arena.upload(&gpu, &tc, &before).unwrap();
    gemm_w8a16(&gpu, &arena, &ta, &tw, &ts, &tc, 1.0, 1.0).unwrap();
    let got = arena.download::<f32>(&gpu, &tc).unwrap();
    let want = cpu_reference(&as16.iter().map(|v| v.to_f32()).collect::<Vec<_>>(), &codes, &scales, m, n, k);
    for i in 0..m * n {
        let expect = before[i] + want[i];
        assert!((got[i] - expect).abs() < 2e-2, "element {i}: {} against {expect}", got[i]);
    }
}

/// A zero row quantizes to zero codes and a scale of one, so the dequantized row is zero.
#[test]
fn a_zero_row_stays_zero() {
    let values = vec![0.0f32, 0.0, 0.0, 0.5, -0.5, 0.25];
    let (codes, scales) = quantize_rows(&values, 2, 3);
    assert_eq!(&codes[..3], &[0, 0, 0]);
    assert_eq!(scales[0].to_f32(), 1.0);
    // The second row: 0.5 is the maximum, so its code is 127.
    assert_eq!(codes[3], 127);
    assert_eq!(codes[4], -127);
    assert_eq!(codes[5], 64);
}
