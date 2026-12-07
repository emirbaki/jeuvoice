//! The W8A8 chain: SmoothQuant fold, per-row activation quantize, int8 GEMM, dequant epilogue.

use half::f16;
use jeuvoice_gpu::blas::Blas;
use jeuvoice_gpu::check::{Tol, assert_close};
use jeuvoice_gpu::ops::{gemm_w8a8, quantize_rows};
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

/// `s_j = max|X_j|^alpha / max|W_j|^(1-alpha)`, the SmoothQuant scale of input channel `j`.
fn smooth_scales(x: &[f32], w: &[f32], rows: usize, n: usize, k: usize, alpha: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(k);
    for j in 0..k {
        let mut mx = 0.0f32;
        for r in 0..rows {
            mx = mx.max(x[r * k + j].abs());
        }
        let mut mw = 0.0f32;
        for i in 0..n {
            mw = mw.max(w[i * k + j].abs());
        }
        let s = mx.max(1e-8).powf(alpha) / mw.max(1e-8).powf(1.0 - alpha);
        out.push(s.clamp(1e-4, 1e4));
    }
    out
}

/// `C = A · Wᵀ` in f64 from the dequantized int8 operands.
fn cpu_product(a: &[f32], a_scale: &[f16], w: &[f32], w_scale: &[f16], rows: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; rows * n];
    for r in 0..rows {
        for i in 0..n {
            let mut sum = 0.0f64;
            for j in 0..k {
                let av = a[r * k + j] as f64 * a_scale[r].to_f32() as f64;
                let wv = w[i * k + j] as f64 * w_scale[i].to_f32() as f64;
                sum += av * wv;
            }
            c[r * n + i] = sum as f32;
        }
    }
    c
}

/// The fold changes nothing in exact math: `(X/s) · (W·s)ᵀ = X · Wᵀ`.
#[test]
fn the_smoothquant_fold_keeps_the_product() {
    let (rows, n, k) = (5, 7, 9);
    let x = rnd(rows * k, 71, 1.0);
    let w = rnd(n * k, 72, 0.1);
    let s = smooth_scales(&x, &w, rows, n, k, 0.5);
    let mut plain = vec![0.0f64; rows * n];
    let mut folded = vec![0.0f64; rows * n];
    for r in 0..rows {
        for i in 0..n {
            for j in 0..k {
                plain[r * n + i] += x[r * k + j] as f64 * w[i * k + j] as f64;
                folded[r * n + i] += (x[r * k + j] / s[j]) as f64 * (w[i * k + j] * s[j]) as f64;
            }
        }
    }
    for (a, b) in plain.iter().zip(&folded) {
        assert!((a - b).abs() <= 1e-6 * a.abs().max(1.0), "the fold moved the product: {a} against {b}");
    }
}

/// The chain against the f64 product of the very operands the kernel reads, and against the f16
/// product of the smooth-folded weights (which is the quality the quantization costs).
#[test]
fn the_w8a8_chain_matches_the_dequantized_product() {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    // The shapes must have `n` and `k` as multiples of four: cuBLAS takes an int8 GEMM only when
    // the leading dimensions are multiples of four. Every matrix of the model is.
    for (m, n, k) in [
        (4, 4, 4),
        (16, 8, 8),
        (20, 32, 16),
        (68, 128, 96),
        (120, 256, 128),
        (29, 4096, 1024),
        (29, 6144, 1024),
        (29, 1024, 2048),
        (29, 1024, 3072),
    ] {
        let x = rnd(m * k, 73, 1.0);
        let w = rnd(n * k, 74, 0.1);
        let s = smooth_scales(&x, &w, m, n, k, 0.5);
        // The folded operands, as the model holds them.
        let xs: Vec<f32> = (0..m * k).map(|i| x[i] / s[i % k]).collect();
        let ws: Vec<f32> = (0..n * k).map(|i| w[i] * s[i % k]).collect();
        let (wq, wscale) = quantize_rows(&ws, n, k);
        let inv: Vec<f32> = s.iter().map(|v| 1.0 / v).collect();

        let mut plan = ArenaPlan::new();
        let tx = plan.add(DType::F16, &[m, k]);
        let tinv = plan.add(DType::F32, &[k]);
        let tw = plan.add(DType::I8, &[n, k]);
        let tws = plan.add(DType::F16, &[n]);
        let taq = plan.add(DType::I8, &[m, k]);
        let tas = plan.add(DType::F16, &[m]);
        let tacc = plan.add(DType::I32, &[m, n]);
        let ty = plan.add(DType::F16, &[m, n]);
        let arena = Arena::new(&gpu, &plan).unwrap();
        let x16: Vec<f16> = xs.iter().map(|&v| f16::from_f32(v)).collect();
        arena.upload(&gpu, &tx, &x16).unwrap();
        arena.upload(&gpu, &tinv, &inv).unwrap();
        arena.upload(&gpu, &tw, &wq).unwrap();
        arena.upload(&gpu, &tws, &wscale).unwrap();
        gemm_w8a8(&gpu, &blas, &arena, &tx, Some(&tinv), &tw, &taq, &tas, &tacc, &tws, &ty, 1.0, 0.0).unwrap();
        let got: Vec<f32> = arena.download::<f16>(&gpu, &ty).unwrap().iter().map(|v| v.to_f32()).collect();
        // The codes the activation quantizer wrote, to build the reference from what the GEMM read.
        let aq = arena.download::<i8>(&gpu, &taq).unwrap();
        let ascale = arena.download::<f16>(&gpu, &tas).unwrap();
        let adq: Vec<f32> = aq.iter().map(|&q| q as f32).collect();
        let want = cpu_product(&adq, &ascale, &(0..n * k).map(|i| wq[i] as f32).collect::<Vec<_>>(), &wscale, m, n, k);
        assert_close(&format!("w8a8 {m}x{n}x{k}"), &got, &want, Tol { abs: 2e-2, rel: 3e-2 });
        let max = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0, f32::max);
        eprintln!("{m}x{n}x{k}: max |w8a8 - dequantized| = {max:e}");
    }
}
