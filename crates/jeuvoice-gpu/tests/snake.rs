//! The Snake activation of the Higgs DAC decoder against a CPU f64 reference.

use half::f16;
use jeuvoice_gpu::ops::snake;
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu};

/// The engine's formula, in f64: x + (alpha + 1e-9)^-1 · sin(alpha·x)^2.
fn reference(x: f64, alpha: f64) -> f64 {
    let s = (alpha * x).sin();
    x + s * s / (alpha + 1.0e-9)
}

#[test]
fn snake_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    for (rows, cols) in [(1usize, 8usize), (33, 64), (214, 1024)] {
        let x: Vec<f16> = (0..rows * cols)
            .map(|i| f16::from_f32((i as f32 * 0.013).sin() * 3.0))
            .collect();
        let alpha: Vec<f32> = (0..rows).map(|i| 0.25 + (i % 7) as f32 * 0.5).collect();
        let mut plan = ArenaPlan::new();
        let tx = plan.add(DType::F16, &[rows, cols]);
        let ta = plan.add(DType::F32, &[rows]);
        let canary = plan.add(DType::F16, &[512]);
        let arena = Arena::new(&gpu, &plan).unwrap();
        arena.upload(&gpu, &tx, &x).unwrap();
        arena.upload(&gpu, &ta, &alpha).unwrap();
        arena.upload(&gpu, &canary, &vec![f16::from_f32(7.5); 512]).unwrap();

        snake(&gpu, &arena, &tx, &arena, &ta).unwrap();
        let got = arena.download::<f16>(&gpu, &tx).unwrap();
        for (i, &v) in got.iter().enumerate() {
            let want = reference(x[i].to_f32() as f64, alpha[i / cols] as f64) as f32;
            assert!((v.to_f32() - want).abs() < 2e-3, "{rows}x{cols} value {i}: {} vs {want}", v.to_f32());
        }
        let after = arena.download::<f16>(&gpu, &canary).unwrap();
        assert!(after.iter().all(|v| v.to_f32() == 7.5), "snake wrote past the end of x");
    }
}

#[test]
fn snake_f32_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::snake_f32;
    let gpu = Gpu::open(0).unwrap();
    for (rows, cols) in [(1usize, 8usize), (33, 64), (64, 1024)] {
        let x: Vec<f32> = (0..rows * cols).map(|i| ((i as f32 * 0.013).sin() * 3.0) as f32).collect();
        let alpha: Vec<f32> = (0..rows).map(|i| 0.25 + (i % 7) as f32 * 0.5).collect();
        let mut plan = ArenaPlan::new();
        let tx = plan.add(DType::F32, &[rows, cols]);
        let ta = plan.add(DType::F32, &[rows]);
        let canary = plan.add(DType::F32, &[512]);
        let arena = Arena::new(&gpu, &plan).unwrap();
        arena.upload(&gpu, &tx, &x).unwrap();
        arena.upload(&gpu, &ta, &alpha).unwrap();
        arena.upload(&gpu, &canary, &vec![7.5f32; 512]).unwrap();

        snake_f32(&gpu, &arena, &tx, &arena, &ta).unwrap();
        let got = arena.download::<f32>(&gpu, &tx).unwrap();
        for (i, &v) in got.iter().enumerate() {
            let want = reference(x[i] as f64, alpha[i / cols] as f64) as f32;
            // `sin_approx` keeps about 1e-5 at these magnitudes.
            assert!((v - want).abs() < 1e-4, "{rows}x{cols} value {i}: {v} vs {want}");
        }
        let after = arena.download::<f32>(&gpu, &canary).unwrap();
        assert!(after.iter().all(|v| *v == 7.5), "snake_f32 wrote past the end of x");
    }
}

#[test]
fn bias_add_rows_f32_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::bias_add_rows_f32;
    let gpu = Gpu::open(0).unwrap();
    let (rows, cols) = (5usize, 37usize);
    let x: Vec<f32> = (0..rows * cols).map(|i| (i % 11) as f32 * 0.5).collect();
    let b: Vec<f32> = (0..rows).map(|i| 0.25 * i as f32).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(DType::F32, &[rows, cols]);
    let tb = plan.add(DType::F32, &[rows]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    arena.upload(&gpu, &tb, &b).unwrap();
    bias_add_rows_f32(&gpu, &arena, &tx, &arena, &tb).unwrap();
    let got = arena.download::<f32>(&gpu, &tx).unwrap();
    for i in 0..rows * cols {
        assert_eq!(got[i], x[i] + b[i / cols], "value {i}");
    }
}

#[test]
fn snake_keeps_large_values_finite() {
    let gpu = Gpu::open(0).unwrap();
    let (rows, cols) = (2usize, 32usize);
    let x = vec![f16::from_f32(60000.0); rows * cols];
    let alpha = vec![0.5f32; rows];
    let mut plan = ArenaPlan::new();
    let tx = plan.add(DType::F16, &[rows, cols]);
    let ta = plan.add(DType::F32, &[rows]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    arena.upload(&gpu, &ta, &alpha).unwrap();
    snake(&gpu, &arena, &tx, &arena, &ta).unwrap();
    let got = arena.download::<f16>(&gpu, &tx).unwrap();
    assert!(got.iter().all(|v| v.to_f32().is_finite()), "snake produced a non-finite value");
}
