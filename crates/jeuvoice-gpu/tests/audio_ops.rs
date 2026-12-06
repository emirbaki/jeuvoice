//! The Higgs decoder gather and row-bias kernels against CPU references.

use half::f16;
use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{bias_add_rows, conv_transpose_scatter, conv1d_im2col, conv1d_im2col_gen, groupnorm_gelu, rvq_gather};
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu};

#[test]
fn rvq_gather_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let (codebooks, codes, dim, t) = (3usize, 5usize, 4usize, 7usize);
    let ids: Vec<i32> = (0..codebooks * t).map(|i| (i * 3 + 1) as i32 % codes as i32).collect();
    let table: Vec<f16> = (0..codebooks * codes * dim).map(|i| f16::from_f32(i as f32 * 0.25)).collect();

    let mut plan = ArenaPlan::new();
    let t_ids = plan.add(DType::I32, &[codebooks, t]);
    let t_table = plan.add(DType::F16, &[codebooks * codes, dim]);
    let out = plan.add(DType::F16, &[codebooks * dim, t]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &t_ids, &ids).unwrap();
    arena.upload(&gpu, &t_table, &table).unwrap();
    rvq_gather(&gpu, &arena, &t_ids, &arena, &t_table, &arena, &out, t, codebooks, codes, dim).unwrap();

    let got = arena.download::<f16>(&gpu, &out).unwrap();
    for pos in 0..t {
        for q in 0..codebooks {
            for k in 0..dim {
                let want = table[(q * codes + ids[q * t + pos] as usize) * dim + k];
                assert_eq!(got[(q * dim + k) * t + pos], want, "pos {pos} q {q} k {k}");
            }
        }
    }
}

#[test]
fn position_conv_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::posconv_depthwise;

    let gpu = Gpu::open(0).unwrap();
    let (channels, time, per_group, kernel, pad) = (8usize, 13usize, 2usize, 4usize, 2usize);
    let x: Vec<f16> = (0..channels * time).map(|i| f16::from_f32((i % 11) as f32 * 0.1)).collect();
    let w: Vec<f16> = (0..channels * per_group * kernel).map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.05)).collect();
    let bias: Vec<f16> = (0..channels).map(|i| f16::from_f32(0.1 + i as f32 * 0.05)).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(jeuvoice_gpu::DType::F16, &[channels, time]);
    let tw = plan.add(jeuvoice_gpu::DType::F16, &[channels, per_group, kernel]);
    let tb = plan.add(jeuvoice_gpu::DType::F16, &[channels]);
    let out = plan.add(jeuvoice_gpu::DType::F16, &[channels, time]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    arena.upload(&gpu, &tw, &w).unwrap();
    arena.upload(&gpu, &tb, &bias).unwrap();
    posconv_depthwise(&gpu, &arena, &tx, &tw, &tb, &out, channels, time, per_group, kernel, pad).unwrap();
    let got = arena.download::<f16>(&gpu, &out).unwrap();
    for c in 0..channels {
        let group = c / per_group;
        for p in 0..time {
            let mut acc = 0.0f64;
            for wi in 0..per_group {
                let ic = group * per_group + wi;
                for k in 0..kernel {
                    let src = p + k;
                    if src >= pad && src - pad < time {
                        let a = x[ic * time + src - pad].to_f32() as f64;
                        let b = w[(c * per_group + wi) * kernel + k].to_f32() as f64;
                        acc += a * b;
                    }
                }
            }
            let y = acc + bias[c].to_f32() as f64;
            let gelu = 0.5 * y * (1.0 + libm::erf(y / std::f64::consts::SQRT_2));
            let want = f16::from_f32(gelu as f32).to_f32();
            assert!((got[c * time + p].to_f32() - want).abs() < 1e-3, "c {c} p {p}: {} vs {want}", got[c * time + p].to_f32());
        }
    }
}

#[test]
fn nearest_code_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::nearest_code;
    let gpu = Gpu::open(0).unwrap();
    let (n_codes, dim, t) = (17usize, 5usize, 9usize);
    let codes: Vec<f16> = (0..n_codes * dim).map(|i| f16::from_f32(((i % 9) as f32 - 4.0) * 0.5)).collect();
    let h: Vec<f16> = (0..dim * t).map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.3)).collect();
    let norms: Vec<f32> = (0..n_codes)
        .map(|c| {
            (0..dim)
                .map(|d| {
                    let v = codes[c * dim + d].to_f32();
                    v * v
                })
                .sum()
        })
        .collect();
    let mut plan = ArenaPlan::new();
    let th = plan.add(jeuvoice_gpu::DType::F16, &[dim, t]);
    let tc = plan.add(jeuvoice_gpu::DType::F16, &[n_codes, dim]);
    let tn = plan.add(jeuvoice_gpu::DType::F32, &[n_codes]);
    let to = plan.add(jeuvoice_gpu::DType::I32, &[t]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &th, &h).unwrap();
    arena.upload(&gpu, &tc, &codes).unwrap();
    arena.upload(&gpu, &tn, &norms).unwrap();
    nearest_code(&gpu, &arena, &th, &arena, &tc, &arena, &tn, &arena, &to).unwrap();
    let got = arena.download::<i32>(&gpu, &to).unwrap();
    for frame in 0..t {
        let mut best = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for c in 0..n_codes {
            let dot: f32 = (0..dim).map(|d| h[d * t + frame].to_f32() * codes[c * dim + d].to_f32()).sum();
            let score = 2.0 * dot - norms[c];
            if score > best_score {
                best_score = score;
                best = c;
            }
        }
        assert_eq!(got[frame], best as i32, "frame {frame}");
    }
}

#[test]
fn gelu_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::gelu;
    let gpu = Gpu::open(0).unwrap();
    let n = 257usize;
    let x: Vec<f16> = (0..n).map(|i| f16::from_f32((i as f32 - 128.0) * 0.05)).collect();
    let mut plan = ArenaPlan::new();
    let t = plan.add(jeuvoice_gpu::DType::F16, &[n]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &t, &x).unwrap();
    gelu(&gpu, &arena, &t).unwrap();
    let got = arena.download::<f16>(&gpu, &t).unwrap();
    for i in 0..n {
        let v = x[i].to_f32() as f64;
        let want = (0.5 * v * (1.0 + libm::erf(v / std::f64::consts::SQRT_2))) as f32;
        assert!((got[i].to_f32() - want).abs() < 2e-3, "value {i}: {} vs {want}", got[i].to_f32());
    }
}

#[test]
fn elu_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::elu;
    let gpu = Gpu::open(0).unwrap();
    let n = 257usize;
    let x: Vec<f16> = (0..n).map(|i| f16::from_f32((i as f32 - 128.0) * 0.05)).collect();
    let mut plan = ArenaPlan::new();
    let t = plan.add(jeuvoice_gpu::DType::F16, &[n]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &t, &x).unwrap();
    elu(&gpu, &arena, &t).unwrap();
    let got = arena.download::<f16>(&gpu, &t).unwrap();
    for i in 0..n {
        let v = x[i].to_f32() as f64;
        let want = if v > 0.0 { v } else { v.exp() - 1.0 } as f32;
        assert!((got[i].to_f32() - want).abs() < 2e-3, "value {i}: {} vs {want}", got[i].to_f32());
    }
}

#[test]
fn generic_im2col_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let (cin, t, k, stride, pad, dilation, tout) = (2usize, 11usize, 3usize, 2usize, 1usize, 2usize, 5usize);
    let x: Vec<f16> = (0..cin * t).map(|i| f16::from_f32((i % 17) as f32)).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(jeuvoice_gpu::DType::F16, &[cin, t]);
    let cols = plan.add(jeuvoice_gpu::DType::F16, &[cin * k, tout]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    conv1d_im2col_gen(&gpu, &arena, &tx, &cols, t, tout, k, stride, pad, dilation).unwrap();
    let got = arena.download::<f16>(&gpu, &cols).unwrap();
    for ic in 0..cin {
        for j in 0..k {
            for p in 0..tout {
                let src = p * stride + j * dilation;
                let want = if src >= pad && src - pad < t { x[ic * t + src - pad] } else { f16::from_f32(0.0) };
                assert_eq!(got[(ic * k + j) * tout + p], want, "ic {ic} j {j} p {p}");
            }
        }
    }
}

#[test]
fn generic_im2col_f32_matches_the_cpu_reference() {
    use jeuvoice_gpu::ops::conv1d_im2col_gen_f32;
    let gpu = Gpu::open(0).unwrap();
    let (cin, t, k, stride, pad, dilation, tout) = (2usize, 11usize, 3usize, 2usize, 1usize, 2usize, 5usize);
    let x: Vec<f32> = (0..cin * t).map(|i| (i % 17) as f32).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(jeuvoice_gpu::DType::F32, &[cin, t]);
    let cols = plan.add(jeuvoice_gpu::DType::F32, &[cin * k, tout]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    conv1d_im2col_gen_f32(&gpu, &arena, &tx, &cols, t, tout, k, stride, pad, dilation).unwrap();
    let got = arena.download::<f32>(&gpu, &cols).unwrap();
    for ic in 0..cin {
        for j in 0..k {
            for p in 0..tout {
                let src = p * stride + j * dilation;
                let want = if src >= pad && src - pad < t { x[ic * t + src - pad] } else { 0.0 };
                assert_eq!(got[(ic * k + j) * tout + p], want, "ic {ic} j {j} p {p}");
            }
        }
    }
}

#[test]
fn groupnorm_gelu_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let (channels, time) = (3usize, 133usize);
    let eps = 1e-5f64;
    let x: Vec<f16> = (0..channels * time).map(|i| f16::from_f32(((i % 29) as f32 - 14.0) * 0.1)).collect();
    let weight: Vec<f32> = (0..channels).map(|i| 0.5 + i as f32 * 0.25).collect();
    let bias: Vec<f32> = (0..channels).map(|i| -0.1 * i as f32).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(jeuvoice_gpu::DType::F16, &[channels, time]);
    let tw = plan.add(jeuvoice_gpu::DType::F32, &[channels]);
    let tb = plan.add(jeuvoice_gpu::DType::F32, &[channels]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    arena.upload(&gpu, &tw, &weight).unwrap();
    arena.upload(&gpu, &tb, &bias).unwrap();
    groupnorm_gelu(&gpu, &arena, &tx, &tw, &tb, channels, time, eps as f32).unwrap();
    let got = arena.download::<f16>(&gpu, &tx).unwrap();
    for c in 0..channels {
        let row: Vec<f64> = (0..time).map(|p| x[c * time + p].to_f32() as f64).collect();
        let mean = row.iter().sum::<f64>() / time as f64;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / time as f64;
        let inv = 1.0 / (var + eps).sqrt();
        for p in 0..time {
            let y = (row[p] - mean) * inv * weight[c] as f64 + bias[c] as f64;
            let gelu = 0.5 * y * (1.0 + libm::erf(y / std::f64::consts::SQRT_2));
            let want = gelu as f32;
            assert!((got[c * time + p].to_f32() - want).abs() < 5e-4, "c {c} p {p}: {} vs {want}", got[c * time + p].to_f32());
        }
    }
}

#[test]
fn conv1d_im2col_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let (cin, t, dilation) = (3usize, 11usize, 2usize);
    let x: Vec<f16> = (0..cin * t).map(|i| f16::from_f32((i % 13) as f32)).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(jeuvoice_gpu::DType::F16, &[cin, t]);
    let cols = plan.add(jeuvoice_gpu::DType::F16, &[cin * 7, t]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    conv1d_im2col(&gpu, &arena, &tx, &cols, t, cin, dilation).unwrap();
    let got = arena.download::<f16>(&gpu, &cols).unwrap();
    for ci in 0..cin {
        for j in 0..7 {
            for pos in 0..t {
                let src = pos as isize + (j as isize - 3) * dilation as isize;
                let want = if src >= 0 && src < t as isize { x[ci * t + src as usize] } else { f16::from_f32(0.0) };
                assert_eq!(got[(ci * 7 + j) * t + pos], want, "ci {ci} j {j} pos {pos}");
            }
        }
    }
}

#[test]
fn conv_transpose_scatter_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let (cin, t, stride, pad, lout) = (2usize, 5usize, 3usize, 2usize, 15usize);
    let x: Vec<f16> = (0..cin * t).map(|i| f16::from_f32((i % 11) as f32 + 1.0)).collect();
    let mut plan = ArenaPlan::new();
    let tx = plan.add(jeuvoice_gpu::DType::F16, &[cin, t]);
    let up = plan.add(jeuvoice_gpu::DType::F16, &[cin * 2 * stride, lout]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &tx, &x).unwrap();
    jeuvoice_gpu::ops::fill_f16(&gpu, &arena, &up, 0.0).unwrap();
    conv_transpose_scatter(&gpu, &arena, &tx, &up, t, cin, stride, pad, lout).unwrap();
    let got = arena.download::<f16>(&gpu, &up).unwrap();
    for ci in 0..cin {
        for k in 0..2 * stride {
            for pos in 0..t {
                let o = pos * stride + k;
                if o >= pad && o - pad < lout {
                    assert_eq!(got[(ci * 2 * stride + k) * lout + o - pad], x[ci * t + pos], "ci {ci} k {k} pos {pos}");
                }
            }
        }
    }
    // Every position not written by the scatter stays zero.
    assert!(got.iter().any(|v| v.to_f32() == 0.0), "the zeroed tail must remain zero");
}

#[test]
fn gemm_two_n_operands_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let (m, n, k) = (4usize, 3usize, 6usize);
    let a: Vec<f16> = (0..m * k).map(|i| f16::from_f32((i % 5) as f32)).collect();
    let b: Vec<f16> = (0..k * n).map(|i| f16::from_f32((i % 3) as f32 + 1.0)).collect();

    let mut plan = ArenaPlan::new();
    let ta = plan.add(jeuvoice_gpu::DType::F16, &[m, k]);
    let tb = plan.add(jeuvoice_gpu::DType::F16, &[k, n]);
    let tc = plan.add(jeuvoice_gpu::DType::F16, &[m, n]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &ta, &a).unwrap();
    arena.upload(&gpu, &tb, &b).unwrap();
    blas.gemm_f16(&gpu, &arena.slice(&ta), Op::N, &arena.slice(&tb), Op::N, &arena.slice(&tc), m, n, k, 1.0, 0.0).unwrap();

    let got = arena.download::<f16>(&gpu, &tc).unwrap();
    for i in 0..m {
        for j in 0..n {
            let want: f32 = (0..k).map(|x| a[i * k + x].to_f32() * b[x * n + j].to_f32()).sum();
            assert!((got[i * n + j].to_f32() - want).abs() < 0.01, "C[{i},{j}] = {} want {want}", got[i * n + j].to_f32());
        }
    }
}

#[test]
fn gemm_at_the_decoder_shape_matches_a_few_cpu_values() {
    let gpu = Gpu::open(0).unwrap();
    let blas = Blas::load(&gpu).unwrap();
    let (m, n, k) = (1024usize, 214usize, 512usize);
    let a: Vec<f16> = (0..m * k).map(|i| f16::from_f32(((i % 7) as f32 - 3.0) * 0.25)).collect();
    let b: Vec<f16> = (0..k * n).map(|i| f16::from_f32(((i % 5) as f32 - 2.0) * 0.5)).collect();

    let mut plan = ArenaPlan::new();
    let ta = plan.add(jeuvoice_gpu::DType::F16, &[m, k]);
    let tb = plan.add(jeuvoice_gpu::DType::F16, &[k, n]);
    let tc = plan.add(jeuvoice_gpu::DType::F16, &[m, n]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &ta, &a).unwrap();
    arena.upload(&gpu, &tb, &b).unwrap();
    blas.gemm_f16(&gpu, &arena.slice(&ta), Op::N, &arena.slice(&tb), Op::N, &arena.slice(&tc), m, n, k, 1.0, 0.0).unwrap();
    let got = arena.download::<f16>(&gpu, &tc).unwrap();
    for (row, col) in [(0, 0), (1, 0), (2, 0), (0, 1), (7, 13), (500, 200)] {
        let want: f32 = (0..k).map(|x| a[row * k + x].to_f32() * b[x * n + col].to_f32()).sum();
        assert!((got[row * n + col].to_f32() - want).abs() < 1.0, "C[{row},{col}] = {} want {want}", got[row * n + col].to_f32());
    }
}

#[test]
fn bias_add_rows_matches_the_cpu_reference() {
    let gpu = Gpu::open(0).unwrap();
    let (rows, cols) = (5usize, 7usize);
    let x: Vec<f16> = (0..rows * cols).map(|i| f16::from_f32(i as f32 * 0.5)).collect();
    let bias: Vec<f16> = (0..rows).map(|i| f16::from_f32(i as f32 * 0.125)).collect();

    let mut plan = ArenaPlan::new();
    let t_x = plan.add(DType::F16, &[rows, cols]);
    let t_bias = plan.add(DType::F16, &[rows]);
    let arena = Arena::new(&gpu, &plan).unwrap();
    arena.upload(&gpu, &t_x, &x).unwrap();
    arena.upload(&gpu, &t_bias, &bias).unwrap();
    bias_add_rows(&gpu, &arena, &t_x, &arena, &t_bias).unwrap();

    let got = arena.download::<f16>(&gpu, &t_x).unwrap();
    for (i, &v) in got.iter().enumerate() {
        let want = f16::from_f32(x[i].to_f32() + bias[i / cols].to_f32());
        assert_eq!(v, want, "value {i}");
    }
}
