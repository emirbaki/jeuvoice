//! The HuBERT encoder of the Higgs audio tokenizer: 768-wide features in, 768-wide features out.
//!
//! The model has a depthwise position convolution, a LayerNorm and twelve transformer layers.
//! Every matrix product uses F16 input, F32 accumulation and F16 output. Attention is
//! non-causal and uses twelve heads of 64 dims.

use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{
    BidirScratch, add_into, attention_bidir_grouped, bias_add_cols, bias_add_rows, bias_gelu, copy_f16, from_heads, layernorm, posconv_depthwise, to_heads,
};
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Tensor};

use crate::Result;
use crate::audio_encode_weights::EncoderWeights;
use crate::TtsError;

const C: usize = 768;
const T: usize = 372;
const HEADS: usize = 12;
const HEAD_D: usize = 64;
const FFN: usize = 3072;
const LAYERS: usize = 12;
const EPS: f32 = 1e-5;

/// The activation tensors of one HuBERT encoder pass.
struct Buffers {
    x: Tensor,
    xc: Tensor,
    pos: Tensor,
    pos_w: Tensor,
    pos_b: Tensor,
    pos_t: Tensor,
    normed: Tensor,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    qh: Tensor,
    kh: Tensor,
    vh: Tensor,
    oh: Tensor,
    attn: Tensor,
    proj: Tensor,
    inter: Tensor,
    ffn: Tensor,
    scratch: Tensor,
    zero: Tensor,
    gamma: Tensor,
    beta: Tensor,
    local: Tensor,
}

impl Buffers {
    fn plan(plan: &mut ArenaPlan) -> Buffers {
        Buffers {
            x: plan.add(DType::F16, &[T, C]),
            xc: plan.add(DType::F16, &[C, T]),
            pos: plan.add(DType::F16, &[C, T]),
            pos_w: plan.add(DType::F16, &[C, 48, 128]),
            pos_b: plan.add(DType::F16, &[C]),
            pos_t: plan.add(DType::F16, &[T, C]),
            normed: plan.add(DType::F16, &[T, C]),
            q: plan.add(DType::F16, &[T, C]),
            k: plan.add(DType::F16, &[T, C]),
            v: plan.add(DType::F16, &[T, C]),
            qh: plan.add(DType::F16, &[1, HEADS, T, HEAD_D]),
            kh: plan.add(DType::F16, &[1, HEADS, T, HEAD_D]),
            vh: plan.add(DType::F16, &[1, HEADS, T, HEAD_D]),
            oh: plan.add(DType::F16, &[1, HEADS, T, HEAD_D]),
            attn: plan.add(DType::F16, &[T, C]),
            proj: plan.add(DType::F16, &[T, C]),
            inter: plan.add(DType::F16, &[T, FFN]),
            ffn: plan.add(DType::F16, &[T, C]),
            scratch: plan.add(DType::F16, &[HEADS, T, T]),
            zero: plan.add(DType::F16, &[FFN]),
            gamma: plan.add(DType::F16, &[C]),
            beta: plan.add(DType::F16, &[C]),
            local: plan.add(DType::F32, &[C]),
        }
    }
}

/// LayerNorm needs one dtype for input and affine values. The checkpoint keeps norm scales in
/// F32, so convert them once into the F16 affine tensors used by the op.
fn local_f32(w: &EncoderWeights, gpu: &Gpu, arena: &Arena, name: &str, dst: &Tensor, scratch: &Tensor) -> Result<()> {
    let host = w.arena.download::<f32>(gpu, w.get(name))?;
    arena.upload(gpu, scratch, &host)?;
    let half: Vec<half::f16> = host.into_iter().map(half::f16::from_f32).collect();
    arena.upload(gpu, dst, &half)?;
    Ok(())
}

fn linear(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, name: &str, x: &Tensor, arena: &Arena, out: &Tensor, t: usize, n_in: usize, n_out: usize) -> Result<()> {
    blas.gemm_f16(
        gpu,
        &arena.slice(x),
        Op::N,
        &w.arena.slice(w.get(name)),
        Op::T,
        &arena.slice(out),
        t,
        n_out,
        n_in,
        1.0,
        0.0,
    )
    .map_err(|e| TtsError::Render(format!("HuBERT GEMM {name} failed: {e}")))
}

use jeuvoice_gpu::ops::elu;

/// The HuBERT encoder result: the last hidden state and the semantic features that
/// `_extract_semantic_features` produces (the mean of 13 hidden states, every second frame).
pub struct HubertOutput {
    pub hidden: Vec<half::f16>,
    pub semantic: Vec<half::f16>,
}

/// Run HuBERT over `[1, T, C]` F16 features. The output is the last hidden state.
pub fn hubert_encoder(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, features: &[half::f16]) -> Result<Vec<half::f16>> {
    Ok(hubert_encoder_with_taps(gpu, blas, w, features, &mut |_, _, _| {})?.hidden)
}

/// As `hubert_encoder`, but calls `taps` with each named stage. The names match the reference
/// fixture keys: `hubert_initial_norm`, `hubert_l0_attention`, `hubert_l0_inter`,
/// `hubert_l0_out` and `hubert_layer_00` … `hubert_layer_11`.
pub fn hubert_encoder_with_taps(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    features: &[half::f16],
    taps: &mut dyn FnMut(&str, &Arena, &Tensor),
) -> Result<HubertOutput> {
    if features.len() != T * C {
        return Err(TtsError::Render(format!("HuBERT needs {} features, got {}", T * C, features.len())));
    }
    let mut plan = ArenaPlan::new();
    let b = Buffers::plan(&mut plan);
    let arena = Arena::new(gpu, &plan)?;

    // The main residual stream is time-major `[T, C]`. The position convolution needs
    // channels-first `[C, T]`, so transpose once on the host at each edge.
    let mut xc = vec![half::f16::from_f32(0.0); C * T];
    for t in 0..T {
        for c in 0..C {
            xc[c * T + t] = features[t * C + c];
        }
    }
    arena.upload(gpu, &b.xc, &xc)?;
    let mut x_t = vec![half::f16::from_f32(0.0); T * C];
    for t in 0..T {
        for c in 0..C {
            x_t[t * C + c] = features[t * C + c];
        }
    }
    arena.upload(gpu, &b.x, &x_t)?;

    // Position convolution: k=128, p=64 gives T+1 outputs; the model drops the last one.
    let wf = w.arena.download::<half::f16>(gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.weight_folded"))
        .map_err(|e| TtsError::Render(format!("position weight download failed: {e}")))?;
    arena.upload(gpu, &b.pos_w, &wf)?;
    let wb = w.arena.download::<half::f16>(gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.bias"))
        .map_err(|e| TtsError::Render(format!("position bias download failed: {e}")))?;
    arena.upload(gpu, &b.pos_b, &wb)?;
    posconv_depthwise(gpu, &arena, &b.xc, &b.pos_w, &b.pos_b, &b.pos, C, T, 48, 128, 64)?;
    let pos = arena.download::<half::f16>(gpu, &b.pos)?;
    let mut pos_t = vec![half::f16::from_f32(0.0); T * C];
    for c in 0..C {
        for t in 0..T {
            pos_t[t * C + c] = pos[c * T + t];
        }
    }
    arena.upload(gpu, &b.pos_t, &pos_t)?;    add_into(gpu, &arena, &b.x, &b.pos_t)?;

    local_f32(w, gpu, &arena, "semantic_model.encoder.layer_norm.weight", &b.gamma, &b.local)?;
    local_f32(w, gpu, &arena, "semantic_model.encoder.layer_norm.bias", &b.beta, &b.local)?;
    layernorm(gpu, &arena, &b.x, &b.gamma, &b.beta, &b.normed, EPS)?;
    copy_f16(gpu, &arena, &b.normed, &b.x)?;
    taps("hubert_initial_norm", &arena, &b.x);

    // The semantic features average 13 hidden states: the encoder input and the 12 layer
    // outputs. Accumulate in F32 on the host.
    let mut mean = vec![0.0f32; T * C];
    accumulate(gpu, &arena, &b.x, &mut mean)?;

    // HuBERT uses the post-norm layer order: attention on the residual stream, then a
    // LayerNorm, then the FFN, then a final LayerNorm. There is no norm before the attention.
    let mut x = b.x;
    for l in 0..LAYERS {
        let base = format!("semantic_model.encoder.layers.{l}");
        linear(gpu, blas, w, &format!("{base}.attention.q_proj.weight"), &x, &arena, &b.q, T, C, C)?;
        linear(gpu, blas, w, &format!("{base}.attention.k_proj.weight"), &x, &arena, &b.k, T, C, C)?;
        linear(gpu, blas, w, &format!("{base}.attention.v_proj.weight"), &x, &arena, &b.v, T, C, C)?;
        for (name, t) in [("q_proj", &b.q), ("k_proj", &b.k), ("v_proj", &b.v)] {
            bias_add_cols(gpu, &arena, t, &w.arena, w.get(&format!("{base}.attention.{name}.bias")))?;
        }
        to_heads(gpu, &arena, &b.q, &b.qh, 1, T, HEADS, HEAD_D)?;
        to_heads(gpu, &arena, &b.k, &b.kh, 1, T, HEADS, HEAD_D)?;
        to_heads(gpu, &arena, &b.v, &b.vh, 1, T, HEADS, HEAD_D)?;
        attention_bidir_grouped(
            gpu, &arena, &arena, blas, &b.qh, &b.kh, &b.vh, &b.oh,
            BidirScratch { scores: Some(&b.scratch) }, None,
        )?;
        from_heads(gpu, &arena, &b.oh, &b.attn, 1, T, HEADS, HEAD_D)?;
        linear(gpu, blas, w, &format!("{base}.attention.out_proj.weight"), &b.attn, &arena, &b.proj, T, C, C)?;
        bias_add_cols(gpu, &arena, &b.proj, &w.arena, w.get(&format!("{base}.attention.out_proj.bias")))?;
        if l == 0 {
            taps("hubert_l0_attention", &arena, &b.proj);
        }
        add_into(gpu, &arena, &x, &b.proj)?;

        // LayerNorm after the attention residual.
        local_f32(w, gpu, &arena, &format!("{base}.layer_norm.weight"), &b.gamma, &b.local)?;
        local_f32(w, gpu, &arena, &format!("{base}.layer_norm.bias"), &b.beta, &b.local)?;
        layernorm(gpu, &arena, &x, &b.gamma, &b.beta, &b.normed, EPS)?;
        copy_f16(gpu, &arena, &b.normed, &x)?;

        linear(gpu, blas, w, &format!("{base}.feed_forward.intermediate_dense.weight"), &x, &arena, &b.inter, T, C, FFN)?;
        bias_add_cols(gpu, &arena, &b.inter, &w.arena, w.get(&format!("{base}.feed_forward.intermediate_dense.bias")))?;
        if l == 0 {
            taps("hubert_l0_inter", &arena, &b.inter);
        }
        bias_gelu(gpu, &arena, &b.inter, &b.zero)?;
        linear(gpu, blas, w, &format!("{base}.feed_forward.output_dense.weight"), &b.inter, &arena, &b.ffn, T, FFN, C)?;
        bias_add_cols(gpu, &arena, &b.ffn, &w.arena, w.get(&format!("{base}.feed_forward.output_dense.bias")))?;
        if l == 0 {
            taps("hubert_l0_out", &arena, &b.ffn);
        }
        add_into(gpu, &arena, &x, &b.ffn)?;

        // LayerNorm after the FFN residual.
        local_f32(w, gpu, &arena, &format!("{base}.final_layer_norm.weight"), &b.gamma, &b.local)?;
        local_f32(w, gpu, &arena, &format!("{base}.final_layer_norm.bias"), &b.beta, &b.local)?;
        layernorm(gpu, &arena, &x, &b.gamma, &b.beta, &b.normed, EPS)?;
        copy_f16(gpu, &arena, &b.normed, &x)?;
        taps(&format!("hubert_layer_{l:02}"), &arena, &x);
        accumulate(gpu, &arena, &x, &mut mean)?;
    }
    let hidden = arena.download::<half::f16>(gpu, &x).map_err(|e| TtsError::Render(format!("HuBERT download failed: {e}")))?;
    // Downsample by 2 and divide by the 13 states.
    let mut semantic = vec![half::f16::from_f32(0.0); (T / 2) * C];
    for i in 0..T / 2 {
        for c in 0..C {
            semantic[i * C + c] = half::f16::from_f32(mean[(2 * i) * C + c] / (LAYERS + 1) as f32);
        }
    }
    Ok(HubertOutput { hidden, semantic })
}

/// Add one F16 tensor into an F32 accumulator.
fn accumulate(gpu: &Gpu, arena: &Arena, x: &Tensor, acc: &mut [f32]) -> Result<()> {
    let v = arena.download::<half::f16>(gpu, x)?;
    for (a, s) in acc.iter_mut().zip(&v) {
        *a += s.to_f32();
    }
    Ok(())
}

const SEM_T: usize = 186;

/// A k3, padding 1 convolution through im2col and cuBLAS. `x` and `out` are channels-first
/// `[cin, t]` and `[cout, t]`.
#[allow(clippy::too_many_arguments)]
fn conv3(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    name: &str,
    x: &Tensor,
    arena: &Arena,
    cols: &Tensor,
    out: &Tensor,
    t: usize,
    cin: usize,
    cout: usize,
) -> Result<()> {
    jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, arena, x, cols, t, t, 3, 1, 1, 1)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get(name)), Op::N, &arena.slice(cols), Op::N, &arena.slice(out), cout, t, cin * 3, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("semantic GEMM {name} failed: {e}")))
}

/// A k1 convolution through one GEMM.
fn conv1x1(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, name: &str, x: &Tensor, arena: &Arena, out: &Tensor, t: usize, c: usize) -> Result<()> {
    blas.gemm_f16(gpu, &w.arena.slice(w.get(name)), Op::N, &arena.slice(x), Op::N, &arena.slice(out), c, t, c, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("semantic GEMM {name} failed: {e}")))
}

/// The semantic encoder: a 768-wide k3 conv, two ELU residual blocks with a stride-1
/// downsample conv each. Input `[SEM_T, C]` time-major, output `[C, SEM_T]` channels-first.
pub fn encoder_semantic(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, features: &[half::f16]) -> Result<Vec<half::f16>> {
    if features.len() != SEM_T * C {
        return Err(TtsError::Render(format!("semantic encoder needs {} features, got {}", SEM_T * C, features.len())));
    }
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[C, SEM_T]);
    let out = plan.add(DType::F16, &[C, SEM_T]);
    let save = plan.add(DType::F16, &[C, SEM_T]);
    let tmp = plan.add(DType::F16, &[C, SEM_T]);
    let cols = plan.add(DType::F16, &[C * 3, SEM_T]);
    let arena = Arena::new(gpu, &plan)?;
    // Transpose the time-major features to channels-first once.
    let mut xc = vec![half::f16::from_f32(0.0); C * SEM_T];
    for t in 0..SEM_T {
        for c in 0..C {
            xc[c * SEM_T + t] = features[t * C + c];
        }
    }
    arena.upload(gpu, &x, &xc)?;

    conv3(gpu, blas, w, "encoder_semantic.conv.weight", &x, &arena, &cols, &out, SEM_T, C, C)?;
    copy_f16(gpu, &arena, &out, &x)?;

    let mut cur = x;
    let mut other = save;
    for b in 0..2 {
        let base = format!("encoder_semantic.conv_blocks.{b}");
        for u in 0..2 {
            let unit = format!("{base}.res_units.{u}");
            fill_zero(gpu, &arena, &other)?;
            add_into(gpu, &arena, &other, &cur)?;
            elu(gpu, &arena, &cur)?;
            conv3(gpu, blas, w, &format!("{unit}.conv1.weight"), &cur, &arena, &cols, &tmp, SEM_T, C, C)?;
            elu(gpu, &arena, &tmp)?;
            conv1x1(gpu, blas, w, &format!("{unit}.conv2.weight"), &tmp, &arena, &cur, SEM_T, C)?;
            add_into(gpu, &arena, &other, &cur)?;
            std::mem::swap(&mut cur, &mut other);
        }
        conv3(gpu, blas, w, &format!("{base}.conv.weight"), &cur, &arena, &cols, &out, SEM_T, C, C)?;
        bias_add_rows(gpu, &arena, &out, &w.arena, w.get(&format!("{base}.conv.bias")))?;
        copy_f16(gpu, &arena, &out, &cur)?;
    }
    arena.download::<half::f16>(gpu, &cur).map_err(|e| TtsError::Render(format!("semantic download failed: {e}")))
}

fn fill_zero(gpu: &Gpu, arena: &Arena, t: &Tensor) -> Result<()> {
    jeuvoice_gpu::ops::fill_f16(gpu, arena, t, 0.0)?;
    Ok(())
}

const DAC_CHANNELS: [usize; 6] = [64, 128, 256, 512, 1024, 2048];
const DAC_STRIDES: [usize; 5] = [8, 5, 4, 2, 3];

/// One k7 convolution with dilation and padding `3·dilation`, plus bias. Channels-first.
fn run_conv7(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    weight: &str,
    bias: &Option<String>,
    input: &[half::f16],
    t: usize,
    cin: usize,
    cout: usize,
    dilation: usize,
) -> Result<Vec<half::f16>> {
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[cin, t]);
    let cols = plan.add(DType::F16, &[cin * 7, t]);
    let out = plan.add(DType::F16, &[cout, t]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, &arena, &x, &cols, t, t, 7, 1, 3 * dilation, dilation)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get(weight)), Op::N, &arena.slice(&cols), Op::N, &arena.slice(&out), cout, t, cin * 7, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("acoustic GEMM {weight} failed: {e}")))?;
    if let Some(b) = bias {
        bias_add_rows(gpu, &arena, &out, &w.arena, w.get(b))?;
    }
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// One k3 convolution with padding 1, plus bias. Channels-first.
fn run_conv3(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    weight: &str,
    bias: &str,
    input: &[half::f16],
    t: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<half::f16>> {
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[cin, t]);
    let cols = plan.add(DType::F16, &[cin * 3, t]);
    let out = plan.add(DType::F16, &[cout, t]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, &arena, &x, &cols, t, t, 3, 1, 1, 1)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get(weight)), Op::N, &arena.slice(&cols), Op::N, &arena.slice(&out), cout, t, cin * 3, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("acoustic GEMM {weight} failed: {e}")))?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get(bias))?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// One k1 convolution plus bias. Channels-first.
fn run_conv1(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    weight: &str,
    bias: &str,
    input: &[half::f16],
    t: usize,
    c: usize,
) -> Result<Vec<half::f16>> {
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[c, t]);
    let out = plan.add(DType::F16, &[c, t]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get(weight)), Op::N, &arena.slice(&x), Op::N, &arena.slice(&out), c, t, c, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("acoustic GEMM {weight} failed: {e}")))?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get(bias))?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// One stride-`s` convolution, kernel `2s`, padding `ceil(s/2)`, plus bias. Channels-first.
#[allow(clippy::too_many_arguments)]
fn run_downsample(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    weight: &str,
    bias: &str,
    input: &[half::f16],
    t: usize,
    cin: usize,
    cout: usize,
    stride: usize,
) -> Result<Vec<half::f16>> {
    let tout = t / stride;
    let pad = stride.div_ceil(2);
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[cin, t]);
    let cols = plan.add(DType::F16, &[cin * 2 * stride, tout]);
    let out = plan.add(DType::F16, &[cout, tout]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, &arena, &x, &cols, t, tout, 2 * stride, stride, pad, 1)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get(weight)), Op::N, &arena.slice(&cols), Op::N, &arena.slice(&out), cout, tout, cin * 2 * stride, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("acoustic GEMM {weight} failed: {e}")))?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get(bias))?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// Snake on a channels-first host vector, per channel.
fn snake_host(gpu: &Gpu, w: &EncoderWeights, name: &str, input: &[half::f16], t: usize, c: usize) -> Result<Vec<half::f16>> {
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[c, t]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    jeuvoice_gpu::ops::snake(gpu, &arena, &x, &w.arena, &w.get(name).reshaped(&[c]))?;
    Ok(arena.download::<half::f16>(gpu, &x)?)
}

/// One DAC residual unit: snake, k7 dilated conv, snake, k1 conv, plus the input.
fn acoustic_residual(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    base: &str,
    input: &[half::f16],
    t: usize,
    c: usize,
    dilation: usize,
) -> Result<Vec<half::f16>> {
    let s1 = snake_host(gpu, w, &format!("{base}.snake1.alpha"), input, t, c)?;
    let conv = run_conv7(gpu, blas, w, &format!("{base}.conv1.weight"), &Some(format!("{base}.conv1.bias")), &s1, t, c, c, dilation)?;
    let s2 = snake_host(gpu, w, &format!("{base}.snake2.alpha"), &conv, t, c)?;
    let out = run_conv1(gpu, blas, w, &format!("{base}.conv2.weight"), &format!("{base}.conv2.bias"), &s2, t, c)?;
    let mut sum = out;
    for (a, b) in sum.iter_mut().zip(input) {
        *a = half::f16::from_f32(a.to_f32() + b.to_f32());
    }
    Ok(sum)
}

/// The HuBERT feature extractor: seven convs with GroupNorm on the first, then LayerNorm and a
/// 512→768 projection. Input is the 16 kHz waveform without the 160-sample pad. Output
/// `[T, C]` time-major.
pub fn hubert_features(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, wave16: &[f32]) -> Result<Vec<half::f16>> {
    // Pad 160 samples at each end, as `_extract_semantic_features` does.
    let mut padded = vec![0.0f32; wave16.len() + 320];
    padded[160..160 + wave16.len()].copy_from_slice(wave16);
    let padded16: Vec<half::f16> = padded.iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut t = padded.len();
    let mut c = 1usize;
    let mut x = padded16;

    // conv_layers.0: k10, stride 5, GroupNorm plus GELU.
    let mut plan = ArenaPlan::new();
    let tout0 = (t - 10) / 5 + 1;
    let xin = plan.add(DType::F16, &[1, t]);
    let cols = plan.add(DType::F16, &[10, tout0]);
    let out = plan.add(DType::F16, &[512, tout0]);
    let gw = plan.add(DType::F32, &[512]);
    let gb = plan.add(DType::F32, &[512]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &xin, &x)?;
    jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, &arena, &xin, &cols, t, tout0, 10, 5, 0, 1)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get("semantic_model.feature_extractor.conv_layers.0.conv.weight")), Op::N, &arena.slice(&cols), Op::N, &arena.slice(&out), 512, tout0, 10, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("feature conv0 failed: {e}")))?;
    let gwh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_extractor.conv_layers.0.layer_norm.weight"))?;
    let gbh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_extractor.conv_layers.0.layer_norm.bias"))?;
    arena.upload(gpu, &gw, &gwh)?;
    arena.upload(gpu, &gb, &gbh)?;
    jeuvoice_gpu::ops::groupnorm_gelu(gpu, &arena, &out, &gw, &gb, 512, tout0, 1e-5)?;
    x = arena.download::<half::f16>(gpu, &out)?;
    t = tout0;
    c = 512;

    // Layers 1 to 6: no padding, GELU only. Kernel and stride alternate 3/2 and 2/2.
    for l in 1..7usize {
        let (k, stride) = if l <= 4 { (3usize, 2usize) } else { (2usize, 2usize) };
        let tout = (t - k) / stride + 1;
        let mut plan = ArenaPlan::new();
        let xin = plan.add(DType::F16, &[c, t]);
        let cols = plan.add(DType::F16, &[c * k, tout]);
        let out = plan.add(DType::F16, &[c, tout]);
        let arena = Arena::new(gpu, &plan)?;
        arena.upload(gpu, &xin, &x)?;
        jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, &arena, &xin, &cols, t, tout, k, stride, 0, 1)?;
        blas.gemm_f16(gpu, &w.arena.slice(w.get(&format!("semantic_model.feature_extractor.conv_layers.{l}.conv.weight"))), Op::N, &arena.slice(&cols), Op::N, &arena.slice(&out), c, tout, c * k, 1.0, 0.0)
            .map_err(|e| TtsError::Render(format!("feature conv{l} failed: {e}")))?;
        jeuvoice_gpu::ops::gelu(gpu, &arena, &out)?;
        x = arena.download::<half::f16>(gpu, &out)?;
        t = tout;
    }

    // Feature projection: LayerNorm(512), then Linear 512→768.
    let mut plan = ArenaPlan::new();
    let xin = plan.add(DType::F16, &[t, c]);
    let normed = plan.add(DType::F16, &[t, c]);
    let out = plan.add(DType::F16, &[t, C]);
    let gamma = plan.add(DType::F16, &[c]);
    let beta = plan.add(DType::F16, &[c]);
    let scratch = plan.add(DType::F32, &[c]);
    let arena = Arena::new(gpu, &plan)?;
    // Transpose to time-major for LayerNorm.
    let mut xt = vec![half::f16::from_f32(0.0); t * c];
    for ch in 0..c {
        for p in 0..t {
            xt[p * c + ch] = x[ch * t + p];
        }
    }
    arena.upload(gpu, &xin, &xt)?;
    let gh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_projection.layer_norm.weight"))?;
    let bh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_projection.layer_norm.bias"))?;
    arena.upload(gpu, &scratch, &gh)?;
    let gh16: Vec<half::f16> = gh.into_iter().map(half::f16::from_f32).collect();
    arena.upload(gpu, &gamma, &gh16)?;
    let bh16: Vec<half::f16> = bh.into_iter().map(half::f16::from_f32).collect();
    arena.upload(gpu, &beta, &bh16)?;
    layernorm(gpu, &arena, &xin, &gamma, &beta, &normed, EPS)?;
    blas.gemm_f16(gpu, &arena.slice(&normed), Op::N, &w.arena.slice(w.get("semantic_model.feature_projection.projection.weight")), Op::T, &arena.slice(&out), t, C, c, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("feature projection failed: {e}")))?;
    bias_add_cols(gpu, &arena, &out, &w.arena, w.get("semantic_model.feature_projection.projection.bias"))?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// `fc` on the concatenated `[acoustic 256 | semantic 768]` features. Returns `[1024, SEM_T]`.
pub fn fc(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, acoustic: &[half::f16], semantic: &[half::f16]) -> Result<Vec<half::f16>> {
    let (ca, cs) = (256usize, C);
    if acoustic.len() != ca * SEM_T || semantic.len() != cs * SEM_T {
        return Err(TtsError::Render("fc: the acoustic or semantic feature count is wrong".into()));
    }
    let mut x = vec![half::f16::from_f32(0.0); (ca + cs) * SEM_T];
    x[..ca * SEM_T].copy_from_slice(acoustic);
    x[ca * SEM_T..].copy_from_slice(semantic);
    let mut plan = ArenaPlan::new();
    let xin = plan.add(DType::F16, &[ca + cs, SEM_T]);
    let out = plan.add(DType::F16, &[ca + cs, SEM_T]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &xin, &x)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get("fc.weight")), Op::N, &arena.slice(&xin), Op::N, &arena.slice(&out), ca + cs, SEM_T, ca + cs, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("fc GEMM failed: {e}")))?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get("fc.bias"))?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// The 8-quantizer RVQ encode on `[1024, SEM_T]` F16 embeddings. Returns codebook-major ids
/// `[8, SEM_T]`.
pub fn rvq_encode(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, embeddings: &[half::f16]) -> Result<Vec<i32>> {
    let dim = 64usize;
    let n_codes = 1024usize;
    if embeddings.len() != n_codes * SEM_T {
        return Err(TtsError::Render("rvq_encode: the feature count is wrong".into()));
    }
    let mut residual = embeddings.to_vec();
    let mut ids = vec![0i32; 8 * SEM_T];
    for q in 0..8 {
        let codes = w.arena.download::<half::f16>(gpu, w.get(&format!("quantizer.quantizers.{q}.codebook.embed")))?;
        let norms: Vec<f32> = (0..n_codes)
            .map(|c| (0..dim).map(|d| { let v = codes[c * dim + d].to_f32(); v * v }).sum())
            .collect();

        let mut plan = ArenaPlan::new();
        let r = plan.add(DType::F16, &[n_codes, SEM_T]);
        let proj = plan.add(DType::F16, &[dim, SEM_T]);
        let tn = plan.add(DType::F32, &[n_codes]);
        let ids_t = plan.add(DType::I32, &[SEM_T]);
        let dec_in = plan.add(DType::F16, &[dim, SEM_T]);
        let decoded = plan.add(DType::F16, &[n_codes, SEM_T]);
        let tc = plan.add(DType::F16, &[n_codes, dim]);
        let arena = Arena::new(gpu, &plan)?;
        arena.upload(gpu, &r, &residual)?;
        arena.upload(gpu, &tn, &norms)?;
        arena.upload(gpu, &tc, &codes)?;

        blas.gemm_f16(gpu, &w.arena.slice(w.get(&format!("quantizer.quantizers.{q}.project_in.weight"))), Op::N, &arena.slice(&r), Op::N, &arena.slice(&proj), dim, SEM_T, n_codes, 1.0, 0.0)
            .map_err(|e| TtsError::Render(format!("rvq project_in {q} failed: {e}")))?;
        bias_add_rows(gpu, &arena, &proj, &w.arena, w.get(&format!("quantizer.quantizers.{q}.project_in.bias")))?;
        jeuvoice_gpu::ops::nearest_code(gpu, &arena, &proj, &arena, &tc, &arena, &tn, &arena, &ids_t)?;
        let frame_ids = arena.download::<i32>(gpu, &ids_t)?;

        // Gather the chosen code rows and project them back.
        let mut di = vec![half::f16::from_f32(0.0); dim * SEM_T];
        for (t, &id) in frame_ids.iter().enumerate() {
            for d in 0..dim {
                di[d * SEM_T + t] = codes[id as usize * dim + d];
            }
        }
        arena.upload(gpu, &dec_in, &di)?;
        blas.gemm_f16(gpu, &w.arena.slice(w.get(&format!("quantizer.quantizers.{q}.project_out.weight"))), Op::N, &arena.slice(&dec_in), Op::N, &arena.slice(&decoded), n_codes, SEM_T, dim, 1.0, 0.0)
            .map_err(|e| TtsError::Render(format!("rvq project_out {q} failed: {e}")))?;
        bias_add_rows(gpu, &arena, &decoded, &w.arena, w.get(&format!("quantizer.quantizers.{q}.project_out.bias")))?;
        let dec = arena.download::<half::f16>(gpu, &decoded)?;
        for (r, d) in residual.iter_mut().zip(&dec) {
            *r = half::f16::from_f32(r.to_f32() - d.to_f32());
        }
        ids[q * SEM_T..(q + 1) * SEM_T].copy_from_slice(&frame_ids);
    }
    Ok(ids)
}

/// The public entry point: a trimmed 24 kHz waveform and its 16 kHz resample in, the
/// codebook-major prompt ids `[8, 186]` out. The caller resamples with `jeuvoice_core`.
pub fn encode_wav(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, wave24: &[f32], wave16: &[f32]) -> Result<Vec<i32>> {
    let features = hubert_features(gpu, blas, w, wave16)?;
    let hub = hubert_encoder_with_taps(gpu, blas, w, &features, &mut |_, _, _| {})?;
    let semantic = encoder_semantic(gpu, blas, w, &hub.semantic)?;
    let acoustic = acoustic_encoder(gpu, blas, w, wave24)?;
    let emb = fc(gpu, blas, w, &acoustic, &semantic)?;
    rvq_encode(gpu, blas, w, &emb)
}

/// The DAC acoustic encoder: 24 kHz waveform in, `[256, 186]` features out.
pub fn acoustic_encoder(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, wave: &[f32]) -> Result<Vec<half::f16>> {
    let mut x: Vec<half::f16> = wave.iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut t = wave.len();
    let mut c = 1usize;
    // conv1 takes 1 channel to 64.
    let mut plan = ArenaPlan::new();
    let xin = plan.add(DType::F16, &[1, t]);
    let cols = plan.add(DType::F16, &[7, t]);
    let out = plan.add(DType::F16, &[64, t]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &xin, &x)?;
    jeuvoice_gpu::ops::conv1d_im2col_gen(gpu, &arena, &xin, &cols, t, t, 7, 1, 3, 1)?;
    blas.gemm_f16(gpu, &w.arena.slice(w.get("acoustic_encoder.conv1.weight")), Op::N, &arena.slice(&cols), Op::N, &arena.slice(&out), 64, t, 7, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("acoustic GEMM conv1 failed: {e}")))?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get("acoustic_encoder.conv1.bias"))?;
    x = arena.download::<half::f16>(gpu, &out)?;
    c = 64;

    for b in 0..DAC_STRIDES.len() {
        let co = DAC_CHANNELS[b + 1];
        let stride = DAC_STRIDES[b];
        let base = format!("acoustic_encoder.block.{b}");
        let mut cur = acoustic_residual(gpu, blas, w, &format!("{base}.res_unit1"), &x, t, c, 1)?;
        cur = acoustic_residual(gpu, blas, w, &format!("{base}.res_unit2"), &cur, t, c, 3)?;
        cur = acoustic_residual(gpu, blas, w, &format!("{base}.res_unit3"), &cur, t, c, 9)?;
        cur = snake_host(gpu, w, &format!("{base}.snake1.alpha"), &cur, t, c)?;
        cur = run_downsample(gpu, blas, w, &format!("{base}.conv1.weight"), &format!("{base}.conv1.bias"), &cur, t, c, co, stride)?;
        t /= stride;
        c = co;
        x = cur;
    }
    let s = snake_host(gpu, w, "acoustic_encoder.snake1.alpha", &x, t, c)?;
    run_conv3(gpu, blas, w, "acoustic_encoder.conv2.weight", "acoustic_encoder.conv2.bias", &s, t, c, 256)
}
