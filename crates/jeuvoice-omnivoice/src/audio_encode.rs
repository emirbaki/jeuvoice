//! The HuBERT encoder of the Higgs audio tokenizer: 768-wide features in, 768-wide features out.
//!
//! The model has a depthwise position convolution, a LayerNorm and twelve transformer layers.
//! Every matrix product uses F16 input, F32 accumulation and F16 output. Attention is
//! non-causal and uses twelve heads of 64 dims.

use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{
    BidirScratch, add_into, attention_bidir_grouped, bias_add_cols, bias_gelu, copy_f16, from_heads, layernorm, posconv_depthwise, to_heads,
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

/// Run HuBERT over `[1, T, C]` F16 features. The output is `[1, T, C]`.
pub fn hubert_encoder(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, features: &[half::f16]) -> Result<Vec<half::f16>> {
    hubert_encoder_with_taps(gpu, blas, w, features, &mut |_, _, _| {})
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
) -> Result<Vec<half::f16>> {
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
    }
    arena.download::<half::f16>(gpu, &x).map_err(|e| TtsError::Render(format!("HuBERT download failed: {e}")))
}
