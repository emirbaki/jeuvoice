//! The HuBERT encoder of the Higgs audio tokenizer: 768-wide features in, 768-wide features out.
//!
//! The model has a depthwise position convolution, a LayerNorm and twelve transformer layers.
//! Every matrix product uses F16 input, F32 accumulation and F16 output. Attention is
//! non-causal and uses twelve heads of 64 dims.

use jeuvoice_gpu::blas::{Blas, Op};
use jeuvoice_gpu::ops::{
    BidirScratch, add_into, attention_bidir_grouped, bias_add_cols, bias_add_rows, bias_gelu, copy_f16, from_heads, layernorm,
    posconv_depthwise, to_heads,
};
use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Tensor};

use crate::Result;
use crate::TtsError;
use crate::audio_encode_weights::EncoderWeights;

const C: usize = 768;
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
    fn plan(plan: &mut ArenaPlan, t: usize) -> Buffers {
        Buffers {
            x: plan.add(DType::F16, &[t, C]),
            xc: plan.add(DType::F16, &[C, t]),
            pos: plan.add(DType::F16, &[C, t]),
            pos_w: plan.add(DType::F16, &[C, 48, 128]),
            pos_b: plan.add(DType::F16, &[C]),
            pos_t: plan.add(DType::F16, &[t, C]),
            normed: plan.add(DType::F16, &[t, C]),
            q: plan.add(DType::F16, &[t, C]),
            k: plan.add(DType::F16, &[t, C]),
            v: plan.add(DType::F16, &[t, C]),
            qh: plan.add(DType::F16, &[1, HEADS, t, HEAD_D]),
            kh: plan.add(DType::F16, &[1, HEADS, t, HEAD_D]),
            vh: plan.add(DType::F16, &[1, HEADS, t, HEAD_D]),
            oh: plan.add(DType::F16, &[1, HEADS, t, HEAD_D]),
            attn: plan.add(DType::F16, &[t, C]),
            proj: plan.add(DType::F16, &[t, C]),
            inter: plan.add(DType::F16, &[t, FFN]),
            ffn: plan.add(DType::F16, &[t, C]),
            scratch: plan.add(DType::F16, &[HEADS, t, t]),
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
    let host = w.arena.download::<f32>(gpu, w.get(name)?)?;
    arena.upload(gpu, scratch, &host)?;
    let half: Vec<half::f16> = host.into_iter().map(half::f16::from_f32).collect();
    arena.upload(gpu, dst, &half)?;
    Ok(())
}

fn linear(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    name: &str,
    x: &Tensor,
    arena: &Arena,
    out: &Tensor,
    t: usize,
    n_in: usize,
    n_out: usize,
) -> Result<()> {
    blas.gemm_f16(gpu, &arena.slice(x), Op::N, &w.arena.slice(w.get(name)?), Op::T, &arena.slice(out), t, n_out, n_in, 1.0, 0.0)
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
    let steps = features.len() / C;
    if features.len() != steps * C || steps == 0 {
        return Err(TtsError::Render(format!("HuBERT needs a whole number of {} wide frames, got {}", C, features.len())));
    }
    let mut plan = ArenaPlan::new();
    let b = Buffers::plan(&mut plan, steps);
    let arena = Arena::new(gpu, &plan)?;

    // The main residual stream is time-major `[steps, C]`. The position convolution needs
    // channels-first `[C, steps]`, so transpose once on the host at each edge.
    let mut xc = vec![half::f16::from_f32(0.0); C * steps];
    for t in 0..steps {
        for c in 0..C {
            xc[c * steps + t] = features[t * C + c];
        }
    }
    arena.upload(gpu, &b.xc, &xc)?;
    let mut x_t = vec![half::f16::from_f32(0.0); steps * C];
    for t in 0..steps {
        for c in 0..C {
            x_t[t * C + c] = features[t * C + c];
        }
    }
    arena.upload(gpu, &b.x, &x_t)?;

    // Position convolution: k=128, p=64 gives steps+1 outputs; the model drops the last one.
    let wf = w
        .arena
        .download::<half::f16>(gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.weight_folded")?)
        .map_err(|e| TtsError::Render(format!("position weight download failed: {e}")))?;
    arena.upload(gpu, &b.pos_w, &wf)?;
    let wb = w
        .arena
        .download::<half::f16>(gpu, w.get("semantic_model.encoder.pos_conv_embed.conv.bias")?)
        .map_err(|e| TtsError::Render(format!("position bias download failed: {e}")))?;
    arena.upload(gpu, &b.pos_b, &wb)?;
    posconv_depthwise(gpu, &arena, &b.xc, &b.pos_w, &b.pos_b, &b.pos, C, steps, 48, 128, 64)?;
    let pos = arena.download::<half::f16>(gpu, &b.pos)?;
    let mut pos_t = vec![half::f16::from_f32(0.0); steps * C];
    for c in 0..C {
        for t in 0..steps {
            pos_t[t * C + c] = pos[c * steps + t];
        }
    }
    arena.upload(gpu, &b.pos_t, &pos_t)?;
    add_into(gpu, &arena, &b.x, &b.pos_t)?;

    local_f32(w, gpu, &arena, "semantic_model.encoder.layer_norm.weight", &b.gamma, &b.local)?;
    local_f32(w, gpu, &arena, "semantic_model.encoder.layer_norm.bias", &b.beta, &b.local)?;
    layernorm(gpu, &arena, &b.x, &b.gamma, &b.beta, &b.normed, EPS)?;
    copy_f16(gpu, &arena, &b.normed, &b.x)?;
    taps("hubert_initial_norm", &arena, &b.x);

    // The semantic features average 13 hidden states: the encoder input and the 12 layer
    // outputs. Accumulate in F32 on the host.
    let mut mean = vec![0.0f32; steps * C];
    accumulate(gpu, &arena, &b.x, &mut mean)?;

    // HuBERT uses the post-norm layer order: attention on the residual stream, then a
    // LayerNorm, then the FFN, then a final LayerNorm. There is no norm before the attention.
    let x = b.x;
    for l in 0..LAYERS {
        let base = format!("semantic_model.encoder.layers.{l}");
        linear(gpu, blas, w, &format!("{base}.attention.q_proj.weight"), &x, &arena, &b.q, steps, C, C)?;
        linear(gpu, blas, w, &format!("{base}.attention.k_proj.weight"), &x, &arena, &b.k, steps, C, C)?;
        linear(gpu, blas, w, &format!("{base}.attention.v_proj.weight"), &x, &arena, &b.v, steps, C, C)?;
        for (name, t) in [("q_proj", &b.q), ("k_proj", &b.k), ("v_proj", &b.v)] {
            bias_add_cols(gpu, &arena, t, &w.arena, w.get(&format!("{base}.attention.{name}.bias"))?)?;
        }
        to_heads(gpu, &arena, &b.q, &b.qh, 1, steps, HEADS, HEAD_D)?;
        to_heads(gpu, &arena, &b.k, &b.kh, 1, steps, HEADS, HEAD_D)?;
        to_heads(gpu, &arena, &b.v, &b.vh, 1, steps, HEADS, HEAD_D)?;
        attention_bidir_grouped(gpu, &arena, &arena, blas, &b.qh, &b.kh, &b.vh, &b.oh, BidirScratch { scores: Some(&b.scratch) }, None)?;
        from_heads(gpu, &arena, &b.oh, &b.attn, 1, steps, HEADS, HEAD_D)?;
        linear(gpu, blas, w, &format!("{base}.attention.out_proj.weight"), &b.attn, &arena, &b.proj, steps, C, C)?;
        bias_add_cols(gpu, &arena, &b.proj, &w.arena, w.get(&format!("{base}.attention.out_proj.bias"))?)?;
        if l == 0 {
            taps("hubert_l0_attention", &arena, &b.proj);
        }
        add_into(gpu, &arena, &x, &b.proj)?;

        // LayerNorm after the attention residual.
        local_f32(w, gpu, &arena, &format!("{base}.layer_norm.weight"), &b.gamma, &b.local)?;
        local_f32(w, gpu, &arena, &format!("{base}.layer_norm.bias"), &b.beta, &b.local)?;
        layernorm(gpu, &arena, &x, &b.gamma, &b.beta, &b.normed, EPS)?;
        copy_f16(gpu, &arena, &b.normed, &x)?;

        linear(gpu, blas, w, &format!("{base}.feed_forward.intermediate_dense.weight"), &x, &arena, &b.inter, steps, C, FFN)?;
        bias_add_cols(gpu, &arena, &b.inter, &w.arena, w.get(&format!("{base}.feed_forward.intermediate_dense.bias"))?)?;
        if l == 0 {
            taps("hubert_l0_inter", &arena, &b.inter);
        }
        bias_gelu(gpu, &arena, &b.inter, &b.zero)?;
        linear(gpu, blas, w, &format!("{base}.feed_forward.output_dense.weight"), &b.inter, &arena, &b.ffn, steps, FFN, C)?;
        bias_add_cols(gpu, &arena, &b.ffn, &w.arena, w.get(&format!("{base}.feed_forward.output_dense.bias"))?)?;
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
    let mut semantic = vec![half::f16::from_f32(0.0); (steps / 2) * C];
    for i in 0..steps / 2 {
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
    blas.gemm_f16(gpu, &w.arena.slice(w.get(name)?), Op::N, &arena.slice(cols), Op::N, &arena.slice(out), cout, t, cin * 3, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("semantic GEMM {name} failed: {e}")))
}

/// A k1 convolution through one GEMM.
fn conv1x1(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    name: &str,
    x: &Tensor,
    arena: &Arena,
    out: &Tensor,
    t: usize,
    c: usize,
) -> Result<()> {
    blas.gemm_f16(gpu, &w.arena.slice(w.get(name)?), Op::N, &arena.slice(x), Op::N, &arena.slice(out), c, t, c, 1.0, 0.0)
        .map_err(|e| TtsError::Render(format!("semantic GEMM {name} failed: {e}")))
}

/// The semantic encoder: a 768-wide k3 conv, two ELU residual blocks with a stride-1
/// downsample conv each. Input `[steps, C]` time-major, output `[C, steps]` channels-first.
pub fn encoder_semantic(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, features: &[half::f16]) -> Result<Vec<half::f16>> {
    let steps = features.len() / C;
    if features.len() != steps * C || steps == 0 {
        return Err(TtsError::Render(format!("the semantic encoder needs a whole number of {C} wide frames, got {}", features.len())));
    }
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F16, &[C, steps]);
    let out = plan.add(DType::F16, &[C, steps]);
    let save = plan.add(DType::F16, &[C, steps]);
    let tmp = plan.add(DType::F16, &[C, steps]);
    let cols = plan.add(DType::F16, &[C * 3, steps]);
    let arena = Arena::new(gpu, &plan)?;
    // Transpose the time-major features to channels-first once.
    let mut xc = vec![half::f16::from_f32(0.0); C * steps];
    for t in 0..steps {
        for c in 0..C {
            xc[c * steps + t] = features[t * C + c];
        }
    }
    arena.upload(gpu, &x, &xc)?;

    conv3(gpu, blas, w, "encoder_semantic.conv.weight", &x, &arena, &cols, &out, steps, C, C)?;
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
            conv3(gpu, blas, w, &format!("{unit}.conv1.weight"), &cur, &arena, &cols, &tmp, steps, C, C)?;
            elu(gpu, &arena, &tmp)?;
            conv1x1(gpu, blas, w, &format!("{unit}.conv2.weight"), &tmp, &arena, &cur, steps, C)?;
            add_into(gpu, &arena, &other, &cur)?;
            std::mem::swap(&mut cur, &mut other);
        }
        conv3(gpu, blas, w, &format!("{base}.conv.weight"), &cur, &arena, &cols, &out, steps, C, C)?;
        bias_add_rows(gpu, &arena, &out, &w.arena, w.get(&format!("{base}.conv.bias"))?)?;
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

/// The HuBERT feature extractor: seven convs with GroupNorm on the first, then LayerNorm and a
/// 512ÔåÆ768 projection. Input is the 16 kHz waveform without the 160-sample pad. Output
/// `[T, C]` time-major.
pub fn hubert_features(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, wave16: &[f32]) -> Result<Vec<half::f16>> {
    // Pad 160 samples at each end, as `_extract_semantic_features` does.
    let mut padded = vec![0.0f32; wave16.len() + 320];
    padded[160..160 + wave16.len()].copy_from_slice(wave16);
    let padded16: Vec<half::f16> = padded.iter().map(|&v| half::f16::from_f32(v)).collect();
    let mut t = padded.len();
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
    blas.gemm_f16(
        gpu,
        &w.arena.slice(w.get("semantic_model.feature_extractor.conv_layers.0.conv.weight")?),
        Op::N,
        &arena.slice(&cols),
        Op::N,
        &arena.slice(&out),
        512,
        tout0,
        10,
        1.0,
        0.0,
    )
    .map_err(|e| TtsError::Render(format!("feature conv0 failed: {e}")))?;
    let gwh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_extractor.conv_layers.0.layer_norm.weight")?)?;
    let gbh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_extractor.conv_layers.0.layer_norm.bias")?)?;
    arena.upload(gpu, &gw, &gwh)?;
    arena.upload(gpu, &gb, &gbh)?;
    jeuvoice_gpu::ops::groupnorm_gelu(gpu, &arena, &out, &gw, &gb, 512, tout0, 1e-5)?;
    x = arena.download::<half::f16>(gpu, &out)?;
    t = tout0;
    let c = 512usize;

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
        blas.gemm_f16(
            gpu,
            &w.arena.slice(w.get(&format!("semantic_model.feature_extractor.conv_layers.{l}.conv.weight"))?),
            Op::N,
            &arena.slice(&cols),
            Op::N,
            &arena.slice(&out),
            c,
            tout,
            c * k,
            1.0,
            0.0,
        )
        .map_err(|e| TtsError::Render(format!("feature conv{l} failed: {e}")))?;
        jeuvoice_gpu::ops::gelu(gpu, &arena, &out)?;
        x = arena.download::<half::f16>(gpu, &out)?;
        t = tout;
    }

    // Feature projection: LayerNorm(512), then Linear 512ÔåÆ768.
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
    let gh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_projection.layer_norm.weight")?)?;
    let bh = w.arena.download::<f32>(gpu, w.get("semantic_model.feature_projection.layer_norm.bias")?)?;
    arena.upload(gpu, &scratch, &gh)?;
    let gh16: Vec<half::f16> = gh.into_iter().map(half::f16::from_f32).collect();
    arena.upload(gpu, &gamma, &gh16)?;
    let bh16: Vec<half::f16> = bh.into_iter().map(half::f16::from_f32).collect();
    arena.upload(gpu, &beta, &bh16)?;
    layernorm(gpu, &arena, &xin, &gamma, &beta, &normed, EPS)?;
    blas.gemm_f16(
        gpu,
        &arena.slice(&normed),
        Op::N,
        &w.arena.slice(w.get("semantic_model.feature_projection.projection.weight")?),
        Op::T,
        &arena.slice(&out),
        t,
        C,
        c,
        1.0,
        0.0,
    )
    .map_err(|e| TtsError::Render(format!("feature projection failed: {e}")))?;
    bias_add_cols(gpu, &arena, &out, &w.arena, w.get("semantic_model.feature_projection.projection.bias")?)?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// `fc` on the concatenated `[acoustic 256 | semantic 768]` features. Returns `[1024, steps]`.
pub fn fc(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, acoustic: &[half::f16], semantic: &[half::f16]) -> Result<Vec<half::f16>> {
    let (ca, cs) = (256usize, C);
    let steps = acoustic.len() / ca;
    if acoustic.len() != ca * steps || semantic.len() != cs * steps || steps == 0 {
        return Err(TtsError::Render("fc: the acoustic or semantic feature count is wrong".into()));
    }
    let mut x = vec![half::f16::from_f32(0.0); (ca + cs) * steps];
    x[..ca * steps].copy_from_slice(acoustic);
    x[ca * steps..].copy_from_slice(semantic);
    let mut plan = ArenaPlan::new();
    let xin = plan.add(DType::F16, &[ca + cs, steps]);
    let out = plan.add(DType::F16, &[ca + cs, steps]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &xin, &x)?;
    blas.gemm_f16(
        gpu,
        &w.arena.slice(w.get("fc.weight")?),
        Op::N,
        &arena.slice(&xin),
        Op::N,
        &arena.slice(&out),
        ca + cs,
        steps,
        ca + cs,
        1.0,
        0.0,
    )
    .map_err(|e| TtsError::Render(format!("fc GEMM failed: {e}")))?;
    bias_add_rows(gpu, &arena, &out, &w.arena, w.get("fc.bias")?)?;
    Ok(arena.download::<half::f16>(gpu, &out)?)
}

/// The 8-quantizer RVQ encode on `[1024, steps]` F16 embeddings. Returns codebook-major ids
/// `[8, steps]`.
pub fn rvq_encode(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, embeddings: &[half::f16]) -> Result<Vec<i32>> {
    let dim = 64usize;
    let n_codes = 1024usize;
    let steps = embeddings.len() / n_codes;
    if embeddings.len() != n_codes * steps || steps == 0 {
        return Err(TtsError::Render("rvq_encode: the feature count is wrong".into()));
    }
    let mut residual = embeddings.to_vec();
    let mut ids = vec![0i32; 8 * steps];
    for q in 0..8 {
        let codes = w.arena.download::<half::f16>(gpu, w.get(&format!("quantizer.quantizers.{q}.codebook.embed"))?)?;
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
        let r = plan.add(DType::F16, &[n_codes, steps]);
        let proj = plan.add(DType::F16, &[dim, steps]);
        let tn = plan.add(DType::F32, &[n_codes]);
        let ids_t = plan.add(DType::I32, &[steps]);
        let dec_in = plan.add(DType::F16, &[dim, steps]);
        let decoded = plan.add(DType::F16, &[n_codes, steps]);
        let tc = plan.add(DType::F16, &[n_codes, dim]);
        let arena = Arena::new(gpu, &plan)?;
        arena.upload(gpu, &r, &residual)?;
        arena.upload(gpu, &tn, &norms)?;
        arena.upload(gpu, &tc, &codes)?;

        blas.gemm_f16(
            gpu,
            &w.arena.slice(w.get(&format!("quantizer.quantizers.{q}.project_in.weight"))?),
            Op::N,
            &arena.slice(&r),
            Op::N,
            &arena.slice(&proj),
            dim,
            steps,
            n_codes,
            1.0,
            0.0,
        )
        .map_err(|e| TtsError::Render(format!("rvq project_in {q} failed: {e}")))?;
        bias_add_rows(gpu, &arena, &proj, &w.arena, w.get(&format!("quantizer.quantizers.{q}.project_in.bias"))?)?;
        jeuvoice_gpu::ops::nearest_code(gpu, &arena, &proj, &arena, &tc, &arena, &tn, &arena, &ids_t)?;
        let frame_ids = arena.download::<i32>(gpu, &ids_t)?;

        // Gather the chosen code rows and project them back.
        let mut di = vec![half::f16::from_f32(0.0); dim * steps];
        for (t, &id) in frame_ids.iter().enumerate() {
            for d in 0..dim {
                di[d * steps + t] = codes[id as usize * dim + d];
            }
        }
        arena.upload(gpu, &dec_in, &di)?;
        blas.gemm_f16(
            gpu,
            &w.arena.slice(w.get(&format!("quantizer.quantizers.{q}.project_out.weight"))?),
            Op::N,
            &arena.slice(&dec_in),
            Op::N,
            &arena.slice(&decoded),
            n_codes,
            steps,
            dim,
            1.0,
            0.0,
        )
        .map_err(|e| TtsError::Render(format!("rvq project_out {q} failed: {e}")))?;
        bias_add_rows(gpu, &arena, &decoded, &w.arena, w.get(&format!("quantizer.quantizers.{q}.project_out.bias"))?)?;
        let dec = arena.download::<half::f16>(gpu, &decoded)?;
        for (r, d) in residual.iter_mut().zip(&dec) {
            *r = half::f16::from_f32(r.to_f32() - d.to_f32());
        }
        ids[q * steps..(q + 1) * steps].copy_from_slice(&frame_ids);
    }
    Ok(ids)
}

/// An F32 k-convolution through im2col and cuBLAS, with a pad on both sides. Channels-first.
#[allow(clippy::too_many_arguments)]
fn conv_f32(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    weight: &str,
    bias: &Option<String>,
    input: &[f32],
    t: usize,
    cin: usize,
    cout: usize,
    kk: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
) -> Result<Vec<f32>> {
    let tout = (t + 2 * pad - dilation * (kk - 1) - 1) / stride + 1;
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F32, &[cin, t]);
    let cols = plan.add(DType::F32, &[cin * kk, tout]);
    let out = plan.add(DType::F32, &[cout, tout]);
    let b = plan.add(DType::F32, &[cout]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    jeuvoice_gpu::ops::conv1d_im2col_gen_f32(gpu, &arena, &x, &cols, t, tout, kk, stride, pad, dilation)?;
    blas.gemm_f32(
        gpu,
        &w.arena.slice(w.get(weight)?),
        Op::N,
        &arena.slice(&cols),
        Op::N,
        &arena.slice(&out),
        cout,
        tout,
        cin * kk,
        1.0,
        0.0,
    )
    .map_err(|e| TtsError::Render(format!("acoustic GEMM {weight} failed: {e}")))?;
    if let Some(name) = bias {
        arena.upload(gpu, &b, &host_bias(w, gpu, name, cout)?)?;
        jeuvoice_gpu::ops::bias_add_rows_f32(gpu, &arena, &out, &arena, &b)?;
    }
    Ok(arena.download::<f32>(gpu, &out)?)
}

/// Read a bias vector of `n` values from the encoder weights as a flat F32 vector.
fn host_bias(w: &EncoderWeights, gpu: &Gpu, name: &str, n: usize) -> Result<Vec<f32>> {
    Ok(w.arena.download::<f32>(gpu, &w.get(name)?.reshaped(&[1, n]))?)
}

/// Snake on a channels-first F32 host vector, run on the GPU.
fn snake_f32_host(gpu: &Gpu, w: &EncoderWeights, name: &str, input: &[f32], t: usize, c: usize) -> Result<Vec<f32>> {
    let mut plan = ArenaPlan::new();
    let x = plan.add(DType::F32, &[c, t]);
    let a = plan.add(DType::F32, &[c]);
    let arena = Arena::new(gpu, &plan)?;
    arena.upload(gpu, &x, input)?;
    arena.upload(gpu, &a, &host_bias(w, gpu, name, c)?)?;
    jeuvoice_gpu::ops::snake_f32(gpu, &arena, &x, &arena, &a)?;
    Ok(arena.download::<f32>(gpu, &x)?)
}

/// One F32 DAC residual unit: snake, k7 dilated conv, snake, k1 conv, plus the input.
fn acoustic_residual_f32(
    gpu: &Gpu,
    blas: &Blas,
    w: &EncoderWeights,
    base: &str,
    input: &[f32],
    t: usize,
    c: usize,
    dilation: usize,
) -> Result<Vec<f32>> {
    let s1 = snake_f32_host(gpu, w, &format!("{base}.snake1.alpha"), input, t, c)?;
    let conv = conv_f32(
        gpu,
        blas,
        w,
        &format!("{base}.conv1.weight"),
        &Some(format!("{base}.conv1.bias")),
        &s1,
        t,
        c,
        c,
        7,
        1,
        3 * dilation,
        dilation,
    )?;
    let s2 = snake_f32_host(gpu, w, &format!("{base}.snake2.alpha"), &conv, t, c)?;
    let out = conv_f32(gpu, blas, w, &format!("{base}.conv2.weight"), &Some(format!("{base}.conv2.bias")), &s2, t, c, c, 1, 1, 0, 1)?;
    let mut sum = out;
    for (a, b) in sum.iter_mut().zip(input) {
        *a += b;
    }
    Ok(sum)
}

/// The DAC acoustic encoder in F32: 24 kHz waveform in, `[256, 186]` features out.
pub fn acoustic_encoder(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, wave: &[f32]) -> Result<Vec<f32>> {
    let mut t = wave.len();
    let mut x = conv_f32(
        gpu,
        blas,
        w,
        "acoustic_encoder.conv1.weight",
        &Some("acoustic_encoder.conv1.bias".to_string()),
        wave,
        t,
        1,
        64,
        7,
        1,
        3,
        1,
    )?;
    let mut c = DAC_CHANNELS[0];

    for b in 0..DAC_STRIDES.len() {
        let co = DAC_CHANNELS[b + 1];
        let stride = DAC_STRIDES[b];
        let base = format!("acoustic_encoder.block.{b}");
        let mut cur = acoustic_residual_f32(gpu, blas, w, &format!("{base}.res_unit1"), &x, t, c, 1)?;
        cur = acoustic_residual_f32(gpu, blas, w, &format!("{base}.res_unit2"), &cur, t, c, 3)?;
        cur = acoustic_residual_f32(gpu, blas, w, &format!("{base}.res_unit3"), &cur, t, c, 9)?;
        cur = snake_f32_host(gpu, w, &format!("{base}.snake1.alpha"), &cur, t, c)?;
        let pad = stride.div_ceil(2);
        cur = conv_f32(
            gpu,
            blas,
            w,
            &format!("{base}.conv1.weight"),
            &Some(format!("{base}.conv1.bias")),
            &cur,
            t,
            c,
            co,
            2 * stride,
            stride,
            pad,
            1,
        )?;
        t /= stride;
        c = co;
        x = cur;
    }
    let s = snake_f32_host(gpu, w, "acoustic_encoder.snake1.alpha", &x, t, c)?;
    conv_f32(gpu, blas, w, "acoustic_encoder.conv2.weight", &Some("acoustic_encoder.conv2.bias".to_string()), &s, t, c, 256, 3, 1, 1, 1)
}

/// The public entry point: a trimmed 24 kHz waveform and its 16 kHz resample in, the
/// codebook-major prompt ids `[8, T]` out. The caller resamples with `jeuvoice_core`.
pub fn encode_wav(gpu: &Gpu, blas: &Blas, w: &EncoderWeights, wave24: &[f32], wave16: &[f32]) -> Result<Vec<i32>> {
    let features = hubert_features(gpu, blas, w, wave16)?;
    let hub = hubert_encoder_with_taps(gpu, blas, w, &features, &mut |_, _, _| {})?;
    let semantic = encoder_semantic(gpu, blas, w, &hub.semantic)?;
    let acoustic: Vec<half::f16> = acoustic_encoder(gpu, blas, w, wave24)?.into_iter().map(half::f16::from_f32).collect();
    let emb = fc(gpu, blas, w, &acoustic, &semantic)?;
    rvq_encode(gpu, blas, w, &emb)
}

/// `encode_wav` on a worker thread that keeps the model loaded, so a second clip does not pay
/// the 2 second model load again. The first call loads the audio tokenizer from the model
/// folder and opens the first card.
pub fn encode_reference(wave24: &[f32], wave16: &[f32]) -> Result<Vec<i32>> {
    let sender = encoder_sender();
    let (reply, answer) = std::sync::mpsc::channel::<std::result::Result<Vec<i32>, String>>();
    sender
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .send(Message::Encode { wave24: wave24.to_vec(), wave16: wave16.to_vec(), reply })
        .map_err(|_| TtsError::Render("the encoder thread stopped".into()))?;
    answer.recv().map_err(|_| TtsError::Render("the encoder thread stopped".into()))?.map_err(TtsError::Render)
}

/// Free the video memory the encoder holds. The next `encode_reference` loads it again.
///
/// The engine needs the card for the main model, and the two do not fit together on a 4 GB
/// card with a long reference clip, so the app calls this before it starts a render. The call
/// waits until the encoder thread has dropped the model: a render that follows a return from
/// this function finds the memory free.
pub fn release_encoder() -> Result<()> {
    let Some(sender) = ENCODER.get() else { return Ok(()) };
    let (reply, answer) = std::sync::mpsc::channel();
    sender.lock().unwrap_or_else(|e| e.into_inner()).send(Message::Release { reply }).map_err(|_| TtsError::Render(STOPPED.into()))?;
    wait_release(&answer, RELEASE_LIMIT)
}

/// How long a release waits for the encoder thread. Dropping the model is a free of about
/// 1 GB, which takes well under a second, so 5 s means something is wrong.
const RELEASE_LIMIT: std::time::Duration = std::time::Duration::from_secs(5);

const STOPPED: &str = "the voice encoder thread stopped. Restart JeuVoice.";

/// True while the encoder thread holds its model on the card. The app's card owner reads this
/// to keep one model family on a 4 GB card.
pub fn encoder_holds_card() -> bool {
    HOLDS.load(std::sync::atomic::Ordering::SeqCst)
}

static HOLDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Wait for the encoder thread to answer a release. `limit` is there for a test.
fn wait_release(answer: &std::sync::mpsc::Receiver<()>, limit: std::time::Duration) -> Result<()> {
    use std::sync::mpsc::RecvTimeoutError;
    match answer.recv_timeout(limit) {
        Ok(()) => Ok(()),
        Err(RecvTimeoutError::Timeout) => Err(TtsError::Render(format!(
            "the voice encoder did not free the graphics card within {} seconds. Close other apps that use the graphics card and try again.",
            limit.as_secs()
        ))),
        Err(RecvTimeoutError::Disconnected) => Err(TtsError::Render(STOPPED.into())),
    }
}

enum Message {
    Encode {
        wave24: Vec<f32>,
        wave16: Vec<f32>,
        reply: std::sync::mpsc::Sender<std::result::Result<Vec<i32>, String>>,
    },
    /// Drop the model, then answer.
    Release {
        reply: std::sync::mpsc::Sender<()>,
    },
}

static ENCODER: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Message>>> = std::sync::OnceLock::new();

/// The channel to the encoder thread, started on first use.
fn encoder_sender() -> &'static std::sync::Mutex<std::sync::mpsc::Sender<Message>> {
    ENCODER.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<Message>();
        std::thread::Builder::new().name("jeuvoice-encoder".into()).spawn(move || encoder_worker(rx)).expect("the encoder thread starts");
        std::sync::Mutex::new(tx)
    })
}

/// Holds the model between messages. `None` after a release.
fn encoder_worker(rx: std::sync::mpsc::Receiver<Message>) {
    let mut model: Option<(Gpu, Blas, EncoderWeights)> = None;
    while let Ok(message) = rx.recv() {
        match message {
            Message::Release { reply } => {
                model = None;
                HOLDS.store(false, std::sync::atomic::Ordering::SeqCst);
                // The answer tells the caller that the memory is free now.
                reply.send(()).ok();
            }
            Message::Encode { wave24, wave16, reply } => {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    (|| -> std::result::Result<Vec<i32>, String> {
                        if model.is_none() {
                            let gpu = Gpu::open(0).map_err(|e| e.to_string())?;
                            let blas = Blas::load(&gpu).map_err(|e| e.to_string())?;
                            let root = crate::config::default_cache_root();
                            let over = std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok();
                            let dir = crate::config::model_dir(&root, over.as_deref()).map_err(|e| e.to_string())?;
                            let w = EncoderWeights::load(&gpu, &dir).map_err(|e| e.to_string())?;
                            model = Some((gpu, blas, w));
                            HOLDS.store(true, std::sync::atomic::Ordering::SeqCst);
                        }
                        let Some((gpu, blas, w)) = model.as_ref() else {
                            return Err("the encoder did not load".into());
                        };
                        encode_wav(gpu, blas, w, &wave24, &wave16).map_err(|e| e.to_string())
                    })()
                }));
                match result {
                    Ok(result) => {
                        reply.send(result).ok();
                    }
                    Err(_) => {
                        // A panic: drop the model, free the card and stay alive for the next
                        // message. The next encode loads the encoder again from a clean state.
                        model = None;
                        HOLDS.store(false, std::sync::atomic::Ordering::SeqCst);
                        reply.send(Err("the voice encoder failed on the graphics card. The card is free; try again.".into())).ok();
                    }
                }
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    /// The wait must cover the work of the thread: the call returns after the answer, not
    /// before it. A render that follows must not find the card full.
    #[test]
    fn a_release_waits_for_the_encoder_thread() {
        let (reply, answer) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            reply.send(()).ok();
        });
        let started = Instant::now();
        wait_release(&answer, Duration::from_secs(5)).unwrap();
        assert!(started.elapsed() >= Duration::from_millis(55), "the call returned before the thread answered: {:?}", started.elapsed());
    }

    #[test]
    fn a_silent_release_gives_a_plain_error_after_the_limit() {
        let (_reply, answer) = mpsc::channel::<()>();
        let err = wait_release(&answer, Duration::from_millis(20)).unwrap_err().to_string();
        assert!(err.contains("did not free the graphics card"), "{err}");
        assert!(err.contains("Close other apps"), "the error says what to do: {err}");
    }

    #[test]
    fn a_stopped_encoder_thread_gives_a_plain_error() {
        let (reply, answer) = mpsc::channel::<()>();
        drop(reply);
        let err = wait_release(&answer, Duration::from_secs(1)).unwrap_err().to_string();
        assert!(err.contains("stopped"), "{err}");
    }

    /// No encoder ever ran in this process, so there is nothing to free.
    #[test]
    fn a_release_without_an_encoder_is_free() {
        release_encoder().unwrap();
    }
}
