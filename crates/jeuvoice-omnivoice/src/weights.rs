//! The OmniVoice weights and the activations of one pass, in one arena, with the LoRA
//! adapter merged on the host (plan Phase 2, Task 6).
//!
//! The checkpoint stores every weight as f32. The arena takes the matrices as **f16** (the
//! model is 612.6M parameters, so f16 is 1.23 GB instead of 2.45 GB and a 4 GB card still
//! fits), and the norms as **f32** (hard rule 5). The LoRA merge runs in f32 before the
//! conversion, so the rounding happens once.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Instant;

use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Graph, Tensor};

use crate::config::OmniVoiceConfig;
use crate::index::TensorIndex;
use crate::lora::{AdapterScale, LORA_A, Shapes, check_adapter, interpolate_into, merge_into, other_half, replaced_name};
use crate::{Result, TtsError};

/// The most positions one pass can hold, from the decode plan. A render of 8.4 s uses 486; the
/// prompt and the target of a long take stay under 1024.
pub const T_MAX: usize = crate::decode::T_MAX;
/// The two rows of a pass: the conditioned and the unconditioned input of the guidance.
pub const BATCH: usize = 2;

/// The activations of one pass, flattened over the batch: a row of the sequence is one row of
/// the tensors, so the GEMMs and the row kernels take slices with `Tensor::rows`.
pub struct Activations {
    /// `[batches·t, hidden]` f32: the residual stream.
    pub x: Tensor,
    /// `[batches·t, hidden]` f16: the LayerNorm output, the GEMM input.
    pub h: Tensor,
    /// `[batches·t, q_width + 2·kv_width]` f16: the fused attention projection, q | k | v
    /// side by side in one matrix (P3).
    pub qkv: Tensor,
    /// `[batches, heads_q, t, head_dim]` f16: the queries with the head layout of attention.
    pub q: Tensor,
    /// `[batches, heads_kv, t, head_dim]` f16.
    pub k: Tensor,
    pub v: Tensor,
    /// `[codebooks·t]` f32 and i32: the guided confidence and the picked token of every pair.
    pub conf: Tensor,
    pub pick: Tensor,
    /// `[batches·codebooks, t]` i32: the token ids of the pass, uploaded by the forward pass.
    pub ids: Tensor,
    /// `[batches, t]` i32: 1 where the position is an audio frame, else 0.
    pub mask: Tensor,
    /// `[batches]` i32: the real length of each row of a padded pass.
    pub valid: Tensor,
    /// `[batches, heads_q, t, head_dim]` f16: the attention output.
    pub att: Tensor,
    /// `[batches·t, q_width]` f16: the attention output in the row layout.
    pub att_row: Tensor,
    /// `[batches·t, d_mlp]` f16: `silu(gate)·up`, the input of the down projection.
    pub gate: Tensor,
    /// `[batches·t, 2·d_mlp]` f16: the fused MLP projection, gate | up side by side (P3).
    pub gate_up: Tensor,
    /// `[batches·t, audio_head_rows]` f32: the logits of every codebook.
    pub logits: Tensor,
    /// `[batches·t, d_mlp]` i8 and `[batches·t]` f16: the quantized GEMM input of the W8A8 path
    /// and its per-row scale. The largest GEMM width is the MLP's 3072.
    pub x_i8: Tensor,
    pub x_scale: Tensor,
    /// `[batches·t, 2·d_mlp]` i32: the int8 product of the W8A8 path before the scales.
    pub acc_i32: Tensor,
    /// `[head_dim / 2]` f32: the RoPE inverse frequencies.
    pub inv_freq: Tensor,
}

impl Activations {
    pub fn plan(plan: &mut jeuvoice_gpu::ArenaPlan, cfg: &OmniVoiceConfig) -> Activations {
        use jeuvoice_gpu::DType;
        let (d, q_w, kv_w, mlp) = (cfg.hidden_size, cfg.q_width(), cfg.kv_width(), cfg.intermediate_size);
        let (t, b, hq, hkv, hd) =
            (crate::weights::T_MAX, crate::weights::BATCH, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim);
        let rows = b * t;
        Activations {
            x: plan.add(DType::F32, &[rows, d]),
            h: plan.add(DType::F16, &[rows, d]),
            qkv: plan.add(DType::F16, &[rows, q_w + 2 * kv_w]),
            q: plan.add(DType::F16, &[b, hq, t, hd]),
            k: plan.add(DType::F16, &[b, hkv, t, hd]),
            v: plan.add(DType::F16, &[b, hkv, t, hd]),
            att: plan.add(DType::F16, &[b, hq, t, hd]),
            att_row: plan.add(DType::F16, &[rows, q_w]),
            gate: plan.add(DType::F16, &[rows, mlp]),
            gate_up: plan.add(DType::F16, &[rows, 2 * mlp]),
            logits: plan.add(DType::F32, &[rows, cfg.audio_head_rows()]),
            x_i8: plan.add(DType::I8, &[rows, mlp]),
            x_scale: plan.add(DType::F16, &[rows]),
            acc_i32: plan.add(DType::I32, &[rows, 2 * mlp]),
            inv_freq: plan.add(DType::F32, &[hd / 2]),
            conf: plan.add(DType::F32, &[cfg.num_audio_codebook * t]),
            pick: plan.add(DType::I32, &[cfg.num_audio_codebook * t]),
            ids: plan.add(DType::I32, &[b * cfg.num_audio_codebook, t]),
            mask: plan.add(DType::I32, &[b, t]),
            valid: plan.add(DType::I32, &[b]),
        }
    }
}

/// How the linear matrices of the 28 blocks are stored on the card.
///
/// `F16` is the engine of 2026-12-06: every weight is f16 (1.23 GB of backbone weights).
/// `Int8` keeps the four linear matrices of each block (qkv, o, gate_up, down) as int8 codes with
/// one f16 scale per output channel: the backbone drops to about two thirds, the activations stay
/// f16 and the kernel dequantizes the weights (W8A16).
/// `W8A8` adds the activation quantize and SmoothQuant: the codes carry the per-input-channel
/// scale of the fold, the activations are int8 per row, and the product runs on the int8 tensor
/// cores at about twice the f16 rate. The embeddings, the norms and the audio head stay f16.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    F16,
    Int8,
    W8A8,
}

impl WeightFormat {
    /// The name the weight cache key and the environment variable use.
    pub fn tag(self) -> &'static str {
        match self {
            WeightFormat::F16 => "f16",
            WeightFormat::Int8 => "int8",
            WeightFormat::W8A8 => "w8a8",
        }
    }

    /// The format of `JEUVOICE_WEIGHTS`, or `None` for an unknown word.
    pub fn from_tag(text: &str) -> Option<WeightFormat> {
        match text.trim().to_ascii_lowercase().as_str() {
            "f16" => Some(WeightFormat::F16),
            "int8" => Some(WeightFormat::Int8),
            "w8a8" => Some(WeightFormat::W8A8),
            _ => None,
        }
    }

    /// True for a format that holds the block matrices as int8 codes.
    pub fn is_int8(self) -> bool {
        matches!(self, WeightFormat::Int8 | WeightFormat::W8A8)
    }
}

/// The projections of one block that a keep list can name.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Projection {
    Qkv,
    O,
    GateUp,
    Down,
}

impl Projection {
    /// The projection a weight name belongs to, or `None` for anything else.
    pub fn of(name: &str) -> Option<(usize, Projection)> {
        let layer = name.strip_prefix("llm.layers.")?.split('.').next()?.parse::<usize>().ok()?;
        let kind = if name.ends_with(".self_attn.qkv_proj.weight") {
            Projection::Qkv
        } else if name.ends_with(".self_attn.o_proj.weight") {
            Projection::O
        } else if name.ends_with(".mlp.gate_up_proj.weight") {
            Projection::GateUp
        } else if name.ends_with(".mlp.down_proj.weight") {
            Projection::Down
        } else {
            return None;
        };
        Some((layer, kind))
    }
}

/// The block matrices that stay f16 in an int8 run.
///
/// The spec is a comma separated list, each item one of
/// * `qkv`, `o`, `gate_up`, `down`: that projection in every layer;
/// * `layer3`: all four projections of layer 3;
/// * `layer3:down`: one projection of one layer.
///
/// An empty spec keeps nothing, which is the plain W8A8 run.
#[derive(Debug, Clone, Default)]
pub struct KeepF16 {
    rules: Vec<(Option<usize>, Option<Projection>)>,
    /// True for a `!` spec: the rules name what stays f16 by *not* matching.
    drop_list: bool,
    spec: String,
}

impl KeepF16 {
    /// A spec that starts with `!` is a drop list: it keeps every projection the list does not
    /// name, which is how "quantize only this one" is written (`!layer3:down`).
    pub fn parse(spec: &str) -> Result<KeepF16> {
        let spec = spec.trim();
        let (drop_list, body) = match spec.strip_prefix('!') {
            Some(rest) => (true, rest),
            None => (false, spec),
        };
        let mut rules = Vec::new();
        for item in body.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let (layer, kind) = match item.split_once(':') {
                Some((layer, kind)) => {
                    let layer = parse_layer(layer.strip_prefix("layer").unwrap_or(layer))?;
                    (Some(layer), Some(parse_projection(kind)?))
                }
                None => match item.strip_prefix("layer") {
                    Some(number) => (Some(parse_layer(number)?), None),
                    None => (None, Some(parse_projection(item)?)),
                },
            };
            rules.push((layer, kind));
        }
        Ok(KeepF16 { rules, drop_list, spec: spec.to_string() })
    }

    pub fn keeps(&self, name: &str) -> bool {
        if self.rules.is_empty() {
            return false;
        }
        let Some((layer, kind)) = Projection::of(name) else { return false };
        let named = self.rules.iter().any(|(l, k)| l.is_none_or(|l| l == layer) && k.is_none_or(|k| k == kind));
        if self.drop_list { !named } else { named }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// The spec as it was written, for the cache key and the report.
    pub fn spec(&self) -> &str {
        &self.spec
    }

    /// The weights a spec keeps, for a report.
    pub fn names(&self, layers: usize) -> Vec<String> {
        let mut out = Vec::new();
        for layer in 0..layers {
            for kind in [Projection::Qkv, Projection::O, Projection::GateUp, Projection::Down] {
                let name = weight_name(layer, kind);
                if self.keeps(&name) {
                    out.push(name);
                }
            }
        }
        out
    }
}

fn parse_layer(text: &str) -> Result<usize> {
    text.trim().parse().map_err(|_| TtsError::ModelLoad(format!("the keep list has no layer number in {text:?}")))
}

fn parse_projection(text: &str) -> Result<Projection> {
    match text.trim() {
        "qkv" => Ok(Projection::Qkv),
        "o" => Ok(Projection::O),
        "gate_up" => Ok(Projection::GateUp),
        "down" => Ok(Projection::Down),
        other => Err(TtsError::ModelLoad(format!("the keep list knows qkv, o, gate_up and down, not {other:?}"))),
    }
}

/// The weight name of one projection of one layer, as the checkpoint and the cache name it.
pub fn weight_name(layer: usize, kind: Projection) -> String {
    format!(
        "llm.layers.{layer}.{}",
        match kind {
            Projection::Qkv => "self_attn.qkv_proj.weight",
            Projection::O => "self_attn.o_proj.weight",
            Projection::GateUp => "mlp.gate_up_proj.weight",
            Projection::Down => "mlp.down_proj.weight",
        }
    )
}
/// True for the four linear matrices of a block that the int8 path quantizes. The embeddings,
/// the norms and the audio head never match.
fn quantizable(name: &str) -> bool {
    name.ends_with(".self_attn.qkv_proj.weight")
        || name.ends_with(".self_attn.o_proj.weight")
        || name.ends_with(".mlp.gate_up_proj.weight")
        || name.ends_with(".mlp.down_proj.weight")
}

/// True for a linear whose `1/s` rides in the norm weight (qkv and gate_up).
fn folds_into_norm(name: &str) -> bool {
    name.ends_with(".self_attn.qkv_proj.weight") || name.ends_with(".mlp.gate_up_proj.weight")
}

/// The per-input-channel SmoothQuant scale of one linear: `s = max|X|^alpha / max|W|^(1-alpha)`.
///
/// `max_x` is the per-channel maximum of the input activations over the calibration sentences and
/// `max_w` the per-channel maximum of the weight over its output channels (the same vector for
/// every row). Both are clamped away from zero, and `s` is clamped to `1e-3 ..= 1e3`, so a channel
/// that is zero in one side cannot make the fold explode.
pub fn smooth_scales(max_x: &[f32], max_w: &[f32], alpha: f32) -> Vec<f32> {
    assert_eq!(max_x.len(), max_w.len(), "smooth_scales: the two vectors differ in width");
    max_x
        .iter()
        .zip(max_w)
        .map(|(&x, &w)| {
            let s = x.max(1e-8).powf(alpha) / w.max(1e-8).powf(1.0 - alpha);
            s.clamp(1e-3, 1e3)
        })
        .collect()
}

/// The per-channel maximum of `|w[i][j]|` over the rows of a `[rows, cols]` row-major matrix.
pub fn channel_max(values: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(values.len(), rows * cols, "channel_max: the values do not fill {rows} rows of {cols}");
    let mut out = vec![0.0f32; cols];
    for r in 0..rows {
        for (j, &v) in values[r * cols..(r + 1) * cols].iter().enumerate() {
            if v.abs() > out[j] {
                out[j] = v.abs();
            }
        }
    }
    out
}

/// The suffix of the int8 codes and of their scales in the cache and the host copy.
const INT8_SUFFIX: &str = "#int8";
const SCALE_SUFFIX: &str = "#scale";
const DIVISOR_SUFFIX: &str = "#s";

/// The per-input-channel maxima of the four block linears, from a calibration run.
///
/// This is what SmoothQuant needs: the `max|X|` of every input channel of qkv, o, gate_up and
/// down, over a handful of sentences, plus the `alpha` the file was made with.
pub struct SmoothStats {
    pub alpha: f32,
    pub max_x: HashMap<String, Vec<f32>>,
}

impl SmoothStats {
    /// The file of one model: the f16 weight key, so a new adapter or scale needs a new run.
    pub fn path(cache_dir: &Path, model_dir: &Path, adapter: Option<&Path>, strength: f32) -> Result<PathBuf> {
        let key = weights_key(model_dir, adapter, strength)?;
        Ok(cache_dir.join(format!("smooth-{key}.json")))
    }

    pub fn load(path: &Path) -> Result<SmoothStats> {
        let bytes = std::fs::read(path).map_err(|e| {
            TtsError::ModelLoad(format!("{}: {e}. Run `bench calibrate` to write the SmoothQuant stats first", path.display()))
        })?;
        let json: serde_json::Value =
            serde_json::from_slice(&bytes).map_err(|e| TtsError::ModelLoad(format!("{}: {e}", path.display())))?;
        let alpha = json["alpha"].as_f64().unwrap_or(0.5) as f32;
        let mut max_x = HashMap::new();
        if let Some(map) = json["max_x"].as_object() {
            for (name, list) in map {
                let values: Vec<f32> =
                    list.as_array().map(|a| a.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default();
                if !values.is_empty() {
                    max_x.insert(name.clone(), values);
                }
            }
        }
        Ok(SmoothStats { alpha, max_x })
    }

    pub fn max_x_of(&self, name: &str) -> Option<&[f32]> {
        self.max_x.get(name).map(Vec::as_slice)
    }

    /// Write the stats for the next W8A8 load. The bench writes them after a calibration run.
    pub fn write(&self, path: &Path) -> Result<()> {
        let mut map = serde_json::Map::with_capacity(self.max_x.len());
        for (name, values) in &self.max_x {
            map.insert(name.clone(), serde_json::Value::from(values.iter().map(|&v| v as f64).collect::<Vec<f64>>()));
        }
        let json = serde_json::json!({ "alpha": self.alpha, "max_x": map });
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| TtsError::ModelLoad(format!("{}: {e}", dir.display())))?;
        }
        std::fs::write(path, serde_json::to_vec(&json).map_err(|e| TtsError::ModelLoad(e.to_string()))?)
            .map_err(|e| TtsError::ModelLoad(format!("{}: {e}", path.display())))
    }
}

/// The test of the fold: with `alpha` 0 the SmoothQuant scale is 1 and the W8A8 math is the plain
/// per-channel quantization of the weights.
pub fn smooth_alpha(stats: &SmoothStats) -> f32 {
    stats.alpha
}

/// The linear whose output a norm feeds, so the norm's weight can carry the `1/s` fold.
fn linear_of_norm(norm: &str) -> Option<String> {
    if norm.ends_with(".input_layernorm.weight") {
        Some(norm.replace(".input_layernorm.weight", ".self_attn.qkv_proj.weight"))
    } else if norm.ends_with(".post_attention_layernorm.weight") {
        Some(norm.replace(".post_attention_layernorm.weight", ".mlp.gate_up_proj.weight"))
    } else {
        None
    }
}

/// Every weight of the checkpoint by its file name, in the arena, plus the activations.
pub struct OmniVoiceWeights {
    /// Captured forward graphs, keyed by the number of positions and the first row of the
    /// logits that the pass writes. Declared before `arena` so drop destroys the graphs before
    /// the buffers their nodes read.
    pub graphs: Mutex<HashMap<(usize, usize), Graph>>,
    pub arena: Arena,
    pub act: Activations,
    pub weight_bytes: usize,
    pub activation_bytes: usize,
    /// The seconds the load took, the LoRA merge and the uploads included.
    pub load_seconds: f64,
    /// How the block matrices are stored.
    pub format: WeightFormat,
    tensors: HashMap<String, Tensor>,
    /// The int8 codes and the f16 scales of the quantized matrices, by weight name.
    int8: HashMap<String, (Tensor, Tensor)>,
    /// The SmoothQuant divisor `s` per input channel, for the linears that do not fold it into a
    /// norm (o_proj and down_proj). The activation quantizer divides by it. Empty for the f16 and
    /// W8A16 formats.
    inv_s: HashMap<String, Tensor>,
}

/// True when this weight stays in f32: the norms (the LayerNorm and the per-head q/k norm).
fn stays_f32(name: &str) -> bool {
    name.contains("norm")
}

/// One weight in host RAM, already in the dtype the card takes.
pub struct HostTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: HostData,
}

pub enum HostData {
    F16(Vec<half::f16>),
    F32(Vec<f32>),
    I8(Vec<i8>),
}

impl HostData {
    fn bytes(&self) -> usize {
        match self {
            HostData::F16(v) => v.len() * 2,
            HostData::F32(v) => v.len() * 4,
            HostData::I8(v) => v.len(),
        }
    }
}

/// The prepared weights of one model in host RAM. A reload is a host-to-device copy: no disk
/// read and no adapter merge.
pub struct HostWeights {
    key: String,
    entries: Vec<HostTensor>,
}

impl HostWeights {
    pub fn key(&self) -> &str {
        &self.key
    }

    /// The bytes the copy holds.
    pub fn bytes(&self) -> usize {
        self.entries.iter().map(|e| e.data.bytes()).sum()
    }
}

/// Read named entries of a weight cache into host tensors.
///
/// A tuning load changes a few matrices of an otherwise f16 model. Reading the 1.2 GB f16 cache
/// costs a few seconds; reading the checkpoint and merging the adapter costs twenty. The reader
/// takes the entries the plan names and skips the rest of the file.
fn read_cache_host(path: &Path, wanted: &std::collections::HashSet<String>) -> Result<HashMap<String, HostData>> {
    let file = File::open(path).map_err(cache_error)?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic).map_err(cache_error)?;
    if &magic != CACHE_MAGIC {
        return Err(TtsError::ModelLoad("the weight cache has no known magic".into()));
    }
    if read_u32(&mut reader)? != CACHE_VERSION {
        return Err(TtsError::ModelLoad("the weight cache has another version".into()));
    }
    let key_len = read_u32(&mut reader)? as usize;
    let mut key = vec![0u8; key_len];
    reader.read_exact(&mut key).map_err(cache_error)?;
    let count = read_u32(&mut reader)? as usize;
    let mut out = HashMap::new();
    for _ in 0..count {
        let name_len = read_u32(&mut reader)? as usize;
        let mut name = vec![0u8; name_len];
        reader.read_exact(&mut name).map_err(cache_error)?;
        let name = String::from_utf8_lossy(&name).into_owned();
        let mut head = [0u8; 2];
        reader.read_exact(&mut head).map_err(cache_error)?;
        let dtype = byte_dtype(head[0]);
        let ndim = head[1] as usize;
        for _ in 0..ndim {
            read_u32(&mut reader)?;
        }
        let bytes = read_u64(&mut reader)? as usize;
        if !wanted.contains(&name) {
            reader.seek(SeekFrom::Current(bytes as i64)).map_err(cache_error)?;
            continue;
        }
        let mut raw = vec![0u8; bytes];
        reader.read_exact(&mut raw).map_err(cache_error)?;
        let data = match dtype {
            DType::F16 => HostData::F16(raw.as_chunks::<2>().0.iter().map(|c| half::f16::from_bits(u16::from_le_bytes(*c))).collect()),
            DType::I8 => HostData::I8(raw.iter().map(|&b| b as i8).collect()),
            _ => HostData::F32(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()),
        };
        out.insert(name, data);
    }
    Ok(out)
}

/// The key of a prepared weight set: the base and adapter files and the strength. A changed
/// file, adapter or strength gives another key, so a stale cache is never read.
pub fn weights_key(model_dir: &Path, adapter: Option<&Path>, strength: f32) -> Result<String> {
    weights_key_for(model_dir, adapter, strength, WeightFormat::F16)
}

/// The key of a prepared weight set in one weight format. The format is part of the key, so an
/// f16 cache is never read as an int8 one.
pub fn weights_key_for(model_dir: &Path, adapter: Option<&Path>, strength: f32, format: WeightFormat) -> Result<String> {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fn text(h: &mut u64, s: &str) {
        for b in s.as_bytes() {
            *h ^= u64::from(*b);
            *h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn file(h: &mut u64, path: &Path) -> Result<()> {
        let meta = std::fs::metadata(path).map_err(|e| TtsError::ModelLoad(format!("could not read {}: {e}", path.display())))?;
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs());
        text(h, &meta.len().to_string());
        text(h, &mtime.unwrap_or(0).to_string());
        Ok(())
    }
    text(&mut h, &model_dir.to_string_lossy());
    file(&mut h, &model_dir.join("model.safetensors"))?;
    file(&mut h, &model_dir.join("config.json"))?;
    if let Some(dir) = adapter {
        text(&mut h, &dir.to_string_lossy());
        file(&mut h, &dir.join("adapter_model.safetensors"))?;
        file(&mut h, &dir.join("adapter_config.json"))?;
        if let Ok(text) = std::fs::read_to_string(dir.join("adapter_config.json")) {
            text_hash(&mut h, &text);
        }
    }
    text(&mut h, &strength.to_bits().to_string());
    if format != WeightFormat::F16 {
        // The f16 key stays as it was, so an install keeps its existing cache file.
        text(&mut h, format.tag());
    }
    Ok(format!("{h:016x}"))
}

fn text_hash(h: &mut u64, s: &str) {
    for b in s.as_bytes() {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

const CACHE_MAGIC: &[u8; 4] = b"JVW2";
const CACHE_VERSION: u32 = 1;

fn write_u32(w: &mut impl Write, v: u32) -> Result<()> {
    w.write_all(&v.to_le_bytes()).map_err(cache_error)?;
    Ok(())
}

fn write_u64(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes()).map_err(cache_error)?;
    Ok(())
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(cache_error)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(cache_error)?;
    Ok(u64::from_le_bytes(b))
}

fn cache_error(e: std::io::Error) -> TtsError {
    TtsError::ModelLoad(format!("the weight cache does not read: {e}"))
}

/// The meta of one tensor in a cache file.
struct CacheMeta {
    name: String,
    dtype: DType,
    shape: Vec<usize>,
    bytes: u64,
    /// Where the tensor data starts in the file. The writer puts each tensor's meta directly
    /// before its data, so the reader seeks to each one.
    data_pos: u64,
}

/// Write the prepared weights into a cache file while the load uploads them.
struct CacheWriter {
    file: BufWriter<File>,
    tmp: PathBuf,
    final_path: PathBuf,
}

impl CacheWriter {
    fn create(dir: &Path, key: &str, count: usize) -> Result<Self> {
        std::fs::create_dir_all(dir).map_err(cache_error)?;
        let final_path = dir.join(format!("merged-{key}.f16"));
        let tmp = dir.join(format!("merged-{key}.tmp"));
        let file = File::create(&tmp).map_err(cache_error)?;
        let mut writer = Self { file: BufWriter::new(file), tmp, final_path };
        writer.file.write_all(CACHE_MAGIC).map_err(cache_error)?;
        write_u32(&mut writer.file, CACHE_VERSION)?;
        write_u32(&mut writer.file, key.len() as u32)?;
        writer.file.write_all(key.as_bytes()).map_err(cache_error)?;
        write_u32(&mut writer.file, count as u32)?;
        Ok(writer)
    }

    fn entry(&mut self, name: &str, dtype: DType, shape: &[usize], bytes: &[u8]) -> Result<()> {
        write_u32(&mut self.file, name.len() as u32)?;
        self.file.write_all(name.as_bytes()).map_err(cache_error)?;
        self.file.write_all(&[dtype_byte(dtype), shape.len() as u8]).map_err(cache_error)?;
        for &d in shape {
            write_u32(&mut self.file, d as u32)?;
        }
        write_u64(&mut self.file, bytes.len() as u64)?;
        self.file.write_all(bytes).map_err(cache_error)?;
        Ok(())
    }

    fn finish(mut self) -> Result<PathBuf> {
        self.file.flush().map_err(cache_error)?;
        self.file.get_ref().sync_all().map_err(cache_error)?;
        drop(self.file);
        std::fs::rename(&self.tmp, &self.final_path).map_err(cache_error)?;
        Ok(self.final_path)
    }
}

fn dtype_byte(dtype: DType) -> u8 {
    match dtype {
        DType::F16 => 1,
        DType::I8 => 2,
        _ => 0,
    }
}

fn byte_dtype(b: u8) -> DType {
    match b {
        1 => DType::F16,
        2 => DType::I8,
        _ => DType::F32,
    }
}

fn f32_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: `f32` is four plain bytes and the slice keeps the data alive for the call.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 4) }
}

fn half_bytes(values: &[half::f16]) -> &[u8] {
    // SAFETY: `f16` is two plain bytes and the slice keeps the data alive for the call.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len() * 2) }
}

fn i8_bytes(values: &[i8]) -> &[u8] {
    // SAFETY: `i8` is one plain byte and the slice keeps the data alive for the call.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), values.len()) }
}

impl OmniVoiceWeights {
    /// Reads the checkpoint, merges the adapter as trained, and uploads everything into one
    /// arena with the activations of one pass. Same as [`Self::load_with_scale`] at strength 1.
    pub fn load(gpu: &Gpu, model_dir: &Path, adapter: Option<&Path>, cfg: &OmniVoiceConfig) -> Result<OmniVoiceWeights> {
        Self::load_with_scale(gpu, model_dir, adapter, 1.0, cfg)
    }

    /// Reads the checkpoint, merges the adapter at `adapter_strength`, and uploads everything
    /// into one arena with the activations of one pass.
    ///
    /// `adapter_strength` is the preset's `adapter_scale`: 1.0 is the adapter as trained and
    /// 0.0 is the base model. The LoRA layers get `(alpha / r) · strength`, and the saved
    /// tables are interpolated (see [`crate::lora`]).
    pub fn load_with_scale(
        gpu: &Gpu,
        model_dir: &Path,
        adapter: Option<&Path>,
        adapter_strength: f32,
        cfg: &OmniVoiceConfig,
    ) -> Result<OmniVoiceWeights> {
        Self::load_cached(gpu, model_dir, adapter, adapter_strength, cfg, None, false).map(|(w, _)| w)
    }

    /// Load the weights with a disk cache of the merged result and, when `keep_host` is set, a
    /// host copy for a later host-to-device reload.
    ///
    /// The cache file holds the prepared tensors in the exact upload dtype, keyed by the base
    /// file, the adapter file and its config and the strength. A cache that does not read is
    /// ignored; the normal path then rebuilds it.
    pub fn load_cached(
        gpu: &Gpu,
        model_dir: &Path,
        adapter: Option<&Path>,
        adapter_strength: f32,
        cfg: &OmniVoiceConfig,
        cache_dir: Option<&Path>,
        keep_host: bool,
    ) -> Result<(OmniVoiceWeights, Option<HostWeights>)> {
        Self::load_cached_with(
            gpu,
            model_dir,
            adapter,
            adapter_strength,
            cfg,
            cache_dir,
            keep_host,
            WeightFormat::F16,
            &KeepF16::default(),
            None,
        )
    }

    /// [`Self::load_cached`] in the chosen weight format. `Int8` quantizes the four linear
    /// matrices of the 28 blocks after the LoRA merge; everything else stays f16 or f32.
    #[allow(clippy::too_many_arguments)]
    pub fn load_cached_with(
        gpu: &Gpu,
        model_dir: &Path,
        adapter: Option<&Path>,
        adapter_strength: f32,
        cfg: &OmniVoiceConfig,
        cache_dir: Option<&Path>,
        keep_host: bool,
        format: WeightFormat,
        keep: &KeepF16,
        alpha: Option<f32>,
    ) -> Result<(OmniVoiceWeights, Option<HostWeights>)> {
        cfg.check()?;
        if !adapter_strength.is_finite() {
            return Err(TtsError::ModelLoad(format!("the adapter strength {adapter_strength} is not a number")));
        }
        let started = Instant::now();
        // `JEUVOICE_SMOOTH` turns the W8A8 fold off or to one side (see below). The cache key must
        // tell the runs apart, or one cache would be read back into another run.
        let mode = std::env::var("JEUVOICE_SMOOTH").unwrap_or_default();
        let mut key = weights_key_for(model_dir, adapter, adapter_strength, format)?;
        if !mode.is_empty() && format == WeightFormat::W8A8 {
            key.push_str(&format!("-{mode}"));
        }
        // A keep list or another alpha makes another set of codes, so it makes another cache.
        if format == WeightFormat::W8A8 {
            if !keep.is_empty() {
                key.push_str(&format!("-k{:x}", fnv(keep.spec())));
            }
            if let Some(a) = alpha {
                key.push_str(&format!("-a{a:.2}"));
            }
        }
        if let Some(dir) = cache_dir {
            let path = dir.join(format!("merged-{key}.f16"));
            if path.is_file() {
                match Self::from_cache_file(gpu, cfg, &path, &key, keep_host, started) {
                    Ok((weights, host)) => {
                        eprintln!("the voice weights load from the disk cache in {:.1} s", weights.load_seconds);
                        return Ok((weights, host));
                    }
                    Err(e) => {
                        eprintln!("the voice weight cache is ignored and removed: {e}");
                        let _ = std::fs::remove_file(&path);
                    }
                }
            }
        }
        let base = TensorIndex::open(&model_dir.join("model.safetensors"))?;
        let adapter_idx = match adapter {
            Some(dir) => Some(TensorIndex::open(&dir.join("adapter_model.safetensors"))?),
            None => None,
        };
        // The adapter must be complete before the arena is allocated: a missing pair or a
        // wrong replacement shape is a broken download, not a quiet base run.
        if let Some(idx) = &adapter_idx {
            let shapes = |index: &TensorIndex| -> Shapes {
                index.names().map(|n| (n.to_string(), index.get(n).expect("the name came from the index").shape.clone())).collect()
            };
            check_adapter(&shapes(&base), &shapes(idx))?;
        }

        // The plan: every float tensor of the checkpoint, and the activations after them. The
        // fused matrices (P3) replace their parts, so the parts are not planned.
        let mut plan = ArenaPlan::new();
        let mut planned: Vec<PlannedWeight> = Vec::new();
        let mut fused: HashMap<String, Vec<String>> = HashMap::new();
        for name in base.names() {
            let e = base.get(name).expect("the name came from the index");
            if e.dtype != crate::index::SafeDtype::F32 && e.dtype != crate::index::SafeDtype::F16 {
                continue; // codebook_layer_offsets is i64 and is derived from the config
            }
            if fused_part(name) {
                continue; // planned with the group that `fused_group` reports
            }
            match fused_group(name) {
                Some((fused_name, parts)) => {
                    let (rows, cols) = fused_shape(&base, &parts)?;
                    if format.is_int8() && quantizable(&fused_name) && !keep.keeps(&fused_name) {
                        let data = plan.add(DType::I8, &[rows, cols]);
                        let scale = plan.add(DType::F16, &[rows]);
                        planned.push(PlannedWeight { name: fused_name.clone(), data, scale: Some(scale), inv_s: None, f32_keep: false });
                    } else {
                        let data = plan.add(DType::F16, &[rows, cols]);
                        planned.push(PlannedWeight { name: fused_name.clone(), data, scale: None, inv_s: None, f32_keep: false });
                    }
                    fused.insert(fused_name, parts);
                }
                None => {
                    let f32_keep = stays_f32(name);
                    if format.is_int8() && !f32_keep && quantizable(name) && !keep.keeps(name) {
                        let (rows, cols) = (e.shape[0], e.shape[1]);
                        let data = plan.add(DType::I8, &[rows, cols]);
                        let scale = plan.add(DType::F16, &[rows]);
                        // qkv and gate_up fold their 1/s into the norm weight; o and down keep it
                        // here for the activation quantize step.
                        let inv_s =
                            if format == WeightFormat::W8A8 && !folds_into_norm(name) { Some(plan.add(DType::F32, &[cols])) } else { None };
                        planned.push(PlannedWeight { name: name.to_string(), data, scale: Some(scale), inv_s, f32_keep: false });
                    } else {
                        let dtype = if f32_keep { DType::F32 } else { DType::F16 };
                        planned.push(PlannedWeight {
                            name: name.to_string(),
                            data: plan.add(dtype, &e.shape),
                            scale: None,
                            inv_s: None,
                            f32_keep,
                        });
                    }
                }
            }
        }
        let weight_bytes = plan.total_bytes();
        let act = Activations::plan(&mut plan, cfg);
        let activation_bytes = plan.total_bytes() - weight_bytes;
        let arena = Arena::new(gpu, &plan)?;

        // The W8A8 format needs the calibration maxima of the block linears. They live next to
        // the weight cache, keyed by the model, the adapter and the strength.
        let smooth = match format {
            WeightFormat::W8A8 => {
                let dir = cache_dir.ok_or_else(|| {
                    TtsError::ModelLoad("the W8A8 weights need the weight cache folder, which holds the SmoothQuant stats".into())
                })?;
                let path = SmoothStats::path(dir, model_dir, adapter, adapter_strength)?;
                let stats = SmoothStats::load(&path)?;
                eprintln!("the SmoothQuant stats load from {} (alpha {:.2})", path.display(), stats.alpha);
                Some(stats)
            }
            _ => None,
        };
        // The linears come first, so the norm that feeds qkv or gate_up finds its 1/s already
        // computed when it is uploaded.
        if smooth.is_some() {
            planned.sort_by_key(|p| if p.scale.is_some() { 0 } else { 1 });
        }
        let mut fold: HashMap<String, Vec<f32>> = HashMap::new();

        // The scale of the adapter: `(alpha / r) · strength`, from its config and the preset.
        let scale = match adapter {
            Some(dir) => adapter_scale(dir, adapter_strength)?,
            None => AdapterScale::trained(1.0, 1),
        };

        // A tuning load of an int8 format reads the f16 cache of the same model as its source:
        // the f16 copies of the kept matrices come straight from it, and the quantized ones are
        // made from those values. The f16 cache is keyed without the format, so its key is the
        // plain one.
        let seed = if format.is_int8() {
            match cache_dir {
                Some(dir) => {
                    let plain = weights_key(model_dir, adapter, adapter_strength)?;
                    let path = dir.join(format!("merged-{plain}.f16"));
                    if path.is_file() {
                        let wanted: std::collections::HashSet<String> = planned.iter().map(|p| p.name.clone()).collect();
                        Some(read_cache_host(&path, &wanted)?)
                    } else {
                        None
                    }
                }
                None => None,
            }
        } else {
            None
        };
        // An int8 matrix writes two entries (the codes and the scales), and a W8A8 linear that
        // keeps its 1/s outside the norm writes a third, so the count is not the number of
        // planned weights.
        let entries = cache_entries(&planned);
        // With a seed the codes are cheap to rebuild, and a 1.2 GB cache file per tuning run is
        // not worth the disk.
        let mut writer = cache_dir.filter(|_| seed.is_none()).and_then(|dir| match CacheWriter::create(dir, &key, entries) {
            Ok(w) => Some(w),
            Err(e) => {
                eprintln!("the voice weight cache is not written: {e}");
                None
            }
        });
        let mut host_entries = keep_host.then(Vec::new);
        let mut tensors = HashMap::new();
        let mut int8: HashMap<String, (Tensor, Tensor)> = HashMap::new();
        let mut inv_map: HashMap<String, Tensor> = HashMap::new();
        for p in planned {
            let PlannedWeight { name, data, scale: scale_t, inv_s: inv_t, f32_keep } = p;
            // A fused matrix reads its parts in order, each with its own LoRA merge. The seed
            // already holds the merged values of this model, so it wins when it has the name.
            let mut values = if let Some(seed) = &seed {
                match seed.get(&name) {
                    Some(HostData::F16(v)) => v.iter().map(|x| x.to_f32()).collect(),
                    Some(HostData::F32(v)) => v.clone(),
                    _ => Vec::new(),
                }
            } else {
                Vec::new()
            };
            if values.is_empty() {
                values = match fused.remove(&name) {
                    None => read_merged(&base, adapter_idx.as_ref(), &name, scale)?,
                    Some(parts) => {
                        let mut all = Vec::with_capacity(data.numel());
                        for part in &parts {
                            all.extend(read_merged(&base, adapter_idx.as_ref(), part, scale)?);
                        }
                        all
                    }
                };
            }
            if let Some(scale_t) = scale_t {
                // Symmetric per-row quantization of the merged f32 weights: the LoRA merge is
                // already in the values, so the codes describe the adapter as trained.
                let (rows, cols) = (data.shape()[0], data.shape()[1]);
                // W8A8: SmoothQuant moves the per-input-channel difficulty of the activations
                // into the weights before the quantize, and keeps the `1/s` where the activation
                // side can use it.
                if let Some(stats) = &smooth {
                    let max_x = stats.max_x_of(&name).ok_or_else(|| {
                        TtsError::ModelLoad(format!("the SmoothQuant stats have no entry for {name}; run `bench calibrate` again"))
                    })?;
                    if max_x.len() != cols {
                        return Err(TtsError::ModelLoad(format!(
                            "the SmoothQuant stats of {name} cover {} channels, not {cols}; run `bench calibrate` again",
                            max_x.len()
                        )));
                    }
                    let max_w = channel_max(&values, rows, cols);
                    // `JEUVOICE_SMOOTH=0` turns the fold off, which leaves a plain per-channel
                    // int8 model. A developer uses it to tell a fold bug from a kernel bug;
                    // `norm` and `act` keep the fold on one side only.
                    let mode = std::env::var("JEUVOICE_SMOOTH").unwrap_or_default();
                    let alpha = alpha.unwrap_or(stats.alpha);
                    let s = match mode.as_str() {
                        "0" => vec![1.0f32; cols],
                        "norm" if !folds_into_norm(&name) => vec![1.0f32; cols],
                        "act" if folds_into_norm(&name) => vec![1.0f32; cols],
                        _ => smooth_scales(max_x, &max_w, alpha),
                    };
                    if std::env::var("JEUVOICE_SMOOTH_DEBUG").is_ok() && name.ends_with("layers.0.self_attn.qkv_proj.weight") {
                        let mut sorted = s.clone();
                        sorted.sort_by(|a, b| a.total_cmp(b));
                        eprintln!("smooth {name}: min {:.3} median {:.3} max {:.3}", sorted[0], sorted[cols / 2], sorted[cols - 1]);
                    }
                    for (i, v) in values.iter_mut().enumerate() {
                        *v *= s[i % cols];
                    }
                    if folds_into_norm(&name) {
                        fold.insert(name.clone(), s.clone());
                    }
                    if let Some(inv_t) = inv_t {
                        let divisor: Vec<f32> = s.clone();
                        arena.upload(gpu, &inv_t, &divisor)?;
                        if let Some(w) = writer.as_mut() {
                            w.entry(&format!("{name}{DIVISOR_SUFFIX}"), DType::F32, &inv_t.shape(), f32_bytes(&divisor))?;
                        }
                        if let Some(entries) = host_entries.as_mut() {
                            entries.push(HostTensor {
                                name: format!("{name}{DIVISOR_SUFFIX}"),
                                dtype: DType::F32,
                                shape: inv_t.shape().to_vec(),
                                data: HostData::F32(divisor),
                            });
                        }
                        inv_map.insert(name.clone(), inv_t);
                    }
                }
                let (codes, scales) = jeuvoice_gpu::ops::quantize_rows(&values, rows, cols);
                arena.upload(gpu, &data, &codes)?;
                arena.upload(gpu, &scale_t, &scales)?;
                if let Some(w) = writer.as_mut() {
                    w.entry(&format!("{name}{INT8_SUFFIX}"), DType::I8, &data.shape(), i8_bytes(&codes))?;
                    w.entry(&format!("{name}{SCALE_SUFFIX}"), DType::F16, &scale_t.shape(), half_bytes(&scales))?;
                }
                if let Some(entries) = host_entries.as_mut() {
                    entries.push(HostTensor {
                        name: format!("{name}{INT8_SUFFIX}"),
                        dtype: DType::I8,
                        shape: data.shape().to_vec(),
                        data: HostData::I8(codes),
                    });
                    entries.push(HostTensor {
                        name: format!("{name}{SCALE_SUFFIX}"),
                        dtype: DType::F16,
                        shape: scale_t.shape().to_vec(),
                        data: HostData::F16(scales),
                    });
                }
                int8.insert(name, (data, scale_t));
            } else if f32_keep {
                // W8A8: the norm that feeds qkv or gate_up carries that matrix's 1/s, so the
                // activation quantize needs no per-channel divide. The output is the same up to
                // one f32 rounding of the product.
                if smooth.is_some()
                    && let Some(owner) = linear_of_norm(&name)
                    && let Some(s) = fold.get(&owner)
                {
                    if std::env::var("JEUVOICE_SMOOTH_DEBUG").is_ok() && name.ends_with("layers.0.input_layernorm.weight") {
                        eprintln!("fold {name}: gamma[0] {:.4} s[0] {:.4} -> {:.6}", values[0], s[0], values[0] / s[0]);
                    }
                    for (i, v) in values.iter_mut().enumerate() {
                        if i < s.len() {
                            *v /= s[i];
                        }
                    }
                }
                arena.upload(gpu, &data, &values)?;
                if let Some(w) = writer.as_mut() {
                    w.entry(&name, data.dtype(), &data.shape(), f32_bytes(&values))?;
                }
                if let Some(entries) = host_entries.as_mut() {
                    entries.push(HostTensor {
                        name: name.clone(),
                        dtype: data.dtype(),
                        shape: data.shape().to_vec(),
                        data: HostData::F32(values),
                    });
                }
                tensors.insert(name, data);
            } else {
                let half: Vec<half::f16> = values.iter().map(|&v| half::f16::from_f32(v)).collect();
                arena.upload(gpu, &data, &half)?;
                if let Some(w) = writer.as_mut() {
                    w.entry(&name, data.dtype(), &data.shape(), half_bytes(&half))?;
                }
                if let Some(entries) = host_entries.as_mut() {
                    entries.push(HostTensor {
                        name: name.clone(),
                        dtype: data.dtype(),
                        shape: data.shape().to_vec(),
                        data: HostData::F16(half),
                    });
                }
                tensors.insert(name, data);
            }
        }

        // The RoPE table, once. The positions follow the head-row layout of the pass, and
        // the forward pass uploads the prefix it uses.
        let inv = jeuvoice_gpu::ops::rope_inv_freq(cfg.rope_theta, cfg.head_dim);
        arena.upload(gpu, &act.inv_freq, &inv)?;

        if let Some(w) = writer {
            match w.finish() {
                Ok(path) => eprintln!("the voice weights are cached at {}", path.display()),
                Err(e) => eprintln!("the voice weight cache is not written: {e}"),
            }
        }
        let host = host_entries.map(|entries| HostWeights { key: key.clone(), entries });
        Ok((
            OmniVoiceWeights {
                graphs: Mutex::new(HashMap::new()),
                arena,
                act,
                weight_bytes,
                activation_bytes,
                load_seconds: started.elapsed().as_secs_f64(),
                format,
                tensors,
                int8,
                inv_s: inv_map,
            },
            host,
        ))
    }

    /// Upload a host copy of the prepared weights. No disk read and no adapter merge.
    pub fn from_host(gpu: &Gpu, host: &HostWeights, cfg: &OmniVoiceConfig) -> Result<OmniVoiceWeights> {
        cfg.check()?;
        let started = Instant::now();
        let mut plan = ArenaPlan::new();
        let planned: Vec<Tensor> = host.entries.iter().map(|e| plan.add(e.dtype, &e.shape)).collect();
        let weight_bytes = plan.total_bytes();
        let act = Activations::plan(&mut plan, cfg);
        let activation_bytes = plan.total_bytes() - weight_bytes;
        let arena = Arena::new(gpu, &plan)?;
        let mut tensors = HashMap::new();
        let mut all: HashMap<String, Tensor> = HashMap::new();
        for (e, t) in host.entries.iter().zip(planned) {
            match &e.data {
                HostData::F16(v) => arena.upload(gpu, &t, v)?,
                HostData::F32(v) => arena.upload(gpu, &t, v)?,
                HostData::I8(v) => arena.upload(gpu, &t, v)?,
            }
            all.insert(e.name.clone(), t);
        }
        let (format, int8, inv_s) = split_int8(&mut all);
        tensors.extend(all);
        let inv = jeuvoice_gpu::ops::rope_inv_freq(cfg.rope_theta, cfg.head_dim);
        arena.upload(gpu, &act.inv_freq, &inv)?;
        Ok(OmniVoiceWeights {
            graphs: Mutex::new(HashMap::new()),
            arena,
            act,
            weight_bytes,
            activation_bytes,
            load_seconds: started.elapsed().as_secs_f64(),
            format,
            tensors,
            int8,
            inv_s,
        })
    }

    fn from_cache_file(
        gpu: &Gpu,
        cfg: &OmniVoiceConfig,
        path: &Path,
        key: &str,
        keep_host: bool,
        started: Instant,
    ) -> Result<(OmniVoiceWeights, Option<HostWeights>)> {
        let file = File::open(path).map_err(cache_error)?;
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic).map_err(cache_error)?;
        if &magic != CACHE_MAGIC {
            return Err(TtsError::ModelLoad("the weight cache has no known magic".into()));
        }
        if read_u32(&mut reader)? != CACHE_VERSION {
            return Err(TtsError::ModelLoad("the weight cache has another version".into()));
        }
        let key_len = read_u32(&mut reader)? as usize;
        let mut got_key = vec![0u8; key_len];
        reader.read_exact(&mut got_key).map_err(cache_error)?;
        if got_key != key.as_bytes() {
            return Err(TtsError::ModelLoad("the weight cache belongs to another model".into()));
        }
        let count = read_u32(&mut reader)? as usize;
        let mut meta = Vec::with_capacity(count);
        for _ in 0..count {
            let name_len = read_u32(&mut reader)? as usize;
            let mut name = vec![0u8; name_len];
            reader.read_exact(&mut name).map_err(cache_error)?;
            let mut head = [0u8; 2];
            reader.read_exact(&mut head).map_err(cache_error)?;
            let dtype = byte_dtype(head[0]);
            let ndim = head[1] as usize;
            let mut shape = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                shape.push(read_u32(&mut reader)? as usize);
            }
            let bytes = read_u64(&mut reader)?;
            let data_pos = reader.stream_position().map_err(cache_error)?;
            meta.push(CacheMeta { name: String::from_utf8_lossy(&name).into_owned(), dtype, shape, bytes, data_pos });
            reader.seek(SeekFrom::Current(bytes as i64)).map_err(cache_error)?;
        }
        let mut plan = ArenaPlan::new();
        let planned: Vec<Tensor> = meta.iter().map(|m| plan.add(m.dtype, &m.shape)).collect();
        let weight_bytes = plan.total_bytes();
        let act = Activations::plan(&mut plan, cfg);
        let activation_bytes = plan.total_bytes() - weight_bytes;
        let arena = Arena::new(gpu, &plan)?;
        let mut tensors = HashMap::new();
        let mut host_entries = keep_host.then(Vec::new);
        let mut all: HashMap<String, Tensor> = HashMap::new();
        for (m, t) in meta.iter().zip(planned) {
            reader.seek(SeekFrom::Start(m.data_pos)).map_err(cache_error)?;
            let count = (m.bytes as usize) / m.dtype.size();
            match m.dtype {
                DType::I8 => {
                    let mut data = vec![0i8; count];
                    reader
                        .read_exact(unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), m.bytes as usize) })
                        .map_err(cache_error)?;
                    arena.upload(gpu, &t, &data)?;
                    if let Some(entries) = host_entries.as_mut() {
                        entries.push(HostTensor { name: m.name.clone(), dtype: m.dtype, shape: m.shape.clone(), data: HostData::I8(data) });
                    }
                }
                DType::F16 => {
                    let mut data = vec![half::f16::ZERO; count];
                    reader
                        .read_exact(unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), m.bytes as usize) })
                        .map_err(cache_error)?;
                    arena.upload(gpu, &t, &data)?;
                    if let Some(entries) = host_entries.as_mut() {
                        entries.push(HostTensor {
                            name: m.name.clone(),
                            dtype: m.dtype,
                            shape: m.shape.clone(),
                            data: HostData::F16(data),
                        });
                    }
                }
                _ => {
                    let mut data = vec![0.0f32; count];
                    reader
                        .read_exact(unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), m.bytes as usize) })
                        .map_err(cache_error)?;
                    arena.upload(gpu, &t, &data)?;
                    if let Some(entries) = host_entries.as_mut() {
                        entries.push(HostTensor {
                            name: m.name.clone(),
                            dtype: m.dtype,
                            shape: m.shape.clone(),
                            data: HostData::F32(data),
                        });
                    }
                }
            }
            all.insert(m.name.clone(), t);
        }
        let (format, int8, inv_s) = split_int8(&mut all);
        tensors.extend(all);
        let inv = jeuvoice_gpu::ops::rope_inv_freq(cfg.rope_theta, cfg.head_dim);
        arena.upload(gpu, &act.inv_freq, &inv)?;
        let host = host_entries.map(|entries| HostWeights { key: key.to_string(), entries });
        Ok((
            OmniVoiceWeights {
                graphs: Mutex::new(HashMap::new()),
                arena,
                act,
                weight_bytes,
                activation_bytes,
                load_seconds: started.elapsed().as_secs_f64(),
                format,
                tensors,
                int8,
                inv_s,
            },
            host,
        ))
    }

    /// The tensor of `name` (the file name, for example `llm.layers.0.mlp.up_proj.weight`).
    ///
    /// # Panics
    /// A missing name is a bug in the forward pass, not user input: `load` plans every tensor
    /// of the checkpoint.
    /// Read one named tensor of the checkpoint.
    ///
    /// A missing name is a plain model error: a local folder or a partly downloaded adapter
    /// can lack a tensor, and that is not a bug at the call site.
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| TtsError::ModelLoad(format!("the checkpoint has no tensor {name}")))
    }

    /// True when the arena holds `name`. The fused matrices replace their parts (P3), so a
    /// part is absent.
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// The int8 codes and the f16 scales of `name`, when the model holds it as int8.
    pub fn get_int8(&self, name: &str) -> Option<(&Tensor, &Tensor)> {
        self.int8.get(name).map(|(codes, scale)| (codes, scale))
    }

    /// The SmoothQuant divisor of `name`, when the W8A8 path keeps it outside a norm.
    pub fn inv_s_of(&self, name: &str) -> Option<&Tensor> {
        self.inv_s.get(name)
    }

    /// The int8 scratch of one GEMM: the quantized input, its row scale and the i32 product.
    pub fn w8a8_scratch(&self, rows: usize, k: usize, n: usize) -> (Tensor, Tensor, Tensor) {
        (self.act.x_i8.prefix_as(&[rows, k]), self.act.x_scale.prefix_as(&[rows]), self.act.acc_i32.prefix_as(&[rows, n]))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

/// A small stable hash of a string, for a cache key.
fn fnv(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in text.as_bytes() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// The shortest of the entry counts: one per weight, plus one for each int8 pair and divisor.
fn cache_entries(planned: &[PlannedWeight]) -> usize {
    planned.iter().map(|p| 1 + usize::from(p.scale.is_some()) + usize::from(p.inv_s.is_some())).sum()
}

/// One planned weight: the arena tensor(s) that hold it.
struct PlannedWeight {
    name: String,
    /// The f16 or f32 weights, or the int8 codes.
    data: Tensor,
    /// The f16 per-row scales of an int8 matrix.
    scale: Option<Tensor>,
    /// The SmoothQuant divisor of a W8A8 linear that keeps it outside a norm.
    inv_s: Option<Tensor>,
    f32_keep: bool,
}

/// Split the uploaded tensors into the plain weights, the int8 pairs and the SmoothQuant divisors.
///
/// The cache and the host copy name the codes `name#int8`, the scales `name#scale` and the
/// divisors `name#s`, so the model rebuilds its maps from the names alone, whichever path
/// loaded it.
#[allow(clippy::type_complexity)]
fn split_int8(all: &mut HashMap<String, Tensor>) -> (WeightFormat, HashMap<String, (Tensor, Tensor)>, HashMap<String, Tensor>) {
    let mut int8 = HashMap::new();
    let mut inv_s = HashMap::new();
    let keys: Vec<String> = all.keys().cloned().collect();
    for key in keys {
        if let Some(name) = key.strip_suffix(DIVISOR_SUFFIX) {
            if let Some(t) = all.remove(&key) {
                inv_s.insert(name.to_string(), t);
            }
            continue;
        }
        let Some(name) = key.strip_suffix(INT8_SUFFIX) else { continue };
        let Some(codes) = all.remove(&key) else { continue };
        let Some(scale) = all.remove(&format!("{name}{SCALE_SUFFIX}")) else { continue };
        int8.insert(name.to_string(), (codes, scale));
    }
    let format = if !inv_s.is_empty() {
        WeightFormat::W8A8
    } else if !int8.is_empty() {
        WeightFormat::Int8
    } else {
        WeightFormat::F16
    };
    (format, int8, inv_s)
}

/// The parts of the fused attention matrix, in row order: q | k | v.
const QKV: [&str; 3] = [".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"];
/// The parts of the fused MLP matrix, in row order: gate | up.
const GATE_UP: [&str; 2] = [".mlp.gate_proj", ".mlp.up_proj"];

/// The fused matrix that `name` starts: its new name and its parts in row order. `None` when
/// `name` does not start a group.
fn fused_group(name: &str) -> Option<(String, Vec<String>)> {
    let stem = name.strip_suffix(".weight")?;
    for (parts, fused) in [(QKV.as_slice(), ".self_attn.qkv_proj"), (GATE_UP.as_slice(), ".mlp.gate_up_proj")] {
        if let Some(layer) = stem.strip_suffix(parts[0]) {
            let parts = parts.iter().map(|p| format!("{layer}{p}.weight")).collect();
            return Some((format!("{layer}{fused}.weight"), parts));
        }
    }
    None
}

/// True for a part that a group of `fused_group` holds, but which does not start the group.
fn fused_part(name: &str) -> bool {
    let Some(stem) = name.strip_suffix(".weight") else { return false };
    [QKV[1], QKV[2], GATE_UP[1]].iter().any(|p| stem.ends_with(p))
}

/// The shape of a fused matrix: the rows of the parts one below the other, one common width.
fn fused_shape(index: &TensorIndex, parts: &[String]) -> Result<(usize, usize)> {
    let (mut rows, mut cols) = (0usize, None);
    for part in parts {
        let e = index
            .get(part)
            .ok_or_else(|| TtsError::ModelLoad(format!("the checkpoint has no {part}, so the fused matrix cannot be built")))?;
        if e.shape.len() != 2 {
            return Err(TtsError::ModelLoad(format!("{part} is {:?}, not a matrix", e.shape)));
        }
        if let Some(c) = cols {
            if c != e.shape[1] {
                return Err(TtsError::ModelLoad(format!("{part} has {} columns, the fused matrix needs {c}", e.shape[1])));
            }
        } else {
            cols = Some(e.shape[1]);
        }
        rows += e.shape[0];
    }
    Ok((rows, cols.unwrap_or(0)))
}

/// The f32 values of one checkpoint tensor, with the adapter's LoRA merged or its saved table
/// interpolated.
fn read_merged(base: &TensorIndex, adapter: Option<&TensorIndex>, name: &str, scale: AdapterScale) -> Result<Vec<f32>> {
    let mut values = base.read_f32(name)?;
    if let Some(a) = adapter {
        let a_key = format!("base_model.model.{name}");
        if replaced_name(&a_key).is_some() {
            // A modules_to_save table is interpolated against the base table.
            if let Some(e) = a.get(&a_key) {
                if e.numel() != values.len() {
                    return Err(TtsError::ModelLoad(format!(
                        "the adapter's {name} has {} values, the base has {}",
                        e.numel(),
                        values.len()
                    )));
                }
                let trained = a.read_f32(&a_key)?;
                interpolate_into(&mut values, &trained, scale.strength);
            }
        } else if let Some(lora_a) = a_key.strip_suffix(".weight").map(|m| format!("{m}{LORA_A}")) {
            if a.get(&lora_a).is_some() {
                merge_pair(a, &lora_a, name, &mut values, scale.factor)?;
            }
        }
    }
    Ok(values)
}

/// Merges the pair that starts at `a_key` into `values` (the f32 base weight named `name`).
fn merge_pair(adapter: &TensorIndex, a_key: &str, name: &str, values: &mut [f32], scale: f32) -> Result<()> {
    let b_key = other_half(a_key).ok_or_else(|| TtsError::ModelLoad(format!("{a_key} is not a LoRA half")))?;
    let a = adapter.read_f32(a_key)?;
    let b = adapter.read_f32(&b_key)?;
    let a_shape = adapter.entry(a_key)?.shape.clone();
    let b_shape = adapter.entry(&b_key)?.shape.clone();
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(TtsError::ModelLoad(format!("{a_key} or {b_key} is not a 2-D pair")));
    }
    let (r, in_dim) = (a_shape[0], a_shape[1]);
    if b_shape[1] != r {
        return Err(TtsError::ModelLoad(format!("{b_key} is {:?}, not [out, {r}]", b_shape)));
    }
    let out_dim = b_shape[0];
    if out_dim * in_dim != values.len() {
        return Err(TtsError::ModelLoad(format!("{name}: the base is {} values, the LoRA pair is [{out_dim}, {in_dim}]", values.len())));
    }
    merge_into(values, &a, &b, out_dim, in_dim, r, scale);
    Ok(())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn the_weight_key_follows_the_files_the_adapter_and_the_strength() {
        let dir = tempfile::tempdir().expect("a temp folder");
        let model = dir.path().join("model");
        let adapter = dir.path().join("adapter");
        std::fs::create_dir_all(&model).expect("the model folder");
        std::fs::create_dir_all(&adapter).expect("the adapter folder");
        std::fs::write(model.join("model.safetensors"), b"base").expect("the base file");
        std::fs::write(model.join("config.json"), b"{}").expect("the config");
        std::fs::write(adapter.join("adapter_model.safetensors"), b"lo").expect("the adapter file");
        std::fs::write(adapter.join("adapter_config.json"), br#"{"r":8}"#).expect("the adapter config");
        let base = weights_key(&model, Some(&adapter), 1.0).expect("a key");
        assert_eq!(base, weights_key(&model, Some(&adapter), 1.0).expect("the same key"));
        assert_ne!(base, weights_key(&model, Some(&adapter), 1.15).expect("a new strength is a new key"));
        assert_ne!(base, weights_key(&model, None, 1.0).expect("no adapter is a new key"));
        std::fs::write(adapter.join("adapter_model.safetensors"), b"longer").expect("a new adapter file");
        assert_ne!(base, weights_key(&model, Some(&adapter), 1.0).expect("a changed adapter is a new key"));
    }
}

/// The scale of the adapter of `dir` at the preset's `strength`, from `adapter_config.json`.
fn adapter_scale(dir: &Path, strength: f32) -> Result<AdapterScale> {
    let path = dir.join("adapter_config.json");
    let text = std::fs::read_to_string(&path).map_err(|e| TtsError::ModelLoad(format!("could not read {}: {e}", path.display())))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| TtsError::ModelLoad(format!("{} is not JSON: {e}", path.display())))?;
    let r = json.get("r").and_then(|v| v.as_u64()).ok_or_else(|| TtsError::ModelLoad(format!("{} has no r", path.display())))? as usize;
    let alpha = json
        .get("lora_alpha")
        .and_then(|v| v.as_f64())
        .ok_or_else(|| TtsError::ModelLoad(format!("{} has no lora_alpha", path.display())))? as f32;
    Ok(AdapterScale::new(alpha, r, strength))
}
