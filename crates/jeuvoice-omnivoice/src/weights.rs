//! The OmniVoice weights and the activations of one pass, in one arena, with the LoRA
//! adapter merged on the host (plan Phase 2, Task 6).
//!
//! The checkpoint stores every weight as f32. The arena takes the matrices as **f16** (the
//! model is 612.6M parameters, so f16 is 1.23 GB instead of 2.45 GB and a 4 GB card still
//! fits), and the norms as **f32** (hard rule 5). The LoRA merge runs in f32 before the
//! conversion, so the rounding happens once.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Graph, Tensor};

use crate::config::OmniVoiceConfig;
use crate::index::TensorIndex;
use crate::lora::{AdapterScale, LORA_A, Shapes, check_adapter, interpolate_into, merge_into, other_half, replaced_name};
use crate::weights_cache::{CacheDtype, CacheWriter, read_meta};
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
            inv_freq: plan.add(DType::F32, &[hd / 2]),
            conf: plan.add(DType::F32, &[cfg.num_audio_codebook * t]),
            pick: plan.add(DType::I32, &[cfg.num_audio_codebook * t]),
            ids: plan.add(DType::I32, &[b * cfg.num_audio_codebook, t]),
            mask: plan.add(DType::I32, &[b, t]),
            valid: plan.add(DType::I32, &[b]),
        }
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
    tensors: HashMap<String, Tensor>,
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
}

impl HostData {
    fn bytes(&self) -> usize {
        match self {
            HostData::F16(v) => v.len() * 2,
            HostData::F32(v) => v.len() * 4,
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

/// The key of a prepared weight set: the base and adapter files and the strength. A changed
/// file, adapter or strength gives another key, so a stale cache is never read.
pub fn weights_key(model_dir: &Path, adapter: Option<&Path>, strength: f32) -> Result<String> {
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
    Ok(format!("{h:016x}"))
}

fn text_hash(h: &mut u64, s: &str) {
    for b in s.as_bytes() {
        *h ^= u64::from(*b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn cache_error(e: std::io::Error) -> TtsError {
    TtsError::ModelLoad(format!("the weight cache does not read: {e}"))
}

/// Map the cache's element type to the GPU one.
fn gpu_dtype(dtype: CacheDtype) -> DType {
    match dtype {
        CacheDtype::F16 => DType::F16,
        CacheDtype::F32 => DType::F32,
    }
}

/// Map the GPU element type to the cache's one.
fn cache_dtype(dtype: DType) -> CacheDtype {
    match dtype {
        DType::F16 => CacheDtype::F16,
        _ => CacheDtype::F32,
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
        cfg.check()?;
        if !adapter_strength.is_finite() {
            return Err(TtsError::ModelLoad(format!("the adapter strength {adapter_strength} is not a number")));
        }
        let started = Instant::now();
        let key = weights_key(model_dir, adapter, adapter_strength)?;
        if let Some(dir) = cache_dir {
            let path = dir.join(format!("merged-{key}.f16"));
            if path.is_file() {
                match Self::from_cache_file(gpu, cfg, &path, &key, keep_host, started) {
                    Ok((weights, host)) => {
                        log::info!("the voice weights load from the disk cache in {:.1} s", weights.load_seconds);
                        return Ok((weights, host));
                    }
                    Err(e) => {
                        log::warn!("the voice weight cache is ignored and removed: {e}");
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
        let mut planned: Vec<(String, Tensor, bool)> = Vec::new();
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
                    let t = plan.add(DType::F16, &[rows, cols]);
                    planned.push((fused_name.clone(), t, false));
                    fused.insert(fused_name, parts);
                }
                None => {
                    let f32_keep = stays_f32(name);
                    let dtype = if f32_keep { DType::F32 } else { DType::F16 };
                    planned.push((name.to_string(), plan.add(dtype, &e.shape), f32_keep));
                }
            }
        }
        let weight_bytes = plan.total_bytes();
        let act = Activations::plan(&mut plan, cfg);
        let activation_bytes = plan.total_bytes() - weight_bytes;
        let arena = Arena::new(gpu, &plan)?;

        // The scale of the adapter: `(alpha / r) · strength`, from its config and the preset.
        let scale = match adapter {
            Some(dir) => adapter_scale(dir, adapter_strength)?,
            None => AdapterScale::trained(1.0, 1),
        };

        let mut writer = cache_dir.and_then(|dir| match CacheWriter::create(dir, &key, planned.len()) {
            Ok(w) => Some(w),
            Err(e) => {
                log::warn!("the voice weight cache is not written: {e}");
                None
            }
        });
        let mut host_entries = keep_host.then(Vec::new);
        let mut tensors = HashMap::new();
        for (name, t, f32_keep) in planned {
            // A fused matrix reads its parts in order, each with its own LoRA merge.
            let values = match fused.remove(&name) {
                None => read_merged(&base, adapter_idx.as_ref(), &name, scale)?,
                Some(parts) => {
                    let mut all = Vec::with_capacity(t.numel());
                    for part in &parts {
                        all.extend(read_merged(&base, adapter_idx.as_ref(), part, scale)?);
                    }
                    all
                }
            };
            if f32_keep {
                arena.upload(gpu, &t, &values)?;
                if let Some(w) = writer.as_mut() {
                    w.entry(&name, cache_dtype(t.dtype()), &t.shape(), f32_bytes(&values)).map_err(TtsError::ModelLoad)?;
                }
                if let Some(entries) = host_entries.as_mut() {
                    entries.push(HostTensor {
                        name: name.clone(),
                        dtype: t.dtype(),
                        shape: t.shape().to_vec(),
                        data: HostData::F32(values),
                    });
                }
            } else {
                let half: Vec<half::f16> = values.iter().map(|&v| half::f16::from_f32(v)).collect();
                arena.upload(gpu, &t, &half)?;
                if let Some(w) = writer.as_mut() {
                    w.entry(&name, cache_dtype(t.dtype()), &t.shape(), half_bytes(&half)).map_err(TtsError::ModelLoad)?;
                }
                if let Some(entries) = host_entries.as_mut() {
                    entries.push(HostTensor { name: name.clone(), dtype: t.dtype(), shape: t.shape().to_vec(), data: HostData::F16(half) });
                }
            }
            tensors.insert(name, t);
        }

        // The RoPE table, once. The positions follow the head-row layout of the pass, and
        // the forward pass uploads the prefix it uses.
        let inv = jeuvoice_gpu::ops::rope_inv_freq(cfg.rope_theta, cfg.head_dim);
        arena.upload(gpu, &act.inv_freq, &inv)?;

        if let Some(w) = writer {
            match w.finish() {
                Ok(path) => log::info!("the voice weights are cached at {}", path.display()),
                Err(e) => log::warn!("the voice weight cache is not written: {e}"),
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
                tensors,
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
        for (e, t) in host.entries.iter().zip(planned) {
            match &e.data {
                HostData::F16(v) => arena.upload(gpu, &t, v)?,
                HostData::F32(v) => arena.upload(gpu, &t, v)?,
            }
            tensors.insert(e.name.clone(), t);
        }
        let inv = jeuvoice_gpu::ops::rope_inv_freq(cfg.rope_theta, cfg.head_dim);
        arena.upload(gpu, &act.inv_freq, &inv)?;
        Ok(OmniVoiceWeights {
            graphs: Mutex::new(HashMap::new()),
            arena,
            act,
            weight_bytes,
            activation_bytes,
            load_seconds: started.elapsed().as_secs_f64(),
            tensors,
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
        let file_len = file.metadata().map_err(cache_error)?.len();
        let mut reader = BufReader::with_capacity(1 << 20, file);
        let meta = read_meta(&mut reader, file_len, key).map_err(TtsError::ModelLoad)?;
        let mut plan = ArenaPlan::new();
        let planned: Vec<Tensor> = meta.iter().map(|m| plan.add(gpu_dtype(m.dtype), &m.shape)).collect();
        let weight_bytes = plan.total_bytes();
        let act = Activations::plan(&mut plan, cfg);
        let activation_bytes = plan.total_bytes() - weight_bytes;
        let arena = Arena::new(gpu, &plan)?;
        let mut tensors = HashMap::new();
        let mut host_entries = keep_host.then(Vec::new);
        for (m, t) in meta.iter().zip(planned) {
            reader.seek(SeekFrom::Start(m.data_pos)).map_err(cache_error)?;
            let count = (m.bytes as usize) / if m.dtype == CacheDtype::F16 { 2 } else { 4 };
            match m.dtype {
                CacheDtype::F16 => {
                    let mut data = vec![half::f16::ZERO; count];
                    // SAFETY: `data` holds `count` `f16` values, and `count` was checked to
                    // cover `m.bytes`, so the slice has exactly that many writable bytes.
                    reader
                        .read_exact(unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), m.bytes as usize) })
                        .map_err(cache_error)?;
                    arena.upload(gpu, &t, &data)?;
                    if let Some(entries) = host_entries.as_mut() {
                        entries.push(HostTensor {
                            name: m.name.clone(),
                            dtype: t.dtype(),
                            shape: m.shape.clone(),
                            data: HostData::F16(data),
                        });
                    }
                }
                CacheDtype::F32 => {
                    let mut data = vec![0.0f32; count];
                    // SAFETY: `data` holds `count` `f32` values, and `count` was checked to
                    // cover `m.bytes`, so the slice has exactly that many writable bytes.
                    reader
                        .read_exact(unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), m.bytes as usize) })
                        .map_err(cache_error)?;
                    arena.upload(gpu, &t, &data)?;
                    if let Some(entries) = host_entries.as_mut() {
                        entries.push(HostTensor {
                            name: m.name.clone(),
                            dtype: t.dtype(),
                            shape: m.shape.clone(),
                            data: HostData::F32(data),
                        });
                    }
                }
            }
            tensors.insert(m.name.clone(), t);
        }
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
                tensors,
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

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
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
