//! The weights the Higgs audio decoder needs, in one arena.
//!
//! The tokenizer checkpoint holds 527 tensors. Decoding uses only the 8 quantizers, `fc2` and
//! the DAC decoder. The encoder, the semantic decoder and HuBERT stay on disk. Matrices go in
//! as F16 with F32 math at run time. Snake alphas stay F32, because they scale the sine term of
//! the activation and a small rounding there changes the whole waveform.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Tensor};

use crate::index::{SafeDtype, TensorIndex};
use crate::{Result, TtsError};

/// The channel counts of the five upsampling blocks, before and after each transposed conv.
const CHANNELS: [usize; 6] = [1024, 512, 256, 128, 64, 32];
/// The upsampling ratios. Their product is the 960 samples of one frame.
const STRIDES: [usize; 5] = [8, 5, 4, 2, 3];
/// Codebooks and their embedding width.
const QUANTIZERS: usize = 8;
const CODE_DIM: usize = 64;
const CODE_SIZE: usize = 1024;

pub struct AudioWeights {
    pub arena: Arena,
    tensors: HashMap<String, Tensor>,
    pub weight_bytes: usize,
    pub load_seconds: f64,
}

impl AudioWeights {
    /// The number of tensors the decoder owns.
    pub fn tensors_len(&self) -> usize {
        self.tensors.len()
    }

    /// Read one named tensor of the decoder. Panics on a name that `expected_shapes` does not
    /// declare, so a typo fails at the call site rather than in the driver.
    pub fn get(&self, name: &str) -> &Tensor {
        self.tensors.get(name).unwrap_or_else(|| panic!("AudioWeights has no tensor {name}"))
    }

    /// Load the decoder weights from `<model_dir>/audio_tokenizer/model.safetensors`.
    ///
    /// Every expected tensor must be present, F32 and of the shape that the model code uses.
    /// A missing or wrong tensor is a broken download, not a quiet difference in the sound.
    pub fn load(gpu: &Gpu, model_dir: &Path) -> Result<AudioWeights> {
        let started = Instant::now();
        let path = model_dir.join("audio_tokenizer").join("model.safetensors");
        let index = TensorIndex::open(&path)?;
        let expected = expected_shapes();
        let mut plan = ArenaPlan::new();
        let mut planned = Vec::with_capacity(expected.len() + 3);
        for (name, shape) in &expected {
            let e = index.entry(name)?;
            if e.dtype != SafeDtype::F32 {
                return Err(TtsError::ModelLoad(format!("{name} is {:?}, not F32", e.dtype)));
            }
            if e.shape != *shape {
                return Err(TtsError::ModelLoad(format!("{name} has shape {:?}, not {shape:?}", e.shape)));
            }
            let dtype = if keeps_f32(name) { DType::F32 } else { DType::F16 };
            planned.push((name.clone(), plan.add(dtype, shape)));
        }
        // One gather and one GEMM replace eight gathers and eight GEMMs. The three stacked
        // tensors are built from the base weights on the host before the upload.
        for (name, shape) in derived_shapes() {
            planned.push((name, plan.add(DType::F16, &shape)));
        }
        let weight_bytes = plan.total_bytes();
        let arena = Arena::new(gpu, &plan)?;

        let mut host: HashMap<String, Vec<f32>> = HashMap::with_capacity(expected.len());
        for (name, _) in &expected {
            host.insert(name.clone(), index.read_f32(name)?);
        }
        for (name, values) in stacked_weights(&host) {
            host.insert(name, values);
        }
        let mut tensors = HashMap::with_capacity(planned.len());
        for (name, t) in planned {
            let values = &host[&name];
            if keeps_f32(&name) {
                arena.upload(gpu, &t, values)?;
            } else {
                let half: Vec<half::f16> = values.iter().map(|&v| half::f16::from_f32(v)).collect();
                arena.upload(gpu, &t, &half)?;
            }
            tensors.insert(name, t);
        }
        Ok(AudioWeights { arena, tensors, weight_bytes, load_seconds: started.elapsed().as_secs_f64() })
    }
}

/// Snake alpha values keep F32. Every other decoder tensor is a matrix or a convolution that
/// runs with F16 input and F32 accumulation.
fn keeps_f32(name: &str) -> bool {
    name.ends_with(".alpha")
}

/// The tensors decode reads, with the exact shapes from the checkpoint and the model code.
fn expected_shapes() -> Vec<(String, Vec<usize>)> {
    let mut v = Vec::new();
    for q in 0..QUANTIZERS {
        v.push((format!("quantizer.quantizers.{q}.codebook.embed"), vec![CODE_SIZE, CODE_DIM]));
        v.push((format!("quantizer.quantizers.{q}.project_out.weight"), vec![CODE_SIZE, CODE_DIM]));
        v.push((format!("quantizer.quantizers.{q}.project_out.bias"), vec![CODE_SIZE]));
    }
    v.push(("fc2.weight".to_string(), vec![256, 1024]));
    v.push(("fc2.bias".to_string(), vec![256]));
    // conv1 takes the 256 channels of `fc2` and produces the 1024 decoder channels.
    v.push(("acoustic_decoder.conv1.weight".to_string(), vec![CHANNELS[0], 256, 7]));
    v.push(("acoustic_decoder.conv1.bias".to_string(), vec![CHANNELS[0]]));
    for b in 0..STRIDES.len() {
        let base = format!("acoustic_decoder.block.{b}");
        let (ci, co, s) = (CHANNELS[b], CHANNELS[b + 1], STRIDES[b]);
        v.push((format!("{base}.snake1.alpha"), vec![1, ci, 1]));
        v.push((format!("{base}.conv_t1.weight"), vec![ci, co, 2 * s]));
        v.push((format!("{base}.conv_t1.bias"), vec![co]));
        for unit in 1..=3 {
            let u = format!("{base}.res_unit{unit}");
            v.push((format!("{u}.snake1.alpha"), vec![1, co, 1]));
            v.push((format!("{u}.conv1.weight"), vec![co, co, 7]));
            v.push((format!("{u}.conv1.bias"), vec![co]));
            v.push((format!("{u}.snake2.alpha"), vec![1, co, 1]));
            v.push((format!("{u}.conv2.weight"), vec![co, co, 1]));
            v.push((format!("{u}.conv2.bias"), vec![co]));
        }
    }
    v.push(("acoustic_decoder.snake1.alpha".to_string(), vec![1, CHANNELS[5], 1]));
    v.push(("acoustic_decoder.conv2.weight".to_string(), vec![1, CHANNELS[5], 7]));
    v.push(("acoustic_decoder.conv2.bias".to_string(), vec![1]));
    v
}

/// The three tensors that fold the eight quantizers into one gather and one GEMM.
fn derived_shapes() -> Vec<(String, Vec<usize>)> {
    let mut v = vec![
        ("rvq_embed".to_string(), vec![QUANTIZERS * CODE_SIZE, CODE_DIM]),
        ("rvq_weight".to_string(), vec![CODE_SIZE, QUANTIZERS * CODE_DIM]),
        ("rvq_bias".to_string(), vec![CODE_SIZE]),
    ];
    // ConvTranspose1d stores [in, out, k], unlike Conv1d's [out, in, k]. A GEMM needs the
    // output channels as rows, so transpose each block weight once at load.
    for b in 0..STRIDES.len() {
        let (ci, co, s) = (CHANNELS[b], CHANNELS[b + 1], STRIDES[b]);
        v.push((format!("acoustic_decoder.block.{b}.conv_t1.weight_t"), vec![co, ci * 2 * s]));
    }
    v
}

/// Concatenate the eight codebooks and projection matrices, and sum their biases in F32.
fn stacked_weights(host: &HashMap<String, Vec<f32>>) -> Vec<(String, Vec<f32>)> {
    let mut embed = vec![0.0f32; QUANTIZERS * CODE_SIZE * CODE_DIM];
    let mut weight = vec![0.0f32; CODE_SIZE * QUANTIZERS * CODE_DIM];
    let mut bias = vec![0.0f32; CODE_SIZE];
    for q in 0..QUANTIZERS {
        let e = &host[&format!("quantizer.quantizers.{q}.codebook.embed")];
        let from = q * CODE_SIZE * CODE_DIM;
        embed[from..from + e.len()].copy_from_slice(e);
        let w = &host[&format!("quantizer.quantizers.{q}.project_out.weight")];
        for c in 0..CODE_SIZE {
            let dst = c * QUANTIZERS * CODE_DIM + q * CODE_DIM;
            weight[dst..dst + CODE_DIM].copy_from_slice(&w[c * CODE_DIM..(c + 1) * CODE_DIM]);
        }
        let b = &host[&format!("quantizer.quantizers.{q}.project_out.bias")];
        for c in 0..CODE_SIZE {
            bias[c] += b[c];
        }
    }
    let mut out = vec![
        ("rvq_embed".to_string(), embed),
        ("rvq_weight".to_string(), weight),
        ("rvq_bias".to_string(), bias),
    ];
    for b in 0..STRIDES.len() {
        let (ci, co, s) = (CHANNELS[b], CHANNELS[b + 1], STRIDES[b]);
        let src = &host[&format!("acoustic_decoder.block.{b}.conv_t1.weight")];
        let mut dst = vec![0.0f32; co * ci * 2 * s];
        for ic in 0..ci {
            for oc in 0..co {
                for k in 0..2 * s {
                    dst[oc * ci * 2 * s + ic * 2 * s + k] = src[(ic * co + oc) * 2 * s + k];
                }
            }
        }
        out.push((format!("acoustic_decoder.block.{b}.conv_t1.weight_t"), dst));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_decoder_plan_has_every_tensor() {
        let expected = expected_shapes();
        assert_eq!(expected.len(), 136, "the decoder tensor count changed");
        assert_eq!(derived_shapes().len(), 8, "the derived decoder tensors changed");
        assert!(expected.iter().any(|(n, s)| n == "acoustic_decoder.block.4.conv_t1.weight" && s == &[64, 32, 6]));
        assert!(expected.iter().any(|(n, s)| n == "quantizer.quantizers.7.project_out.bias" && s == &[1024]));
        assert!(expected.iter().any(|(n, _)| n == "acoustic_decoder.snake1.alpha"));
        assert!(expected.iter().all(|(n, _)| n.contains("alpha") == keeps_f32(n)));
    }
}
