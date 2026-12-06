//! The weights the Higgs audio encoder needs, in one arena.
//!
//! The checkpoint has 527 tensors. The encoder reads the 351 that Phase 3 does not use. Matrices
//! and convolutions go in as F16. Norm scales and Snake alphas stay F32, as in the rest of the
//! project. The depthwise position convolution carries a folded weight-norm pair; Rust folds it
//! once on the host, the same way `torch._weight_norm(v, g, 2)` does.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use jeuvoice_gpu::{Arena, ArenaPlan, DType, Gpu, Tensor};

use crate::index::{SafeDtype, TensorIndex};
use crate::{Result, TtsError};

const CHANNELS: [usize; 6] = [64, 128, 256, 512, 1024, 2048];
const STRIDES: [usize; 5] = [8, 5, 4, 2, 3];
const HUBERT: usize = 768;
const FFN: usize = 3072;
const LAYERS: usize = 12;

pub struct EncoderWeights {
    pub arena: Arena,
    tensors: HashMap<String, Tensor>,
    pub weight_bytes: usize,
    pub load_seconds: f64,
}

impl EncoderWeights {
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Read one named tensor of the encoder. A missing name is a plain model error.
    pub fn get(&self, name: &str) -> Result<&Tensor> {
        self.tensors.get(name).ok_or_else(|| TtsError::ModelLoad(format!("the audio encoder has no tensor {name}")))
    }

    /// Load the encoder tensors from `<model_dir>/audio_tokenizer/model.safetensors`.
    pub fn load(gpu: &Gpu, model_dir: &Path) -> Result<EncoderWeights> {
        let started = Instant::now();
        let path = model_dir.join("audio_tokenizer").join("model.safetensors");
        let index = TensorIndex::open(&path)?;
        let expected = expected_shapes();
        let mut plan = ArenaPlan::new();
        let mut planned = Vec::with_capacity(expected.len() + 1);
        for (name, shape) in &expected {
            let e = index.entry(name)?;
            if e.dtype != SafeDtype::F32 {
                return Err(TtsError::ModelLoad(format!("{name} is {:?}, not F32", e.dtype)));
            }
            if e.shape != *shape {
                return Err(TtsError::ModelLoad(format!("{name} has shape {:?}, not {shape:?}", e.shape)));
            }
            let dtype = if stays_f32(name) { DType::F32 } else { DType::F16 };
            planned.push((name.clone(), plan.add(dtype, shape)));
        }
        let folded = "semantic_model.encoder.pos_conv_embed.conv.weight_folded";
        planned.push((folded.to_string(), plan.add(DType::F16, &[HUBERT, 48, 128])));
        let weight_bytes = plan.total_bytes();
        let arena = Arena::new(gpu, &plan)?;

        let mut host: HashMap<String, Vec<f32>> = HashMap::with_capacity(expected.len());
        for (name, _) in &expected {
            host.insert(name.clone(), index.read_f32(name)?);
        }
        host.insert(folded.to_string(), fold_position_conv(&host));

        let mut tensors = HashMap::with_capacity(planned.len());
        for (name, t) in planned {
            let values = &host[&name];
            if stays_f32(&name) {
                arena.upload(gpu, &t, values)?;
            } else {
                let half: Vec<half::f16> = values.iter().map(|&v| half::f16::from_f32(v)).collect();
                arena.upload(gpu, &t, &half)?;
            }
            tensors.insert(name, t);
        }
        Ok(EncoderWeights { arena, tensors, weight_bytes, load_seconds: started.elapsed().as_secs_f64() })
    }
}

/// Norm scales, Snake alphas and the whole DAC acoustic encoder stay F32. The acoustic path
/// runs in F32 because F16 rounding there changes the nearest RVQ code. Everything else is F16.
fn stays_f32(name: &str) -> bool {
    name.contains("norm") || name.ends_with(".alpha") || name.starts_with("acoustic_encoder")
}

/// `torch._weight_norm(v, g, 2)` normalises over the two leading dimensions, leaving one scale
/// per kernel position. `original0` is `g`, `original1` is `v`.
fn fold_position_conv(host: &HashMap<String, Vec<f32>>) -> Vec<f32> {
    let g = &host["semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original0"];
    let v = &host["semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original1"];
    let (out, inch, kernel) = (HUBERT, 48usize, 128usize);
    let mut den = vec![0.0f32; kernel];
    for ic in 0..inch {
        for oc in 0..out {
            for k in 0..kernel {
                let x = v[(oc * inch + ic) * kernel + k];
                den[k] += x * x;
            }
        }
    }
    for d in &mut den {
        *d = d.sqrt().max(1e-12);
    }
    let mut folded = vec![0.0f32; out * inch * kernel];
    for oc in 0..out {
        for ic in 0..inch {
            for k in 0..kernel {
                let i = (oc * inch + ic) * kernel + k;
                folded[i] = v[i] * g[k] / den[k];
            }
        }
    }
    folded
}

/// Every tensor the encoder reads, with the exact shape from the checkpoint.
fn expected_shapes() -> Vec<(String, Vec<usize>)> {
    let mut v = Vec::new();
    v.push(("acoustic_encoder.conv1.weight".to_string(), vec![CHANNELS[0], 1, 7]));
    v.push(("acoustic_encoder.conv1.bias".to_string(), vec![CHANNELS[0]]));
    for b in 0..STRIDES.len() {
        let (ci, co, s) = (CHANNELS[b], CHANNELS[b + 1], STRIDES[b]);
        let base = format!("acoustic_encoder.block.{b}");
        v.push((format!("{base}.snake1.alpha"), vec![1, ci, 1]));
        v.push((format!("{base}.conv1.weight"), vec![co, ci, 2 * s]));
        v.push((format!("{base}.conv1.bias"), vec![co]));
        for unit in 1..=3 {
            let u = format!("{base}.res_unit{unit}");
            v.push((format!("{u}.snake1.alpha"), vec![1, ci, 1]));
            v.push((format!("{u}.conv1.weight"), vec![ci, ci, 7]));
            v.push((format!("{u}.conv1.bias"), vec![ci]));
            v.push((format!("{u}.snake2.alpha"), vec![1, ci, 1]));
            v.push((format!("{u}.conv2.weight"), vec![ci, ci, 1]));
            v.push((format!("{u}.conv2.bias"), vec![ci]));
        }
    }
    v.push(("acoustic_encoder.snake1.alpha".to_string(), vec![1, CHANNELS[5], 1]));
    v.push(("acoustic_encoder.conv2.weight".to_string(), vec![256, CHANNELS[5], 3]));
    v.push(("acoustic_encoder.conv2.bias".to_string(), vec![256]));

    v.push(("encoder_semantic.conv.weight".to_string(), vec![HUBERT, HUBERT, 3]));
    for b in 0..2 {
        let base = format!("encoder_semantic.conv_blocks.{b}");
        v.push((format!("{base}.conv.weight"), vec![HUBERT, HUBERT, 3]));
        v.push((format!("{base}.conv.bias"), vec![HUBERT]));
        for unit in 0..2 {
            let u = format!("{base}.res_units.{unit}");
            v.push((format!("{u}.conv1.weight"), vec![HUBERT, HUBERT, 3]));
            v.push((format!("{u}.conv2.weight"), vec![HUBERT, HUBERT, 1]));
        }
    }

    let feat = "semantic_model.feature_extractor";
    v.push((format!("{feat}.conv_layers.0.conv.weight"), vec![512, 1, 10]));
    for (i, k) in [(0usize, 10usize), (1, 3), (2, 3), (3, 3), (4, 3), (5, 2), (6, 2)] {
        if i > 0 {
            v.push((format!("{feat}.conv_layers.{i}.conv.weight"), vec![512, 512, k]));
        }
    }
    v.push((format!("{feat}.conv_layers.0.layer_norm.weight"), vec![512]));
    v.push((format!("{feat}.conv_layers.0.layer_norm.bias"), vec![512]));
    let proj = "semantic_model.feature_projection";
    v.push((format!("{proj}.layer_norm.weight"), vec![512]));
    v.push((format!("{proj}.layer_norm.bias"), vec![512]));
    v.push((format!("{proj}.projection.weight"), vec![HUBERT, 512]));
    v.push((format!("{proj}.projection.bias"), vec![HUBERT]));

    let enc = "semantic_model.encoder";
    v.push((format!("{enc}.pos_conv_embed.conv.bias"), vec![HUBERT]));
    v.push((format!("{enc}.pos_conv_embed.conv.parametrizations.weight.original0"), vec![1, 1, 128]));
    v.push((format!("{enc}.pos_conv_embed.conv.parametrizations.weight.original1"), vec![HUBERT, 48, 128]));
    v.push((format!("{enc}.layer_norm.weight"), vec![HUBERT]));
    v.push((format!("{enc}.layer_norm.bias"), vec![HUBERT]));
    for l in 0..LAYERS {
        let base = format!("{enc}.layers.{l}");
        for name in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            v.push((format!("{base}.attention.{name}.weight"), vec![HUBERT, HUBERT]));
            v.push((format!("{base}.attention.{name}.bias"), vec![HUBERT]));
        }
        v.push((format!("{base}.feed_forward.intermediate_dense.weight"), vec![FFN, HUBERT]));
        v.push((format!("{base}.feed_forward.intermediate_dense.bias"), vec![FFN]));
        v.push((format!("{base}.feed_forward.output_dense.weight"), vec![HUBERT, FFN]));
        v.push((format!("{base}.feed_forward.output_dense.bias"), vec![HUBERT]));
        for name in ["layer_norm", "final_layer_norm"] {
            v.push((format!("{base}.{name}.weight"), vec![HUBERT]));
            v.push((format!("{base}.{name}.bias"), vec![HUBERT]));
        }
    }

    v.push(("fc.weight".to_string(), vec![1024, 1024]));
    v.push(("fc.bias".to_string(), vec![1024]));
    for q in 0..8 {
        v.push((format!("quantizer.quantizers.{q}.codebook.embed"), vec![1024, 64]));
        v.push((format!("quantizer.quantizers.{q}.project_in.weight"), vec![64, 1024]));
        v.push((format!("quantizer.quantizers.{q}.project_in.bias"), vec![64]));
        v.push((format!("quantizer.quantizers.{q}.project_out.weight"), vec![1024, 64]));
        v.push((format!("quantizer.quantizers.{q}.project_out.bias"), vec![1024]));
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_encoder_plan_has_every_tensor() {
        let expected = expected_shapes();
        assert_eq!(expected.len(), 375, "the encoder tensor count changed");
        assert!(expected.iter().any(|(n, s)| n == "acoustic_encoder.conv2.weight" && s == &[256, 2048, 3]));
        assert!(
            expected.iter().any(|(n, s)| n == "semantic_model.encoder.layers.11.feed_forward.output_dense.weight" && s == &[768, 3072])
        );
        assert!(stays_f32("semantic_model.encoder.layer_norm.weight"));
        assert!(stays_f32("acoustic_encoder.block.0.snake1.alpha"));
        assert!(stays_f32("acoustic_encoder.conv1.weight"));
        assert!(!stays_f32("encoder_semantic.conv.weight"));
    }
}
