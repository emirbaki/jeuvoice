# Handoff: fix the HuBERT encoder of Phase 4 (task brief for a subagent)

Date: 2026-11-26. Written by the supervisor after a review of `2026-11-26-rust-cuda-phase4-supervisor-handoff.md`. Read `AGENTS.md` first, then this file. The supervisor handoff has the full Phase 4 context. This file replaces its sections 4 and 6, step 1 to 3.

## 1. The ruling of the supervisor

The supervisor handoff says that the 12-layer HuBERT stack diverges because of F16 precision, and it asks for a choice between F32 HuBERT and an F16 quality bound. **That diagnosis is wrong. Do not convert HuBERT to F32 yet.** An F16 error cannot give a difference of 0.4 in the layer 0 attention output. The code has three bugs and the fixture tool has one more. Fix them first, then measure again. Choose F32 only if the measured error after the fixes is still too large.

## 2. The four defects, with the evidence

### D1. The encoder layer is pre-norm, but this HuBERT is post-norm (the main cause)

The tokenizer config (`audio_tokenizer/config.json`, `semantic_model_config`) has `do_stable_layer_norm: false`. So `HubertModel` uses `HubertEncoder` with `HubertEncoderLayer`. In `engine/.venv/Lib/site-packages/transformers/models/hubert/modeling_hubert.py`, lines 390 to 405, that layer is:

```python
attn_residual = hidden_states
hidden_states, _ = self.attention(hidden_states)       # no LayerNorm before the attention
hidden_states = attn_residual + hidden_states
hidden_states = self.layer_norm(hidden_states)         # LayerNorm after the residual add
hidden_states = hidden_states + self.feed_forward(hidden_states)
hidden_states = self.final_layer_norm(hidden_states)   # LayerNorm after the residual add
```

The encoder (lines 418 to 450) does: `x = x + pos_conv(x)`, then `x = encoder.layer_norm(x)`, then the layers. There is no LayerNorm after the last layer.

`crates/jeuvoice-omnivoice/src/audio_encode.rs`, lines 154 to 186, does the opposite. It runs `layer_norm` before the attention and `final_layer_norm` before the FFN, and it does not normalize after the residual adds. This is the Whisper (pre-norm) order. It gives exactly the evidence in the supervisor handoff:

- The initial LayerNorm and one `q_proj` match: they are tested on the right input.
- The layer 0 attention differs by about 0.4: its input is `layer_norm(initial_norm(x))`, not `initial_norm(x)`.
- The FFN differs more, and the values grow through the layers: nothing normalizes the residual stream.

The fix in the loop, per layer:

1. `q, k, v = proj(x)` (no LayerNorm), attention, `out_proj` plus bias, `x = x + attn`.
2. `x = layer_norm(x)` with `layers.{l}.layer_norm`.
3. `ffn = output_dense(gelu(intermediate_dense(x)))`, `x = x + ffn`.
4. `x = final_layer_norm(x)` with `layers.{l}.final_layer_norm`.

`ops::layernorm` writes to another tensor. Write into `normed` and swap the two handles, or copy back with `copy_f16`.

### D2. The position convolution has no bias

`nn.Conv1d` has a bias by default. The checkpoint has `semantic_model.encoder.pos_conv_embed.conv.bias` (`[768]`, F32, largest absolute value 0.363). `audio_encode_weights.rs` line 172 loads it. But `posconv_depthwise_f16` (`crates/jeuvoice-gpu/src/kernels/mod.rs`, line 3364) takes no bias, and `audio_encode.rs` adds none. The bias goes in **before** the GELU: `y = gelu(conv(x) + b)`. This is the most likely cause of the "within 5% of the peak" result. A correct F16 convolution over 48 × 128 terms with F32 accumulation is far closer than 5%.

### D3. Two kernels use the tanh GELU, the model uses the exact GELU

The config has `feat_extract_activation: "gelu"` and `hidden_act: "gelu"`. In `transformers/activations.py`, `"gelu"` is `GELUActivation`, which calls `nn.functional.gelu` with no approximation: the erf form. Two new kernels use the tanh form:

- `posconv_depthwise_f16`, `kernels/mod.rs` line 3397.
- `groupnorm_gelu_f16`, `kernels/mod.rs` line 3505.

Their CPU tests in `crates/jeuvoice-gpu/tests/audio_ops.rs` (lines 68 and 123) copy the same tanh formula, so the tests pass and hide the error. Use the device function `gelu(v)` at `kernels/mod.rs` line 364 (the erf form), and change the two CPU references to `0.5 · x · (1 + erf(x / √2))` (`libm::erf` in f64, as `tests/elementwise.rs` does). The difference is at most about 1e-3 per value, so this is not the main cause. It still makes every later stage a little wrong.

### D4. The reference tool writes some keys in memory order

`tools/reference/audio_encoder_reference.py`, `numpy_of` (line 30): `t.detach().float().cpu().numpy().astype(np.float32)`. `astype` keeps the stride order of a transposed view. `safetensors.numpy.save_file` writes the raw memory (`data_ptr`, `nbytes`) and expects a contiguous array. So a key whose tensor is a transposed view, for example `hubert_pos_conv`, is written channel-major while the header says `[1, 372, 768]`. This is the "trap" of the supervisor handoff. The real fix is in the tool:

```python
def numpy_of(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)
```

Then make the fixture again, and change `tests/audio_encode.rs` (lines 69 to 72) to compare `hubert_pos_conv` time-major, as the header says. Check every other key once: the logical shape and the byte order must agree.

## 3. The steps, in order

Work on `rust-cuda-phase4`. Tests first: write or change the test, run it, see it fail, then fix. Commit after each step. Run one GPU test file at a time with `--test-threads 1`.

1. **D4, the fixture.** Fix `numpy_of`, run the tool again (`engine\.venv\Scripts\python.exe -I tools\reference\audio_encoder_reference.py`), and check that `codes` still equal the `prompt_tokens` of the Phase 2 npz files. Change the position-conv test to the time-major layout. It must fail now in a clear way (D2 is still open).
2. **D3, the GELU.** Change the two CPU references in `audio_ops.rs` to the erf form, see the two tests fail, then switch the two kernels to `gelu(v)`. Run `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu`.
3. **D2, the bias.** Add a bias input to `posconv_depthwise_f16` (a test with a non-zero bias first, against a CPU f64 reference). Pass the checkpoint bias. The position-conv test against `hubert_pos_conv` must then pass with a tight bound. Measure the real error and set the bound from it, about 2 times the measured value. Expect about 1e-2 of the peak or better, not 5%.
4. **D1, the layer order.** Make `hubbert_matches_the_reference` (also fix the name to `hubert_...`) a real test before the fix. It must assert on these keys, in this order, so the first wrong stage shows at once:
   - `hubert_initial_norm`
   - `hubert_l0_attention` (the `out_proj` output, before the residual add)
   - `hubert_l0_inter` (the `intermediate_dense` output, **before** the GELU, because the hook is on the Linear)
   - `hubert_l0_out` (the `output_dense` output, before the residual add)
   - `hubert_layer_00` (after `final_layer_norm`)
   - `hubert_layer_11`

   To get the intermediate values, give `hubert_encoder` a tap callback, as `Encoder::run_with_taps` in `crates/jeuvoice-whisper/src/cuda/encoder.rs` does. Then fix the loop as in D1.
5. **Measure.** Print for each key the max and the mean absolute difference, and the share of values outside a tolerance. Write the table into `docs/development-log.md`.
6. **Calibrate.** For an honest F16 bound, run the HuBERT encoder of the tokenizer in fp16 on the fixture input: `model.semantic_model.encoder.half()` on `hubert_input.half()`, on the GPU. Only the encoder, not the full tokenizer, so the dtype mismatch of the earlier fp16 run does not happen. Save the same keys with a `_fp16` suffix. Set each bound to about 2 times the fp16 PyTorch error, as the Whisper decoder tests do (`crates/jeuvoice-whisper/tests/cuda_decoder.rs`). If the fp16 encoder run still fails, write down why, and use the F32 fixture with a bound from the measured spread of the first layers.
7. **Decide F32 only now.** If `hubert_layer_11` is still far outside the fp16 PyTorch level after D1 to D3, report the numbers to the supervisor. Do not convert the stack on your own. Two cheaper steps come before a full F32 stack: (a) the attention scores are an F16 scratch today, with the scale applied in the softmax. Move the scale into the `Q·Kᵀ` GEMM alpha, as the Whisper encoder does. (b) Keep only the residual stream `x` in F32.

## 4. Done means

- `scripts\cargo.cmd test`, `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu`, `... -p jeuvoice-omnivoice --features cuda-kernels` and `... -p jeuvoice-whisper --features cuda-kernels` pass.
- The position-conv test and the HuBERT test assert, with bounds that come from measurements, and they pass.
- The development log has the error table before and after each fix.
- A short report to the supervisor: the four defects, the measured errors per key, and a recommendation on F16 or F32 with numbers.
- Each changed kernel keeps its `gpu-bench` row. The Turkish lessons of the two kernels say that HuBERT uses the exact GELU, and why the tanh form was wrong here.

## 5. Facts to keep in view

| Fact | Value | Source |
|---|---|---|
| HuBERT width, heads, head size, layers, FFN | 768, 12, 64, 12, 3072 | `semantic_model_config` |
| `do_stable_layer_norm` | `false`: post-norm layers, encoder LayerNorm before the layers | config, `modeling_hubert.py` 758 to 775 |
| `layer_norm_eps` | 1e-5 | config |
| GELU | exact (erf) for the feature extractor, the position conv and the FFN | config, `activations.py` 70 to 90 |
| Position conv | kernel 128, padding 64, 16 groups of 48 channels, bias, drop the last output, GELU after the bias | `modeling_hubert.py` 48 to 107 |
| Weight norm of the position conv | `dim=2`: one scale per kernel position, the norm over the other two dimensions | supervisor handoff, Task 2 |
| Attention scale | `head_dim ** -0.5` = 1/8. `attention_bidir_grouped` applies it in the softmax. This is correct. | `modeling_hubert.py` 290 |
| Attention biases | Q, K, V and `out_proj` all have a bias in HuBERT (Whisper K has none) | checkpoint |

For the later Task 5 (`semantic_features`): `_extract_semantic_features` averages 13 hidden states. Check in this transformers version what `hidden_states[0]` is for `HubertEncoder` (the input to layer 0 after the encoder LayerNorm, or an earlier value) before you write the average. The fixture key `semantic_features` decides.

## 6. Rules

- Kernels are Rust only, and device code lives only in `crates/jeuvoice-gpu`.
- Every changed kernel keeps a test against a CPU f64 or PyTorch reference, a `gpu-bench` row and its Turkish lesson.
- Use `scripts\cargo.cmd`, never plain `cargo`. Put `%CUDA_PATH%\bin\x64` on PATH before `gpu-bench.exe`.
- Save every file as UTF-8 without a BOM. Write Python with raw strings for Windows paths. Write multi-line scripts to a file before you run them.
- Code comments and docs other than the lessons are in English, in STE style.
- Commit after each step. Do not push and do not merge.
