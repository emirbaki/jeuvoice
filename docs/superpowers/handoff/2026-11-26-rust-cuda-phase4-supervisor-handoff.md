# Handoff: Rust CUDA Phase 4, the Higgs audio encoder

Date: 2026-11-26. Written for a supervisor model that takes over this branch. Read `AGENTS.md` first. It has the hard rules and the exact commands.

## 1. Start here

Branch: `rust-cuda-phase4`. It is based on `main`, which now holds all of Phases 0 to 3. The working tree is clean. Nothing is pushed and nothing is merged for Phase 4. Do not push or merge until the user asks.

The five newest commits on this branch, oldest first:

| Commit | Content |
|---|---|
| `00bd36f` | Phase 4 plan and encoder reference fixture tool |
| `0f13d71` | Encoder weight loader with the position-conv weight-norm fold |
| `79ed71d` | Generic Conv1d im2col and GroupNorm plus GELU kernels |
| `7ca0fb0` | Grouped position convolution, per-column bias and a first 12-layer HuBERT assembly |
| `18b0166` | Fix the layer tap hooks in the reference tool |

Test commands and the last results:

```
scripts\cargo.cmd test                                              -> 457 passed, 0 failed
scripts\cargo.cmd oxide test -- -p jeuvoice-gpu                     -> 142 passed, 0 failed
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels -> 53 passed, 0 failed
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels  -> pass (run after any kernel change)
```

Put `%CUDA_PATH%\bin\x64` on PATH before running `gpu-bench.exe`. Run real-model tests one file at a time with `-- --ignored --nocapture --test-threads 1`. The card has 4 GB.

## 2. What Phase 4 must do

Phase 2 consumes prompt token ids from a Python fixture. Phase 4 must produce those ids on the Rust kernels from a reference WAV. The authority is the installed engine code, not the plan prose:

- `engine/.venv/Lib/site-packages/omnivoice/models/omnivoice.py` L729–832, `create_voice_clone_prompt`.
- `engine/.venv/Lib/site-packages/transformers/models/higgs_audio_v2_tokenizer/modeling_higgs_audio_v2_tokenizer.py` L490–562, `_extract_semantic_features` and `encode`.
- `.../transformers/models/dac/modeling_dac.py` for the DAC encoder and `.../transformers/models/hubert/modeling_hubert.py` for HuBERT.

The encode chain, with shapes for the `prompt8.wav` fixture:

1. Load at 24 kHz, check RMS, remove silence and crop to whole 960-sample frames. Result `[1, 178560]`, or 186 frames.
2. Resample 24 kHz to 16 kHz, pad 160 samples at each end, run HuBERT, average its 13 hidden states and take every second frame. Result `[1, 186, 768]`.
3. Run `encoder_semantic` on the transpose. Result `[1, 768, 186]`.
4. Run `acoustic_encoder` on the 24 kHz waveform. Result `[1, 256, 186]`.
5. Concatenate acoustic first, then semantic. Run `fc`. Result `[1, 186, 1024]`.
6. Run the 8-quantizer RVQ encode. Result `[8, 186]` token ids.

The plan is `docs/superpowers/plans/2026-11-26-rust-cuda-phase4-clone-encoder.md`. It has eight tasks. Tasks 1 and 2 are complete. Task 3 is complete. Task 4 is partly done and blocked. Tasks 5 to 8 are not started.

## 3. What is done and where it lives

### Task 1, reference tool and fixtures

`tools/reference/audio_encoder_reference.py` loads only `audio_tokenizer/`, processes `target/reference/omnivoice/prompt8.wav` as the engine does, and writes `target/reference/omnivoice/audio/s1.encoder.f32.safetensors`. The fixture keys:

| Key | Shape | Content |
|---|---|---|
| `wave` | `[1, 178560]` | 24 kHz waveform after trim |
| `hubert_input` | `[1, 372, 768]` | feature projection output, the HuBERT encoder input |
| `hubert_initial_norm` | `[1, 372, 768]` | encoder LayerNorm output |
| `hubert_pos_conv` | `[1, 372, 768]` | position-conv embedding output |
| `hubert_layer_00` … `hubert_layer_11` | `[1, 372, 768]` | output of each transformer layer |
| `hubert_l0_attention` | `[1, 372, 768]` | layer 0 attention output after `out_proj` |
| `hubert_l0_inter` | `[1, 372, 3072]` | layer 0 FFN intermediate output |
| `hubert_l0_out` | `[1, 372, 768]` | layer 0 FFN output |
| `semantic_features` | `[1, 186, 768]` | mean of hidden states, downsampled by 2 |
| `encoder_semantic`, `acoustic_encoder`, `fc` | as above | later stage outputs |
| `codes` | `[8, 186]` | final token ids |

The generated `codes` equal the `prompt_tokens` of the Phase 2 npz files exactly. That proves the reference path is the engine path. There is no fp16 fixture. HuBERT keeps F32 weights in this build, and a diagnostic fp16 run hit a dtype mismatch. Phase 3 also found that the engine fp16 tokenizer decoder is NaN.

Important trap: hooks on tensors that are non-contiguous transpose views save flat data in the underlying memory order. `hubert_pos_conv` is saved channel-major even though its logical shape is `[1, 372, 768]`. Compare it as `[768, 372]`, not `[372, 768]`.

### Task 2, encoder weights

`crates/jeuvoice-omnivoice/src/audio_encode_weights.rs` loads 351 named tensors plus one derived tensor into one arena. Load time is 0.76 s and 333.6 MB. Matrices and convolutions are F16. Norm scales and Snake alphas stay F32. The real test is `tests/audio_encode_weights.rs`.

The position convolution stores weight norm as `original0` `[1,1,128]` and `original1` `[768,48,128]`. `torch._weight_norm(v, g, 2)` normalises over the first two dimensions and keeps one scale per kernel position. The Rust fold matches PyTorch within 2e-5.

Three shape errors were found and fixed. The DAC block Snake uses the input channel count, not the output count. Residual units in a DAC encoder block run at the block input width. The final `acoustic_encoder.conv2.bias` has 256 values, not 2048. The test names each wrong tensor.

### Task 3, HuBERT feature kernels

New kernels in `crates/jeuvoice-gpu/src/kernels/mod.rs` and ops in `crates/jeuvoice-gpu/src/ops/audio.rs`:

- `conv1d_im2col_gen_f16` takes kernel size, stride, padding and dilation. A 3-D grid gives one thread per channel, kernel offset and output position.
- `groupnorm_gelu_f16` gives one 256-thread block per channel. Two warp reductions compute the mean and the sum of squares. A local `[f32; 512]` array would spill to local memory, so the reductions use shared memory.

The HuBERT feature extractor uses no padding. Kernel sizes are 10, 3, 3, 3, 3, 2, 2 and strides are 5, 2, 2, 2, 2, 2, 2. Starting from 119360 samples, the length becomes 372. CPU f64 tests pass. Bench at the first layer: im2col 10.1 us at 94.2 GB/s, GroupNorm plus GELU 497.6 us at 98.2 GB/s.

### Task 4, partly done

New kernels and ops:

- `posconv_depthwise_f16` / `posconv_depthwise`. HuBERT uses a grouped Conv1d with 16 groups over 768 channels. One output channel sums 48 input channels over 128 kernel taps. Padding is 64 and the last sample is dropped. GELU runs in F32 on write. A CPU test passes.
- `bias_add_cols_f16` / `bias_add_cols`. It adds a per-column F16 bias to a time-major `[rows, cols]` tensor. The equivalent row version existed for the decoder but had the wrong axis for HuBERT.

`crates/jeuvoice-omnivoice/src/audio_encode.rs` assembles the position convolution, the initial LayerNorm and the 12 transformer layers. It uses existing GEMM, `to_heads`, `from_heads`, `attention_bidir_grouped`, `layernorm` and `bias_gelu`. Its ignored test in `tests/audio_encode.rs` only prints errors. It is marked WIP.

`crates/jeuvoice-omnivoice/src/lib.rs` declares `audio_encode`, `audio_encode_weights`, `audio_decode`, `audio_weights`, `forward` and `weights` behind the `cuda-kernels` feature.

## 4. The blocking problem

The 12-layer stack does not match the reference. Evidence, in order:

| Check | Result |
|---|---|
| Initial LayerNorm output | Matches the PyTorch computation within F16 rounding |
| One `q_proj` linear plus bias | Matches PyTorch exactly |
| Position convolution | Within 5% of the signal peak after the flat-index fix |
| Layer 0 attention output | Differs by about 0.4 on the first values |
| Layer 0 FFN output | Differs by about 3.5 on the first values |
| Layer 0 full output | Large divergence; the earlier run reached values above 3000 |

A per-column bias op bug caused the values above 3000. It passed the total element count as the column count, so `i % cols` read bias far outside the tensor. That is fixed. The remaining divergence is precision.

F16 GEMMs give small errors in Q and K. A dot product over 64 dimensions and a softmax over 372 keys amplify them. Twelve layers with residual adds amplify them further. The engine runs this stack in F32. The project rule of F16 data with F32 accumulation worked for Whisper and for the OmniVoice main model. It is not enough for this stack.

Two options exist. The supervisor or user must choose.

1. **F32 HuBERT.** Keep activations and GEMMs in F32. `blas.rs` already has `gemm_f32`. This should approach the reference. sm_75 has no tensor cores for F32, so it will be slower, and the arena doubles for those tensors. The position conv and the FFN are the largest buffers.
2. **Accept F16 error.** Keep the current path and set a relative quality bound against the F32 fixture. The generated prompt codes will differ from the engine codes. That changes what the voice clone sounds like, so it needs an ear check in Phase 5.

Before choosing, measure a single layer in F32 and compare it with the `hubert_l0_attention` tap. That gives the real cost and the real gain without rewriting all 12 layers first.

## 5. Traps already found

- Do not call HuBERT a second time on the output of `_extract_semantic_features`. That helper already runs HuBERT, averages the 13 hidden states and downsamples by 2.
- `HubertAttention` in this transformers version has no `self_attn` attribute. Hook the `attention` module to get the output after `out_proj`.
- A hook on a transpose view saves flat data in the underlying memory order. Check shapes against the file bytes, not only the reported shape.
- A CPU reference for the position convolution must apply GELU. The first version compared a raw convolution with a GELU output.
- `bias_add_cols` must take the column count from the tensor shape. Passing `DevSlice::len()` reads bias out of bounds.
- The DAC encoder residual units use the block input width. The downsample conv maps input width to output width.
- The engine keeps the audio tokenizer on the CPU because 800 MB does not fit beside the main model. The Phase 3 finding about fp16 tokenizer overflow applies here too.

## 6. Next steps, in order

1. Decide F32 HuBERT or an F16 quality bound. Ask the user if the choice changes audible output.
2. Add an F32 single-layer comparison against `hubert_l0_attention`. Keep it as a test.
3. If F32 wins, convert the 12-layer stack, then re-check layer 0 and layer 11.
4. Implement `encoder_semantic` with ELU and k3/k1 convolutions. Compare with `encoder_semantic`.
5. Implement the DAC `acoustic_encoder` with its five blocks. Compare with `acoustic_encoder`.
6. Implement `fc` and the RVQ encode. The quantizer uses Euclidean nearest code over 1024 codes of width 64, with the lowest index on a tie. Compare `codes` with the fixture and with `prompt_tokens`.
7. Expose one call from a 24 kHz WAV to `[8, T]`. Wire it into `render_tokens` or add a new example.
8. Review the branch. Fix Critical and Important findings with tests. Add lessons, update the lesson index and the plan checkboxes. Commit each task.

## 7. Rules to keep

- Kernels are Rust only. Device code lives in `crates/jeuvoice-gpu`.
- Every new kernel needs a test against a CPU or PyTorch reference, a `gpu-bench` row and a Turkish lesson with seven parts.
- Use `scripts\cargo.cmd`, never plain `cargo`.
- Save every file as UTF-8 without a BOM. Check non-ASCII characters after an edit.
- Errors use plain words that the user can act on.
- Keep code comments and docs other than lessons in English, with short active sentences.
- Work on a branch. Commit after each task. Merge and push only when the user says so.
