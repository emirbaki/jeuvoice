# Plan: Rust CUDA Phase 3, the Higgs audio decoder

**Goal:** turn the `[8, T]` audio tokens of Phase 2 into a 24 kHz waveform with Rust CUDA kernels. The Python engine stops being the source of the rendered voice on this path. Phase 5 removes the engine from the app.

**Branch:** `rust-cuda-phase3`. Merge to `main` and push only when the user asks.

## The facts this plan uses

Source of truth: `engine/.venv/Lib/site-packages/transformers/models/higgs_audio_v2_tokenizer/modeling_higgs_audio_v2_tokenizer.py` and `.../models/dac/modeling_dac.py`. The installed engine and `tts_lab` agree.

Checkpoint: `audio_tokenizer/model.safetensors`, 805,665,628 bytes, 527 tensors, all F32. Path in the HF cache: `C:\Users\emir-\.cache\huggingface\hub\models--k2-fsa--OmniVoice\snapshots\3fc979d1cd72492cd679c5ac2611e0d7ac047ba1\audio_tokenizer\`. Config: `hop_length 960`, `downsampling_ratios [8,5,4,2,3]`, `codebook_size 1024`, `codebook_dim 64`, `sample_rate 24000`, `frame_rate 25`, `num_quantizers 8`.

Decode path (`HiggsAudioV2TokenizerModel.decode`, L564–590):

1. `audio_codes [1, 8, T]` -> `[8, 1, T]`.
2. RVQ decode. For each of 8 quantizers: `embed [1024,64]`, `project_out.weight [1024,64]` and `bias [1024]`. Each code is embedded, projected to 1024, and summed with the other seven. Every `project_out` bias is added once. Result `[1, 1024, T]`.
3. `fc2`: `Linear(1024, 256)` with bias, applied over positions. Result `[1, 256, T]`.
4. `DacDecoder`: `conv1` `Conv1d(256, 1024, k7, p3)` with bias. Five decoder blocks with strides `[8,5,4,2,3]`, input channels `1024, 512, 256, 128, 64`, output channels `512, 256, 128, 64, 32`. Each block: `snake1` -> `ConvTranspose1d(k=2·s, s, p=ceil(s/2), output_padding=s%2)` -> three residual units with dilations `1, 3, 9`. A residual unit: `snake1` -> `Conv1d(k7, dilated, p=3·d)` -> `snake2` -> `Conv1d(k1)` -> plus the input. The final `snake1(32)` -> `Conv1d(32, 1, k7, p3)` with bias. No final tanh: `_adjust_dac_decoder` (L476–488) replaces it with identity and sets every transposed-conv `output_padding` to `stride % 2`.
5. Length: `960·T` samples. `25 × 960 = 24000 Hz`.

`Snake1d` formula (L95–100): `y = x + (alpha + 1e-9)^-1 · sin(alpha · x)^2`, with `alpha` of shape `[1, C, 1]`. Keep alpha in F32.

The checkpoint stores plain `weight` and `bias` keys. No folded weight-norm keys exist, so Rust reads the tensors directly. Only the RVQ, `fc2`, and `acoustic_decoder` tensors are needed. The encoder, semantic decoder and HuBERT weights stay on disk. Those weights are small in f16: roughly 40 MB against the 1393 MB main-model arena, so one GPU can hold both.

Engine post-processing: `omnivoice.py` L834–872 (`decode` then `_post_process_audio` L874–911): remove silence from the middle 500 ms and the first and last 100 ms, adjust RMS, then fade and pad. Long scripts split into frames and cross-fade (`_generate_chunked`, L913–1010).

## Success criteria

1. The Rust decoder output matches the engine's fp32 decoder on the same token fixture. The engine always decodes on the CPU in fp32 (`omnivoice_backend.py` L35–36), so fp32 is the only valid reference. The engine's fp16 decoder produces NaN from the first decoder block; do not use it as a floor. Exact equality with fp32 is not expected under F16 weights.
2. The sample count is `960·T`, and the sample rate is 24 kHz.
3. One decode of the s1 token fixture stays inside the card with the main model loaded.
4. Every new kernel has a test against a Python or CPU f64 reference, a `gpu-bench` row, and a Turkish lesson.
5. All existing tests still pass.

## Tasks

All eight tasks are complete on branch `rust-cuda-phase3`. The decoder matches the engine fp32 waveform fixture. The engine fp16 decoder is NaN, so fp32 is the only reference. The pydub silence removal and the long-script cross-fade stay deferred.

### Task 1: Reference tool and decoder fixtures

Write `tools/reference/audio_decoder_reference.py`. It loads `audio_tokenizer/model.safetensors` through `HiggsAudioV2TokenizerModel`, reads the Phase 2 `s1.det.npz` `tokens`, and saves a safetensors fixture with tokens, RVQ output, `fc2` output, each decoder block output, and the final waveform. Write both fp32 and fp16 runs. Document the command in `tools/reference/README.md`. Generate the fixture and record the sizes in `docs/development-log.md`.

### Task 2: Audio weight reader

Add `crates/jeuvoice-omnivoice/src/audio_weights.rs`, gated by `cuda-kernels`. Extend `index.rs` if needed. Load only the decoder tensors, convert F32 weights to F16 and keep snake alphas in F32. Validate every shape from the facts above. Add a real-model test that loads the checkpoint and checks the tensor count and a few exact values. Record load time and arena bytes.

### Task 3: RVQ and fc2

New kernels and ops: gather 8 codebook embeddings, project each quantizer with its own matrix, sum the eight results and biases, then `fc2` and its bias. Test against the fixture's RVQ and fc2 taps. Add bench rows.

### Task 4: Snake activation (lesson 14)

New kernel `snake_f16` with a per-channel F32 alpha. Formula in F32, write F16. Test against a CPU f64 reference at several channel counts and alpha values, including a canary. Bench row. Write lesson 14 in Turkish with all seven parts.

### Task 5: Decoder convolutions

New generalized `Conv1d` for kernel 7 with dilation 1, 3, 9 and padding `3·d`, a kernel-1 conv, and `ConvTranspose1d` with the Higgs output padding. Each with bias. Prefer im2col plus cuBLAS for the wide layers, and measure a direct kernel at the narrow ones. Test each against the Python fixture at one real block shape. Bench rows.

### Task 6: Assemble the decoder

Add `crates/jeuvoice-omnivoice/src/audio_decode.rs`: run RVQ, fc2, conv1, five blocks, final snake and conv2 over the Phase 2 `Tokens`. Add an ignored real-model test that decodes the s1 fixture and compares the waveform with the engine's fp32 and fp16 outputs using the relative bound. Report the stage time.

### Task 7: Post-processing and the render tool

Port `_post_process_audio` (remove silence, RMS adjust, fade and pad). Add `examples/render_wav.rs` that takes the token file written by Phase 2's `render_tokens.rs`, decodes it, and writes a 24 kHz WAV. Listen to the result against the engine's WAV. Decide then whether the long-script cross-fade belongs in this phase or Phase 5.

### Task 8: Review and docs

A fresh reader checks the branch. Fix Critical and Important findings with tests. Record the numbers in `docs/development-log.md`, update the lesson index and the plan checkboxes. Commit each task separately.

## Watch list

- The decoder runs after a full Phase 2 decode, so the card already holds 1393 MB. Measure the peak VRAM of both arenas together.
- F16 projection errors can change the waveform even when the argmax of the tokens is stable. Compare with the engine's fp32 run. Its fp16 decoder is NaN from the first block, so there is no fp16 floor.
- The residual stream of the waveform decoder is F16 in the engine. Our rule keeps the running sum in F32 where a residual add occurs.
- The token fixture contains 8 codebooks with id 1024 reserved as the mask. A leftover mask is a decode error, not a valid codebook id.
- The engine writes `part_<i>.wav` at 24 kHz. The app already reads that shape, so the Rust path can keep the same contract.
