# Plan: Rust CUDA Phase 4, the Higgs audio encoder

**Goal:** turn a reference voice WAV into the `[8, T]` prompt token ids of the engine's `create_voice_clone_prompt`. Phase 2 uses those ids from a fixture. Phase 4 produces them on the Rust kernels.

**Branch:** `rust-cuda-phase4`. Merge to `main` and push only when the user asks.

## The facts this plan uses

Source of truth: `engine/.venv/Lib/site-packages/omnivoice/models/omnivoice.py` L729–832, and `.../transformers/models/higgs_audio_v2_tokenizer/modeling_higgs_audio_v2_tokenizer.py` L490–562. The checkpoint and its config are in the HF cache under `k2-fsa/OmniVoice`, folder `audio_tokenizer/`.

Encode path of `HiggsAudioV2TokenizerModel.encode` (L512–562):

1. Resample 24 kHz to 16 kHz (`torchaudio.functional.resample`, L491–494).
2. Pad 160 samples at both ends (L499).
3. HuBERT on `[1, 119360]` (L500–502), with `output_hidden_states=True`.
4. Mean the 13 hidden states and take every second frame (L504–508): `[1, 186, 768]`.
5. `encoder_semantic` on the transpose (L545): `[1, 768, 186]`.
6. `acoustic_encoder` on the 24 kHz waveform (L552): `[1, 256, 186]`. No pad for `N = 178560`.
7. Concatenate acoustic first, then semantic (L554): `[1, 1024, 186]`.
8. `fc` (L555), then the 8-quantizer RVQ encode (L556–557): `[1, 8, 186]`.

HuBERT: 7 conv layers in the feature extractor (GroupNorm on the first, GELU on all), LayerNorm plus Linear 512→768 projection, a depthwise position conv with weight norm, then 12 encoder layers with 12 heads of 64 dims and an FFN of 768→3072→768. All attention is non-causal.

DAC acoustic encoder: conv1(1→64,k7,p3), five downsampling blocks with strides `[8,5,4,2,3]`, each with three residual units (dilations 1, 3, 9) and a k-`2s` stride-`s` downsample conv, then Snake(2048) and conv2(2048→256,k3,p1). Snake alphas are F32.

`encoder_semantic`: conv(768→768,k3,p1,bias=False), two blocks with ELU, k3 dilated conv, ELU, k1 conv, and a k3 stride-1 downsample conv with bias.

RVQ encode: for each of 8 quantizers, `project_in` Linear 1024→64, then Euclidean nearest code among 1024 codes of dim 64, subtract `project_out(code) + bias` from the residual. Ties go to the lowest index, as in `torch.argmax`.

The checkpoint holds 527 tensors. Phase 3 loads 144 of them. The encoder needs 351 more, including HuBERT's 12 layers, the DAC encoder, the semantic encoder, `fc`, and the eight `project_in` matrices. `fc1` and `decoder_semantic` stay unused.

A measured finding from Phase 3 governs precision: the engine's fp16 decoder overflows in Snake and produces NaN. The encoder will use F16 data with F32 accumulation, but keep Snake alphas in F32 and check every stage against the fixture.

## Success criteria

1. For the `prompt8.wav` fixture, the Rust encoder produces the same `[8, 186]` ids as the engine, or a measured share with an explicit bound. Exact equality is the goal; a near-tie in the codebook distance can flip one id.
2. The hidden states before the RVQ match the engine's fp32 taps within a bound derived from the engine's own fp16 error.
3. Every new kernel has a CPU or PyTorch reference test, a `gpu-bench` row and a Turkish lesson.
4. All existing tests still pass.

## Tasks

Tasks 1 to 7 are complete on branch `rust-cuda-phase4`, and the WAV front end is ported too: `encode_prompt` turns a raw 48 kHz WAV into the engine's prompt ids, 1488 of 1488 on the 8 second fixture and 882 of 888 on a 5 second clip. The encoder takes any length now. A 24 second clip runs in 2.96 s and uses about 900 MB of video memory. The app computes the clone prompt with this encoder and the engine renders from those ids.

### Task 1: Reference tool and encoder fixtures

Write `tools/reference/audio_encoder_reference.py`. It loads `audio_tokenizer/model.safetensors`, reads `target/reference/omnivoice/prompt8.wav`, follows `create_voice_clone_prompt` (24 kHz load, RMS check, silence trim, crop to whole 960-sample chunks), and hooks the HuBERT hidden states, the semantic features, `encoder_semantic`, `acoustic_encoder`, `fc` and the RVQ ids. Save fp32 and fp16 fixtures. Document the command in `tools/reference/README.md`.

### Task 2: Encoder weight loader

Extend `audio_weights.rs` with the encoder tensors, or add `audio_encode_weights.rs`. Validate all shapes from the facts above. Fold the position-conv weight norm on the host from `original0`/`original1`. Add a real-model test that loads and checks a few exact values. Record load time and bytes.

### Task 3: HuBERT feature extractor

New generic Conv1d im2col for kernel 2, 3 and 10 with stride, dilation and explicit padding. New GroupNorm-over-time kernel for the first layer and a GELU without bias. LayerNorm and Linear already exist. Test each against the Python fixture taps. Bench rows.

### Task 4: HuBERT encoder

Depthwise position conv with even-kernel crop. 12 layers of non-causal attention, LayerNorm and FFN. Reuse `attention_flash128` only if the head width fits; otherwise use the grouped path with F16 scores. Test the first and last layer outputs against the fixture.

### Task 5: Semantic and acoustic features

Mean the 13 HuBERT hidden states in F32 and downsample by 2. `encoder_semantic` with ELU and k3/k1 convs. DAC `acoustic_encoder` with its five blocks and Snake. Test each stage against the fixture.

### Task 6: Projection and RVQ encode

`fc` on the concatenated `[acoustic, semantic]` features. Eight `project_in` matrices, then a Euclidean nearest-code kernel with F32 accumulation and a lowest-index tie rule. Subtract the decoded code from the residual between quantizers. Test the ids against the fixture.

### Task 7: Assemble and expose

Add `src/audio_encode.rs` with one call from a 24 kHz mono WAV slice to `[8, T]` ids. Add an example that writes the token file that `render_wav` reads, so a reference WAV and text can go straight to a WAV. Test the full path against `prompt_tokens` of s1.

### Task 8: Review and docs

A fresh reader checks the branch. Fix Critical and Important findings with tests. Record numbers in `docs/development-log.md`, add lessons, update the lesson index and the plan checkboxes. Commit each task separately.

## Watch list

- The engine's `remove_silence` uses pydub threshold segmentation. Phase 4 can take an already-trimmed WAV first; the trim itself may move to Phase 5.
- `torchaudio.functional.resample` and `jeuvoice_core::audio::resample` may differ. The fixture should use a WAV at 24 kHz and the Rust path must resample to 16 kHz. Compare the HuBERT input tap before blaming the model.
- The 13 hidden states include the input to layer 0, captured by `output_capturing.py`. A missing one changes the mean.
- Position-conv weight norm is stored as `original0`/`original1`, not folded. Fold once on the host.
- The HuBERT encoder has 12 layers of 768 width. With the main model and the decoder already on the card, VRAM is the limit. Load only one model at a time, or measure the peak before wiring the app.
