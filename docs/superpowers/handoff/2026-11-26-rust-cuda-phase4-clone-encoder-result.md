# Result: Phase 4, the clone encoder

Date: 2026-11-26. Branch `rust-cuda-phase4`, tree clean, not pushed and not merged.

The plan is `docs/superpowers/plans/2026-11-26-rust-cuda-phase4-clone-encoder.md`. This report closes its eight tasks and records what the encoder measures against the engine.

## What the encoder does

One call turns a reference recording into the `[8, T]` prompt ids that the main model uses as the voice prompt:

```
WAV -> resample_sinc 24 kHz -> prepare_wave -> acoustic_encoder (DAC, F32)
                                |            -> fc -> rvq_encode -> ids
                                -> resample_sinc 16 kHz -> hubert_features -> HuBERT
                                                        -> mean of 13 states, every 2nd frame
                                                        -> encoder_semantic
```

`audio_encode::encode_wav(wave24, wave16)` runs the model stages. `audio_prep::prepare_wave` and `jeuvoice_core::audio::resample_sinc` run the engine's front end. `examples/encode_prompt.rs` is the command line tool and writes the token file that `render_tokens` and `render_wav` read.

## Measured against the engine

Maximum absolute error against the fp32 fixture, with the peak in brackets.

| Stage | Error | Peak | Share |
|---|---|---|---|
| HuBERT features (`hubert_input`) | 0.0388 | 8.73 | 0.44% |
| HuBERT layer 11 | 0.0736 | 9.33 | 0.79% |
| Semantic features | 0.0116 | 4.97 | 0.23% |
| `encoder_semantic` | 0.0076 | 7.17 | 0.11% |
| `acoustic_encoder` (F32) | 0.0001 | 11.55 | 0.001% |
| `fc` | 0.0130 | 19.64 | 0.07% |
| RVQ on the fixture `fc` | — | — | 1486/1488 ids |
| RVQ on our `fc` | — | — | 1486/1488 ids |
| End to end, 8 s WAV | — | — | 1488/1488 ids |
| End to end, 5 s WAV | — | — | 882/888 ids |

The HuBERT F16 path at layer 11 stays under the engine's own fp16 error of 0.0900, so HuBERT is left in F16. The DAC acoustic encoder is F32 because F16 rounding there changed 10% of the ids.

The six flips on the 5 second clip sit on near ties in the codebook distance. The same two flips appear when the RVQ runs on the fixture `fc`, so they come from the codebook, not from a stage.

## The front end

The engine's chain is not only the model, and the ids notice.

| Step | Port | Result |
|---|---|---|
| 48 kHz to 24 and 16 kHz | `audio::resample_sinc`, torchaudio's Hann-windowed sinc, width 6, rolloff 0.99 | 2.4e-7 against the engine signal; rubato differed by 0.153 and moved 5.5% of the ids |
| RMS scale to 0.1 | `audio_prep::prepare_wave` | same |
| Silence removal | pydub port: 200 ms middle, 100 and 200 ms edges, -50 dBFS, 10 ms seek, 16-bit | 178543 of 178560 samples equal, 17 one LSB apart |
| Whole 960-sample hops | `prepare_wave` | same |

The app still uses rubato `resample` everywhere else. Only the tokenizer path needs the torchaudio kernel.

## Variable length

The frame count is no longer a constant. `Buffers::plan` takes it, and `hubert_encoder`, `encoder_semantic`, `fc` and `rvq_encode` derive it from the input length.

| Clip | Frames | HuBERT steps | Time | Peak video memory |
|---|---|---|---|---|
| 8 s | 186 | 372 | 1.13 s | — |
| 5 s | 111 | 222 | 0.79 s | — |
| 22.3 s | 558 | 1116 | 2.96 s | 1269 MB, idle 366 MB |

Memory grows with the clip. The first DAC block builds an im2col buffer of 43 MB per second of audio, and the HuBERT attention scratch is 12 × T² F16. On the 4 GB card a reference clip of about 40 s is the ceiling.

## New kernels

All are in `jeuvoice-gpu` with a CPU reference test and a `gpu-bench` row.

| Kernel | Size | Time | Of the limit |
|---|---|---|---|
| `conv1d_im2col_gen_f16` | 1x119360 k10 s5 | 9.5 to 22.2 us | 22 to 52% |
| `conv1d_im2col_gen_f32` | 1x178560 k7 s1 | 40.0 us | 74% |
| `groupnorm_gelu_f16` | 512x23871 | 543.6 us | 47% |
| `posconv_depthwise_f16` | 768x372 k128 | 11987.3 us | 2% |
| `snake_f16` | 32x205440 | 168.9 us | 81% |
| `snake_f32` | 64x178560 | 550.5 us | 86% |
| `bias_add_rows_f32` | 64x178560 | 528.3 us | 90% |
| `nearest_code_f16` | 1488 frames, 1024 codes of 64 | 2163.0 us | 47% |

The first row moves between runs because the kernel is short enough that the launch and the desktop load dominate it. `nearest_code_f16` runs eight times per encode, so its 2.2 ms is 17 ms in all.

Lessons 15 and 16 cover them in Turkish. Lesson 16 also has the F32 variants.

## Open items

1. **Position convolution, 12.0 ms.** A scalar kernel with no shared-memory reuse over 48 × 128 terms per output, 2% of the tensor limit. A speed item only.
2. **PCIe traffic in the DAC path.** Each op uploads its input and downloads its output, about 45 MB each way at the first block. Keeping the tensors on the device should bring 1.2 s to about 0.6 s or less. It cannot change the ids.
3. **The 40 s memory ceiling.** A windowed convolution instead of the full k7 im2col at the first DAC block removes the 43 MB per second. Long reference clips then fit.
4. **App wiring.** Done for the tokenizer: the app writes the clone prompt with the Rust encoder and the engine reads it. The main model still runs in the engine, and Phase 5 removes it.
5. **Two near-tie flips.** Exact ids need an F32 or exhaustive tie check in the RVQ. Today 99.87% of the ids match on the fixture waveform and 100% from the WAV.

## Tests

Run the encoder tests one file at a time, because the model needs about 1 GB:

```
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_encode -- --ignored --nocapture --test-threads 1
```

The file has nine tests: the position conv, HuBERT features, HuBERT stages, the semantic features with `encoder_semantic`, the acoustic encoder, `fc` with the RVQ, `encode_wav`, the 8 second WAV through the prepared front end, and the 5 second clip. `tests/audio_prep.rs` has five plain tests.

All suites pass: plain, GPU kernels, OmniVoice with `cuda-kernels`, and Whisper with `cuda-kernels`.

## Commits

From `00bd36f` (the plan and the fixtures) to `ff98705` (variable length), 24 commits on the branch, none pushed. The encoder work is `0f13d71`, `79ed71d`, `7ca0fb0`, the four fixes `a20cb12` to `0eb76fb`, `eae7f8e`, `323625b`, `718fa7a`, `813692d`, `1252cef`, `bc07bbd` and `ff98705`. The front end is `19772da` and `bc07bbd`.
