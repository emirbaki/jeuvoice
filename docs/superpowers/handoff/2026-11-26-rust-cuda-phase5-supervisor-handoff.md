# Phase 5 supervisor brief: removing the Python engine

Date: 2026-11-26. Branch `rust-cuda-phase4`. This brief states where the Rust CUDA work
stands, what Phase 5 changes, and what a reviewer should check. The plan is
`docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`.

## 1. The project in one page

JeuVoice is a Windows desktop app in Rust for Turkish speech: transcription, text to speech,
voice making and training. The app is Rust. Speech runs today in a local Python process,
`engine/`, which the app starts and talks to over HTTP.

The Python engine costs three things:

1. **First start.** The app installs Python and the locked packages. That takes 10 to 15
   minutes before the first render.
2. **Speed.** Every render carries an HTTP round trip, JSON, and a Python process that holds
   the model.
3. **Ship size.** The bundle carries a Python archive and a package list.

The Rust CUDA project replaces the Python engine with kernels in `jeuvoice-gpu` and model code
in `jeuvoice-omnivoice`. The app then calls Rust directly. The end state is one binary, no
Python, faster renders, and the same sound.

Training stays on Kaggle with PyTorch. A 4 GB card cannot train a LoRA adapter, and the app's
training flow already sends a bundle to Kaggle.

## 2. How the model pipeline maps to the phases

```
reference WAV --(Phase 4)--> [8, T] prompt ids
script + prompt ids --(Phase 2)--> [8, T] audio tokens
tokens --(Phase 3)--> 24 kHz wave --(Phase 5 P1)--> finished part WAV
```

| Phase | Content | State |
|---|---|---|
| 0 and 1a | The CUDA tools, the kernels crate, Whisper on the Rust kernels | Merged on `main` |
| 1b | The Whisper decoder path | Merged on `main` |
| 2 | The OmniVoice main model: text to audio tokens | Done on `rust-cuda-phase4` |
| 3 | The audio decoder: tokens to a 24 kHz wave | Done |
| 4 | The clone encoder: a reference WAV to the prompt ids | Done, wired into the app |
| 5 | Remove the engine, move the rest of the pipeline to Rust | Started, P1 and P2 done |

## 3. What the Rust path measures today

The reference script is s1: 8.4 s of audio, 214 frames, a 186 frame voice prompt, measured on
an RTX 3050 Ti Laptop, 4 GB.

| Stage | Rust | The engine | Note |
|---|---|---|---|
| Voice prompt from a WAV | 1488 of 1488 ids | same ids | Phase 4, from the raw WAV |
| Text and prompt to tokens | 2.23 s | 4.6 s | Phase 2 |
| Tokens to a wave | 0.36 s | 1.7 s | Phase 3 |
| Post-process | 1e-8 against the engine | — | Phase 5 P1 |
| Script to parts | 6 of 6 cases equal | — | Phase 5 P2 |
| Video memory, model loaded | about 1.4 GB | 2034 MiB | 4 GB card |
| Model load with the adapter | 5.6 to 6.4 s | 7.2 s in process | Phase 2 target 25 s |

The Rust token stage plus the decoder is about 2.6 s against the engine's 6.1 s for the same
script.

## 4. Phase 5 work packages

| Package | Content | State |
|---|---|---|
| P1 | Post-process: silence removal, reference level, fade and pad | **Done** |
| P2 | Script to parts: paragraphs, languages, cleaning, respell, seeds | **Done**, one gap |
| P3 | The Turkish normalizer, `trnorm`: numbers, dates, abbreviations | Planned, the largest text piece |
| P4 | Pitch shift, a phase vocoder | Planned, not on the critical path |
| P5 | The render service in the app, in place of `EngineApi` | **Next** |
| P6 | Training helpers: clip cleaning, manifests, adapter download | Planned |
| P7 | Setup and packaging: remove the Python install | Planned |

P2's gap is explicit. The engine runs `trnorm.normalize` before cleaning, so it reads `2024`
as "iki bin yirmi dört". That package is about 1900 lines. Today a number stays a number, a
test records it, and the parity cases avoid digits.

## 5. Decisions the reviewer should know

1. **F16 for the models, F32 where rounding changes the result.** The main model and the
   HuBERT encoder run in F16 with F32 accumulation. The DAC acoustic encoder runs in F32,
   because F16 there moved 10% of the prompt ids. The measured error is at or below the
   engine's own fp16 error at every stage.
2. **The engine's own front end, not a similar one.** The app resamples with torchaudio's
   windowed sinc and removes silence with a pydub port. Using rubato instead moved 5.5% of the
   prompt ids.
3. **Any clip length.** The encoder sizes its tensors from the frame count. A 22 s clip takes
   2.96 s and about 900 MB of video memory.
4. **The clone prompt is made in Rust.** The app writes `ref.bin` and the engine reads it. The
   prompt file is checked against the engine's own prompt by a GPU test: same ids, same sound,
   difference 0.0.
5. **Video memory decides the load order.** With the audio tokenizer on the card beside the
   main model, the card reached 3.9 GB, thrashed, and one render took 202 s instead of 6 s. The
   tokenizer stays on the CPU, and the encoder is released before a render.
6. **Train on Kaggle.** The trainer stays Python. Phase 5 removes the inference engine only.

## 6. Risks

| Risk | Evidence | Plan |
|---|---|---|
| Video memory on 4 GB | The 202 s render above | Load and release order is part of P5 |
| Text parity without `trnorm` | A number stays a number today | P3, with a corpus comparison |
| Sound parity | F16 kernels and a different RNG stream, so no sample equality | Criteria: duration 2%, RMS 1 dB, ear |
| Long scripts | The engine renders part by part, the app joins | P5 keeps the part files and the progress |
| Two `plan_parts` | Rust and Python can drift apart | The vectors come from the engine; regenerate them with the tool |

## 7. What Phase 5 changes for the user

| Today | After Phase 5 |
|---|---|
| First start installs Python and packages, 10 to 15 minutes | First start downloads the models only |
| Renders go through a Python process | Renders run in the app |
| The bundle carries Python and a package list | The bundle carries the app and the CUDA libraries |
| The app depends on `engine/` being healthy | No separate process to start or restart |

## 8. Next steps, in order

1. P5: a render service in Rust behind a trait, using P2's parts, the Phase 2 token stage, the
   Phase 3 decoder and P1. First with one part, then with the part loop, progress and cancel.
2. P3: the normalizer.
3. P6 and P7: the last engine calls and the install steps.
4. Delete `engine/`, `crates/jeuvoice-engine-client` and the setup steps.
5. P4: the pitch shift, when the rest works.

## 9. How to check the work

```
scripts\cargo.cmd test
scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
```

The real-model tests are ignored. Run one file at a time:

```
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test audio_encode -- --ignored --nocapture --test-threads 1
```

The engine reference tools live in `tools/reference/`. They need no checkpoint except
`audio_encoder_reference.py`.

## 10. Where the record is

| Document | Content |
|---|---|
| `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md` | The Phase 5 plan and its packages |
| `docs/development-log.md` | Every step, with the numbers |
| `docs/superpowers/handoff/2026-11-26-rust-cuda-phase4-clone-encoder-result.md` | The encoder result and its stage table |
| `docs/cuda-lessons/` | Sixteen Turkish lessons, one per kernel |
| `AGENTS.md` | The rules and the commands for the next agent |
