# AGENTS.md

Rules and commands for coding agents in this repo. Read this first.

**Current work:** the Rust CUDA inference project. Phase 5 is complete on `main`: the app has no Python engine. The voice renders on the Rust models (`crates/jeuvoice-omnivoice`), the clone encoder and Whisper run on the Rust kernels, and setup downloads the base model (3.27 GB) with no Python. The engine types live in `crates/jeuvoice-app/src/services/engine_api.rs`, the training data jobs run in Rust (`services/prep_jobs.rs`), and the Hugging Face dataset reader uses the dataset viewer API (`jeuvoice-core/src/train_prep/hf_viewer.rs`). The log sections are "Phase 5, the engine deletion" and "Phase 5, the clone reference text". The Phase 5 plan is `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`, the result is `docs/superpowers/handoff/2026-11-30-rust-cuda-phase5-result.md`, and the follow-up is `docs/superpowers/handoff/2026-12-01-rust-cuda-phase5-followup-handoff.md`.

**The follow-up round (2026-12-01, branch `phase5-first-start-test`).** The first start on a clean profile passes. A seed-only render was distorted at the start of the sentence: the unconditioned pass of a decode step wrote its logits to the same arena rows as the conditioned pass, so it overwrote the first frames of the target. `decode::logit_write_rows` separates the two (log section "Phase 5, the no-prompt voice", test `tests/decode_gpu.rs::tokens_match_the_no_prompt_reference`). Criterion 4 judges the duration on the frame count since 2026-12-01 (log section "Phase 5, criterion 4 on the raw duration"). Open items: the ear check on the adapter run, and a new Windows user through the installer. Earlier history: Phase 4 in `docs/superpowers/handoff/2026-11-26-rust-cuda-phase4-clone-encoder-result.md`, Phase 2 in `docs/superpowers/handoff/2026-11-25-rust-cuda-phase2-p3-p5-result.md`, Phase 1 in `docs/superpowers/handoff/2026-11-25-rust-cuda-phase1b-handoff.md` and Phase 0/1a in `docs/superpowers/handoff/2026-11-24-rust-cuda-handoff.md`.

## The project

JeuVoice is a Windows desktop app in Rust for Turkish speech: transcription (Whisper), text-to-speech (OmniVoice), voice making and training. The README has the user view.

| Crate / folder | Content |
|---|---|
| `crates/jeuvoice-app` | the app (rune UI) |
| `crates/jeuvoice-core` | audio, projects, subtitles, text tools |
| `crates/jeuvoice-whisper` | Whisper: `CudaWhisper` on our Rust kernels (the GPU path), whisper-rs/whisper.cpp on the CPU (the fallback), the ggml reader |
| `crates/jeuvoice-gpu` | **all GPU kernels** (Rust, cuda-oxide), cuBLAS, the arena, test and bench helpers |
| `crates/jeuvoice-omnivoice` | the voice: OmniVoice on the Rust kernels, the text rules, the clone encoder, the render service |
| `crates/jeuvoice-kaggle` | the Kaggle API |
| `docs/cuda-lessons/` | CUDA lessons in Turkish, one per kernel |
| `tools/reference/` | developer-only Python tools for reference tensors. They run with `engine\.venv` (`scripts\reference-env.cmd` makes it, git ignores it) |

## Commands (Windows, PowerShell)

| Command | What it does |
|---|---|
| `scripts\cargo.cmd test` | plain tests of the default members. No cuda-oxide tools needed. |
| `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu` | GPU kernel tests through the cuda-oxide backend |
| `scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels` | Whisper GPU tests. Add `--release --test <file> -- --ignored --nocapture --test-threads 1` for the real-model tests, one file at a time. |
| `scripts\cargo.cmd oxide build -- -p jeuvoice-gpu --bin gpu-bench --release` | build the benchmark table |
| `target\release\gpu-bench.exe [filter]` | run it. Put `%CUDA_PATH%\bin\x64` on PATH first, for cuBLAS. |
| `powershell -ExecutionPolicy Bypass -File scripts\compare-whisper.ps1` | the Phase 1 criteria: whisper.cpp (CPU) against `CudaWhisper` (WER, word starts, time) |
| `powershell -ExecutionPolicy Bypass -File packaging\windows\collect.ps1` | the release bundle; it builds the app with the `cuda-kernels` feature through the oxide backend (about 9 minutes) |

Always use `scripts\cargo.cmd`, not `cargo`. It sets up Visual Studio, bindgen and the cuda-oxide environment. Tests that need the model file or the test audio are `#[ignore]`: run them with `-- --ignored` or `--include-ignored`.

The GPU tools on this machine: Rust 1.99.1 (pinned), CUDA 13.4, LLVM (`C:\Program Files\LLVM`), vcpkg with libffi (`D:\vcpkg`), `cargo-oxide`. The install list is in `docs/development-log.md`, section "Status (Rust CUDA, Phase 0)".

## Hard rules

1. **Kernels are Rust** (`#[cuda_module]`, `#[kernel]` in `crates/jeuvoice-gpu/src/kernels/mod.rs`). Do not write CUDA C++. If cuda-oxide blocks the work, patch a fork of `NVIDIA/cuda-rust` under the user's GitHub account and pin the dependency to it.
2. **Device code lives only in `jeuvoice-gpu`.** A second crate with kernels brings back the PTX file race.
3. **Arena kernels take raw device pointers and a length.** Every `unsafe` block has a `SAFETY` comment that says why it is safe.
4. **PTX target `sm_75`.** No kernel may need `sm_80` features.
5. **Numbers:** fp16 data, fp32 accumulate. Norm and softmax math in fp32.
6. **Tests first.** Write the test, run it, watch it fail, then write the code. Every kernel has a test against a CPU f64 reference or a PyTorch reference tensor, and a `gpu-bench` row.
7. **Every kernel has a lesson** in `docs/cuda-lessons/NN-name.md`, in **Turkish**, with these 7 parts:
   1. what the operation does in the model, with the formula
   2. why the model needs it, and how often it runs
   3. a naive kernel first, with its measured speed
   4. each change that makes it faster, one at a time, with the reason and the new measured speed
   5. the card's limit for this kernel and how close it gets
   6. what to look at in the PTX and in Nsight Compute
   7. exercises
8. **Code comments and docs other than the lessons are in English**, in ASD-STE100 style: active voice, short sentences, no contractions, no semicolons, simple words.
9. **Measure, do not guess.** Check a speed change with `gpu-bench`, and check the PTX in `target\oxide-ptx\jeuvoice_gpu.ptx`.
10. **Errors in plain words** that the user can act on (see `GpuError` and `WhisperError`).
11. **Do not change the app UI** in Phase 1.
12. **Git:** work on a branch. Commit after each plan task. Merge to `main` and push only when the user says so.

## Pitfalls already found

- `C:\mingw64` on PATH breaks bindgen. `scripts\cargo.cmd oxide` removes it.
- `vcvars64.bat` sets `VCPKG_ROOT` to the Visual Studio copy, which has no libffi. The script looks in `JEUVOICE_VCPKG`, `C:\vcpkg`, `D:\vcpkg` and `%USERPROFILE%\vcpkg`.
- `cargo oxide run` gives the words after `--` to the program. Use `build`, then run the exe.
- `DisjointSlice::from_raw_parts` needs a type, for example `let out: DisjointSlice<f32> = ...`.
- The built-in `f16` needs `#![feature(f16)]` (already in `jeuvoice-gpu`).
- Two GPU test runs at the same time can run out of the 4 GB of video memory. Run one at a time.
- **Save every file as UTF-8 without a BOM.** One edit tool read UTF-8 files as Windows-1252 and saved them again, so `Q·Kᵀ` became `QÂ·Káµ€` in 7 files. Commit `fix: repair double-encoded comments` repaired them. After an edit, check that non-ASCII characters (`·`, `ᵀ`, `²`, Turkish letters) still look right.
- An `[f16; 2]` load compiles to two 2-byte loads. That is fine here: the L1 cache merges them (lesson 1).
- A kernel change can break a test in the other crate. After a change in `jeuvoice-gpu`, run the tests of `jeuvoice-gpu` and of `jeuvoice-whisper --features cuda-kernels`.
- The real-model tests of one file run in parallel by default and can use more than 4 GB of video memory. Use `--test-threads 1`.
- A Bash heredoc with quotes in it breaks the Bash tool. Write the script to a file first and run that file.
- A Python string with Windows paths turns `\t` and `\r` into control characters. Use raw strings (`r'...'`) or write the text with a file tool.
- `Start-Process -PassThru` in PowerShell 5.1 leaves `ExitCode` empty unless the script reads `$p.Handle` right after the start.
- The Windows driver (WDDM) does not report video memory per process. Measure the whole card (`nvidia-smi --query-gpu=memory.used`) minus the idle value.
- When the plan and the whisper.cpp source disagree, the source wins. Record the case as a ruling in the ledger.
- **whisper.cpp is CPU only on Windows since 2026-11-30.** The crate sets no `cuda` feature, so `WhisperRs` always loads on the CPU. The GPU path is `CudaWhisper` behind `cuda-kernels`, and `JEUVOICE_CUDA_WHISPER=0` forces whisper.cpp. Do not add the feature back to measure the old GPU row: the numbers are in the log.
- **`target\` grows fast.** The workspace profile keeps third-party crates free of debug info and turns incremental off. `target` still reached 57 GB once, because the artifacts came from before that profile. After a profile change, delete `target\debug` and `target\release` (never `target\reference`, `target\compare` or `target\oxide-ptx`) and rebuild. The lean profile gives about 13 GB for the debug builds with every feature.
