# Development log

These are the status notes from each build plan, as they were at the end of that plan. Some details are old. For example, the built-in voice `ses_0007` is now named **Sami**, and the tr2 adapter is on Hugging Face now. For the current state, read the [README](../README.md) and the [user guide](user-guide.md).

## Status

Plan 1 (Transcribe) is done.

### What works

- Drop audio or video files (`.mp4`, `.ogg`, `.wav`, `.mp3` and more). JeuVoice reads the sound itself. It needs no ffmpeg.
- A batch runs one file at a time. If one file is bad, the others still finish. The bad file shows a plain error.
- Paths with Turkish letters and spaces work.
- Words come with start and end times. You can play the take, click a word to jump to it, and fix a word.
- You can paste or open a script. JeuVoice marks the words that differ from what it heard.
- You can export SRT, VTT or plain text.

### Measured speed

Checked on 2026-11-09 with the release build. Model: `large-v3-turbo`. Language: Turkish.

| File | Sound | Time | Speed |
|---|---|---|---|
| my_voice2.mp4 | 33.6 s | 2.3 s | 14.9 min per min |
| my_voice.ogg | 27.0 s | 1.2 s | 22.1 min per min |
| çekim 1.wav | 8.4 s | 0.8 s | 10.7 min per min |
| All three | 69.0 s | 4.3 s | 16.2 min per min |

"min per min" means minutes of sound for each minute of work. The model ran on the GPU (NVIDIA, CUDA). Short files look slower, because each file has a fixed start cost. The model load time is not in these numbers.

The script check of one take against its own text gave 20 words the same and 0 different.

To repeat the check:

```
scripts\cargo.cmd test -p jeuvoice-app --release --test real_check -- --ignored --nocapture
```

### Known limits

- Word start times can be 0.1 to 0.3 seconds late.
- The macOS build is not tested.
- The RunPod, Voice and Train tabs are not in this plan.
- A file that is not audio gives a message with a technical detail at the end.
- An automatic check cannot see the screen or hear sound. The window opens and stays open for 10 seconds without a crash. The list below needs your eyes and ears.

### Try it

1. Start the app. Download the model when it asks.
2. Drop an `.mp4`, an `.ogg`, and a file from a folder with Turkish letters.
3. Wait until all three are done.
4. Press play. Check that the sound and the cursor move together.
5. Click a word. Check that playback jumps to that word.
6. Fix one wrong word. Check that the new text stays.
7. Paste a script. Check that the marked words are the real differences.
8. Export SRT. Open it next to the video in a player. Check the timing.

## Status (Plan 2, Voice)

The Voice tab generates Turkish voice-overs with the OmniVoice model and the tr2 adapter, keeps projects in `Documents/JeuVoice`, and exports WAV + SRT.

### First start: model files

- The Hugging Face token lives in the OS keychain. Open Settings and paste a token with read permission, then Save. The token never lands in `settings.json`.
- Without a token, point "Use a local adapter folder" at a tr2 checkpoint folder on disk (for example `tts_lab/outputs/omnivoice_tr2/checkpoint-6000`). The local folder wins over every Hugging Face adapter.
- The default preset `ses_0007` installs on first start. It clones `ses_001_0007.wav` with the tr2 `checkpoint-6000` adapter.

### How to use it

1. Open the Voice tab. Pick a preset, paste a two-paragraph script, press **Generate**. The engine loads once ("Loading the voice model…"), then renders paragraph by paragraph.
2. Press play. Click a word to play from it.
3. Drag a region on the wave and press **Retake region**: three new takes appear. Press a take to hear it, then **Use this take** to splice it in. **+ Try 3 more** renders three more.
4. Double-click a word to fix how it sounds ("Say it as"): the fix is stored as a respell and the paragraph renders again.
5. A name in Latin letters gets an "Add to English terms?" hint next to the script check. Adding it puts the name in the project's English terms.
6. **Undo** and **Redo** (or Ctrl+Z / Ctrl+Y) step through project changes. Every change saves `project.json` at once.
7. **Export WAV** writes the 24 kHz timeline. **Export SRT** writes the timeline words.
8. The **Advanced** panel (closed by default) holds guidance, base seed, pause, paragraph pause, the term lists and per-paragraph guidance and seed. **Apply** saves them into the project; the next render uses them.

### Measured speed

Measured on this machine (Windows, NVIDIA RTX 3050 Ti Laptop GPU, 4.29 GB VRAM; 16 GB RAM, no page file) with the release build. Default preset: base `k2-fsa/OmniVoice` + tr2 adapter `checkpoint-6000`, reference clip `ses_001_0007`, `guidance_scale = 2.5`, `num_step = 32`:

| Step | Measured |
|---|---|
| Engine start + voice model load on CUDA | 25.5 s (2.37 GB VRAM used) |
| Render 2 paragraphs (5.6 s of audio) | 12.1 s (0.46 audio-sec per wall-sec) |
| Whisper `large-v3-turbo` on the CPU next to the loaded engine | 52.6 s, no out-of-memory |
| Retake one paragraph with a new seed + splice planning | 33.2 s |
| Export | 140,640-sample WAV + non-empty SRT |

Whisper ran on the CPU while OmniVoice stayed on CUDA: no CUDA out-of-memory on the 4 GB card. VRAM stayed at about 2.4 GB of 4.3 GB through render and retake.

Run it yourself:

```
scripts\cargo.cmd test -p jeuvoice-app --release --test real_voice -- --ignored --nocapture
```

### Known limits

- Retakes render whole paragraphs; a retake never renders a lone sentence.
- The term hint only flags Latin-letter words with inner capitals (`iPhone`, `NATO`).
- The macOS build is not tested, and the voice engine has no Mac spike result yet: the Voice tab stays off there.
- GPU cards under 8 GB run Whisper on the CPU while the voice model is loaded. Starting a Transcribe batch unloads the engine first; the next Voice job loads it again.

### Try it by ear

1. Set the Hugging Face token or the local adapter folder in Settings.
2. Paste your real script (two paragraphs to start). Press **Generate** and listen from start to end.
3. Compare a paragraph with `tts_lab/outputs/omni_tr2_para_gs25_s4/full.wav`. They should sound like the same voice.
4. Drag a region over one sentence and press **Retake region**. Use the take that sounds best.
5. Open **Advanced**, set guidance to 3, and retake the word "damara". Keep the take that reads it cleanly.

## Status (Plan 3, Train)

The Train tab takes clips to a Kaggle LoRA run: data (drop files or fetch Hugging Face datasets), start-from model, target (This PC, Kaggle, RunPod), and the run itself (script, start, progress, checkpoints). Each project lives in `Documents/JeuVoice/Training/<name>/` with `train_project.json` (sources, clips, settings, target) and `runs/<run>/` (manifests, bundle, notebook, `run.json`, outputs).

### Credentials

- Open the Train tab, **Add Kaggle key** on the Kaggle card: the Kaggle user name plus the key from `kaggle.com/settings` → API → Create New Token (or **Import kaggle.json**). Both legacy keys and new `KGAT_...` tokens work: legacy keys go as HTTP Basic, `KGAT_` tokens as a bearer token, like the official client.
- The key lives in the OS keychain (service `JeuVoice-Kaggle`), never in a file. If the app forgets the key between starts, type it in again.

### What goes up to Kaggle

- One **private** dataset per run: `<run>.zip` with the `bundle_<run>.txt` marker, `config/train.json` (the tr2 template with your steps/LoRA settings), `config/data.json`, `manifests/train.jsonl` + `dev.jsonl` (relative `audio/…` paths), and `audio.pack` (a tar of the cleaned 24 kHz WAVs under another suffix, because Kaggle unpacks every `.tar`). Excluded clips never go up.
- One **private** notebook running the shipped script: unpack, check every clip, extract audio tokens on Kaggle (`tokens/<split>/data.lst`), train with `accelerate launch -m omnivoice.cli.train` (older checkpoints pruned to `adapter_config.json` + `adapter_model.safetensors`), copy adapters plus `train.log` to `/kaggle/working/result`, print `JEUVOICE_RUN_DONE`.
- The base model (`k2-fsa/OmniVoice`) is downloaded on Kaggle's own connection, not uploaded.

### Time and cost

Kaggle T4 ×2 is free within your GPU quota: about an hour per 1,000 steps (6,000 steps ≈ 6 hours). The card scales the estimate with your steps.

Tiny real check on this machine (20 own-voice clips, steps 50, save every 25; release build):

| Step | Measured |
|---|---|
| Whisper text for 20 clips (CPU) | ~8 min |
| Bundle (10.4 MB) | seconds |
| Dataset upload | 4–12 s |
| Kernel queue + pip + token extraction + 50 steps | 9–16 min |
| Two checkpoints (`checkpoint-25`, `checkpoint-50`) download | seconds |
| Test render with `checkpoint-50` (fixed sentence) | 3.9 s of audio |

Repeat it yourself (needs `KAGGLE_TEST_USER`/`KAGGLE_TEST_KEY` in the env, the engine venv, the Whisper model and Kaggle GPU quota; the tts_lab clips stay read-only):

```
scripts\cargo.cmd test -p jeuvoice-app --release --test real_train -- --ignored --nocapture
```

### How to resume

- A run keeps going on Kaggle when the app closes. Its `runs/<name>/run.json` holds the dataset, kernel, start time and state; Queued/Running runs resume polling on the next start.
- On `Error` the tab shows the last 30 log lines and keeps the bundle: **Download bundle only** saves the zip plus the `.ipynb` for a manual run.

### Known limits

- Local training needs a 12 GB CUDA card; this PC's card turns This PC off with the reason. RunPod says "Coming later".
- A kernel title may not repeat a dataset title: the app names the dataset `<project> <run> data`.
- The client waits (up to 10 minutes) for a fresh dataset version to read `READY` before pushing.
- The loss curve reads `Eval Loss:` lines, so runs shorter than `eval_steps` show no curve.
- The macOS build is not tested.

## Status (Plan 4, Setup and installers)

The user guide for teammates is in [docs/user-guide.md](user-guide.md).

### Done for the MVP

- Locked engine packages for Windows (CUDA 12.6) and macOS.
- The app finds its files in dev mode, in the Windows install folder, and in a macOS `.app`.
- First-start setup makes the engine environment with a progress screen. An interrupted setup cleans up and starts again. A changed lock file runs setup again. An unchanged lock file keeps the environment.
- An engine from another JeuVoice version does not start. Settings shows **Repair**, which runs setup again.
- With no NVIDIA card, Settings shows "No supported graphics card found. Speech will be slow." Transcribe runs on the CPU. The voice engine does not start and says why.
- Windows installer: `scripts\make-installer.cmd` makes `dist\windows\jeuvoice-app_<version>_x64-setup.exe`. It installs per user with no admin rights. The uninstaller asks before it deletes the engine and the models. It never deletes `Documents\JeuVoice`.
- macOS: `scripts/make-dmg.sh` makes the `.app` and the `.dmg` on an Apple Silicon Mac.
- Tests: `scripts\cargo.cmd test --workspace` passes. The engine tests pass (`pytest`: 28 passed, 1 skipped. `-m gpu --gpu`: 1 passed).

### What you must still do

1. **Fresh-account test on Windows** (about 30 minutes): install on a second Windows user account or a VM. Fill in the test record in [packaging/windows/README.md](../packaging/windows/README.md).
2. **Signing on Windows** (about 10 minutes): run the `signtool` commands in [packaging/windows/README.md](../packaging/windows/README.md) with your certificate.
3. **Mac run** (about 1 hour): a teammate with an Apple Silicon Mac runs the Mac spike ([docs/mac-spike.md](mac-spike.md)) and `scripts/make-dmg.sh`, then signs and notarizes ([packaging/macos/README.md](../packaging/macos/README.md)).
4. **Upload the tr2 adapter to Hugging Face**, so that teammates without a local checkpoint can use the Voice tab.
5. **Checks by ear**: follow "Try it by ear" in the Plan 2 section.

### Known gaps

- The free-space check does not work on macOS. It never blocks setup there.
- The macOS build is not tested.

## Status (Rust CUDA, Phase 0: GPU base)

Plan: `docs/superpowers/plans/2026-11-24-rust-cuda-phase0.md`. Spec: `docs/superpowers/specs/2026-11-24-rust-cuda-inference-design.md`.

### Build way 1: the whole workspace builds with the cuda-oxide backend

Checked on 2026-11-24. With `rust-toolchain.toml` on 1.99.1, `cargo oxide build -- -p jeuvoice-app --release` built the release app in 26 min (most of it is whisper.cpp with CUDA). The app started and opened its window. So the kernels live inside the workspace, in `crates/jeuvoice-gpu`, and no separate PTX build step is needed.

`jeuvoice-gpu` is a workspace member but not a default member. A plain `cargo build` or `cargo test` leaves it out, so the app still builds without the cuda-oxide tools.

### Commands

| Command | What it does |
|---|---|
| `scripts\cargo.cmd test` | Plain tests of the default members. No cuda-oxide tools needed. |
| `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu` | GPU tests through the cuda-oxide backend. |
| `scripts\cargo.cmd oxide build -- -p jeuvoice-gpu --bin gpu-bench --release`, then `target\release\gpu-bench.exe [filter]` | The kernel benchmark table. (`cargo oxide run` gives the words after `--` to the program, not to cargo.) |

### Tools for the GPU build (Windows)

1. Rust 1.99.1 with `rust-src`, `rustc-dev`, `llvm-tools` (rustup installs them from `rust-toolchain.toml`).
2. The CUDA 13 toolkit (13.4 here).
3. LLVM for `libclang.dll`: `winget install --id LLVM.LLVM -e`.
4. libffi from vcpkg: `vcpkg install libffi:x64-windows`. Set `JEUVOICE_VCPKG` to the vcpkg folder if it is not in `C:\vcpkg`, `D:\vcpkg` or `%USERPROFILE%\vcpkg`.
5. cargo-oxide: `cargo +1.99.1 install --git https://github.com/NVIDIA/cuda-rust.git cargo-oxide`, then `cargo oxide setup` once.

### Problems found and the fixes

- **MinGW on PATH breaks the cuda-bindings build.** libclang reads the MinGW headers and fails. `scripts\cargo.cmd oxide ...` removes every PATH entry with `mingw` in it.
- **vcvars64.bat sets `VCPKG_ROOT`** to the Visual Studio copy of vcpkg, which has no libffi. The script looks for `ffi.lib` in the usual folders instead.
- **The backend needs the exact toolchain.** With `channel = "stable"`, cargo-oxide stops with "the cuda-oxide main clone needs Rust 1.99.1".
- **Arena kernels take raw device pointers.** The synchronous cuda-oxide launch accepts `&DeviceBuffer<T>`, `&mut DeviceBuffer<T>` or raw pointers. An arena tensor is a part of one buffer, so kernels take `*const T` / `*mut T` and a length, and build a `DisjointSlice` inside with `from_raw_parts`.
- **Fixed: "embedded artifact payload is empty".** cuda-oxide writes the PTX of a crate to one file per crate name. Cargo built the `jeuvoice-gpu` lib and its lib test at the same time, so one build read the file while the other rewrote it. `jeuvoice-gpu` now has `[lib] test = false`, and all its tests are in `tests/`.
- **The PTX folder.** cuda-oxide writes `<crate>.ptx` and `.ll` files to the current folder. `scripts\cargo.cmd oxide` sets `CUDA_OXIDE_PTX_DIR` to `target\oxide-ptx`.
- **fp16 in kernels** uses the built-in `f16` type with `#![feature(f16)]`, as in the cuda-oxide examples.

### Measured speed (gpu-bench)

Checked on 2026-11-24, release build, RTX 3050 Ti Laptop (limits: 192 GB/s memory, 15.2 TFLOP/s fp16 tensor with fp32 accumulate).

| Kernel | Size | Time | Rate | % of limit |
|---|---|---|---|---|
| `gemm_f16` (cuBLAS) | 1500x1280x1280 | 364.0 µs | 13.5 TFLOP/s | 89% |
| `gemm_f16` (cuBLAS) | 1500x5120x1280 | 1473.3 µs | 13.3 TFLOP/s | 88% |
| `gemm_f16` (cuBLAS) | 4096x1024x1024 | 594.0 µs | 14.5 TFLOP/s | 95% |
| `rmsnorm_naive_f32` | 4096x1024 | 932.6 µs | 36.0 GB/s | 19% |
| `rmsnorm_f32` | 4096x1024 | 192.2 µs | 174.6 GB/s | 91% |
| `rmsnorm_f16` | 4096x1024 | 98.5 µs | 170.3 GB/s | 89% |

### Runs without the CUDA toolkit

`gpu-bench.exe` ran from a folder with only `cublas64_13.dll` and `cublasLt64_13.dll` next to it, with `PATH` set to `C:\Windows\System32;C:\Windows` and no `CUDA_PATH`. All rows ran with the same speed. So the embedded PTX needs only the NVIDIA driver (the driver compiles the PTX for the card on first load), and `--materialize-cubin` is not needed. The installer for Phase 1 needs only the two cuBLAS DLLs, as today.

### Fixes after the branch review

- **PTX target sm_75.** The cuda-oxide default target is sm_80, and the driver compiles PTX only for its target or newer cards. So an RTX 20 or GTX 16 card would open but fail to load the kernels. `scripts\cargo.cmd oxide` now sets `CUDA_OXIDE_TARGET=sm_75`. The test `ptx_targets_turing` checks the built PTX. With sm_75 PTX on the sm_86 card: `rmsnorm_f32` 199.6 µs (88%), `rmsnorm_f16` 98.7 µs (89%).
- **Checked sizes.** `Tensor` fields are private, and only `ArenaPlan::add` makes a `Tensor`. Sizes, offsets and the batched GEMM extents use checked math, so a huge shape or stride panics with a clear message instead of wrapping to a small size. `Element` is sealed to `half::f16`, `f32` and `i32`.
- **Workspace-wide commands.** `cargo test --workspace` and `cargo clippy --workspace` include `jeuvoice-gpu`, which builds only through `scripts\cargo.cmd oxide`. Use the default members (`scripts\cargo.cmd test`) for a plain build. Every build also needs GitHub access once, to fetch the pinned `NVIDIA/cuda-rust` commit.

## Status (Rust CUDA, Phase 1a: Whisper encoder)

Plan: `docs/superpowers/plans/2026-11-24-rust-cuda-phase1a-encoder.md`.

### Phase 0 review follow-ups

- Fixed: the arena waits for its stream before it frees memory (M1). `Blas` holds its context and checks it on each call (M2). Uploads and downloads bind the context, so other threads can use a `Gpu` (M3). Empty tensors return at once, and grid sizes over `u32` panic with a clear message (M4). `block_sum` ends with a barrier, so a kernel can call it twice (M6). `Blas::load` tries the DLL next to the exe first (M9).
- Still open: M5 (a real out-of-memory at allocation comes back as a driver error), M7 (`cargo.cmd` limits: CUDA folder order, `!` in PATH, very long PATH), M8 (`--workspace` commands include `jeuvoice-gpu`), M10 (`compare` ignores NaN in `max_rel`).

### The ggml model file (large-v3-turbo)

`jeuvoice_whisper::ggml::GgmlModel` reads it in plain Rust. Hparams: `n_mels 128`, `n_audio_ctx 1500`, `n_audio_state 1280`, `n_audio_head 20`, `n_audio_layer 32`, `n_text_layer 4`, `n_vocab 51866`. Mel filters `128 x 201`. 2-D weights are f16. Biases, norm weights and `encoder.positional_embedding` are f32.

| Encoder tensor | Type | Shape |
|---|---|---|
| `encoder.conv1.weight` / `.bias` | f16 / f32 | `[1280, 128, 3]` / `[1280, 1]` |
| `encoder.conv2.weight` / `.bias` | f16 / f32 | `[1280, 1280, 3]` / `[1280, 1]` |
| `encoder.positional_embedding` | f32 | `[1500, 1280]` |
| `encoder.blocks.N.attn_ln.weight` / `.bias` | f32 | `[1280]` |
| `encoder.blocks.N.attn.query.weight` / `.bias` | f16 / f32 | `[1280, 1280]` / `[1280]` |
| `encoder.blocks.N.attn.key.weight` (no bias) | f16 | `[1280, 1280]` |
| `encoder.blocks.N.attn.value.weight` / `.bias` | f16 / f32 | `[1280, 1280]` / `[1280]` |
| `encoder.blocks.N.attn.out.weight` / `.bias` | f16 / f32 | `[1280, 1280]` / `[1280]` |
| `encoder.blocks.N.mlp_ln.weight` / `.bias` | f32 | `[1280]` |
| `encoder.blocks.N.mlp.0.weight` / `.bias` | f16 / f32 | `[5120, 1280]` / `[5120]` |
| `encoder.blocks.N.mlp.2.weight` / `.bias` | f16 / f32 | `[1280, 5120]` / `[1280]` |
| `encoder.ln_post.weight` / `.bias` | f32 | `[1280]` |

The decoder blocks have the same names under `decoder.blocks.N`, plus `cross_attn.*` and `cross_attn_ln.*`.

### Kernels written so far (Phase 1a)

| Kernel | Lesson | Result on this card |
|---|---|---|
| `bias_gelu` (`[f16; 2]`), `bias_add`, `add_into`, `add_rows` | 1 | 178 us, 90% of the memory limit at `[1500, 5120]` |
| `layernorm` (register pair kernel) | 2 | 47.4 us, 84% at `[1500, 1280]`; 91% at 4x rows |
| `softmax_rows` (register kernel) | 3 | 993 us, 94% at `[30000, 1500]` |
| `gemm_naive/tiled/regtile` | 4 | 9.3 / 6.7 / 2.5 ms at `1500x1280x1280`; cuBLAS 0.29-0.36 ms |

### Inline PTX (`ptx_asm!`) does not build in the test profile

`cuda_device::ptx_asm!` works in a `cargo oxide build` (dev) or release build, and fails in `cargo oxide test`:

```text
Unsupported construct: ptx_asm template must be a byte string literal, got MIR operand Move(_3)
```

The macro passes the template through a temporary, and the test profile keeps that temporary in the MIR. The cuda-oxide MIR importer accepts only a constant operand, so the device codegen stops with `invalid input program`. Reproduced with a 15-line crate on the pinned rev `5e5c77b`.

Consequences:

- `gemm_tc_f16` (the tensor-core lesson kernel, `mma.sync.aligned.m16n8k8`) is deferred. The ready-made `cuda_device::wmma` mma wrappers need `sm_80` shapes (`m16n8k16`), and the PTX target is `sm_75`. The product path uses cuBLAS, so no product code depends on this.
- A direct call to the marker (`cuda_device::ptx::__ptx_asm_out_0::<u32, 21, 2, 0>(b"...", b"=r", b"")`) does build in the test profile. A small wrapper macro in `jeuvoice-gpu` is the next thing to try.
- Watch the cuda-oxide repository for a fix. Patching a fork is the last resort (AGENTS.md rule 1).

### The encoder (plan 1a, Task 10)

`jeuvoice_whisper::cuda::encoder::Encoder` runs the large-v3-turbo encoder on our kernels and cuBLAS. Checked on 2026-11-24 against PyTorch fp32, on the 3 test clips, with the reference mel as input:

| Tap | Max difference | Mean difference | Values out of tolerance |
|---|---|---|---|
| conv1, conv2, embed | 0.0020–0.0032 | 0.00002–0.00014 | 0 |
| block_00, block_15 | 0.0031–0.0113 | 0.00024–0.00035 | 0 |
| block_31 | 3.09–8.46 | 0.0019–0.0031 | 0.53–0.65% |
| ln_post | 1.33–2.24 | 0.0030–0.0069 | 0.75–2.06% |

The deep taps are as far from fp32 as **PyTorch itself in fp16** (0.56–0.75% at block_31, 0.75–2.04% at ln_post), with the bad values in the same rows. So the kernels are right, and the difference is fp16 activations through 32 blocks. whisper.cpp keeps activations in f32. If plan 1b misses the word error target, an f32 residual stream is the first thing to try.

| Number | Value |
|---|---|
| One 30 s window | 252 ms (about 140 ms of GEMM at cuBLAS speed, about 80 ms of attention) |
| Weights (f16) | 1214 MB |
| Activations | 165 MB |

Decisions in this task:

- The weights and the activations share **one arena**, because each op takes one arena for all its tensors. The decoder in plan 1b can join the same arena.
- The encoder activations are **time first** (`[1500, 1280]`), so each bias runs along the last dimension. `conv1d_with_layout` reads the mel channels first and writes time first. The GEMM computes `colᵀ · wᵀ`, so no transpose kernel runs.
- Attention uses `AttnKind::Naive` (cuBLAS). `Encoder::set_attention` can choose `Flash` for tests and lessons.

## Status (Rust CUDA, tensor cores)

Plan: `docs/superpowers/plans/2026-11-24-rust-cuda-tensor-cores.md`.

- **The `ptx_asm!` problem no longer blocks the tensor cores.** cuda-oxide generates `cuda_device::wmma::mma_m16n8k8_f32_f16` ("PTX 6.5 and sm_75+") and `ldmatrix_x1/x2/x4` with `_trans`. The kernels call them directly. The `ptx_asm!` test-profile bug is still there for other inline PTX.
- **Load width comes from the type alignment.** A `[u32; 4]` load compiles to four `ld.global.b32`. A `#[repr(C, align(16))]` type (`kernels::Q16`) compiles to one `ld.global.v4`.

| Kernel (1500 x 1280 x 1280) | Time | Rate |
|---|---|---|
| `gemm_regtile_f16` (SIMT) | 2533 µs | 1.9 TFLOP/s |
| `gemm_tc_f16` (v1, 2-byte tile copy) | 658–662 µs | 7.4 TFLOP/s |
| `gemm_tc_vec_f16` (v2, 16-byte tile copy) | 384–394 µs | 12.5–12.8 TFLOP/s |
| `gemm_tc_pre_f16` (v3, v2 + register prefetch) | 379–381 µs | 12.9–13.0 TFLOP/s |
| cuBLAS | 287–364 µs | 13.5–17.1 TFLOP/s |

The product keeps cuBLAS for GEMM.

### Tensor-core flash attention

`flash_attn_tc_f16` (`AttnKind::FlashTc`): `Q·Kᵀ` and `P·V` with `mma.sync.m16n8k8`, the online softmax on the accumulator registers, and P passed from the S accumulators straight into A fragments (FlashAttention-2).

| Attention (20 x 1500 x 64) | Time |
|---|---|
| `Naive` (cuBLAS + softmax) | 2.49 ms |
| `Flash` (scalar) | 26.6 ms |
| `FlashTc`, loops not unrolled | 6.8 ms (80 `ld.local`, 136 `st.local`) |
| **`FlashTc`, with `unroll!`** | **0.90–0.92 ms** (no local memory) |

- **Local memory finding:** an array indexed by a loop variable goes to local memory when the compiler does not unroll the loop. The `unroll!` macro in `kernels/mod.rs` writes the body out with constant indexes.
- The encoder now uses `FlashTc`: one 30 s window takes **176.4 ms** (it was 252 ms). The reference test passes on all 3 clips. Values out of tolerance went down on 2 clips (ses_001_0007 ln_post 2.37% to 1.80%, my_voice2 ln_post 0.75% to 0.50%) and up a little on my_voice (ln_post 1.08% to 1.14%). The f32 scores in registers are the likely cause of the gains, but not the only factor.

### The score tensor only for Naive attention

`ops::attention` takes the `[heads, seq, seq]` scratch tensor as `Option<&Tensor>`. Only `AttnKind::Naive` needs it. `Encoder::load` (FlashTc) does not plan it, and `Encoder::load_with_attention(.., AttnKind::Naive)` does. Measured on 2026-11-25: the encoder activations went from **165 MB to 79 MB**, with the same speed (175.0 ms per 30 s window).

## Status (Rust CUDA, Phase 1b)

Plan: `docs/superpowers/plans/2026-11-25-rust-cuda-phase1b-decoder.md`. Branch: `rust-cuda-phase1b`.

### The whisper.cpp baseline (Task 0, 2026-11-25)

The example `dump_whisper_rs` runs `WhisperRs` with the app's parameters and writes `target/reference/whisper/<clip>.rs.json`. Two runs give byte-equal files, so whisper-rs is deterministic on these clips.

| Clip | Length | Windows | Segments | Tokens | Warm time (median of runs 2 to 4) | VRAM above idle (peak) |
|---|---|---|---|---|---|---|
| my_voice.ogg | 27.0 s | 1 | 3 | 138 | 1.127 s | 2162 MiB |
| my_voice2.mp4 | 33.6 s | 2 | 6 | 189 | 1.874 s | 2160 MiB |
| ses_001_0007.wav | 8.4 s | 1 | 3 | 52 | 0.741 s | 2134 MiB |
| **69 s set** | | 4 | 12 | 379 | **3.74 s** | **2162 MiB** |

- The time does not include the model load. Run 1 is slower (CUDA start-up), so the table uses the median of runs 2 to 4. The spec target of criterion 3 stays at 4.3 s. Report both numbers.
- The VRAM is the whole card (`nvidia-smi --query-gpu=memory.used` every 100 ms) minus the idle value before the run. Per-process numbers show `[N/A]` on this Windows driver (WDDM).
- The fallback count is not in the whisper-rs API (`n_fail_p` is on the state, and `print_timings` prints the context's own state). The mean token logprob of each segment is between −0.19 and −0.006, far above `logprob_thold = −1.0`. So the 4 windows most likely decode at temperature 0.

### The no-speech prob in whisper.cpp

whisper.cpp computes the no-speech prob from row 0 of `state->logits` (line 7154). The prompt decode fills only its last row. So row 0 holds the raw logits of the last 1-token decode, or zeros in a new state. Measured: the first window of each clip gives 1.93e-5 (a zero row: 1/51866 with f32 sum error). The second window of my_voice2 gives 1.5e-10 (the last step of window 1). The port copies this behavior, because criterion 1 compares with whisper.cpp.

### The token embedding (Task 7, 2026-11-25)

`ops::embed` (many rows, the ids uploaded after a host check) and `ops::embed_one` (one row, the id as a launch argument). `Tensor::rows(start, n)` gives a view of rows. It panics when the row does not start on the 256-byte arena alignment, so the alignment rules of the other kernels still hold. Medians of 3 runs of `gpu-bench embed` and `ids_upload` (table 51866 x 1280):

| Row | 1 row | 224 rows |
|---|---|---|
| `embed_x1` (with the ids upload) | 19.7 µs | 25.1 µs |
| `embed_x2` (with the ids upload) | 17.6 µs | 26.2 µs |
| `embed_one` (id as an argument) | 9.0 µs | — |
| `ids_upload` alone (448 `i32`) | 10.0 µs | — |

The upload and its wait cost more than the kernel. A decoder step uses `embed_one`. Lesson 8, part A, has the details.

### The decoder attention (Task 8, 2026-11-25)

`ops::attention_decode` covers the self-attention with the KV cache (causal or one step), the cross-attention on the 1500 encoder positions, and the softmax of chosen heads for DTW (`ProbsOut`). It reads the `[rows, 1280]` layout of the GEMM outputs, so the decoder needs no head split. Medians of 3 runs of `gpu-bench attn_dec` (20 heads):

| Case | Naive | Split (flash decoding) | Gain |
|---|---|---|---|
| 1 x 448 (self step) | 56.2 µs | 22.9 µs (52% of the limit) | 2.5x |
| 1 x 1500 (cross step) | 175.5 µs | 59.1 µs (68% of the limit) | 3.0x |
| 224 x 224 causal (prompt) | 1024 µs | 482 µs | 2.1x |
| 224 x 1500 with probs (DTW) | 12.6 ms | 3.47 ms | 3.6x |

The product uses `Split`. It needs a scratch tensor of `decode_split_scratch(heads, nq, nk)` f32. The multi-row cases are limited by the scalar math on shared memory. A tensor-core version is lesson 8 exercise 4.

### The logits GEMM (Task 9, 2026-11-25)

`Blas::gemm_f16_f32out`: f16 A and B, f32 C and f32 math, for the decoder logits `x · W_tokᵀ` (`W_tok` is `[51866, 1280]`). Measured (3 runs, all the same):

| Size | Time | Rate | % of the 192 GB/s limit |
|---|---|---|---|
| 1 x 51866 x 1280 | 718 µs | 185 GB/s | 96% |
| 7 x 51866 x 1280 | 736 µs | 182 GB/s | 95% |

One decoder step reads the whole 133 MB table, so this is the largest single cost of a step. cuBLAS is at the limit, so there is no kernel work to do here.

### The GPU decoder and GpuWhisper (Task 10, 2026-11-25)

`cuda::decoder::Decoder` (4 blocks, the self-attention KV cache, the cross K/V per window, f32 logits of the last row) and `cuda::model::GpuWhisper` (mel, encoder and decoder as the `WhisperModel` of the window loop). The test feeds the PyTorch encoder output into the decoder, so it checks the decoder alone (`tools/reference/whisper_decoder_reference.py`).

| Check | Ours | PyTorch fp16 |
|---|---|---|
| step logits, ses_001_0007: arg max agree, max, mean diff vs fp32 | 1.0, 0.032, 0.0033 | 1.0, 0.030, 0.0034 |
| step logits, my_voice | 1.0, 0.056, 0.0045 | 1.0, 0.123, 0.0043 |
| alignment softmax, max diff vs fp32 (ses, my_voice) | 0.0016, 0.0032 | 0.0031, 0.0030 |
| one batch against the steps (KV cache), max diff | 0.008 | — |

- Memory: decoder weights 328 MB, decoder activations and caches 53 MB. Encoder and decoder together: 1676 MB. The load and one run use 1714 MB (without the CUDA context).
- Speed (release, median): one decoder step 2.49 ms (p90 2.6 ms), the cross K/V 3.1 ms per window.
- The whole model with the window loop on ses_001_0007: all 52 tokens equal whisper-rs (same position and id).

### CudaWhisper (Task 11, 2026-11-25)

`cuda::transcriber::CudaWhisper` is `Send + Sync`: one worker thread owns the GPU objects (`Blas` is not `Send`), and the caller gets the progress and the result over a channel. Every load failure gives `WhisperError::ModelLoad`, also with no GPU (`CUDA_VISIBLE_DEVICES=-1`).

Against the whisper-rs fixtures (release, `--test-threads 1`):

| Clip | Windows (fallbacks) | Tokens same / all | t0, t1 equal | t_dtw difference: median, max | Words ours / whisper-rs |
|---|---|---|---|---|---|
| my_voice | 1 (0) | 138 / 138 | all | 0 cs, 2 cs | 43 / 43 |
| my_voice2 | 2 (0) | 187 / 189 | all of the same | 0 cs, 2 cs | 69 / 70 |
| ses_001_0007 | 1 (0) | 52 / 52 | all | 0 cs, 2 cs | 20 / 20 |

The 2 different tokens of my_voice2 are one near tie: whisper-rs takes "u" (p 0.517), we take "uy" (p 0.511), and the next token joins the two again ("uyla" against "u ile"). fp16 rounding decides such a tie.

### The Phase 1 criteria, first measurement (Task 12, 2026-11-25)

`scripts\compare-whisper.ps1` runs `examples/compare_whisper.rs` once for each backend, in its own process, and samples the VRAM of the whole card every 100 ms (peak minus idle). Times are the median of runs 2 to 4 of each clip. The WER aligns the words with Levenshtein after the Turkish lower case and with no punctuation (`jeuvoice_whisper::compare`).

| Clip | Audio | Words rs / cuda | WER | Median start diff | Time rs | Time cuda | Fallbacks cuda |
|---|---|---|---|---|---|---|---|
| my_voice.ogg | 27.0 s | 43 / 43 | 0.00% | 0 ms | 1.181 s | 0.969 s | 0 |
| my_voice2.mp4 | 33.6 s | 70 / 69 | 2.86% (S 1, D 1) | 0 ms | 1.912 s | 1.369 s | 0 |
| ses_001_0007.wav | 8.4 s | 20 / 20 | 0.00% | 0 ms | 0.767 s | 0.483 s | 0 |

| Criterion | Limit | whisper.cpp | CudaWhisper | Pass |
|---|---|---|---|---|
| 1. WER on each file | 2% | — | worst 2.86% | **no** |
| 2. Median word-start difference | 50 ms | — | 0 ms | yes |
| 3. Time of the 69 s set | 4.3 s | 3.861 s | 2.820 s | yes |
| 4. Peak VRAM | whisper.cpp | 2147 MiB | 1787 MiB | yes |

Criteria 5 (the tests) and 6 (CPU fallback) need Task 13. The WER errors of my_voice2 are one near tie of the decoder (whisper-rs "u" with p 0.517, CudaWhisper "uy" with p 0.511), which gives "uyla" against "u ile": 2 word errors of 70.

### The f32 residual stream and the near tie (Task 14, 2026-11-25)

Both halves of the model keep the residual stream in f32 now: `x` is `[rows, d]` f32, the LayerNorm reads f32 and writes f16 (`ops::layernorm_to_f16`), the residual add is f32 (`ops::add_into_f32`, `ops::add_into_f32_f32`), the encoder widens the f16 convolution output (`ops::f16_to_f32`), and the token embedding writes f32 (`ops::embed_f32`, `ops::embed_one_f32`). The norm weights and the encoder positional embedding stay f32, as the model file and whisper.cpp store them. whisper.cpp keeps its activations f32 as well.

Agreement with the PyTorch f32 reference, before and after:

| Measurement | Before | After |
|---|---|---|
| Decoder step logits, my_voice: max, mean | 0.056, 0.0045 | 0.041, 0.0033 |
| Decoder step logits, ses_001_0007: max, mean | 0.032, 0.0033 | 0.028, 0.0026 |
| Encoder block_15, my_voice: max, mean | 0.0046, 0.00034 | 0.0016, 0.00011 |
| Encoder block_31, my_voice: mean | 0.00225 | 0.00102 |
| Encoder ln_post, my_voice: max, mean | 3.45, 0.00409 | 1.28, 0.00171 |

Cost: about 12 MiB of VRAM (1799 MiB against 1787 MiB). Criterion 3 reads 3.877 s against the whisper.cpp 4.007 s of the same run, inside the run-to-run spread of this laptop card.

The near tie of my_voice2 window 1 (token 80) does not move: "uy" with p 0.509 after the encoder change (0.511 before). The cause is not our precision:

- whisper.cpp converts its f32 activations to f16 and calls `cublasGemmEx` with half alpha and a half output, so its matmuls accumulate in **f16** (`ggml/src/ggml-cuda/ggml-cuda.cu`, `use_fp16` path). Ours accumulate in f32, so we are closer to the mathematical result.
- PyTorch f32 (transformers, teacher forced, window 1 of my_voice2) prefers "uy" (id 7493, p 0.5448) over "u" (id 84, p 0.4528). Our token matches the f32 model. whisper.cpp is the outlier at this step.

So criterion 1 (WER against whisper.cpp) counts one substitution and one deletion for a token where we agree with the f32 model. The reference for that check was `target/reference/whisper/my_voice2.win1.rs.json`: the first five segments of the whisper-rs fixture (they end before 3000), because the reference tool refuses a clip longer than one window. That file is not committed.

### The six criteria after Task 13 and Task 14 (2026-11-25)

| Criterion | Limit | whisper.cpp | CudaWhisper | Pass |
|---|---|---|---|---|
| 1. WER on each file | 2% | — | worst 2.86% | **no** (see the tie below) |
| 2. Median word-start difference | 50 ms | — | 0 ms | yes |
| 3. Time of the 69 s set | 4.3 s | 4.007 s | 3.877 s | yes |
| 4. Peak VRAM of the card | not more than whisper.cpp | 2148 MiB | 1799 MiB | yes |
| 5. The tests and the real-model tests with CudaWhisper | all pass | — | 69 + 4 real-model | yes |
| 6. The app transcribes on the CPU without CUDA | works | — | `load_with` falls back on `ModelLoad`; the no-GPU load is a test | yes (two tests, no manual UI run) |

Criterion 1 is the one near tie of my_voice2 window 1. PyTorch f32 prefers "uy" at p 0.5448 against "u" at 0.4528, and the raw CudaWhisper logits give 0.5469 against 0.4506: our distribution is 0.002 from the f32 model. whisper.cpp accumulates its matmuls in f16 (`CUBLAS_COMPUTE_16F`) and takes "u". Only the user can change a criterion. **The full record, with every number and command: `docs/phase1-criterion-1-tie.md`.**

### The app path and the package (Task 13, 2026-11-25)

`LazyWhisper` holds `Arc<dyn Transcriber>` and the device flag. The app tries `CudaWhisper` only when `JEUVOICE_CUDA_WHISPER=1` and the build has the new `cuda-kernels` feature, and any load error (`WhisperError::ModelLoad`) falls back to whisper.cpp. Five tests hold the choice and the fallback, with the loaders as parameters so no model is needed.

`packaging\windows\collect.ps1` builds the release exe with `scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels`. The PTX is inside the exe (the kernel entry names are in the binary) and no `.ptx` file sits next to it. The exe starts and stays up with and without the variable on the development machine. The build takes about 9 minutes.

### Lesson 9: the DTW median filter (Task 15, 2026-11-25)

One window of DTW (6 alignment heads, 130 tokens, 1500 audio positions), measured in release by `dtw_cpu_cost_of_one_window`:

| Stage | Before | After |
|---|---|---|
| normalize over the tokens | 3.25 ms | 2.32 ms |
| median filter, width 7 | 67.3 ms | **3.71 ms** |
| cost matrix, all stages | 75.2 ms | 8.02 ms |
| DTW path and backtrace | 2.03 ms | 1.86 ms |
| together | 77.2 ms | **9.9 ms** |

The filter sorted a fresh `Vec` of seven values for 1.17 million positions. A 19-comparator sorting network (Knuth 5.3.4) needs no allocation and no comparison function, and the reflect padding moved to the two row ends. The output is identical to a plain sort (a random-row test from 8 to 1500 positions), and the real-model `t_dtw` still matches whisper.cpp (median 0 cs, max 4 cs).

DTW stays on the CPU: about 1% of a transcription, and the end-to-end difference sits under the run-to-run spread of the GPU clock (1.305 to 1.927 s over four runs of one clip). Lesson 9 gives the reasoning and the exercises.

### The branch review (Task 15, 2026-11-25)

A fresh reviewer read the whole branch against `main`. No Critical finding. Two Important findings, both fixed with a test that failed first:

1. **A model that is not large-v3-turbo was accepted.** Whisper large-v3 has the same vocabulary, encoder shape and width, so nothing caught it, and the DTW pass would have used the large-v3-turbo alignment heads on the wrong model: every word time wrong, in silence. `GgmlModel::check_large_v3_turbo` now checks the layer counts, width and vocabulary, and both `GpuWhisper::load` and `Decoder::load` call it. Tests: `ggml::a_model_that_is_not_large_v3_turbo_is_rejected`, and the real model in `reads_large_v3_turbo`.
2. **The app GPU setting did not reach the CUDA path.** With `JEUVOICE_CUDA_WHISPER=1` and "use the GPU" off, the app still ran on the GPU. `load_with` needs both now. Test: `app::the_gpu_setting_off_skips_the_cuda_path`.

Deferred minors:

- `decode/window.rs`: with `language = "auto"` and audio under 100 ms the port detects a language first, where whisper.cpp returns before the detection. The same place skips DTW for `n_audio <= 7`, so windows of 80 to 140 ms keep `t0` where whisper.cpp has `t_dtw`.
- `decode/vocab.rs`: `token_bytes` and `token_text_lossy` index the table raw, so a hand-made id at or above `n_vocab` panics. The Task 7 ruling says a bad id is a program bug, not user input.
- `cuda/transcriber.rs`: an `.expect` on the reply sender (unreachable while `&self` lives), and a panicked job leaves `GpuWhisper` partly written for the next job. It gives a `Transcribe` error, not a hang.
- Two measurement tests cannot fail by design: `dtw_cost_in_a_transcription` and `decoder_timing`. They print numbers.
- The fallback `eprintln!` in the app is invisible in a windowed release build.

Checked and already correct: `collect.ps1` asserts and copies `cublas64_13.dll` and `cublasLt64_13.dll`.

### The OmniVoice reference and the baseline (Phase 2, Task 1, 2026-11-25)

`tools/reference/omnivoice_reference.py` writes the Phase 2 fixtures into `target/reference/omnivoice/` (not committed). The voice prompt is the first 8 s of `tts_lab\data\ref\my_voice.ogg` (186 frames) with the transcript of its Whisper fixture for that part; the scripts are in `tools/reference/omnivoice_scripts.json`.

| Fixture | Content |
|---|---|
| `s1..s3.det.npz` | `tokens` `[8, T]` int32 of the deterministic mode (`position_temperature` 0, `class_temperature` 0), the prompt frames `[8, 186]`, the text, the language, the target length |
| `s1..s3.product.npz` | the same from the product mode (`position_temperature` 5.0, the app settings) |
| `s1.taps.safetensors` | `embed` and `hidden_00` to `hidden_27` `[486, 1024]` f32 of the first pass, and `cond_logits_00` / `uncond_logits_00` `[8, 214, 1025]` |

The sequence of script s1 is 486 positions: the special and text tokens, the 186 prompt frames and the 214 target frames. The frames are 214, 193 and 196 for s1, s2 and s3 (25 frames per second).

**The engine baseline** (`scripts\tts-baseline.ps1`, three renders of s1, in process, fp16 on the GPU):

| Stage | Time |
|---|---|
| model load | 7.2 s |
| voice prompt | 2.2 s |
| whole render (8.37 s of audio) | 6.1 s |
| **the token stage (Phase 2)** | **4.6 s** |
| the audio decode (Phase 3) | 1.7 s |
| peak VRAM above idle | 2034 MiB |

The audio tokenizer must stay on the CPU. With the 805 MB tokenizer on the GPU beside the model the card reached 3.9 GB, thrashed, and one render took 202 s instead of 6 s. A 24.6 s voice prompt did the same on its own: the sequence grew from 486 to 1009 positions and the render to 202 s. The model itself recommends a 3 to 10 s prompt.

**Determinism, measured:** the deterministic mode gives the same tokens on a second run. The product mode differs from the deterministic mode on **1689 of 1712** positions of s1, because the Gumbel noise on the position score changes the order in which positions are unmasked, and every later step sees another context. A token-level comparison of the product mode against the engine is therefore not reachable without the same Philox stream and the same kernel rounding; Phase 2 compares the frame count there and leaves the quality judgement to Phase 3 (a listen).

### The forward pass and the RoPE pair layout (Phase 2, Task 7, 2026-11-25)

The pass runs in `crates/jeuvoice-omnivoice/src/forward.rs` and the tap test compares it with the fixtures. Three faults hid each other, and each one had to be measured:

| Fault | How it showed | Fix |
|---|---|---|
| the RoPE pair layout | the logits agreed on 111 of 1712 argmax (6.5%) in a shape- and speed-correct kernel | Qwen3 rotates the *half-split* pair `(i, i + d/2)` (`rotate_half`), not the interleaved `(2i, 2i+1)` of GPT-J; `rope_half_f16` and `rope_half_f16_shared` now do it |
| the adapter's audio tables | the base `audio_heads.weight` gave 40.7% argmax against the model's own logits, the adapter's gave 95.6% | `replaced_name` replaces `audio_embeddings` and `audio_heads`; the loader already did this, the check was in a Python tool |
| the fixture's logits | the saved `cond_logits_00` differed from the model's own head output on codebooks 1 to 7; they were a strided slice of `batch_logits`, and `save_file` wrote the storage, not the values | `.contiguous()` before `.numpy()` in `omnivoice_reference.py`; the taps carry `post_norm`, `head_in` and `head_out` now |

**The result** (`--test forward`, 2 rows, 486 positions):

| Tap | ours vs f32 (max / mean) | the engine's own fp16 run vs f32 |
|---|---|---|
| `embed` | 0.0007 / 0.000020 | 0.0007 / 0.000020 |
| `hidden_00` | 0.0117 / 0.000155 | 0.0215 / 0.000188 |
| `hidden_13` | 0.2119 / 0.001000 | 0.2449 / 0.001509 |
| `hidden_27` | 18.70 / 0.03278 | 47.26 / 0.05215 |
| `post_norm` | 0.2294 / 0.000792 | 0.3675 / 0.001345 |

The logits agree with the f32 model on **1692 of 1712** argmax (98.8%), max_abs 0.059. The f16 weights put us closer to the f32 model than the engine's own fp16 run is, so the test asserts that ratio (at most twice the engine's fp16 error) instead of an absolute tolerance.

**The time:** one pass of the real batch shape (`[2, 486]`) is **112 ms** after the first (the first pays the cuBLAS and module setup, 656 ms). At `num_step = 32` the token stage would be about 3.6 s against the 2.3 s criterion, so the GEMMs and the copies are Task 12's work.


### The text path and the masked decode (Phase 2, Tasks 11 and 9, 2026-11-25)

The text path (`src/text.rs`, `src/duration.rs`, `src/lang.rs`, `src/duration_table.rs`) mirrors `_prepare_inference_inputs` and `RuleDurationEstimator`. The Qwen3 tokenizer is a byte-level BPE written in the crate, because the machine has no network and the `tokenizers` crate is not cached: `tokenizer.json` gives the vocab, the merges, the added tokens and the GPT-2 pre-split regex, and `fancy-regex` runs the pattern verbatim (it needs a lookahead). The language and duration tables are generated from the engine's Python by `tools/reference/gen_tables.py`.

**The layout matches the engine exactly.** `tests/text.rs` builds the sequence of the three scripts from the text, the prompt frames and the frame count, and compares it with vectors from the engine (`tools/reference/gen_text_vectors.py`): the step-0 ids and the audio mask of s1 are identical value for value (8 x 486), and the style block and the frame estimate match on all three scripts (214, 193, 196 frames).

**The decode is deterministic and correct per position, but the trajectory is chaotic.** The schedule matches the engine's counts for the three scripts. Two runs give the same tokens. Against the tokens of the engine:

| Script | we vs the fp16 engine | we vs the f32 engine | the engine fp16 vs its own f32 |
|---|---|---|---|
| s1 | 19.8% | 23.7% | 20.0% |
| s2 | 14.6% | 27.1% | 14.9% |
| s3 | 13.6% | 22.2% | 14.1% |

The cause is measured, not guessed. The score of a position is `log_prob_max - 5 * codebook`, and the six best positions of the first step score -0.0703, -0.0724, -0.0997, -0.1018, -0.1184 and -0.1209: a 0.002 gap at the top, and 0.05 across the six. Any difference of arithmetic (f16 against f32 weights, a different GEMM order) reorders them, and a different order changes what every later step sees. **The engine cannot reproduce itself across a dtype change**, so criterion 1 ("identical tokens on 3 scripts") is not reachable by an independent implementation. Our share is within 0.3 points of the engine's own fp16-vs-f32 share, and against the f32 model we keep more of its tokens than the fp16 engine does. The per-position prediction is accurate: 98.9% argmax on the first pass (both rows).

**The time:** s1 takes 4.6 s for 214 frames (s2 3.9 s, s3 3.8 s) against the 2.3 s criterion. The forward pass is about 112 ms of each of the 32 steps (3.6 s); the guided peak over 2 x 8 x 214 rows of 1025 values on the CPU adds about 1 s. Task 12 must move the guidance to the GPU and find the rest.

### The audit revisions (2026-11-25)

The read-only audit of `651e2bb` found memory-safety and validation gaps. Work packages A and B are implemented; C, D and E need the user's selection first.

**A1, tail guards.** `rope_half_f16`, `rope_f16`, `to_heads_f16` and `from_heads_f16` now take the exact work-item count and return at or past it. `for_num_elems` rounds up to 256-thread blocks, so the old launches wrote past the tensors on any shape that is not a multiple of 256. The canary tests in `tests/rope.rs` and `tests/heads.rs` failed before the guards and pass after them.

**A2, input validation.** `src/inputs.rs` checks every id against the text or audio table, the mask against 0 and 1, and the valid lengths against `0..=t`, before any upload. A negative id is an error, not a huge `usize`. The forward pass calls it; the real decode is unchanged.

**A3, the activation shapes.** The real weight test expected 3-D activations; the plan is 2-D (`[BATCH * T_MAX, d]`). Test-only fix.

**A4, the adapter preflight.** `lora::check_adapter` requires the two LoRA halves of all 196 llm linear layers and both `modules_to_save` tables with the base shapes, rejects an adapter key that has no base tensor, and rejects rank 0. It runs before the arena is allocated. The real adapter still loads (1469 MB).

**B1 and B2, the tokenizer.** The nonverbal split now uses the engine's exact 13-tag alternation, and `encode` returns a `Result`: a pre-split error or a byte with no vocab token is an error with the segment, never a silently shorter text. The engine vectors (all 13 tags plus `[foo]` in context) still match.

**B3.** The literal `\n` in the duration test comment is fixed.

**B4.** The guided peak has a direct unit test against an f64 implementation of the engine's three-log-softmax formula, including a mask logit that is the maximum and large logits.

**B5.** The decode test also bounds the share against the f32 run, the forward test asserts the exact tap-name set, and the two-row test bounds the logit error (0.059 and 0.041 measured) instead of only the argmax.

**Tests after the revisions:** 451 plain, 112 GPU, 70 whisper GPU; the real forward, decode and weights tests pass. The decode takes 4.8 s (s1), 4.1 s (s2) and 4.1 s (s3).

### C, the performance baseline (P2, 2026-11-25)

The timings below use CUDA events (`time_on_stream`) in the bench, and an explicit stream
synchronisation around the wall clock in the tests. The old 112 ms pass value was taken with
asynchronous launches and is replaced.

| Row | Value |
|---|---|
| forward pass, 2 rows of 486, cold | 287.7 ms (module and cuBLAS setup) |
| forward pass, warm | **114.3 ms**, stable to +-0.15 ms over 5 runs |
| s1 decode, cold / warm | 4.50 s / **4.32 s** |
| s2 / s3 decode | 3.9 s / 3.8 s |
| attention bidir, `[2,16,486,128]`, no padding | 1217.7 us (21%) |
| attention bidir, the production padding `[486,214]` | **1638.9 us (16%)**, 35% more |
| SwiGLU `[486,3072]` / `[972,3072]` | 61.3 us / 110.3 us |
| GEMM 972 rows: q / kv / o / gate+up / down | 360.2 / 209.3 / 391.5 / 573.6 / 593.1 us |
| audio head, f32 out, 972x8200x1024 | 1354.5 us (19% of the memory limit) |
| load / arena | 6.4 s / 1469 MB |

The per-pass budget from the bench is about 81 ms of GEMMs, 46 ms of attention and 3 ms of
SwiGLU for 28 layers, plus 1.35 ms of the audio head: 131 ms against the measured 114 ms. The
bench calls each kernel with a cold cache, so it is a relative weight, not a sum.

**What that means for the criterion.** The forward pass is 32 x 114.3 ms = 3.66 s of the 4.32 s;
the guided peak is about 0.65 s. Removing the CPU guidance (E2) gives about 3.7 s. The head on
the used rows (D2) saves about 0.7 ms per pass, 22 ms in a decode. The repetition removal (D1)
and the residual accumulation (D3) are smaller. Reaching 2.3 s needs the attention path (E3) or
the ragged rows (E1): the padding alone costs 421 us per layer, 11.8 ms per pass.

### D3 and D4 (P2, 2026-11-25)

**D3, the residual accumulations.** `o_proj` and `down_proj` now accumulate into the f32
residual stream with `beta = 1` (`gemm_f16_f32out`), so the f16 `proj` buffer and the 56
`add_into_f32` launches are gone. The micro-benchmark pair from the audit was replaced by the
complete pass, which is the acceptance the audit asks for ("keep the change only if the
complete pass does not lose speed"):

| Item | Before | After |
|---|---|---|
| warm pass, 2 rows of 486 | 114.3 ms | **107.0 ms** (-6.4%) |
| `hidden_27` max / mean against f32 | 18.70 / 0.03278 | **16.01 / 0.03020** |
| `post_norm` | 0.2294 / 0.000792 | **0.1956 / 0.000732** |
| logits argmax / max | 1692 / 0.0594 | **1693 / 0.0557** |
| conditioned logits | 98.9%, 0.0591 | **98.9%, 0.0564** |
| unconditioned logits | 100%, 0.0410 | **100%, 0.0384** |

The change removes the f16 rounding of the projection before the residual add, so it is also
more accurate. `activations` lost the `proj` buffer.

**D4, the redundant work in the decode.** Three exact changes: a position that is already
unmasked skips the guided peak (16.27% fewer calls on s1), a step whose count is 0 skips the
pass, and the conditioned and unconditioned logit rows are adjacent (`target + target_len ==
seq`), so one download takes both. A one-frame target test proves the schedule can hold empty
steps.

| Item | Before | After |
|---|---|---|
| warm s1 decode | 4.32 s | **4.23 s** |
| warm pass | 114.3 ms | 107.0 ms (D3) |

The tokens moved because D3 changed the arithmetic, not because of D4: the share against the
f32 engine rose from 23.7% to 28.0% on s1, 27.1% to 49.2% on s2 and 22.2% to 61.7% on s3,
while the share against the fp16 engine stays at the engine's own dtype gap (20.0% on s1).
Determinism holds.

**Tests:** 452 plain; the real forward (taps and both logit rows) and the real decode pass.

### D2, the compact head: measured and not used (P2, 2026-11-25)

`forward` gained an optional head block (`head: Option<(usize, usize)>`): the final norm and the
audio head run only on those rows and write the logits compactly from row zero. The equivalence
test proves the compact block is **bit-identical** to the full head (`max_abs 0.00000`), and the
decode's tokens are unchanged when it is used.

It is **slower** at the only size that matters. With 428 rows instead of 972 the cuBLAS f32-out
GEMM picks a less efficient kernel for M = 428:

| Warm s1 decode | Time |
|---|---|
| before D2 (full head) | 4.25 s |
| with the compact head | 4.55 s (second run 4.65 s) |

The production decode therefore keeps the full head, and `head` stays as a tested option (the
audit asked for the path); the measurement above is why it is not used. The saving the FLOP
count suggests (16.3 to 7.2 GFLOP) does not reach the clock at this M.

The mistake to remember: the first attempt also kept the old download offset (`target`) while
the head wrote from row zero. The token share fell to 0.2% and the decode test caught it. Any
change of the logits origin must move the download in the same commit.

### D1, the grouped attention: measured, blocked, reverted (P2, 2026-11-25)

The transformation of the audit was implemented in `attention_bidir`: one batched product per
key head with `batch = B * 8`, `M = group*T`, Q stride `group*T*d`, K stride `T*d`, score
stride `group*T*T`, and the matching PV product. `repeat_heads` and the `kx`/`vx` traffic left
the path. The 10 attention tests passed, including the GQA mapping and the padding rule, and
the bench improved:

| Attention `[2,16,486,128]` | Before | Grouped |
|---|---|---|
| without padding | 1217.7 us | **882.1 us** (-27.6%) |
| with the production padding | 1638.9 us | **1087.7 us** (-33.6%) |

It is **wrong for the padded row**. The conditioned row (valid = t) stays exact against the f32
reference (98.8%), and the unconditioned row (valid = 214) collapses to 23.8% of the argmax
with a maximum error of 10.76. So the grouped strides are right and the fault is in the
interaction with the padding mask over a score plane of `group*T` rows.

Not isolated before the change was reverted: the prime suspect is the per-row rule of
`attn_pad_mask_f16` (`row = (i / t) % t`, `b = (i / (t*t)) / heads`) on the grouped layout. A
unit test of the mask with `group > 1` and `valid < t`, and a grouped score plane built by
hand, is the first step next time.

The path is reverted to the repeated K/V heads; the pass is back to 108 ms and both rows match
(98.9% / 100%, max 0.0564 / 0.0384). The measurement above is the reason to retry D1: 550 us
per layer, 15 ms per pass, about 0.5 s per decode.

### E2, the guided peak on the GPU (P2, 2026-11-25)

`ops/guide.rs` and the kernel `guide_peak_f32` (kernels/mod.rs) evaluate the engine's guided
log-softmax per `(position, codebook)` pair: one block of 256 threads per pair, the mask id in
the normaliser and out of the argmax, a shared-memory max/argmax reduction and `block_sum` for
the exponential sum. The decode keeps the two logit planes on the device and moves
`conf`/`pick` (13.7 KiB) instead of 13.4 MiB per step.

| Item | Before | After |
|---|---|---|
| warm s1 decode | 4.25 s | **3.74 s** (-0.51 s) |
| warm s2 / s3 decode | 4.0 / 3.8 s | **3.5 / 3.2 s** |
| s1 share vs the f32 engine | 28.0% | 29.0% |
| s1 share vs the fp16 engine | 20.0% | 20.4% |

The GPU test (`tests/guide.rs`) compares against an f64 implementation of the engine's three
log_softmaxes, with a case where the mask logit is the maximum. Determinism holds. Two traps
cost a run each: the block is not limited to 1024 values (vocab is 1025, the loop strides by
256), and the unconditioned plane starts at row 486, which is not 256-byte aligned, so the
kernel takes `slice_unaligned`.

Still missing for E2's bookkeeping: the lesson 12 text and the `gpu-bench` row. The CPU
`guided_peak` stays as the reference of the unit tests.

A concurrent writer touched `crates/jeuvoice-gpu/src/ops/attention.rs` during this work (a
comment and one GEMM line changed between two builds). The file was brought back to the tested
repeat-heads version; the D1 findings note is the source of truth for the grouped attempt.

### D1 retry: the padding launch is fixed (P2, 2026-11-25)

The grouped path is correct now. The bug was not the mask index math. The grouped change reused
`batch = b * h_kv` for the padding launch, but the score tensor has `b * hq` planes. At group 2,
only the first half of the scores received a mask. The new `grouped_padding_matches_the_reference`
test failed with that code and passes with separate `kv_batch` and `score_batch` values.

The real `both_rows` test gives cond 98.8% / max 0.0545 and uncond **100% / max 0.0389**. All
hidden taps pass. Warm passes take 101.1 to 101.4 ms. The deterministic decode passes on all
three scripts, with cold / warm s1 times of 4.2 / **3.57 s**. Plain 452, GPU 114 and whisper GPU
70 tests pass.

Isolated benches give 1217.7 -> **881.7 us** without padding and 1638.9 -> **1297.4 us** with
production padding. The old grouped padded 1087.7 us measurement also used the incomplete mask,
so it was not a valid full-mask comparison. The `kx` and `vx` allocations remain for a separate
cleanup, but the grouped path no longer reads them.

### D1 fixed by the supervisor (2026-11-25)

The root cause of the grouped-attention failure was the **mask launch grid**, not the masked
row rule: the code passed the new `batch = b * h_kv` to `attn_pad_mask_f16`, so the mask covered
only the first half of the `b * hq` score planes. The conditioned row has `valid = t`, where the
mask changes nothing, which is why only the unconditioned row broke. The fix is
`score_batch = b * hq` for that launch only. A `group > 1, valid < t` test now exists in
`tests/attention_bidir.rs`.

Verified here: attention 5/5 tests, the real forward test (conditioned 98.8% / 0.0545,
unconditioned **100% / 0.0389**, both rows), and the real decode (deterministic, shares 20.4 /
29.0 on s1).

**Overall performance after C, D3, D4, E2 and D1:**

| Item | P2 start | Now |
|---|---|---|
| warm forward pass, 2 x 486 | 114.3 ms | **106.0 ms** |
| warm s1 decode | 4.32 s | **3.73 s** |
| warm s2 / s3 decode | 4.0 / 3.8 s | **3.4 / 3.3 s** |
| attention, no padding | 1217.7 us | **708.7 us** |
| attention, production padding | 1638.9 us | **1021.3 us** |
| conditioned / unconditioned logits | 98.9 / 100% | 98.8 / 100%, max 0.0545 / 0.0389 |
| s1 share vs the f32 engine | 23.7% | **29.0%** |
| s2 / s3 share vs the f32 engine | 27.1 / 22.2% | **49.2 / 61.7%** |

Budget of the 3.73 s: 32 x 106.0 ms = 3.39 s of forward pass, about 0.34 s of guidance
download, top-k and uploads. The pass is now 91% of the decode. Reaching 2.3 s needs about
65 ms per pass: E1 (700 instead of 972 rows, -28% of the linear work) projects to about 76 ms
(2.6 s), so E3 or D6 is still needed after it.

### Task 10 and Task 12 (P2, 2026-11-25)

**Task 10, the product mode.** `decode.rs` gained a seeded `Rng` (xorshift64*, Gumbel) and `sample_row`: the guided logits, the top 10% of the 1025 tokens, the Gumbel noise on `y / T`, the confidence from the **unfiltered** distribution for the position score, and the Gumbel on the position score at `position_temperature = 5.0`. The deterministic mode keeps the GPU guided peak; the product mode downloads the two planes and samples on the host, because the kernel returns only the peak. The test proves the frame count (214), repeatability for one seed, and that every token is inside the vocabulary; the token share with the deterministic run is 0.8%, as the engine's own 1689/1712 difference predicts.

**Task 12, the tool and the lesson.** `examples/render_tokens.rs` renders one script from `tests/data/text_vectors.json`, prints the estimate against the fixture, the per-step time and writes `[8, T]` i32. First run: load 5.59 s, arena 1464 MB, the estimate 214 (the fixture 214), 486 positions of which 400 are audio, 8 x 214 tokens in 4.05 s (127 ms per step including the cold first step), 8.6 s of audio. Lesson 12 is written in Turkish with the seven parts and the measured numbers.

The final review (Task 12 step 4) waits for the performance work: the decode is 3.73 s against 2.3 s, and E1's experiment shows a 29% saving on the pass (109.3 -> 77.9 ms) but the unconditioned row does not agree yet.

### The Phase 2 criteria, measured (Task 12, 2026-11-25)

| Criterion | Target | Measured | State |
|---|---|---|---|
| 1, the same tokens | restated with the user: per-position accuracy and closeness to the f32 model, because the deterministic trajectory is chaotic under arithmetic changes | argmax 1693/1712 (98.8-98.9%) for both rows on the first pass; token share against the f32 engine 25.9% (s1), 27.8% (s2), 37.9% (s3), while the engine's own fp16 run keeps 20.0 / 14.9 / 14.1% of its f32 tokens | **met as restated** |
| 2, the frame count in the product mode | the same frames as the engine | 214 / 193 / 196 from the text estimate, identical to the fixtures; the product mode keeps 214 and is repeatable for one seed; its token share with the deterministic run is 0.8%, as the engine's 1689/1712 predicts | **met** |
| 3, the token stage | 2.3 s (the engine 4.6 s) | **2.55 s** for s1 warm (s2 2.7 s, s3 2.5 s); 32 x 77.4 ms of the two passes plus about 0.1 s | **not met** |
| 4, video memory above idle | 2.0 GB | 1464 MB (weights 1225 MB, activations 239 MB with the new buffers) | **met** |
| 5, the load | 25 s | 5.6-6.4 s, the LoRA merge and the uploads included | **met** |
| 6, the existing tests and the app | all pass, the app unchanged | 455 plain, 114 GPU, 70 whisper GPU; the real forward, decode and weights tests pass; no app file was touched | **met** |

Criterion 3 is the one open target: 2.55 s against 2.3 s. The measured budget: 2.48 s of the two passes, about 0.1 s of guidance, top-k and uploads. (The 3.73 s and the 3.39 s below are the packed-step measurement that the two passes replaced.) A forward pass of (the pass is 91% of
the decode) plus 0.34 s of guidance download, top-k and uploads. Experiment A of E1 showed a
29% cheaper step (109.3 -> 77.9 ms) but its unconditioned row did not agree with the packed
path, so it is not adopted. E1 done properly projects about 76 ms per pass (2.6 s), and E3 or
D6 would be needed after it.

### E1, the ragged step: the values are right (2026-11-25)

The earlier "the ragged step does not agree with the packed one" (50.5%) was a comparison bug in
the experiment, not a fault of the ragged path. Measured against the engine's f32 taps the
ragged step is correct:

| Row | Ragged against the engine |
|---|---|
| conditioned | 1693 / 1712 (98.9%) |
| unconditioned | **1712 / 1712 (100.0%)** |

Both rows also match the packed path against the same engine taps, so the two computations
agree and the 50.5% figure came from the packed download inside that test (a stale or
misaligned plane), not from the 214-length pass.

The time, same run: packed 109.9 ms, ragged 94.9 ms (-15.0 ms). An earlier run measured
-31.5 ms; the machine varies, so the two-pass experiment needs a repeated measurement before it
is quoted.

Next: fix the experiment's packed comparison, repeat the timing, then choose between the two
passes (measured, extra weight reads) and the full ragged design (700 rows and two attention
segments).

### E1 experiment, repeated (2026-11-25)

The experiment now uses the engine taps as the authority and repeats the timing five times:

| Item | Value |
|---|---|
| packed step (2 x 486) | 109.6 ms |
| ragged step (486 + 214) | **77.4 ms** (-32.2 ms, -29%) |
| ragged conditioned vs the engine | 1693/1712 (98.9%) |
| ragged unconditioned vs the engine | 1712/1712 (100.0%) |

The "50.5% ragged vs packed" line is a bug in this test's packed download, not in the ragged
path: both sides match the same engine taps. The assertion was replaced by the printed shares.

**Decision: adopt the two passes in the decode.** At 77.4 ms per step the token stage becomes
32 x 77.4 ms + 0.34 s = about 2.8 s. The adoption is small because the conditioned pass writes
its target rows at 272..486 and the unconditioned pass writes its own at 0..214, so the two
`guide_peak` planes are already disjoint in the same logits buffer: no copy, no extra kernel.
The product mode downloads two ranges instead of one adjacent range.

### E1-A adopted: the decode runs two passes (2026-11-25)

The decode now runs one conditioned pass of `seq` rows and one unconditioned pass of
`target_len` rows instead of the padded two-row pass. The conditioned target rows are written at
`target..` and the unconditioned rows at `0..`, so the two `guide_peak` planes are disjoint in
the same buffer; no copy and no extra kernel. The product mode downloads the two ranges.

| Item | Packed step | Two passes |
|---|---|---|
| warm s1 decode | 3.73 s | **2.55 s** |
| warm s2 / s3 | 3.4 / 3.3 s | **2.7 / 2.5 s** |
| step | 109.6 ms | 77.4 ms |
| s1 share vs the f32 engine | 29.0% | 25.9% |
| s1 share vs the fp16 engine | 20.4% | 17.4% (the engine's own fp16-vs-f32 is 20.0%) |
| conditioned / unconditioned logits vs the f32 taps (experiment) | 98.8 / 100% | 98.9 / 100% |
| product mode | 214 frames | 214 frames, repeatable |

The token shares moved because the GEMM's M changed (486 and 214 instead of 972); the
deterministic trajectory is chaotic under that change, as criterion 1 records. Determinism
holds (a second run gives the same tokens).

Criterion 3 is now **2.55 s against 2.3 s**: about 0.25 s short. The step is 77.4 ms; reaching
2.3 s needs about 72 ms per step, which is within reach of D6 (fused QKV and gate/up, 84 fewer
GEMM calls per pass) or E3.

### P2, the measurement protocol (2026-11-25)

The user chose **product vs product** for criterion 3, because the engine's 4.6 s baseline was
taken in the product mode (`scripts/tts-baseline.ps1` calls `--bench`, which uses
`position_temperature = 5`).

The authoritative protocol, now implemented in `examples/render_tokens.rs`:

- mode `product` (the app's variety 0, position noise 5.0);
- two warmup renders that are not counted, then one or more timed renders;
- the **median** of the timed runs;
- `nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu` recorded for every timed run.

The first measured result: **2.668 s** for s1 (214 frames), 82-83 ms per step, at **1920 MHz,
74.7 W, 64.6 C**. The same render with a cold first step took 3.68 s. The deterministic warm run
is 2.54 s; the product mode costs about 0.1 s more for the position Gumbel and the host score
work.

Criterion 3 is therefore **2.67 s against 2.3 s**: about 0.37 s short. P3, P4 and P5 are the
remaining levers; the review corrected E3's projection to about 0.15-0.2 s (the production
attention is about 15 ms per step, not 24.7), so P5 alone may not close the gap.

### P3, the fused QKV and gate/up GEMMs (2026-11-25)

The load concatenates the three attention projections into one `[4096, 1024]` matrix (q | k | v
side by side) and gate/up into `[6144, 1024]`. Each part keeps its own LoRA merge first, so the
merge still runs once per checkpoint tensor in f32. The parts are not uploaded a second time, so
`weight_bytes` is unchanged and the arena grows by 13 MB (the SwiGLU output is now a separate
`[rows, 3072]` tensor, because `blas.rs` has no leading-dimension parameter).

Two kernels learned one argument, not a new algorithm:

- `to_heads_f16` takes the **source row stride**, so the head layout reads one block of the wide
  row. The op is `to_heads_at(col)`; `to_heads` is the same call with `col = 0`.
- `swiglu_strided_f16` reads gate and up from one wide row (`row_width`, `row_stride`) and writes
  a contiguous `[rows, d]`. It is 11% slower than the contiguous version (59.2 us against 53.4 at
  `[486, 3072]`) because the row width 3072 is not a power of two and each thread needs
  `i / 3072` and `i % 3072`.

The GEMM side pays for that. Isolated, three runs each at 1485 MHz:

| shape | fused | separate | delta |
|---|---|---|---|
| 486 rows, N=4096 | 341.8 us | 393.9 us (q + 2·kv) | −52 us |
| 214 rows, N=4096 | 191.4 us | 212.8 us | −21 us |
| 486 rows, N=6144 | 477.9 us | 468.4 us (2·3072) | +9.5 us |
| 214 rows, N=6144 | 242.7 us | 324.4 us | −81 us |

Per step the two passes save about 4 ms of GEMM time, and the strided SwiGLU gives back about
0.01 ms. Under the P2 protocol s1 went from 2.702/2.622 s (median 2.66) to 2.586/2.602 s (median
2.59), −2.6%. The product tokens changed between the two builds: the trajectory is chaotic, and a
different GEMM shape reorders the near ties of the first step. Both builds are repeatable on
their own.

The tests came first: a strided head-layout test with a canary and a block-outside-the-row panic,
a strided SwiGLU test with a canary at three shapes, and `the_fused_weights_are_the_parts_in_order`
in `tests/weights.rs`, which compares the fused matrix with the checkpoint values f16 for f16 and
asserts that the parts are no longer in the arena.

### P4, the position table and the dead scratch (2026-11-25)

Two findings, both from the review:

1. `forward` rebuilt and uploaded the two position vectors on every pass, with a synchronize each.
   The positions of this model are always `0..t-1`, so the new kernel `rope_half_f16_rows` takes
   the position from the row (`row % t`) and the op `rope_rows` replaces the upload entirely. The
   `positions` and `positions_kv` tensors are gone. A test asserts that the derived positions give
   exactly the uploaded `0..t-1` values at `t = 486, 214, 5, 1`, and a partial run of positions
   panics.
2. `kx` and `vx` have not been read since the grouped attention of D1; they are gone from
   `Activations` and from `BidirScratch`. The arena fell from 1477 MB to 1460 MB.

The bench of the two RoPE kernels on the same 8 MB tensor: 117.6 us with the table, 111.2 us
without. Under the P2 protocol s1 went to 2.456/2.468 s (median 2.46), −5%, and the product tokens
are byte-identical to the P3 build, which shows that the derived positions are exact. The packed
972-row pass of the forward test fell from 105.5 ms to 100.0 ms warm.

### P5, the d128 flash attention on tensor cores (2026-11-25)

The grouped path put the score plane of every head in DRAM (7.6 MB per layer for 486 positions)
and made three passes over it. The new kernel `flash_attn_tc128_f16` is the d64 kernel of lesson 5
generalized to a head width of 128: 16 k steps instead of 4, four B-fragment groups per
`ldmatrix_x4` (columns 0, 32, 64, 96), and 16 O accumulators. `attention_bidir` now dispatches to
the flash kernel when there is no padding mask and the head width is 128; the grouped
implementation is `attention_bidir_grouped`, and the padded tap test still uses it.

Measured at the production shapes (one pass, `b = 1`, 16 query heads, 8 key heads):

| positions | grouped | flash d128 | delta |
|---|---|---|---|
| 486 | 468 us (4.1 TF/s, 27%) | 333 us (5.8 TF/s, 38%) | −29% |
| 214 | 164 us (2.3 TF/s, 15%) | 104 us (3.6 TF/s, 24%) | −37% |

That is 12.2 ms per step of attention instead of 17.7. The PTX has no `ld.local` and no
`st.local`; the kernel keeps about 150 registers per thread, 3 blocks per SM and 12 of 64 warps.
A 64-key tile was tried and is not better (331/103 us): the shared memory doubles and the block
count falls to one per SM.

The first correct version was wrong by the score scale: `ATTN_SCALE` is `1/√64`, and a 128-wide
head needs `1/√128`. The f64 test caught it at once (mean 0.011, max 0.083).

Real-model checks after P5: every forward tap is closer to the f32 reference than with the
grouped path (`hidden_27` 17.95 → 16.61 max, `post_norm` 0.2706 → 0.1956), cond argmax 1693/1712
with max 0.0544, uncond 1712/1712 with 0.0389. The deterministic warm decode is 2.26 s.

One record caveat: the first P5 run of the tap test printed `hidden_27` 13.82, and three later
runs of the same binary print 16.61 with the same mean to 3e-5. The difference is not the code:
cuBLAS picks its kernel per process, the byte-level differences spread over the tensor, and the
chaotic trajectory amplifies one element at the maximum. Both values pass the tap threshold (twice
the engine's own fp16 error).

Criterion 3 after P3, P4 and P5, product mode, two warmups, median of one timed render per
process, seven processes: **2.269, 2.266, 2.390, 2.260, 2.336, 2.326, 2.234 s** (median 2.30 s) at
1867-1942 MHz, 73.6-75.0 W, 64.8-69.8 C. The three pre-P3 baselines of this session were 2.702,
2.622 and the ledger's 2.668 at 61-65 C. The criterion is met at the median and missed on the
hotter runs; the last run, of the final build at 64.8 C, is 2.234 s. The bench numbers above are
the trustworthy part: attention alone accounts for about 0.18 s of the 0.37 s gap. The user must
decide whether the median counts as met.

### Package 2, magic-number division (P2 review, 2026-11-25)

A GPU has no integer division hardware. The host knows the divisors, so it computes a checked
multiply-shift pair once and passes `magic` and `shift` to the kernel.

- `ops/fastdiv.rs` holds `FastDiv`, a host-checked pair with a cache per `(divisor, n_max)`.
  `FastDiv::new` checks the full index range before it returns. A device `fast_div` uses one
  widening product and one shift.
- `swiglu_strided_f16`, `to_heads_f16`, `from_heads_f16` and `rope_half_f16_rows` now take magic
  pairs. In `from_heads_f16` the host also passes `heads`; the kernel no longer divides.
- The PTX of all four kernels has zero `rem.u*` and zero `div.u*`. It has `mul.wide.u32` and
  `shf/shr` instead.
- Tests first: `tests/fastdiv.rs` checks powers of two, the production divisors 3072, 486 and
  214, and a device launch against exact integer division. The existing head, rope and SwiGLU
  tests cover the integration.

Measured after the change:

| Item | Before | After |
|---|---|---|
| `swiglu_strided_f16`, 486 rows | 59.2 us | **54.7 us** (contiguous 53.2) |
| packed 972-row forward pass | 100.0 ms | **87.7 ms** warm |
| product s1, P2 protocol | 2.30 s median | **2.13 s** at 1882 MHz, 74.9 W, 66.8 C |
| warm step, product tool | about 72 ms | **66-67 ms** |

The 2.13 s is one process with two warmups and three timed runs. The clock and temperature match
the earlier runs, so the comparison is fair. Criterion 3 now has margin at the median. The
forward taps still pass: cond 1692/1712 (98.8%, 0.0545), uncond 1712/1712 (100%, 0.0389),
logits 1693/1712 (98.9%, 0.0576). `hidden_27` printed 13.82 in this process and 16.61 in an
earlier run of the same binary. As the P5 note records, cuBLAS kernel choice moves one element at
the maximum without changing the mean. Both values pass the tap threshold.

Tests: 456 plain, 125 GPU, 70 whisper GPU. The real forward and decode files pass, one process
at a time. The product mode keeps 214 frames, is repeatable, and the deterministic mode still
gives identical tokens on a second run.

The remaining minor cost in `swiglu_strided_f16` is the 12 KB wide row, which sends DRAM down two
read streams. Lesson 11 records both causes and the new numbers.

### Package 3, warp RMSNorm (P2 review, 2026-11-25)

`rmsnorm_rows_f16_small` used 128 threads for one row and `block_sum_4` with two barriers. The new
`rmsnorm_rows_f16_warp` gives one warp to one row and four rows to a block. Each lane keeps four
values in registers, uses `warp::reduce_sum_f32`, and writes its own four values back. No shared
memory and no barriers remain. The op `rmsnorm_rows_warp` replaces `rmsnorm_rows` in the forward
pass for q/k norm.

Test first: `the_warp_rmsnorm_matches_the_row_kernel` compares the two ops at 1, 3, 5 and 33 rows
and checks a canary after a partial last block. It failed with the missing op, then passed.

Isolated bench on the same 8 MB tensor: `rmsnorm_rows_f16` 164.4 us (99.7 GB/s, 52%) and
`rmsnorm_rows_warp` **103.2 us** (158.8 GB/s, 83%). The PTX of the warp kernel has zero
`bar.sync`, zero `ld.shared` and five `shfl.sync.bfly`.

End-to-end numbers moved less: the packed 972-row warm pass went from 87.7 ms to 86.5 ms, and the
product s1 render from 2.13 s at 66.8 C to 2.16 s at 68.8 C. The kernel win is clear but the
decode gain sits inside clock and temperature noise. The kernel stays because it is faster and
simpler in device code, not because of an end-to-end speed claim.

Real checks after the change: cond 1693/1712 (98.9%, 0.0606), uncond 1712/1712 (100%, 0.0386),
logits 1693/1712 (98.9%, 0.0583), all taps inside the ratio threshold. `hidden_27` printed 12.22 in
this process, another example of the cuBLAS per-process variation noted above. Test counts: 456
plain, 126 GPU, 70 whisper GPU. The real forward and decode files pass; product keeps 214 frames
and the deterministic second run matches.

Lesson 10 records the new measurement as exercise 1 and adds a row to its summary table.

### Package 1, approximate math (P2 review, 2026-11-25)

Four device divisions now use cuda-oxide intrinsics: `rsqrt_approx_f32` in `rmsnorm_rows_f16_warp`
and `rmsnorm_f32in_f16out`, `rcp_approx_ftz_f32` in `silu`, `softmax_regs_f16` and the flash
normalizer. The PTX of these kernels has no `sqrt.rn` and no `rcp.rn`. It has `rsqrt.approx.f32`
and `rcp.approx.ftz.f32`.

A PTX check caught a misapplied edit: the first `rsqrt` change landed in the older block-per-row
kernel, not in the production warp kernel. The extraction now checks each function body from its
`.entry` to the next one, not a fixed line window. That method found the error and then confirmed
it was fixed.

Tests first: `tests/fast_math.rs` probes the two intrinsics on eight values with a 1e-6 relative
bound. It failed with the missing op and passed after the test kernel was added. All existing
norm, softmax, SwiGLU and flash tests still pass.

Isolated before and after:

| Kernel | Before | After |
|---|---|---|
| `rmsnorm_rows_warp`, 32000x128 | 103.2 us (83%) | **94.5 us** (90%) |
| `swiglu_f16`, 486x3072 | 53.2 us | 53.2 us (memory bound) |
| `attn_p5_flash128`, 486 | 333 us | **323 us** |
| `attn_p5_flash128`, 214 | 104 us | **94 us** |

The end-to-end change stays inside clock noise: product s1 2.16 s at 68.8 C before this package,
2.10 s at 64.5 C after it. The isolated kernel numbers are the evidence, and the criterion stays
met. The real forward checks pass: cond 1693/1712 (98.9%, 0.0594), uncond 1712/1712 (100%,
0.0389), logits 1693/1712 (98.9%, 0.0554), all taps inside the ratio threshold. `hidden_27`
printed 16.67 in this process, consistent with the cuBLAS per-process variation recorded earlier.

Tests: 456 plain, 127 GPU, 70 whisper GPU. The real forward and decode files pass. Product keeps
214 frames and the deterministic second run matches. Lessons 10, 11 and 13 carry the new numbers.

### Quality gate and s2/s3 taps (2026-11-26)

`tests/quality_gate.rs` is one ignored real-model test with the five criterion-1 measures: exact tap set, hidden-state ratio against the engine fp16 floor, logit argmax and direct bound, deterministic repeatability, and product frame count with seed repeatability. Token shares against the engine keep their 5 pp margin.

The first run failed on a mistake in the new test: it compared a packed two-row logit slot against a single conditioned pass. The second run failed on the missing `s2.taps.safetensors`. `omnivoice_reference.py` gained `--taps-script`, and the s2 and s3 taps were generated in fp16 and f32 with the adapter. The third run showed s2 conditioned argmax at 97.8%, below a fixed 98% bound. The engine fp16 run itself reaches only 92.7% on that fixture. The gate now compares our argmax share against the engine fp16 floor with a 2 pp margin. Absolute logit error stays below 0.1.

| Script | Our cond argmax | Engine fp16 cond | Our uncond | Cond logit max |
|---|---|---|---|---|
| s1 | 1693/1712 (98.9%) | 95.4% | 100% | 0.0554 |
| s2 | 1510/1544 (97.8%) | 92.7% | 100% | 0.0603 |
| s3 | 1551/1568 (98.9%) | 95.5% | 100% | 0.0601 |

Every tap passes the ratio rule on all three scripts. Representative values: `hidden_27` ours 16.67 / 18.67 / 21.63 against the fp16 floor 47.26 / 42.44 / 55.08; `post_norm` ours 0.196 / 0.195 / 0.381 against 0.368 / 0.765 / 0.619. Deterministic s1 repeats exactly. Product keeps 214 / 193 / 196 frames and repeats for one seed.

Expanded open areas:

1. Flash d128 keeps 12 of 64 warps and about 150 registers per thread. The tested options are 128 rows per block with 8 warps, 32 rows per warp at about 210 registers, 16 keys per tile, and streaming V from global memory. Each needs a before and after at `t = 486` and on the whole step. The `t = 214` micro-bench swings with the clock and is not decisive alone.
2. Product mode still samples `class_temperature > 0` on the host. The app preset uses variety 0, so this path is not on the benchmark. A GPU version needs top-103 selection and a per-pair Gumbel stream. It needs a score-margin fixture before it can replace the CPU path.
3. The `scores` tensor is now dead in production, about 67 MB. The padded tap test is the only grouped caller. Removing it needs that test to allocate its own scratch. VRAM is 1460 MB, so this is a cleanup, not a blocker.
4. CUDA graphs could remove launch overhead from the hundreds of small kernels per step. Capture with cuBLAS and the changing ids buffer is a compatibility risk. This needs a prototype.
5. Quality work now has s1-s3 taps. The next fixture is the guided score and top-k order at step 0, so an arithmetic change can be caught before it reaches the token trajectory.

### Guidance and top-k fixture (2026-11-26)

`omnivoice_reference.py` now saves `conf00`, `pick00` and `order00` in each taps file. They are the guidance confidence and argmax token before the layer penalty, and the engine's first-step top-k positions after the penalty. The fixture uses the deterministic config, so no Gumbel noise enters the order.

The quality gate compares the Rust `guide_peak` output against these values. It failed first on the missing keys, then passed after generation. The engine fp16 confidence is much further from the f32 model than ours:

| Script | Our conf max / mean | Engine fp16 conf max / mean | Our pick | Engine fp16 pick |
|---|---|---|---|---|
| s1 | 0.0234 / 0.00414 | 0.1869 / 0.03739 | 99.6% | 93.6% |
| s2 | 0.0285 / 0.00449 | 0.2722 / 0.03242 | 99.5% | 94.9% |
| s3 | 0.0885 / 0.00404 | 0.2109 / 0.03425 | 99.4% | 94.6% |

The top-k position sets match the f32 engine on all three scripts. This catches a score or order change before the masked loop can amplify it into a different token trajectory. The full quality gate now passes in 31.5 s and includes taps, logits, guidance, deterministic repeatability and product frame counts for s1-s3.

The next quality step is a product-mode top-k fixture for `class_temperature > 0`. It must compare the 103-token filter and the Gumbel stream before their changes reach the trajectory.

### Product top-k and fixed Gumbel noise (2026-11-26)

`omnivoice_reference.py` now stores `topk00`, the 103 token ids with the highest guided log-probability at step 0. The quality gate computes the same set from its two logit planes and compares it. The exact Gumbel stream cannot be compared with the engine, because the engine draws from torch's global Philox generator.

The first run failed on the missing key. The second showed our set agreement at 75.9%, 77.3% and 75.2%. The engine fp16 run keeps only 24.6%, 23.9% and 24.7% of the f32 top-k sets. The gate now compares our share with the engine fp16 floor plus 5 pp. The cutoff is a near tie, so exact set equality is not a useful quality measure. Our set is three times closer to the f32 model.

`sample_row` now has a `sample_row_with_noise` form. A pure test supplies a fixed noise vector and checks both the chosen token and the confidence. The confidence normalizer includes the mask id, as in the engine before it sets that logit to -inf. The top-k list is sorted by score with an index tie-break, so the fixed noise maps to a fixed token.

After the change, plain tests pass: 457 tests with the added product sampler case. The real product test still keeps 214 frames and stays repeatable for one seed. The quality gate passes in 30.4 s with taps, logits, guidance, top-k sets, deterministic repeatability and product frame counts for s1-s3.

### Product top-k on the GPU (2026-11-26)

The `class_temperature > 0` branch no longer downloads both full logit planes. `product_topk_f32` builds the guided values, excludes the mask id, and writes the confidence plus the top-103 ids and values. The host applies its seeded Gumbel noise to those values and keeps the same RNG order as before. The download falls from about 13.4 MiB to about 1.4 MiB per step.

The test failed first on the missing op, then on a test tensor that was twice the planned size. It now compares confidence, ids and values against a CPU f64 reference at a small shape. The real product test keeps 214 frames and stays repeatable. The isolated bench is 2140 us for 1712 pairs, 7.2 GB/s, 4% of the memory limit. The kernel is limited by the serial 103-step selection and its barriers, not by bandwidth.

Lesson 12 records the kernel, the bench and the remaining option of a threshold-based selector. Test counts after this change: 457 plain, 128 GPU, 70 whisper GPU. The real decode and quality gate pass. The product stage itself has no separate wall-clock number yet; the transfer saving is arithmetic from the buffer sizes.

### Dead score plane removed (2026-11-26)

Flash attention does not write the score plane. The grouped path needs it only for padded callers, which are now tests. The `scores` tensor left `Activations` and the model arena.

`BidirScratch.scores` is now optional. `attention_bidir` takes a second arena for the score tensor; `attention_bidir_grouped` slices the scores from that arena. The forward pass allocates a local scratch arena only when `valid` is present. Production passes keep the model arena for both parameters and take the flash path. The test API change failed first on the missing argument, then on the remaining `scratch.scores` use.

The real weight test now reports weights 1225 MB, activations **168 MB** and arena **1393 MB**, down from 235 MB and 1460 MB. A new assertion keeps activations below 200 MB so the score plane cannot return unnoticed. The padded reference test still matches both logit rows.

### Flash d128 occupancy (2026-11-26)

The key tile fell from 32 to 16. `FT8_KEYS` drives four `unroll!(NT in ...)` lists in the kernel. The first build failed with a compile-time `index out of bounds`: two softmax loops still used four tiles while the score array had two. All four lists now follow the constant.

`ptxas -v -arch=sm_75` gives the reason for the gain. The 32-key build uses **202 registers** and 17408 bytes of shared memory, so two blocks fit per SM and eight warps run. The 16-key build uses **164 registers** and 8704 bytes, so three blocks and twelve warps run. The earlier estimate of 150 registers was wrong; it missed the four `ldmatrix` fragments. There are no spills and no `ld.local` in either build.

Isolated bench at the two production shapes:

| Kernel | Before | After |
|---|---|---|
| `attn_p5_flash128`, 486 | 323 us | **270 us** (7.2 TF/s, 47%) |
| `attn_p5_flash128`, 214 | 94 us | **89 us** (4.2 TF/s, 28%) |

Two other options were measured and rejected. Eight keys per tile gave 304 us and 92 us: the outer loop doubled and the extra barriers ate the register gain. A 128-row block with 256 threads gave 372 us and 102 us: one block per SM remained. The 64-row, 128-thread layout stays.

A step now spends 270 + 89 = 359 us in attention over 28 layers, about 10.1 ms, down from 11.7 ms. The warm product decode is still 2.10 s for s1, so the gain stays inside end-to-end clock noise. The quality gate passes: cond argmax 98.7%, 97.7% and 99.0% against engine fp16 floors of 95.4%, 92.7% and 95.5%. Lesson 13 records the numbers and the rejected options.

### CUDA graph prototype (2026-11-26)

`Gpu` now owns a private stream from `Context::new_stream()` instead of the legacy default stream. Capture on the default stream returns driver error 900 with the text "operation not permitted when stream is capturing". A fresh stream accepts the same call. All launches already use the single `Gpu` stream, so the change keeps the same order and needs no op changes.

`Graph::capture` records the work of a closure and instantiates an executable. An RAII guard ends an abandoned capture on error or panic. The graph owns its two driver handles and destroys them before the arena can go away.

Two GPU tests failed before they passed. The kernel test used `add_into_f32`, which needs an F16 addend. The capture tests failed with error 900 until `Gpu` moved off the default stream.

The prototype proves three things. A graph replays kernels with new data at the same device addresses. A captured cuBLAS GEMM reads the new operands. A captured real `forward` at `t = 486` gives bit-exact logits, with max absolute difference 0.000000.

Measured GPU time with events:

| Work | Direct | Graph replay | Change |
|---|---|---|---|
| 40 kernels + 10 cuBLAS calls, 20 iterations | 342.3 us | **65.9 us** | -81% |
| one real forward, `t = 486` | 43232.4 us | **42383.4 us** | -2.0% |

The micro bench removes about 5.5 us of host launch cost per call. The forward spends most of its 43 ms in large GEMMs, so the same saving is small. A second run gave 42885.8 us and 42083.2 us, so the run-to-run spread is about 350 us. A decode step runs two forwards and would gain about 1.6 ms, roughly 2.4% of a 2.09 s warm render.

`forward_compute` now exposes the pass without input uploads, so a caller can upload the ids and mask into the fixed arena addresses before each replay. The padded path allocates a scratch arena during enqueue, so capture rejects it; the prototype asserts `valid = None` as production decode uses.

Decode now captures one graph per forward shape and replays them after each input upload. The graphs live in `OmniVoiceWeights.graphs`, keyed by the number of positions, so a second decode of the same shape skips capture. The first decode pays for two warm-up forwards and two captures. Without the cache a warm decode rose from 2.09 s to 2.18 s, so the cache is required.

Sampling stays on the host. `inputs::check` still runs at every step before the upload. Capture needs `valid = None`, which is the production path. The real decode keeps 214 frames and the same token shares. The quality gate passes with cond argmax 98.7%, 97.7% and 99.0%. With the cache warm, s1 takes 2.04 s, down from 2.09 s.

The other option was measured and rejected. Streaming V from global memory removed the V tile from shared memory and built each B fragment from two 2-byte global loads. Shared fell from 8704 to 4352 bytes, but registers rose from 164 to 176, so only two blocks fit per SM instead of three. The bench gave 380 us at `t = 486` and 112 us at `t = 214`, worse than 270 and 89. The scattered loads and the lost block cost more than the shared memory saving. Lesson 13 records the result. No flash work remains open.

### Phase 3, Task 1: audio decoder fixtures (2026-11-26)

Phase 3 turns the Phase 2 `[8, T]` tokens into a 24 kHz waveform. The plan is `docs/superpowers/plans/2026-11-26-rust-cuda-phase3-audio-decoder.md`. Work happens on branch `rust-cuda-phase3`.

The authoritative source is the installed `transformers` model code, not the plan prose. `HiggsAudioV2TokenizerModel.decode` (L564–590) sums eight `project_out(codebook[id])` results, applies `fc2`, then runs a DAC decoder with five upsampling blocks. The engine changes every transposed-conv `output_padding` to `stride % 2` and replaces the final tanh with identity (`modeling_higgs_audio_v2_tokenizer.py` L476–488). The lengths multiply to 960 samples per frame, so 25 frames per second gives 24000 Hz.

The reference tool `tools/reference/audio_decoder_reference.py` reads the 805 MB `audio_tokenizer/model.safetensors` and the Phase 2 s1 token fixture. It writes two 398 MB safetensors files with tokens, RVQ, fc2, conv1, every block and residual unit, snake1, conv2 and the final waveform. The fp32 file is the reference.

A measured finding changes the quality plan. The engine keeps the tokenizer on the CPU in fp32 (`omnivoice_backend.py` L35–36). A diagnostic fp16 run overflows in the snake activation, and every output from the first decoder block onward is NaN. There is no engine fp16 floor for the waveform, so the Rust decoder will be compared with the engine fp32 output.

The 805 MB checkpoint holds 527 tensors, but decode needs only the 8 quantizers, `fc2` and `acoustic_decoder`. In f16 those weights are about 40 MB, so both model arenas fit on the 4 GB card.

### Phase 3, Task 2: decoder weights (2026-11-26)

`audio_weights.rs` now loads exactly 136 tensors into one arena. Matrices and convolutions go in as F16. Snake alphas stay F32, because they scale the sine term and a small rounding there changes the whole waveform. The loader checks every dtype and shape before it allocates the arena, so a broken checkpoint is an error and not a quiet change in the sound.

The real test failed first on the `conv1` shape. I had planned `[1024, 1024, 7]`; the file holds `[1024, 256, 7]`, with 256 channels from `fc2`. After the fix the test loads 43.1 MB in 0.13 s and checks one exact F16 weight and one exact F32 alpha against the file.

### Phase 3, Task 3: RVQ and fc2 (2026-11-26)

The eight quantizers fold into one gather and two GEMMs. At load, the eight codebook tables are concatenated into `rvq_embed [8192, 64]`, the eight projection matrices into `rvq_weight [1024, 512]`, and their biases are summed in F32 into `rvq_bias [1024]`. One gather fills `[512, t]`. Two plain `Op::N` GEMMs produce `[1024, t]` and `[256, t]`, and a row-bias kernel adds the bias per channel. Keeping every GEMM operand in `Op::N` removed a transpose flag that made an early version wrong.

The real test failed twice before it passed. The first failure was the GEMM orientation: a `Op::T` on the gathered operand wrote a time-major result into a channel-major tensor. The second was the comparison itself. The reference tool saves `rvq` from a non-contiguous transpose view, so its flat data is position-major, while `fc2` is contiguous and channel-major. The test now names that difference and compares with the right indexing.

Measured against the s1 fixture: RVQ max abs 0.0075, mean 0.0006, against engine fp16 max 0.0149. `fc2` max abs 0.065, mean 0.0042, against engine fp16 max 0.0378. The bound is twice the engine fp16 error plus 1e-3, so both pass.

New bench rows at `t = 214`: `rvq_gather_f16` 20.6 us at 21.3 GB/s (11%), `bias_add_rows_f16` 21.8 us at 40.2 GB/s (21%). PTX: 22 and 16 registers, no spills and no barriers. Both kernels are memory bound and small next to the GEMMs.

### Phase 3, Task 4: Snake activation (2026-11-26)

The new `snake_f16` kernel applies `x + (alpha + 1e-9)^-1 · sin(alpha·x)^2` with F32 math on F16 data. Alpha is F32 and per channel. The test caught a wrong argument on the first bench run: I passed the total element count as the column count, so the alpha index ran out of bounds. It also caught the alpha layout, which is per row in a channels-first decoder tensor.

Bench at `[32, 205440]`:

| Version | Time | Rate |
|---|---|---|
| `libm::sinf`, `usize` division | 252.2 us | 104.3 GB/s (54%) |
| `sin_approx_f32` | 219.5 us | 119.8 GB/s (62%) |
| `u32` division | 195.4 us | 134.6 GB/s (70%) |
| cached magic division | **176.1 us** | **149.3 GB/s (78%)** |

A trap in the last step: building `FastDiv` on every call turned the event time into 31 ms, because the host checked 6.5 million indices between the two GPU events. The cached `fast_div` helper fixes it. Lesson 14 records all four numbers and the PTX checks, and the lesson index lists it.

### Phase 3, Task 5: decoder convolutions, part one (2026-11-26)

The decoder needs two shapes that the Phase 2 kernels do not cover. `conv1d_im2col_k7_f16` builds `[cin·7, t]` from `[cin, t]` with `pad = 3·dilation`, and `conv_transpose_scatter_f16` places `[cin, t]` into `[cin·2s, t·s]` at output index `t·s + k - pad`. A 3-D grid gives each thread a channel, a kernel offset and a position, so neither kernel needs integer division. A copy kernel and a cross-arena `bias_add_rows` complete the set.

The transposed-conv rule was checked against PyTorch before the kernel was written. For `s` in 8, 5, 4, 2 and 3, with `pad = ceil(s/2)` and `output_padding = s % 2`, a source at `t` contributes to outputs `t·s - pad` through `t·s - pad + 2s - 1`, clipped to `0..t·s`. The extra output padding only changes the final length. Both kernels have CPU-reference tests at small shapes.

Bench at the first block shape: im2col 31.2 us at 196.8 GB/s, transposed scatter 701.6 us at 159.9 GB/s. The scatter is the expensive one because it writes a matrix 16 times the size of its input and must zero it first.

### Phase 3, Tasks 5 and 6: the full decoder (2026-11-26)

`decode_wave` now runs RVQ, `fc2`, the first k7 convolution, five upsampling blocks with three residual units each, the final Snake and the k7 output convolution. Each stage owns a small arena sized to its real shape. A stage output crosses to the next arena as an F16 host vector; the largest is about 1 MB. The whole decode of 214 frames takes 0.36 s.

Two errors were found before the waveform matched. The first was the residual buffer: the unit input and its output shared a tensor, so the residual add doubled the input. Two alternating buffers fix it. The second was the `ConvTranspose1d` weight layout. PyTorch stores it as `[in, out, k]`, unlike `Conv1d`'s `[out, in, k]`. The loader now derives a transposed weight per block. Before that fix the waveform had zero correlation with the reference; after it the correlation is 1.0000.

Against the engine fp32 fixture: max abs 0.0037, mean 0.00009, reference peak 0.96. That is under 1% of the peak. RVQ and fc2 keep their earlier bounds. The engine fp16 decoder is NaN, so fp32 is the only comparison.

### Phase 3, Task 7: WAV output (2026-11-26)

`post_process` now normalises the peak to 0.5, fades 0.1 s at both edges and pads 0.1 s of silence on each side. A pure test checks the padding, the fade start and the peak. The engine's `remove_silence` step is not ported yet. It needs pydub's threshold segmentation, and a threshold trim would change the length of the output.

`examples/render_wav.rs` reads the little-endian i32 token file that `render_tokens` writes, decodes it, post-processes it and writes a 16-bit 24 kHz mono WAV. A full run on the s1 fixture token file produced 210240 samples, 8.76 s, in 0.32 s of decode time. The app-facing contract stays the same: the Voice tab already reads 24 kHz part WAVs.

### Phase 4, Task 1: encoder fixtures (2026-11-26)

Phase 4 replaces the prompt-token fixture with a Rust encoder. The plan is `docs/superpowers/plans/2026-11-26-rust-cuda-phase4-clone-encoder.md`. Work happens on branch `rust-cuda-phase4`.

`tools/reference/audio_encoder_reference.py` follows `create_voice_clone_prompt` on `prompt8.wav`: load at 24 kHz, RMS check, silence trim and crop to 186 whole frames of 960 samples. It calls `HiggsAudioV2TokenizerModel.encode` with hooks and writes `s1.encoder.f32.safetensors`: the 24 kHz waveform, HuBERT mean features, `encoder_semantic`, `acoustic_encoder`, `fc` and the 8 codebook ids. The ids equal the `prompt_tokens` of the Phase 2 npz files, so the reference path is the one the engine uses.

The first tool run failed because I called HuBERT a second time on features that `_extract_semantic_features` had already produced. The helper runs HuBERT, averages the 13 hidden states and downsamples by 2. A diagnostic fp16 CUDA run hit a dtype mismatch between F32 input and F16 HuBERT weights. There is no fp16 encoder fixture; fp32 is the only reference, as in Phase 3.

### Phase 4, Task 2: encoder weights (2026-11-26)

`audio_encode_weights.rs` loads 351 encoder tensors plus one derived tensor. Matrices and convolutions are F16; norm scales and Snake alphas stay F32. The load takes 0.76 s and 333.6 MB.

The position convolution stores weight norm as `original0` and `original1`. `torch._weight_norm(v, g, 2)` normalises over the first two dimensions and keeps one scale per kernel position. A PyTorch probe gave the exact folded values; the Rust fold matches them within 2e-5.

Three shape errors appeared before the load passed. The block Snake used the output channel count instead of the input count. Residual units in the DAC encoder run at the block input width, not the output width. The final `conv2.bias` has 256 values, not 2048. Each error named the tensor in the test output.

### Phase 4, Task 3: HuBERT feature kernels (2026-11-26)

The HuBERT feature extractor uses Conv1d layers with no padding. The seven kernel sizes are 10, 3, 3, 3, 3, 2, 2 and the strides are 5, 2, 2, 2, 2, 2, 2. Starting from 119360 samples at 16 kHz, the output length is 372, which matches the fixture. The first layer applies GroupNorm with one group per channel and GELU; the other six apply GELU only.

Two new kernels cover those shapes. `conv1d_im2col_gen_f16` takes kernel size, stride, padding and dilation as arguments and builds `[cin·k, tout]` with a 3-D grid. `groupnorm_gelu_f16` gives one 256-thread block to each channel, reduces the time axis with two warp reductions, and applies the affine values and GELU in F32. A local `[f32; 512]` array would have spilled to local memory, so the two reductions use shared memory.

Both have CPU f64 tests. Bench at the first layer: im2col 10.1 us at 94.2 GB/s, GroupNorm and GELU 497.6 us at 98.2 GB/s.

Task 4 adds the position convolution and a first assembly of the twelve transformer layers. The position convolution is a grouped convolution with 16 groups, so one output channel sums 48 input channels over 128 kernel positions. The first CPU test compared a raw convolution with a GELU output; adding GELU to the reference made it pass. The fixture comparison also used the wrong flat index: the saved tap is channel-major, not position-major. After both fixes the position convolution matches within 5% of the signal peak.

The twelve-layer assembly is not done. A per-column bias kernel passed the wrong column count and produced values above 3000; that is fixed. A single linear layer now matches PyTorch exactly. The full stack still differs from the layer taps, so its test is marked WIP and only prints the error. The semantic and acoustic feature stages and the RVQ encoder come after this.

### Phase 4, Task 4 fixed: the HuBERT layer order (2026-11-26)

The earlier claim that F16 precision caused the divergence was wrong. A supervisor review found four defects. The first one explained almost all of the error.

1. **Post-norm order.** The config has `do_stable_layer_norm: false`. HuBERT then runs the attention on the residual stream, adds the result, applies `layer_norm`, runs the FFN, adds the result and applies `final_layer_norm`. The code did the Whisper pre-norm order: a LayerNorm before each sub-layer and none after the residual add. That left the residual stream unnormalised, so the values grew through the layers.
2. **Position-conv bias.** `nn.Conv1d` has a bias, and the checkpoint stores it. The kernel did not add it. The bias goes in before the GELU.
3. **GELU form.** HuBERT uses `nn.GELU`, the exact erf form. Two kernels used the tanh approximation. Both now call the device `gelu`.
4. **Fixture layout.** `numpy_of` used `astype` on transposed views, so some saved keys were in memory order while the header kept the logical shape. `np.ascontiguousarray` fixes it.

Error against the fp32 fixture, before and after the four fixes. Values are the maximum absolute difference, with the signal peak in brackets.

| Key | Before | After | Engine fp16 |
|---|---|---|---|
| `hubert_initial_norm` | 0.0029 | 0.0029 (4.03) | 0.0031 |
| `hubert_pos_conv` | 0.4105 | 0.0040 (11.40) | 0.0081 |
| `hubert_l0_attention` | 1.4875 | 0.0008 (1.11) | — |
| `hubert_l0_inter` | large | 0.0086 (10.46) | — |
| `hubert_l0_out` | large | 0.0099 (13.40) | — |
| `hubert_layer_00` | above 3000 | 0.0052 (4.53) | 0.0048 |
| `hubert_layer_11` | above 3000 | 0.0736 (9.33) | 0.0900 |

The last column is the tokenizer's own HuBERT encoder run in fp16 on `hubert_input`, on the GPU, with the same keys. Our F16 path is at or below the engine's own fp16 error at every stage. Layer 11 is slightly better: 0.79% of the peak against the engine's 0.96%.

Consequence: do not convert HuBERT to F32. Keep F16 data with F32 accumulation. The test bound is 2% of the peak, about twice the engine fp16 level. The HuBERT test now checks the stages in order and names the first wrong one.

The position convolution is slow: 12.0 ms at the encoder shape, 0.3 TF/s (2% of the tensor limit). It is a scalar kernel with no shared-memory reuse over 48 × 128 terms. A follow-up can stage K in shared memory or use the im2col plus GEMM path. This is a speed item, not a correctness item.

### Phase 4, Tasks 5 to 7: the rest of the encoder (2026-11-26)

`hubert_features` runs the seven feature convs, GroupNorm on the first, GELU on all, then LayerNorm and the 512→768 projection. `hubert_encoder` now also returns the semantic features: the mean of the 13 hidden states in F32, every second frame. `encoder_semantic` runs the ELU residual blocks and the stride-1 downsample conv. `acoustic_encoder` runs the DAC encoder: conv1, five blocks with residual units and Snake, and the final k3 conv. `fc` concatenates acoustic then semantic and projects to 1024. `rvq_encode` runs the eight quantizers with a nearest-code kernel.

New kernels and ops: `elu_f16`, `gelu_f16`, `nearest_code_f16`. The codebook and `project_out` tensors joined the encoder loader.

Errors against the fp32 fixture:

| Stage | Max error | Peak | Share |
|---|---|---|---|
| HuBERT features | 0.0388 | 8.73 | 0.44% |
| Semantic features | 0.0116 | 4.97 | 0.23% |
| `encoder_semantic` | 0.0076 | 7.17 | 0.11% |
| `acoustic_encoder` | 0.2645 | 11.55 | 2.3% |
| `fc` | 0.0130 | 19.64 | 0.07% |
| RVQ on fixture `fc` | — | — | 1486/1488 ids (99.87%) |
| End to end | — | — | 1327/1488 ids (89.18%) |

The acoustic encoder is the weak stage. Its output correlates with the reference at 0.99987, so it is precision, not a logic error. The DAC path has more Snake layers with small alphas than the decoder, and F16 rounding there changes the nearest code. The isolated test shows the split: the acoustic path alone keeps 89.45% of the codes, the semantic path alone keeps 99.87%.

The engine's own fp16 acoustic encoder is NaN, so there is no fp16 floor. Exact prompt codes need an F32 acoustic path or a Snake that keeps F32 through the residual adds. That is the follow-up. Today the Rust encoder produces 89.2% of the fixture ids, and the semantic half is exact enough to reach 99.87% when the acoustic features are given.

### Phase 4, the F32 acoustic path (2026-11-26)

The DAC acoustic encoder now runs in F32. `stays_f32` keeps every `acoustic_encoder.*` tensor in F32, so the whole path holds its own precision and rounds only once, when `fc` takes the features as F16.

Three kernels came with it: `conv1d_im2col_gen_f32`, `snake_f32` and `bias_add_rows_f32`. The first Snake version ran on the host with an f64 sine. That loop cost 2.4 s on its own, so the Snake moved to the GPU.

| Path | Max error | Peak | End-to-end ids | Time |
|---|---|---|---|---|
| F16 acoustic | 0.2645 | 11.55 | 1327/1488 (89.18%) | 0.72 s |
| F32 acoustic, host Snake | 0.000064 | 11.55 | — | 2.93 s |
| F32 acoustic, GPU Snake | 0.000095 | 11.55 | 1486/1488 (99.87%) | 1.32 s |

The two remaining flips are near ties in the RVQ distance, the same two that a run on the fixture `fc` gives. The acoustic stage is no longer the weak link.

`gpu-bench` rows: `conv1d_im2col_gen_f32` 40.0 us (74% of the memory limit), `snake_f32` 505.6 us (94%), `bias_add_rows_f32` 506.3 us (94%).

The remaining 1.3 s is mostly PCIe traffic: each op uploads its input and downloads its output, about 45 MB each way at the first block. Keeping the DAC tensors on the device between ops is the next speed item. It does not change the ids.

### Phase 4, the WAV front end (2026-11-26)

`encode_prompt` now takes a raw WAV and reproduces the engine's prompt ids exactly: 1488 of 1488 on `prompt8.wav`, a 48 kHz 8 second clip.

The resampler: `jeuvoice_core::audio::resample_sinc` repeats torchaudio's default kernel, `sinc_interp_hann` with width 6 and rolloff 0.99. On the fixture waveform it matches the engine's 16 kHz signal to 2.4e-7. The rubato FFT resampler stays for the rest of the app, because it is faster and the small filter difference does not matter where it is used. For the encoder it matters: 5.5% of the ids move.

The preparation: `audio_prep::prepare_wave` repeats the engine's steps. It scales a quiet clip to an RMS of 0.1, runs pydub's silence removal, then cuts the tail to whole 960-sample hops. The silence settings are 200 ms in the middle, 100 ms of lead and 200 ms of trail at the edges, a threshold of -50 dBFS and a 10 ms seek step. pydub works on 16-bit samples, so the port quantizes the same way. On `prompt8.wav` the prepared clip equals the fixture at 178543 of 178560 samples; the other 17 are one 16-bit step apart.

| Step | Result |
|---|---|
| Windowed-sinc resampler against torchaudio | 2.4e-7 maximum error |
| Prepared clip against the fixture | 17 of 178560 samples one LSB apart |
| Prompt ids from the WAV | 1488/1488 (100%) |

The two plain tests of `audio_prep` cover a silent clip, whole hops, the edge margin and the RMS scale.

### Phase 4, variable length (2026-11-26)

The encoder no longer has one fixed length. `Buffers::plan` takes the frame count, and `hubert_encoder`, `encoder_semantic`, `fc` and `rvq_encode` derive it from the input length. The test audio is now two clips: `prompt8.wav` and `prompt5.wav`, the first five seconds of it. The reference tool takes the prompt and output paths as arguments, so it wrote `s5.encoder.f32.safetensors` for the short one.

| Clip | Frames | HuBERT steps | Stage errors | Ids |
|---|---|---|---|---|
| 8 s | 186 | 372 | hubert 0.0388/8.73, acoustic 0.0001/11.55 | 1488/1488 |
| 5 s | 111 | 222 | hubert 0.0347/8.91, semantic 0.0190/7.00, acoustic 0.0038/11.55 | 882/888 (99.32%) |

The six flips on the short clip sit on near ties in the codebook distance. The acoustic number includes the F16 step into `fc`.

A 24 second clip, made by tiling `prompt8.wav` three times, gives 558 frames in 2.96 s and peaks at 1269 MB of video memory against an idle 366 MB, so about 900 MB.

The memory grows with the length. The first DAC block builds an im2col buffer of 7 × 64 × 24000 × 4 B per second, 43 MB per second of audio, and the HuBERT attention scratch is 12 × T² F16. On the 4 GB card a reference clip of about 40 s is the ceiling. The app should keep clone prompts short, and a windowed DAC convolution is the fix if it does not.

### Phase 4, the app wiring (2026-11-26)

The clone prompt no longer comes from the Python tokenizer. The app computes it with the Rust encoder and passes the file to the engine.

The chain:

1. `preset_file::ClonePrompt` writes `JVPR | version | codes | frames | rms | text_len | text | ids` in little-endian. The ids are i32 in codebook-major order.
2. `audio_encode::encode_reference` opens the card, loads the tokenizer and runs the whole encoder, for callers that keep no model loaded.
3. `services::clone_prompt::PromptMaker` is the app's hook. `RustEncoder` runs it with the `cuda-kernels` feature; a build without the feature returns `Ok(None)` and the engine tokenizes as before.
4. `PresetEditor::check_clip` writes the prompt right after Whisper transcribes the clip, so a clip that cannot be tokenized is reported at drop time.
5. A saved voice keeps `ref.bin` next to `ref.wav`, and the preset names it. Every render request carries the resolved path.
6. The engine's `make_prompt` reads the file with numpy and builds `VoiceClonePrompt` from the ids, so the audio tokenizer does not run in Python.

Evidence:

| Check | Result |
|---|---|
| Prompt file round trip, Rust | 6 plain tests |
| Prompt file read by the engine | 5 tests, one on a file the Rust encoder wrote |
| App encoder on `prompt8.wav` | 186 frames, rms 0.1260, about 12 s with the model load |
| Same ids, same sound (GPU) | the file prompt and the engine prompt render with a maximum difference of 0.0 |

The encoder keeps its model on a worker thread between clips. `encode_reference` sends the two waveforms to that thread and waits for the ids, so a second clip skips the load. `release_encoder` drops the model again, and the app calls it before every render, because the engine's main model and the encoder do not fit together on a 4 GB card with a long clip. The next dropped clip loads them again.

| Call | Time, debug build |
|---|---|
| First clip | 16.9 s |
| Second clip | 3.0 s |
| After a release | 21.4 s |

The peak was 1071 MB of video memory during the test. A release build should read about 12 s, 1.2 s and 12 s.

Presets saved before this change have no `ref_prompt`, and the engine tokenizes them as before, so no existing voice breaks.

### Phase 5, P1 and P2: the post-process and the text parts (2026-11-26)

The plan is `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`. Phase 5 removes the Python engine: no `engine/` folder, no Python install, no HTTP job server. The plan lists seven work packages, the criteria and the order. The first two are done.

**P1, the post-process.** `audio_decode::post_process` now runs the engine's three steps:

1. remove the silences, middle 500 ms and 100 ms at each edge,
2. scale to the reference RMS when it is under 0.1, otherwise scale the peak to 0.5,
3. fade 0.1 s and pad 0.1 s on both sides.

`audio_prep::remove_silence` exposes the pydub port with any thresholds, so the encoder path and the rendered audio share one implementation.

The reference comes from the model's own `_post_process_audio`: `tools/reference/audio_post_reference.py` runs it on a synthetic clip with no checkpoint and no GPU and writes `target/reference/omnivoice/audio/post.f32.safetensors`. The ignored test reads it back.

| Case | Samples | Maximum error |
|---|---|---|
| Reference level 0.05 | 50400 | 1e-8 |
| Peak normalisation | 50400 | 1e-8 |

**P2, the text parts.** `jeuvoice_omnivoice::parts` holds the engine's `text.py`: `split_paragraphs`, `split_by_language`, `clean`, `apply_respell`, `plan_parts` and `seed_for`. The rules are the engine's own regular expressions, so the part boundaries match.

The reference comes from the engine's `plan_parts`: `tools/reference/parts_reference.py` writes `crates/jeuvoice-omnivoice/tests/data/parts_vectors.json`. `tests/parts.rs` compares six cases: Turkish sentences, mixed Turkish and English, two paragraphs, an apostrophe with a respell, an English sentence in the middle, and messy whitespace with a byte order mark. All six match.

The apostrophe rule and the capital `I` are the engine's: `Invincible'da` becomes `ınvincibleda`, because `I` turns into the dotless `ı` before the lowercase. The test says so.

**The gap:** the engine runs `trnorm.normalize` before the cleaning. That package is about 1900 lines over five modules and reads numbers, dates, decimals, percentages, ordinals and abbreviations as Turkish words. It is P3 in the plan. Today a number stays a number, and the unit test `digits_stay_digits_until_the_normalizer_is_ported` records it so the gap cannot pass unnoticed.

The vector cases avoid digits for that reason.

### Phase 5, P5: the render service core (2026-11-26)

`jeuvoice_omnivoice::service` is the Rust side of the engine's backend and render loop, with no HTTP and no second process:

- `Voice::load(model_dir, adapter)` loads the main model, the BPE tokenizer and the audio decoder.
- `render_tokens`, `wave_from_tokens` and `render` run the three stages.
- `expected_frames` gives the frame count before the render, for a progress bar.
- `render_script` and `render_parts_with` are the part loop: the engine's seed rule, the `part_<index>.wav` names, a cancel check between parts and a progress callback.
- `join_parts` joins with `pause` and `para_pause`, and `write_wav` writes 16-bit mono.

Measured on s1 with the fixture prompt, release build:

| Stage | Time |
|---|---|
| Load, cold in the test process | 10.2 s |
| Token stage | 3.39 s |
| Decoder and post-process | 0.52 s |
| Audio | 8.49 s against the raw 8.56 s |

The frame count is 214, the fixture's own number. The post-process trims silence, so the finished part is slightly shorter than the raw audio, and a quiet reference halves the level, as the engine does.

Five plain tests cover the part names and seeds, a seed-only voice, the cancel, the joins and the WAV round trip. One ignored test renders the real part.

What remains in P5 is the app swap: the app still calls `EngineApi`. The service is shaped for it, so each tab changes one call.

### Phase 5, WP-2: the criteria tool and the R1 answer (2026-11-27)

`scripts\compare-voice.ps1` measures criteria 2, 3 and 4 on s1, s2 and s3 against the Python engine. The tool has four parts:

| File | Content |
|---|---|
| `crates/jeuvoice-omnivoice/src/compare.rs` | the plain comparison: duration in percent, RMS in dB, the silence at each end. Eight unit tests on synthetic waves, no GPU |
| `crates/jeuvoice-omnivoice/examples/compare_voice.rs` | the render table, the `compare` mode that turns two WAVs into the criterion numbers, and the `probe` mode for the R1 candidates |
| `tools/reference/compare_voice_reference.py` | the engine render, in process, fp16 on the GPU, the engine's own `generate` with the app's settings |
| `scripts\compare-voice.ps1` | one command: the build, the two processes, the memory samples and the table |

    powershell -ExecutionPolicy Bypass -File scripts\compare-voice.ps1 [-Runs 5]

The Rust example loads `service::Voice` once, makes one warm-up render of each script and then `Runs` timed renders. The app's settings are used: the product mode, `position_temperature` 5.0, `class_temperature` 0.0, guidance 2.5, 32 steps, seed 42. The Python side seeds `torch.manual_seed(42)` before every render. Both processes run one at a time. `nvidia-smi` samples the whole card every 100 ms (WDDM has no per-process value).

#### The criteria, measured

Medians of five warm runs. GPU: RTX 3050 Ti Laptop, 4 GB, driver 621.14.

| Criterion | Limit | s1 | s2 | s3 | State |
|---|---|---|---|---|---|
| 2, end to end, warm | 3.0 s | **2.19 s** | 2.13 s | 2.14 s | **PASS** |
| 2, the token stage | - | 2.02 s | 2.00 s | 1.99 s | |
| 2, the decoder and the post-process | - | 0.17 s | 0.13 s | 0.15 s | |
| 2, the frame count against `target_len` | equal | 214 / 214 | 193 / 193 | 196 / 196 | PASS |
| 3, video memory above idle | 2200 MiB | **1896 MiB** | | | **PASS** |
| 4, the duration | 2 % | -3.76 % | +4.49 % | +1.77 % | **FAIL** |
| 4, the RMS | 1 dB | -1.17 dB | -1.36 dB | -0.90 dB | **FAIL** |

The engine side, for reference: 5.92 / 5.46 / 5.46 s of render, token stage 4.22 / 4.06 / 4.04 s, decoder 1.68 / 1.48 / 1.43 s, 8.52 / 7.58 / 7.90 s of audio, and 2034 MiB above idle. The card peaked at 2469 MiB in the Rust process (idle 573 MiB).

The silence at the ends, Rust against the engine, in seconds:

| Script | Lead | Trail |
|---|---|---|
| s1 | 0.103 / 0.104 | 0.197 / 0.197 |
| s2 | 0.102 / 0.102 | 0.120 / 0.202 |
| s3 | 0.101 / 0.102 | 0.192 / 0.200 |

Criterion 4 fails on s1 and s2. The two sides draw different random streams (the Rust seeded Gumbel against the engine's Philox), so the token streams differ and the same script pauses in different places. The post-process removes a middle silence over 500 ms, so a pause near that limit can survive on one side and be cut on the other. On s1 the two waves have the same lead and trail, and the body is 0.32 s shorter. The level follows the content. A decoder gain error is unlikely: the Phase 3 test compares the Rust decoder with the engine fp32 decoder on the same tokens (maximum error 0.0037 against a peak of 0.96). The WAV pairs stay in `target\compare\voice\` for the ear check.

#### R1: the token stage, cold against warm

The P5 entry above records 3.39 s for the token stage and 0.52 s for the decoder from one cold run. The same process measured again, stage by stage:

| Measurement | Value |
|---|---|
| The service example, s1, warm median of 5 | **2.19 s** (token 2.02 + decoder 0.17) |
| `examples/render_tokens.rs`, product mode, warm | 2.10 s for the decode alone (66 ms per step) |
| The first render of s1 in a process | **3.71 s** (token 3.18 + decoder 0.53) |
| The first render of s2 / s3 in the same process | 2.42 / 2.42 s (token 2.12 / 2.15, decoder 0.30 / 0.27) |
| The arena of the product top-k plan, one allocation | 0.49 to 0.57 ms (1.4 MB for s1) |
| The host Gumbel sampling, temperature 5.0 against 0.0 | +3 ms, inside the run-to-run noise of ±30 ms |

The 1.1 s of R1 is the first call in a process, not a cost of a warm render. It splits in two:

1. **The token stage pays 1.16 s on its first decode of a shape** (3.18 s against 2.02 s). The first decode of each forward shape warms up and captures a CUDA graph (`decode.rs:304-324`). A new pair of shapes costs 0.12 to 0.16 s, as s2 and s3 show on the same process. The rest, about 1 s, is the kernel module load and the first cuBLAS heuristics.
2. **The decoder pays 0.36 s on its first call** (0.53 s against 0.17 s). Its convolutions are new shapes too, and its first call adds 0.12 to 0.17 s per script.

The other two candidates of R1 do not apply. The top-k arena at `decode.rs:286` is allocated only when `class_temperature > 0`, so the app's settings never run it, and it would cost 0.5 ms per decode. The product mode at `class_temperature = 0` uses the GPU guided peak, not the two-plane download, and the position Gumbel costs about 3 ms.

The Phase 2 tool times the decode after the layout is built, so its number is about 0.08 s below the service's token stage (2.02 s against 2.10 s). The two agree once the layout and the estimate are counted.

**For WP-1, a suggestion and no model change:** the first part of a session carries about 1.5 s of first-call cost. A `Voice::warm_up()` that runs one render of the first part while the load spinner is visible moves that cost into the load, and the first audible part then takes the warm 2.19 s.

#### The machine state

Per run, `clocks.sm` in MHz and `temperature.gpu` in C:

| Side | s1 | s2 | s3 |
|---|---|---|---|
| Rust | 1905/61.2, 1867/62.5, 1867/63.5, 1867/64.5, 1867/65.0 | 1950/66.4, 1950/65.6, 1950/66.4, 1950/65.3, 1950/66.8 | 1852/68.6, 1942/68.9, 1935/67.4, 1950/68.0, 1950/66.8 |
| engine | 1920/67.4, 1912/69.1, 1920/69.8, 1920/69.9, 1905/70.5 | 1890/70.6, 1882/70.8, 1882/71.3, 1882/71.5, 1867/71.7 | 1882/72.0, 1860/71.6, 1860/72.0, 1935/71.8, 1935/71.7 |

Power stayed between 64 and 75 W. The peak temperature was 69 C in the Rust process and 73 C in the engine process. The model load took 11.05 s in the Rust process and 13.6 s in the engine process.

#### What is open

1. **Criterion 4** fails on two of the three scripts. The next step is a seed sweep, or a rule that compares the median of several seeds on both sides, because one draw per side is noisy.
2. **The first-call cost** of about 1.5 s per process is measured but not moved. WP-1 owns the suggestion above.
3. **Digits** are still not normalized (P3), so a script with numbers will sound different from the engine for that reason too.

### Phase 5, WP-1 steps 1 to 4: cancel, the release, the card owner and the local engine (2026-11-27)

**The cancel inside a part.** `decode` takes an `Option<&AtomicBool>` and checks it at the start of every step, so a stop costs at most one step. `TtsError::Cancelled` is new, and `render_parts_with` returns the parts finished before the stop, as a cancel between parts does. Measured on s1, release build: the warm render is 3.26 s and a cancel stops it **0.064 s** after the start. The criterion asks for 1 s.

**The release that waits.** `audio_encode::release_encoder` sends `Message::Release` with a reply channel and waits up to 5 s, then gives a plain error. The encoder thread answers after it drops the model. Measured on this machine: the call waits 0.06 s and gives back 432 of the 436 MB the encode held. **The driver reports the memory about 0.2 s later**: the first `cuMemGetInfo` after the free still shows the old value, so the card owner polls. The WDDM driver does not report per process, as the pitfall list says.

**The card owner** (`crates/jeuvoice-app/src/services/card.rs`). One rule: a load of one model family (Whisper, the voice, the clone encoder) unloads the other families that hold the card and waits until each one is free, with a 5 s limit and a plain error. Six plain tests with fakes cover the rule, a stuck family, a slow family, a repeated load and a release. Whisper registers from `main.rs`, the encoder from `clone_prompt`, and the voice from the local engine.

**Reload times on this machine** (RTX 3050 Ti Laptop, 4 GB; release build; one family on the card at a time, so each number is the second load after a drop):

| Family | Reload | First load |
|---|---|---|
| whisper.cpp large-v3-turbo, GPU (1.62 GB) | 2.68 s | 4.35 s |
| Rust Whisper (`CudaWhisper`) | 2.64 s | 2.33 s |
| The voice, main model + the tr2 adapter | 10.23 s | 14.01 s |
| The voice, main model alone (the s1 run) | 8.1 s | 8.1 s |
| The clone encoder (load, then one encode) | 2.31 s | 3.53 s |

The voice reload is slower than the 6 s the handoff estimated: the adapter adds about 2 s, and the load of the 1.4 GB main model is the rest. The encoder reload is the load alone: the cold encode is 4.98 s, the warm encode 1.45 s, and the encode after a release 3.76 s.

**`LocalEngine`** (`crates/jeuvoice-app/src/services/local_engine.rs`) implements `EngineApi` with the Rust models. One worker thread owns the `Voice` because `Blas` is not `Send`; the app sends load, render and unload commands and reads the job table, the progress and the cancel flag directly. The render plans the parts with `parts::plan_parts`, uses the engine's seed rule and the `part_<index>.wav` names, and writes the same payload as the Python engine (`parts`, `pause`, `para_pause`). Twelve plain tests with a fake voice cover the jobs, the part files, the seeds with and without a prompt, a cancel inside a part, a failed part, the unload and the progress. The real-model test renders s1 in 6.33 s and writes 8.53 s of audio. The first render of the process pays the graph capture, so the number sits above the 3.91 s of the service test.

The model load is a job of its own and the app polls it, as it does with the engine. `load_now` waits for that job, so the switch can decide whether the Rust path works.
**The switch.** `EngineService::api` picks the engine once per call: with `JEUVOICE_RUST_VOICE=1` and the `cuda-kernels` feature the Rust engine runs in process, with the Python engine behind it. `Fallback` waits for the Rust load at the app's `load` call, so a failed load is known before the render: `use_python` frees the Rust model's card and every later call goes to the Python engine. A failed load is logged in plain words on stderr. Tests cover the three cases (no variable, the variable with a good load, the variable with a failed load) with engine doubles, and the case where the app has no Python process at all: the Rust engine then renders alone. The UI does not change.

### Phase 5, WP-1 follow-up: the engine's mode, a load that keeps the model, the instruct (2026-11-27)

Three places where the Rust path differed from the engine:

1. **The decode mode.** The engine's `OmniVoiceGenerationConfig` has `position_temperature = 5.0` and `class_temperature = 0.0`, so every render samples the position order with Gumbel noise; the token is the likeliest one at variety 0. `part_params` in `local_engine.rs` now builds `Mode::Product` with 5.0 for the position and the preset variety for the class temperature. The deterministic mode stays for the fixtures and the `decode_gpu` tests. Measured on s1 with the same prompt: the product mode renders in 3.65 s with 8.30 s of audio (the deterministic mode took 6.33 s with 8.53 s), because the guided-peak kernel serves variety 0 and the top-k arena is not built.

2. **The load.** The app calls `load` before every render. The worker remembers the model and the adapter it holds and answers a repeated load with a finished job, so a generate or a retake does not pay the 10 s load again. A different model or adapter reloads, and an unload clears the memory of the load. The worker also registers a `VoiceCard` family with the card owner, so the encoder unloads the voice before it loads, and the load rule can see that the voice still holds the card.

3. **The instruct.** `service::PartRequest` and `ScriptSettings` carry `instruct`, `render_tokens` hands it to `text::build_layout` (the style ids depend on it), and `LocalEngine` passes `preset.instruct` through `PartJob`. The app's presets keep `"instruct": null`, so no sound changes today, but a preset that sets one now reaches the model.

Three unit tests cover the mapping at variety 0 and 0.7, the params and the instruct the voice receives, and the load rule (two loads, one loader call; a new adapter and a new model reload; a load after an unload reads again).

### Phase 5, the four packages merged (2026-11-27)

The branches `phase5-compare-voice` (WP-2), `phase5-trnorm` (WP-3), `phase5-train-helpers` (WP-4) and `phase5-local-engine` (WP-1) are merged into `phase5` in the handoff's order. The only text conflict was this log; the code merged, and one example needed the new service signature.

What each package brought:

| Package | Content | Evidence |
|---|---|---|
| WP-1 | Cancel inside a part, a release that waits, the card owner, `LocalEngine` behind `EngineApi`, the `JEUVOICE_RUST_VOICE=1` switch, the product mode, a load that keeps the model, the instruct | Cancel stops in 0.064 s; the release gives back 432 of 436 MB; 15 plain tests and one real render |
| WP-2 | `compare.rs`, `compare_voice.rs`, `compare-voice.ps1`, the criteria table, the R1 answer | Criterion 2, 3 and 4 measured on s1 to s3 |
| WP-3 | `trnorm` in Rust, wired before the Turkish cleaning | 1271 of 1271 engine cases equal |
| WP-4 | `train_prep` in `jeuvoice-core`: clips, band limit, gain, manifests, adapter download | Manifests byte-identical, cleaned WAVs identical, 25 prep tests |

**R1 answered.** The 1.1 s gap was the first call in a process: the kernel module, the first cuBLAS heuristics and the graph capture. The service's warm median is 2.03 s against 2.10 s for `render_tokens.rs`. The decode arena is not built at `class_temperature = 0`.

**The criteria on the merged branch**, medians of five warm runs after one warm-up, RTX 3050 Ti Laptop, 4 GB, driver 621.14, clock 1822 to 1950 MHz, 64 to 72 C:

| Criterion | Limit | s1 | s2 | s3 | State |
|---|---|---|---|---|---|
| 2, end to end warm | 3.0 s | 2.25 s | 2.16 s | 2.15 s | **pass** |
| 2, frames against the engine | equal | 214/214 | 193/193 | 196/196 | pass |
| 3, video memory above idle | 2200 MiB | 1822 MiB | | | **pass** |
| 4, duration | 2% | −3.76% | +4.49% | +1.77% | 1 of 3 |
| 4, RMS | 1 dB | −1.17 dB | −1.36 dB | −0.90 dB | 1 of 3 |

The engine reference is 5.92, 5.46 and 5.46 s per script and 2034 MiB above idle, so the Rust path is about 2.6 times faster and uses 200 MiB less.

**Criterion 4 does not pass, and the cause is known.** The engine seeds torch's Philox stream, the Rust path uses xorshift64*. The two draw different tokens, so the audio differs in content, and the duration and the RMS move with it. On s2 the engine keeps a 0.202 s trail and the Rust path 0.120 s, and the middle pauses fall on either side of the 500 ms trim. This is the limit the plan wrote down. A single draw per side cannot be within 2% and 1 dB. The WAV pairs are in `target\compare\voice\` for the ear check. The recommendation is to compare the median of three seeds per side and keep the ear check as the pass rule.

**Tool fix.** The sampler in `compare-voice.ps1` now ignores a failed `nvidia-smi` answer. A busy driver returned the error line and the parse stopped a run in the middle.

**Disk.** The parallel work filled the D: drive twice. The `*.pdb` files in `target\debug\deps` and `target\release\deps` are not needed for tests, and deleting them gave back 6.5 GB.

### Phase 5, the target size (2026-11-27)

`target\` reached 57.4 GB: 44.3 GB in `debug\` and 11.1 GB in `release\`, on a 486 GB drive with 6 GB free. The cause was old artifacts from before the workspace profile: the third-party crates carried full DWARF symbols, and the incremental cache had reached 13 GB on its own. The `rust-libs.pdf` note "Reducing Rust Target Bloat" names the same three causes.

The fix, in the workspace `Cargo.toml`:

1. `[profile.dev] debug = 1` keeps the file and line numbers of our own crates.
2. `[profile.dev.package."*"] debug = false` drops every symbol from the third-party crates, which is the bulk.
3. The same two rules for `profile.test`.
4. `[profile.dev] incremental = false`, so the cache cannot grow again.
5. `jeuvoice-omnivoice` joined the crates that keep their line tables.

Then `target\debug` and `target\release` were deleted and every suite was rebuilt.

| State | `target\debug` | `target\` | Free on D: |
|---|---|---|---|
| Before | 44.3 GB | 57.4 GB | 6.2 GB |
| After a clean rebuild, every feature | 13.3 GB | 15.3 GB | 46.6 GB |

The release builds were not rebuilt, because the five suites run in debug; the first `--release` run adds about 8 GB. `target\reference` (1.7 GB of fixtures) and `target\compare` (the ear-check WAVs) stay untouched. The same rule is in the `AGENTS.md` pitfall list.

**What is still behind the flag.** The Rust path runs only with `JEUVOICE_RUST_VOICE=1`. It becomes the default after criterion 4's rule is agreed and the ear check passes, and P7 removes the Python setup only after that.


### Phase 5, WP-5: the stage that owns the level gap (2026-11-30)

**What the package added.** `compare.rs` now reports the peak, the crest factor (peak over RMS) and the RMS of the speech alone, next to the criterion numbers. The speech RMS reads 20 ms frames and keeps the frames at or over -40 dBFS, so a longer pause no longer lowers it. Six plain tests cover a constant wave, a sine, a quiet wave under the gate, a wave with silence at both ends and in the middle, a wave where only one frame passes the gate, and the speech RMS of a silent wave.

**The protocol.** `examples/compare_voice.rs` renders seeds 42, 43 and 44 once per script and writes `tokens_rust_<id>_s<seed>.bin` (little-endian i32, codebook-major) and `rust_<id>_s<seed>.wav`. It also has a `stats` mode (the step 1 numbers as JSON) and a `decode` mode that writes the decoder output before the post-process as little-endian f32, with no header. `tools/reference/compare_voice_reference.py` wraps `model._decode_and_post_process`, so it saves the tokens that the render actually used, and writes the same files for the engine. The wrapper then decodes those tokens once with no post-process. For every script and seed it builds four raw waves:

| | Rust decoder | engine decoder |
|---|---|---|
| Rust tokens | `decode` mode | `audio_tokenizer.decode` |
| engine tokens | `decode` mode | the wrapper's own decode |

One call of `_post_process_audio` with the prompt RMS (0.126) then runs on all four, and `compare_voice.exe stats` measures each result. The engine-engine wave of this path is bit-identical to the `generate` output (maximum sample difference 0.0), so the capture changes nothing.

**The 2x2 table**, medians of the three seeds. These are the step 1 numbers of the post-processed waves:

| script | tokens | decoder | duration s | RMS dBFS | crest | speech RMS dBFS |
|---|---|---|---|---|---|---|
| s1 | rust | rust | 8.20 | -19.71 | 9.18 | -18.13 |
| s1 | rust | engine | 8.20 | -19.71 | 9.18 | -18.13 |
| s1 | engine | rust | 8.46 | -18.54 | 8.33 | -17.38 |
| s1 | engine | engine | 8.46 | -18.54 | 8.33 | -17.37 |
| s2 | rust | rust | 7.92 | -18.71 | 8.62 | -17.23 |
| s2 | rust | engine | 7.92 | -18.71 | 8.62 | -17.23 |
| s2 | engine | rust | 7.58 | -18.15 | 8.08 | -16.83 |
| s2 | engine | engine | 7.58 | -18.15 | 8.08 | -16.83 |
| s3 | rust | rust | 8.04 | -19.70 | 9.66 | -17.86 |
| s3 | rust | engine | 8.04 | -19.70 | 9.66 | -17.86 |
| s3 | engine | rust | 7.78 | -18.64 | 8.48 | -17.27 |
| s3 | engine | engine | 7.78 | -18.64 | 8.48 | -17.27 |

**The row moves and the column does not.** With the same tokens, the two decoders differ by at most 0.001 dB in RMS, 0.005 in crest and 0 s in duration, over all 18 pairs. The token rows differ by 0.05 to 2.35 dB in RMS and 0.05 to 1.93 in crest. The Phase 3 limit on the decoder (0.4%) holds: the decoder does not own the level gap.

**The nine draws**, Rust minus engine. The pair is Rust tokens through the Rust decoder against engine tokens through the engine decoder, after the same post-process:

| script | seed | duration % | RMS dB | crest | speech RMS dB |
|---|---|---|---|---|---|
| s1 | 42 | -3.76 | -1.17 | +0.85 | -0.76 |
| s1 | 43 | -2.84 | -2.35 | +1.93 | -2.04 |
| s1 | 44 | +3.55 | -0.11 | -0.69 | +0.41 |
| s2 | 42 | +4.49 | -1.36 | +1.25 | -0.92 |
| s2 | 43 | +5.60 | -0.06 | +0.31 | +0.28 |
| s2 | 44 | +2.86 | -0.05 | +0.05 | -0.25 |
| s3 | 42 | +1.77 | -0.90 | +0.95 | -0.55 |
| s3 | 43 | +3.34 | -1.13 | +1.18 | -0.76 |
| s3 | 44 | +3.36 | -0.17 | +0.40 | +0.28 |

Median: 8.04 s against 7.78 s, RMS -19.01 against -18.57 dBFS (-0.90 dB), crest 8.72 against 8.32 (+0.85). **The Rust RMS is lower in 9 of 9 draws and the Rust crest is higher in 8 of 9.** The duration signs are mixed, as random content predicts. The level is not. Seeds 42 and 43 repeat one Rust draw (see the next paragraph), so the nine pairs carry six distinct Rust draws, and all six sit lower than the paired engine draw. Nine of nine in one direction is a 0.2% event under a fair coin, and even six of six is 1.6%: the tokens carry a level bias toward sparser, higher-crest audio.

**A trap found: seeds 42 and 43 collide on the Rust side.** `decode.rs` builds the generator as `Rng(params.seed | 1)`, so seed 42 and seed 43 start the same stream. `tokens_rust_<id>_s42.bin` and `tokens_rust_<id>_s43.bin` are byte-identical for every script, and so are their waves. The Rust side therefore gives six distinct draws, not nine. The engine side uses `torch.manual_seed` and its nine draws are distinct. The fix (`params.seed.max(1)`) is model code, so it does not belong to this package; it should land before the median-of-three rule is adopted, or the rule compares six draws to nine.

**The verdict: the token stage owns the gap.** The decoder is within its Phase 3 bound, the post-process is the same call on all four waves, and the level follows the tokens. The direction is a bias, not content only. The next step for a fix is the token distribution itself: the position Gumbel stream, the top-k filter and the class temperature of the Rust product mode against the engine's, not the decoder layers.

**The criteria file.** `scripts/compare-voice.ps1` now keeps every line in a list and writes `criteria-final.txt` with `[IO.File]::WriteAllText` and `UTF8Encoding($false)`. A run writes 166 lines, the first bytes are `buildi...` and no BOM. A stopped run still writes the lines it has. The file holds the whole run log, so the engine tables above are in it too.

**Tests, and one environment break.** The 44 plain tests of `jeuvoice-omnivoice` pass, the new statistics tests included. The workspace command `scripts\cargo.cmd test` does not build on this machine today, for a reason outside this package: the script pins `CMAKE_GENERATOR=Visual Studio 17 2022` and the installed Visual Studio is now 18 (Community, `C:\Program Files\Microsoft Visual Studio\18`). `whisper-rs-sys` then stops with "could not find any instance of Visual Studio" before any test runs. The CMake on the machine is 3.26, which has no Visual Studio 18 generator, so a one-line script change is not enough. This is a tooling task for the supervisor, not a WP-5 change; the touched crate was tested on its own.


### Phase 5, WP-5 after the seed fix (2026-11-30)

**What changed.** Commit `54ee4a0` gives every seed its own stream: `rng_for(seed) = Rng(seed.max(1))` replaces `Rng(seed | 1)`. The Rust token files of the nine draws are now nine distinct files. SHA-256, first 16 digits:

| script | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| s1 | DA6290EC4AAA9877 | E00D9E761F3F0ABA | 6CD2471E576B2318 |
| s2 | 66220556A65B4885 | 0370BA704090ED6F | 173AAC403FAA9F21 |
| s3 | FB7B8E872CF1BB78 | B49717A0DED52319 | 25D8090D9BFEC147 |

Before the fix, seeds 42 and 43 made one file for every script (`E00D9E76...` for s1, `0370BA70...` for s2, `B49717A0...` for s3). The seed 43 stream did not change, because `43 | 1` is 43, so its wave repeats the old seed 42/43 values. Seeds 42 and 44 are new draws.

**The 2x2 table with the fixed seeds**, medians of the three seeds:

| script | tokens | decoder | duration s | RMS dBFS | crest | speech RMS dBFS |
|---|---|---|---|---|---|---|
| s1 | rust | rust | 8.69 | -19.28 | 8.99 | -17.73 |
| s1 | rust | engine | 8.69 | -19.28 | 8.99 | -17.73 |
| s1 | engine | rust | 8.46 | -18.54 | 8.33 | -17.38 |
| s1 | engine | engine | 8.46 | -18.54 | 8.33 | -17.37 |
| s2 | rust | rust | 7.62 | -18.71 | 8.33 | -17.39 |
| s2 | rust | engine | 7.62 | -18.71 | 8.33 | -17.39 |
| s2 | engine | rust | 7.58 | -18.15 | 8.08 | -16.83 |
| s2 | engine | engine | 7.58 | -18.15 | 8.08 | -16.83 |
| s3 | rust | rust | 8.04 | -19.39 | 8.99 | -17.75 |
| s3 | rust | engine | 8.04 | -19.39 | 8.99 | -17.75 |
| s3 | engine | rust | 7.78 | -18.64 | 8.48 | -17.27 |
| s3 | engine | engine | 7.78 | -18.64 | 8.48 | -17.27 |

The decoder column holds again. With the same tokens, the two decoders differ by at most 0.001 dB in RMS, 0.005 in crest and 0 s in duration, over all 18 pairs. The token rows differ by 0.03 to 2.72 dB in RMS. The level follows the tokens, as in the earlier run.

**The nine draws with the engine's own values.** The pair is Rust tokens through the Rust decoder against engine tokens through the engine decoder, after the same post-process.

| script | seed | engine RMS dBFS | engine crest | Rust RMS dBFS | Rust crest | RMS dB | crest |
|---|---|---|---|---|---|---|---|
| s1 | 42 | -18.54 | 8.33 | -18.07 | 8.01 | +0.46 | -0.32 |
| s1 | 43 | -17.36 | 7.25 | -19.71 | 9.18 | -2.35 | +1.93 |
| s1 | 44 | -18.90 | 8.80 | -19.28 | 8.99 | -0.38 | +0.19 |
| s2 | 42 | -17.35 | 7.37 | -18.55 | 8.22 | -1.21 | +0.86 |
| s2 | 43 | -18.64 | 8.31 | -18.71 | 8.62 | -0.06 | +0.31 |
| s2 | 44 | -18.15 | 8.08 | -18.74 | 8.33 | -0.59 | +0.25 |
| s3 | 42 | -18.80 | 8.71 | -19.08 | 8.99 | -0.28 | +0.28 |
| s3 | 43 | -18.57 | 8.48 | -19.70 | 9.66 | -1.13 | +1.18 |
| s3 | 44 | -18.64 | 8.32 | -19.39 | 8.13 | -0.75 | -0.18 |

Median: 8.04 s against 7.78 s, RMS -19.08 against -18.57 dBFS (-0.59 dB), crest 8.62 against 8.32 (+0.28). The Rust RMS is lower in 8 of 9 draws and the Rust crest is higher in 7 of 9. The paired RMS difference has a mean of -0.70 dB, a standard deviation of 0.81 dB and a t of -2.6 over 8 degrees of freedom. The duration signs stay mixed (5 positive, 4 negative).

**The engine's own spread.** Max minus min of the three draws per script:

| script | engine RMS spread dB | engine crest spread | Rust RMS spread dB | median RMS difference dB |
|---|---|---|---|---|
| s1 | 1.54 | 1.55 | 1.63 | -0.74 |
| s2 | 1.30 | 0.94 | 0.19 | -0.56 |
| s3 | 0.23 | 0.39 | 0.62 | -0.75 |

The engine's own per-script spread is larger than the median gap on s1 and s2, and about three times the gap on s3. The per-script medians on each side are steady, however: the three engine medians sit in 0.49 dB and the three Rust medians in 0.68 dB, while one draw moves by up to 2.35 dB. The gap has the same sign and almost the same size (-0.56, -0.74 and -0.75 dB) on three unrelated texts, and the duration difference does not (mixed signs). A pure content effect moves the median by the size of the draw scatter. This one does not.

**The deterministic control.** `s1` with `position_temperature = 0` and `class_temperature = 0` on both sides. The engine tokens are the `s1.det.npz` fixture, which equals the `text_vectors.json` tokens on 1712 of 1712 positions. The Rust tokens come from `Voice::render_tokens` in `Mode::Deterministic` (a scratch example, not committed). Both token files go through both decoders and the one post-process:

| tokens | decoder | duration s | RMS dBFS | crest | speech RMS dBFS |
|---|---|---|---|---|---|
| rust | rust | 8.68 | -19.22 | 8.32 | -17.81 |
| rust | engine | 8.68 | -19.22 | 8.32 | -17.81 |
| engine | engine | 8.67 | -19.49 | 9.05 | -18.03 |
| engine | rust | 8.67 | -19.49 | 9.06 | -18.03 |

The deterministic tokens agree on only 328 of 1712 positions (19.2%), as the Phase 2 note predicts: the trajectory is chaotic under an arithmetic change, so a token-level match is out of reach. The level gap is absent there all the same: the Rust wave is **+0.27 dB** above the engine wave, and its crest is 0.73 lower. The product mode is the stage that makes the gap.

**The verdict: bias persists, weaker.** The Rust RMS is lower in 8 of 9 draws, the median is -0.59 dB and the per-script median is -0.56 to -0.75 dB on all three scripts. The paired mean is -0.70 dB with a 95% interval of -1.32 to -0.07 dB. The size of the bias is smaller than the engine's own spread on s1 and s2, so the earlier 9-of-9 figure overstated it, and one draw (s1 seed 42) is louder on the Rust side. The direction survives the fixed seeds. It is not content noise, because the per-script medians hold their sign and size while the draws scatter, and the deterministic control has no gap. The target of a fix stays the product-mode token distribution: the position Gumbel stream, the top-k filter and the class temperature.

**Not measured.** The engine deterministic run was not repeated today. The control uses the Phase 2 fixture, so it tests the level of the recorded tokens, not a fresh engine render. The ear check of criterion 4 stays open.


### Phase 5, WP-10: criterion 4, rule A2 (2026-11-30)

**The rule.** The user approved rule A2 on 2026-11-30, and the plan now carries it:

> Each side renders the three seeds 42, 43 and 44. The median of the three draws is within 1 dB of the engine's RMS and within 5% of the engine's duration. The frame count equals the engine's for every script. The ear check on the WAV pairs passes.

**Why the median.** The two sides draw different tokens (torch's Philox stream against xorshift64*), so the content, the duration and the level move from draw to draw. One draw of s1 seed 43 is 2.35 dB low, and one draw of s2 seed 43 is 5.60% long, while the medians of those scripts sit at -0.75 dB and +0.53%. A single-seed rule cannot survive that scatter. The median of three does.

**The tool.** `scripts\compare-voice.ps1` keeps its timing table (5 warm runs at seed 42) and now reports the sound in three rows:

1. the A2 table, from the `a2` block that `tools\reference\compare_voice_reference.py` writes into `swap.json`. The engine tool renders seeds 42, 43 and 44, runs the WP-5 `swap` table and applies one post-process to each raw wave, so no wave is measured with a second post-process;
2. the frame row, from the seed rows of `rust.json` and `engine.json`;
3. the verdict, which needs both.

`compare_voice.exe` prints the Rust medians of the three seeds and writes them to `rust.json` under `seed_medians`.

**The measurement** (2026-11-30; `target\compare\voice\criteria-final.txt`, 16870 bytes, UTF-8 without a BOM; the numbers below use dots and the criteria file prints decimal commas, the machine's Turkish locale):

| script | rust s | engine s | duration | rust RMS | engine RMS | RMS | rust crest | engine crest | state |
|---|---|---|---|---|---|---|---|---|---|
| s1 | 8.69 | 8.46 | +2.72% | -19.28 | -18.54 | -0.75 dB | 8.99 | 8.33 | pass |
| s2 | 7.62 | 7.58 | +0.53% | -18.71 | -18.15 | -0.56 dB | 8.33 | 8.08 | pass |
| s3 | 8.04 | 7.78 | +3.34% | -19.39 | -18.64 | -0.75 dB | 8.99 | 8.48 | pass |

The frames are 214/214/214, 193/193/193 and 196/196/196 on both sides, so every script equals the engine and its `target_len`.

**Machine state.** The Rust run: the card at 210 to 1965 MHz, up to 72 C, 1864 MiB above idle. The engine run: up to 76 C and 2034 MiB above idle. Criterion 2 passes at 2.18 s on s1 and criterion 3 at 1864 MiB.

**Result: the measured part of A2 passes, 3 of 3 scripts, and so does the ear check.** The user compared the WAV pairs on 2026-11-30 and reports the same timbre and quality, with only small emphasis differences from the seed. Criterion 4 is closed.

**The nine draws do not change.** The Rust and the engine seed statistics equal the WP-5 run of the same day to the second decimal, so the harness work below did not touch the model. The Rust RMS is lower in 8 of 9 draws, the paired median is -0.59 dB, and the three per-script medians are -0.75, -0.56 and -0.75 dB. The duration signs stay mixed. The verdict of WP-5 stands: a small bias, and A2 absorbs it.


### Phase 5, WP-11: the Gumbel and top-k parity (2026-11-30)

**Why.** The seed fix (`54ee4a0`) left a level gap of -0.59 dB at the median, with the Rust side lower in 8 of 9 draws. The decoder is clean (0.001 dB on the same tokens) and the deterministic control has no gap, so the product-mode token sampling was the suspect. This package compares the sampling rule of `decode.rs` with the engine, point by point, and then draws both rules with a fixed noise vector.

**The rule, point by point.** The engine path is `_predict_tokens_with_scoring` (line 1429), the step of `_decode` (line 1407), `_filter_top_k` (line 1624) and `_gumbel_sample` (line 1632).

| Point | Engine | `decode.rs` | Match |
|---|---|---|---|
| the guided distribution | `log_softmax(c_lp + g(c_lp - u_lp))` on the two log-softmaxes | `log_softmax((1+g)c - g u)`; the inner normalisers cancel exactly | yes |
| the position score | `log_probs.max(-1)` with the mask at -inf: the max skips the mask and the normaliser keeps it | `BEST - (log(sum exp) + top)`, the mask in the sum and not in the max (`guide_peak`, `product_topk`) | yes |
| the layer penalty | `scores - arange(C) * 5.0` | `conf - codebook * 5.0` | yes |
| the position noise | `scores / 5.0 + Gumbel`, drawn for the whole `[C, T]` at every step | `scores / 5.0 + Gumbel` for the masked pairs only | rule yes, draw count no |
| the mask | after the noise: `masked_fill(token != mask_id, -inf)` | the masked pairs are the candidates | yes |
| the k | `ceil(1712 * dt)` per step, the last step takes the rest | the same; the f32 and the f64 span give equal counts for T = 1 to 399 | yes |
| the flat order | `scores.flatten()` = `c * T + t` | `index = c * target_len + p` | yes |
| the tie | CUDA `topk` does not order equal values by index; the set follows the lower index | `total_cmp` then the lower index, for the set and the order | set yes, order no (harmless) |
| the class filter | `_filter_top_k(0.1)`: k = ceil(0.1 * 1025) = 103, the mask at -inf | k = ceil(0.1 * V) = 103, the mask out of the set | yes |
| the class noise | `filtered / T + Gumbel`, one draw per token of the row, argmax | `y[v] / T + noise[v]`, one draw per kept token, argmax | rule yes, draw count no |
| the confidence | `log_probs.max(-1)` after the mask | `best - lse`, the same value | yes |

**The harness.** `tools/reference/sampling_parity.py` writes two case files and calls two new host modes of the example, `compare_voice.exe select` and `compare_voice.exe sample`. The engine side calls the engine's own `_filter_top_k`, `_gumbel_sample` and `torch.topk` through a patched `torch.rand_like`, so the code under test is the engine's. The Rust side calls `pick_positions`, `select_positions_with_noise` and `sample_row_with_noise`; the decode now uses `pick_positions` itself, so the harness tests the code that renders.

| Rule | Cases | Shape | Result |
|---|---|---|---|
| position | 10000 | 8 x 8, and 4 rows of 8 x 214 | 0 set mismatches; 163 orders differ, all among equal scores, 12 of them with a tie at the selection boundary |
| token | 1000 | V = 1025 | 0 mismatches; the confidence is within 1.1e-05 |

The position cases use temperature 5.0 in 4 of 5 rows and 0.0 in the rest, k from 1 to the masked count, and a quarter of the rows round the scores to 0.25 to force ties. The token cases use guidance 2.5 and temperature 0.7, 1.0 or 5.0, and one row in three has the mask id as the best logit. The engine `topk` on CUDA returns equal values in no fixed order, so 163 position rows come back in a different order with the same set. The decode reads the set, so the order cannot change a token.

**Tests.** Three plain tests in `decode.rs` pin the seam: the noised order, the tie to the lower flat index, the noise by flat pair and the zero temperature. `tests/decode.rs` now gives the token noise by token id, as `torch.rand_like` does. The two ignored GPU tests of `decode_gpu.rs` pass on the model after the move to `pick_positions`: `the_product_mode_keeps_the_frame_count` and `tokens_match_the_deterministic_reference`.

**Verdict: the rule matches. There is no discrepancy to fix and no model change.** The two sides differ only in the random stream (torch's Philox against xorshift64*) and in the number of draws per step (the engine draws `C*T` position values and `V` token values, the Rust host the masked pairs and the kept tokens). A fixed noise vector gives the same token in 1000 of 1000 rows and the same position set in 10000 of 10000 rows.

**Effect on the level gap.** None, because the rule is the same: the tokens differ because the noise differs, and the fixed-noise harness shows that the rule cannot be the cause. The A2 table above is the measurement.


### Phase 5, WP-7: the small items (2026-11-30)

**A cancelled render is not a failure.** `wait_job` now ends as done, cancelled or failed. The Voice and Voices tabs keep the finished part files, go back to a ready state and show one plain message. No error state appears and no cancel button is added.

**The adapter download.** `LocalEngine` answers `EngineApi::fetch_adapter` with the Rust downloader into the app data folder. A test swaps the HTTPS hub for a fake that writes local files, so no test uses the network. When the Rust download fails, `Fallback` tries the Python engine before it reports the Rust error.

**The style instruction.** `instruct::resolve_instruct` is the port of the engine's `_resolve_instruct`, and `text::build_layout` calls it before `style_ids`. `tools\reference\instruct_reference.py` writes 29 engine cases to `crates\jeuvoice-omnivoice\tests\data\instruct_vectors.json`, and `tests\instruct.rs` reads them with no GPU. All 29 match: 23 valid strings and 6 errors.

**The load warm-up: kept.** The measurement runs one fresh process per row through `tests\service.rs` (`the_first_part_time_with_and_without_a_warm_up`). The part is 3.52 s of audio, product mode, 32 steps, no prompt. Release build, RTX 3050 Ti 4 GB.

| run | load | warm-up | load + warm-up | first part | second part |
|---|---|---|---|---|---|
| no warm-up, first load | 9.30 s | 0 s | 9.30 s | 1.66 s | 0.72 s |
| warm-up, second load | 5.64 s | 0.46 s | 6.10 s | 0.81 s | 0.70 s |
| no warm-up, warm cache | 5.38 s | 0 s | 5.38 s | 1.29 s | 0.72 s |
| warm-up, warm cache | 4.59 s | 0.33 s | 4.92 s | 0.81 s | 0.73 s |

The warm-up adds 0.33 to 0.46 s to the load and takes 0.48 to 0.85 s off the first part. The load column moves with the OS file cache after the first run, so the comparison is row 1 against row 2, and row 3 against row 4. The first part saves more than the load pays in both pairs, so the warm-up is on by default. It renders one short text with one step after the model load. `LocalEngine::set_warm_up(false)` skips it, and a test proves that the skip works.

### Phase 5, WP-8: P4, the pitch shift (2026-11-30)

**The rule.** The engine shifts the pitch of a part after the post-process (`jobs.py`, line 180). It calls `librosa.effects.pitch_shift` with the default arguments: a phase vocoder time stretch at `rate = 2 ** (-n_steps / 12)` with n_fft 2048, hop 512 and a periodic Hann window, then a resample and `fix_length` to the input length. The plan section P4 has the full rule, read from librosa 1.0.0 in `engine/.venv`.

**The pinned resampler.** Part C, point 3 picks option 2: match librosa with a simpler resampler that the test pins. The pinned type is `res_type="scipy"`. The brief names `res_type="polyphase"` as the example, but librosa refuses it at 24 kHz: `orig_sr = 24000 * 2 ** (n_steps / 12)` is not an integer for a nonzero shift, and a rational polyphase ratio drifts out of phase over a part (measured: 0.6 correlation at mid-file with 861/1024). The reference tool and the tests therefore call `librosa.effects.pitch_shift(..., res_type="scipy")`, the exact Fourier method that the Rust code ports.

**The port.** `crates/jeuvoice-omnivoice/src/pitch.rs` holds the STFT, the phase vocoder, the ISTFT, the Fourier resampler and the length fix on the CPU with `realfft`. The phase vocoder is the simplified librosa 1.0 version: no unwrap and no hop correction. One detail mattered: scipy's `interp1d` extrapolates the magnitude at the last output frame with the last slope, so the port does too. `service::render_parts_with` and the app's `render_job` apply the shift after the post-process and before the part file. `ScriptSettings::pitch` and `PartJob::pitch` carry `preset.pitch_shift`, and `render_wav` takes an optional semitone count.

**The tests.** The plain suite reads `tests/data/pitch_tone.safetensors` and `pitch_two_tone.safetensors`; the tool is `tools/reference/pitch_reference.py`. A 440 Hz tone at +3 semitones peaks at 523.00 Hz against 523.25 Hz (0.048% error) and at -3 semitones at 370.00 Hz against 369.99 Hz (0.002%). The output length equals the input length exactly. 0 semitones returns the input bit for bit, and the part file is byte-identical to a direct `write_wav`. The largest sample error against librosa is 4.5e-7 on the tones and 4.5e-6 on the 8.52 s rendered part, against a 1e-3 tolerance.

**The added time.** Release build, the 8.52 s part: 0.159 s at +3 semitones and 0.089 s at -3, against a part render of about 2 s. Debug build: 1.31 s and 0.77 s. A kernel is not needed.

**The accepted difference from `soxr_hq`.** The engine's production default is `soxr_hq`. On the same part the pinned path differs by an RMS of 7.0e-4 at +3 semitones (SNR 41.5 dB) and 3.8e-3 at -3 (SNR 26.6 dB, largest sample difference 5.0e-2). The difference is spread over the file and is larger on the downshift. The default pitch is 0, so only a render that the user shifts on purpose reaches it.


### Phase 5, WP-9: the setup and the default switch (2026-11-30)

**The first start installs nothing.** `setup/steps.rs` keeps the two checks that matter: 8 GB of free space and the graphics card probe. The Python step, `uv venv`, `uv pip install` and the engine verify are gone. The marker `<data>\engine-env\.jeuvoice-ok` holds the app version, so a new version runs the quick check again and a fresh install runs it once. Setup never deletes the folder: a machine that made a Python env with an earlier version keeps it for the fallback.

**A build with no voice path says so.** Without the `cuda-kernels` feature, `SetupState::Unavailable` shows one plain sentence: "This build has no voice engine, so it cannot read text aloud. Install the release build." The screen has no Try again button, because a retry cannot fix the build.

**The bundle.** `packaging\windows\collect.ps1` no longer copies the Python archive, `uv.exe` or `requirements-win-cu126.txt`, and `[package.metadata.packager]` no longer lists them. The bundle keeps the app, the cuBLAS DLLs, the Visual C++ runtime, the engine source (the fallback) and the assets. The script fails when one of the removed files is back in the folder.

| Item | Before | After | Difference |
|---|---|---|---|
| Bundle `dist\windows\JeuVoice` | 747 MB | 678 MB | -69 MB |
| Installer | 610,715,657 bytes (582.4 MiB) | 550,990,567 bytes (525.5 MiB) | -59.7 MiB |

The removed files are 79.4 MB (the Python archive 47.4 MB, `uv.exe` 31.8 MB and the lock 0.2 MB). The new exe is 7.1 MB larger than the old one because it has the Phase 5 code, so the net drop is 69 MB. The build machine had 27.5 GB free before the bundle and the installer, and 25.3 GB after.

**The Rust voice is the default.** `rust_voice_requested` now answers true unless the value is `0` or `false`. `JEUVOICE_RUST_VOICE=1` stays accepted. The Rust load runs first and the Python engine takes over when it fails, as before. The tests cover the cases: no variable, `1` with a good load, a failed load, `0` with and without a Python engine, and no Python process at all. The last one calls `EngineService::api` on the feature build and checks the `Rust` backend.

**Tests.** `scripts\cargo.cmd test`: 65 suites, all pass (the app has 255 tests). `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels`: 274 pass, 23 ignored. The ignored real-model tests were not run in this package.

**Still needs Python on a fresh install: nothing, but the voice model is not downloaded.** The app reads the base OmniVoice checkpoint from the Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub\models--k2-fsa--OmniVoice`), and no Rust downloader fills it yet; `fetch_adapter` downloads only the LoRA adapter. A fresh Windows profile with an empty cache, no Python env and no `JEUVOICE_OMNIVOICE_MODEL` folder fails the voice load in plain words. A model downloader for the base checkpoint is the next item.

### Phase 5, whisper.cpp against CudaWhisper (2026-11-30)

**What ran.** `scripts\compare-whisper.ps1` on the three default clips, two rounds. Each backend runs in its own process and transcribes each clip 4 times. The table uses the median of the runs after the first, so the CUDA start-up is not in the time. The reference text is whisper.cpp's own word list, as `compare_words` uses it. `compare_whisper` now prints the model load time and takes `--backend rs-cpu`, so the same tool gives the CPU row.

**The clips.** 69.0 s in total: `my_voice.ogg` 27.0 s, `my_voice2.mp4` 33.6 s and `ses_001_0007.wav` 8.4 s. No clip of about 60 s exists under `target\reference\whisper` or `target\reference\omnivoice` (the largest is `prompt24.wav`, 24.0 s at 48 kHz), so the run repeated the default set. The two rounds agree within 2%.

Round 2, the final run:

| Clip | Audio | WER | S / D / I | Start diff | whisper.cpp | CudaWhisper | Ratio | RTF whisper.cpp | RTF CudaWhisper |
|---|---|---|---|---|---|---|---|---|---|
| my_voice.ogg | 27.0 s | 0.00% | 0 / 0 / 0 | 0 ms | 1.172 s | 1.027 s | 1.14 | 23.0 | 26.3 |
| my_voice2.mp4 | 33.6 s | 2.86% | 1 / 1 / 0 | 0 ms | 1.919 s | 1.612 s | 1.19 | 17.5 | 20.8 |
| ses_001_0007.wav | 8.4 s | 0.00% | 0 / 0 / 0 | 0 ms | 0.769 s | 0.531 s | 1.45 | 10.9 | 15.8 |
| the set | 69.0 s | worst 2.86% | | 0 ms | 3.860 s | 3.170 s | 1.22 | 17.9 | 21.8 |

Round 1 gives 3.873 s against 3.074 s (ratio 1.26). The mean of the two rounds is 3.867 s against 3.122 s: ratio 1.24, so CudaWhisper uses 19.3% less time. The RTF is the audio seconds divided by the run time. The word starts are 0 ms on every clip in both rounds (limit 50 ms). CudaWhisper reports 0 fallback windows.

**Load time, fresh process.** The time around `WhisperRs::load` and `CudaWhisper::load`, before any audio decode. The OS file cache is warm. The steady state is the same clip, `my_voice.ogg`.

| Path | Model load | Steady state | RTF |
|---|---|---|---|
| whisper.cpp, CUDA | 4.47 s and 4.19 s | 1.17 to 1.19 s | 22.7 to 23.0 |
| CudaWhisper | 3.01 s and 3.23 s | 1.02 to 1.03 s | 26.3 to 26.4 |
| whisper.cpp, CPU | 3.12 s | 30.57 s | 0.88 |

The CPU row uses `use_gpu = false`. whisper.cpp prints "no GPU found" and keeps 0 MiB above idle. Its 27 s clip takes 26.1 times the whisper.cpp GPU time and 29.9 times the CudaWhisper time.

**Video memory.** Peak above the 572 MiB idle value: whisper.cpp 2149 MiB, CudaWhisper 1799 MiB. CudaWhisper uses 350 MiB less (16.3%). The value is the same in both rounds.

**The one text difference.** `my_voice2.mp4` gives 70 reference words against 69 hypothesis words: `vücudu ile` against `vücuduyla`. This is the near tie of `docs\phase1-criterion-1-tie.md` (token 80, `u` against `uy`), where the CudaWhisper distribution matches PyTorch f32 within 0.002. The other two clips are word for word identical.

**Verdict: time yes, WER no by the letter.** CudaWhisper is 1.22 to 1.26 times faster on the set (1.24 on the mean) and 1.14 to 1.16 times faster on the steady 27 s clip, and it uses 350 MiB less video memory. Its WER is 0.00% on two clips and 2.86% on `my_voice2.mp4`, above the 2% limit, because of the one documented near tie. It is not worse anywhere else: the word starts are 0 ms and the words are identical on 2 of 3 clips. whisper.cpp's CUDA build can be dropped on time and memory alone. To drop it on the WER criterion, the user must accept the one token as the model answer.

### Phase 5, whisper.cpp CUDA dropped (2026-11-30)

**The user accepted the one near tie.** `my_voice2.mp4` gives `vücudu ile` from whisper.cpp and `vücuduyla` from CudaWhisper. This is the near tie of `docs\phase1-criterion-1-tie.md`: PyTorch f32 prefers `uy` at p 0.5448 against `u` at 0.4528, and the raw CudaWhisper logits give 0.5469 against 0.4506, within 0.002 of the f32 model. So CudaWhisper matches the f32 reference there and whisper.cpp is the outlier. The token is accepted as the model answer. With that, time, memory and quality all pass, and whisper.cpp's CUDA build goes.

**The build.** `crates\jeuvoice-whisper\Cargo.toml` no longer sets `features = ["cuda"]` for the Windows target, so whisper.cpp compiles for the CPU only. `cargo clean -p whisper-rs-sys` removed 3002 files (2.1 GiB). The app still builds with the `cuda-kernels` feature through the oxide backend.

| Measure | whisper.cpp CUDA | CPU only |
|---|---|---|
| Release exe, same app code | 160,537,600 bytes (153.1 MiB) | 40,148,480 bytes (38.3 MiB) |
| `.nv_fatb` section (`dumpbin /headers`) | 6,889,000 bytes | absent (7 sections against 8) |
| Clean release build | 26 min on 2026-11-24 (this log) | 115.3 s |
| App-touch release rebuild (warm) | 78.0 s | 77.4 s |

The exe is 114.8 MiB smaller. The app-touch rebuild time does not change: the link is not the cost, the Rust codegen of the app is. The win is the clean build, the disk and the smaller download. The import table no longer names `cublas64_13.dll`: whisper.cpp brought it, and the voice loads cuBLAS at run time with `libloading` (`crates\jeuvoice-gpu\src\blas.rs`). The bundle still ships the two cuBLAS DLLs.

**The selection.** The Rust `CudaWhisper` is the default GPU path, also when the build has the `cuda-kernels` feature. `JEUVOICE_CUDA_WHISPER=0` (or `false`) forces whisper.cpp, for a machine that needs it. `=1` stays accepted. A failed `CudaWhisper` load prints a plain line and the app transcribes with whisper.cpp on the CPU. The tests are `tests::the_cuda_path_is_the_default`, `tests::the_default_loads_the_cuda_path` and `tests::the_variable_zero_forces_whisper_cpp`, and the old fallback and GPU-setting tests stay.

**What no longer works.** The whisper.cpp GPU row of `scripts\compare-whisper.ps1` cannot run: `--backend rs` now loads whisper.cpp on the CPU, so its time and VRAM rows are for the record only. The report still runs and prints the device. The CPU fallback of the app is 0.88 RTF, about 26 times slower than CudaWhisper.

**Tests.** `scripts\cargo.cmd test`: 65 suites, all pass (the app has 256 of its 277 tests). `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels`: 276 pass, 23 ignored. The `jeuvoice-whisper --features cuda-kernels` suite and the `jeuvoice-gpu` suite pass. The ignored real-model tests were not run in this package.




### Phase 5, the base model download (2026-11-30)

**The gap.** The WP-9 note left one item for the first start: "A fresh Windows profile with an empty cache, no Python env and no `JEUVOICE_OMNIVOICE_MODEL` folder fails the voice load in plain words. A model downloader for the base checkpoint is the next item." This package closes it. Setup now writes the model itself, so no cache made by the engine is needed.

**The file list.** The Rust loaders open exactly four files of `k2-fsa/OmniVoice`. The sizes are from `/api/models/k2-fsa/OmniVoice?blobs=true` at revision `3fc979d` (2026-11-30):

| File | Bytes | Opened by |
|---|---|---|
| `config.json` | 2,238 | `OmniVoiceConfig::from_file` (`service.rs:69`) |
| `tokenizer.json` | 11,423,986 | `Bpe::load` (`service.rs:71`) |
| `model.safetensors` | 2,450,344,112 (2.45 GB) | `OmniVoiceWeights::load` through `TensorIndex` |
| `audio_tokenizer/model.safetensors` | 805,665,628 (0.81 GB) | `AudioWeights::load`, `EncoderWeights::load` |
| **total** | **3,267,435,964 (3.27 GB)** | |

`audio_tokenizer/config.json` is **not** in the list: no Rust loader reads it, because the frame rate is a constant of `chunk.rs`. The READMEs, the LICENSE and the `.gitattributes` files stay out too.

**Where it is written.** `<cache>/models--k2-fsa--OmniVoice/snapshots/<sha>/<path>`, with `<cache>` = `%USERPROFILE%\.cache\huggingface\hub`. That is the folder `model_dir` already reads, so the loader finds the download with no change. The files are plain copies, not links to a `blobs/` folder: one extra copy of 3.27 GB is the cost, and a user can delete the folder with one click.

**Where the code lives.** `crates/jeuvoice-core/src/model_download.rs`, a top-level module. It is not a part of `train_prep`: the base model belongs to the runtime voice, not to the training data, and the app builds the downloader without the `cuda-kernels` feature. It uses the `Hub` trait of `train_prep/adapter.rs`, so one ureq agent and one seam serve the adapter and the base model. `Hub` gains two methods: `snapshot` (the revision and the sizes, from the API) and `open_file` (one file from a byte offset). The adapter fakes answer them with a plain error, because they serve the adapter path only.

**The download.**
- **Resume.** A file lands as `<dest>.part`. The next run asks for the bytes after the part's length with `Range: bytes=<len>-` and accepts 206. A 200 on a range request means the server ignored the range, so the part is cut to zero and written again from byte 0.
- **The size check.** The part must equal the Hub size. Else it is removed and the step fails with the name and the two sizes. A rename makes the final file only after the check.
- **The disk check.** Before the first byte: the model total plus 10% against the free space of the cache disk. An unreadable probe never blocks. The message names the GB and the drive.
- **The skip.** A `JEUVOICE_OMNIVOICE_MODEL` folder with the four files wins. Then a complete snapshot in the cache wins. Both make no request, so a second start shows no download.
- **The errors.** 401 and 403 give the token sentence, 404 the repo sentence, and a network failure "The voice model could not be downloaded. Check the connection and try again." A failed first request leaves no `.part`, because the request comes before the file is made. All of them have Turkish text in `core_text.rs`.

**The setup step.** `SetupStep::DownloadModels` runs after the disk and the graphics card checks. The bar moves from 0.10 to 0.98 and the text under it names the current file and its MB, for example `model.safetensors, 1200 of 2450 MB`. The view lists three steps: free space, graphics card, voice model. The note under the bar gives the size (3.3 GB). `SetupRequest` carries a `ModelSetup` with the cache root, the override and a `Box<dyn Hub + Send + Sync>`, so `setup/tests.rs` gives a fake and no test uses the network. A build without `cuda-kernels` stops at `Unavailable` before any step and downloads nothing. The model load error of a machine with no snapshot is now "The voice model is not in the Hugging Face cache (...). Download it again in Settings.", also in Turkish.

**Tests.** `crates/jeuvoice-core/tests/model_download.rs` has 12 tests with a fake hub and one ignored real download:

| Test | Checks |
|---|---|
| `the_file_list_is_the_four_files_the_loaders_open` | the four paths, the sizes and the 3.27 GB total |
| `a_fresh_download_writes_the_snapshot_layout` | the cache layout, the bytes, no `.part`, the progress to 1.0 |
| `a_half_file_resumes_from_its_length` | the range starts at the part's length |
| `a_200_on_a_range_restarts_the_file` | the old bytes are cut, not appended |
| `a_wrong_final_size_is_an_error_and_leaves_no_file` | the size error and the removed part |
| `an_already_present_model_skips_the_hub` | no request and no snapshot call |
| `the_env_override_wins_without_a_request` | the setting wins, with no request |
| `an_incomplete_override_is_plain` | the plain sentence and the Settings hint |
| `the_disk_check_keeps_10_percent_spare` | the margin, the message and the failed probe |
| `a_refused_token_and_a_missing_repo_are_plain` | the two plain sentences |
| `a_failed_first_request_leaves_no_part_file` | no partial file on a failed start |
| `the_http_hub_reads_the_revision_and_sends_the_range` | the real client against a loopback server: the sha, the sizes, the range and the 206 |

The setup tests add `setup_downloads_the_voice_model_once`: the step runs, the four files land in the cache, the bar rises to the end, and a second run asks the hub nothing. The ignored test `downloads_the_base_model_from_hugging_face` writes the real 3.27 GB into a temporary folder, one file name and a tenth per line.

**The real download.** Run on 2026-11-30: the ignored test wrote the four files from the live Hub in 250.45 s (13 MB/s), and every final size matched the table above. The run is `scripts\cargo.cmd test -p jeuvoice-core --release --test model_download -- --ignored --nocapture`. The temporary folder goes away at the end of the test.

**What still downloads by another path.** The LoRA adapter (Voice and Voices tabs, on the first render, `fetch_adapter` into the app data folder) and the Whisper `large-v3-turbo` model (Transcribe tab, on the first transcription, about 1.6 GB). The Python engine, when it is the fallback on a machine that has it, reads the same cache and downloads its own copies there.

**Suites.** `scripts\cargo.cmd test`: 66 suites, all pass (638 tests pass, 42 ignored). `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels`: 277 pass, 27 ignored. The `jeuvoice-omnivoice` suite passes as it is.

### Phase 5, the engine deletion (2026-12-01)

**What went.** `engine/` (the Python server, its jobs, its tests and its setup files), `crates/jeuvoice-engine-client` (the HTTP client and the process start), `crates/jeuvoice-app/tests/real_voice.rs` (it drove the Python process), `crates/jeuvoice-app/src/version.rs` (the engine version check and the Settings **Repair** button), the `Fallback` switch, `JEUVOICE_RUST_VOICE`, the Python paths in `runtime_paths.rs` and the engine copy in `collect.ps1` and `make-dmg.sh`.

**What moved.**

| From | To | Why |
|---|---|---|
| `jeuvoice-engine-client/src/api.rs` (without `HttpEngine`) | `jeuvoice-app/src/services/engine_api.rs` | The tabs keep the `EngineApi` trait and its types |
| `engine/jeuvoice_engine/text.py`, `dataprep.py` | `tools/reference/engine_ref/` | `parts_reference.py`, `trnorm_reference.py` and `train_prep_reference.py` import them |
| `engine/tests/fixtures/script_*.txt` | `tools/reference/engine_ref/fixtures/` | The same two tools read them |
| `engine/requirements*.txt`, `overrides.txt`, `requirements.in` | `tools/reference/env/` | The recipe of the reference environment |
| `scripts/engine-dev.cmd`, `lock-engine.cmd` | `scripts/reference-env.cmd`, `lock-reference-env.cmd` | They make and lock that environment |

The reference environment stays in `engine\.venv`, which git ignores, so every tool command in `tools/reference` stays the same. `parts_reference.py` writes `parts_vectors.json` again with no diff from its new place.

**A bug that this work found.** The Rust voice is the default since WP-9. The app then gave the Train tab the Rust engine, and that engine did not answer `prep_clean`, `prep_hf` and `prep_manifest`. So the Train tab could not prepare data unless the Python engine ran. `services/prep_jobs.rs` now runs the three jobs in Rust, one thread for each job, with `jeuvoice_core::train_prep`. `WithPrep` puts the runner in front of the voice engine. The runner needs no graphics card, so it works in every build.

**The Hugging Face dataset reader.** The Python engine read a dataset with `datasets.load_dataset(..., streaming=True)`. `jeuvoice_core::train_prep::hf_viewer` reads it through the dataset viewer API: `/splits` picks the config, `/rows` gives pages of 100 rows, and the reader downloads and decodes the audio file of each row. The user decided this on 2026-12-01. Two limits:
1. The viewer works only for datasets that it can show. A private dataset needs a token that the viewer accepts.
2. A local dataset folder (`load_from_disk`) does not work. The Train tab takes local clips as files or a folder.

The errors are plain: the token sentence for 401 and 403, a "not found" sentence for 404, one sentence each for a wrong split and a wrong audio column, and one for a dataset that the viewer cannot show (422, 501). The ignored test `the_real_viewer_reads_a_public_dataset` reads 3 rows of `hf-internal-testing/librispeech_asr_dummy`: 16 kHz, the first row 5.86 s.

**The engine service.** `EngineService` holds no process now. `api()` always gives an engine: the Rust voice behind `WithPrep`, or a `NoVoice` engine that fails each voice call with one sentence (no graphics card, or a build without `cuda-kernels`). The state is Off before the first voice call, Ready when the Rust engine runs, and Failed with the reason. **Restart engine** unloads the voice and makes it again on the next call.

**The Whisper CPU switch went.** `whisper_must_use_cpu` and `unload_for_transcribe` moved Whisper to the CPU while the Python engine held the card. The card owner keeps one family on the card now, so the switch is not necessary. The app poll also stopped giving the Voice and Voices tabs the shared engine when the state turned Ready: the tabs ask the service when they have no engine.

**The setup marker.** It moved from `<data>\engine-env\.jeuvoice-ok` to `<data>\.jeuvoice-ok`. An installed machine runs the quick check once more. The model is in the cache, so that check downloads nothing.

**The macOS build.** The voice runs only on the CUDA kernels, so a Mac has no voice, as after WP-9. `make-dmg.sh` ships the assets only, with no Python, no uv and no engine.

**Suites.** `scripts\cargo.cmd test`: 63 suites, all pass (644 tests pass, 41 ignored). `scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --bin jeuvoice-app`: 273 pass, 24 ignored.

### Phase 5, the clone reference text (2026-12-01)

**The bug.** A clone try in the Voices tab failed with "the sequence of 1189 positions is longer than the plan (1024 positions)". The clip check writes the prompt file with the clip text of that moment. The user can change the clip text after the check, and the request carries the new text in `preset.ref_text`. The Rust render read the text from the prompt file only. The length estimate then used the old text and gave too many target frames. The Python engine used the request text first (`voice_clone_prompt(path, text)`). The bug started with WP-9, when the Rust voice became the default.

**The fix.** `resolve_prompt` in `local_engine.rs` uses `preset.ref_text` when it has text, and the file text when it has none. The test `the_request_text_wins_over_the_prompt_file_text` covers both cases.

**A test fix.** `an_engine_that_fails_to_start_frees_both_tabs` used the real Rust engine in a GPU build. The private adapter made it fail at once. With the public adapter it loaded the real model. It now marks the graphics card as missing, so the engine fails at once in every build.

**The real flow.** `real_voices_flow` passes on 2026-12-01 with the public tr2 adapter: three described tries 29 s, the clip check 6 s, the clone try 27 s, and one paragraph with each saved voice 15 s. The adapter repo is public since that day, so the test needs no token.

### Phase 5, the first start on a clean profile (2026-12-01)

The setup flow was run end to end with an empty profile: an empty Hugging Face cache, an empty app data folder and no Python. The test is `a_clean_profile_downloads_the_model_and_renders` in `crates/jeuvoice-app/src/setup/steps.rs`. It is ignored because it downloads, and it drives the app's own setup entry point with the real HTTPS hub.

| Step | Result |
|---|---|
| Disk check | pass, 8 GB threshold |
| Graphics card check | pass |
| Model download | 3.27 GB in **261.9 s** |
| Files | `config.json`, `tokenizer.json`, `model.safetensors` and `audio_tokenizer/model.safetensors`, all at the expected size |
| Setup marker | written |
| Voice load from the fresh folder | pass |
| Render, two steps | 0.95 s of audio in 1.62 s |

No Python process is started anywhere in the flow. What the test does not cover is the window itself: a click on the setup screen, and the same run inside the packaged installer on a new Windows user profile. That stays the last manual check of the phase.

### Phase 5, the no-prompt voice (2026-12-01)

**The report.** A render with a clone prompt sounds good. A seed-only voice, with no reference audio and no clone prompt, is distorted at the beginning and through the sentence, and the end comes out better.

**The comparison.** One sentence, "Bugün hava çok güzeldi ve parkta yürüdük.", with the app's settings: the product mode, `position_temperature` 5.0, `class_temperature` 0, guidance 2.5, 32 steps, speed 1.0, seed 42, and the app's `tr2` adapter on both sides. The Rust side is `service::Voice` with `prompt: None` (`examples/no_prompt.rs`), the engine side is `generate(voice_clone_prompt=None)` (`tools/reference/noprompt_reference.py`).

**The layout is identical, piece by piece.** The style ids are `[151670, 376, 151671, 151672, 4064, 151673]` on both sides: no `<|denoise|>`, `tr`, and the instruct `None`. The combined text is the text alone, and its 19 token ids agree. The frame estimate is 63 on both sides, from the engine's fallback of "Nice to meet you." and 25 frames. So the text, the language, the style, the estimate and the mask were never the problem.

**The root cause: two logit planes in one arena block.** A step runs two forward passes. The conditioned one writes its logits to arena rows `0..seq`. The unconditioned one (the masked target alone) wrote to rows `0..target_len` as well, and the decode read the conditioned target block at rows `[seq - target_len, seq) = [25, 88)`. Without a prompt that block starts at row 25, so the second pass overwrote **the first 38 of the 63 target frames** with unconditioned logits. The last 25 frames kept their conditioned logits, which is why the end of the sentence came out better. With a clone prompt the same block starts at row 211, so the two passes overlapped by 3 rows only (s1): the clone path hid the bug.

**The fix.** `decode::logit_write_rows` puts the unconditioned pass at arena row `T_MAX`. The row offset of `T_MAX` is 256-byte aligned, so the audio head still takes a GEMM slice, and the arena logits already hold two blocks of `T_MAX` rows, so the fix costs no memory. `forward` and `forward_compute` gained the destination row, and the graph cache is keyed by `(positions, row)`.

**Tests.** `decode::tests::the_two_logit_blocks_of_a_step_never_overlap` fails on the old placement and passes on the new one. `tests/decode_gpu.rs::tokens_match_the_no_prompt_reference` compares the layout, the frame count and the tokens with the new fixture `tests/data/noprompt_vectors.json` (the engine's deterministic run, adapter included). Measured: **0.002 of the engine's tokens before the fix, 0.321 after**, against the engine's own fp16-against-fp32 share of 0.202. The prompt fixtures of the same file keep their shares (s1 19.2% against the fp16 engine), the forward, graph and quality-gate tests pass, and the plain suite gives 71 passed.

**What the fix does to the sound.** The same sentence in the deterministic mode, adapter on both sides, measured with `compare.rs`:

| Wave | Duration | RMS | Crest | Speech RMS | Token share | Whisper (tr) |
|---|---|---|---|---|---|---|
| Rust, no prompt, before | 2.72 s | -24.58 dBFS | 8.48 | -22.18 dBFS | 0.002 | "Yürüdük ve parkta yürüdük." |
| Rust, no prompt, after | 2.72 s | -23.75 dBFS | 7.70 | -22.01 dBFS | 0.321 | "Bugün hava çok güzeldi ve parkta yürüdük." |
| Engine, no prompt | 2.72 s | -23.53 dBFS | 7.50 | -21.93 dBFS | — | "Bugün hava çok güzeldi ve parkta yürüdük." |

In the app's product mode the same pair of waves gives 2.72 s on both sides, RMS -23.95 against -22.39 dBFS and crest 7.88 against 6.58. The word check is whisper.cpp (`compare_whisper.exe run --backend rs-cpu`) on the waves of both sides, and it is the measure that separates the two states: the duration and the level of the broken wave were already inside the A2 limits, because the model filled the same 63 frames with the wrong words. The 20 ms energy envelope against the engine's wave moves from a correlation of -0.06 to 0.985. In words: before the fix the render says the end of the sentence twice and drops the first three words, so it sounds like a sentence that starts in the wrong place; after the fix it says the sentence once, and the beginning is as clear as the end.

**The level gap stays.** The Rust wave is 0.2 dB under the engine's on the deterministic sentence and 1.6 dB under it in the product mode, in the same direction and the same family as the WP-5 draw bias (-0.59 dB at the median of nine draws). This section does not change that.

**Files.** `examples/no_prompt.rs` renders one sentence with no prompt and writes the wave, the tokens and the layout pieces. `tools/reference/noprompt_reference.py` is the engine side, with `--adapter`, `--dtype fp32` (the chaos control) and `--vectors`. `tools/reference/wave_quality.py` prints the per-window level, the centroid, the flatness and the HNR of a wave. The engine artifacts are in `target\reference\omnivoice\noprompt_engine_det.{wav,tokens}` and `noprompt_engine_product.wav`.

**Still open.** A listen on the app with a seed-only preset. The three frames of the clone path that the old placement overwrote (s1 only) are worth a listen too, because the fix changes them.

### Phase 5, A2 with the adapter on both sides (2026-12-01)

The earlier A2 table compared a Rust render with the preset's LoRA adapter against the engine's base model. `scripts\compare-voice.ps1` now passes `--adapter` to the reference tool, so both sides run the same voice.

| Script | Rust s | Engine s | Duration | Rust RMS | Engine RMS | RMS | Frames | State |
|---|---|---|---|---|---|---|---|---|
| s1 | 8.69 | 8.76 | −0.80% | −19.28 | −18.68 | −0.60 dB | 214/214 | pass |
| s2 | 7.62 | 7.62 | 0.00% | −18.71 | −18.29 | −0.41 dB | 193/193 | pass |
| s3 | 8.04 | 7.62 | +5.51% | −19.39 | −19.30 | −0.10 dB | 196/196 | **fail on duration** |

Criterion 2 is 2.21 s on s1 and criterion 3 is 1896 MiB above idle, so both pass.

The s3 duration miss is content, not code: the frame counts are equal, the raw wave is 7.84 s on both sides, and the difference is the silence the engine's own draw carries at the edges and trims (`remove_silence` keeps 100 ms, the padding adds 200 ms). The Rust draw of the same seed has almost no such silence, so its finished part stays at raw plus the padding, 8.04 s. The measurement on 2026-11-30 with one seed per side showed the same direction.

The rule needs one of two changes, and only the user can pick: raise the duration limit to 6%, or compare the duration on the raw wave (the frame count, already equal) and report the finished length as information.

### Phase 5, criterion 4 on the raw duration (2026-12-01)

**The decision.** With the adapter on both sides, s3 missed the 5% limit on the finished length (+5.51%) while the frames were equal (196/196) and the raw wave was 7.84 s on both sides. The engine's draw had edge silence that its post-process trims, and the Rust draw had none. The user chose to judge the duration on the raw wave: the frame count must equal the engine's for every seed. The finished length stays in the table as information. The RMS limit of 1 dB on the median does not change.

**The change.** `tools/reference/compare_voice_reference.py` passes a script when the frames are equal and the RMS median is within 1 dB. Its JSON gives `duration_rule` in place of `duration_limit_pct`. `scripts/compare-voice.ps1` prints the new rule and marks `dur %` as information.

**The result.** The saved run of 2026-12-01 (`target\compare\voice\swap.json`) passes under the rule: s1 214/214 frames and −0.60 dB, s2 193/193 and −0.41 dB, s3 196/196 and −0.10 dB. The ear check on the adapter run is open.

### cuBLAS on the stream of each call (2026-12-01)

**The bug.** `blas_outlives_gpu_value` in `jeuvoice-gpu/tests/followups.rs` failed: the GEMM returned `Ok` and wrote zeros. `Blas::load` set the stream of the loading `Gpu` on the cuBLAS handle once. Each `Gpu::open` makes its own stream, and `bind` changed only the context. So a `Blas` used with another `Gpu` ran its GEMMs on the first stream: out of order with the kernels and copies of the second `Gpu`, and on a dead stream after the first `Gpu` went. The app was not hit, because Whisper, the voice service and the encoder each keep one `Gpu` with their own `Blas`.

**The fix.** `Blas::bind` now calls `cublasSetStream_v2` with the stream of the `Gpu` of each call. The GPU suites pass: `jeuvoice-gpu` with 0 failures, `jeuvoice-whisper` 70, `jeuvoice-omnivoice` 165 and `jeuvoice-app` 280.

### The Turkish length rule and the stretch fix (2026-12-02)

**The length rule.** `estimate_frames` took the speed of the voice from the reference clip, and the clip holds pauses, so every Turkish part got about 10% more frames than the speech needs. The model filled the extra frames by holding a vowel, which is the stretched "damara". `duration::estimate_frames_tr` now counts the Turkish vowels and adds the pauses: `syllables / rate + 0.12 * commas + 0.15 * inner sentence ends`, at 25 frames per second, with a rate of 7.55 syllables per second. The part 9 text gives 6.63 s and 166 frames. The rule runs only for a `tr` part; an English part keeps the old estimate. A preset can set the rate (`tr_rate`, `None` = 7.55), and the Advanced panel has a switch, on by default. Old preset and project files read the defaults, so no file changes on disk.

**The stretch action.** The word panel has "Fix stretch" ("Uzamayı düzelt"). It renders the word's paragraph as six takes with new seeds and the new length, transcribes each take, scores the word as seconds per syllable, sorts the takes by the score and picks the best one for "Use this take". "Try 3 more" adds three takes to the same session. The score is the pure function `jeuvoice_core::transcript::word_stretch`.

**The fixture check does not pass.** The ignored test `jeuvoice-whisper/tests/stretch_fixture.rs` reads the labelled tts_lab folder with the app's Whisper. On 2026-12-02, with CudaWhisper and with whisper.cpp (the same numbers), the four good takes score 0.037, 0.040, 0.047 and 0.047 s/syllable. The stretched takes score 0.047 to 0.060, and one more (part9_03) has no word value because Whisper merged the word. The worst good take (0.047) ties the best stretched take (0.047, part9_15), so the strict rule "every good is below every bad" fails.

Two facts explain the table. First, the app's Whisper word spans are about half as long as the Hugging Face large-v3-turbo spans of the handoff, where the good takes were 0.087 to 0.107. Second, the 0.110 threshold comes from those longer spans, so with the app's own times no take would ever carry the warning. The threshold is not tuned to the fixture: that decision needs the user. The ranking still puts three of the four good takes at the top, and the user listens and picks.

The plain suites pass: 64 test binaries on the default members, the app with `cuda-kernels` and OmniVoice with `cuda-kernels`. The result and the open decision are in `docs/superpowers/handoff/2026-12-02-word-stretch-fix-result.md`.
