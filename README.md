# JeuVoice

JeuVoice is a desktop app for Turkish speech. It does four things in one window:

- **Transcribe**: write down what people say in an audio or video file, with a time for each word.
- **Voice**: read a script aloud in a trained voice, then fix single words or parts.
- **Voices**: make new voices from a short clip or from a description, and save them.
- **Train**: teach the voice model a new voice on Kaggle, without a terminal.

The app is in Rust. The voice runs in the app on the graphics card with Rust CUDA kernels, through [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) and a Turkish LoRA adapter (tr3). The app shows English or Turkish text.

![The Transcribe tab: files on the left, the colored wave with the words in the middle, the script check on the right](docs/images/transcribe.png)

![The Voices tab in Turkish: the saved voices on the left, the voice maker with the voice settings on the right](docs/images/voices-tr.png)

## Status

JeuVoice is an early version (0.0.1). It is tested on Windows 11 with an NVIDIA graphics card.

- The macOS build is not tested. The voice needs CUDA, so it does not run on a Mac yet.
- There is no download for the installer yet. Build it from the source (see [Make the installer](#make-the-installer)).
- The tr3 adapter on Hugging Face (`emirbakid/jeuvoice-omnivoice-tr3`) is private at the moment. Without access, use one of these:
  - Type a local checkpoint folder in **Settings → Voice model files**.
  - Make a voice in the **Voices** tab with **Settings → Model → Base model**. The base model (`k2-fsa/OmniVoice`) is public, but it speaks Turkish less well.

## What you need

| Part | Need |
|---|---|
| System | Windows 10 or 11, 64-bit |
| Graphics card | NVIDIA with CUDA for the voice. 4 GB of video memory works (tested on an RTX 3050 Ti Laptop GPU). Transcribe also runs on the CPU, but slower. |
| Disk | 8 GB of free space for the models |
| Network | An internet connection for the model downloads. The first start downloads the voice model (3.27 GB), the first transcription the Whisper model (about 1.6 GB), and the first render the voice adapter. |
| Training | A Kaggle account with free GPU time. The app sends the data and the notebook to Kaggle. |

## Features

### Transcribe

- Drop many audio or video files (`.mp4`, `.ogg`, `.wav`, `.mp3` and more). The app needs no ffmpeg.
- The app uses Whisper `large-v3-turbo` (about 1.6 GB, downloaded on the first use). It runs on
  the graphics card with the Rust kernels, and on the CPU when no card works.
- Each word has a start and end time. Click a word to play from it. Double-click a word to fix it.
- Paste or open a script. The app marks the words that are missing, added or changed.
- Export SRT, VTT or plain text.

### Voice

- Pick a voice, paste a script and click **Generate**. The engine reads one paragraph at a time.
- Drag over a part of the wave and click **Retake region** to get three new takes.
- Double-click a word and type how it must sound (**Say it as**).
- Undo and redo every change. The app saves the project after each change in `Documents/JeuVoice`.
- Export WAV (24 kHz) and SRT.

### Voices

- **Clone**: drop a clip of 3 to 10 seconds. Whisper writes its text, and you check it.
- **Describe**: pick the gender, age and pitch. Try three voices, listen, pick one, and try more.
- **Settings**: model (tr2 or base), pitch shift in semitones, variety, speed, seed, guidance, quality steps and pauses.
- **Sami** is the built-in voice. You cannot delete it.

### Train

- Add clips by drop or from a Hugging Face dataset. Check the text of each clip.
- Start a LoRA run on Kaggle. The app shows the progress, the loss and the checkpoints.
- Test a checkpoint with a fixed sentence. Use the best one in the Voice tab.

For step-by-step help, read the [user guide](docs/user-guide.md).

## Measured speed

Measured on Windows with an NVIDIA RTX 3050 Ti Laptop GPU (4 GB) and the release build.

| Task | Result |
|---|---|
| Transcribe 69 s of Turkish speech (3 files) | 4.3 s, about 16 minutes of sound for each minute of work |
| Load the voice model | about 9 s |
| Read one paragraph aloud (8.3 s of sound) | 2.9 s |
| Kaggle training on 2 × T4 | about 1 hour for each 1,000 steps |

## Build from the source

### Before you start

Install these:

1. The Rust toolchain pinned in `rust-toolchain.toml` (1.99.1). `rustup` installs it on the first `cargo` command.
2. Visual Studio 2022 with the **Desktop development with C++** workload.
3. The [CUDA toolkit](https://developer.nvidia.com/cuda-downloads) and [CMake](https://cmake.org/).
4. LLVM (`libclang`), for `bindgen`.
5. [uv](https://docs.astral.sh/uv/), only for the reference environment of the developer tools in `tools/reference`.

### Build and run

Use `scripts\cargo.cmd` in place of `cargo`. The script sets the Visual Studio, CMake and CUDA settings that the build needs.

```
scripts\cargo.cmd build --release -p jeuvoice-app
```

```
target\release\jeuvoice-app.exe
```

The first release build takes about 11 minutes. The script builds the kernel PTX for Turing cards (`sm_75`), the target of this project. whisper.cpp builds without CUDA.

On the first start, the app checks the free space and the graphics card, then it downloads the base voice model into the Hugging Face cache (`%USERPROFILE%\.cache\huggingface\hub\models--k2-fsa--OmniVoice`). The four files are 3.27 GB in total: `config.json` (2 KB), `tokenizer.json` (11.4 MB), `model.safetensors` (2.45 GB) and `audio_tokenizer/model.safetensors` (0.81 GB). A second start makes no download. There is no Python step and nothing is installed: the voice runs in the app. The app downloads the Whisper model (about 1.6 GB) on the first transcription and the voice adapter on the first render. Set `JEUVOICE_OMNIVOICE_MODEL` to a full OmniVoice folder to use a copy instead of the cache.

### Test

The plain tests, on the default members:
```
scripts\cargo.cmd test
```

The GPU kernel tests, through the cuda-oxide backend:
```
scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
```

Everything, with the format and clippy gates in front of the tests:
```
scripts\check-all.cmd
```

`scripts\check-all.cmd` runs rustfmt, clippy (`-D warnings`) and the plain tests. When the CUDA tools are installed, it also builds the app with `cuda-kernels` and runs both GPU test suites. It prints each stage and stops at the first failure. Without the CUDA tools, it skips the GPU stages.

Some tests need the real models, a GPU or a Kaggle key. They are marked `#[ignore]`, and a normal test run skips them.

### Before you merge

- [ ] `scripts\check-all.cmd` passes, all stages.
- [ ] The commit is formatted and clippy-clean on the default members (the script checks both).
- [ ] A kernel or data-layout change ran both GPU suites: `jeuvoice-gpu` and `jeuvoice-whisper --features cuda-kernels`.
- [ ] GitHub Actions is green for the plain crates. The GPU job needs a CUDA machine and runs locally for now.

The tools in `tools/reference` write the reference values that the Rust ports are compared with. They need a Python environment with OmniVoice and PyTorch. Make it once:

```
scripts\reference-env.cmd
```

### Make the installer

```
scripts\make-installer.cmd
```

This makes `dist\windows\jeuvoice-app_<version>_x64-setup.exe`. The installer installs for one user and needs no admin rights. For signing and the macOS `.dmg`, read [packaging/windows/README.md](packaging/windows/README.md) and [packaging/macos/README.md](packaging/macos/README.md).

## Project layout

| Folder | What it holds |
|---|---|
| `crates/jeuvoice-app` | The desktop app: the tabs, the state and the views |
| `crates/jeuvoice-core` | Audio decode, transcripts, presets, projects and the Kaggle bundle |
| `crates/jeuvoice-whisper` | Whisper speech-to-text (Rust CUDA kernels on the GPU, whisper.cpp on the CPU) |
| `crates/jeuvoice-omnivoice` | The voice: OmniVoice on the Rust CUDA kernels, the text rules and the render service |
| `crates/jeuvoice-gpu` | All GPU kernels, in Rust |
| `crates/jeuvoice-kaggle` | The Kaggle API client (datasets, notebooks, outputs) |
| `tools/reference` | Developer tools in Python that write the reference values for the tests |
| `assets/presets` | The built-in voice Sami |
| `packaging`, `scripts` | The installers and the build scripts |
| `docs` | The [user guide](docs/user-guide.md), the [design](docs/design.md) and the [development log](docs/development-log.md) |

## License

Apache-2.0. See [LICENSE](LICENSE).
