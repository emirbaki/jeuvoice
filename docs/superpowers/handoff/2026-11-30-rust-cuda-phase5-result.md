# Result: Phase 5, the Python engine removed

Date: 2026-11-30. Branch `phase5`, head `e7d1fc1`, tree clean. Nothing is pushed and nothing is
merged to `main`. Read `AGENTS.md` first, then the plan
`docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`, then this report.

Phase 5 removed the Python engine from the voice path. The app loads the models, renders speech,
makes the clone prompt, post-processes, chunks long text, shifts pitch and prepares training data
in Rust. The Python engine remains only as an optional fallback. The first start needs no Python.

## The criteria

Measured on 2026-11-30, RTX 3050 Ti Laptop, 4 GB, driver 621.14. The reference scripts are s1,
s2 and s3 of the Phase 2 fixtures.

| Criterion | Limit | Result | State |
|---|---|---|---|
| 2, end to end warm | 3.0 s | 2.25 / 2.16 / 2.15 s | **pass** |
| 2, frames against the engine | equal | 214/214, 193/193, 196/196 | pass |
| 3, video memory above idle | 2200 MiB | 1822 to 1864 MiB (engine: 2034) | **pass** |
| 4, rule A2: median of three seeds | 5% duration, 1 dB | +2.72 / +0.53 / +3.34 %, −0.75 / −0.56 / −0.75 dB | **pass** |
| 4, the ear check | same sound | user: same timbre and quality, small emphasis differences from the seed | **pass** |
| 5, cancel | 1 s | 0.064 s | pass |
| 6, the suites and an end-to-end test | all | five suites pass, the real render test writes `part_1.wav` | pass |
| 7, no Python on the first start | — | setup downloads the model, no Python step | **pass** |

Criterion 1, "the app renders with no Python installed and no `engine/` in the repository", holds
for the render path. The deletion of the `engine/` folder is the one open action, see below.

## What shipped

| Package | Content | Evidence |
|---|---|---|
| P1 | Render post-process: silence removal, reference level, fade and pad | 1e-8 against the engine over 50400 samples |
| P2 | Script to parts, seeds, terms, respell | 6 of 6 engine cases, then digits after P3 |
| P3 | The Turkish normalizer, `trnorm` | 1271 of 1271 engine cases, 28 passes |
| P4 | Pitch shift, phase vocoder and resample | 0 semitones bit-exact, +3 within 0.048% of 523.25 Hz, 4.2e-6 against librosa on a part |
| P5 | The render service and the app: `Voice`, the part loop, cancel, `LocalEngine: EngineApi`, the default switch | 2.25 s warm, a cancel in 0.064 s, 15 unit tests plus a real render |
| P6 | Training helpers: clips, band limit, gain, manifests, adapter download | manifests byte-identical, cleaned WAVs identical |
| P7 | Setup without Python, the bundle without the Python archive, the base model download | installer 582.4 → 525.5 MiB; the model 3.27 GB in 250 s |
| P8 | Long-text chunking at the engine's 15 s and 30 s rule | chunk texts identical, 40 s script within the A2 limits |
| WP-5 | The level-gap measurement: a 2×2 token and decoder swap | the token stage owns the level, the decoder is clean (0.001 dB) |
| WP-7 | The cancelled-render message, `fetch_adapter` in Rust, `instruct` normalization, a load warm-up | 29 instruct vectors, warm-up adds 0.4 s and saves 0.5 to 0.85 s |
| Whisper | whisper.cpp CUDA dropped, `CudaWhisper` is the GPU path | 1.24× faster, 350 MiB less, the exe 160 → 40 MB |

## The app now

1. A fresh start checks the disk and the graphics card, then downloads the four files the Rust
   loaders open: `config.json`, `tokenizer.json`, `model.safetensors` (2.45 GB) and
   `audio_tokenizer/model.safetensors` (805 MB), 3.27 GB in all, into the Hugging Face cache. The
   download resumes with `Range` and checks the free disk first.
2. The voice renders in the app with the product mode the engine uses: `position_temperature`
   5.0, `class_temperature` = the preset variety, 32 steps.
3. `CudaWhisper` is the GPU transcriber. `JEUVOICE_CUDA_WHISPER=0` forces whisper.cpp on the CPU.
4. `JEUVOICE_RUST_VOICE=0` forces the Python engine; the default is the Rust path, and a failed
   Rust load falls back to Python when it is installed.
5. One model family sits on the card at a time. A switch reloads a model: the voice 10.2 s with
   the adapter, `CudaWhisper` 2.6 s, the clone encoder 2.3 s.

## Cross-cutting results

| Item | Before | After |
|---|---|---|
| Release exe | 160.5 MB | 38.3 MB |
| Clean release build | 26 min | 115 s |
| Installer | 582.4 MiB | 525.5 MiB |
| `target\` on disk | 57.4 GB | 15.3 GB |
| Engine render, s1 | 5.92 s, 2034 MiB | 2.25 s, 1864 MiB |

The exe and build win comes from dropping whisper.cpp's CUDA build: a 106 MB `.nv_fatb` section
for three architectures was the bulk of the link. The `target\` win comes from the lean dev
profile: line tables only for our crates, no debug info for dependencies, incremental off.

## Decisions and rulings

1. **Rule A2 for criterion 4.** Three seeds per side, the median, 5% duration and 1 dB, plus the
   ear check. Approved by the user on 2026-11-30. A single draw cannot meet 2% and 1 dB with two
   different random streams.
2. **The product mode is the app's mode.** The engine's defaults are `position_temperature` 5.0
   and `class_temperature` 0.0. The deterministic mode is for the fixtures only.
3. **The decoder is not the level gap.** A 2×2 swap proved the token stage owns it, with a 0.001 dB
   decoder difference. The sampling rule (Gumbel, top-k, order, ties) matches the engine on 10,000
   synthetic draws. The remaining median gap of about 0.6 dB comes from the stream and the content,
   and A2 absorbs it.
4. **Whisper's CUDA build is dropped.** `CudaWhisper` is 1.24 times faster, uses 350 MiB less and
   loads 1.5 s sooner. The only WER difference is one near tie where `CudaWhisper` matches the
   PyTorch f32 reference. whisper.cpp stays as the CPU fallback.
5. **Pitch uses `res_type="scipy"`.** librosa rejects `polyphase` at a fractional ratio. The port
   matches `scipy` exactly; against the engine's `soxr_hq` the difference is 41.5 dB SNR at +3 and
   26.6 dB at −3. The default pitch is 0, so only a deliberate shift reaches it.
6. **The reference tools keep a Python environment.** `tools/reference/*.py` import `omnivoice`,
   `transformers`, `torch` and `trnorm` from `engine/.venv`. Deleting the folder would break every
   future comparison. The recommendation is to delete the server and the client crate and keep the
   environment.

## Known differences from the engine

1. **The random stream.** torch's Philox against xorshift64*. The seed repeats, the audio does not.
   Rule A2 and the ear check cover it.
2. **Pitch.** See decision 5.
3. **The `instruct` error text.** The engine suggests alternatives, the Rust normalizer does not.
   The valid outputs match on 29 vectors.
4. **No cancel button.** A cancelled render shows "The render stopped. The finished parts are
   kept." and keeps the part files. The decode stops inside a step, faster than the engine.
5. **The card reload.** One family at a time costs a reload at each switch. This is the user's
   decision to keep the 4 GB card usable.
6. **A per-part target length.** The estimate matched the fixture on s1 to s3; a reference text in
   another language is not verified.

## Open items

1. **Delete `engine/jeuvoice_engine` and `crates/jeuvoice-engine-client`.** Only the user can say
   so. Keep `engine/.venv` for the reference tools, or move it to `tools/reference/venv`.
2. **Merge `phase5` to `main` and push.** Only when the user says so.
3. **The `.claude` worktree** inside the repository holds 7.2 GB. Remove it if that session is
   finished.
4. **The first start was not run on a clean Windows profile.** The download and the setup steps
   are tested with a fake hub and one real 3.27 GB download, but not inside the packaged app on a
   fresh profile.

## How to verify

```
scripts\cargo.cmd test
scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
powershell -ExecutionPolicy Bypass -File scripts\compare-voice.ps1
powershell -ExecutionPolicy Bypass -File scripts\compare-whisper.ps1
```

The real-model tests are ignored. Run one file at a time with `--test-threads 1`. The voice
criteria write `target\compare\voice\criteria-final.txt` in UTF-8.

## Where the record is

| Document | Content |
|---|---|
| `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md` | The plan, the package results and the criteria |
| `docs/development-log.md` | Every step, with the numbers; the last sections cover the level gap, A2, chunking, pitch, the whisper comparison, the CUDA drop and the model download |
| `docs/superpowers/handoff/2026-11-27-rust-cuda-phase5-counter-handoff.md` | The review that started this round |
| `docs/superpowers/handoff/2026-11-30-rust-cuda-phase5-subagent-briefs.md` | The five package briefs |
| `docs/cuda-lessons/` | Sixteen Turkish lessons, one per kernel |

## Commits

The work sits between `8d76c71` (the Phase 4 close) and `e7d1fc1` on `phase5`. The subagent
branches, all merged into `phase5`: `phase5-local-engine`, `phase5-compare-voice`, `phase5-trnorm`,
`phase5-train-helpers`, `phase5-level-gap`, `phase5-sampling`, `phase5-chunking`,
`phase5-small-items`, `phase5-pitch`, `phase5-setup`, `phase5-whisper-cpu`, `phase5-model-download`.
