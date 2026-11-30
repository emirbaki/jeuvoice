# Phase 5 counter-handoff: the supervisor review and the subagent briefs

Date: 2026-11-27. Branch `rust-cuda-phase4`, head `8d76c71`. Written by the supervisor after a review of `2026-11-26-rust-cuda-phase5-supervisor-handoff.md` (the brief) and the code behind it. Read `AGENTS.md` first, then this file, then the plan `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`.

Part A says what the brief gets right and what it gets wrong. Part B gives four work packages that subagents can do at the same time. Part C has the decisions that only the user can make.

---

# Part A: the review

## A1. What is true and checked

| Claim of the brief | Checked how | Result |
|---|---|---|
| P1, the post-process, equals the engine | `docs/development-log.md`, the P1 table, and the test `post_process_matches_the_engine` | 1e-8 on 50400 samples, both cases |
| P2, the parts, equal the engine | `tests/parts.rs` against `tests/data/parts_vectors.json` from the engine | 6 of 6 cases, digits excluded |
| The P5 core exists | `crates/jeuvoice-omnivoice/src/service.rs` (318 lines) | `Voice::load`, `render_tokens`, `wave_from_tokens`, `render_script`, `render_parts_with`, `join_parts`, `write_wav` |
| The plain tests pass | `scripts\cargo.cmd test` on 2026-11-27 | 481 pass, 0 fail |
| All models can share one CUDA context | `Gpu::open` calls `CudaContext::new`, which uses the primary context (`cuda-core/src/context.rs`) | true: no second context cost |
| Training stays on Kaggle | the plan, the app's training flow | agreed |

The GPU suites were not run for this review (about 30 minutes). Each work package below runs them.

## A2. What is wrong or missing

### R1. The speed numbers are not the service's numbers

The brief says "Text and prompt to tokens: 2.23 s" and "the Rust token stage plus the decoder is about 2.6 s". Two problems:

- 2.23 s is the **fastest** of 7 runs. The median is **2.30 s** (`2026-11-25-rust-cuda-phase2-p3-p5-result.md`, line 74). Report medians.
- The service itself measured **3.39 s** for the token stage and **0.52 s** for the decoder and the post-process: **3.91 s** (`docs/development-log.md`, "Phase 5, P5"). That is one run, cold, inside a test process.

Success criterion 2 of the plan is **3.0 s or less end to end, warm**. Today no warm measurement of the service exists, and the one number that exists fails the criterion. The gap of about 1.1 s between the Phase 2 example (2.30 s) and the service (3.39 s) is not explained. Candidates to measure, not to guess:

1. The first call in a process: kernel load, cuBLAS heuristics, the first arena allocations.
2. `decode` allocates an arena on each call (`decode.rs`, line 292, the top-k buffers). The Phase 2 example may measure after a warm-up.
3. The product mode samples on the host (Gumbel, two planes downloaded per step). Compare the `Params` of the service with the `Params` of `examples/render_tokens.rs`.

### R2. Cancel cannot meet "stops within one second"

`render_parts_with` checks `cancel` only between parts (`service.rs`, line 175). `decode` calls `progress` after each of its 32 steps (`decode.rs`, lines 332 and 464) but reads no cancel flag. One part takes about 4 s. Criterion 5 asks for a stop within 1 s. The fix is small: `decode` takes the cancel flag and checks it after each step (about 75 to 100 ms per step).

### R3. The video memory plan covers only two of the three models

The brief and the plan handle the clone encoder (about 1 GB) against the main model (about 1.4 GB). The app also holds **Whisper**: with `JEUVOICE_CUDA_WHISPER=1`, `CudaWhisper` needs about 1.8 GB (Phase 1b). The three do not fit together on a 4 GB card, and the measured cost of a full card is a render of 202 s instead of 6 s. The app can transcribe and render in one session. P5 needs one rule for the card: **one model family on the card at a time**, with an explicit unload of the others before a load.

### R4. `release_encoder` does not wait

`audio_encode::release_encoder` (line 627) sends `Message::Release` to the encoder thread and returns at once. The memory is free only when the thread handles the message. A Rust render that loads right after it can find the card still full. Today the render runs in the Python process, so the race does not show. With the Rust service it will. The release must wait for an answer from the encoder thread.

### R5. `Voice` is not `Send`

`Voice` holds a `Blas`, which is not `Send`. The app calls the engine from more than one thread through `EngineApi: Send + Sync`. The app side needs one worker thread that owns the `Voice`, with channels for the jobs, the progress and the cancel. `CudaWhisper` (`crates/jeuvoice-whisper/src/cuda/transcriber.rs`) is the pattern.

### R6. The app swap fits best behind the existing trait

The plan says "a Rust `VoiceService` behind the same trait shape". The least risk is to implement **`EngineApi` itself** (`crates/jeuvoice-engine-client/src/api.rs`, line 194) with a Rust type. Then no tab changes at all. `EngineApi` is job-based: `load` and `render` return a `JobId`, and the app polls `job`. The Rust type keeps a small job table. `prep_*` already have defaults that say "no data prep", and `fetch_adapter` waits for P6.

### R7. No tool measures the sound criteria

Criterion 4 (duration within 2%, RMS within 1 dB, an ear check) and criterion 3 (video memory) need a measurement tool, as `scripts\compare-whisper.ps1` was for Phase 1. None exists. Without it, nobody can say that Phase 5 is done.

---

# Part B: the work packages for subagents

Four packages. They touch different files, so four subagents can work at the same time. Each one works on its own branch from `rust-cuda-phase4`, commits after each step, and does not merge or push.

Rules for every package: `AGENTS.md`, tests first (see the test fail, then fix), `scripts\cargo.cmd` only, one GPU test file at a time with `--test-threads 1`, UTF-8 without a BOM, STE English in code and docs. A package that changes a kernel also runs the `jeuvoice-gpu` and `jeuvoice-whisper --features cuda-kernels` suites.

## WP-1. The local engine in the app (P5, the swap)

**Branch:** `phase5-local-engine`. **Owns:** `crates/jeuvoice-omnivoice/src/service.rs`, `crates/jeuvoice-omnivoice/src/decode.rs` (only the cancel parameter), `crates/jeuvoice-omnivoice/src/audio_encode.rs` (only `release_encoder`), a new `crates/jeuvoice-app/src/services/local_engine.rs`, and the place where the app picks its engine.

**Goal:** the app renders with the Rust models through `EngineApi`, behind `JEUVOICE_RUST_VOICE=1`, and falls back to the Python engine when the Rust load fails. The same rule as Whisper in Phase 1.

Steps:

1. **Cancel inside a part (R2).** Give `decode` an `Option<&AtomicBool>` and stop after the current step when it is set. Test with a fake: the cancel after step 3 ends the decode after step 3. Pass the flag from `render_parts_with`. A cancel returns the parts that are done, as today.
2. **A release that waits (R4).** `release_encoder` sends the message with a reply channel and waits for the answer, with a time limit of 5 s and a plain error after it. A test with the encoder thread: after the call returns, `Gpu::free_vram` is back near the value before the encode.
3. **The card owner (R3).** One small module decides which model family is on the card: Whisper, the voice, or the clone encoder. A load of one unloads the others first, and waits until each one is free. Unit tests with fakes for the three. Measure the reload time of each model and write it in the development log.
4. **`LocalEngine` (R5, R6).** A type that implements `EngineApi`. One worker thread owns the `Voice`. `load` and `render` return a `JobId`, `job` gives the status and the progress, `cancel` sets the flag, `unload` frees the card, `health` says that the engine runs in process. The render writes `part_<index>.wav` into the job folder, as the Python engine does, so the take and retake flows keep their seams. Unit tests with a fake `Voice` behind a small trait. One ignored real test renders s1.
5. **The switch.** The app builds `LocalEngine` when `JEUVOICE_RUST_VOICE=1` and the `cuda-kernels` feature is on, and uses the Python engine when the load fails. No UI change. Tests for the three cases (no variable, variable and a good load, variable and a failed load), as `crates/jeuvoice-app/src/main.rs` has for Whisper.

**Done means:** the steps pass their tests, the app renders s1 with `JEUVOICE_RUST_VOICE=1` and writes the part files, a cancel during a part stops within 1 s, and the five test suites pass.

## WP-2. The measurement tool (criteria 2, 3, 4)

**Branch:** `phase5-compare-voice`. **Owns:** a new `crates/jeuvoice-omnivoice/examples/compare_voice.rs`, a new `scripts/compare-voice.ps1`, and the development log.

**Goal:** one command that measures the Phase 5 criteria on s1, s2 and s3 against the Python engine. This package does not need WP-1: it calls `Voice` directly.

Steps:

1. A pure module (plain tests, no GPU) that compares two waves: the duration difference in percent, the RMS difference in dB, and the length of the silence at each end.
2. The example renders each script `RUNS` times (default 5) in one process after one warm-up run, and writes the median time, the per-stage times (token stage, decoder, post-process), and the WAVs.
3. The script runs the Rust example and the Python engine render of the same scripts, each in its own process. It samples `nvidia-smi --query-gpu=memory.used` every 100 ms (peak minus idle) and prints the criteria table. Read `scripts\compare-whisper.ps1` first: it has the `$p.Handle` fix for `Start-Process`.
4. **Explain R1.** Measure the token stage of the service against `examples/render_tokens.rs` on the same machine state (warm, the same `Params`, the same seed). Find where the 1.1 s goes. Measure each candidate of R1 on its own. Report the numbers. Do not change model code in this package. Send a fix to WP-1 or to the supervisor.
5. Put the WAV pairs in `target\compare\voice\` for the user's ear check, with the same script and the same voice.

**Done means:** the table of criteria 2, 3 and 4 with medians, the explanation of the R1 gap with numbers, and the WAV pairs.

## WP-3. The Turkish normalizer (P3)

**Branch:** `phase5-trnorm`. **Owns:** a new module for the normalizer (in `crates/jeuvoice-omnivoice/src/` next to `parts.rs`, or in `jeuvoice-core` if `jeuvoice_core::turkish` is the better home: decide and say why), a new `tools/reference/trnorm_reference.py`, its vector file, and its tests. Plus the one call in `parts.rs` that runs the normalizer before `clean`.

**Goal:** the engine's `trnorm.normalize` in Rust, so a script with numbers sounds the same as with the engine.

Steps:

1. Read the engine's `trnorm` (about 1900 lines, five modules) and list its rules in the order that it applies them. Write the list into the plan.
2. The reference tool runs the engine's `normalize` over a corpus and writes the input and output pairs to a JSON file. The corpus must cover: cardinals, ordinals, decimals with a comma, percentages, thousands with a dot, dates, times, currency, abbreviations, symbols, and the plain text that must not change. Take real sentences from the user's scripts in the repository where they exist. At least 300 cases.
3. Port the rules one group at a time. Each group: its cases first (they fail), then the code. `jeuvoice_core::turkish` has cardinals and ordinals for the script check. It drops punctuation, so reuse its number words, not its whole function.
4. Change `digits_stay_digits_until_the_normalizer_is_ported` into a test that digits become words, and add digit cases to `parts_vectors.json` with `parts_reference.py`.

**Done means:** all corpus cases equal the engine, and `tests/parts.rs` has digit cases that pass. Report any rule that the port leaves out, with an example.

## WP-4. The training helpers (P6)

**Branch:** `phase5-train-helpers`. **Owns:** a new Rust module for the data preparation (next to the app's training code, or in `jeuvoice-core`), a new reference tool for the manifests, and their tests. Not the app UI.

**Goal:** `prep_clean`, `prep_hf`, `prep_manifest` and `fetch_adapter` in Rust, with the same output files as the engine.

Steps:

1. Read the engine's `dataprep.py` and the `/prep/*` and `fetch_adapter` routes of `server.py`. List the file names, the JSON fields and the audio steps.
2. A reference tool runs the engine's helpers on two small clip sets and writes the outputs (the WAVs and `train.jsonl`, `dev.jsonl`).
3. Port with tests first. `audio_prep` already has the silence removal and the resampler. Reuse them.
4. `fetch_adapter`: a small HTTP download with the same folder layout and a plain error for a missing repo or a bad token.

**Done means:** the manifests equal the engine's line by line, the WAVs equal within 1e-6, and the adapter download writes the same files.

## After the four packages (the supervisor, not a subagent)

1. Merge the four branches into one Phase 5 branch, in the order WP-2, WP-3, WP-4, WP-1, and run all five suites.
2. Run `scripts\compare-voice.ps1` and fill in the criteria table.
3. P7: remove the Python setup steps and the Python archive from the bundle, only when all criteria pass and the user agrees.
4. Delete `engine/` and `crates/jeuvoice-engine-client` only after P7, and only when the user says so.
5. P4, the pitch shift, last.

---

# Part C: decisions for the user

1. **A flag for the rollout.** The Rust voice path runs only with `JEUVOICE_RUST_VOICE=1` until all seven criteria pass, as Whisper did in Phase 1. Recommended.
2. **One model family on the card.** A switch between transcription and rendering then reloads a model (about 6 s for the voice, measure Whisper in WP-1). The alternative is a slower render for every switch with a full card (measured: 202 s). Recommended: one family.
3. **Criterion 2 may need speed work.** If WP-2 confirms that the warm service needs more than 3.0 s, the choice is a performance package (the Phase 2 open items E3 and D6) or a new target. Only the user can change a criterion.
4. **The order of P3.** Without the normalizer, a script with numbers sounds different from the engine. Recommended: WP-3 must pass before the Rust path becomes the default.
