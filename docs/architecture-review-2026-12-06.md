# JeuVoice architecture review

Date: 2026-12-06.

Scope: branch `integration` in `D:\MLProjelerim\jeuvoice-review` (main plus `autofix` and `pron-ipa`). This review read the Rust workspace and did not change code. No GPU build and no GPU run.

Build status at review time: `cargo test -p jeuvoice-app` passes (291 passed, 21 ignored). The default `cargo test` has one failing target, `jeuvoice-omnivoice --test parts` (S7). `cargo test --workspace` fails before tests because it includes the GPU crate (B4).

The review is critical but constructive. Each finding names a file and a line, says why it matters, and gives a concrete fix. Effort: S is under 2 hours, M is under 1 day, L is over 1 day. Risk is the risk of the change itself.

## Summary: the five most important findings

| # | Finding | Severity | Effort | Risk |
|---|---|---|---|---|
| S7 | The default plain test suite fails on `integration`. The open pronunciation list applies `Last of Us -> last of as`, so `plan_parts` loses the quote and emits `the last of as'ta`. The engine parity test fails. | High | S/M | Medium |
| C1 | Voice actions can start overlapping jobs, lose edits, and write the same take files. The buttons check the Voices tab's busy flag, not the Voice tab's. `VoiceTab::generate` has no guard. A Retake clicked during engine start later runs a full Generate. | High | M | Medium |
| C2 | Every project change spawns a thread that writes the same `project.json.tmp` and renames it. Two saves can interleave, an older snapshot can overwrite a newer one, and a crashed save can leave a damaged file. | High | S | Low |
| C4 | The long-lived GPU workers have no panic boundary. A missing checkpoint tensor panics the voice or encoder worker. The job stays Running for up to 30 minutes, the card stays "held", and the app needs a restart. The Whisper worker already catches panics. | High | S | Low |
| C5 | One `LazyWhisper` cache serves three callers, and it ignores the per-call `use_gpu`. The app can run Whisper on the CPU while the GPU is free, or reuse a GPU model for a CPU-only request. A long transcription makes the next voice load fail after 5 seconds. | High | M | Medium |

The structural cause behind C1 and C4 is D1: the render pipeline is copied three times, plus autofix, checkpoint and preset flows. There are four `wait_job` implementations and about ten pending/working booleans. D1 is not in the top five only because the bugs above are more urgent.

### Proposed order of work

1. **Make the plain suite green (S7).** Stop applying the open pronunciation list automatically, or remove the bad phrase row and add the regression test. The parity test must pass before any other change lands.
2. **Stop overlapping jobs (C1).** Add one guard and one job state. Disable every voice action while a voice job runs. Queue one pending action and replay it. This is small and prevents lost work.
3. **Make saves safe (C2).** Use one writer thread that keeps only the newest project. Write a unique temp file and rename it. Do the same for the training project.
4. **Catch worker panics (C4).** Wrap each command in `catch_unwind`. Mark the job Failed, release the card, and leave the worker alive. The Whisper worker shows the pattern.
5. **Use one Whisper service (C5).** One worker, one job at a time, cache keyed by device and model. Remove the two `SpeechService` instances and the direct calls from the Voice tab.
6. **Move disk and DSP work off the UI thread (P1, P2).** Build the timeline, run the burst detector, and analyse pronunciation on a worker. Cache the result by script and dictionary revision.
7. **Fix save and error details (E1, E3).** Remove the silent `unwrap_or_default` preset and translate errors by type, not by matching English text.
8. **Extract the render pipeline and state machine (D1, C9, C10).** Do this after the fixes above. The tests make the move safe.
9. **Add the missing tests and a CI gate (T1, T2, B1).** Add tests for concurrency, panics, device cache, and the save writer. Add a plain-crate CI job with fmt and clippy.

## Measurements

Method: line counts with `Get-Content`, function lengths with a brace scanner that ignores strings and comments, counts with `rg`, `cargo clippy -p <crate> --all-targets` for the plain crates, `cargo fmt --all -- --check`, and `cargo test -p jeuvoice-app`. The GPU crate was not linted or built.

| Metric | Value |
|---|---|
| Rust files | 278 |
| Lines, all files | 73,776 |
| Lines, production | 53,605 |
| Lines, tests and examples | 20,171 |
| Test functions (`#[test]`, grep) | 1,088 |
| Ignored tests (`#[ignore]`, grep) | 107 |
| `cargo test -p jeuvoice-app` | 291 passed, 21 ignored, 22.1 s test time; 6 min with a cold compile |
| `cargo test` (default members) | fails at `jeuvoice-omnivoice --test parts`; the app binary passed; see S7 |
| `cargo test --workspace` | fails before tests (`E0554` in `cuda-macros`); see B4 |
| `todo!` / `unimplemented!`, production | 0 |
| `unwrap()`, production | 16 |
| `expect()`, production | 70 |
| `panic!`, production | 20 |
| `unsafe` tokens, production | 434 |
| Clippy warnings, plain crates | about 116 |
| `cargo fmt --check` | fails |

### Lines per crate

| Crate | Files | Lines |
|---|---:|---:|
| `jeuvoice-app` | 63 | 26,783 |
| `jeuvoice-omnivoice` | 60 | 16,698 |
| `jeuvoice-gpu` | 66 | 13,222 |
| `jeuvoice-core` | 43 | 9,371 |
| `jeuvoice-whisper` | 41 | 6,469 |
| `jeuvoice-kaggle` | 5 | 1,233 |

### The 20 largest production files

| Lines | File |
|---:|---|
| 3,853 | `crates/jeuvoice-gpu/src/kernels/mod.rs` |
| 2,894 | `crates/jeuvoice-app/src/voice/state.rs` |
| 1,711 | `crates/jeuvoice-omnivoice/src/trnorm/mod.rs` |
| 1,387 | `crates/jeuvoice-app/src/train/state.rs` |
| 1,196 | `crates/jeuvoice-app/src/services/local_engine.rs` |
| 1,114 | `crates/jeuvoice-gpu/src/bin/gpu-bench.rs` |
| 1,005 | `crates/jeuvoice-app/src/voice/autofix.rs` |
| 975 | `crates/jeuvoice-app/src/voice/view.rs` |
| 745 | `crates/jeuvoice-core/src/pron_g2p.rs` |
| 727 | `crates/jeuvoice-omnivoice/src/weights.rs` |
| 719 | `crates/jeuvoice-omnivoice/src/audio_encode.rs` |
| 715 | `crates/jeuvoice-omnivoice/src/decode.rs` |
| 673 | `crates/jeuvoice-app/src/transcribe.rs` |
| 671 | `crates/jeuvoice-omnivoice/src/lang.rs` |
| 586 | `crates/jeuvoice-core/src/pronounce.rs` |
| 581 | `crates/jeuvoice-omnivoice/src/service.rs` |
| 530 | `crates/jeuvoice-app/src/train/run.rs` |
| 497 | `crates/jeuvoice-gpu/src/ops/audio.rs` |
| 495 | `crates/jeuvoice-omnivoice/src/trnorm/lexicon.rs` |
| 486 | `crates/jeuvoice-app/src/state.rs` |

### The 15 longest functions

| Lines | Function |
|---:|---|
| 296 | `voice/autofix.rs:210` `run` |
| 262 | `omnivoice/decode.rs:453` `decode_inpaint` |
| 231 | `voice/state.rs:2604` `run_inpaint_takes` |
| 191 | `whisper/decode/window.rs:130` `transcribe_tokens` |
| 185 | `voice/view.rs:450` `pronunciation_panel` |
| 171 | `services/local_engine.rs:455` `worker_loop` |
| 162 | `voice/state.rs:2434` `run_retakes` |
| 162 | `voice/state.rs:2269` `run_generate` |
| 157 | `gpu/kernels/mod.rs:3128` `flash_attn_tc128_f16` |
| 149 | `omnivoice/weights.rs:333` `load_cached` |
| 149 | `omnivoice/forward.rs:73` `forward_inner` |
| 148 | `voice/state.rs:1983` `poll` |
| 144 | `whisper/decode/token_times.rs:81` `token_level_times` |
| 144 | `gpu/kernels/mod.rs:2970` `flash_attn_tc_f16` |
| 139 | `gpu/kernels/mod.rs:2393` `flash_attn_f16` |

### Test volume by crate

| Crate | Tests | Ignored |
|---|---:|---:|
| `jeuvoice-app` | 312 (cargo) | 21 |
| `jeuvoice-omnivoice` | 261 | 42 |
| `jeuvoice-core` | 219 | 7 |
| `jeuvoice-gpu` | 149 | 1 |
| `jeuvoice-whisper` | 96 | 26 |
| `jeuvoice-kaggle` | 19 | 1 |

## 1. Crate and module structure

### S1. `jeuvoice-core` is a grab bag (medium, L, medium risk)

Where: `crates/jeuvoice-core/src/lib.rs:2-19`.

The crate holds audio decode and resample, projects, presets, terms, transcript, script diff, subtitles, splice, queue, burst detection, the Kaggle bundle and notebook, Hugging Face downloads, and training data prep. Everything depends on it. The `zip`, `tar`, `ureq`, `hound` and `realfft` dependencies are compiled for every build, even when only audio is used.

Why it matters: the boundary gives no help. A change to the Kaggle bundle can break the audio path at compile time. The crate is also the place where new helpers land by default, so it keeps growing. The 9,371 lines are spread over 19 public modules with no facade.

Fix: split by feature. Keep `audio`, `peaks`, `transcript`, `script_diff`, `subtitles` and `turkish` in core. Move the Kaggle bundle and notebook to `jeuvoice-kaggle` (it already knows Kaggle shapes), and the model/adapter downloader plus `train_prep` to a `jeuvoice-train` or `jeuvoice-hub` crate. Use Cargo features if a full split is too large. A `pub use` facade hides the module layout from the app.

### S2. The voice crate depends on the speech-to-text crate for a test (medium, S, low risk)

Where: `crates/jeuvoice-omnivoice/Cargo.toml` (optional `jeuvoice-whisper` dependency), `crates/jeuvoice-omnivoice/tests/inpaint_gpu.rs`.

`jeuvoice-omnivoice` is the text-to-speech crate. It takes an optional dependency on `jeuvoice-whisper`, and its `cuda-kernels` feature enables `jeuvoice-whisper/cuda-kernels`. The only use is the ignored GPU acceptance test for the inpaint path. This reverses the natural direction: TTS should not know about ASR.

Why it matters: the dependency makes the voice crate pull Whisper into any GPU build, adds a second GPU model to the voice test binary, and hides the coupling from new readers. It also makes the voice crate's feature graph harder to reason about.

Fix: move `tests/inpaint_gpu.rs` to `jeuvoice-app` or a small `jeuvoice-integration` test crate. Remove the optional dependency from `jeuvoice-omnivoice`.

### S3. The public surface is much larger than the used surface (medium, M, low risk)

Where: `crates/jeuvoice-omnivoice/src/lib.rs:10-44`, `crates/jeuvoice-core/src/lib.rs`, `crates/jeuvoice-app/src/main.rs:8-25`.

`jeuvoice-omnivoice` exposes 28 public modules, including `weights`, `forward`, `inputs`, `audio_weights`, `audio_encode_weights` and `compare`. `jeuvoice-app` has 40 public modules and 522 public items. The app is a binary, so `pub` mostly means "visible to tests and sibling modules". It hides which items are real interfaces.

Why it matters: every public field and function is a promise. The state structs expose 40 to 70 public fields. It is hard to change an invariant without touching many call sites.

Fix: make the crate root a facade. Export `Voice`, `PartRequest`, `InpaintRequest`, `Tokens`, `HostWeights` and the error type. Keep the rest `pub(crate)` and use `#[cfg(test)]` accessors. In the app, default to `pub(crate)` and add `#![warn(unreachable_pub)]` or `#![deny(unreachable_pub)]` in the binary. This is mechanical and low risk.

### S4. Three text pipelines and two pronunciation layers share helpers but not an entry point (medium, M, medium risk)

Where: `crates/jeuvoice-core/src/pronounce.rs`, `crates/jeuvoice-core/src/pron_g2p.rs`, `crates/jeuvoice-omnivoice/src/trnorm/mod.rs`, `crates/jeuvoice-omnivoice/src/parts.rs:161`.

The order is: user dictionary, built-in table, open list, circumflex, then `trnorm`, then the Turkish lowercasing and respell. Each layer has its own table loader, Turkish case helper, and suffix logic. `parts.rs` calls `pronounce::apply`, then `clean`, then `apply_respell`. `trnorm` reimplements `tr_lower`, `tr_upper`, `escape` and suffix handling that also exist in core.

Why it matters: the output depends on the order, and the order is documented in three places. A new rule can be added in the wrong layer. Tests cover each layer but not the combined order for a mixed script. S7 is a concrete failure of this pipeline in the current branch.

Fix: keep the layers, but expose one `TextPlan::for_script(script, terms)` entry point in `jeuvoice-omnivoice`. It applies the layers in the documented order and returns the parts and the applied flags. Move the shared Turkish case and suffix functions to one module. Add one end-to-end test with a script that uses a user entry, an open-list word, a circumflex word, a number, and a respell.

### S5. Duplicate rounding and download rules (low, S, low risk)

Where: `crates/jeuvoice-app/src/voice/take_parts.rs:65` and `crates/jeuvoice-omnivoice/src/join.rs:8`. The parts manifest caps a pause at 5 seconds: `join_parts` uses `.min(rate * 5)`, while `pause_samples` does not. A pause over 5 seconds makes the manifest offsets disagree with the joined audio. The Advanced field accepts any positive pause.

Also: `crates/jeuvoice-whisper/src/model.rs:22` has a second model downloader. It has no resume, no disk-space check and no Hugging Face token. The voice model downloader in `crates/jeuvoice-core/src/model_download.rs` has all three.

Why it matters: the offset bug breaks part replacement after a long pause. The second downloader gives a worse error path on a flaky connection, and the two paths will drift.

Fix: one `gap_samples(pause, rate)` function used by both join and manifest. One downloader in core with a `ModelSpec` for Whisper and OmniVoice. Reuse the tested resume and disk logic.

### S6. The app's modules import each other's internals (medium, M, medium risk)

Where: `crates/jeuvoice-app/src/train/checkpoints.rs:14` imports `voice::state::{VoiceTab}`. `crates/jeuvoice-app/src/voices/state.rs:22` imports `voice::preset_editor::{PresetEditor, load_model}`. `crates/jeuvoice-app/src/voice/state.rs` calls `train`? It does not, but `state.rs` wires all tabs with `transcribe.engine_mut()`.

The `EngineService` lives in `TranscribeTab`, so the Train, Voice and Voices tabs reach it through the Transcribe tab. `App::poll` passes `&mut s.transcribe` into other tabs. The Voice tab also calls Whisper directly instead of the shared `SpeechService`.

Why it matters: the tab that happens to own the engine is an accident of history. A test of the Voice tab must build a whole `App`. A future tab must learn the same reach-through. Moving the engine or the speech service touches every tab.

Fix: move `EngineService`, `SharedPlayer` and `SpeechService` into `App` or a `services::Runtime` struct. Give each tab a narrow handle. Tabs should not need `&mut TranscribeTab`. This is a mechanical move, best done after the pipeline extraction.

### S7. The plain test suite fails on the new pronunciation list (high, S/M, medium risk)

Where: `crates/jeuvoice-core/data/pron_foreign_open.tsv:150` holds the row `Last of Us -> last of as`. `crates/jeuvoice-core/src/pronounce.rs:420` and `:429` apply the open list automatically in `apply()` (via `open_phrase` and `open_word`). `crates/jeuvoice-omnivoice/src/parts.rs:171-172` calls `apply` before `clean`, and `clean` applies the quote terms at `:88-100`. The quote replace therefore no longer sees the phrase.

Evidence: `scripts\cargo.cmd test` (default members) fails at `jeuvoice-omnivoice --test parts`. A `--no-fail-fast` run shows only this one failing target. The case `mixed` gets `the last of as'ta bu sahne herkesin aklında kaldı.` and the test wants `"The Last of Us"'ta bu sahne herkesin aklında kaldı.` (`crates/jeuvoice-omnivoice/tests/parts.rs:41`). A focused probe shows the cause: `pronounce::apply("The Last of Us")` returns `"The Last of as"`. The phrase row replaces three words, then the quote replace cannot match.

`trnorm_vectors` still passes, so `trnorm` is not the cause. The open list is.

Why it matters: the newest merged code does not pass its own engine parity test. Any script with this title gets the wrong spoken form. The same class of bug can hit every phrase in the 316-row open list. The list is also marked "suggestions, not user-approved" in its own header (`pronounce.rs:49`), yet `apply` uses it without asking, and `analyze` marks those rows `confirmed: true` (`:552`). The module doc at the top says a rule suggestion is never applied until the user accepts it. The code does the opposite.

Fix: a quick fix is to delete the `Last of Us` row and rerun `cargo test -p jeuvoice-omnivoice --test parts`. The architectural fix is to stop applying the open list in `apply()`. Keep it for `suggestion_for_word` and the panel, where the user can accept a row. If some open rows are trusted, move them to the built-in table after review. Add the failing string as a regression test. The change alters the sound of scripts that relied on the open list, so run the pronunciation review files (`tests/data/g2p_compare.tsv`, `g2p_round2.tsv`) and the ear check. Effort S to stop the auto-apply, M to re-review the list.

## 2. State and concurrency in the app

### C1. Voice actions can overlap and lose work (high, M, medium risk)

Where: `crates/jeuvoice-app/src/voice/view.rs:337` (Generate), `:192` (Retake), `:199` and `:806` (Try 3 more), `:411-432` (word actions), `:845` (Fix bursts). All these buttons check `!s.voices.is_busy()`. That is the Voices tab's busy state, not `s.voice.is_busy()`. `VoiceTab::generate` (`voice/state.rs:552`), `retake`, `start_retakes` (`:820`), `start_inpaint` (`:1570`) and `start_autofix` (`:1287`) do not guard either.

What happens: a second Generate can run while the first render runs. Both jobs queue on the one engine worker, but both app workers use the same `.parts` folder (`voice/state.rs:2324`, `:2500`, `:2688`) and compute the same take id from the same project snapshot. They can write `part_1.wav` and `p00_t1.wav` over each other. The later `VoiceEvent::Done` replaces `self.project` with its stale clone, so edits made in between are lost. The autofix worker also holds a project clone and saves it at the end (`autofix.rs:520`).

A related bug: when the engine is not ready, `generate`, `start_retakes` and `start_inpaint` all set `pending_generate = true` (`voice/state.rs:564`, `:832`, `:1582`). `App::poll` sees the flag and calls `s.generate_voice()` (`state.rs:478`). A Retake or Redo word clicked during engine start therefore runs a full Generate later.

Why it matters: this is silent data loss and extra GPU time. It is possible on the first seconds after launch and on any slow machine.

Fix: one guard in every action (`if self.is_busy() || self.autofixing { return; }`), and disable the buttons with `!s.voice.is_busy()`. Replace `pending_generate: bool` with a `PendingAction` enum (`Generate`, `Retakes { regions }`, `Inpaint { plan }`, `Autofix { targets }`). In `App::poll`, replay the stored action, not always Generate. Add a test that presses Generate twice and asserts one job and one take id.

### C2. Project saves are not serialized and are not atomic across writers (high, S, low risk)

Where: `crates/jeuvoice-app/src/voice/state.rs:720-732` and `crates/jeuvoice-core/src/project.rs:175-183`.

`save_project_async` spawns a new thread for every change. All threads write `project.json.tmp`, then rename it. `std::fs::write` truncates and writes. Two writers on the same temp file can interleave. Even when the rename is clean, the last writer wins. A snapshot taken before a newer edit can overwrite the newer project. A crash between create and rename leaves a truncated temp file, and the next save starts from a broken state.

The training tab has the same problem in `crates/jeuvoice-app/src/train/state.rs:1342-1347`: it serializes and writes `train_project.json` on the UI thread, with no temp file and no error report.

Why it matters: the project is the only copy of the edit list and the take references. Losing it loses the task.

Fix: one save worker. It receives the newest `Project` on a channel and coalesces updates. It writes a unique temp file (`.tmp-<pid>-<n>`), calls `sync_all`, then renames. The UI never waits. `project::save` should require a unique temp name or own the writer. Do the same for the training project. Add a test with two rapid edits that asserts the final JSON holds the second edit.

### C3. The pending action bool changes the user's intent (medium, S, low risk)

This is part of C1. It is listed separately because it is easy to fix and easy to test.

Where: `voice/state.rs:564`, `:832`, `:1582` and `app/state.rs:478`.

Fix: the `PendingAction` enum from C1. A test should set the engine to Off, call `retake`, switch to Ready, poll, and assert that a retake job ran and no full render ran.

### C4. Panics in the GPU workers poison the card and the job table (high, S, low risk)

Where: `crates/jeuvoice-app/src/services/local_engine.rs:455-625` (`worker_loop`), `crates/jeuvoice-omnivoice/src/audio_encode.rs:688-720` (`encoder_worker`). The Whisper worker already does it right: `crates/jeuvoice-whisper/src/cuda/transcriber.rs:85-112` wraps the load and every job in `catch_unwind`.

A panic is reachable with user input. A local or base checkpoint that lacks a tensor hits `OmniVoiceWeights::get` (`omnivoice/weights.rs:610`), `AudioWeights::get` (`audio_weights.rs:41`) or `EncoderWeights::get` (`audio_encode_weights.rs:35`). Those functions panic. A bad tensor shape hits `Tensor::rows` or an arena assert. The panic unwinds the worker thread. The job row stays `Running`. `VoiceTab::poll` never gets an event, so the status stays Working until the 30-minute `wait_job` timeout. The `holds` flag stays true, so the card owner sees the voice as holding the card and waits 5 seconds on every later acquire. The encoder thread is worse: `HOLDS` stays true and every later prompt call fails with "encoder thread stopped" until restart.

Why it matters: one bad checkpoint turns a render error into a stuck app. The user sees no error, cannot cancel, and must restart.

Fix: wrap each command body in `catch_unwind(AssertUnwindSafe(...))` in `worker_loop` and `encoder_worker`. On panic, set the job to `Failed` with a plain message, clear `holds`, release the card, and continue the loop. The encoder worker must drop its model and clear `HOLDS` the same way. In addition, change the three `get` functions to return `Result<&Tensor, String>` and let the caller report "the model file is missing a tensor". Add a test that sends a panic to the fake worker and asserts the job ends Failed and the card is released.

### C5. One Whisper cache serves three callers and ignores the per-call device (high, M, medium risk)

Where: `crates/jeuvoice-app/src/main.rs:165-200` (`LazyWhisper::transcribe`), `:171` (the cache read ignores `opts.use_gpu`), `:57` (`Tracked::transcribe`). Callers: `crates/jeuvoice-app/src/transcribe.rs:163` and `crates/jeuvoice-app/src/train/state.rs:257` each create a `SpeechService` with its own worker. The Voice tab calls the transcriber directly at `voice/state.rs:2394`, `:2561`, `:2795`, and `autofix.rs:411`, `:941`.

Two effects:

1. If the cache already holds a model, `opts.use_gpu` is ignored. A CPU whisper.cpp model loaded during a voice render stays in use when the user opens Transcribe with the GPU free. A GPU model loaded in Transcribe stays in use for a voice worker that asked for CPU. The load only happens when the slot is empty.
2. Three workers can call the same `WhisperContext` at the same time. `Transcriber` is `Send + Sync`, but whisper.cpp expects one state per thread and one context owner. At best this serialises inside whisper.cpp. At worst it is a data race.

Also, `generate_voice` calls `drop_loaded_model` (`app/state.rs:262`), which clears the slot and releases the card name, but an in-flight transcription keeps a clone. The card owner then waits 5 seconds for the model to drop (`card.rs:48`, `:121`) and fails the voice load with "the transcription model did not free the graphics card". A 10-minute transcription therefore blocks voice rendering.

Why it matters: wrong device choice is a silent 5 to 10 times slowdown. Concurrent calls are a correctness risk. A long transcription makes Generate fail with a confusing error.

Fix: one `WhisperService` in `App`, with one worker thread and one job queue. Cache the model as `Option<(Device, Loaded)>`, and reload when the request device differs. Cancel or queue a card switch instead of failing after 5 seconds. The Voice tab submits samples to the same service. If a single shared service is too large a change, at least key the cache by `(use_gpu, model_path)` and serialise calls with a mutex.

### C6. "Restart engine" blocks the UI for up to 120 seconds (medium, S, low risk)

Where: `crates/jeuvoice-app/src/settings_tab.rs:383` calls `s.transcribe.restart_engine()` on the UI thread. It reaches `services/engine.rs:171-179`, which calls `api.unload()`. `LocalEngine::unload` (`local_engine.rs:385-390`) sends `Command::Unload` and waits up to `REPLY_LIMIT` (120 seconds). The worker reads the command only after the current render ends. A render can take minutes.

Why it matters: the window freezes and the user cannot cancel. The button looks like a crash.

A second recovery gap: `VoicesTab.engine_api` is cached on first use (`voices/state.rs:229-235`), and `App::poll` sets `train.engine_api` only while it is `None` (`state.rs:434-436`). After "Restart engine", both tabs keep the old `Arc<dyn EngineApi>`. The Voices tab then cannot use the new engine, which is the tab that needs the restart most.

Fix: run the restart on a worker and show a "restarting" status. Or add a `cancel` call before the unload and make `unload` non-blocking (send, poll the job table). Never call a 120-second wait from the UI thread. Clear the per-tab engine caches on restart, or stop caching the engine and ask `EngineService` for a handle per job.

### C7. Autofix unloads the model and throws away the host weight copy (medium, S, low risk)

Where: `crates/jeuvoice-app/src/voice/autofix.rs:394` calls `let _ = api.unload()`. `LocalEngine::unload` sends `keep_host: false` (`local_engine.rs:385-390`), and `RustVoice::unload` drops both the GPU copy and the 1.17 GB host copy (`local_engine.rs:1179-1186`).

The autofix phase 2 needs the card for Whisper. The voice model must go. But the host copy should stay so the next render is the measured 2.5-second host-to-device load, not a 5 to 18-second disk load plus adapter merge.

Why it matters: the user pays a cold load after every burst fix. On a machine with 6 GB free, the app already paid the RAM cost for the host copy.

Fix: add `EngineApi::release_card()` (or an `unload(keep_host: bool)` flag) that calls `VoiceCard::unload` semantics. Autofix uses it. Add a test that asserts the host copy survives an autofix and is used by the next load.

### C8. Finished jobs stay in memory forever (low, S, low risk)

Where: `crates/jeuvoice-app/src/services/local_engine.rs:250-290` (`Table`) and `crates/jeuvoice-app/src/services/prep_jobs.rs:35-45`.

The job tables keep every `JobStatus` and every cancel flag for the process lifetime. A prep job result can hold thousands of `PrepClip` rows with text. A long session with many runs grows without bound.

Why it matters: memory growth is slow and hidden. The app is meant to stay open all day.

Fix: keep the last N jobs (for example 100) or prune finished jobs after the tab reads them. Prep results can be pruned after the Train tab applies them.

### C9. The same state lives in several places, and some sync paths are missing (medium, M, medium risk)

Where: `crates/jeuvoice-app/src/voice/state.rs` has `project`, `script_field`, `name_field`, `preset_name`, `pronounce`, eight `adv_*` fields, `render_stats`, `diff`, `timeline`, `retake_regions`, `picked_take`, `full_take`, `stretch`, `bursts`, `autofix_changes`, `burst_walk`, `pending_generate`, `pending_autofix`, `autofixing`, `burst_merge`, and more.

`read_advanced` (`:1825`), `sync_advanced_fields` (`:1783`), `sync_para_override_fields` (`:1802`) and `sync_pron_to_project` (`:1755`) copy values between the fields and the project. `undo` (`:1762`) and `redo` (`:1772`) replace `self.project` and rebuild the timeline, but they do not call `sync_advanced_fields` and do not refresh `self.pronounce`. A pronunciation change that is undone comes back on the next retake, because `read_advanced` writes `self.pronounce` back into the project (`:1841`).

Three smaller state bugs:

- `generate` only updates `project.preset` when it creates a new project (`:583-597`). Generating with another preset keeps the old preset name in `project.json`. Later retakes and autofix read `project.preset`.
- `new_project` seeds the terms from `default_terms()` (`:638`), not from `Settings.terms`. The shared English/quote/respell list in Settings is ignored if the user presses New first. A direct Generate uses the settings.
- `pron_save_form` (`:1705-1728`) deduplicates by keeping the first entry with the lowercased word. If the edited entry is not first, the edit is dropped.

Why it matters: the UI and the persisted project disagree after undo, after a preset change, and after a dictionary rename. The user sees one thing and the render uses another.

Fix: make the `Project` the single source of truth. The text fields are drafts with a dirty flag, applied through one `apply_edits` function. `undo` and `redo` must reload every derived field. Update `project.preset` and `project.render` on every Generate. Fix the dedup to keep the edited index. Add tests for undo after a pronunciation edit and for Generate with a changed preset.

### C10. The state machine is a set of booleans (medium, M, low risk)

Where: `voice/state.rs:330-390` (fields), `:1978` (`is_busy`), `app/state.rs:447-485` (poll wiring).

`is_busy` looks only at `VoiceStatus`. `autofixing` is separate. `pending_generate`, `pending_autofix`, `burst_merge`, `full_take` and `stretch` describe modes. The combinations are not all valid, but nothing prevents them. The UI has to know which flag to read. The Train tab has the same pattern (`open_tile`, `show_hf`, `review`, `editing`, `show_kaggle_form`, `show_recipe`, `confirm_start`, `show_script`, `export_pending`).

Why it matters: invalid combinations cause the bugs in C1 and C3. New code copies the pattern.

Fix: one enum per tab. For Voice: `Idle | Starting | Rendering(JobKind) | Autofixing | PickingBurst { walk } | Failed(String)`. For Train: `Board | Data { step } | Setup | Run { status }`. Store the pending action inside `Starting`. This also makes the view code a `match` instead of a pile of `if`s.

## 3. GPU and memory

### G1. Reuse the panic boundary from C4 at every GPU worker (high, S, low risk)

Where: `local_engine.rs:455`, `audio_encode.rs:688`. See C4. This is the most important memory and card issue: a panic leaves `holds` true and the arena alive until the thread dies, and the card owner cannot reclaim it.

### G2. A corrupt weight cache can request a huge allocation, and a failed write leaves a temp file (medium, S, low risk)

Where: `crates/jeuvoice-omnivoice/src/weights.rs:514-585`. `from_cache_file` reads `count` and `bytes` from the file and allocates `vec![...; count]` before it checks the file length. A damaged or hostile cache file can request gigabytes and abort the process. `CacheWriter` (`:242-275`) has no `Drop`. If an upload fails after the writer is created, a partial `merged-<key>.tmp` up to 1.2 GB stays on disk.

Why it matters: the cache is app-owned, so the attack surface is small. Disk leaks still matter on the 4 GB laptop with a small SSD.

Fix: validate `bytes` against the tensor shape and the file length before allocating. Cap the tensor count. Add `Drop` to `CacheWriter` that removes the temp file unless `finish` ran. Remove stale `*.tmp` files at startup.

### G3. Autofix keeps every candidate's full audio in RAM (medium, M, low risk)

Where: `crates/jeuvoice-app/src/voice/autofix.rs:361-377`, `:642-653`.

Phase 1 renders three candidates per flagged word and keeps `candidate16` (the full paragraph at 16 kHz) and `guard16` (a slice of it) for every candidate until phase 2. For 14 words and 3 candidates of a 30-second take this is about 80 MB. For 100 words and 60-second takes it is over 1 GB. The handoff already notes compression to temp files.

Why it matters: a long automatic run can exhaust RAM on a 16 GB laptop while the GPU work runs.

Fix: write each candidate's 24 kHz part and 16 kHz guard to the existing work directory (`autofix.rs:270`), keep only the path and score in memory, and read one candidate at a time in phase 2. The detector can run on the guard window instead of the whole candidate if the features allow it, or the mel features can be computed in phase 1 and stored (much smaller).

### G4. The same part audio is cloned four to five times per inpaint candidate (medium, M, low risk)

Where: `voice/state.rs:1508` (`part_samples: audio.samples[a..b].to_vec()`), `:2718` (`part_samples: plan.part_samples.clone()`), `local_engine.rs:405` (`spec.clone()`), `:739` (`part_samples: spec.part_samples.clone()`), `omnivoice/service.rs:238` (`take_samples`).

A 30-second part is 720k f32, about 2.9 MB. Four copies per candidate and three candidates per word is about 35 MB of transient copies. A 2-minute part is about 170 MB.

Why it matters: avoidable memory traffic and allocator pressure during the hottest path.

Fix: use `Arc<[f32]>` for part samples in `InpaintPlan`, `InpaintSpec` and `InpaintJob`. Slice with `Arc::clone`. The engine only reads the samples.

### G5. `Arena::new` checks free VRAM once and gives up (medium, S, low risk)

Where: `crates/jeuvoice-gpu/src/arena.rs:62-75`.

The check is good: it fails before allocating, with a plain error. On a 4 GB card the desktop and a previous model can hold memory for a moment after `cuMemFree`. The measured failures in the handoff are "the graphics card needs 114 MB of free memory" while the desktop holds 2.2 GB.

Why it matters: a transient shortage turns into a failed render. The user must click again.

Fix: retry the free-memory check a few times with a short sleep (for example 10 tries, 200 ms) before returning `OutOfMemory`. Optionally call `gpu.stream().synchronize()` and drop any cached graph before the retry. Keep the plain error after the retries.

### G6. The CUDA graph cache is unbounded, and every new part length pays a capture (low, M, medium risk)

Where: `crates/jeuvoice-omnivoice/src/decode.rs:575-605` and `omnivoice/weights.rs:104-110`.

The graph map is keyed by `(sequence length, logit row)`. Every distinct part length adds an entry for the process lifetime. Each new shape pays the warm-up and capture, measured at seconds for the first candidate. The handoff already shows the first candidate of a shape is slower.

Why it matters: a project with many different part lengths accumulates graphs and pays capture repeatedly. The host memory grows slowly. The device uses graph resources too.

Fix: keep a small LRU (for example 8 shapes) and evict the oldest graph. Or round the sequence length up to buckets (for example 128, 256, 512, 1024) and accept the extra padded work. Measure the trade-off with `gpu-bench`; do not guess.

### G7. A host-copy reload still reads the audio decoder from disk (low, S, low risk)

Where: `crates/jeuvoice-omnivoice/src/service.rs:157-167`.

`load_from_host` copies the main weights from RAM, then loads `AudioWeights` from the model folder and the BPE from disk. The measured 2.49-second reload includes that work. The main model is 1.23 GB; the audio tokenizer file is 0.81 GB. A host copy of the audio decoder would make the reload almost pure host-to-device.

Why it matters: reloads happen after every Whisper switch. The host copy threshold (6 GB free) may not leave room, so this is a trade-off, not a free win.

Fix: measure first. If the audio decoder load is a large part of the 2.49 seconds, keep a host copy of it under the same RAM budget. Do not add a second unconditional cache.

### G8. Some production unsafe blocks have no SAFETY comment (low, S, low risk)

Where: `crates/jeuvoice-app/src/setup/steps.rs:176-183` (the `GetDiskFreeSpaceExW` call), `crates/jeuvoice-omnivoice/src/weights.rs:571` and `:579` (`from_raw_parts_mut` into the cache buffer). A heuristic scan finds 26 unsafe blocks without a nearby SAFETY comment. Most are kernel blocks covered by one comment above several calls, so the real gaps are small.

AGENTS.md rule 3 says every unsafe block has a SAFETY comment. The GPU crate mostly follows it (207 unsafe blocks, 204 SAFETY comments).

Fix: add the three missing comments. Add a CI grep or a clippy lint for unsafe blocks without a comment. This is cheap and keeps the rule alive.

## 4. Error handling and i18n

### E1. Errors are translated by matching English strings (medium, M, medium risk)

Where: `crates/jeuvoice-app/src/core_text.rs:96-210`.

The app keeps a table of about 60 English error texts and their Turkish forms. `message()` matches the English text with `{}` holes and substitutes the parts. Any error text that is not in the table stays English. New errors in core, whisper, omnivoice or kaggle silently break the Turkish UI until someone remembers to add the pattern.

Low-level `TtsError` texts reach the screen directly. `RustVoice::render_with_tokens` and `inpaint` map `other.to_string()` to `RenderStop::Failed` (`local_engine.rs:1100-1108`, `:1170-1178`). The Voice status shows `crate::core_text::message(e)` (`voice/view.rs:938`), so a message such as "the voice could not be rendered: the inpaint span 5..5 is empty" stays English and technical.

Why it matters: the app is sold as a Turkish app for a Turkish team. English technical text in an error is a product defect. The reverse table is fragile.

Fix: give every user-facing error a stable code or a small enum. The app maps the code to a localized string. Keep the detail in a `detail` field for the log, not the screen. Start with `TtsError` and `WhisperError`; the core errors already have variants, so they are easy. Use `thiserror` only if it helps; the current hand-written `Display` is fine. Add a test that every variant has a Turkish message.

### E2. `WhisperError` throws away the detail (low, S, low risk)

Where: `crates/jeuvoice-whisper/src/lib.rs:24-52`.

`Display` for `ModelLoad`, `Transcribe`, `Download` and `Io` ignores the inner string. The user gets the same sentence for every cause. The detail is printed to stderr in `main.rs:117`, but a release build has no console. Debugging a user report is hard.

Why it matters: support cost. The user cannot say what failed.

Fix: keep the plain sentence, and add the detail to the log file (the app has no log file yet; that is a separate finding). Or include a short detail in the message when it is safe (for example the file name, not the full OS error).

### E3. Autofix silently falls back to the default preset (medium, S, low risk)

Where: `crates/jeuvoice-app/src/voice/autofix.rs:794-800`.

`render_request` builds the wire preset with `serde_json::from_value(...).unwrap_or_default()`. If the preset conversion fails, the render runs with default guidance 2.5, no reference audio, no reference prompt, and no terms. There is no error. The voice and the sound are wrong, and the user sees a normal take. The other flows return "The preset is broken. Make it again in the preset editor." (`voice/state.rs:2304-2310`).

Why it matters: a silent wrong render is worse than a failed render. The burst picker may mark the wrong take as best.

Fix: return `Result<RenderRequest, String>` and let the caller fail with the same plain message. Share one `wire_preset` helper with the other flows so the bug cannot come back in one copy.

### E4. Panics on model invariants are user-reachable (high, S/M, low risk)

Where: `omnivoice/weights.rs:610`, `audio_weights.rs:41`, `audio_encode_weights.rs:35`.

The comment says a missing name is "a bug in the forward pass, not user input". That is true for the shipped checkpoint. It is not true for a local checkpoint folder, a base model from Hugging Face, or a partially downloaded adapter, all of which the app accepts. The panic then hits C4.

Why it matters: a wrong folder should give "this folder is not an OmniVoice model", not a stuck app.

Fix: return `Result<&Tensor, String>` and check the model folder at load time. Walk the weight index and the config once. If a required name is missing, fail the load with the missing name. This is also a faster failure.

### E5. A dead worker still reports "ready" (medium, S, low risk)

Where: `services/local_engine.rs:372-383` (`health`) and `services/engine.rs:125-138`.

`health` reads the table and returns `ok: true` and `model_loaded` from the table. It never asks the worker whether it is alive. After a panic, the Settings tab says the engine is ready. A new job then fails with `Stopped` only when the channel send fails.

Why it matters: the user sees a healthy engine and a failed action. The state is misleading.

Fix: keep a `worker_alive: AtomicBool` set by the worker. `health` returns `ok: false` with "The voice engine stopped. Click Restart engine." when it is false. Or use a monitor channel.

### E6. Error text style is mixed (low, S, low risk)

Where: `omnivoice/lib.rs:56-75` (lowercase "the model could not load"), `whisper/lib.rs` (sentence case), `gpu/error.rs` (sentence case), `kaggle/lib.rs` (sentence case). Some errors end with a period, some do not. Some start with "The", some with "the".

Why it matters: this is a product, and errors are part of the product. It also makes the string table in E1 harder to maintain.

Fix: pick one style (sentence case, active voice, a period) and apply it when the error types are touched for E1. Do not do a mass rewrite on its own.

## 5. Design patterns

### D1. Extract one render pipeline (medium, L, medium risk)

Where: `voice/state.rs:2269` (`run_generate`), `:2434` (`run_retakes`), `:2604` (`run_inpaint_takes`), `autofix.rs:210` (`run`), `train/checkpoints.rs:143` (`render_checkpoint`), `voice/preset_editor.rs:352` (`load_model`).

Every flow repeats the same steps: release the encoder, resolve the adapter, load the model, wait for the load, build a wire preset with reference audio and prompt, render or inpaint, wait, read the part WAVs, join them, write the take WAV, save the parts, transcribe, update the project, save the project. The differences are the region and the number of takes.

Why it matters: this is the main source of drift. C1, C2, C3, C7 and E3 all live in one of the copies. A fix in one copy does not reach the others. The load/render/transcribe sequence is also where most of the blocking waits are.

Fix: one `TakeBuilder` with small steps:
- `prepare(preset, settings) -> Prepared` resolves the adapter and loads the model.
- `render_parts(prepared, request, cancel, progress) -> Vec<PartAudio>`.
- `build_take(parts, pause, out_dir) -> Take` joins the wave and saves the parts.
- `transcribe(take, language, device) -> Vec<Word>`.
- `commit(project, take) -> Project` inserts the take and updates the words.

The `run_*` functions become thin policy: how many takes, which region, and what to do on cancel. Move `wait_job` into one `services::jobs` helper. This is a large mechanical change. The existing app tests with the fake engine make it safe.

### D2. Split `EngineApi` (medium, M, low risk)

Where: `crates/jeuvoice-app/src/services/engine_api.rs:286-340`.

`EngineApi` has 11 methods: health, load, unload, render, inpaint, job, cancel, fetch_adapter, prep_clean, prep_hf, prep_manifest. Every fake implements all of them: `NoVoice`, `NoEngine`, `FixedHealth`, `FakeEngineApi`, `Spy` and the test fakes. The trait came from the deleted Python HTTP engine. The job id, the JSON `result` and the 500 ms poll loop are also leftovers from that boundary.

Why it matters: a new method touches five fakes. The JSON payloads hide type errors until runtime. The poll loop adds latency and timeouts to in-process calls.

Fix: split into `VoiceEngine` (health, load, unload, render, inpaint, cancel), `PrepEngine` (the three prep calls) and `AdapterSource` (fetch_adapter). `WithPrep` composes them. If the HTTP boundary is gone for good, make the in-process calls return `Result<JobHandle, EngineError>` with a typed handle and keep the job table only for progress and cancel. Keep the trait for tests, but smaller.

### D3. Replace boolean soup with state machines (medium, M, low risk)

See C10. This is a design finding as well as a concurrency one. The Voice tab and the Train tab are the two places where a single enum removes a class of bugs. The Voices tab already has a `Pending` enum (`voices/state.rs:41`), which shows the pattern works.

### D4. One clone-prompt encoder path (medium, S, low risk)

Where: `voice/state.rs` `RustVoice::prompt_from_clip` (`local_engine.rs:1047-1077`) and `services/clone_prompt.rs:87-125` (`RustEncoder::make`).

Both functions decode the clip, resample to 24 kHz, remove silence, resample to 16 kHz, call `encode_reference`, build a `ClonePrompt`, and write it. One runs on the voice worker under the worker's card swap. The other runs on the Voices tab worker under the global card owner. They have different card protocols for the same encoder thread.

Why it matters: the two paths can diverge in preprocessing. A change in one (for example the RMS or the silence trim) does not reach the other. Debugging "the clone sounds different in the Voice tab" is harder.

Fix: one `EncoderClient` in `services::clone_prompt` that takes a card lease and returns a `ClonePrompt`. Both paths call it. The voice worker passes its own lease instead of acquiring a second time.

### D5. Remove dead code (low, S, low risk)

Where:
- `crates/jeuvoice-app/src/train/bundle.rs` is a complete unused bundle worker (`BundleParams`, `BundleEvent`, `spawn_build`). The live path is `train/run.rs:208-250`.
- `crates/jeuvoice-omnivoice/src/service.rs:478-560` `render_script` has no caller outside tests. `render_parts_with` is used by tests only.
- `crates/jeuvoice-omnivoice/src/config.rs:9-15` defines `TOK_*` constants that duplicate `text.rs:16-21` and are never read.
- `crates/jeuvoice-app/src/services/speech.rs:26-33` has a `tag` field that no caller reads. The comment says it maps a Voice paragraph; the Voice tab does not use `SpeechJob::Samples`.
- `crates/jeuvoice-app/src/services/local_engine.rs:333-360` `load_now` is used only by ignored tests.
- `crates/jeuvoice-omnivoice/src/decode.rs:247-360` `guided_peak`, `sample_row`, `Rng` and `rng_for` are host-only test helpers. Clippy reports them as never used in the production build.

Why it matters: dead code looks like a supported path. New agents copy it. Clippy already flags several of these (`guided_peak`, `Rng`, `lang::count`, `free_ram_gb`) and the warnings are ignored.

Fix: delete the dead items. If a test needs them, put them behind `#[cfg(test)]` or in a `test_support` module. Add `#![deny(dead_code)]` for the app after the cleanup.

### D6. Newtypes for paragraph, take and frame (low, M, low risk)

Where: many signatures take `(usize, usize)` or `usize` for different things: `target.para`, `target.local`, `plan.span`, `spec.span`, `take_id`, `take.index`, `part.index`. `voice/state.rs` and `autofix.rs` both have `para_word_at`, and both use `usize` for paragraph indexes and word indexes.

Why it matters: the compiler cannot catch a swap. The fallback paths in `inpaint_plan` and `plan_for` are hard to read because `local`, `para`, `at` and `index` are all `usize`.

Fix: add small newtypes `ParaIndex`, `TakeId`, `FrameSpan`. This is optional, but it would make the inpaint and autofix code easier to verify. Do it with the D1 extraction, not before.

## 6. Performance

### P1. The UI thread rebuilds the timeline and runs the detector (medium, S/M, low risk)

Where: `voice/state.rs:735-744` (`rebuild_timeline`) decodes every take WAV and computes the timeline. It runs on the UI thread from `use_take` (`:912`), `undo` (`:1762`), `redo` (`:1772`), `open_project` and `revert_burst`. `set_timeline` (`:745-758`) then calls `refresh_diff` and `refresh_bursts`. `refresh_bursts` (`:1127-1132`) calls `autofix::detect_project`, which decodes every paragraph (`autofix.rs:191`) and runs the mel detector for every word on the UI thread.

`VoiceEvent::Done` already brings the joined audio from the worker (`set_timeline`), so Generate is fine. The edits are not.

Why it matters: a 10-paragraph, 60-second project means about 10 file decodes, 10 resamples to 16 kHz, and 10 mel passes on the UI thread after every "Use this take" or Undo. That is a visible freeze, likely hundreds of milliseconds to seconds.

Fix: compute the timeline and the burst flags on a worker, then send one `TimelineChanged` event with the audio, words and flags. Cache the burst features by take file modification time. Keep the UI thread to a swap. Add a timing test with a synthetic 10-paragraph project.

### P2. `analyze` runs over the whole script every frame (medium, S, low risk)

Where: `crates/jeuvoice-app/src/voice/view.rs:450-460` calls `analyze(&v.script_field.text, &v.pronounce)` in `pronunciation_panel`, and `main_column` calls the panel (`:381`). The view runs on every frame, including playback at 30 frames per second.

`analyze` tokenizes the whole script, and for each foreign candidate it calls `known_turkish`, which scans the 22,255-word Turkish list and tries suffix chains recursively. The g2p lookup and the phrase tables add more work. This repeats for the same script and dictionary on every frame.

Why it matters: typing in the script field or playing audio can burn CPU on unchanged text. The cost grows with the script length.

Fix: cache the flags in `VoiceTab`. Recompute when the script text or the dictionary revision changes. Add a `pron_flags_revision` or a hash. The view reads the cached `Vec<Flag>`. This is a small change and easy to test.

### P3. Autofix recomputes features and copies audio (medium, M, low risk)

Where: `autofix.rs:431` calls `detector.prepare(&cand.candidate16)` for every candidate in phase 2. Phase 1 already built `candidate16`. The full-take mel was also prepared in `load_work` (`:705`) for the original take. The candidate features could be computed once when the candidate is built, or the detector could score from the guard window.

Also see G3 and G4 for the memory copies.

Fix: compute and store only the 129 detector features per candidate in phase 1 (about 0.5 KB each), not the full audio. That removes the second mel pass and most of the RAM. Measure the word-level score parity before and after; the features are the same input.

### P4. Whisper copies a full logits vector per token (low/medium, L, medium risk)

Where: `crates/jeuvoice-whisper/src/cuda/decoder.rs` `decode_next` returns `Vec<f32>` of `n_vocab` (51,865 values, about 207 KB) for every token. `logits_of_row` downloads and synchronizes. `decode/window.rs` then does `process_logits` and `sample_token` on the host.

A window of 100 tokens means about 20 MB of transfers and 100 stream synchronizations. The measured 4.3 seconds for 69 seconds of audio is good, so this is not urgent. It is still the main per-token cost.

Why it matters: a longer file or a slower card pays this repeatedly. The GPU is idle during the host sampling.

Fix: keep the logits on the device, run the top-k and the temperature filter on the GPU, and download one token id per step. The `product_topk` and `guide_peak` kernels already exist. This is a large change with a parity risk. Measure with `compare-whisper.ps1` before and after. Do it only if transcription time becomes a product issue.

### P5. Project JSON grows with every candidate take (medium, M, low risk)

Where: `crates/jeuvoice-core/src/project.rs:66-90` (`Take` holds `words`), `voice/state.rs` autofix and retake flows add takes. The burst picker writes three takes per flagged word (`autofix.rs:535-600`). The project JSON is saved after every change (C2).

A 20-paragraph project with 10 burst words can hold 30 extra takes per paragraph, each with the full word list. The JSON can reach megabytes. The UI saves it on every edit.

Why it matters: save time grows, disk use grows, and the undo history keeps full copies. There is no "delete take" action.

Fix: prune rejected picker takes when the picker closes or the project is reopened. Keep the used take and the takes in the last session. Move the per-take word list to a sidecar file or store it by take id. Cap the history depth. Add a "Delete unused takes" action.

### P6. Small allocation wins (low, S, low risk)

Where: `cache.rs`, `audio.rs:196-199`, `burst.rs:134`, `voice/view.rs:453`.

- `resample` clones the sample vector when the rate already matches (`audio.rs:197-198`). `to_whisper` on 16 kHz input therefore clones. Return a borrowed slice or make the caller opt into the clone.
- `BurstDetector::load_default` parses the model JSON and builds the mel bank on every call (`burst.rs:134-170`). Cache it in a `OnceLock`; the file is static.
- `voice/view.rs:453` also rebuilds the flag rows every frame (P2).

Fix: the first two are small and safe. Do them with P1 and P2.

## 7. Tests

### T1. The GPU kernel tests are outside the normal test command (high coverage gap, M, medium risk)

Where: `Cargo.toml` `default-members` excludes `jeuvoice-gpu`; the crate sets `test = false` for the library; all tests are in `tests/` and run through `scripts\cargo.cmd oxide test`. There are 149 kernel tests and only 1 is ignored.

Why it matters: `cargo test --workspace` does not run the kernels, and there is no CI. A kernel or data-layout change can pass the normal tests and break the release build. AGENTS.md notes that a kernel change can break the other crate and asks for both test runs; a human must remember.

Fix: add a CI job on a CUDA machine (or a nightly self-hosted runner) that runs `scripts\cargo.cmd oxide test -- -p jeuvoice-gpu` and `jeuvoice-whisper --features cuda-kernels`. If a CUDA runner is not available, at least add a pre-merge checklist item and a `scripts\check-all.cmd` that runs the plain tests, clippy, fmt, and the oxide tests when the tools exist. The checklist is not a substitute for CI, but it is better than nothing.

### T2. The riskiest paths have no tests (medium, M, low risk)

Missing tests, each tied to a finding:

- Two Generate clicks make one job and one take (C1). Add a Rune test with the fake engine and a slow `Spy`.
- A Retake clicked while the engine starts runs a retake, not Generate (C3).
- Two rapid project saves end with the newer JSON and never a damaged file (C2). Use a temp folder and a save worker.
- A panic in the engine worker ends the job Failed and releases the card (C4). Add a `FakeVoice` that panics.
- The Whisper cache reloads when `use_gpu` changes (C5). Use a fake transcriber that records its device.
- Undo after a pronunciation edit restores the dictionary (C9).
- A pause over 5 seconds keeps the parts manifest and the joined wave the same length (S5).
- Two files with the same name in different folders do not share a transcript cache entry (`cache.rs:30`).
- The autofix render fails loudly on a broken preset (E3).

### T3. Some app tests test the fake contract, not the real one (low/medium, M, low risk)

Where: `services/engine_api.rs:340` `FakeEngineApi::inpaint` just calls `render`. `voice/tests.rs` asserts the request shape (span, tokens, text) through `Spy`, and the full-take replacement in the project. That is good for the UI. It does not test that the real engine keeps tokens outside the span. That contract lives in `omnivoice/decode.rs` unit tests and the ignored GPU test.

`FakeTranscriber` ignores audio. `StretchEar` returns exact word times. The take builder, the word shift and the detector scores are therefore tested against fabricated data, not real Whisper output.

Why it matters: the UI can be correct while the sound is wrong. The app tests cannot catch a detector calibration or a word-time regression.

Fix: add one small real-audio fixture without the model. Use a checked-in 16 kHz WAV and a fixed transcript. Test the detector, the take builder and the word shift on it. Keep the model tests ignored. The burst parity fixture is a good model for this.

### T4. Timing tests are flaky candidates (low, S, low risk)

Where: `services/card.rs` tests use 50 ms and 300 ms sleeps, and `the_owner_waits_for_a_slow_family` asserts at least 55 ms. `a_busy_voice_refuses_to_unload_at_once` polls with 2 ms sleeps and asserts under 1 second. `main.rs` `SlowDrop` sleeps 30 ms.

Why it matters: a loaded CI machine or a virus scanner can make these fail. The failures look like real concurrency bugs.

Fix: use larger margins or a barrier/channel instead of sleeps. The card tests can use an `mpsc` signal from `unload`. The busy test can wait for a `Running` state with a longer limit. Keep one timing test for the wait loop, not five.

### T5. The test volume is good, but the suite is not green (keep, with a caveat)

1,088 tests, 107 ignored, with parity fixtures against Python and PyTorch. The default suite currently fails at `jeuvoice-omnivoice --test parts` (S7). The app binary passes. The parity test did its job: it caught a real regression from the new pronunciation list. Keep the test and fix the code. The card owner, the decode math, the inpaint helpers, the take parts, and the text pipeline have targeted tests. The app has end-to-end Rune tests with a fake engine. This is a strong base. The gaps above are specific, not general.

## 8. Build and tooling

### B1. No CI and no formatting gate (medium, S/M, low risk)

Where: the repository has no `.github` folder. `cargo fmt --all -- --check` fails on the current tree. `cargo clippy` is not part of any script or checklist.

Why it matters: the only gate is a human running `scripts\cargo.cmd test`. Formatting drift makes diffs noisy. Clippy warnings accumulate: about 116 in the plain crates, 70 of them in `jeuvoice-omnivoice`.

Fix: add a CI job for the plain crates: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test --workspace` (default members). Add a `rustfmt.toml` that matches the current style (the code uses long lines, so `max_width = 140` or 160) and run `cargo fmt` once. Do not mix that commit with logic changes. Add the GPU job separately (T1).

### B2. The release-only code is not type-checked by the default build (medium, M, medium risk)

Where: `crates/jeuvoice-app/Cargo.toml` `cuda-kernels = ["jeuvoice-whisper/cuda-kernels", "jeuvoice-omnivoice/cuda-kernels"]`; `jeuvoice-omnivoice` and `jeuvoice-whisper` gate large modules behind the feature. `default-members` builds without the feature. `cargo test` therefore never compiles the GPU path of these crates.

Why it matters: a typo in a `#[cfg(feature = "cuda-kernels")]` block is invisible until the 11-minute release build. The app has several such blocks (`local_engine::start_voice`, `clone_prompt`, the engine's `NoVoice` fallbacks).

Fix: add a pre-merge `scripts\cargo.cmd oxide check -p jeuvoice-app --features cuda-kernels` (or `clippy`) to the checklist or CI. It does not need a GPU for `check`. If the oxide backend needs the CUDA toolkit, run it on the same CUDA runner as T1.

### B3. The toolchain forces the GPU components on every contributor (low, S, low risk)

Where: `rust-toolchain.toml` lists `rust-src`, `rustc-dev`, `llvm-tools`, `clippy`, `rustfmt` for all. `rustc-dev` and `llvm-tools` are only needed by cuda-oxide. They are large downloads.

Why it matters: a teammate who only changes the UI or the text pipeline pays the install. The README already asks for the CUDA toolkit, so this is consistent, but it could be friendlier.

Fix: keep the pin. Document the minimal set for the plain crates. A second toolchain file is not standard, so this is optional.

### B4. The README test command fails (medium, S, low risk)

Where: `README.md` says `scripts\cargo.cmd test --workspace`. `--workspace` includes `jeuvoice-gpu`, which is a workspace member and uses `#![feature(f16)]`. On the pinned stable toolchain this fails with `E0554: #![feature] may not be used on the stable release channel` before any test runs. The default command (`scripts\cargo.cmd test`, no `--workspace`) uses `default-members` and works.

Why it matters: a new contributor follows the README and hits a build error. The natural workaround is to skip the tests. The actual test coverage is then lower than the README implies.

Fix: change the README command to `scripts\cargo.cmd test` (default members). Add a second line for the GPU tests through `oxide`. If a single command is wanted, add an alias such as `scripts\cargo.cmd test --workspace --exclude jeuvoice-gpu`. Keep the `oxide` tests separate.

### B5. The build profile choices are sound (keep)

`debug = 1` for the workspace, no debug info for dependencies, and `incremental = false` keep the target folder from exploding. The measured 11-minute release build is acceptable for this project. Do not change it without a measurement.

### B6. Unsafe coverage is good but not complete (low, S, low risk)

See G8. 421 unsafe tokens in `jeuvoice-gpu`, with 204 SAFETY comments for 207 blocks. The gaps are three production blocks outside the kernels. Add the comments and a check.

## 9. File size and readability

### L1. `kernels/mod.rs` is a 3,853-line file with 89 kernels (medium, M, low risk)

Where: `crates/jeuvoice-gpu/src/kernels/mod.rs`.

The file holds all device kernels, the constants, the macros and the module wrapper. Finding one kernel means scanning thousands of lines. The lessons in `docs/cuda-lessons` are per kernel, but the code is one file.

Why it matters: review and navigation cost. Merge conflicts are likely when two agents touch different kernels.

Fix: keep one `#[cuda_module]` and split the body with `include!` files inside the module: `kernels/gemm.inc`, `attention.inc`, `norm.inc`, `audio.inc`, `whisper.inc`, `misc.inc`. This keeps the one-module/one-PTX rule from AGENTS.md. If cuda-oxide supports nested modules with one module attribute, use normal submodules. Test with the oxide path before merging.

### L2. `voice/state.rs` is 2,894 production lines (medium, M, low risk)

Where: `crates/jeuvoice-app/src/voice/state.rs`.

It holds the project model, the recent list, the status text, the preload, the burst walk, the inpaint plan, the project I/O, the dialog callbacks, the pronunciation panel state, the advanced fields, and four worker functions.

Why it matters: the file is the app's centre of gravity. The duplication in D1 is hard to see because the copies are 200 lines apart.

Fix: split after D1: `state/project.rs` (open, save, timeline, recent), `state/generate.rs` (run_generate), `state/retake.rs` (run_retakes and start), `state/inpaint.rs` (plan and run), `state/autofix.rs` (bridge to autofix), `state/poll.rs` (events), and `state/view_state.rs` (drafts and fields). Keep one `impl VoiceTab` per file.

### L3. Other large files (medium, M, low risk)

- `jeuvoice-omnivoice/src/trnorm/mod.rs` 1,711 lines: one normalizer with many passes. Split by pass group (`names`, `dates`, `numbers`, `money`, `units`, `symbols`). The tests are vector-based, so the move is safe.
- `jeuvoice-app/src/train/state.rs` 1,387 lines: data pipeline, review list, Kaggle form, run record, checkpoints and settings fields. Split into `data_state.rs`, `run_state.rs` and `checkpoint_state.rs`.
- `jeuvoice-app/src/voice/autofix.rs` 1,005 production lines: plan, run, apply, picker. Split into `autofix/plan.rs`, `autofix/run.rs`, `autofix/apply.rs`.
- `jeuvoice-app/src/services/local_engine.rs` 1,196 production lines: table, worker, jobs, RustVoice, downloads. Split into `local_engine/table.rs`, `worker.rs`, `rust_voice.rs`.
- `jeuvoice-app/src/voice/view.rs` 975 lines: split the takes panel, the burst picker, the advanced block and the pronunciation panel.

### L4. The longest functions need extraction (low/medium, M, low risk)

The list is in the measurements table. The top three are the best targets:

- `autofix::run` (296 lines) has phase 1, phase 2, apply and stats in one body. Extract `render_candidates`, `score_candidates`, `apply_chosen`.
- `decode_inpaint` (262 lines) mixes validation, graph capture, the step loop and the two sampling modes. Extract `capture_graphs`, `run_step`, `sample_product`.
- `run_inpaint_takes` (231 lines) mixes job loop, take rebuild, words and save. This one disappears with D1.

`worker_loop` (171 lines) is a `match` with four command bodies. Extract one function per command; that also makes the `catch_unwind` boundary natural (C4).

### L5. Many public fields and long parameter lists (low, S/M, low risk)

`VoiceTab` has about 60 public fields, `TrainData` about 35. Several functions have `#[allow(clippy::too_many_arguments)]`. This is the same design issue as C9 and D1: data is passed as loose arguments because there is no `Prepared`/`TakeBuilder` struct.

Fix: group the arguments into the structs from D1. Make the state fields private with small accessors. Use `pub(crate)` for the rest.

## 10. Keep list

These are good and must not change without a measurement or a strong reason.

- **The card owner.** `services/card.rs` is a small, well-tested state machine. It has one rule, a wait loop, plain errors and tests for a stuck family, a slow family, a late registration and a holder read during an unload. This is the right way to protect a 4 GB card. Keep it.
- **The two-phase autofix.** Rendering the candidates first, then freeing the voice and running Whisper, is the right shape for 4 GB. Keep the phase boundary; only fix the unload flag (C7) and the RAM use (G3).
- **The single arena per model.** `jeuvoice-gpu/src/arena.rs` plans all weights and activations before allocation, checks free VRAM, aligns to 256 bytes and syncs on drop. It removes allocator fragmentation from the hot path. Keep it.
- **The pure inpaint helpers.** `span_frames`, `pick_span`, `build_target`, `context_window`, `slice_tokens`, `replace_window` and `splice_window` are testable without a GPU. They carry the hard-won rules from the prototype. Keep the tests with them.
- **The take-parts manifest.** `voice/take_parts.rs` keeps the part offsets, tokens and pauses next to the WAV. It makes a second word fix cheap and keeps the other parts byte for byte. Keep the format and the `merge_words` rule.
- **The text pipeline order.** `trnorm` before lowercasing, the apostrophe rule, the English quotes and the respell are the engine's order. The vector tests and the parity fixtures are the reason this works. Keep the order and the fixtures.
- **The error enums with plain user text.** `GpuError`, `WhisperError`, `AudioError`, `ProjectError`, `ModelError` and `KaggleError` carry plain sentences and keep driver detail out of the user text. The i18n table is the weak part (E1), not the enum design.
- **The dev switches.** `JEUVOICE_CUDA_WHISPER`, `JEUVOICE_OMNIVOICE_MODEL`, `JEUVOICE_WEIGHT_CACHE`, `JEUVOICE_WEIGHT_HOST`, `JEUVOICE_WINDOW_ONLY`, `JEUVOICE_BURST_MODEL_V2` let a developer compare old and new paths on one build. Keep them and document them in one table.
- **The measurements and handoffs.** The `docs/superpowers/handoff` files record the measured numbers, the card pressure and the open issues. They are the reason this review can judge the trade-offs. Keep writing them.
- **The test-first culture.** The parity fixtures (`burst_parity`, `trnorm_vectors`, the decode math, the card owner) are a real asset. Keep the rule that a kernel has a CPU or PyTorch reference and a bench row.

## Appendix: commands used

```powershell
git log --oneline
Get-ChildItem crates -Recurse -Filter *.rs   # line counts
python fnlen.py                              # function lengths
scripts\cargo.cmd clippy -p jeuvoice-core --all-targets
scripts\cargo.cmd clippy -p jeuvoice-app --all-targets
scripts\cargo.cmd fmt --all -- --check
scripts\cargo.cmd test -p jeuvoice-app
scripts\cargo.cmd test
scripts\cargo.cmd test --no-fail-fast
scripts\cargo.cmd test --workspace
```

No `oxide` build, no GPU run, no code change. The report and the Turkish summary are untracked files.
