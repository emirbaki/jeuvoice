# Architecture review: the small, low-risk findings

Date: 2026-12-07.

Branch: `review-small`, made from `main` at `12cd342`. The review is
`git show 9ee4071:docs/architecture-review-2026-12-06.md`. Its line numbers are older
than `main`: the render pipeline, the `VoiceState` enum, the `voice/state/` split, the one
`WhisperService`, rustfmt and clippy landed since. Each finding was checked against the
current code first.

The run is ten code commits plus this handoff. Nothing was pushed, merged, or moved off
`review-small`.

## Findings

| # | Finding | Status |
|---|---|---|
| C6 | Restart engine blocks the UI | fixed in `22c9a85` |
| C7 | Autofix throws away the host weight copy | fixed in `561175f` |
| C8 | Finished jobs stay in the job table | fixed in `561175f` |
| G2 | A corrupt weight cache can ask for a huge allocation | fixed in `1310868` |
| G5 | `Arena::new` checks free VRAM once | fixed in `e3e1bf7` |
| G8, B6 | Production unsafe blocks without a `// SAFETY:` | fixed in `b595e2f` (and the two cache blocks in `1310868`) |
| E2 | `WhisperError` drops the detail | fixed in `b595e2f` |
| E3 | Autofix silently falls back to the default preset | already fixed by `88f82d3` (the pipeline's `wire()` returns the plain preset error and every caller fails) |
| E4 | Panics on model invariants | already fixed by `e223241` (`weights::get`, `audio_weights::get` and `audio_encode_weights::get` return `Result`) |
| E5 | A dead worker still reports ready | fixed in `561175f` |
| E6 | Mixed error text style | fixed in `1310868` (omnivoice) and `b595e2f` (gpu/whisper + the `core_text` keys) |
| D4 | Two clone-prompt encoder paths | fixed in `561175f` |
| D5 | Dead code | fixed in `dc91bf8`; `tag` and `load_now` were already removed or `cfg(test)`; the host-only decode helpers are now on the live decode path, so they stay |
| S2 | `jeuvoice-omnivoice` depends on `jeuvoice-whisper` for one test | fixed in `afefab3` |
| S5 | Duplicate pause rounding | fixed in `f5d786d`; the two downloaders are noted, not merged |
| P1 | The UI thread runs the burst detector | fixed in `80bdf42` |
| P2 | `analyze` runs every frame | fixed in `80bdf42` |

Out of scope and not started: S1, S3, S4, S6, D2, D6, E1, G3, G4, G6, G7, P3, P4, P5,
T2, T3, L1, L3, L4, L5.

### Notes on the fixes

- **C6**: `EngineService::restart` takes the old engine and unloads it on a worker. The
  Settings status shows "Voice engine: restarting…" in both languages until the card is
  free, then the next call starts a new engine.
- **C7**: `EngineApi::release_card()` sends `Command::Unload { keep_host: true }`; autofix
  uses it instead of `unload`, so the next render loads from the 1.17 GB host copy.
- **C8**: both job tables drop the oldest finished rows above a cap of 100. A running job
  is never dropped.
- **G2**: the cache format moved to `weights_cache.rs`, which compiles without the GPU
  feature. The reader checks the tensor count, every name/rank, each shape against its
  byte count, and every tensor against the file length before an allocation. `CacheWriter`
  removes its `.tmp` file in `Drop` unless `finish` renamed it.
- **G5**: `Arena::new` retries the free-VRAM check ten times, 200 ms apart, with a stream
  sync, then keeps the plain `OutOfMemory` error.
- **E6**: `TtsError` is now "The model could not load: … ." and so on; the `core_text`
  table has the matching English keys and Turkish forms. `GpuError`'s driver and cuBLAS
  lines end with a period.
- **D4**: `services::clone_prompt::make_prompt` holds the one decode/resample/trim/encode
  path. `RustEncoder::make` acquires the card around it; the voice worker calls it after
  freeing its own model.
- **S2**: `tests/inpaint_gpu.rs` moved from `jeuvoice-omnivoice` to `jeuvoice-app`; the
  optional `jeuvoice-whisper` dependency left the voice crate's feature graph.
- **P1**: `refresh_bursts` spawns a worker and sends one `VoiceEvent::Bursts { generation,
  flags }`. A stale run is dropped by its generation. The tests set marks through
  `set_bursts_for_tests`, which bumps the generation.
- **P2**: `VoiceTab` caches `Vec<Flag>` keyed by the script text and the dictionary;
  `poll` recomputes only on a change and the view reads the cache.

## New tests

| Finding | Test |
|---|---|
| C6 | `services::engine::tests::a_restart_returns_at_once_and_shows_a_status` |
| C7 | `services::local_engine::tests::releasing_the_card_keeps_the_host_copy` |
| C8 | `services::local_engine::tests::the_finished_jobs_are_pruned` |
| G2 | `weights_cache::tests::a_corrupt_header_is_refused_before_it_allocates`, `a_tensor_count_over_the_cap_is_refused`, `a_failed_write_removes_the_temp_file`, `a_finished_write_keeps_only_the_final_file` |
| E5 | `services::local_engine::tests::a_dead_worker_is_not_ready` |
| S5 | `voice::take_parts::tests::a_pause_over_five_seconds_keeps_join_and_manifest_equal` |
| P2 | `voice::tests::the_pronunciation_analysis_is_cached_for_the_same_text` |

E3 and E4 were already fixed, so they add no test here; the pipeline's existing preset
error test and the tensor `Result` changes cover them.

## Checks

- `scripts\check-all.cmd`: PASSES all stages (format, clippy, the plain tests, the oxide
  build and the GPU / Whisper tests on this machine). Last line: "All stages passed."
- `scripts\cargo.cmd oxide build -- -p jeuvoice-app --release --features cuda-kernels`:
  exits 0. Exe build time: **9 min 5 s** wall (544.5 s; cargo reports 7 m 59 s of
  compilation), from `7e3026d`.
- The moved `tests/inpaint_gpu.rs` compiles under the app's `cuda-kernels` feature.

## For the user to try

Only the changes a person can see:

1. **Restart engine (C6).** Open Settings and click Restart engine while a render runs.
   The window must stay responsive, and the status must say "Voice engine: restarting…"
   until it is done.
2. **Autofix reload (C7).** Run Fix bursts, then Generate again. The second load should be
   the short host-to-device load, not the full disk load plus adapter merge.
3. **Broken preset (E3).** Break a preset in the preset editor, then run Fix bursts. It
   must fail with "The preset is broken. Make it again in the preset editor." in your
   language, not render a take with the default preset.
4. **Smoothness (P1, P2).** With a 10-paragraph project, use a take, undo, and play: the
   burst detection no longer decodes the takes on the UI thread. Type in the script field
   while playing: the pronunciation panel no longer rescans the whole script every frame.

## Not done on purpose

- The two downloaders (S5) are still separate. The review asks to note that, not merge
  them now.
- `kernels/mod.rs` splitting, the `EngineApi` split, and the other out-of-scope items stay
  for a later task.
