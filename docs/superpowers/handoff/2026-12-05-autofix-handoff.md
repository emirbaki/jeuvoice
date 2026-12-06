# Automatic burst fix in JeuVoice: handoff (2026-12-05)

## What was built

- A Rust port of the mel burst detector (`crates/jeuvoice-core/src/burst.rs`). The joblib model
  became `crates/jeuvoice-core/assets/burst_detector_mel_v1.json` (9.2 KB) with the scaler mean and
  scale, the logistic regression coefficients, the threshold (0.7748) and the mel settings.
  The front end copies librosa: 16 kHz, n_fft 512, hop 320, 40 Slaney mel bands,
  `power_to_db(ref=max, top_db=80)`, the RMS frames and the 9 scalar word measures of
  `word_features.py`.
- The fix loop in `crates/jeuvoice-app/src/voice/autofix.rs`. It has two phases so the 4 GB card
  holds one model at a time:
  1. The voice model loads once and makes two inpaint candidates per flagged word (seeds 101 and
     102) with the existing `EngineApi::inpaint` path. Only the part of the word is rendered; the
     other parts of the take stay byte for byte.
  2. The voice model is freed. Whisper checks a short window around each candidate word
     (+/-0.6 s), the Rust detector scores the candidate word, and the best candidate that passes
     the keep rule replaces its part. One Whisper pass per changed paragraph gives the new word
     times.
- The keep rule is `keep_candidate`: the word text must match, and the probability must fall
  under the threshold or by at least 0.15. Otherwise the original word stays.
- UI in the Voice tab, same layout, Turkish and English:
  - After a render the detector runs. Flagged words are orange on the word row under the wave.
  - `Fix bursts (N)` / `Patlamaları düzelt (N)` in the status row fixes every flagged word.
    Cancel stops the run at the next safe point.
  - The word panel gets `Fix` / `Düzelt` next to `Redo word`.
  - Every changed word gets `Before` / `After` / `Revert` rows for A/B listening and a one-word
    undo. `Before` and `After` play the word in the old and the new take.
  - `Fix bursts after render` / `Render sonrası otomatik düzelt` is in the Advanced panel, off by
    default and saved in `settings.json`.
- The verdict of one run shows under Advanced: kept count, tried count, seconds and seconds per
  word.

## Parity with Python

`crates/jeuvoice-core/tests/burst_parity.rs` reads
`crates/jeuvoice-core/tests/data/burst_fixture/`: 210 real words from 9 takes of
`tts_lab/outputs/autofix_base`, one int16 16 kHz blob plus the Python probabilities.

- 210 of 210 words within 0.02 (100%, the task asked for 95%).
- Flag agreement 210 of 210 (100%, the task asked for 98%).
- Worst absolute probability difference: 0.0009.

`scripts/export_burst_detector.py` writes the JSON and `scripts/make_burst_fixture.py` writes the
fixture in `tts_lab`.

## Time per word on the GPU

Measured with the ignored real-model test `a_real_take_is_fixed` on the RTX 3050 Ti Laptop GPU
(4 GB), release build, one real s1 take, 14 words, 2 inpaint candidates, 32 steps:

- 12.0 s for one word after the model load (11.97 s per word).
- 2 candidates, 1 kept.
- The model load is not in that number (about 12 s on a cold card).

The test was run with:

```
scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release --bin jeuvoice-app -- --ignored --nocapture --test-threads 1 a_real_take_is_fixed
```

The target was under 15 s per word. The loop is close to it. The two inpaints dominate. The guard
and the detector add little.

## Tests

- `scripts\cargo.cmd test -p jeuvoice-core`: 56 unit tests pass, and the parity test passes.
- `scripts\cargo.cmd test -p jeuvoice-app`: 290 tests pass, 21 ignored (the real-model tests).
- New app tests: `fix_all_bursts_marks_the_word_fixes_it_and_reverts_it` (flag, fix all, stats,
  revert) and `the_burst_fix_setting_is_off_by_default`. Detector math and the keep rule have unit
  tests in `burst.rs`.

## How to test in the app

1. Open the Voice tab and make a project. Generate a take as usual.
2. Look at the words under the wave. A burst word is orange, and the status row shows
   `Fix bursts (N)`.
3. Click `Fix bursts (N)`. The status shows the word being fixed. `Cancel` stops it.
4. Under Advanced, use `Before` and `After` on a changed word to listen, or `Revert` to put the
   old take back.
5. For one word only, double-click it and use `Fix` in the word panel. For automatic runs, open
   Advanced and turn on `Fix bursts after render`.

The release build is `target\release\jeuvoice-app.exe`.

## Open issues

- One fix per part per run. Two flagged words in the same engine part cannot both replace that
  part; the run keeps the lower score and leaves the other word.
- `Revert` puts back the paragraph take from before that word's fix. If later words in the same
  paragraph were fixed in the same run, they go back too. The takes stay on disk, so a new fix
  can be run again.
- Old takes without `*.parts` tokens fall back to the encoder for the whole take. That path is
  slow (one encoder load per candidate) and is not part of the 12 s number.
- The threshold comes from cross-validation in the Python lab. The test set there is small
  (11 pairs), so the threshold may need a small change after more ear checks.
- The app resamples 24 kHz takes with rubato, while the Python training used soxr. The parity
  test is on 16 kHz input. A take on the edge of the threshold can flag differently.
- The A/B and Revert rows sit under the Advanced panel. On a small window the user scrolls the
  main column to reach them. The Fix bursts button itself is in the status row.
- The loop holds up to two candidates per word in memory (part audio plus a 16 kHz take). A very
  long run with many flagged words uses more RAM. The current app fits; this can be streamed to
  temp files if needed.

# Update 2026-12-06: short context, the burst picker and the load

Commits on `autofix` after `eff0f69`:

- `64d9971` short-context inpaint and a burst take picker
- `f5954a0` merged-weight cache, host copy, background preload, detector v2 hook
- the final measurement commit (this file and the splice fix)

## 1. Short inpaint context

`jeuvoice_omnivoice::inpaint` has four new pure helpers:

- `context_window`: the known context around the span. It is 3.5 s on each side
  (`CONTEXT_S`), cut at a word start on the left and a word end on the right. A short part
  keeps its whole word range. The span always sits inside the window.
- `slice_tokens`: the window of a codebook-major token row.
- `replace_window`: the full take row with the generated window in place, so the returned
  tokens are the whole take as before.
- `splice_window`: the generated window into the part wave, with a 10 ms crossfade
  (`JOIN_FADE_SAMPLES` = 240) at each join. `level_gain` matches the RMS of the window to the
  part before the splice, so the voice does not jump in level.

`Voice::render_inpaint` takes `take_samples` and `window`. A window smaller than the part
decodes only that window and splices the result into the part. A window that covers the whole
part keeps the old path with `post_process`, so short takes sound as before. The app computes
the window in `autofix::plan_for` and `VoiceTab::inpaint_plan`; the Fix stretch, Redo word and
the burst loop all use it when the take has part tokens. The old whole-take path stays the
fallback.

The identity check stays: every token outside the span is unchanged. The window path returns
the whole take row and the part wave with the new span length, so `apply_group` and the take
builder did not change.

### Measurement

Test: `crates/jeuvoice-omnivoice/tests/inpaint_gpu.rs`, ignored
`the_windowed_inpaint_splices_without_a_click`. RTX 3050 Ti Laptop, 4 GB, release build, one
seed, the "damara" span (13 frames to 10) of `part9_14.wav`; the whole part is 165 frames, the
window is 130 frames (span plus 3.5 s on the left and the rest of the take on the right).

| Per candidate | Before: whole part | After: 130-frame window |
|---|---|---|
| Inpaint decode, first of a shape | 7.58 s | 5.93 s (median of three cold runs: 4.69, 5.93, 6.03) |
| Inpaint decode, same shape again | about 6.0 s | 2.79 s |

A new decode shape pays the CUDA graph capture, so the first candidate of a word is slower
than the next one. The old loop paid the same capture for its shape. The window saves the
steady-state time, and it gives room for three takes instead of two.

The seam RMS ratios are 1.33 and 1.81 against the 3.0 limit. The biggest sample step over the
whole wave is 0.35. The result WAVs are `target\inpaint-out\whole_s7.wav` and `window_s7.wav`.

The later GPU runs on 2026-12-06 hit "the graphics card needs 121 MB of free memory" because
another Python render held the card. `JEUVOICE_WINDOW_ONLY=1` runs the window path alone; the
whole-part number above is from the earlier paired run.

Fix stretch and Redo word use the same decode, so the per-take render time is the window
number. Their extra time is the Whisper pass per take, as before.

## 2. Burst picker

`Fix bursts (N)` now opens a picker instead of applying the automatic choice:

- Phase 1 loads the voice once and renders three candidates per flagged word (seeds 101, 102,
  103) with the short-context inpaint.
- Phase 2 frees the voice, finds each candidate word with Whisper, scores it with the detector,
  and writes every candidate back as a real take with its parts and tokens.
- The picker shows one word at a time. The takes panel sorts the three takes by burst
  probability (lowest first, best marked with a star). The main column shows the word, the old
  and best scores, a play button for each take, `Use this take`, `Try 3 more`, `Skip` and
  `Close`.
- `Use this take` sets the candidate as the paragraph take, records the usual Before/After/
  Revert row, and moves to the next flagged word. `Try 3 more` renders three more seeds for the
  word in focus (201, 202, 203, and so on) and adds them to the same picker.
- `Fix` in the word panel opens the same picker for one word.

The automatic mode (`Fix bursts after render`, off by default) keeps the stronger rule
`jeuvoice_core::burst::keep_strong`: the candidate must be under the threshold **and** drop the
probability by at least 0.25. Otherwise the word stays flagged. The old separate Whisper guard
pass is gone. The word-time transcription of each candidate now does both jobs: it gives the
word time for the detector and confirms the word text. There is no extra guard pass to remove.
The voice still unloads once per automatic run before that transcription, so the 4 GB card
holds one model at a time.

## 3. Load time

### a. Background load

`App::poll` starts `VoiceTab::start_preload` once, after setup is ready, the GPU probe finds an
NVIDIA card and the engine answers Ready. The load runs on a worker thread with the preset the
Voice tab has. The status row shows `The voice model is loading in the background…` and then
`The voice model is ready (X s).` The UI never waits for it.

### b. Disk cache of the merged weights

`OmniVoiceWeights::load_cached` writes the prepared tensors (the fused matrices, in upload
dtype: f16 for matrices, f32 for norms) to
`<app data>\weights-cache\merged-<key>.f16`. The key is a hash of the base file, the config,
the adapter file and config and the adapter strength (`weights_key`). A cache hit reads the
1.23 GB file and uploads it; it skips the 2.45 GB base read and the adapter merge. A broken or
foreign cache file is a log line, and the normal path rebuilds it. `JEUVOICE_WEIGHT_CACHE=0`
turns the cache and the host copy off, so the old path can be measured on the same build.

### c. Host copy

When the card owner takes the card for Whisper or the encoder, the worker calls
`RustVoice::release_card`: the GPU weights go, the host copy (`HostWeights`) stays. The next
load is `Voice::load_from_host`, a host-to-device copy plus the text tokenizer and the audio
decoder. The host copy is kept only when free RAM is at least 6 GB
(`services::mem::free_ram_gb`). `JEUVOICE_WEIGHT_HOST=1` forces it for a measurement.

### Measurement

Test: `services::local_engine::tests::the_load_times_cold_warm_and_after_whisper`, ignored.
RTX 3050 Ti Laptop, 4 GB, 16 GB RAM, release build, the tr3 adapter at strength 1.15, median of
three runs. `cache off` is the old path; `cache on` is this change. "After Whisper" means
another card family took the card and the voice loaded again.

| Load | Before (cache off) | After (cache on) |
|---|---|---|
| Cold (no cache, first load) | 19.98 s | 25.29 s (writes the cache and the host copy) |
| Warm (cache file on disk) | 18.02 s | 5.14 s |
| Reload after Whisper | 18.27 s | 2.49 s |

The first load with the cache on pays about 5 s to write the 1.23 GB file. Every later load
saves 13 s. The warm number is the disk cache; the reload is the host copy. This machine had
about 2.6 GB free during the run, so the normal build skips the host copy here; the reload
number used `JEUVOICE_WEIGHT_HOST=1`. With 6 GB free the host copy is kept by default. The
host copy is 1.17 GB of RAM.

## 4. Detector v2 hook

`crates/jeuvoice-core/src/burst.rs` now reads an extended model JSON:
`version`, `blocks` and an optional `mlp` with one hidden layer:
`out = ReLU(W1 · x + b1) · w2 + b2`, then a sigmoid. The standardization is the same as v1.
`BurstDetector::load_default` reads `JEUVOICE_BURST_MODEL_V2` or
`<app data>\models\burst_detector_mel_v2.json` when it exists, and falls back to the embedded
v1 file. A file that does not read is a log line, not a crash. The v1 features stay the default
until the v2 file exists.

The build computes only the v1 feature blocks (`mel_mean_std_max`, `word_scalars`). A v2 file
that names another block is read and then rejected with a plain error that names the block.
The follow-up port fills `BurstDetector::features` and moves the block names into `V1_BLOCKS`.
The MLP itself already scores; a test checks it with a zero-weight hidden layer.

## Tests

- `scripts\cargo.cmd test -p jeuvoice-core`: 60 unit tests pass (the new strength rule, the MLP
  and the block error are the new ones).
- `scripts\cargo.cmd test -p jeuvoice-omnivoice`: 118 unit tests pass. The new inpaint helpers
  have seven tests.
- `scripts\cargo.cmd test -p jeuvoice-app`: 291 tests pass. The burst picker test now checks the
  three takes, the pick and the revert.
- Real model, GPU:
  - `inpaint_gpu::the_windowed_inpaint_splices_without_a_click` passes (seam RMS, tokens, time).
  - `inpaint_gpu` identity, damara and sentence-end tests: run them one at a time; they need
    the card alone.
  - `voice::autofix::tests::a_real_take_is_fixed` measures the loop. See the open issue below.

## How to test in the app

1. Open the Voice tab and generate a take.
2. Click `Fix bursts (N)`. Three takes render in the background, one word at a time. The status
   row shows the progress.
3. Play each take in the side panel or with the `▶ take` buttons. The lowest score is first and
   marked with a star.
4. Click `Use this take`. The take becomes the paragraph take, an A/B row appears under
   Advanced, and the picker moves to the next flagged word. Use `Skip` to leave a word and
   `Close` to stop.
5. `Try 3 more` adds three takes to the word in focus.
6. Open Advanced and turn on `Fix bursts after render` for the automatic mode. It keeps only a
   take that is under the threshold and 0.25 lower. A word that does not pass stays orange.
7. Watch the status row after the app opens: the voice model loads in the background, so the
   first Generate does not wait for a cold load.
8. To hear Fix stretch faster: open a word, click `Fix stretch`, and compare the wait with the
   old whole-paragraph path.
9. A slow machine can set `JEUVOICE_WEIGHT_CACHE=0` to return to the old load path. The
   developer switches are `JEUVOICE_WEIGHT_HOST=1` (keep the host copy even under 6 GB free) and
   `JEUVOICE_WINDOW_ONLY=1` (the window test without the whole-part decode).

The release build is `target\release\jeuvoice-app.exe`.

## Open issues after this update

- The automatic burst loop was not re-measured on this machine on 2026-12-06: the first s1
  render failed with "the graphics card needs 114 MB of free memory" while the desktop held
  about 2.2 of the 4 GB, and later another agent's Python render held 3.6 GB. One earlier run of
  the picker build, before the final splice fix, finished in 34.6 s for one word, three
  candidates and zero kept; the run did not record the window counters yet. The code path is
  tested; run `a_real_take_is_fixed` on a freer card and record the seconds per word and the
  `windowed`/`whole` counters.
- The cold load with the cache on is about 5 s slower than before because it writes the cache.
  A second profile or a background write could remove that, at the cost of more code.
- The host copy is skipped on this machine (free RAM under 6 GB while the desktop apps run).
  The reload number is from the forced run. A user with 6 GB free gets the 2.5 s reload.
- The burst picker writes three takes per word. A long run with many words uses more disk and
  more project entries. The takes stay on disk as normal takes.
- `build_layout` still gets the whole part text for a window decode. The window has 3.5 s of
  context on each side, so the test sound is continuous, but a very short part with a long
  text may need the window text instead.

# Update 2026-12-06: band-0 ranking, the 3 dB rule and the pick log

The finding in `tts_lab/docs/burst_dedektor_v2.md` (sections 1 and 8) is that the user's bursts
are mostly a low-frequency energy peak: the word maximum of mel band 0 alone separates two takes
of the same word with pair AUC 0.838, and no trained model beats it. The v1 detector already
computes this value as feature 80 (the max block, band 0). The v1 detector still finds the burst
words; v2 is not ported.

## 1. Ranking

- The burst picker now sorts the candidate takes by the word's mel band-0 max, lowest first.
  The v1 probability is still shown next to it.
- The rank key is one function, `autofix::rank_key`: `(band0, prob)`. The probability breaks a
  tie, so the order is total. `autofix::rank_cmp` sorts with it. `BurstPick::best` and the star
  in the takes panel use the same key.
- `PickCandidate` holds the take id, probability, band-0 max, inpaint seed and the 129 v1
  features. `BurstPick::candidates` replaces the old `(take, probability)` score pairs.

## 2. Automatic mode

- `jeuvoice_core::burst::keep_band` is the rule. The candidate must be heard as the same word,
  must be the lowest of the candidates, and its band-0 max must sit at least
  `BAND0_DROP_DB` = 3.0 dB under the original word's band-0 max. A word that does not pass
  stays flagged. The old `keep_strong` (probability drop 0.25) is removed from the automatic
  loop.

## 3. Pick log

- Every `Use this take` and `Skip` in the picker appends one JSON line to
  `<app data>/burst_picks.jsonl` (on this machine
  `C:\Users\emir-\AppData\Roaming\Jeu\JeuVoice\data\burst_picks.jsonl`).
- The line has `time` (Unix seconds), `project`, `word`, `word_index`, `para`, `local`,
  `chosen` (a candidate take id as text, `skip` or `original`), `original` and `candidates`.
  Each of the last two carries the 129 v1 `features`, `prob`, `band0_max`, `seed` and `audio`.
- The word audio (word span plus 0.3 s on each side, 16 kHz WAV) is copied to
  `<app data>/burst_picks/`. A skip still copies the original word, so the pair trains. The
  folder is capped at 2 GB; the oldest clips go first.
- Advanced panel: `Save my picks for training` / `Seçimlerimi eğitim için kaydet`, on by
  default, saved in `settings.json` as `burst_save_picks`.
- The writer is synchronous on the press: four to seven short take decodes. A log failure is a
  stderr line, never a dialog.

## 4. Reader

`tts_lab/scripts/read_burst_picks.py` loads the log into same-word pairs (chosen against one
not-chosen word of the same decision) and prints the decision count, the pair count and the
pair AUC of `band0_max` and of `prob`. A `skip` counts as the original chosen; `--no-skip`
leaves those decisions out. Default path is the app data folder on Windows.

## 5. Tests

- `jeuvoice-core`: 60 unit tests pass, including `the_band_rule_needs_three_db_under_and_the_lowest`.
- `jeuvoice-app`: 295 tests pass, 21 ignored. New tests:
  `the_picker_ranks_the_lowest_band0_first`, `the_pick_log_line_has_every_field_and_a_16k_clip`,
  `the_pick_folder_drops_the_oldest_files_over_the_cap` and
  `the_pick_log_setting_is_on_by_default_and_shows_in_advanced`. The picker test now checks that
  `Use this take` writes one line.
- The Python reader was run on a three-decision fake log: 4 pairs, band-0 AUC 0.75, v1
  probability AUC 0.50, and `--no-skip` gave 3 pairs.

## 6. Files

- `crates/jeuvoice-core/src/burst.rs`: `BAND0_DROP_DB`, `MEL_BAND0_MAX`, `probability_of`,
  `keep_band`.
- `crates/jeuvoice-app/src/voice/autofix.rs`: rank key, `PickCandidate`, the 3 dB loop and
  `log_pick_to`.
- `crates/jeuvoice-app/src/voice/state.rs`: `burst_use` / `burst_skip` log the pick; the log
  setting is read when a run starts.
- `crates/jeuvoice-app/src/voice/view.rs`: sorting, the dB labels and the new switch.
- `crates/jeuvoice-app/src/settings.rs`: `burst_save_picks`, default true.

