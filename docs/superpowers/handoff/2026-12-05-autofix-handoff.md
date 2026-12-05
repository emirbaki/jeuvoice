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
