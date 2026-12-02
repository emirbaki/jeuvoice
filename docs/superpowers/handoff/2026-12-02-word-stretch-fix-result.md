# The stretched-word fix: result

Date: 2026-12-02. Branch `word-stretch-fix`, three commits ahead of `main`, tree clean, not
merged and not pushed. Read `AGENTS.md` first and the spec
`docs/superpowers/handoff/2026-12-02-word-stretch-fix-handoff.md`.

## What landed

| Task | State | Where |
|---|---|---|
| A1. The Turkish length rule | done, 6 tests | `crates/jeuvoice-omnivoice/src/duration.rs` (`tr_duration`, `estimate_frames_tr`, `estimate_frames_for`, `TrLength`), `crates/jeuvoice-core/src/turkish.rs` (`syllable_count`) |
| A2. `tr_rate` and the Advanced switch | done, 2 tests | `crates/jeuvoice-core/src/preset.rs`, `crates/jeuvoice-core/src/project.rs` (`RenderSettings.tr_rule`), the Advanced panel in `crates/jeuvoice-app/src/voice/view.rs` |
| B1. `word_stretch` | done, 4 tests | `crates/jeuvoice-core/src/transcript.rs`, with the threshold `STRETCH_WARN` |
| B2. The fixture acceptance test | **implemented, the strict rule fails** | `crates/jeuvoice-whisper/tests/stretch_fixture.rs` (ignored) |
| B3. "Fix stretch" | done, 3 tests | `crates/jeuvoice-app/src/voice/state.rs` (`StretchSession`, `fix_stretch`), `view.rs` |

The rule: `seconds = syllables / rate + 0.12 * commas + 0.15 * inner sentence ends`, frames at
25 per second, `rate` 7.55 by default. The part 9 text gives 6.63 s and 166 frames. The rule runs
only for a `tr` part. A preset sets the rate with `tr_rate` (`None` = 7.55), and the Advanced
panel has a switch, on by default. Old preset and project files read the defaults.

"Fix stretch" renders six takes with new seeds, transcribes each take, scores the word as seconds
per syllable, sorts the takes and picks the shortest for "Use this take". "Try 3 more" adds three
takes to the same session. The score is `word_stretch(words, word)`. The list marks a take above
`STRETCH_WARN` (0.110) with a warning. If no take has the word, the list keeps its order and the
panel says "The word was not found in the new takes. Listen and pick one."

## The fixture table (the reason B2 fails)

The fixture is `D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9`. The scores are seconds per
syllable for "damara" from the app's own Whisper. CudaWhisper and whisper.cpp gave the same
numbers to three decimals.

| File | Label | Score |
|---|---|---|
| part9_01 | bad | 0.060 |
| part9_02 | bad | 0.053 |
| part9_03 | bad | no value (Whisper merged the word) |
| part9_04 | bad | 0.053 |
| part9_05 | **good** | 0.047 |
| part9_06 | bad | 0.053 |
| part9_07 | bad | 0.053 |
| part9_08 | **good** | 0.040 |
| part9_09 | bad | 0.053 |
| part9_10 | bad | 0.053 |
| part9_11 | bad | 0.053 |
| part9_12 | **good** | 0.047 |
| part9_13 | **good** | 0.037 |
| part9_14 | bad | 0.060 |
| part9_15 | bad | 0.047 |

The worst good take is 0.047 and the best stretched take is 0.047 (part9_15), so "every good
scores lower than every bad" does not hold. Three of the four good takes are still the top three,
and the feature lets the user listen and pick, but the acceptance as written fails.

**Why the numbers are not the handoff numbers.** The handoff table came from the Hugging Face
large-v3-turbo word times (good 0.087 to 0.107). The app's Whisper word spans are about half as
long, so every score is about half. Two consequences follow:

1. The ranking almost survives: the tie is one take.
2. The 0.110 warning threshold never fires with the app's times, because no take reaches 0.060.
   The threshold was not changed: tuning it to the fixture needs the user.

## The decision the user must make

The handoff says to report the table and stop, and not to tune the threshold alone. The options:

1. **Keep the ranking score and accept a tie** (good `<=` bad), with the user's ear as the last
   step. The smallest change, and the feature already picks a good take first.
2. **Recalibrate the warning threshold on the app's timestamps** (about 0.050 s/syllable for this
   fixture). That is tuning to the fixture: it would warn on part9_01, 2, 4, 6, 7, 9, 10, 11 and
   14, but part9_15 (bad) stays under it. Do this only with the user.
3. **Use another score.** The current score reads the word's own times; with the app's shorter
   spans the differences compress. A ratio against the take's own syllable rate, or the HF word
   times, is new research in tts_lab, not a change here.
4. **Leave 0.110.** The warning is then silent on the app's timestamps, which is worse than a
   wrong warning but honest to the handoff.

If the user picks another score, B3 needs that score before merging. Until then the branch is
reviewable but the acceptance is open.

## Tests and commands

Plain suites pass: `scripts\cargo.cmd test` (64 test binaries), the app with `cuda-kernels` and
OmniVoice with `cuda-kernels`. The new plain tests:

- `duration::tests` — the part 9 length, the short question, `İ`/`I`, an English part, the rule
  off, speed 2.0.
- `tests/transcript.rs` — the score, case and punctuation, a missing word, a zero-length word.
- `tests/preset.rs` and `tests/project.rs` — `tr_rate` and `tr_rule` defaults.
- `voice::tests` — six scored takes and the shortest picked, the missing-word message, the
  Advanced switch reaching the render.

The fixture check:

```
$env:JEUVOICE_STRETCH_FIXTURE="D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9"
$env:JEUVOICE_WHISPER_MODEL="C:\path\to\ggml-large-v3-turbo.bin"   # optional
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels --release --test stretch_fixture -- --ignored --nocapture --test-threads 1
```

On this machine the app data folder was not at `%APPDATA%\Jeu\JeuVoice` during the run; the model
sat under the Claude package cache, so `JEUVOICE_WHISPER_MODEL` points at it. Set
`JEUVOICE_STRETCH_CPU=1` to run the same table with whisper.cpp. Two GPU test runs at the same
time run out of the 4 GB card: the first attempt failed to load with 41 MB free while a tts_lab
Python render held the card.

## What changes in the criteria

`compare_voice` and `no_prompt` keep the Turkish rule **off**, with a comment: they compare frame
counts and tokens with the Python engine, which has no such rule. The app and the A2 render table
would otherwise disagree on the frame count by about 10%. If the criterion run should mirror the
app, the rule must be on there and the frame rule revisited; that is a separate decision.

## Left open

1. The B2 decision above.
2. A listen on the app: part 9 with "Fix stretch", then "Use this take", then the ear check.
3. The warning threshold has no effect until it is recalibrated on the app's word times.
4. Merge and push: only the user says so.

## Commits

`65d4a36` the length rule, the rate, the switch and the stretch feature · `5528e9d` the fixture
check · the docs commit follows.

## The decision (2026-12-02, later the same day)

The user chose options 1 and 2 together:

1. **The acceptance is the ranking, not a strict split.** The fixture check passes when the AUC
   is at least 0.9 (`MIN_AUC`) and no good take scores above the warning. The user listens
   last, so a rare tie is acceptable.
2. **The warning is 0.050 s/syllable** (`STRETCH_WARN`), for the app's Whisper only. It comes
   from one word in one fixture, so it is a hint, not a gate.

The fixture run after the change (GPU, `ggml-large-v3-turbo.bin`):

- AUC 0.963. The scores are the same as in the table above. One stretched take (part9_15)
  ties the worst good take at 0.047.
- The warning marks 9 of the 10 stretched takes that have a score, and no good take.
- part9_03 has no score: Whisper heard "damasa tutur tutur".

The app test `fix_stretch_scores_six_new_takes_and_picks_the_shortest` now uses word spans
like the app's Whisper (0.12 s = 0.040 s/syllable for a good take) and checks that the best
take has no warning. The fixture test is now `the_stretch_score_ranks_the_part9_takes`.

B2 is closed. Open: the ear check in the app, and merge and push when the user says so.
