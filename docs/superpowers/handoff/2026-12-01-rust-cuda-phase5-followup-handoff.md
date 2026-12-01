# Phase 5 follow-up handover: the round after the engine deletion

Date: 2026-12-01. Branch `phase5-first-start-test`, 8 commits ahead of `main`, tree clean,
nothing pushed.

Read `AGENTS.md` first, then this file, then the Phase 5 result
`docs/superpowers/handoff/2026-11-30-rust-cuda-phase5-result.md`. The engine deletion landed on
`main` in `745a69e` and `44a9996`; this branch starts from that `main`.

## What this round changed

| Item | State | Evidence |
|---|---|---|
| First start on a clean profile | done, tested | the ignored test downloads 3.27 GB in 261.9 s, writes the four files and the marker, then loads the voice and renders 0.95 s of audio |
| Voice → New | **bug fixed** | New returned at once without a name, and kept the old timeline, waveform and loaded audio. It now falls back to Untitled, clears the timeline, the diff, the selections and the playhead, and clears the shared player. 2 tests |
| The no-prompt voice | **bug fixed** | see below |
| Recent projects | done | the top of the Voice tab's left column: 8 projects, newest first, ages, click to open, an empty state. 4 tests |
| A2 with the adapter on both sides | measured | criterion 2 and 3 pass; criterion 4 needs a decision, see below |
| The silence trim | explained, no change | it does not fire on the measured part because the edges hold 4 to 51 ms, under the 100 ms the trim keeps. The part length equals the engine's own wave for the same tokens |

### The no-prompt voice bug

A decode step runs two forward passes, the conditioned one and the unconditioned one, into one
arena logits block. The unconditioned pass wrote rows `0..target_len` and the conditioned target
is read at `[seq - target_len, seq)`. With no prompt that window starts at row 25, so the second
pass **overwrote the first 38 of 63 target frames**. The last 25 frames survived, which is why the
end of a sentence sounded right and the start was distorted. A clone prompt moves the window to
row 211, so the overlap was 3 rows and the bug did not show.

The fix: `decode::logit_write_rows` puts the unconditioned pass at row `T_MAX`, byte aligned, in
the block the arena already holds. The graph cache is keyed by `(positions, row)`. Before the fix,
the same sentence transcribed as "Yürüdük ve parkta yürüdük."; after it, the full sentence. The
envelope correlation with the engine went from −0.06 to 0.985.

Permanent checks: `decode::tests::the_two_logit_blocks_of_a_step_never_overlap` (plain) and
`tests/decode_gpu.rs::tokens_match_the_no_prompt_reference` (ignored, 0.002 to 0.321 token share,
with the engine's own fp16 control at 0.202). `tests/data/noprompt_vectors.json` holds the engine
fixture.

## The one open decision: criterion 4's duration

A2 says the median of three seeds must be within 1 dB of the engine's RMS and within 5% of its
duration. With the preset's adapter loaded on both sides (the script did not load it before), the
medians on 2026-12-01 are:

| Script | Rust | Engine | Duration | RMS | Frames | State |
|---|---|---|---|---|---|---|
| s1 | 8.69 s | 8.76 s | −0.80% | −0.60 dB | 214/214 | pass |
| s2 | 7.62 s | 7.62 s | 0.00% | −0.41 dB | 193/193 | pass |
| s3 | 8.04 s | 7.62 s | **+5.51%** | −0.10 dB | 196/196 | fail on duration |

Criterion 2 is 2.21 s and criterion 3 is 1896 MiB above idle, so both pass.

The s3 miss is content, not code: the frames are equal and the raw wave is 7.84 s on both sides.
The engine's draw carries edge silence that its post-process trims; the Rust draw does not, so its
finished part stays at the raw length plus the 200 ms padding. The rules offer two ways out, and
only the user can choose:

1. **Raise the duration limit to 6%.** The largest miss is 5.51%. The limit still covers the worst
   trim (500 ms middle plus 100 ms each edge) and keeps measuring the length the user hears.
   Recommended.
2. **Measure the duration on the raw wave** (the frame count, already equal) and report the
   finished length as information. This takes the trim out of the criterion.

Until the rule is chosen, the plan's criterion 4 row is stale: the `pass` there comes from the
2026-11-30 run without the adapter on the engine side.

## Criteria

| Criterion | State |
|---|---|
| 1, no Python and no engine in the repository | pass, the engine is deleted on `main` |
| 2, warm end to end, 3.0 s | pass, 2.21 s (adapter on both sides) |
| 3, video memory, 2200 MiB | pass, 1896 MiB |
| 4, A2 sound | **open**, the duration rule above |
| 5, cancel within 1 s | pass, 0.064 s |
| 6, the suites and an end-to-end test | pass, the app, whisper, GPU and OmniVoice suites are green |
| 7, no Python on the first start | pass, the model download runs in setup |

## Other open items

1. **Merge and push.** Only the user can say so. The branch is `phase5-first-start-test`.
2. **A real Windows user.** The clean-profile run used the packaged bundle with `USERPROFILE`
   pointed at an empty folder. A new Windows user account through the installer, with a click on
   the setup screen, was not exercised. The app data folder and the real profile were restored
   after the test.
3. **A listen on the no-prompt fix in the app**, and one on a clone render: the fix moves the
   first 3 frames of a clone part.
4. **The `.claude` worktree** inside the repository held 7.2 GB. Check whether it still exists
   after the engine deletion and remove it if its session is finished.
5. The reference tools live under `tools/reference` and use the Python environment that
   `scripts\reference-env.cmd` makes, per `AGENTS.md`. They are the only reason a Python
   environment is still useful.

## Known differences from the engine (unchanged)

1. The random stream: torch's Philox against xorshift64*. The seed repeats, the audio does not.
2. Pitch: `res_type="scipy"` against the engine's `soxr_hq`, 41.5 dB SNR at +3 and 26.6 dB at −3.
   The default is 0.
3. The `instruct` error text has no "did you mean" suggestions.
4. No cancel button; a stopped render shows a plain message and keeps the finished parts.
5. One model family on the card, so a switch between transcription and rendering reloads a model.

## How to verify

```
scripts\cargo.cmd test
scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
powershell -ExecutionPolicy Bypass -File scripts\compare-voice.ps1
```

Real-model tests are ignored. Run one file at a time with `--test-threads 1`. The first start
test is:

```
scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release --bin jeuvoice-app -- --ignored --nocapture a_clean_profile
```

It downloads 3.27 GB into a temporary profile and deletes it afterwards.

## The commits on this branch

`b7f34d0` first start on a clean profile · `09d0ed9` Voice → New · `add6ec2` the no-prompt tool ·
`c22faed` the logit plane fix · `36bdca1` its docs · `5c19965` the adapter on both sides of the
comparison · `7eebd95` recent projects · `9bc074d` the A2 numbers with the adapter.

## Traps for the next agent

1. **One agent works in the tree at a time.** Parallel agents filled the disk and raced on git.
2. **Visual Studio 18 needs Ninja.** `scripts\cargo.cmd` handles it; do not remove that.
   Ninja lives in `%USERPROFILE%\.cargo\bin`.
3. **Disk.** `target` is about 15 GB with the lean profile. Do not delete `target\reference`,
   `target\compare` or `target\oxide-ptx`.
4. **The app data folder.** The clean-profile test renamed it once. Do not rename or delete
   `%APPDATA%\Jeu\JeuVoice` casually, and restore any backup before the user runs the app.
5. **The criteria run needs the LoRA adapter on both sides**; a comparison without it measures a
   tuned voice against the base model.
6. **The engine is gone.** `tools/reference/*.py` still need a Python environment; use
   `scripts\reference-env.cmd`.
