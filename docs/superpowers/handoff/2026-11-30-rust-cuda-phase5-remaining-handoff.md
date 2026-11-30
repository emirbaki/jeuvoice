# Phase 5 remaining: the handoff for a supervisor agent

Date: 2026-11-30. Branch `phase5`, head `5ded59a`, tree clean. Read `AGENTS.md` first, then
this file, then the plan `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`.
The earlier record is the counter-handoff `docs/superpowers/handoff/2026-11-27-rust-cuda-phase5-counter-handoff.md`.

This handoff states what is verified, the one criterion that does not pass and the decision it
needs, and the remaining work packages with their steps and acceptance.

## Part A: what is done and verified

### A1. The packages

| Package | State | Evidence |
|---|---|---|
| P1, post-process | done | 1e-8 against the engine's `_post_process_audio` on 50400 samples, both the reference-level and the peak case |
| P2, text to parts | done | 6 of 6 engine cases in `tests/parts.rs`, digits included after P3 |
| P3, `trnorm` | done | 1271 of 1271 engine cases in `tests/trnorm_vectors.rs` |
| P4, pitch shift | **not started** | the preset default is 0, so nothing differs today |
| P5, render service | done | `service::Voice`, the part loop, a cancel in 0.064 s, `LocalEngine: EngineApi`, the `JEUVOICE_RUST_VOICE=1` switch |
| P6, training helpers | done | manifests byte-identical, cleaned WAVs identical, 25 tests |
| P7, setup and packaging | **not started** | waits for criterion 4 and the ear check |

The four packages were built on their own branches and merged into `phase5` in the handoff's
order: `phase5-compare-voice` (WP-2), `phase5-trnorm` (WP-3), `phase5-train-helpers` (WP-4),
`phase5-local-engine` (WP-1). The only text conflict was `docs/development-log.md`.

### A2. The criteria on the merged branch

Medians of five warm runs after one warm-up. RTX 3050 Ti Laptop, 4 GB, driver 621.14, clock
1822 to 1950 MHz, 64 to 72 C. The scripts s1, s2 and s3 are 8.56, 7.72 and 7.84 s of raw audio.

| Criterion | Limit | Result | State |
|---|---|---|---|
| 2, end to end warm | 3.0 s | 2.25 / 2.16 / 2.15 s | **pass** |
| 2, frames against the engine | equal | 214/214, 193/193, 196/196 | pass |
| 3, video memory above idle | 2200 MiB | 1822 MiB | **pass** |
| 4, duration and RMS | 2% and 1 dB | 1 of 3 scripts inside both | **fail**, see Part B |
| 5, cancel within 1 s | 1 s | 0.064 s | pass |
| 6, the suites and an end-to-end test | all | five suites pass; a real render test writes `part_1.wav` | pass |
| 7, no Python on the first start | — | P7 not started | open |

The engine needs 5.92, 5.46 and 5.46 s for the same scripts and 2034 MiB above idle, so the
Rust path is about 2.6 times faster and uses 200 MiB less.

### A3. R1, the 1.1 s question

The service measured 3.39 s cold against 2.30 s (median) for `examples/render_tokens.rs`. The
gap was the first call in a process: the kernel module, the first cuBLAS heuristics and the
graph capture. The service's warm token stage is **2.03 s** against 2.10 s for the example.
The per-call decode arena is not built at `class_temperature = 0`, so it was never a candidate.

A warm-up during `load` would move about 1.5 s off the user's first part. That is an
optimisation, not a criterion, because criterion 2 measures warm runs.

### A4. How to check this state

```
scripts\cargo.cmd test
scripts\cargo.cmd oxide test -- -p jeuvoice-gpu
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels
scripts\cargo.cmd oxide test -- -p jeuvoice-whisper --features cuda-kernels
powershell -ExecutionPolicy Bypass -File scripts\compare-voice.ps1
```

The gamma runs last and takes about 20 minutes; it writes `target\compare\voice\criteria-final.txt`.
The real-model tests are ignored; run one file at a time with `--test-threads 1`.

## Part B: criterion 4, the decision

### B1. The protocol as written

Criterion 4 says: "The sound matches the engine: duration within 2%, RMS within 1 dB, and an
ear check on the same script with the same voice." `scripts\compare-voice.ps1` runs one draw per
side per script, with seed 42 on both sides.

### B2. The numbers

| Script | Rust | Engine | Duration | RMS | Rust RMS | Engine RMS |
|---|---|---|---|---|---|---|
| s1 | 8.20 s | 8.52 s | −3.76% | −1.17 dB | −19.71 dBFS | −18.54 dBFS |
| s2 | 7.92 s | 7.58 s | +4.49% | −1.36 dB | −18.71 dBFS | −17.35 dBFS |
| s3 | 8.04 s | 7.90 s | +1.77% | −0.90 dB | −19.70 dBFS | −18.80 dBFS |

Only s3 is inside both limits. The lead silence matches on all three (0.101 to 0.103 s against
0.102 to 0.104 s). The trail differs on s2: 0.120 s against 0.202 s.

### B3. The cause, and what is ruled out

The engine seeds torch's Philox stream; the Rust path uses xorshift64*. The two draw **different
tokens**, so the audio content differs, and the duration and the level move with the content.

Ruled out, with evidence:

| Candidate | Evidence |
|---|---|
| The level gain | The prompt RMS is 0.126 on both sides, and the engine's rule scales only a reference under 0.1. No gain is applied on either side |
| The decoder | Phase 3 measured a maximum error of 0.0037 on a 0.96 peak, about 0.4% |
| The post-process | P1 is 1e-8 against the engine on 50400 samples |
| The trim thresholds | Both sides use 500, 100 and 100 ms; the trail difference follows from the different content |

### B4. The options

| Option | What it does | Cost | Verdict |
|---|---|---|---|
| **A. Median of 3 seeds per side, plus the ear check** | Measures where the distribution sits instead of one draw | 3 times the measurement time, minutes | **Recommended** |
| B. Port torch's Philox stream | Same randomness as the engine | Weeks, and the plan already ruled out sample equality because the kernel rounding differs | Rejected before |
| C. Keep the rule, do not become the default | Nothing changes | Phase 5 never closes | Not useful |
| D. Compare distributions over 10 seeds | Statistical evidence | Longer than A, no extra decision power | Redundant with A |

### B5. What A changes, exactly

1. `examples/compare_voice.rs`: render seeds 42, 43 and 44 per script in the timed loop, and
   report the median per stage and per script. `tools/reference/compare_voice_reference.py`:
   the same three seeds, `torch.manual_seed` before every render.
2. `scripts\compare-voice.ps1`: compare the medians with `compare` mode and print the median
   duration and RMS against the limits.
3. The plan's criterion 4 text becomes: "The median of three seeds per side is within 2% of the
   engine's duration and within 1 dB of its RMS, and the ear check passes on the WAV pairs."
4. Only the user can change a criterion. The supervisor must ask before editing the plan text.

### B6. What the supervisor must not do

- Do not tune the model or the post-process to pass one draw. The failure is the protocol, not
  a defect of the model.
- Do not change the RNG to imitate the engine's stream for one seed. That hides the difference
  and cannot reach sample equality.
- Do not mark criterion 4 as passed without the user's agreement on the new rule.

## Part C: the remaining work

### C1. P8, long-text chunking (new, must precede the default)

**Why:** the engine splits a part over `audio_chunk_duration = 15 s` and
`audio_chunk_threshold = 30 s` and generates the chunks one by one
(`omnivoice/models/omnivoice.py`, `_generate_chunked`). The Rust path decodes a whole part as one
sequence. A long paragraph therefore approaches `weights::T_MAX`, and its sound and length can
diverge from the engine.

**Steps:**

1. Read `_generate_chunked` and record the split rule, the chunk order and the seam handling in
   the plan.
2. A reference tool renders one long script (about 40 s) with the engine and saves the WAV.
3. A Rust function splits a part by the engine's rule and renders the chunks, then joins them
   the same way.
4. Tests: the split rule on text cases (plain), and one ignored real render of the long script
   against the reference, compared with the Part B protocol.

**Done means:** the long script is inside the same bounds as the short ones, and a short part
still renders exactly as today.

### C2. P4, the pitch shift

**Why:** the engine runs `librosa.effects.pitch_shift` on each rendered part. The default is 0,
so no preset changes today, but a preset with a non-zero pitch sounds different.

**Steps:** read `librosa.effects.pitch_shift` (a phase vocoder time stretch, then a resample),
port it with a test against librosa on a few tones, add the `gpu-bench` row or the CPU timing,
and write the Turkish lesson if a kernel is added. Apply it where the engine applies it: after
the post-process, per part, before the file is written.

**Done means:** a +3 semitone render is within 1e-3 of librosa's, and the default 0 changes
nothing.

### C3. P7, setup and packaging

**Why:** the first start installs Python, a venv and the locked packages, 10 to 15 minutes. That
is the last large user-facing cost of the Python engine.

**Steps:** remove the Python archive from `packaging\windows\collect.ps1` and the app's setup
steps (`crates/jeuvoice-app/src/setup/steps.rs`: disk, GPU, Python, `uv venv`, `uv pip install`,
verify), keep the disk and GPU checks, and keep the CUDA and cuBLAS DLLs. Update the README's
first-start section and the tests that drive the setup steps.

**Done means:** a fresh install with no Python renders with the Rust path, and the installer
size drops by the Python archive.

### C4. The default switch

**Why:** today the Rust path needs `JEUVOICE_RUST_VOICE=1`.

**Steps:** invert `services/engine.rs::rust_voice_requested` into "Rust first, Python as the
fallback", keep the fallback when the load fails, and update the three tests. The switch waits
for: criterion 4's rule agreed and passed, the ear check, P8, and P7.

**Done means:** a fresh install renders on the Rust path with no variable, and a machine with
the Python engine still works.

### C5. Deleting `engine/` and `crates/jeuvoice-engine-client`

**Trap:** the reference tools (`tools/reference/*.py`, including `parts_reference.py`,
`trnorm_reference.py`, `audio_post_reference.py`, `compare_voice_reference.py`) import
`omnivoice`, `transformers`, `torch` and `trnorm` from `engine/.venv`. Deleting `engine/`
deletes that environment and breaks every future comparison with the engine.

**Recommendation:** delete `engine/jeuvoice_engine` (the server) and the engine client only, and
keep the venv, moved to `tools/reference/venv` or left where it is with a README note. This needs
the user's decision.

### C6. Small items

1. **A cancelled render looks like a failure** in the voice tab: `wait_job` treats `Cancelled` as
   a failure and there is no cancel button. The Rust path stops in 0.064 s; the UI needs a
   message.
2. **`fetch_adapter` on `LocalEngine` returns a plain error**, because P6's downloader is not
   wired to the trait. A preset that needs an adapter still downloads through Python today.
3. **`instruct` is not normalized.** The engine's `_resolve_instruct` canonicalises the text
   before the style ids. The app's presets keep `instruct: null`, so nothing differs today.
4. **The voice reloads after a card family switch**, 10.2 s with the adapter (measured). One
   family on the card is the user's decision; a warm-up at load would hide part of the cost.
5. **The target directory** is 15.3 GB after the lean profile (was 57.4 GB). A stale `.claude`
   worktree inside the repository holds another 7.2 GB and can be removed if that session is
   dead.

## Part D: traps for the supervisor

1. **One agent at a time in the tree.** Parallel agents filled the disk twice and collided on
   git. Use worktrees with a shared `target` if parallel work is unavoidable, and watch the
   disk.
2. **The disk.** `target\debug` and `target\release` may be deleted; `target\reference` (the
   fixtures), `target\compare` (the WAV pairs) and `target\oxide-ptx` must stay. The lean
   profile is in the workspace `Cargo.toml`; a profile change needs a clean rebuild.
3. **One GPU test file at a time**, `--test-threads 1`, and `%CUDA_PATH%\bin\x64` on PATH for
   `gpu-bench`. Two runs at once run out of the 4 GB.
4. **The ear check needs the user.** The supervisor cannot close criterion 4 alone.
5. **`nvidia-smi` may answer with an error line** when the driver is busy; the sampler now
   ignores it. A criteria run must not be restarted for that.
6. **`compare-voice.ps1` runs the Python side**, which loads the 2.45 GB model. It skips with a
   message when the model folder is missing.

## Part E: open decisions for the user

1. **Criterion 4:** accept the median of three seeds per side plus the ear check, or choose
   another rule.
2. **The ear check:** listen to `target\compare\voice\rust_<id>.wav` against `engine_<id>.wav`.
3. **The order of the remaining work:** the recommendation is P8, then P7 and the default
   switch, then P4. The user may reorder.
4. **Deleting `engine/`:** keep the venv for the reference tools, or replace it with a separate
   developer environment.
5. **The `.claude` worktree** (7.2 GB) inside the repository: remove it if that session is dead.
