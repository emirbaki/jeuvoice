# Phase 5, the rest: the supervisor review and the subagent briefs

Date: 2026-11-30. Branch `phase5`, head `7378ea4`. Written by the supervisor after a review of `2026-11-30-rust-cuda-phase5-remaining-handoff.md` (the remaining handoff) and the measured files in `target\compare\voice\`. Read `AGENTS.md` first, then this file, then the plan `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`.

Part A says what the remaining handoff gets right and where the supervisor disagrees. Part B gives five work packages, in order. Part C has the decisions that only the user can make.

---

# Part A: the review

## A1. Agreed and checked

| Claim | Checked how | Result |
|---|---|---|
| The four packages of the counter-handoff are merged | `git log`, branch `phase5` | true, the tree is clean |
| Criterion 2 passes (warm, median of 5) | `target\compare\voice\criteria-final.txt` | 2.25 / 2.16 / 2.15 s against 3.0 s |
| Criterion 3 passes | the same file | 1822 MiB above idle against 2200 MiB (the engine: 2034 MiB) |
| The R1 gap of 1.1 s was the first call in a process | the remaining handoff, A3, and `r1-probe*.txt` | agreed: the warm service token stage is 2.03 s |
| Both sides render with the same settings | `examples/compare_voice.rs` lines 92 to 104 against `tools/reference/compare_voice_reference.py` lines 50 to 58 | the same: product mode, guidance 2.5, 32 steps, `t_shift` 0.1, layer penalty 5.0, position temperature 5.0, class temperature 0.0, seed 42, `<|denoise|>` with a prompt |
| No level gain on either side | `audio_decode::post_process` (line 84): a reference RMS of 0.126 is not under 0.1, so no gain | agreed |
| The WAV writer clamps | `service::write_wav` (line 236): `clamp(-1.0, 1.0)` | agreed. Only 9 (Rust) and 10 (engine) samples of s2 reach full scale. Clipping is not a factor |
| The trap of C5 (the reference tools need `engine\.venv`) | `tools/reference/*.py` imports | agreed, and important |

## A2. Where the supervisor disagrees: criterion 4 is not only "different random tokens"

The remaining handoff says that the two sides draw different tokens, and that the duration and the level "move with the content". It recommends option A, the median of 3 seeds per side.

The duration supports that: it moves both ways (−3.76%, +4.49%, +1.77%). **The level does not.** The Rust RMS is lower on all three scripts, and the Rust crest factor (peak over RMS) is higher on all three:

| Script | RMS difference | Rust crest factor | Engine crest factor |
|---|---|---|---|
| s1 | −1.17 dB | 9.18 | 8.33 |
| s2 | −1.36 dB | 8.62 | 7.37 |
| s3 | −0.90 dB | 9.66 | 8.71 |

(Crest factor measured by the supervisor from the WAV pairs in `target\compare\voice\`.)

Random content would move the level both ways, as it moves the duration. Three of three in one direction, with a crest gap of about 1 dB that matches the RMS gap, points at a **systematic** difference: the Rust audio has the same peaks and less energy between them. Three scripts are too few to prove it, but they are enough to doubt it.

The consequence: option A averages out random content. It cannot remove a bias. With the gaps above, the median of 3 seeds would most likely still be outside 1 dB on s1 and s2. So the next step is not a new rule. The next step is a measurement that says **which stage** owns the level gap. WP-5 below does it.

## A3. Smaller disagreements and additions

1. **The pitch target of C2 is a trap.** The engine calls `librosa.effects.pitch_shift(wav, sr, n_steps)` (`engine/jeuvoice_engine/jobs.py`, line 210). Its default resampler is `res_type="soxr_hq"` (`librosa/effects.py`, line 470), the libsoxr high-quality resampler, a large C library. "Within 1e-3 of librosa" needs that resampler, or a test that pins another `res_type`. Part C asks the user.
2. **The criteria file is UTF-16.** `criteria-final.txt` is written by PowerShell 5.1 with its default encoding, UTF-16 with a BOM. The project rule is UTF-8 without a BOM, and a tool that greps the file finds nothing. Fix it in `scripts\compare-voice.ps1` (`Out-File -Encoding utf8` writes a BOM in 5.1, so use `[IO.File]::WriteAllText` with `UTF8Encoding($false)`).
3. **The order of the remaining work.** The remaining handoff puts P8 first. The supervisor puts WP-5 (the level gap) first: it is small, it can change what "done" means for criterion 4, and every later package uses its protocol.

---

# Part B: the work packages

**Run them one at a time in the main tree.** The remaining handoff (Part D, trap 1) records that parallel agents filled the disk twice and collided on git. Each package works on its own branch from `phase5`, commits after each step, and the supervisor merges it before the next package starts. Do not push, and do not merge to `main`.

Rules for every package: `AGENTS.md`, tests first (see the test fail, then fix), `scripts\cargo.cmd` only, one GPU test file at a time with `--test-threads 1`, UTF-8 without a BOM, STE English in code and docs. Never delete `target\reference`, `target\compare` or `target\oxide-ptx`. A package that changes a kernel runs all five suites.

## WP-5. Find the stage that owns the level gap (first, about half a day)

**Branch:** `phase5-level-gap`. **Owns:** `examples/compare_voice.rs`, `tools/reference/compare_voice_reference.py`, `scripts/compare-voice.ps1`, a new pure module for the audio statistics, the development log. **No model code.**

Steps:

1. **The statistics module (plain tests, no GPU).** For a wave: the RMS in dBFS, the peak in dBFS, the crest factor, the duration, the lead and trail silence. Also the RMS of the **speech only** (the frames above a gate of −40 dBFS), because a longer pause lowers the plain RMS with no change in the voice. Test each on synthetic waves with known values.
2. **The token files.** The Rust side already writes `s1_tokens.bin`. Make both sides write the `[8, T]` tokens of every script and every seed (the engine: the tokens before its audio decoder, from `model.generate` with the tokens returned, or a hook. Read `omnivoice.py` to find the cleanest point).
3. **The 2×2 swap.** For each script, decode four ways and measure step 1 on each:

   | | Rust decoder (`Voice::wave_from_tokens`) | Engine decoder (the tokenizer `decode` in Python) |
   |---|---|---|
   | Rust tokens | today's Rust WAV | new |
   | Engine tokens | new | today's engine WAV |

   Apply the same post-process to all four (the P1 port equals the engine within 1e-8). If the row decides the level, the token stage owns the gap. If the column decides, the decoder owns it.
4. **Three seeds per side** (42, 43, 44), as option A of the remaining handoff describes, with `torch.manual_seed` before every engine render. Report each draw, the median, and **the sign of every RMS and crest difference**. Nine draws in one direction is evidence of a bias. A mixed sign is evidence of content.
5. **Fix the criteria file encoding** (A3, point 2).
6. **Report** to the supervisor: the 2×2 table, the 9-draw table with signs, and a one-line verdict: "token stage", "decoder", or "content only". Do not change model code. If the decoder owns the gap, give the per-layer comparison against the Phase 3 fixture as a next step, not a fix.

**Done means:** the two tables in the development log, the verdict, and the criteria file in UTF-8.

## WP-6. P8, long-text chunking

**Branch:** `phase5-chunking`. **Owns:** `crates/jeuvoice-omnivoice/src/service.rs`, a new chunk module next to it, a new `tools/reference/chunk_reference.py`, their tests.

Steps:

1. Read `_generate_chunked` in `engine/.venv/Lib/site-packages/omnivoice/models/omnivoice.py`. Write down in the plan: the split rule (`audio_chunk_duration` 15 s, `audio_chunk_threshold` 30 s), how it chooses split points in the text, the chunk order, whether each chunk gets the voice prompt, the seed of each chunk, and how the chunks join (a cross-fade, a pause, or a plain join).
2. The reference tool renders one long script (about 40 s) with the engine and writes the WAV, the chunk texts and the per-chunk durations.
3. A pure function splits a part by the engine's rule. Text cases first: under the threshold (no split), just over it, a long sentence with no split point, and digits after the normalizer.
4. The service renders the chunks and joins them as the engine does. A part under the threshold must take the same code path as today: a test proves that its tokens do not change.
5. One ignored real test renders the long script and compares it with the WP-5 protocol.

**Done means:** the split cases equal the engine's chunk texts, short parts are unchanged, and the long script is measured with the WP-5 protocol.

## WP-7. The small items

**Branch:** `phase5-small-items`. **Owns:** the voice tab cancel handling, `LocalEngine::fetch_adapter`, a new instruct normalizer, the load warm-up. Each item is its own commit.

1. **Cancel is not a failure** (C6.1). `wait_job` treats `Cancelled` as a failure. A cancelled render shows a plain message ("The render stopped. The finished parts are kept.") and no error. Add the cancel button only if the tab has the space for it in its current layout, and ask the supervisor first: this is a UI change.
2. **`fetch_adapter` on `LocalEngine`** (C6.2). Wire the P6 downloader to the trait. A test with a fake HTTP client. Then a preset with an adapter loads with no Python.
3. **`instruct`** (C6.3). Port `_resolve_instruct` with vectors from the engine (a small reference tool), so a preset with an instruction gives the same style ids. Today all presets keep `instruct: null`, so this is for parity, not a fix.
4. **A warm-up at load** (A3 of the remaining handoff). After `Voice::load`, render one short text and throw it away. Measure the first-part time before and after, and the extra load time. Keep it only if the user's first part gets faster by more than the load gets slower.

**Done means:** each item has its test, the five suites pass, and the development log has the warm-up numbers.

## WP-8. P4, the pitch shift (only after the user decides Part C, point 3)

**Branch:** `phase5-pitch`. **Owns:** a new pitch module, its reference tool and tests, and a lesson if a GPU kernel is added.

1. Read `librosa.effects.pitch_shift` and `librosa.effects.time_stretch` in `engine\.venv`: the STFT size and hop, the phase vocoder, the resample ratio, and the length fix at the end.
2. Port it on the CPU first. A pitch shift of one part is small work, so a kernel is not needed unless a measurement says so.
3. Test against librosa on tones and on one rendered part, with the `res_type` that the user picks (Part C, point 3).
4. Apply it where the engine does (`jobs.py`, line 180): per part, after the post-process, before the file is written. A test proves that 0 semitones leaves the wave unchanged, bit for bit.

**Done means:** the test passes with the agreed tolerance, and 0 semitones changes nothing.

## WP-9. P7 and the default switch (only after the user agrees, Part C)

**Branch:** `phase5-setup`. This package removes user-facing things, so it starts only when criterion 4 has an agreed rule and a pass, the ear check passes, and WP-6 is merged.

1. Remove the Python steps from `crates/jeuvoice-app/src/setup/steps.rs` (Python, `uv venv`, `uv pip install`, verify). Keep the disk and GPU checks. Update their tests.
2. Remove the Python archive from `packaging\windows\collect.ps1`. Keep the CUDA and cuBLAS DLLs. Build the bundle and record the old and the new installer size.
3. Invert `services/engine.rs::rust_voice_requested`: the Rust path first, the Python engine as the fallback when the Rust load fails. Update its three tests.
4. Update the README's first-start section.
5. Do **not** delete `engine/` or `crates/jeuvoice-engine-client` in this package. That waits for Part C, point 4.

**Done means:** a fresh user profile with no Python renders on the Rust path, a machine with the Python engine still works, and the installer is smaller by the Python archive.

---

# Part C: decisions for the user

1. **Criterion 4.** Wait for WP-5 before you change the rule. If WP-5 says "content only", the supervisor recommends option A (the median of 3 seeds) plus the ear check. If WP-5 finds a bias, the stage that owns it gets a fix first.
2. **The ear check.** Listen to `target\compare\voice\rust_<id>.wav` against `engine_<id>.wav` now. Say if the Rust audio sounds quieter or thinner. That is a useful signal for WP-5.
3. **The pitch target.** Choose one:
   - match librosa within 1e-3 with its default `soxr_hq` resampler, which needs a port or a binding of libsoxr (large), or
   - match librosa within 1e-3 with a simpler resampler that the test pins (for example `res_type="polyphase"`), and accept a small audible difference from the engine, or
   - an ear check only, at +3 and −3 semitones.
   The supervisor recommends the second one: the default pitch is 0, so few renders use it.
4. **Deleting `engine/`.** The supervisor recommends: delete the server (`engine/jeuvoice_engine`) and `crates/jeuvoice-engine-client` after WP-9, and keep the Python environment as a developer tool for the reference scripts, with a README note in `tools/reference/`.
5. **The `.claude` worktree** in the repository (7.2 GB). Remove it if its session is finished.
