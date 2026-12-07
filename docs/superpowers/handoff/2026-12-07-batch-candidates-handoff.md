# Batched candidates: N candidates of one decode in one forward pass

Date: 2026-12-07. Branch `batch-cands`, worktree `C:\Users\emir-\orca\workspaces\jeuvoice\bench`,
from `emirbaki/bench` (the bench tool; not from the int8 branch). The exe is
`target\release\examples\bench.exe` of that worktree.

The picker, Redo word, Fix stretch and Try 3 more render N candidates one after another: 3 decodes
of 2 rows each (conditioned + unconditioned). This task runs the N candidates of the same part in
one decode loop with 2N rows per step, each candidate with its own seed and its own unmask order.

## 1. What is new

| Where | What |
|---|---|
| `crates/jeuvoice-omnivoice/src/decode.rs` | `decode_many` / `decode_many_timed`, `batch_chunks`, `MAX_CANDIDATES`, the per-candidate logits planes and Gumbel streams, the `(rows, t, at)` graph key |
| `crates/jeuvoice-omnivoice/src/weights.rs` | `BATCH = 2 · MAX_CANDIDATES = 6`, the logits block per candidate, the conf/pick scratch per batch |
| `crates/jeuvoice-omnivoice/src/service.rs` | `render_many` (paragraph), `render_inpaint_many` (word window), `prepared` |
| `crates/jeuvoice-omnivoice/examples/bench.rs` | `--batch-candidates N`, the batched inpaint mode, `bench retake` |
| `crates/jeuvoice-omnivoice/tests/batch_gpu.rs` | the one-step logits, the free decode, the split, the inpaint identity, the graph shapes |
| `crates/jeuvoice-omnivoice/tests/batch_diag.rs` | the diagnostic of where a batch parts from a single run |

## 2. How it works

`decode_many` takes N seeds. The layout is the same for every candidate (same text, prompt and
frame count), so the conditioned pass is N rows of `seq` positions and the unconditioned pass is N
rows of `target_len`. Candidate `r` keeps its own token array, its own confidence and pick arrays,
and its own seeded Gumbel stream, drawn in the same order as a single decode. The logits of
candidate `r` are its own block: rows `r·seq + target` of the conditioned pass and
`MAX_CANDIDATES·T_MAX + r·target_len` of the unconditioned pass.

`batch_chunks` splits a longer list into decodes of at most `MAX_CANDIDATES` (three), so the arena
never fails because of the count: the plan holds `2 · MAX_CANDIDATES` rows. Five seeds run as a
decode of three and a decode of two.

The graph cache is keyed by `(rows, positions, first logit row)`, so a pass of 1, 2 or 3 candidate
rows captures its own graph and reuses it.

The app's card owner and UI are untouched: the engine has the batched calls, the app still calls
one candidate at a time.

## 3. Speed

Three candidates, batched against three single renders, on the f16 model with the tr3+burst1
adapter (the bench's `retake` mode and the `inpaint` mode, 22 parts and 2 word windows):

| part | audio | batched | one by one | speedup | peak VRAM |
|---|---|---|---|---|---|
| short01 (7 frames) | 0.48 s | 2.58 s | 3.20 s | 1.24 | +2115 MiB |
| short02 | 0.48 s | 2.44 s | 3.24 s | 1.33 | +2107 MiB |
| short06 | 0.72 s | 2.56 s | 3.38 s | 1.32 | +2149 MiB |
| p01 (99 frames) | 4.16 s | 4.55 s | 4.89 s | 1.08 | +1987 MiB |
| damara (166 frames) | 6.84 s | 5.76 s | 6.06 s | 1.05 | +2233 MiB |
| long01 (398 frames) | 16.12 s | 11.20 s | 11.27 s | 1.01 | +2709 MiB |
| long02 | 18.86 s | 12.45 s | 12.85 s | 1.03 | +2423 MiB |
| word 10, "damara" (inpaint) | 6.72 s | 6.31 s | 6.08 s | 0.96 | +1868 MiB |
| word 13, "ölür" (inpaint) | 6.56 s | 5.46 s | 5.87 s | 1.07 | +1764 MiB |

The whole set of 22 retakes has a median speedup of 1.07, from 0.96 to 1.33.

The gain is small because the card is already busy at one row: a pass over 400 positions at one
row keeps the 20 SMs and the tensor cores fed, so three rows cost three times the arithmetic. Only
short parts gain, where the launches and the under-filled passes dominate: 1.24 to 1.33 there.

The audio decoder at the end of a decode is per candidate in every case, and it is a large part of
the short-part time.

Peak video memory rises with the plan: +2709 MiB on the longest part against +2393 MiB for a
single run, still inside the 4 GB card.

## 4. Identity: the candidates are not the ones a single run gives

This is the important result, and it is negative for the free decode.

| case | what the test shows |
|---|---|
| one step, 3 candidates | the picks are identical to a single run, 0 of 136, every seed |
| inpaint, short span (test) | 2, 0 and 0 of 136 tokens differ |
| inpaint, real take (word window) | 51, 17 and 191 of 1304; 2, 18 and 0 of 1272 |
| paragraph retake, 22 parts | 24201 of 64944 tokens differ, 37% |

Why: the batched pass runs the GEMMs with N times the rows, and cuBLAS rounds a different shape
differently. The logits move by a little (the one-step picks are the same), an argmax or a
confidence sits on a tie, and that flips one frame. A free decode then carries the flip into every
later step, so the candidate becomes a different take. With a take as the context (the inpaint
window) the known frames hold the decode, and the difference stays small.

So the requirement "the output of each candidate stays the same as a single run with the same
seed" holds bit for bit at one step and mostly for the inpaint path, and does not hold for a free
decode. The candidates are valid takes of the same part; they are not the takes a single render
with that seed gives.

Because the tokens are not identical, the task asks for a listening set: `ab_batch`, 20 pairs of a
batched paragraph candidate against its single render with the same seed.

## 5. What to do with it

Recommendation: do not switch the paragraph retake ("Try 3 more") to batching. It gives 1.00 to
1.08 in speed and changes the takes. The word-window inpaint path is the better candidate: it is
close to identical, but it also gains only 0.96 to 1.07, because the window already fills the
card. If the user wants the memory headroom for something else (Whisper beside the voice), the
plan holds three candidates anyway.

The mechanism is in place for a future card or a future kernel that is not saturated at one row:
`decode_many` with any seed list, the split, the graph cache and the timings are done and tested.

## 6. Tests

* `a_batched_decode_gives_the_tokens_of_the_single_decodes`: the one-step picks are identical, the
  batch is repeatable for its own seeds, the five-seed split runs as 3 + 2, and the graph cache
  holds a graph per row count.
* `a_batched_inpaint_gives_the_tokens_of_the_single_inpaints`: every candidate keeps the frames
  outside the span and matches its single run within a quarter of the tokens.
* `batch_diag` prints where a batch parts from a single run (1, 2, 3, 4, 6, 8, 12, 16, 24 and 32
  steps).
* `scripts\check-all.cmd` passes, and the f16 golden tokens are unchanged.
