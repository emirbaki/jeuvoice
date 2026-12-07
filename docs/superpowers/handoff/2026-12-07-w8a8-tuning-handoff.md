# W8A8 tuning round and the "insan" probe

Date: 2026-12-07
Branch: `w8a8`, from `int8`. Worktree `C:\Users\emir-\orca\workspaces\jeuvoice\bench`.
No merge, no push.

The user listened to the first W8A8 blind set: W8A8 won 2, f16 won 6, same 12 (sign test p =
0.29). The notes named six pairs where W8A8 lost, and the bench metrics had not seen any of them.
This round tries to keep the W8A8 speed with no audible loss, and then looks at the "inşan" word.

**Result in one line:** no tuning variant reaches the top-1 gate of 99.5%, so there is no second
blind set by the rule of the task. V2, which keeps `down_proj` and the first and last two layers in
f16, is the closest on the frames the model predicts (93.3% against 88.3% for plain W8A8), and it
is still 1.25 times faster than f16. The "inşan" word is a text-path bug: the circumflex table
turned "insan" into "inşân" before the model saw it. The rule is fixed and f16 then says "insan" on
15 of 15 takes.

## 1. Per-projection sensitivity

`bench sensitivity` loads a model per projection with only that projection quantized (a `!` keep
list) and measures the logits against f16 over 5 bench sentences. The full table of 112 rows is
`outputs/bench/w8a8_tune/sensitivity.md`.

* `down_proj` holds 7 of the 10 worst projections and 13 of the top 30.
* The error grows with depth: the last block holds ranks 3, 4 and 5 of 112.
* `o_proj` is the safest, first at rank 16; 11 of the last 15 rows are `o_proj`.
* The top 10% of the error sits in 4 projections: `21:down`, `25:down`, `27:qkv`, `27:down`.

## 2. The variants

The keep list is a new switch: `bench render --keep-f16 <spec>`, and `--alpha` overrides the
SmoothQuant exponent of the calibration file. Both are part of the weight cache key, so a variant
never reads another variant's cache. The app default is still f16 and `--keep-f16` is empty.

The spec is a comma separated list: `qkv`, `o`, `gate_up`, `down` (a projection in every layer),
`layerN` (all four of a layer), `layerN:kind` (one matrix). A list that starts with `!` is a drop
list: `!layer3:down` quantizes only that matrix.

| variant | keep in f16 | weights | RTF | ms per step | VRAM | CER | WER | stretch | burst rate | speaker sim |
|---|---|---|---|---|---|---|---|---|---|---|
| f16 | - | 1168 MB | 0.657 | 50.2 | +2393 MiB | 0.076 | 0.180 | 63.8% | 46.8% | 0.938 |
| W8A8 (alpha 0.5) | none | 749 MB | 0.483 | 37.6 | +2414 MiB | 0.069 | 0.151 | 62.9% | 34.0% | 0.941 |
| V1 (alpha 0.75) | none | 749 MB | 0.484 | 37.8 | +2095 MiB | 0.059 | 0.150 | 65.0% | 39.7% | 0.942 |
| V2 | down + layers 0, 1, 26, 27 | 881 MB | 0.524 | 41.3 | +2342 MiB | 0.072 | 0.165 | 64.3% | 36.2% | 0.938 |
| V3 | the top 10% of the table | 762 MB | 0.487 | 38.1 | +2066 MiB | 0.074 | 0.172 | 64.5% | 40.4% | 0.937 |

141 takes each: 47 sentences, 3 seeds, 32 steps. The scorer calls every quality delta "inside the
seed noise" for all four W8A8 columns; the speed is better for all four. The full report is
`outputs/bench/w8a8_tune/report.md`, with the per-variant reports next to their outputs.

Nothing in the bench metrics separates the variants from f16, and none of them predicted the six
pairs the user heard. The logits agreement is the only measure that moved, and it moves the right
way.

### Top-1 match, two measures

| variant | probe: 1 sentence, every position, 232 pairs | bench: 29 sentences, masked frames, 18944 pairs |
|---|---|---|
| W8A8 | 228/232 = 98.28% | 88.31% |
| V1 | 230/232 = 99.14% | 89.66% |
| V2 | 227/232 = 97.84% | **93.27%** |
| V3 | 228/232 = 98.28% | 89.82% |

The probe column is the metric of the earlier handoffs (it reproduces the 98.3% of the W8A8
handoff exactly). One pair is 0.43 points there, so it cannot see the difference between 99.14 and
99.5. The masked column looks only at the frames the model has to predict, which is where a token
is decided; it is the honest one, and it is 6.7 points short of the gate at its best.

The two columns rank V1 and V2 in opposite orders, so neither certifies a loss-free variant.

**The gate.** Speed passes for all three (0.484, 0.524, 0.487 against 0.571). Top-1 does not pass
for any of them. The task says to report that and stop part 1 without a blind set, so no
`ab_w8a8_v2` exists. The renders are on disk if the user wants to listen anyway:
`outputs/bench/w8a8_tune/V1`, `V2`, `V3` (141 takes each, 3 seeds), and V2 is the one to hear.

A second finding: the token streams of a render differ from f16 in about 89% of the tokens
(11.35% match for plain W8A8, 17.18% for W8A16). Autoregressive sampling turns a small logit
difference into a different sequence, so "the same tokens" is not a metric a quantized model can
reach, and token-level equality is not what the ear judges.

## 3. The "insan" probe

`outputs/bench/insan_probe/report.md` holds the whole result. The short form:

* The text path did **not** pass "insan" through. `trnorm::normalize` rewrote it to `inşân`
  (`in U+015F U+00E2 n`) before the tokenizer, because the circumflex table has the row
  `insa -> inşâ` and the suffix chain accepts a bare `n`: `insan` = `insa` + `n`.
* The fix in `jeuvoice-core/src/pronounce.rs`: a longer word of the Turkish word list wins over a
  shorter table root. `insan` and `tulum` keep their written form; `dükkanda` still folds to
  `dükkânda`; `inşa` and `insa` still fold as whole words. New test
  `a_word_of_the_list_is_not_a_shorter_root_with_a_suffix`.
* f16 with the fix: 0 of 15 takes heard with `ş`, against 12 of 15 before, and the CER of the five
  sentences falls from 0.039 to 0.024 (p23 "İnşa'nın" -> "İnsanın" is the largest gain).
* The respellings (`in san`, `in-san`, `innsan`, `inssan`) were rendered through the dictionary
  path and scored: all give 0 of 15, none beats plain. No respelling is needed.
* The listening set `outputs/bench/insan_probe/` is 10 pairs of fixed text against old text,
  `labels_template.tsv` and a hidden `key.json`.

The bench sentences that carry the word (p01, p04, p05, p14, p23, long03) will sound different in
any later render. The baseline and every W8A8 run in this report were rendered before the fix, so
they stay comparable with each other.

## 4. Code

| file | change |
|---|---|
| `crates/jeuvoice-omnivoice/src/weights.rs` | `KeepF16` spec (`Projection`, `parse`, `keeps`, `names`), the keep list and alpha in the cache key, the plan skips the kept matrices, `read_cache_host` seeds a tuning load from the f16 cache |
| `crates/jeuvoice-omnivoice/src/service.rs` | `Voice::load_tuned`, `Voice::forward_logits`, `Voice::expected_frames` |
| `crates/jeuvoice-omnivoice/examples/bench.rs` | `bench sensitivity` (per-projection table and one variant check), `bench tokens`, `--keep-f16`, `--alpha`, `--pronounce` |
| `crates/jeuvoice-core/src/pronounce.rs` | `longest_word_root`, the circumflex guard, the new test |
| `crates/jeuvoice-omnivoice/tests/w8a8_gpu.rs` | the new signature |

No kernel changed. The app's default weights are still f16. `JEUVOICE_WEIGHTS=w8a8` remains a dev
switch.

## 5. Commands

```
scripts\cargo.cmd oxide build -- -p jeuvoice-omnivoice --features cuda-kernels --release --example bench
target\release\examples\bench.exe sensitivity --sentences data\bench\sentences.jsonl --layers 0..7
target\release\examples\bench.exe sensitivity --sentences data\bench\sentences.jsonl --limit 29 --keep-f16 <spec> [--alpha 0.75] --variant <name>
target\release\examples\bench.exe render --sentences data\bench\sentences.jsonl --variant V2 --out outputs\bench\w8a8_tune\V2 --weights w8a8 --keep-f16 down,layer0,layer1,layer26,layer27
python scripts\bench_score.py --variant w8a8_tune/V2
target\release\examples\bench.exe tokens --sentences data\bench\sentences.jsonl --ids p01,p04,p05,p23,long03
target\release\examples\bench.exe render --sentences data\bench\sentences.jsonl --ids p01,p04,p05,p23,long03 --pronounce "insan=in san"
```

The tuning load reads the f16 cache of the same model as its seed and does not write a cache file,
so a variant costs 10 to 15 s of load instead of 25 s of merge and quantize.

## 6. Open items

* The user's ear, if the user wants to hear V1 or V2 although the gate failed.
* A later decision on whether V2's +132 MB and -7% speed are worth 5 points of logits agreement.
  A f16 `down_proj` in every layer is where most of it comes from.
* The other six losing pairs of the first blind set (en01, en04, num02, num03, short04, long03)
  were not reproduced by a metric yet.
* A new Windows user through the installer, from the earlier list.
