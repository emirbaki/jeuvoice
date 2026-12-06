# The bench tool, and the two cheap variants

Date: 2026-12-07. Branch `emirbaki/bench`, worktree
`C:\Users\emir-\orca\workspaces\jeuvoice\bench`, from `main` at `12cd342`.

This handoff records a measurement tool for the OmniVoice voice engine. The tool renders a fixed
sentence set, measures the speed of every stage and the quality of every take, and makes a blind
A/B listening set. Later speed work (int8 weights, CFG on part of the steps, fewer steps, batched
candidates) uses it to compare with the engine of today.

## 1. What is new

| Where | What |
|---|---|
| `crates/jeuvoice-omnivoice/examples/bench.rs` | the runner: `render`, `inpaint` and `golden` |
| `crates/jeuvoice-omnivoice/src/decode.rs` | `Params::cfg_steps`, `StepTime`/`StepTimes`, `decode_inpaint_timed` |
| `crates/jeuvoice-omnivoice/src/service.rs` | `render_tokens_timed`, `render_inpaint_timed`, `TokenStages` |
| `crates/jeuvoice-omnivoice/tests/decode_golden.rs` | the default decode path gives the tokens of 2026-12-06 |
| `crates/jeuvoice-omnivoice/tests/data/decode_golden.json` | the fixture of that test |
| `D:\MLProjelerim\tts_lab\scripts\bench_score.py` | the scorer: CER, WER, burst, stretch, speaker, speed, report |
| `D:\MLProjelerim\tts_lab\scripts\bench_ab.py` | the blind A/B set and its sign test |
| `D:\MLProjelerim\tts_lab\scripts\bench_words.py` | the Whisper word times of one take, for the inpaint bench |
| `D:\MLProjelerim\tts_lab\data\bench\sentences.jsonl` | the 47 item sentence set |
| `D:\MLProjelerim\tts_lab\docs\bench_aracı.md` | the Turkish guide for the user |

## 2. The runner

The runner loads the model the way the app does:

* the base model from the Hugging Face cache,
* the `emirbakid__jeuvoice-omnivoice-tr3-burst1` adapter from the app data folder, at the
  `adapter_scale` of the preset (1.0),
* the Sami preset: `ref.wav` encoded by the Rust clone encoder, `guidance` 2.5, `num_step` 32,
* `tr_rate` 7.55 from the adapter's `render_defaults.json`,
* the merged-weight disk cache and the host copy, so the second load is a host-to-device copy.

Every item goes through `plan_parts_pron`, so the text the model reads is the app's text: the
numbers become words, the Turkish lowercase applies, and the English terms of an item get their
quotes. The runner writes that text as `text_norm`, and the scorer measures CER against it.

Knobs, all at today's value by default:

| Flag | Effect |
|---|---|
| `--num-step N` | the decode steps |
| `--t-shift X` | the time curve |
| `--guidance G` | the classifier-free guidance scale |
| `--cfg-steps a..b` | the guidance on steps `a..b` only; outside the range a step runs the conditioned row alone |
| `--weights f16` | f16 today; `int8` refuses with a clear message (the next task) |
| `--batch-candidates N` | a stub; a value over 1 refuses (the next task) |
| `--seeds 1,101,2001` | the seeds of every item |

A control step (one step per item) fills the two CUDA graphs of that sequence length before the
timed seeds, so the first seed pays no capture cost. A sampler thread reads
`nvidia-smi --query-gpu=memory.used` every 200 ms and keeps the peak of the whole card above the
idle value, because WDDM does not report per process.

`timings.jsonl` starts with a `meta` row (cold and warm load, knobs, idle VRAM) and then one row
per take: preparation, the step loop, the conditioned and unconditioned passes, the audio decoder,
the total, the real-time factor, the peak VRAM, the frame count and the WAV path. It ends with an
`end` row.

The inpaint mode is the Redo word path: `pick_span` and `context_window` of `inpaint.rs` choose
the frames of the word and the 3.5 s context window, and `render_inpaint_timed` renders the word
again a few times. It needs the take's WAV and token file and the Whisper word times
(`scripts/bench_words.py` writes those).

## 3. The decode change

`Params` has one new field, `cfg_steps: Option<(usize, usize)>`. `None` is today: the guidance on
every step. `Some((a, b))` runs the two rows on steps `a..b` and the conditioned row alone on the
other steps. On such a step the guidance scale is 0, and `(1 + 0)·c - 0·u` is `c`, so the
conditioned logits stand in for both rows: the unconditioned forward pass is not launched at all.
That halves the cost of the step.

`decode_inpaint_timed` fills a `StepTimes` with the time of every pass. It synchronises after each
pass, which is honest for the split and costs a little; the app's path (`decode`,
`decode_inpaint`) does not synchronise and is unchanged.

The default path is byte-identical in tokens to `main`. Two tests prove it:

* `the_default_decode_gives_the_2026_12_06_tokens` compares the tokens of a fixed seed with
  `tests/data/decode_golden.json`, which `bench golden` wrote on `main` before this change.
* `a_conditioned_only_step_gives_the_tokens_of_guidance_zero` proves that a step without the
  unconditioned pass gives exactly the tokens of a guidance-0 step.

Both are `#[ignore]` tests: they need the GPU and the base model.

## 4. The sentence set

47 items in `tts_lab/data/bench/sentences.jsonl`. Each line has `id`, `kind`, `text`, `source`
and, for the English titles, the app's `terms`:

| Kind | Count | Where it comes from |
|---|---|---|
| `pref` | 30 | the 30 sentences of `data/scripts/pref_test.txt`, the burst A/B set |
| `damara` | 1 | part 6 of `data/scripts/zombi_tr2_render.txt`, the "damara" paragraph |
| `foreign` | 4 | written for this set: Spielberg/Indiana Jones, Nolan/Oppenheimer, a quoted "The Last of Us", "The Walking Dead" as an English term |
| `number` | 3 | written for this set: a clock time, a number with a thousands dot, a date |
| `long` | 3 | written for this set: about 20 s each |
| `short` | 6 | written for this set: one or two words |

Every item is one model input; the runner refuses an item that splits into more than one part.

## 5. Results

The three runs used the same machine, the same card and the same seeds: baseline (f16, 32 steps,
guidance 2.5 on every step), `--cfg-steps 4..24` and `--num-step 24`. Each run has 141 takes
(47 items × 3 seeds). The card is a 4 GB RTX 3050 Ti laptop GPU.

### Speed

| | baseline | `cfg 4..24` | `24 steps` |
|---|---|---|---|
| real-time factor, mean | 0.657 | 0.659 | 0.547 |
| real-time factor, p90 | 1.597 | 1.612 | 1.314 |
| token stage per take | 1.64 s | 1.52 s | 1.23 s |
| time per decode step, mean | 50.2 ms | 46.1 ms | 50.0 ms |
| conditioned pass per step | 37.1 ms | 37.3 ms | 36.8 ms |
| share of the step time in the unconditioned pass | 26.1% | 19.1% | 26.6% |
| peak VRAM above idle | 2393 MiB | 2275 MiB | 2380 MiB |
| cold load / warm load | 22.7 s / 5.1 s | 14.2 s / 6.6 s | 25.1 s / 9.9 s |

The per-step numbers come from thousands of steps and are stable. The real-time factor of one take
also holds the audio decoder, the arena uploads and the launch overhead, and those hide a small
token-stage gain: `cfg 4..24` saves 7% of the token stage, which is inside the run-to-run drift of
this card. `--num-step 24` removes 25% of the steps and shows up at once.

### Quality

| | baseline | `cfg 4..24` | `24 steps` |
|---|---|---|---|
| CER | 0.076 | 0.054 | 0.104 |
| CER, items without digits | 0.057 | 0.032 | 0.087 |
| WER | 0.180 | 0.136 | 0.182 |
| burst rate (v1 detector or band-0 rule) | 46.8% | 27.7% | 49.6% |
| burst rate, v1 detector alone | 29.1% | 18.4% | 35.5% |
| band-0 max, median | -10.78 dB | -11.63 dB | -10.75 dB |
| stretch share (3+ syllable words over 0.113 s) | 63.8% | 64.8% | 64.6% |
| "damara", s per syllable | 0.118 (2/3 takes over) | 0.127 (3/3) | 0.113 (2/3) |
| speaker similarity | 0.938 | 0.940 | 0.934 |
| speaker similarity, takes over 1.5 s | 0.968 | 0.967 | 0.966 |

The verdict of the scorer uses the item-level delta and the seed spread as the noise:

| metric | `cfg 4..24` | `24 steps` |
|---|---|---|
| CER | same within noise (-0.022 ± 0.026) | same within noise (+0.028 ± 0.082) |
| WER | same within noise (-0.044 ± 0.044) | same within noise (+0.002 ± 0.066) |
| stretch share | same within noise (+1.0 pp ± 2.2 pp) | same within noise (+0.8 pp ± 2.3 pp) |
| burst probability | better (-0.078 ± 0.040) | same within noise (+0.034 ± 0.040) |
| speaker similarity | same within noise (+0.002 ± 0.008) | same within noise (-0.004 ± 0.008) |
| real-time factor | same within noise (+0.002 ± 0.010) | better (-0.109 ± 0.009) |
| token stage per take | better (-0.126 s ± 0.010) | better (-0.413 s ± 0.008) |

Three things to read with care:

1. `cfg 4..24` moves the burst rate from 46.8% to 27.7%. The shift is spread over about twenty
   items and a few items got worse, so it is not one outlier. It is also one run per variant; the
   seed spread cannot see a slow drift of the card or of the scoring run. Treat it as a lead, not
   as a proven gain. The user's ear decides.
2. `24 steps` raises the CER from 0.076 to 0.104. The seed spread of the CER is wide on a few
   items, so the scorer does not call it a difference. The token stage and the real-time factor
   both fall by a quarter, and that is outside the noise.
3. The stretch share sits near 64% for all three. The cut of 0.113 s per syllable comes from the
   "damara" word, and the model aims at 0.132 s per syllable, so most long words pass the cut at
   any setting. The value compares variants; it is not an error rate.

### The A/B set

`D:\MLProjelerim\tts_lab\outputs\bench\ab_cfg4_24\` holds 20 pairs of `--cfg-steps 4..24` against
the baseline: 4 short, 3 long, 4 foreign, 1 "damara", 3 number and 5 everyday sentences, with a
balanced A/B order (10 pairs of each). `labels_template.tsv` takes the choices, `key.json` has the
answer, and `bench_ab.py --score` counts wins, losses, same and the sign test.

### The word inpaint path

`bench inpaint` ran once on the baseline take of the "damara" item: the words "damara" (index 10)
and "ölür" (index 13), three candidates each with seeds 101, 102 and 103. The take is 166 frames;
the span of "çenesiyle damara tutunur" is frames 87..121 with 31 new frames, and the span of
"ve ölür. Mantar" is frames 118..143 with 18 new frames. A candidate renders the whole 6.6-6.7 s
part again in 2.0-3.2 s, real-time factor 0.31-0.47, peak video memory +1519 to +1737 MiB above
idle. The output is in `outputs\bench\inpaint_baseline\` with `timings_inpaint.jsonl`.

The first candidate of the first word is slower (3.17 s) because it pays the graph capture of that
shape; the tool does not warm up per word as it does per item.

## 6. What the numbers do not say

* Three seeds per item give the noise estimate. A difference under twice that noise is not called
  a difference.
* The burst rate uses the v1 detector (`burst_detector_v1.joblib`, threshold 0.824) and the band-0
  rule of `docs/burst_dedektor_v2.md`. The band-0 cut of -9 dB is a heuristic between the burst
  median (-5.3 dB) and the clean median (-14.3 dB); the report also gives each rule alone.
* The stretch score is seconds per syllable from Whisper word times, with the limit 0.113 of the
  earlier "damara" tests. That limit was measured on a three syllable word, so only words of three
  syllables or more take part; a one syllable word ("bir", "ve") runs over it at a normal pace
  because its consonant margins dominate. The "damara" word is reported on its own.
* The speaker similarity is the cosine of the WavLM-base-plus-sv x-vector against the Sami
  reference clip. The model was already on disk.
* Whisper large-v3-turbo with word timestamps costs 5 to 30 s per take on this card, depending on
  its clock, so one scoring pass of 141 takes took 12 to 50 minutes here. The card slows down over a
  long run, so the quietest way to score is one variant at a time.

## 7. What is left

* The int8 weights and the batched candidates: the flags exist and refuse to run.
* The user's ear: the A/B set of `--cfg-steps 4..24` against the baseline is at
  `D:\MLProjelerim\tts_lab\outputs\bench\ab_cfg4_24\`.
