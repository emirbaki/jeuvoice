# W8A8 V1 as the app default

Date: 2026-12-07
Branch: `w8a8-default`, from `main` (5ed082e). Worktree
`C:\Users\emir-\orca\workspaces\jeuvoice\bench`. No merge, no push.

The user listened to `outputs/bench/ab_w8a8_v1` (V1, alpha 0.75, all 112 block matrices W8A8):
V1 won 1, f16 won 1, same 18. V1 is approved, so this branch brings the W8A8 work onto the current
`main` and makes it the app default.

**Result in one line:** the app runs the 8-bit engine by default (Settings: "Faster engine
(8-bit)"), alpha is 0.75 with its own cache key, a failed W8A8 load falls back to f16 with one log
line, the peak of a render drops from 1689 to 1171 MiB above idle, and num03 keeps its "davullar"
about 9% longer in W8A8.

## 1. What came over from `w8a8`

The branch is a port, not a merge: `main` had moved (the weight cache became `weights_cache.rs`, the
forward pass gained taps, the service was refactored), so the five W8A8 commits were re-applied on
the new shape.

| piece | source | note |
|---|---|---|
| `quantize_rows_i8`, `dequant_i32_f16/f32` | `5852135` | the three W8A8 kernels |
| `ops::w8a8` (`quantize_act`, `dequant_i32`, `gemm_w8a8`) | `5852135` | the chain |
| `ops::gemm_int8` (`quantize_rows`, `Q_MAX`) | `91c131b` | the weight quantizer only |
| `Blas::gemm_i8_i32` | `5852135` | cuBLAS `CUDA_R_8I`/`CUDA_R_32I`/`COMPUTE_32I` |
| `DType::I8`, `CacheDtype::I8` | `5852135`, `338d055` | tensor and cache element types |
| `WeightFormat`, `KeepF16`, `SmoothStats`, `smooth_scales`, the fold | `9b06df7`, `dad28f8` | the model side |
| `forward::gemm/accumulate` routing, the calibration taps | `9b06df7` | f16 and W8A8 in one path |
| `Voice::load_cached_with`, `forward_taps`, `forward_logits`, `read_f16`, `weight_bytes` | `9b06df7` | service |
| `tests/w8a8.rs`, `tests/w8a8_gpu.rs` | `5852135`, `9b06df7` | kernel chain and whole-model logits |

Not brought: the W8A16 format (`gemm_w8a16`, `WeightFormat::Int8`) because the app ships only f16
and W8A8; the tuning tools (`bench sensitivity`, `bench tokens`) and the bench runner; the tuning
seed reader (a tuning load that read the f16 cache as its source); and the three handoffs.

## 2. The exponent and the cache key

`pub const SMOOTH_ALPHA: f32 = 0.75;` in `weights.rs` is the shipped exponent. The calibration file
holds only the per-channel `max|X|`; the fold computes `s = max|X|^a / max|W|^(1-a)` at load, so a
new exponent needs no new calibration.

`weights_key_with(model_dir, adapter, strength, format, alpha)` is the key of one prepared set: the
format tag, the `JEUVOICE_SMOOTH` mode, and `-a0.75` for W8A8. An old alpha 0.5 cache, or the f16
cache, is never read as the new one. The SmoothStats path stays the plain f16 key, so the existing
`smooth-<key>.json` still matches.

## 3. The app

* `settings.fast_engine: bool`, `#[serde(default)]` true, saved with the other settings.
* Settings tab, inside the engine block: a switch `key("fast-engine")`, "Faster engine (8-bit)" /
  "Hızlı motor (8-bit)", on by default. The next engine load reads it; the Restart engine button
  applies it.
* `JEUVOICE_WEIGHTS=f16|w8a8` is the dev override and wins over the switch. An unknown value is
  ignored.
* The fallback in `RustVoice::load`: when the W8A8 load fails for any reason (no int8 kernel, a
  cuBLAS error, a bad cache, a missing calibration), one `log::warn!` line says why and the f16
  engine loads. The app does not stop.
* A reload now drops the old voice arena before it builds the new one. Two arenas of 749 MB do not
  fit on the 4 GB card, and the old code built the second before dropping the first.

## 4. num03: "davullar"

5 seeds (1, 101, 2001, 7, 42) per format, one take each, the app's settings (32 steps, t_shift 0.1,
guidance 2.5, the Sami prompt), rendered with `examples/engine_probe.rs`. Whisper large-v3-turbo,
word timestamps, the bench's stretch limit 0.113 s per syllable (da-vul-lar, 3 syllables).

| format | audio | CER | davullar, s/syllable | over the limit |
|---|---|---|---|---|
| f16 | 3.39 s | 0.186 | 0.151 (0.147-0.153) | 4/5 (one take was heard as "davlar") |
| W8A8 | 3.40 s | 0.238 | 0.164 (0.147-0.193) | 5/5 |

So the word is slow in both formats, and W8A8 draws it out about 9% more (the worst take 0.193
against 0.153). The overall duration is the same to 10 ms. The CER difference is mostly the date
phrase ("29 Ekim 1923'te"), which both formats mangle and Whisper writes differently ("22 Ekim
Düşüm Düşüm'de" against "Dinimize iki minlükte"); no other word failed. Files:
`outputs/bench/w8a8_default/num03/` (10 wavs) and `num03_score.json`.

## 5. The video memory question

The old table (f16 2393, W8A16 2273, W8A8 2414 MiB) came from the bench loader, not from the
engine: that loader built the clone prompt *inside* the timed section and made two loads (cold, then
a host reload), and the WDDM driver keeps a freed allocation reserved, so the whole-card peak
carried a second arena. The new `examples/engine_probe.rs` measures the app path: idle, after the
prompt, after the load, and the peak of the takes.

| | f16 | W8A8 |
|---|---|---|
| weights in the arena | 1168 MB | 749 MB |
| activations in the arena | 214 MB | 214 MB |
| card after the load, above idle | +1532 MiB | +1112 MiB |
| card after the prompt (encoder released) | +0 | +0 |
| **peak of the takes, above idle** | **+1689 MiB** | **+1171 MiB** |

The gain is real and complete: 420 MiB after the load, 518 MiB at the peak (the extra 98 is the
audio decoder, which loads on the first take). Nothing wastes it: the f16 weights are not on the
card in W8A8 mode (the plan allocates only int8 codes and f16 scales), the activation arena is the
same 214 MB in both (the W8A8 scratch adds 6 MB of int8 input and 50 MB of i32 accumulator inside
that), and there is no f16 copy on the device.

**Whisper, for the card question.** The CudaWhisper test (`cuda_transcribe`, whole-card sampler,
same idle 133 MiB) peaks at **+1772 MiB**. So:

* W8A8 OmniVoice 1171 + Whisper 1772 = 2943 MiB of the 4096 MiB card, before the two CUDA contexts
  and the desktop. Tight but plausible.
* f16 OmniVoice 1689 + Whisper 1772 = 3461 MiB, which leaves almost nothing for the contexts and
  the driver.

The 8-bit engine is what makes the two models fit together in principle. The card owner still
unloads one before the other; that rule is not changed here.

## 6. Gates

* `scripts\check-all.cmd` passes (six stages, the release app build with `cuda-kernels` included).
* The W8A8 logits test runs in the GPU tests:
  `scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test w8a8_gpu -- --ignored --test-threads 1`
  passes in 29 s on the base model. The kernel test `-p jeuvoice-gpu --test w8a8` passes in 53 s.
* The release exe with the CUDA kernels:
  `C:\Users\emir-\orca\workspaces\jeuvoice\bench\target\release\jeuvoice-app.exe` (43.8 MB). It
  contains `quantize_rows_i8`, `gemm_i8_i32`, the `sm_75` target and the PTX header.
* The f16 golden token test (`decode_golden`) is not on `main`; it lives on the `w8a8` branch. Its
  input `merhaba dünya` does not touch this change (no W8A8 code runs on the f16 path), and the
  text vector and weights tests of `main` pass in check-all.

## 7. Files

| file | change |
|---|---|
| `crates/jeuvoice-gpu/src/kernels/mod.rs` | the three W8A8 kernels |
| `crates/jeuvoice-gpu/src/ops/w8a8.rs`, `gemm_int8.rs`, `mod.rs` | the chain and the quantizer |
| `crates/jeuvoice-gpu/src/blas.rs` | `gemm_i8_i32` and the int8 cublas constants |
| `crates/jeuvoice-gpu/src/tensor.rs` | `DType::I8` |
| `crates/jeuvoice-gpu/src/ops/layernorm.rs`, `rmsnorm.rs` | the I8 arms |
| `crates/jeuvoice-gpu/tests/w8a8.rs` | the kernel chain test |
| `crates/jeuvoice-omnivoice/src/weights.rs` | the format, the keep list, the SmoothQuant fold, alpha 0.75, the key, the int8 plan and cache entries |
| `crates/jeuvoice-omnivoice/src/weights_cache.rs` | `CacheDtype::I8` |
| `crates/jeuvoice-omnivoice/src/forward.rs` | the GEMM routing and the calibration taps |
| `crates/jeuvoice-omnivoice/src/service.rs` | `load_cached_with`, `forward_taps`, `forward_logits`, the accessors |
| `crates/jeuvoice-omnivoice/tests/w8a8_gpu.rs` | the whole-model logits test |
| `crates/jeuvoice-omnivoice/examples/engine_probe.rs` | the render and memory probe |
| `crates/jeuvoice-app/src/settings.rs`, `settings_tab.rs`, `state.rs`, `main.rs`, `services/local_engine.rs` | the switch, the default, the fallback, the one-arena reload |

Outside the repo: `D:\MLProjelerim\tts_lab\outputs\bench\w8a8_default\` (num03 takes, the score
JSON, the text).

## 8. Open items

* **The calibration file must ship.** The 8-bit engine needs `smooth-<f16 key>.json` next to the
  weight cache. It exists on this machine from the earlier `bench calibrate`, and the app falls
  back to f16 without it, so a fresh install runs f16 until someone makes the file. The next
  decision is how to make it: ship it in the installer (the key uses the model path and the file
  mtimes, so it must be generated on the target machine) or run a calibration once at first start.
* The Settings switch applies on Restart engine, as the task asked. A user who toggles it sees no
  effect until then.
* The 9% longer "davullar" in W8A8 is the V1 trade the ear accepted; it is recorded, not fixed.
* The other losing pairs of the first blind set still have no metric that sees them.

## 10. A fresh install (2026-12-08)

The 8-bit engine used to need a calibration file that only a developer's machine had. It now
works on a fresh install.

### The key by content

`weights::smooth_key` keys the calibration by the model content, not by the path or an mtime:

* the base model revision: an HF snapshot folder is named by its commit;
* the adapter revision: its `.jeuvoice-revision` marker;
* the strength and `CALIBRATION_VERSION`, the version of the sentence list and the text path.

A folder with neither revision falls back to a hash of the weight file, so the same bytes in
another folder give the same key. A moved data folder keeps its calibration; a new model, adapter,
strength or sentence list makes a new one. Tests:
`the_smooth_key_ignores_the_path_and_the_mtime` and
`a_folder_without_a_revision_hashes_its_weight_file`.

### The calibration on the machine

`Voice::ensure_smooth_stats` looks for `smooth-<content key>.json` and, when it is missing, runs the
calibration once: the f16 model loads, the 30 pref sentences run through the app text path with taps
on the four block linears, the per-channel maximum is written, and the f16 weights are dropped
before the 8-bit ones load. The sentence list is `CALIBRATION_SENTENCES` in `service.rs`, the same
30 sentences the bench calibration used.

Measured on this card (RTX 3050 Ti, 4 GB):

| step | time |
|---|---|
| the calibration passes, f16 cache present | **9.5 s** (112 channels) |
| the 8-bit load after it (cache present) | 1.6 s |
| the whole first start, no f16 and no W8A8 cache | about 65 s, of which the two cache builds are most |

So the calibration is under the task's 60 s line, and **no shipped file is needed**: item 2 is the
answer. If the calibration ever grows past that, the same content key lets the adapter download
carry the file and the app use it unchanged.

The app shows it: the load job of the local engine and the render's prepare both print
"Preparing the faster engine…" / "Hızlı motor hazırlanıyor…" when the next load will calibrate. A
failed calibration still falls back to f16 with one log line.

### The fresh-install test

Deleted the calibration files and the adapter's 8-bit cache (the f16 cache kept), started the probe
with `--weights w8a8`: it calibrated in 9.5 s, wrote `smooth-2eccbf3f6ddc0d5b.json`, loaded the
8-bit weights (749 MB) and rendered. The whole-model test then calibrated the base model too
(`smooth-f5c0a0f1339b1ff1.json`) and gave the same result as before: **top-1 228/232 = 98.3%**,
max difference 2.68, mean 0.156 on a peak of 135.5 (the alpha is 0.75 and the fresh stats were
made without a prompt, which moves the size of the error and not the picked token).

### Files

| file | change |
|---|---|
| `crates/jeuvoice-omnivoice/src/weights.rs` | `smooth_key`, `model_revision`, `hash_file`, `SmoothStats::path`, the two key tests |
| `crates/jeuvoice-omnivoice/src/service.rs` | `CALIBRATION_SENTENCES`, `Voice::ensure_smooth_stats`, `Voice::calibrate`, the W8A8 load prepares the stats |
| `crates/jeuvoice-omnivoice/tests/w8a8_gpu.rs` | ensures the stats first, so it covers the fresh path |
| `crates/jeuvoice-omnivoice/examples/engine_probe.rs` | a small stderr logger, so the calibration time shows |
| `crates/jeuvoice-app/src/services/local_engine.rs` | `will_calibrate`, the "Preparing the faster engine…" load message |
| `crates/jeuvoice-app/src/voice/pipeline.rs` | the same line in the render's prepare progress |

`scripts\check-all.cmd` passes and the release exe is rebuilt:
`C:\Users\emir-\orca\workspaces\jeuvoice\bench\target\release\jeuvoice-app.exe`
(43.9 MB, 2026-12-08 00:15, `quantize_rows_i8`, `gemm_i8_i32` and `sm_75` inside).

## 11. Whisper and the voice share the card (2026-12-08)

The user saw the voice model reload 10 times in five minutes: every check unloaded it for Whisper,
then the next generate unloaded Whisper for it. The 8-bit voice and Whisper fit together now, so
the two stay loaded.

### The rule

`CardOwner` keeps a set of holders. A load leaves another family alone when

* the pair is Voice + Whisper (the encoder always needs the card alone),
* both families report a measured peak (the 8-bit voice 1171 MiB, Whisper 1772 MiB; the f16 voice
  reports none, so it keeps the old swap as the user asked),
* the free video memory of the whole card (`nvidia-smi`) covers the new peak plus 300 MiB of
  margin.

Anything else unloads the other family and waits, as before. `JEUVOICE_CARD_SHARE=0` restores the
old swap for a measurement. If a load still fails with an out-of-memory error while both are
loaded, the loader unloads the other family and tries once more, with one log line.

### The measurement

One test, `the_check_flow_time` in `main.rs` (ignored), on the same project and preset: load the
voice, render a 3-take paragraph, transcribe the three takes with Whisper, then Try 3 more. The
prompt is a file, as it is after the user checks the clip.

| phase | before, swap | after, share |
|---|---|---|
| voice load | 6.67 s | 7.56 s |
| render 3 takes | 5.48 s | 5.43 s |
| check 3 takes (Whisper load) | 26.84 s | 24.25 s |
| **generate to checked** | **38.99 s** | **37.24 s** |
| voice load, Try 3 more | 7.83 s | **0.05 s** |
| render 3 more | 4.03 s | 4.09 s |
| check 3 more | 21.17 s | **1.58 s** |
| **Try 3 more total** | **33.03 s** | **5.72 s** |

The first batch is the same in both: its Whisper load is the first model load on the machine
(about 20-25 s here). Every later generate and check pays neither reload after the change, so Try 3
more falls from 33.0 to 5.7 s. The holders at the end are `[Voice, Whisper]`.

A preset without the prompt file re-encodes the reference clip on every render (the voice unloads,
the encoder runs, the voice loads again); that is a separate cost and the app avoids it once the
clip is checked.

### Log fixes

* The log line time is the local wall clock now (`GetLocalTime`, with a UTC fallback for a build
  without Windows). The 20:45-for-23:45 lines were UTC.
* The "voice model loads" line names the format and the fallback:
  `the voice model loads in 1.6 s (w8a8 weights)` or
  `(f16 weights, fell back from 8-bit: ...)`.

### Also fixed

The app's test build with `cuda-kernels` did not compile on `main`: the autofix tests used
`JobEnd`, `wait_job`, `write_wav_16`, `TakePart` and `Duration` without imports. The check-flow
test needed that build, so the imports are there now, gated on the feature.

### Files

| file | change |
|---|---|
| `crates/jeuvoice-app/src/services/card.rs` | the holder set, `shares`, the peaks, `evict`, the free-memory read, `is_out_of_memory`, the tests |
| `crates/jeuvoice-app/src/services/local_engine.rs` | the voice peak (W8A8 only), the reuse check, the out-of-memory retry, the load line |
| `crates/jeuvoice-app/src/services/speech.rs` | the Whisper peak, the out-of-memory retry |
| `crates/jeuvoice-app/src/logging.rs` | the local time |
| `crates/jeuvoice-app/src/main.rs` | the check-flow test |
| `crates/jeuvoice-app/src/voice/autofix.rs` | the missing test imports |

`scripts\check-all.cmd` passes. The release exe is rebuilt and copied for the user:
`D:\MLProjelerim\jeuvoice-test-w8a8\jeuvoice-app.exe` (43.9 MB, 2026-12-08 01:05, the CUDA
kernels inside).
