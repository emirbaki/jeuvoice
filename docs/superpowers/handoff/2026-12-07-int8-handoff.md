# The int8 block weights of the voice backbone

Date: 2026-12-07. Branch `int8`, worktree `C:\Users\emir-\orca\workspaces\jeuvoice\bench`, from
`emirbaki/bench` (which is `main` at `12cd342` plus the bench tool).

This handoff records the weight-only int8 path of the OmniVoice backbone (W8A16): the four linear
matrices of the 28 Qwen3 blocks hold int8 codes with one f16 scale per output channel. The
activations stay f16. This is the first half of the memory work: the card is 4 GB, and the goal is
that Whisper and the voice fit on it together.

## 1. What is new

| Where | What |
|---|---|
| `crates/jeuvoice-gpu/src/kernels/mod.rs` | `gemm_w8a16_f16` and `gemm_w8a16_f32`: int8 weights, f16 activations, tensor cores |
| `crates/jeuvoice-gpu/src/ops/gemm_int8.rs` | `quantize_rows` (the host rule) and `gemm_w8a16` (shape checks and launch) |
| `crates/jeuvoice-gpu/src/tensor.rs` | `DType::I8` and `Element for i8` |
| `crates/jeuvoice-omnivoice/src/weights.rs` | `WeightFormat`, quantization after the LoRA merge, the `#int8` cache entries, `get_int8` |
| `crates/jeuvoice-omnivoice/src/forward.rs` | the four block GEMMs take the int8 path when the model holds it |
| `crates/jeuvoice-omnivoice/src/service.rs` | `load_cached_with(..., WeightFormat)`, `weight_bytes()`, `weight_format()` |
| `crates/jeuvoice-omnivoice/examples/bench.rs` | `--weights f16\|int8`, `weight_bytes` in the meta row |
| `crates/jeuvoice-app/src/services/local_engine.rs` | `JEUVOICE_WEIGHTS=int8` dev switch; the default stays f16 |
| `crates/jeuvoice-gpu/tests/gemm_int8.rs` | four kernel tests against f16 and f64 references |
| `crates/jeuvoice-omnivoice/tests/int8_gpu.rs` | the whole-model logits of int8 against f16 |

## 2. How it works

**Quantization.** After the LoRA merge, each of the 112 matrices (28 blocks x qkv, o, gate_up,
down) is quantized row by row, a row being one output channel:
`scale = max|w| / 127`, `q = round(w / scale)` clamped to `-127..=127`. The scale is stored as f16
and the codes are rounded against that stored scale, so `q * scale` is the weight the GEMM reads.
Symmetric, per row, no zero point.

**Kernel.** cuBLAS has no mixed int8-weight / f16-activation GEMM (its int8 path takes int8 on
both sides and gives int32), so the kernel is ours. It is `gemm_tc2_f16` with two changes: the
weight tile is built from int8 codes, and the per-channel scale goes on the f32 accumulator in the
epilogue. The codes are whole numbers below 128, which f16 holds exactly, so the tensor cores take
them unchanged and the scale is the only correction: the quantization error is the rounding done at
load time, not the GEMM. The weight tile keeps its `[n, k]` order in shared memory, so a 16-byte
row is one load and `ldmatrix` does the transpose.

**Cache.** The prepared weights go to the same cache file as before, with `int8` part of the key
and two entries per quantized matrix (`<name>#int8` and `<name>#scale`). A second load reads the
codes instead of quantizing again. The f16 key is unchanged, so an install keeps its f16 cache.

## 3. Memory and speed

Measured on the 4 GB RTX 3050 Ti, the Sami preset with the tr3+burst1 adapter, 141 takes (47
sentences x 3 seeds):

| | f16 | int8 |
|---|---|---|
| backbone weights in the arena | 1168 MB | 749 MB |
| real-time factor, mean | 0.657 | 1.042 |
| real-time factor, p90 | 1.597 | 2.653 |
| token stage per take | 1.64 s | 2.72 s |
| time per decode step | 50.2 ms | 84.5 ms |
| peak video memory above idle | 2393 MiB | 2273 MiB |
| cold load | 22.7 s (cache miss) | 2.3 s (cache hit) |
| warm load | 5.1 s | 1.2 s |

The weights drop by 419 MB (36%) and the render is 1.6 times slower: the int8 GEMM runs at 8.1
TF/s on the encoder shape where cuBLAS f16 reaches 13-15 TF/s. One sequence of this model is
bandwidth bound in principle, but the card has enough bandwidth that the extra dequantize work in
the tile copy costs more than the halved weight traffic saves. The peak of the whole run hardly
moves, because the CUDA graphs and the activations, not the weights, set the peak.

The cold load is faster because quantizing 112 matrices on the host costs less than merging and
converting 1.2 GB of weights, and the cache file is 785 MB instead of 1225 MB.

## 4. Quality

The scorer compared int8 with the f16 baseline over the same 141 takes:

| metric | baseline | int8 | delta | noise (±) | verdict |
|---|---|---|---|---|---|
| CER | 0.076 | 0.071 | -0.005 | 0.034 | same within noise |
| WER | 0.180 | 0.166 | -0.014 | 0.060 | same within noise |
| stretch share | 63.8% | 65.4% | +1.6 pp | 2.5 pp | same within noise |
| burst probability | - | - | +0.014 | 0.040 | same within noise |
| speaker similarity | 0.938 | 0.940 | +0.002 | 0.009 | same within noise |
| duration | - | - | +0.00 s | 0.02 s | same within noise |
| real-time factor | 0.657 | 1.042 | +0.385 | 0.007 | worse |
| token stage | 1.64 s | 2.72 s | +1.078 s | 0.008 | worse |

The burst rate is 46.8% for f16 and 41.8% for int8; the paired burst probability moves +0.014,
inside its noise. The "damara" word stays at 0.116 s per syllable (f16: 0.118).

The whole-model test `int8_gpu` explains why the quality holds: over the 28 masked frames of one
fixed input, the int8 logits differ from f16 by 0.77 at most and 0.042 on average, on a peak of
133, and the top-1 token is the same on 223 of 224 (frame, codebook) pairs, 99.6%.

So the int8 weights are a memory win with no quality signal in this bench. The price is speed:
1.6 times slower, which is outside the noise and is the honest cost of the kernel.

## 5. Whisper and the voice together

`scripts/bench_coretire.py` holds Whisper large-v3-turbo on the card and runs a render of the
"long01" paragraph in a child process, so both models are resident for the whole render:

| | int8 voice | f16 voice |
|---|---|---|
| card after Whisper loads | 1814 MiB used, 2282 MiB free | same |
| peak of the whole card | 3559 MiB, 537 MiB free | render refused |
| render | 15.8 s of audio, round trip transcribed | `the graphics card needs 237 MB ... only 149 MB is free` |

With the int8 voice the two fit: 537 MiB stay free at the peak, and Whisper transcribes the take
the voice wrote. With f16 the load fails while Whisper holds the card, because the clone prompt,
the model and Whisper cannot share the 4 GB.

What the card owner would need to change to keep both loaded (not done in this task):
`CardOwner` holds one `Family` at a time and unloads the others on `acquire`. It would need to
hold a set, and to let `Voice` and `Whisper` in together when the free video memory covers both
(about 1.3 GB for the int8 voice and 1.8 GB for Whisper, so a fit check of roughly 3.2 GB). The
clone encoder must still run alone: with both models loaded it would need more than the card has,
so the existing rule that the encoder unloads the voice first stays.

## 6. What is left

* The user's ear: `outputs\bench\ab_int8\` holds 20 pairs of int8 against the baseline.
* The default stays f16. `JEUVOICE_WEIGHTS=int8` is a dev switch; it is not in the UI.
* `--batch-candidates` is still a stub.
* The f16 path is unchanged: no test of the golden tokens moved.
