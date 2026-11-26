# Result: the HuBERT encoder fix of Phase 4

Date: 2026-11-26. This report answers `2026-11-26-rust-cuda-phase4-hubert-fix-handoff.md`. Branch `rust-cuda-phase4`, tree clean, not pushed and not merged.

## The four defects and their state

1. **Post-norm order.** Fixed. The attention now runs on the residual stream, and a LayerNorm follows each residual add. This was the main cause.
2. **Position-conv bias.** Fixed. `posconv_depthwise_f16` takes a bias and adds it before the GELU.
3. **GELU form.** Fixed. Both kernels call the exact erf `gelu`, and the CPU references use `libm::erf`.
4. **Fixture layout.** Fixed. `numpy_of` uses `np.ascontiguousarray`, and the position-conv test is time-major.

## Measured errors

Maximum absolute difference against the fp32 fixture. The peak is in brackets.

| Key | Before | After | Engine fp16 |
|---|---|---|---|
| `hubert_initial_norm` | 0.0029 | 0.0029 (4.03) | 0.0031 |
| `hubert_pos_conv` | 0.4105 | 0.0040 (11.40) | 0.0081 |
| `hubert_l0_attention` | 1.4875 | 0.0008 (1.11) | — |
| `hubert_l0_inter` | large | 0.0086 (10.46) | — |
| `hubert_l0_out` | large | 0.0099 (13.40) | — |
| `hubert_layer_00` | above 3000 | 0.0052 (4.53) | 0.0048 |
| `hubert_layer_11` | above 3000 | 0.0736 (9.33) | 0.0900 |

The engine fp16 column comes from the tokenizer's own HuBERT encoder run in fp16 on `hubert_input` on the GPU. Our F16 path is at or below it at every stage. Layer 11 is 0.79% of the peak against the engine's 0.96%.

## Recommendation

Do not convert HuBERT to F32. The F16 path with F32 accumulation is honest: it matches the engine's own fp16 error. Keep the test bound at 2% of the peak, about twice the engine fp16 level at layer 11.

## Tests

All suites pass: plain, GPU kernels, OmniVoice with `cuda-kernels`, and Whisper with `cuda-kernels`. The position-conv test asserts at 0.1% of the peak. The HuBERT test checks the stages in order and names the first wrong stage.

## Remaining

- The position convolution takes 12.0 ms at the encoder shape, 2% of the tensor limit. It is a scalar kernel and reads 48 × 128 terms per output with no shared-memory reuse. A later speed item.
- Tasks 5 to 8: semantic and acoustic feature stages, `fc`, the RVQ encode, the end-to-end call, and the review with lessons.
- The two new HuBERT kernels still need their Turkish lessons. Their text must say HuBERT uses the exact erf GELU and why the tanh form was wrong here.

The commits: `a20cb12` fixture layout, `585863d` exact GELU, `b82f1fb` position bias, `0eb76fb` post-norm order and the tap test.
