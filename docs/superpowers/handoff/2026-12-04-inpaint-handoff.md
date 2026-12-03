# Handoff: fix one word in place (inpainting)

Date: 2026-12-04. Source of the findings: `D:\MLProjelerim\tts_lab` (OmniVoice tr3 work).
Read `AGENTS.md` first. All its hard rules apply (tests first, `scripts\cargo.cmd`, a branch, English STE docs,
kernels only in `jeuvoice-gpu`).

## 1. What and why

Most bad takes have one bad word: wrong stress, a burst, a stretched vowel, or a sentence end that is cut short.
Today a retake renders the whole paragraph again and splices a region. A new take can fix the word and break
another one.

OmniVoice is a masked audio-token model. A decode starts with all target frames masked and unmasks them over
`num_step` steps. If the decode starts with the known tokens of the take and masks only the frames of the bad word,
the model renders that word again. Every other token of the take stays the same. There is no splice: one decode,
one wave.

The tts_lab prototype proves it:

- Reference implementation (Python): `D:\MLProjelerim\tts_lab\scripts\omni_inpaint.py`.
- Report with all tables: `D:\MLProjelerim\tts_lab\docs\inpaint_prototype.md`.

## 2. Findings (the rules to build in)

| Test | Result |
|---|---|
| Identity | In all 28 runs every token outside the span was identical to the input. For a same-length span the wave is bit-identical beyond 0.5 s around the span (the decoder is not local). |
| Stretched "damara", same length (12 to 12 frames) | Not fixed. The span fixes the length, and the model fills it the same way. |
| Stretched "damara", shorter span (13 to 10 frames) | Fixed: 3 of 4 seeds in the good range. **The user confirmed it by ear.** |
| Cut sentence end ("…tam üç gün sürdü."), only "gün sürdü" masked, longer, with or without silence after it | Not fixed: 0 of 8 seeds say "sürdü". |
| Same end, span from "tam" (14 to 20 frames), no silence after it | "sürdü" in 4 of 4 by Whisper, but **the user hears the sentence still not finished**. |
| Same end, span from "tam" (14 to 20 frames), **0.3 s of silence frames after it** | 4 of 4 say "sürdü". **The user confirmed it as the best: the sentence ends.** |

So the rules are:

1. **Span = the bad word plus its neighbours.** One word alone fails when the words around it are rushed. Take one
   word on each side. At a sentence end take the one or two words before the bad word.
2. **New span length = the Turkish length rule** for the words in the span, with consonants
   (section 4). Do not keep the old length when the problem is the length (stretch, rush, cut end).
3. **At a sentence end, add 0.3 s of silence frames after the span as fixed right context.** Encode real silence
   with the audio encoder (do not invent token ids). Keep these frames fixed and cut their samples from the wave
   after the decode and before the post-process. At 25 frames per second, 0.3 s of silence encodes to 8 frames.
4. **Render 4 seeds** and let the user pick. One seed in the tests turned "damara" into two other words, and one end
   came out as "süredir" instead of "sürdü".
5. The audio after a span with a new length moves in time. The words of the take need a new transcript, as a
   retake does now.

## 3. The decode change (`crates/jeuvoice-omnivoice/src/decode.rs`)

Today `decode` sets `tokens = mask` for all `codebooks * target_len` and `schedule(target_len, …)` unmasks all of
them. Add an inpaint input:

```rust
/// Known target tokens and the frames to render again. `known` is codebook-major,
/// `codebooks * target_len`. Frames in `span` start masked, all other frames keep `known`.
pub struct Inpaint<'a> {
    pub known: &'a [i32],
    pub span: std::ops::Range<usize>,
}
```

Rules for the inpaint decode (the Python reference does exactly this):

1. Start `tokens` from `known`, and set all codebooks of the frames in `span` to the mask id.
2. The schedule counts only the masked positions: `codebooks * span.len()`, not `codebooks * target_len`.
3. A position outside the span can never be picked: its score is `-inf` before the top-k and the Gumbel noise.
4. The unconditioned row is "the target frames alone", as now. It holds the known context tokens too, because
   it copies the same `tokens`.
5. The guidance, `t_shift`, layer penalty, position temperature and class temperature stay as they are.
6. After the decode, assert that every token outside the span equals `known`. Return an error, not a panic.

The target length with inpainting is `left + new_span_len + right (+ tail silence)`. Build the layout with
`build_layout` as for a normal render, with this target length.

## 4. The length rule with consonants

The branch `word-stretch-fix` has `tr_duration` (syllables only). Add a consonant variant, as in
`tts_lab/scripts/try_omnivoice.py` (`tr_duration(text, rate, consonants=True)`):

```
speech  = 0.0317 s × syllables + 0.0767 s × consonants
seconds = speech + 0.12 × commas + 0.15 × inner sentence ends
frames  = round(seconds × 25)
```

Use it for the inpaint span only. The normal render keeps its rule for now. A user A/B test on 2026-12-03 showed
that the consonant rule helps short parts with many consonants and hurts the long "damara" part.

Test: "tam üç gün sürdü" gives 0.772 s, 19.3 frames, 20 after rounding up (the frame count the user liked).

## 5. Where the tokens come from

Inpainting needs the audio tokens of the take.

- **Preferred:** keep the tokens of every rendered part next to its WAV (`render_tokens` already returns them),
  for example `part_<index>.tokens` in the `.parts` folder. Then the inpaint decode starts from the exact tokens.
- **Fallback:** encode the take WAV with the clone encoder (`audio_encode::encode_wav`). Cut the 0.1 s pad on each
  side first. The prototype did this. A re-encoded take differs a little from the original (-16 to -33 dB).

## 6. The app flow

Put inpainting behind the existing word actions in the Voice tab (`crates/jeuvoice-app/src/voice/state.rs`):

1. The user clicks a word and chooses "Fix word" (TR: "Kelimeyi düzelt"). The "Fix stretch" action from
   `word-stretch-fix` uses the same path.
2. The app finds the span: the word plus its neighbours from the timeline word times (rule 1). Frame = time × 25,
   plus 1 frame of margin on each side, inside the part.
3. New span length from section 4. At the last word of a part, add the silence tail (rule 3).
4. Render 4 seeds with the inpaint decode. Each result is a full part wave, so it replaces the part. No splice.
5. Transcribe each result, score the word with `word_stretch` (as "Fix stretch" does), sort, and show the takes.
   The user picks with "Use this take". Undo works as for a retake.
6. Keep the old paragraph retake as it is. Inpainting is a new path, not a change of the old one.

## 7. Tests and acceptance

Write the tests first.

Plain tests:
- The inpaint schedule counts only the span positions.
- A position outside the span is never picked (a small fake-logits test on `sample_row_with_noise`).
- The length rule: "tam üç gün sürdü" with consonants gives 20 frames.
- The span picker: a middle word takes one neighbour on each side, the last word takes the words before it and
  sets the tail flag.

GPU tests (`#[ignore]`, read the fixtures by an env var):
- Identity: inpaint any span of a fixture take, then assert every token outside the span is unchanged.
- "damara": `D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9\part9_14.wav`, text in `text.txt` of the same
  folder, span "damara" plus margin, 13 to 10 frames, 4 seeds. Pass when at least 2 of 4 seeds score
  `word_stretch` at or below `STRETCH_WARN` (0.050 with the app's Whisper).
- Sentence end: `D:\MLProjelerim\tts_lab\data\fixtures\inpaint_end\try_009_s12.wav`, text in `text.txt`, span from
  "tam" to the end, 20 frames, 0.3 s tail. Pass when the app's Whisper hears "sürdü" in at least 3 of 4 seeds.
- Print a table for both. If a GPU test fails, report the table and stop. Do not tune the numbers to pass.

Done means: plain tests pass, the GPU tests pass, and the user hears "damara" and the sentence end fixed in the app.

## 8. Suggested task split

| Task | Files | Depends on |
|---|---|---|
| I1. Inpaint decode + identity check + plain tests | `jeuvoice-omnivoice/src/decode.rs` | none |
| I2. Consonant length rule + test | `jeuvoice-omnivoice/src/duration.rs`, `jeuvoice-core/src/turkish.rs` | none |
| I3. Keep part tokens next to the part WAV | `jeuvoice-omnivoice/src/service.rs`, the part file code | none |
| I4. Silence tail tokens (encode once, cache) | `jeuvoice-omnivoice` | none |
| I5. Span picker + "Fix word" flow, 4 seeds, takes panel | `jeuvoice-app/src/voice/state.rs`, `view.rs`, `i18n.rs` | I1–I4 |
| I6. GPU fixture tests | a new `#[ignore]` test | I1, I2, I4 |

I1 to I4 touch different files and can run at the same time. Start the work on a new branch from
`word-stretch-fix` (it holds `tr_duration`, `word_stretch` and `STRETCH_WARN`). Merge and push only when the user
says so.
