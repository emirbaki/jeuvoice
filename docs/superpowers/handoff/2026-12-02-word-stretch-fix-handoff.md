# Handoff: the stretched-word fix ("damara" fix)

Date: 2026-12-02. Source of the findings: `D:\MLProjelerim\tts_lab` (OmniVoice tr3 work).
Read `AGENTS.md` first. All its hard rules apply (tests first, `scripts\cargo.cmd`, a branch, English STE docs).

## 1. The problem

OmniVoice sometimes holds one vowel too long inside a word. The known case is "damara" in the sentence
"… çenesiyle damara tutunur ve ölür." The user hears it as a stretched, unnatural word.

Two causes, both measured in tts_lab:

1. **The frame estimate is too long for Turkish.** `estimate_frames` (`crates/jeuvoice-omnivoice/src/duration.rs`)
   takes the speed of the voice from the reference clip: letter weight / reference frames. The reference clip
   holds pauses, so the speed is low and every part gets about 10% more frames than the speech needs.
   The model fills the extra frames, often by holding one vowel.
2. **Seed luck.** At the right length, some seeds still stretch the word. At the right length 4 of 14 tries were
   good, at the old length 0 of 2.

Measurements (the user's own clips `ses_*`, 318 clips, 35 min, and the part 9 renders):

| Source | Articulation rate (pauses removed) |
|---|---|
| The user's recordings | 7.54 syllables/s (pauses are 25% of the time) |
| Renders the user liked | 7.70–7.80 syllables/s (0.15–0.30 s of pauses in one part) |
| Render the user called rushed (6.0 s) | 8.96 syllables/s |
| Render at the current estimate (7.2 s, stretched) | 7.38 syllables/s |

A syllable model fits the user's clips better than the current estimate: median error 6.8% against 10.1%.

## 2. What to build

Two parts. Part A is small and helps every render. Part B is the user-facing feature.

### Part A: the Turkish syllable length

In `crates/jeuvoice-omnivoice/src/duration.rs`, add a Turkish length rule:

```
seconds = syllables / rate + 0.12 * commas + 0.15 * inner_sentence_ends
frames  = round(seconds * 25)
```

- `syllables` = the count of the vowels `a e ı i o ö u ü â î û` in the lowercased text. Lowercase with the
  Turkish rule: `I` → `ı`, `İ` → `i`.
- `commas` = the count of `,` `;` `:`.
- `inner_sentence_ends` = the count of sentence ends (`.` `!` `?` `…` followed by a space or the end), minus 1,
  not below 0.
- `rate` = 7.55 syllables/s by default.
- The model runs at 25 frames per second (the engine's fallback "Nice to meet you." = 25 frames confirms it).

Rules:

1. Use the rule only when the part language is Turkish (`tr`). Keep `estimate_frames` for every other language
   and for English parts in a Turkish script.
2. Apply `speed` after the rule, as `estimate_frames` does now.
3. Put `rate` in the preset (`jeuvoice-core/src/preset.rs`) as `tr_rate: Option<f32>`, with serde default
   `None` = 7.55. Do not change old preset files on disk.
4. Add a setting to turn the rule off (Advanced panel), default on. The user must be able to compare.

Reference implementation (Python, the one the user tested): `tts_lab/scripts/try_omnivoice.py`, function
`tr_duration`. Fit script: `tts_lab/scripts/fit_tr_duration.py`.

Tests (write them first):

- part 9 text above → 6.63 s ± 0.01 s → 166 frames ± 1
- "zombiler gerçek olabilir mi?" → 1.32 s
- a text with `İ` and `I` counts the same vowels as its lowercase form
- an English part keeps the old estimate
- `speed = 2.0` halves the frames

### Part B: "Fix the stretched word"

The Voice tab already has a word click, a "say it as" field (`FixWord`, `retake_word`) and a retake that
renders 3 takes per region and transcribes each take (`run_retakes` in `crates/jeuvoice-app/src/voice/state.rs`).
The takes panel lets the user play and pick a take.

Add one new action next to "say it as": **"Fix stretch"** (TR: "Uzamayı düzelt").

Flow:

1. The user clicks a word on the timeline and chooses "Fix stretch".
2. The app renders the word's paragraph as **6 takes** (not 3), with new seeds, with the Part A length.
   Use the existing retake region code, with the word's time span as the region.
3. Whisper transcribes each take (the retake already does this).
4. For each take, find the same word in the take's words. Match on the script word, as `script_word_at` does.
   Compare the cleaned text (lowercase, no punctuation).
5. Score = (word end − word start) / syllables of the word. Lower is better.
6. Sort the takes by score. Mark the best take as picked (`picked_take`), so "Use this take" works at once.
   Show the score next to each take as "0.09 s/syllable". Mark a take above the threshold (section 3) with a
   warning icon.
7. If no take has the word (Whisper missed it), keep the takes unsorted and show a plain message:
   "The word was not found in the new takes. Listen and pick one." (TR: "Sözcük yeni çekimlerde bulunamadı.
   Dinleyip birini seçin.")
8. "Try 3 more" adds 3 takes and sorts again.

Do not splice automatically. The user still presses "Use this take". The ear decides.

Keep the score code in `jeuvoice-core` as a pure function, so a plain test covers it:

```rust
/// Seconds per syllable of `word` in `words`, or None when the word is not there.
pub fn word_stretch(words: &[Word], word: &str) -> Option<f64>
```

## 3. The threshold and how to check it

The labelled fixture: `D:\MLProjelerim\tts_lab\data\fixtures\stretch_part9\`

- `part9_01.wav … part9_15.wav`: 15 renders of the part 9 text, 24 kHz.
- `labels.tsv`: `good` = 1 means the user liked the take (4 files), 0 means stretched (11 files).
- `text.txt`: the text.

Result with Whisper large-v3-turbo (Hugging Face, word timestamps) on "damara":

| Label | Seconds per syllable |
|---|---|
| good | 0.087, 0.093, 0.107, 0.107 |
| bad | 0.113–0.140 (one bad file: Whisper merged the word, no value) |

So the threshold is about **0.110 s/syllable** for this word. The ranking (lowest first) put all 4 good files
first.

The app uses `CudaWhisper` and whisper.cpp, not the Hugging Face model. Their word times can differ.

Acceptance check (an `#[ignore]` test that reads the fixture folder by an env var, for example
`JEUVOICE_STRETCH_FIXTURE`):

1. Transcribe the 15 files with the app's Whisper on the GPU path.
2. Compute `word_stretch` for "damara".
3. Pass when every good file scores lower than every bad file that has a value. Print the table.
4. If it fails, report the table and stop. Do not tune the threshold to the fixture without the user.

What does **not** work (do not build it):

- The longest word in a take: "santim" and "enfekte" are long by nature (AUC 0.60).
- A held-vowel detector from MFCC change and pitch (AUC 0.59).
- The deviation from the median over seeds (AUC 0.25).

The score works only when the user names the word. A fully automatic detector is a separate research task
in tts_lab (the model's own alignment heads).

## 4. Out of scope

- The tr3 adapter in the app. The app ships tr2 from the private HF repo. The tr3 winner is
  `tts_lab/outputs/omnivoice_tr3/checkpoint-10000`. Uploading it is the user's decision.
- The LoRA strength knob. The user picked **1.15** for tr3 c10000 by ear on 2026-12-02 (1.15 beat 1.0 and 1.25
  on two seeds). tts_lab keeps it in `outputs/omnivoice_tr3/checkpoint-10000/render_defaults.json` and
  `try_omnivoice.py --lora-scale`. The math: every weight becomes base + scale × (fine-tuned − base). For the LoRA
  layers that is the LoRA scaling factor × scale. The fully trained tensors (`audio_embeddings`, `audio_heads`) are
  interpolated against the base copy. When tr3 goes into the app, add `adapter_scale: Option<f32>` to the preset
  (default 1.0) and apply it in `crates/jeuvoice-omnivoice/src/lora.rs` at merge time. This is a separate task.

## 5. Suggested task split for sub-agents

| Task | Files | Depends on |
|---|---|---|
| A1. Turkish length rule + tests | `jeuvoice-omnivoice/src/duration.rs`, `service.rs` | none |
| A2. `tr_rate` in the preset + the Advanced toggle | `jeuvoice-core/src/preset.rs`, `jeuvoice-app/src/voice/*` | A1 |
| B1. `word_stretch` pure function + tests | `jeuvoice-core/src/transcript.rs` (or a new `stretch.rs`) | none |
| B2. Fixture acceptance test with the app's Whisper | a new `#[ignore]` test in `jeuvoice-whisper` or `jeuvoice-app` | B1 |
| B3. "Fix stretch" action: 6 takes, sort, pick, warnings, i18n | `jeuvoice-app/src/voice/state.rs`, `view.rs`, `i18n.rs` | A1, B1 |

A1 and B1 can run at the same time. They touch different files. Run B2 before B3 is merged: if B2 fails,
B3 needs another score.

Done means: all plain tests pass, the B2 table passes, and the user hears the part 9 text fixed with
"Fix stretch" in the app.
