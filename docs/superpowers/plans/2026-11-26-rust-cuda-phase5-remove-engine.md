# Phase 5: remove the Python engine

**Goal:** the app renders speech without the Python engine. No `engine/` folder, no Python
install, no HTTP job server. The Rust crates hold the models, the text pipeline, the audio
post-process and the job control. Training stays on Kaggle.

Date: 2026-11-26. Branch `rust-cuda-phase4`. P1 and P2 are done, the rest is planned.

## What the engine does today

| Duty | Where | In Phase 5 |
|---|---|---|
| Load, unload, render | `omnivoice_backend.py` | Rust: `jeuvoice-omnivoice` |
| Post-process the rendered part | `_post_process_audio` | Rust, done in P1 |
| Text to parts, seeds, pauses, pitch | `text.py`, `jobs.py` | Rust, P2 for the parts, P4 for the pitch |
| Job progress and cancel | `server.py`, `jobs.py` | Rust, P5 |
| Adapter download, training data | `server.py`, `dataprep.py` | Rust, P6 |
| Python install and venv | `setup/steps.rs` | Removed, P7 |

The app calls all of it through `EngineApi`: `health`, `load`, `unload`, `render`, `job`,
`cancel`, `fetch_adapter`, `prep_clean`, `prep_hf`, `prep_manifest`, `shutdown`.

## What is already on the Rust side

| Stage | Phase | Measured |
|---|---|---|
| Text and prompt to `[8, T]` tokens | 2 | 2.23 s for the 8.4 s script (the engine needs 4.6 s), 1.4 GB |
| Tokens to a 24 kHz waveform | 3 | 0.36 s for 214 frames (the engine's decode is 1.7 s) |
| Reference clip to the clone prompt | 4 | 1488 of 1488 ids from a WAV, wired into the app |
| Post-process | 5, P1 | 1e-8 against the engine over 50400 samples |
| Script to parts | 5, P2 | 8 cases equal to the engine, digits included (P3) |
| Render service, one part | 5, P5 | 214 frames, 8.49 s of audio, 3.39 s + 0.52 s |

The engine's whole render of that script is 6.1 s. The Rust token stage and decoder together
are about 2.6 s.

## Work packages

### P1. Post-process (done)

`audio_decode::post_process(wave, ref_rms)` now runs the engine's three steps: remove the
silences (middle 500 ms, edges 100 ms each), scale to the reference RMS when it is under 0.1
(otherwise scale the peak to 0.5), fade 0.1 s and pad 0.1 s.

`audio_prep::remove_silence` exposes the pydub port with any thresholds. The encoder path and
the rendered audio now share one implementation.

Evidence: `tools/reference/audio_post_reference.py` writes
`target/reference/omnivoice/audio/post.f32.safetensors` from the model's own
`_post_process_audio`, with no checkpoint and no GPU. The ignored test
`post_process_matches_the_engine` reads it: maximum error 1e-8 on 50400 samples, both the
reference-level and the peak case.

### P2. Text to parts (done)

`jeuvoice_omnivoice::parts` holds the engine's `text.py`: `split_paragraphs`,
`split_by_language`, `clean`, `apply_respell`, `plan_parts` and `seed_for`. The sentence and
paragraph rules are the engine's regular expressions, so the part boundaries match.

**The gap is closed by P3:** `clean` now runs `crate::trnorm::normalize` before the lowercasing,
as the engine does. The unit test `digits_become_words` checks it, and the vector cases include
digits.

Evidence: `tools/reference/parts_reference.py` writes
`crates/jeuvoice-omnivoice/tests/data/parts_vectors.json` from the engine's own `plan_parts`.
`tests/parts.rs` compares 8 cases: Turkish sentences, mixed Turkish and English, two
paragraphs, an apostrophe with a respell, an English sentence in the middle, messy whitespace
with a byte order mark, a sentence with a date, a time and a percent, and a sentence with money
and a unit.

### P3. The Turkish normalizer (`trnorm`)

Port `trnorm`'s speech path: cardinal and ordinal numbers, decimals, percentages, thousands
separators, dates and times, and the abbreviation and symbol lexicon. The comparison is the
engine's `normalize` over a corpus of scripts. Size: about 1900 lines of Python, five modules,
so this is the largest single package after P5.

`jeuvoice_core::turkish` already has cardinal and ordinal numbers for the script check. It
drops punctuation, so it is a starting point, not a drop-in.

#### P3 rules (done)

The Rust port is `crates/jeuvoice-omnivoice/src/trnorm/` (`mod.rs`, `numbers.rs`, `lexicon.rs`).
It applies the engine's passes in this order. Every numeric pass takes an optional apostrophe
suffix and re-agrees it with the spoken form.

| # | Pass | Detects | Replaces with | Edge cases that matter |
|---|---|---|---|---|
| 0 | preclean | NFC forms, emoji, zero-width marks, curly quotes, en/em dashes, minus sign | plain text | a dash between digits becomes a range; a BOM and a stray mark disappear |
| 1 | names | brands and English loanwords from the engine's table | Turkish pronunciation | an apostrophe suffix follows the pronunciation; a capital stays; `Rust`/`React` match only as written |
| 2 | web | e-mail and URLs | `et`, `nokta`, `eğik çizgi`, TLD words | `www` reads `ve ve ve`; digits read in groups |
| 3 | abbreviations | dotted titles, address words, `No:`, `s.`/`c.` | `doktor`, `caddesi`, `numara`, `sayfa` | a sentence-final abbreviation keeps its period |
| 4 | products | `x`, `×`, `*` between numbers | `çarpı` | a hexadecimal `0x1F` stays |
| 5 | IBAN | `TR` and 24 digits | `te re` plus digit groups | the four-digit groups read one digit at a time |
| 6 | phones | `+90`/`0` area code and 3-2-2 groups, `444` lines | digit groups joined by commas | a plain 10-digit number without separators stays an identifier |
| 7 | plates | city code, 1 to 3 letters, 2 to 5 digits | digit words and letter names | a four-digit tail splits as 2+2 |
| 8 | dates | `21.11.2025`, `21/11/2025`, `2025-11-21`, `11/2025` | `yirmi bir Kasım iki bin yirmi beş` | an out-of-range day or month stays written; year first is accepted |
| 9 | times | `14:30`, `14:30:15`, `14.30`, time ranges | `on dört otuz` | a dot time needs a suffix, a time word or `:00`/`:30`; a range before `arasında` reads `ile`, otherwise `ila` |
| 10 | money | `₺`, `$`, `€`, `£`, `TL`, `USD` before or after the amount | `lira`, `dolar`, `avro`, `sterlin` | two decimals become `kuruş`/`sent`/`peni`; a range reads `ila`; `bin TL` reads `bin lira` |
| 11 | percent | `%`, `‰` before or after the amount | `yüzde`, `binde` | `,5` reads `buçuk`; `%5-10` reads `ila` |
| 12 | degrees | `30 °C`, `-5 °` | `derece`, `fahrenhayt` | a minus reads `eksi` |
| 13 | units | the engine's unit table | `kilogram`, `kilometre`, `gigabayt` | speed units read `saatte 120 kilometre` |
| 14 | powers | `m²`, `10²`, `a³` | `metrekare`, `on kare` | a known unit wins over the `kare` reading |
| 15 | alnum | `A4`, `5G`, `MP3`, `H2O`, `COVID-19`, `GPT-3.5` | letters and digit groups | a pronounceable token reads as a word (`COVID` reads `kovid`) |
| 16 | ranges | `4-5`, `1.000-2.000`, `-5 - -2` | `ila` between the ends | a descending range or a score reads without `ila`; a suffix sits on the last end |
| 17 | fractions | `1/2`, `12/4`, `3/4` | `ikide bir`, `on iki bölü dört` | an address number after `No`/`Daire` reads `bölü`; `24/7` is fixed |
| 18 | Roman numerals | `IV. Murat`, `II. Dünya Savaşı` | `dördüncü`, `ikinci` | a lone `V.` before a name is an initial; this port leaves a suffix form (`V'e`) as a letter |
| 19 | ordinals | `1.`, `3.` before a lowercase word or a known noun | `birinci`, `üçüncü` | `3. Lig` is an ordinal, `2024.` at the end is not |
| 20 | numbers | bare numbers, decimals, thousands dots, ids, codes, postcodes | words, `buçuk`, `virgül`, digit groups | an id or code reads digit by digit; a count does not; `-` reads `eksi` |
| 21 | leftover digits | a digit run no pass read | digit words | `md.5` reads `md beş`; a number word before a dot reads `nokta` |
| 22 | caps headlines | an ALL-CAPS sentence | lowercase | known acronyms and pronounceable words stay for the next pass |
| 23 | acronyms | `TBMM`, `THY`, `NATO` | letter names or the table reading | a suffix is re-agreed; a pronounceable acronym reads as a word |
| 24 | letter names | `X'te`, `A blok`, `J. Smith` | `ikste`, `a blok`, `je. Smith` | the pronoun `O` is not a label |
| 25 | symbols | `&`, `=`, `+`, `±`, `~`, `#`, `@`, `§`, `№`, `/` | `ve`, `eşittir`, `artı`, `yaklaşık`, `paragraf`, `numara` | `Kadıköy/İstanbul` becomes a comma; `!!` becomes `!` |
| 26 | clitics | a separately written `mI` and `dA` after an expansion | `mı`, `da` | `2 müdür?` is a noun; only `müdür` before `?` is the copula |
| 27 | cleanup | extra spaces around punctuation | tight punctuation | — |

Which rules matter for a speech script: 8 to 13 (dates, times, money, percent, units) and 19 to
21 (ordinals and numbers) carry almost every script with figures. 3, 23 and 24 carry titles,
institutions and initials. 1 and 2 matter for brand names and links. 18 matters only for
historical text.

Known gaps of the port: a Roman numeral with an apostrophe suffix (`V'e` stays `veye`), and the
engine's `normalize_for_eval` and `inverse_normalize`, which the speech path never calls.

Evidence: `tools/reference/trnorm_reference.py` runs the engine's `normalize` over the corpus and
writes `crates/jeuvoice-omnivoice/tests/data/trnorm_vectors.json`. `tests/trnorm_vectors.rs`
compares 1271 cases, one test per rule group, and all of them match.

### P4. Pitch shift

The engine uses `librosa.effects.pitch_shift`: a phase vocoder time stretch, then a resample.
Same length out. A faithful port is a phase vocoder kernel. A first version can stretch with a
simpler algorithm and record the audible difference, but the default is 0 semitones, so this
package is not on the critical path.

### P5. The render service in the app

Replace `EngineApi` with a Rust `VoiceService`:

- `load(model, adapter, device)` loads the main model and the adapter, in 25 s or less.
- `render(request)` runs P2, the token stage, the decoder and P1 per part, writes
  `part_<index>.wav`, reports progress.
- `cancel` stops between parts, as the engine does.
- `unload` frees the card.

**The core is done** in `crates/jeuvoice-omnivoice/src/service.rs`:

- `Voice::load(model_dir, adapter)` loads the main model, the BPE and the decoder.
- `render_tokens`, `wave_from_tokens` and `render` are the three stages, and
  `expected_frames` feeds a progress bar before the render starts.
- `render_script` and `render_parts_with` are the part loop: the engine's seeds, the
  `part_<index>.wav` names, a cancel check between parts and a progress callback.
- `join_parts` joins with the pause and the paragraph pause, and `write_wav` writes 16-bit mono.

Measured on s1 with the fixture prompt: 214 frames, the token stage 3.39 s, the decoder and the
post-process 0.52 s, 8.49 s of audio against the raw 8.56 s. Five plain tests cover the loop,
the seeds, the cancel, the joins and the WAV round trip. One ignored test renders the real part.

What remains is the app swap: the app still calls `EngineApi`. The next step is a Rust
`VoiceService` behind the same trait shape, so the tabs change one call each.

The card is the hard part. The main model is 1.4 GB with activations, the encoder is about
1 GB, the decoder arena is small. With the tokenizer on the card beside the model, a render
took 202 s instead of 6 s (measured), so the service must load the encoder for a clip, write
the prompt, then release it. `services::clone_prompt::release` already does that.

### P6. Training helpers

`prep_clean`, `prep_hf` and `prep_manifest` cut the training clips, remove silence, resample
and write the manifests. `audio_prep` has the silence and the resample already. The remainder
is file handling and the manifest JSON, plus tests against the engine's manifests.

`fetch_adapter` downloads the LoRA adapter from Hugging Face. A small HTTP client is enough, or
the Kaggle path can fetch it.

### P7. Setup and packaging

`setup/steps.rs` installs Python, a venv and the locked packages on the first start, 10 to 15
minutes. P7 removes those steps and the `python-3.12` archive from the bundle. The CUDA and
cuBLAS DLLs stay. The macOS build stays unsupported: the Rust path needs CUDA.

## Success criteria

1. The app renders with no Python installed and no `engine/` in the repository.
2. The s1 script (8.4 s of audio): 3.0 s or less end to end, warm, on the 4 GB card.
3. Video memory: 2.2 GB or less above idle during a render.
4. The sound matches the engine: duration within 2%, RMS within 1 dB, and an ear check on the
   same script with the same voice.
5. Cancel stops within one second, and the window never freezes.
6. Every existing test passes, and a new end-to-end test goes from a script and a voice to a
   WAV.
7. The first start needs no Python step.

## Order

1. P1 and P2, done.
2. P5 on the current model code, behind a trait, with the parts from P2. This proves the shape.
3. P3, the normalizer, which changes only the text side. Done: 1271 corpus cases equal.
4. P6 and P7, which remove the last engine calls and the install.
5. P4, the pitch shift, when the rest works.
6. Delete `engine/`, `crates/jeuvoice-engine-client` and the setup steps.

## Risks

1. **Video memory.** Any change that keeps a second model on the card costs a factor of 30 in
   render time on this laptop. The load and release order is part of the design, not an
   optimisation.
2. **Text parity.** Without P3, a script with numbers sounds different from the engine. The
   corpus comparison in P3 measures it.
3. **Sound parity.** F16 kernels and a different RNG stream mean the audio cannot match sample
   for sample. The criteria are duration, level and ear.
4. **Long scripts.** The engine renders part by part and the app joins the parts. The Rust
   service must keep the part files and the progress, or the retake flow loses its seams.
5. **Training.** LoRA training stays in Python on Kaggle. Phase 5 removes the inference engine
   only, so `engine/` data helpers move to Rust but the trainer does not.
