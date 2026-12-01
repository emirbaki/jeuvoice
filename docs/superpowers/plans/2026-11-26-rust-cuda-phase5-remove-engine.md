# Phase 5: remove the Python engine

**Goal:** the app renders speech without the Python engine. No `engine/` folder, no Python
install, no HTTP job server. The Rust crates hold the models, the text pipeline, the audio
post-process and the job control. Training stays on Kaggle.

Date: 2026-11-26. Branch `phase5` (the four work packages merged on 2026-11-27). P1 to P6 are done. P7 is done on branch `phase5-setup` (2026-11-30) and waits for the supervisor merge, and its base model download is done on `phase5-model-download` (2026-11-30). Criterion 4 uses rule A2 (the median of three seeds) since 2026-11-30 and passed its first run, the ear check included. With the LoRA adapter loaded on both sides on 2026-12-01, s3 missed the 5% limit on the finished length (+5.51%) with equal frames. The user then chose the raw-wave rule on 2026-12-01: the duration is the frame count, and the finished length is information only. All three scripts pass under it. The status table and the measured criteria are below.

## Status (2026-11-27)

| Package | State | Evidence |
|---|---|---|
| P1, post-process | done | 1e-8 against the engine on 50400 samples |
| P2, parts | done | 6 of 6 engine cases, digits now covered |
| P3, `trnorm` | done | 1271 of 1271 engine cases |
| P4, pitch shift | done | 4.5e-6 against librosa at +3 and -3 semitones; 0 leaves the wave bit for bit |
| P5, render service and the app | core and the app swap done, behind `JEUVOICE_RUST_VOICE=1` | `LocalEngine` implements `EngineApi`; the real render writes `part_1.wav` |
| P6, training helpers | done | manifests byte-identical, cleaned WAVs identical |
| P7, setup and packaging | done, on `phase5-setup` | setup runs two checks in a few seconds; the bundle is 678 MB against 747 MB; the installer is 525.5 MiB against 582.4 MiB |
| P7, the base model download | done, on `phase5-model-download` | 4 files, 3.27 GB, with resume and a disk check; 12 tests with no network; the real download wrote 3.27 GB in 250 s |

Criteria on the merged branch, medians of five warm runs:

| Criterion | Limit | Result | State |
|---|---|---|---|
| 2, end to end warm | 3.0 s | 2.25 / 2.16 / 2.15 s for s1 to s3 | pass |
| 3, video memory above idle | 2200 MiB | 1822 MiB | pass |
| 4, rule A2 | equal frames (the raw duration) and 1 dB | s1 214/214, s2 193/193, s3 196/196 frames; RMS −0.60, −0.41, −0.10 dB, with the adapter on both sides (2026-12-01) | pass; the ear check on the adapter run is open |
| 5, cancel within 1 s | 1 s | 0.064 s | pass |
| 6, the suites and an end-to-end test | all pass | five suites pass, the real render test exists | pass |
| 7, no Python on the first start | — | setup installs no Python and downloads the base voice model (3.27 GB) into the cache | pass |
| 8, the no-prompt voice | the sentence, the frames, the words | added 2026-12-01 after a user report: the layout ids and the 63 frames agree with the engine, the deterministic token share is 0.321 against the engine's own 0.202, and whisper.cpp gives the sentence on both sides | pass |

Criterion 4 failed under the old rule because the two sides draw different tokens (torch's Philox stream against xorshift64*), so the content, and with it the duration and the RMS, move by more than one draw can promise. **The user approved rule A2 on 2026-11-30:**

> Each side renders the three seeds 42, 43 and 44. The median of the three draws is within 1 dB of the engine's RMS and within 5% of the engine's duration. The frame count equals the engine's for every script. The ear check on the WAV pairs passes.

**The duration part changed on 2026-12-01 (the user's choice).** The duration is the raw wave: the frame count must equal the engine's for every seed. The finished length after the silence trim is information only, because the trim follows the edge silence of each draw and not the code. s3 showed why: equal frames, a raw wave of 7.84 s on both sides, and +5.51% on the finished length.

`scripts\compare-voice.ps1` measures the rule: `compare_voice.exe` renders the three seeds of the Rust side, `tools\reference\compare_voice_reference.py` renders the same three seeds of the engine side and runs the WP-5 `swap` table, and the A2 block of `swap.json` holds the medians, the percentage, the dB and the frame check. The parity of the sampling rule is a separate check (`tools\reference\sampling_parity.py`), and it found no difference in the rule.

These three scripts all carry a voice prompt, so the seed-only path had no criterion and no fixture. Criterion 8 closes that: `crates\jeuvoice-omnivoice\examples\no_prompt.rs` renders one sentence with `prompt: None`, `tools\reference\noprompt_reference.py` renders the engine side of it, and `tests\data\noprompt_vectors.json` holds the engine's deterministic tokens for `tests\decode_gpu.rs::tokens_match_the_no_prompt_reference`. The A2 rule of criterion 4 is not reachable without a prompt, because the trajectory of the tokens is chaotic across implementations, so the words of the sentence are the check. The work package found a real bug in the decode; the log section "Phase 5, the no-prompt voice" has it.

The A2 measurement of 2026-11-30 (`target\compare\voice\criteria-final.txt`, UTF-8 without a BOM):

| Script | Rust s | Engine s | Duration | Rust RMS | Engine RMS | RMS | State |
|---|---|---|---|---|---|---|---|
| s1 | 8.69 | 8.46 | +2.72% | -19.28 dBFS | -18.54 dBFS | -0.75 dB | pass |
| s2 | 7.62 | 7.58 | +0.53% | -18.71 dBFS | -18.15 dBFS | -0.56 dB | pass |
| s3 | 8.04 | 7.78 | +3.34% | -19.39 dBFS | -18.64 dBFS | -0.75 dB | pass |

The frames are 214, 193 and 196 on both sides and equal to `target_len`. The machine: the card at 210 to 1965 MHz, up to 76 C, 1864 MiB above idle on the Rust side and 2034 MiB on the engine side. The ear check is open.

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

The engine shifts the pitch of a part after the post-process (`jobs.py`, line 180: `shift_pitch`,
line 204). It calls `librosa.effects.pitch_shift(wav, sr=24000, n_steps)` and keeps the default
arguments. The result has the same length as the input, and `n_steps` 0 returns the input array
itself.

**The rule.** Source: librosa 1.0.0 in `engine/.venv/Lib/site-packages/librosa/`. The call is a
time stretch, a resample and a length fix (`effects.py`, lines 464 to 551). With `n_steps` in
semitones:

1. `rate = 2 ** (-n_steps / 12)`. The time stretch uses `rate` as its speed factor.
2. `time_stretch(y, rate)` (`effects.py`, line 403):
   - `D = stft(y)`: `n_fft` 2048, `win_length` 2048, `hop_length` 512, a periodic Hann window
     (`fftbins=True`), `center=True` with zero padding of `n_fft // 2` on both sides, and
     `pad_mode="constant"`. The frame count is `1 + floor(len(y) / hop)`.
   - `phase_vocoder(D, rate)` (`core/spectrum.py`, line 1364) is the simplified Ellis version:
     - `t_out = arange(0, n_frames, rate)`.
     - `i0 = floor(t_out)` and `i1 = min(i0 + 1, n_frames - 1)`.
     - `ph = angle(D)`, `diff = ph[i1] - ph[i0]`, `phase[..., 0] = angle(D[..., 0])` and
       `phase[..., 1:] = diff[..., :-1]`, then a cumulative sum along the frame axis. There is no
       phase unwrap and no `2 pi` hop correction in this version.
     - The magnitude is the linear interpolation of `abs(D)` at `t_out`.
     - The output frame is `mag * exp(1j * phase)`.
   - `istft(D_stretch, length=round(len(y) / rate))` (`core/spectrum.py`, line 395): inverse real
     FFT, multiply by the same Hann window, overlap-add at hop 512, trim `n_fft // 2`, and divide
     by the sum of the squared window (`window_sumsquare`). The frame count is cut to
     `ceil((length + n_fft) / hop)`.
3. `resample(y_stretch, orig_sr=sr / rate, target_sr=sr)`: `n = ceil(len(y_stretch) * rate)`.
   The ratio is `rate`.
4. `fix_length(y_shift, size=len(y))`: pad with zeros or truncate.

**The resampler.** The engine's default is `res_type="soxr_hq"`, a large C library. Part C, point 3
picks option 2: a simpler resampler that the test pins, with the difference from `soxr_hq`
accepted and measured. The pinned type is `res_type="scipy"`, which is `scipy.signal.resample`,
the Fourier method. The port needs `rfft`, a spectrum copy, the unpaired Nyquist bin correction
(times 2 when the output is shorter, times 0.5 when it is longer), a divide by
`s_fac = len(y_stretch) / n`, and `irfft(n)`.

The brief names `res_type="polyphase"` as the example. It cannot run at 24 kHz:
`librosa.core.resample` rejects a fractional `orig_sr`, and `orig_sr = 24000 * 2 ** (n_steps / 12)`
is an integer only at `n_steps` 0. A rational `resample_poly` is not a substitute: the best small
ratio (861/1024) is 9e-5 off and drifts out of phase over a part (measured: 0.6 correlation at
mid-file), and an exact ratio needs a denominator near 1e5, which the polyphase filter cannot
hold. `res_type="scipy"` is the exact pinned alternative: the reference tool calls
`librosa.effects.pitch_shift(..., res_type="scipy")`, so the comparison is exact.

**The port.** `crates/jeuvoice-omnivoice/src/pitch.rs`: the STFT, the phase vocoder, the ISTFT,
the Fourier resampler and the length fix, on the CPU with `realfft`. A pitch shift of one part is
small work, so a kernel is not needed unless a measurement says so.

**The accepted difference from `soxr_hq`.** Measured on `target/compare/voice/engine_s1.wav`
(8.5 s): the two resamplers differ by an RMS of 7.0e-4 at +3 semitones (SNR 41.5 dB) and 3.8e-3 at
-3 semitones (SNR 26.6 dB). The difference is spread over the file and is larger on the downshift.
The default pitch is 0, so few renders take this path.

#### P4 result

**Where the code lives.** `crates/jeuvoice-omnivoice/src/pitch.rs` holds the STFT, the phase
vocoder, the ISTFT, the Fourier resampler and the length fix, with three plain unit tests.
`tests/pitch.rs` compares against the librosa reference: the two tone fixtures in `tests/data/`,
which the plain suite reads, and the rendered part `target/compare/voice/pitch_s1.safetensors`,
which the ignored test reads. `service::render_parts_with` and the app's `render_job` apply the
shift after the post-process and before the part file, as `jobs.py` line 180 does.
`ScriptSettings::pitch` and `PartJob::pitch` carry `preset.pitch_shift` from the app.

**The tests.** A 440 Hz tone at +3 semitones peaks at 523.00 Hz against 523.25 Hz wanted (0.048%
error), and at -3 semitones it peaks at 370.00 Hz against 369.99 Hz (0.002%). The length equals
the input length exactly. 0 semitones returns the input bit for bit, and the part file on disk is
byte-identical to a direct `write_wav` of the wave.

**The 1e-3 comparison.** The largest sample error against `librosa.effects.pitch_shift(...,
res_type="scipy")` is 3.6e-7 and 4.5e-7 on the tones, and 4.2e-6 and 4.5e-6 on the 8.52 s rendered
part. The tolerance is 1e-3.

**The added time.** Release build: 0.159 s at +3 semitones and 0.089 s at -3 on the 8.52 s part,
against a part render of about 2 s. Debug build: 1.31 s and 0.77 s. A kernel is not needed.

**The accepted difference.** The pinned `res_type="scipy"` differs from the engine's production
default `soxr_hq` by an RMS of 7.0e-4 at +3 semitones and 3.8e-3 at -3 (SNR 41.5 dB and 26.6 dB,
largest sample difference 8.1e-3 and 5.0e-2). The difference is spread over the file. The default
pitch is 0, so this difference reaches only a render that the user shifts on purpose.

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

`prep_clean`, `prep_hf` and `prep_manifest` clean the training clips, resample them and write
the manifests. `fetch_adapter` downloads the LoRA adapter from Hugging Face.

#### P6 contract (read from the engine)

Source: `engine/jeuvoice_engine/dataprep.py`, `server.py` (routes), `fetch.py`, `jobs.py`.
The engine is the standard. Any place where the Rust port differs is listed in "P6 gaps".

**Routes.** Every `/prep/*` route answers `{"job": id}` at once and runs on the engine job
worker. The job status then carries the payload in `result`:

| Route | Request body | Job payload |
|---|---|---|
| `POST /prep/clean` | `{"clips": [{"id", "audio"}], "out_dir"}` | `{"clips": [clip, ...]}` |
| `POST /prep/hf` | `{"repo", "config", "split", "audio_col", "text_col", "limit", "token", "out_dir"}` | `{"clips": [clip, ...]}` |
| `POST /prep/manifest` | `{"clips", "sources": [{"name", "weight"}], "dev_ratio", "out_dir"}` | `{"train": n, "dev": n}` |
| `POST /fetch_adapter` | `{"repo", "subfolder", "token"}` | none: `{"ok": true, "path"}` or `{"ok": false, "error"}`, always HTTP 200 |

Defaults of the routes: `config` null, `split` `"train"`, `audio_col` `"audio"`,
`text_col` null, `limit` null, `token` null, `subfolder` null, `dev_ratio` 0.02.

**Output files.**

| Step | File |
|---|---|
| `clean` | `<out_dir>/<id>.wav`, named by the clip id, never by the source name |
| `hf` | `<out_dir>/<repo-leaf>-<n:05>.wav`, where `repo-leaf` is the repo id with `/` as `__`, so `org/name` gives `org__name-00001.wav` |
| `manifest` | `<out_dir>/train.jsonl`, `<out_dir>/dev.jsonl` |
| `fetch_adapter` | `<data>/models/<repo with "/" as "__">/<subfolder>/…`, the repo files keep their paths |

**Clip object.** `clean` writes `id, audio, duration_s, band_khz, excluded` and no `text`.
`hf` writes `id, audio, duration_s, band_khz, text, excluded`. Two values when a clip is left
out: `audio` `""`, `duration_s` `0.0`, `band_khz` `0.0`, `excluded` the reason.

**Manifest row.** One JSON object per line, in this order:

```json
{"id": "clip-1", "audio_path": "C:\\run\\manifests\\clip-1.wav", "text": "merhaba", "language_id": "tr"}
```

Python's `json.dumps` separators (`", "` and `": "`), `ensure_ascii=False`, UTF-8, `\n` per
row, no trailing blank line. `language_id` is always `tr`. `audio_path` is the clip's `audio`
string as the caller sent it. The app sends absolute Windows paths and rewrites them for the
bundle in `kaggle_bundle::bundle_manifests`.

**Manifest rows and split.** A clip with a plain `excluded` reason is dropped. A clip whose
`source` matches a name in `sources` repeats `weight` times, with the ids `<id>`, `<id>-x2`,
`<id>-x3`, … in that order. The rows are then shuffled with `random.Random(0)`, and
`dev_n = int(round(dev_ratio * len(rows)))`. `dev` is the first `dev_n` rows and `train` the
rest.

**Audio steps of `clean_clip`, in order.**

1. Read with `soundfile` as float32, any channel count, then the mean over the channels.
2. If the rate is not 24000, resample with `librosa.resample` (`res_type` `soxr_hq`).
3. Clip test: `mean(|y| > 0.99) > 0.0005` → excluded, reason `The clip is clipped.`
4. High-pass filter: `scipy.signal.butter(4, 70, "hp", fs=24000, output="sos")` and
   `sosfiltfilt`, so a forward and a backward pass, zero phase.
5. RMS envelope: `rms = sqrt(uniform_filter1d(y*y, 0.05*24000)) + 1e-12` in float32, so a
   box window of 1200 samples.
6. Speech level: the median of the RMS frames over 0.02, or the maximum RMS when no frame is
   over 0.02.
7. Gain ceiling: 2.5 of the speech level, but 1.6 for the first 0.6 s, then a straight line
   to 2.5 over the next 0.2 s.
8. Gain: `min(1, ceiling * level / max(rms, 1e-12))`, then the maximum over 30 ms, then
   `1 - that`, then the mean over 20 ms, then `1 - that` again.
9. `out = y * gain`, then scale so the peak is 0.72 (the scale divisor has a floor of 1e-6),
   then cast to float32.
10. Write `<out_dir>/<id>.wav` as 16-bit PCM. The float to integer step is
    `floor(x * 32768)` clamped to `[-32768, 32767]`.
11. `duration_s = round(len(out) / 24000, 2)`.
12. `band_khz = round(median of the 99 % spectral roll-off per frame, 1)`, with `n_fft` 2048,
    hop 1024 and a Hann window, in kHz. It is `0.0` when the clip is shorter than 2048
    samples. It is a report only, never an exclusion reason.

**Audio steps of `hf`, in order.** The same row test as `clean` steps 1 and 2 (a row that
carries an array takes the mean over the channels and resamples when the rate is not 24000),
then `duration_s` and `band_khz` as above, then the WAV write. There is no burst limiter, no
peak normalization and no clip test on this path.

**Length limits and the band limit.** The engine has no length limit: a 0.4 s clip and a
silent clip both pass, with `band_khz` `0.0` for the short one. The engine has no minimum
band. The app shows the band but does not exclude on it. The engine removes no silence on
this path: the silence trim of `audio_prep` belongs to the encoder, not to training data.

**Exclusion reasons.** Exactly two: `The clip is clipped.` and
`The clip could not be read.` (a read error of any kind, including a file that is not audio).

**Adapter folder.** `fetch.py`: `root = data_dir / "models" / repo.replace("/", "__")`,
`allow_patterns = [f"{subfolder}/*"]` or all files, `local_dir = root`. The attempt order is
the subfolder first, then the repo root, so a repo that keeps the adapter at the root also
works. Success is `<root>/<subfolder>/adapter_config.json` on disk, and the route then returns
that folder.

#### P6 gaps (what the Rust port does not do)

| Gap | Reason | Where |
|---|---|---|
| A Hugging Face dataset download (`repo` on the Hub) | It needs the `datasets` library and the Arrow and Parquet readers. The Rust port cleans rows, not the dataset stream. | P5 follow-up: a reader, or the Kaggle path |
| A sample-exact resample for a rate other than 24 kHz | `librosa` resamples with `soxr_hq`. The port uses `jeuvoice_core::audio::resample` (rubato FFT), a different filter. | Both keep the band under 12 kHz. A 48 kHz clip differs in the samples, not in the duration |
| The `sources` weight path in the app | The app's `PrepClip` has no `source` field, so every app row has weight 1. The port keeps the field for the engine's rule. | — |

#### P6 result

**Where the code lives.** `crates/jeuvoice-core/src/train_prep/` (about 1100 lines with
tests): `mod.rs` (the clip path), `sos.rs` (the 70 Hz filter), `band.rs` (the band, with a
radix-2 FFT), `manifest.rs`, `rng.rs` (Python's `random.Random(0)`) and `adapter.rs`. The
manifests are project data: `kaggle_bundle` (also in `jeuvoice-core`) reads them for the
bundle, and the resampler and the audio decoder are in `jeuvoice-core::audio` already.
`jeuvoice-omnivoice` owns `audio_prep`, but that module is the encoder's silence trim, not
this path, and an omnivoice dependency would be a cycle. The silence trim and the 960-sample
crop of `audio_prep` do not belong to `dataprep.clean_clip`: the engine removes no silence
here.

**The app wiring.** `crates/jeuvoice-app/src/train/local_prep.rs` has four calls (`clean`,
`manifest`, `hf`, `fetch_adapter`) that answer the app's own `PrepClip` shape and plain error
strings. No tab changes: the trait and its default bodies stay. **P5's follow-up must** make
the Rust `EngineApi` implementation answer `prep_clean`, `prep_hf`, `prep_manifest` and
`fetch_adapter` with a job that runs these calls, or the Train tab keeps saying "This engine
cannot prepare training data."

**Evidence.** `tools/reference/train_prep_reference.py` runs the engine's own `make_clean_run`,
`make_hf_run` and `make_manifest_run` on seven clips (a voice-like clip, a clip with a burst,
a stereo clip, a silent clip, a 0.4 s clip, a clipped clip and a file that is not audio) and
one dataset folder. `tests/train_prep.rs` compares, on this machine: the cleaned float arrays
and the three steps inside the limiter to 1e-6, the WAV samples exactly, the two manifest
files byte for byte (CRLF included, because the engine opens them in text mode) and the
Hugging Face clip rows exactly. The plain suite makes its own clips, so it runs without the
reference files.

**A measured gap.** A clip that is not 24 kHz cannot match the engine sample for sample:
`librosa.resample` uses `soxr_hq` and the port uses the rubato FFT of `jeuvoice_core::audio`.
The reference clips are 24 kHz, where the two paths are identical.

### P7. Setup and packaging

`setup/steps.rs` installs Python, a venv and the locked packages on the first start, 10 to 15
minutes. P7 removes those steps and the `python-3.12` archive from the bundle. The CUDA and
cuBLAS DLLs stay. The macOS build stays unsupported: the Rust path needs CUDA.

#### P7 result: the base model download (2026-11-30)

**The file list.** The Rust loaders open exactly four files of `k2-fsa/OmniVoice`, and no
other file of the repo. The sizes come from the Hub API at revision `3fc979d` (2026-11-30):

| File | Bytes | Opened by |
|---|---|---|
| `config.json` | 2,238 | `OmniVoiceConfig::from_file` (`service.rs:69`) |
| `tokenizer.json` | 11,423,986 | `Bpe::load` (`service.rs:71`) |
| `model.safetensors` | 2,450,344,112 (2.45 GB) | `TensorIndex::open` in `OmniVoiceWeights::load` |
| `audio_tokenizer/model.safetensors` | 805,665,628 (0.81 GB) | `AudioWeights::load` and `EncoderWeights::load` |
| **total** | **3,267,435,964 (3.27 GB)** | |

`audio_tokenizer/config.json` stays out: no Rust loader reads it, because the frame rate is a
constant of `chunk.rs`. The `.gitattributes`, the READMEs and the LICENSE stay out too.

**Where it is written.** `<cache>/models--k2-fsa--OmniVoice/snapshots/<sha>/<path>`, where
`<cache>` is `%USERPROFILE%\.cache\huggingface\hub`, the folder `model_dir` already reads. The
files are plain copies, not links to a `blobs/` folder.

**The downloader.** `crates/jeuvoice-core/src/model_download.rs`, a top-level module and not a
part of `train_prep`: the base model belongs to the runtime voice, not to the training data.
It uses the `Hub` trait of `train_prep/adapter.rs`, so one ureq agent and one seam serve both
downloads, and a test gives a fake. `Hub` gains `snapshot` (the revision and the sizes, from
`/api/models/<repo>?blobs=true`) and `open_file` (one file from a byte offset, with the
`Range: bytes=<len>-` header).

- **Resume.** The download writes `<dest>.part`. The next run asks for the bytes after the
  part's length and accepts 206. A 200 on a range request means the server ignored the range,
  so the part is cut to zero and written again from byte 0.
- **Size check.** The part must equal the Hub's size, else it is removed and the step fails
  with the name and the two sizes. Only then does a rename make the final file.
- **Disk check.** Before the first byte: the model total plus 10% against the free space of
  the cache disk. An unreadable probe never blocks. The message names the GB and the drive.
- **Skip.** `JEUVOICE_OMNIVOICE_MODEL` that holds a complete folder wins. Then a complete
  snapshot in the cache wins. Both make no request at all.
- **Errors.** A 401/403 is the token sentence, a 404 the repo sentence, and a network failure
  "The voice model could not be downloaded. Check the connection and try again." A failed first
  request leaves no `.part` file, because the request comes before the file is made.

**The setup step.** `SetupStep::DownloadModels` runs after the disk and graphics card checks.
The bar goes from 0.10 to 0.98 and the text under it names the current file and its MB. The
view lists three steps. `SetupRequest` carries a `ModelSetup` with the cache root and a
`Box<dyn Hub + Send + Sync>`, so `setup/tests.rs` gives a fake. A build without `cuda-kernels`
stops at `Unavailable` and downloads nothing.

**What still downloads elsewhere.** The LoRA adapter (Voice and Voices tabs, on the first
render, through `fetch_adapter` in the app data folder) and the Whisper `large-v3-turbo` model
(Transcribe tab, on the first transcription, about 1.6 GB). The Python engine, when it is the
fallback, downloads its own copies, since it reads the same cache.

**The tests.** The plain suite runs 12 tests, eleven with a fake hub and one against a loopback
server, and no network. The ignored test `downloads_the_base_model_from_hugging_face` ran on
2026-11-30: the four files came down from the live Hub in 250.45 s (13 MB/s) and every size
matched the table above. The setup tests add `setup_downloads_the_voice_model_once`.

### P8. Long-text chunking

The engine renders a long part in pieces and joins them. Work package WP-6 ports the rule. The
source is `engine/.venv/Lib/site-packages/omnivoice/models/omnivoice.py` and the two helpers in
`omnivoice/utils/`. The line numbers below are from the installed 0.3 version on 2026-11-30.

**The two settings.** `OmniVoiceGenerationConfig` (`omnivoice.py:186` and `:187`):

```python
audio_chunk_duration: float = 15.0
audio_chunk_threshold: float = 30.0
```

A part becomes chunks only when its estimated frames pass the threshold (`get_indices`, `:210`):

```python
threshold = int(config.audio_chunk_threshold * frame_rate)
short_idx = [i for i, l in enumerate(self.target_lens) if l <= threshold]
long_idx = [i for i, l in enumerate(self.target_lens) if l > threshold]
```

The frame rate is 25, so 30 s is 750 frames and a part of 750 frames or less takes the plain
path. `generate` sends the short items to `_generate_iterative` and the long items to
`_generate_chunked` (`:698` to `:714`).

**The split point in the text.** The engine turns the 15 s into a character count with the
part's own pace (`_generate_chunked`, `:932` to `:940`):

```python
avg_tokens_per_char = task.target_lens[i] / len(task.texts[i])
text_chunk_len = int(
    gen_config.audio_chunk_duration
    * self.audio_tokenizer.config.frame_rate
    / avg_tokens_per_char
)
chunks = chunk_text_punctuation(text=task.texts[i], chunk_len=text_chunk_len, min_chunk_len=3)
```

`len(task.texts[i])` counts characters, the same number of characters that `Rust` counts with
`text.chars().count()`. `chunk_text_punctuation` (`utils/text.py:125`) then works in four steps:

1. It splits after one of `.,;:!?` and their fullwidth forms (`SPLIT_PUNCTUATION`,
   `utils/text.py:35`). A `.` does not split when the last word is in `ABBREVIATIONS`
   (`utils/text.py:68`, for example `Dr.` and `e.g.`).
2. A punctuation mark or a closing mark (`CLOSING_MARKS`, `utils/text.py:36`) at the start of a
   new sentence goes back to the previous sentence.
3. It merges whole sentences while `len(current_chunk) + len(sentence) <= chunk_len`. A sentence
   longer than `chunk_len` makes a chunk of its own: the rule never cuts inside a sentence.
4. A chunk under 3 characters joins its neighbour. The result is
   `"".join(chunk).strip()`.

The consequence: a part can split at a comma, and a part with no punctuation at all becomes one
chunk even at 60 s. The engine accepts both.

**The order.** `_generate_chunked` builds `all_chunks[i]` in text order and appends
`chunk_results[idx].append(gen_tokens[j])` for `ci` 0, 1, 2 and so on, so the list is in text
order. With `batch_size` 1 the loop runs one chunk at a time.

**The prompt and the reference text.** `_generate_chunked` asserts that every item has a
reference or none does. With a prompt, every chunk gets the same `ref_audio_tokens[i]`,
`ref_texts[i]`, `ref_rms[i]`, language, instruct and speed, so every chunk is cloned from the
same clip:

```python
for ci in range(max_num_chunks):
    indices = [i for i in range(task.batch_size) if ci < len(all_chunks[i])]
    _run_batch(indices, texts=[all_chunks[i][ci] for i in indices],
        ref_audios=[task.ref_audio_tokens[i] for i in indices],
        ref_texts=[task.ref_texts[i] for i in indices])
```

Without a prompt, chunk 0 renders with `ref_audios=[None]` and `ref_texts=[None]`. Every later
chunk uses chunk 0's **tokens** as its reference audio and chunk 0's **text** as its reference
text (`first_chunk_map`, `:1008`).

**The length of each chunk.** `_run_batch` estimates every chunk on its own
(`_estimate_target_tokens(chunk_text, ref_text, ref_frames, speed)`), so the pieces are not
fixed fractions of the part's estimate.

**The seed.** There is no seed per chunk. The caller sets the stream once before the render
(`torch.manual_seed(seed)` in `tools/reference/compare_voice_reference.py`, `render`, and in the
app job), and every chunk draws from the same global torch stream in chunk order. A reseed
between chunks would break the engine's sequence.

**The join.** The tokens stay apart until the decode (`_decode_and_post_process`, `:850`):

```python
if isinstance(tokens, list):
    chunk_audios = [self.audio_tokenizer.decode(...) for t in tokens]
    audio_waveform = cross_fade_chunks(chunk_audios, self.sampling_rate)
```

`cross_fade_chunks` (`utils/audio.py:301`) uses `silence_duration=0.3`: `total_n = 7200`,
`fade_n = total_n // 3 = 2400` and `silence_n = 2400`. For every chunk after the first it

- multiplies the last 2400 samples of the wave so far by `linspace(1, 0, 2400)`,
- appends 2400 zero samples (0.1 s),
- multiplies the first 2400 samples of the new chunk by `linspace(0, 1, 2400)`.

The chunks do not overlap: the fade shortens each side of a 0.1 s silent gap. The post-process
runs **once** on the joined wave, with `ref_rms`, not on each chunk (`:867`).

**The Rust side (WP-6).** `crates/jeuvoice-omnivoice/src/chunk.rs` holds the rule: the two
settings, `needs_chunking` (750 frames), `text_chunk_len`, `split_text` (the four steps of
`chunk_text_punctuation` with `min_chunk_len` 3) and `cross_fade` (the numpy arithmetic in f32).
The split lives in its own file and not in `parts.rs` because `parts.rs` is the engine's
paragraph and sentence pipeline, and chunking is a second split inside one finished part with
audio rules attached. `service::Voice::render` asks `needs_chunking` first. A short part runs
today's code unchanged. A long part renders each chunk with the same prompt, continues the seed
as `seed + chunk index` (Rust seeds every decode call, and torch's Philox stream cannot be
reproduced), joins the decoded chunks with `cross_fade`, and applies one post-process. The
cancel check runs between two chunks as it does between two parts.

#### P8 result

**Where the code lives.** `crates/jeuvoice-omnivoice/src/chunk.rs` holds the rule and the join,
with 13 plain tests. `service.rs` has the `render` branch and `chunk_tokens_with`. The ignored
pair is in `tests/service.rs`, the script is `tests/data/long_script.json`, and the engine side is
`tools/reference/chunk_reference.py`.

**The split.** The long script (562 characters, 1005 frames) gives `chunk_len` 209 and the same
three chunks as the engine, character for character. Chunk 0 ends at a comma. The per-chunk frame
estimates are equal too: 351, 336 and 316 against the engine's 351, 336 and 316.

**The measurement** (seed 42, rule A2): the Rust wave is 40.09 s at RMS −18.80 dBFS, and the
engine's wave is 40.19 s at −18.15 dBFS. That is −0.25 percent of the duration and −0.65 dB of the
level, inside the 5 percent and 1 dB limits. The crest factor is 8.71 against 8.09, the same
direction that WP-5 measures on the short scripts. The render takes 11.54 s for 40 s of audio.

**A short part is unchanged.** The 193 frame fixture gives the same wave from `render` and from
`render_tokens` plus `wave_from_tokens`, sample for sample. A part at or under 750 frames runs
today's code with no new step.

**The one difference.** The engine seeds torch once per render, so its chunks draw from one RNG
stream. Rust seeds every decode call, so chunk k takes `seed + k`. Torch's Philox stream cannot be
reproduced, so the comparison runs at the audio level for that reason.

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
