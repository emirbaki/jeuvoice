# Handoff: the combined tr3+burst1 adapter as the default voice

Date: 2026-12-05. Branch: `burst1-default`, made from `main` at `66e6a20`.

This branch makes the combined adapter the built-in Turkish preset. It reads the adapter from
the private Hugging Face repo at strength 1.0 (section 6). tr3 at 1.15 stays a selectable
preset.

## 1. The adapter

`D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3_burst1` is one standard PEFT LoRA folder. It
equals tr3 at 1.15 followed by burst1 at 1.0:

- rank concatenation per target module: `A = [A_tr3; A_burst]`, `B = [B_tr3 * 2.3, B_burst * 2.0]`
- `r = 48`, `lora_alpha = 48`, so PEFT scales the delta by 1.0
- `modules_to_save` (`audio_embeddings`, `audio_heads`) is the tr3 table at 1.15
- `render_defaults.json`: `lora_scale` 1.0, `tr_rate` 7.55

The CPU check found a worst max abs difference of 8.9e-8 between the combined delta and
tr3@1.15 + burst1@1.0 over layers 0, 13 and 27. The tables match exactly.

## 2. The preset

`jeuvoice_core::preset::default_preset()` and `assets/presets/Sami/preset.json` now name
`AdapterRef::HfRepo { repo: BURST1_ADAPTER_REPO, subfolder: "" }` with `adapter_scale` 1.0.
The constants are `BURST1_ADAPTER_REPO` and `BURST1_ADAPTER_SCALE`. `AdapterRef::HfRepo` goes
through `resolve_adapter`, so the app downloads the folder like tr3. `Settings.local_adapter_dir`
still wins for a developer.

`assets/presets/tr3/preset.json` is new: the same reference clip, the tr3 Hugging Face repo
(`emirbakid/jeuvoice-omnivoice-tr3`) and `adapter_scale` 1.15. `install_default_presets` copies
it on the next start if the folder is missing. An existing `Sami` folder is never overwritten,
so a user who already has Sami keeps the old preset until they delete it or pick tr3.

Tests updated: `crates/jeuvoice-core/tests/preset.rs`,
`crates/jeuvoice-app/src/services/models.rs`, `crates/jeuvoice-app/src/voice/preset_editor.rs`.
`DEFAULT_ADAPTER_SCALE` stays 1.15: it is the tr3 strength, still used by the tr3 preset and
the inpaint fixtures.

## 3. What was run

```powershell
cd D:\MLProjelerim\jeuvoice
$env:CARGO_BUILD_JOBS = "4"
scripts\cargo.cmd test -p jeuvoice-core -p jeuvoice-app
```

All tests passed (282 unit tests in the app, then every core test binary; 0 failed).

One real render through the engine path, with the combined adapter:

```powershell
scripts\cargo.cmd oxide build -- --features cuda-kernels -p jeuvoice-omnivoice --release `
    --example render_tokens --example render_wav
$env:JEUVOICE_OMNIVOICE_ADAPTER_DIR = "D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3_burst1"
$env:JEUVOICE_ADAPTER_SCALE = "1.0"
target\release\examples\render_tokens.exe s1 out\burst1_engine\s1.bin det
target\release\examples\render_wav.exe out\burst1_engine\s1.bin out\burst1_engine\s1.wav
```

The engine loaded the adapter in 13.94 s (`check_adapter` accepted `r = 48` and both tables),
rendered 214 frames (8.6 s of audio), and decoded `out\burst1_engine\s1.wav` (8.55 s).

## 4. Upload (the user ran this; the preset now uses the repo)

The user uploaded the adapter to `emirbakid/jeuvoice-omnivoice-tr3-burst1` on 2026-12-05. The
command for the record:

```powershell
hf upload emirbakid/jeuvoice-omnivoice-tr3-burst1 "D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3_burst1" . --repo-type model --private
```

After the upload, the default preset points at
`AdapterRef::HfRepo { repo: BURST1_ADAPTER_REPO, subfolder: "" }` and keeps `adapter_scale`
1.0. The engine downloads it on the first render through `resolve_adapter` like tr3.

## 5. Limits

- The default preset downloads from a private repo. A clean profile needs the Hugging Face
  token for the first render, as tr3 does.
- tr3 is a private repo and needs the Hugging Face token, as before.
- The combined adapter keeps fp16 merge rounding differences against the old two-step path.
  The Whisper transcript was identical on 5 test sentences, but the waveforms were not: the
  codebook sampler picks different tokens at near ties (waveform correlation 0.26-0.95, mel
  spectrogram correlation 0.88-0.99). See section 2 of
  `D:\MLProjelerim\tts_lab\docs\stabilite_on_arastirma.md` history or the tts_lab
  `outputs/compare/exactness.json`.

## 6. Hugging Face source (2026-12-05, commit 44b0df0)

The user uploaded the combined adapter as the private repo
`emirbakid/jeuvoice-omnivoice-tr3-burst1`. The default preset now names
`AdapterRef::HfRepo { repo: BURST1_ADAPTER_REPO, subfolder: "" }`, the same way the tr3 preset
does. `BURST1_ADAPTER_DIR` is gone; `BURST1_ADAPTER_REPO` is the constant. The shipped
`assets/presets/Sami/preset.json` matches. The engine downloads the adapter on the first
render through `resolve_adapter`. The local folder is no longer part of the app.

The repo is private, so the first render needs the Hugging Face token, as tr3 does.

## 7. Pronunciation dictionary (2026-12-05)

The written script stays as the user typed it. Only the text sent to the engine changes.

**New module.** `jeuvoice_core::pronounce` holds the three layers in order:

1. the project's user dictionary (`Terms::pronounce`),
2. the built-in foreign name table,
3. the circumflex restore.

`jeuvoice_omnivoice::parts::plan_parts_pron` applies them to each written sentence before the
clean, so the engine path, retakes and inpaint all use the same text. `plan_parts` keeps its
old signature and calls the new function with an empty dictionary.

**Circumflex restore.** `veri/kokler.txt` and the `sapka.py` long-vowel list give 325
`plain -> circumflex` forms, including the folded ASCII spellings `dukkan` and `ruzgar`.
`dükkanda` gives `dükkânda`; the suffix stays. A longer word that
only starts with a root stays alone (`mekanizma`). The seven homophone pairs
(`hala/hâlâ`, `kar/kâr`, `kanun/kânun`, `ala/âlâ`, `hal/hâl`, `adet/âdet`, `alem/âlem`) are
not changed; the panel asks the user.

**Foreign flag.** A word is flagged on q/w/x, on `th sh ch ee oo gh ck ph`, on a final e after
a borrowed onset cluster, or on a capital letter away from a sentence start when the Turkish
word list does not know the word. The list is `kokler`, `ozel`, `adlar` and the tr3 corpus
`top_words` (22,253 words). Inflected words are checked through their suffix-stripped root.

**Suggestions.** The built-in table holds the ten user-approved forms (Stonehenge -> Stonhenç,
Shakespeare -> Şekspir, ... Beethoven -> Betovın, Notre Dame -> Notır Dam). An unknown word gets
the English letter rules and is marked unconfirmed: it is not applied until the user accepts
it.

**UI.** The Voice tab has a Pronunciation panel. It shows the automatic circumflex forms, the
homophone choices, the foreign flags with Accept/Edit, and the editable word -> spoken list
(Add, Edit, Remove). The dictionary is saved in the project (`project.json`).

**Data licence.** `crates/jeuvoice-core/data/README.md` keeps the note: `turkce_vurgu` code is
MIT, its `veri/` files are Vikisözlük, CC BY-SA 4.0. The generator is
`tts_lab/scripts/build_pron_data.py`.

### Tests and the render check

```powershell
cd D:\MLProjelerim\jeuvoice
$env:CARGO_BUILD_JOBS = "4"
scripts\cargo.cmd test -p jeuvoice-core -p jeuvoice-app -p jeuvoice-omnivoice
```

- 285 app unit tests pass, 0 failed.
- The new core integration test checks 200 ordinary Turkish sentences from
  `tts_lab/data/scripts/*.txt`: **0 false foreign flags**.
- The engine-path unit check gives `"betovının hikâyesi"` (the pronunciation layer itself gives
  `Betovın'ın hikâyesi`; the existing clean lowercases and drops the Turkish apostrophe).
- The real render test `pron_render` passed on the combined adapter: 26 frames, 1.0 s, the
  engine text `betovının hikâyesi`, the WAV in `target/pron_render/beethoven.wav`.

### What the user should try

1. Paste `Beethoven'ın hikayesi` in the Voice tab. The panel shows Beethoven as foreign and
   hikayesi as a circumflex form. Press Accept on Beethoven, then Generate. The text field keeps
   the original spelling.
2. Listen to the take. The engine should say "Betovın'ın hikâyesi" (the model reads the
   lowercased, apostrophe-free form).
3. Try a homophone: write `Bu hala güzel.` and pick "Şapkalıyı kullan" for `hâlâ`, or keep it
   plain.
4. Edit a suggested form, or add `Versailles -> Versay` by hand, then Generate again. Change a
   dictionary entry and Generate to hear the difference; the old take is not re-rendered.
5. Check that the default Sami preset downloads the adapter once on a clean profile and that
   tr3 at 1.15 still works.

The false-flag fixture deliberately leaves out sentences that talk about foreign people and
places: those flags are true positives, not false ones.
