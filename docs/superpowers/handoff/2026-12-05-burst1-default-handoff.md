# Handoff: the combined tr3+burst1 adapter as the default voice

Date: 2026-12-05. Branch: `burst1-default`, made from `main` at `66e6a20`.

This branch makes the combined adapter the built-in Turkish preset. It reads the adapter from
a local folder at strength 1.0. tr3 at 1.15 stays a selectable preset.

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
`AdapterRef::Local { dir: BURST1_ADAPTER_DIR }` with `adapter_scale` 1.0. The constants are
`BURST1_ADAPTER_DIR` and `BURST1_ADAPTER_SCALE`. `AdapterRef::Local` already goes through
`resolve_adapter`, so the app reads the folder as-is. `Settings.local_adapter_dir` still wins.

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

## 4. Upload (the user runs this)

The adapter is not on Hugging Face yet. The exact command:

```powershell
hf upload emirbakid/jeuvoice-omnivoice-tr3-burst1 "D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3_burst1" . --repo-type model --private
```

After the upload, one small change makes the default portable: point `default_preset()` and
`assets/presets/Sami/preset.json` at
`AdapterRef::HfRepo { repo: "emirbakid/jeuvoice-omnivoice-tr3-burst1", subfolder: "" }`, add
the repo constant, and keep `adapter_scale` 1.0. The engine then downloads it on the first
render through `resolve_adapter` like tr3.

## 5. Limits

- The default preset holds an absolute local path. It works on this machine only. A different
  machine gets the plain "adapter folder is missing" error until the Hugging Face upload and
  the preset switch above.
- tr3 is a private repo and needs the Hugging Face token, as before.
- The combined adapter keeps fp16 merge rounding differences against the old two-step path.
  The Whisper transcript was identical on 5 test sentences, but the waveforms were not: the
  codebook sampler picks different tokens at near ties (waveform correlation 0.26-0.95, mel
  spectrogram correlation 0.88-0.99). See section 2 of
  `D:\MLProjelerim\tts_lab\docs\stabilite_on_arastirma.md` history or the tts_lab
  `outputs/compare/exactness.json`.
