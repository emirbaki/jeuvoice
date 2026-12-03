# Handoff: the adapter strength and the tr3 adapter

Date: 2026-12-03. Branch: `tr3-switch`, made from `inpaint`.

This branch adds the LoRA strength of a preset and moves the built-in voice from the tr2
adapter to the tr3 adapter. Read `AGENTS.md` first.

## 1. The adapter strength (K1)

**The math.** A preset has `adapter_scale: Option<f32>`, `None` reads as 1.0. Every adapted
weight becomes `base + strength · (fine-tuned − base)`.

- A LoRA layer gets the strength through its factor: `W + (alpha / r) · strength · B · A`.
- A `modules_to_save` table (`audio_embeddings`, `audio_heads`) has no low-rank delta, so it is
  interpolated: `base + strength · (trained − base)`.

Strength 1.0 gives exactly the weights of the merge before this branch, bit for bit. Strength
0.0 gives the base model, and 2.0 doubles the delta. Source of the feature: tts_lab,
`scripts/try_omnivoice.py`, `load_scaled_adapter`.

**The code.** `jeuvoice_omnivoice::lora` has `AdapterScale` (`factor`, `strength`),
`interpolate_into` and `merge_into`. `OmniVoiceWeights::load_with_scale(gpu, model_dir,
adapter, strength, cfg)` applies both; `OmniVoiceWeights::load` calls it at strength 1.0, so
its signature and every existing caller stay the same. `Preset::adapter_strength()` reads the
field with the 1.0 default. Old preset files load with `None`, so the adapter applies as
trained.

**What is still open: the app does not pass the strength to the engine.** This branch does not
edit `crates/jeuvoice-omnivoice/src/service.rs` (another worker owns it), and that file is the
one place the chain breaks. To finish the feature:

1. `service.rs`: add `pub fn load_with_scale(model_dir: &Path, adapter: Option<&Path>,
   adapter_scale: f32) -> Result<Voice>` next to `Voice::load`, with the same body as
   `Voice::load` but `OmniVoiceWeights::load_with_scale(&gpu, model_dir, adapter,
   adapter_scale, &cfg)`. Make `Voice::load` call it with 1.0, or add the parameter to
   `Voice::load` and update the three callers (`services/local_engine.rs`,
   `examples/compare_voice.rs`, `examples/no_prompt.rs`).
2. `services/engine_api.rs`: `EngineApi::load(&self, model: &str, adapter_dir: Option<&str>,
   adapter_scale: f32, device: &str)`; update `FakeEngineApi` and every test spy.
3. `services/local_engine.rs`: carry the scale in `Command::Load` and pass it to
   `Voice::load_with_scale`.
4. `voice/state.rs` (three `api.load(...)` calls) and `voice/preset_editor.rs`
   (`load_model`): pass `preset.adapter_strength()`.

Until then a tr3 render in the app runs at strength 1.0. The developer examples read the
strength already: `render_tokens` takes `JEUVOICE_ADAPTER_SCALE` (and
`JEUVOICE_OMNIVOICE_ADAPTER_DIR`).

## 2. The tr3 switch (K2)

**The default.** `jeuvoice_core::preset::default_preset()` and `assets/presets/Sami/preset.json`
name `emirbakid/jeuvoice-omnivoice-tr3`, with an empty subfolder (the files sit at the repo
root) and `adapter_scale` 1.15, the strength the user picked by ear on 2026-12-02. The
constants are `DEFAULT_ADAPTER_REPO`, `REPO_ROOT`, `DEFAULT_ADAPTER_SCALE`.

**The subfolder.** The tr2 preset says `checkpoint-6000`, but the tr2 files are at the repo
root as well. `train_prep::fetch_adapter_with` already tries the subfolder and then the root,
and an empty subfolder means the root at the first try. `train/model_step.rs` no longer adds a
trailing slash to the label of a root adapter.

**tr2 stays loadable.** A preset or project that names `emirbakid/jeuvoice-omnivoice-tr2` with
`checkpoint-6000` still resolves: the download falls back to the root. The criteria fixtures
keep tr2 (`tests/data/noprompt_vectors.json`, `tests/index.rs`,
`examples/no_prompt.rs`, `examples/compare_voice.rs`, `scripts/compare-voice.ps1`,
`tools/reference/`).

**The local folder helper.** `jeuvoice_omnivoice::paths::adapter_dir` looks for the tr3 folder
first, then the tr2 folder (its `checkpoint-6000` subfolder or the root), so an install from
before this branch keeps working. `adapter_dir_of(models, dir_name)` names one repo.

**The recipe.** `assets/recipes/tr3.json` is the tr2 mix plus `my_voice_tr3_a8` (873 narrator
clips, doubled) at 10,000 steps. The Train tab has a second header button, "How tr3 was
made", and the recipe page fills the data step from the recipe it shows. `Train like ...` calls
`TrainData::train_like(name)`, which replaces `train_like_tr2`.

**The download.** The tr3 repo is private and needs the Hugging Face token, as tr2 did. Setup
downloads the base model only; the adapter comes down on the first render through
`resolve_adapter` → `EngineApi::fetch_adapter`. The new tests use a fake hub, so no test uses
the network.

## 3. Tests

- `jeuvoice-omnivoice/tests/lora.rs`: strength 1.0 equals today's merge, strength 0 gives the
  base, strength 2 doubles the delta, the table interpolation, and an `#[ignore]` test of a
  real tr3 table through `JEUVOICE_TR3_ADAPTER` (default
  `D:\MLProjelerim\tts_lab\outputs\omnivoice_tr3\checkpoint-10000`).
- `jeuvoice-core/tests/preset.rs`: the default preset is tr3 at 1.15, the shipped Sami asset
  matches, a tr2 preset still loads, an old file reads 1.0.
- `jeuvoice-omnivoice/tests/config.rs`: the tr3 folder wins, an old tr2 install still resolves.
- `jeuvoice-app/src/services/models.rs`: the default preset downloads tr3 at the repo root; a
  tr2 preset still resolves to its subfolder.
- `jeuvoice-core/tests/train.rs`: the tr3 recipe holds the tr2 mix plus the narrator folder.
