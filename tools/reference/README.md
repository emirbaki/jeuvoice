# Reference tensors

This tool is for developers only. It never ships, and the app never calls it.

The Rust GPU tests compare each kernel and each encoder layer with values from PyTorch. This folder writes those values.

## Make the Whisper reference files

Run from the repo root. The first run downloads `openai/whisper-large-v3-turbo` from Hugging Face (about 1.6 GB).

1. Write the 16 kHz samples, as the app gives them to Whisper:

   ```powershell
   cargo run -p jeuvoice-whisper --example dump_samples -- D:\MLProjelerim\tts_lab\data\ref\my_voice.ogg target\reference\whisper\my_voice.f32
   ```

2. Write the reference tensors:

   ```powershell
   engine\.venv\Scripts\python.exe -I tools\reference\whisper_reference.py target\reference\whisper\my_voice.f32 target\reference\whisper\my_voice.safetensors
   ```

3. Do the same for `my_voice2.mp4` and `sesim\ses_001_0007.wav`.

The files go to `target\reference\whisper\` and are not committed.

## Keys

| Key | Shape | Content |
|---|---|---|
| `samples` | `[n]` | the input samples |
| `mel` | `[128, 3000]` | `WhisperFeatureExtractor` output of the first 30 s window |
| `conv1`, `conv2` | `[1280, 3000]`, `[1280, 1500]` | after GELU |
| `embed` | `[1500, 1280]` | after the positional embedding |
| `block_00`, `block_15`, `block_31` | `[1500, 1280]` | hidden states after those blocks |
| `ln_post` | `[1500, 1280]` | the encoder output |

## Make the Whisper decoder reference files

The decoder test feeds the PyTorch encoder output into the Rust decoder, so it checks the decoder alone. Use a clip shorter than 30 s: the Hugging Face feature extractor normalizes each 30 s window, whisper.cpp the whole file.

1. Write the samples (step 1 above) and the whisper-rs fixture:

   ```powershell
   scripts\cargo.cmd run -p jeuvoice-whisper --release --example dump_whisper_rs -- D:\MLProjelerim\tts_lab\data\ref\my_voice.ogg target\reference\whisper\my_voice.rs.json
   ```

2. Write the decoder reference:

   ```powershell
   engine\.venv\Scripts\python.exe -I tools\reference\whisper_decoder_reference.py target\reference\whisper\my_voice.f32 target\reference\whisper\my_voice.rs.json target\reference\whisper\my_voice.decoder.safetensors
   ```

3. Do the same for `sesim\ses_001_0007.wav`.

| Key | Shape | Content |
|---|---|---|
| `steps`, `dtw_tokens` | `[T]`, `[Td]` int64 | the teacher-forced token lists |
| `enc_out` | `[1500, 1280]` | the fp32 encoder output |
| `logits32`, `logits16` | `[T - 2, 51866]` | the logits after each token from the third on |
| `align32`, `align16` | `[6, Td, 1500]` | the cross-attention softmax of the 6 alignment heads |

## Make the OmniVoice reference files (Phase 2)

The model files are already on this machine: the `k2-fsa/OmniVoice` snapshot in the Hugging Face cache and the LoRA adapter in the app data folder. Nothing is downloaded.

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\omnivoice_reference.py --adapter "$env:APPDATA\Jeu\JeuVoice\data\models\emirbakid__jeuvoice-omnivoice-tr2"
```

It reads `tools\reference\omnivoice_scripts.json` (3 Turkish scripts, the 8 s voice prompt `target\reference\omnivoice\prompt8.wav` and its transcript) and writes into `target\reference\omnivoice\`, which is not committed:

| File | Content |
|---|---|
| `<id>.det.npz` | the deterministic tokens `[8, T]`, the prompt frames `[8, T_ref]`, the text, the language, the target length |
| `<id>.product.npz` | the same from the product mode (`position_temperature` 5.0) |
| `<id>.taps.safetensors` | `embed` and `hidden_00` … `hidden_27` `[T, 1024]` f32 of the first pass, `cond_logits_00` / `uncond_logits_00` `[8, T_target, 1025]`, `conf00` / `pick00` `[8, T_target]`, `order00` with the first step's top-k target positions and `topk00` `[8, T_target, 103]` with the first step's top token ids |

The tool captures taps for the first script unless `--taps-script` selects others. The quality gate needs s1, s2 and s3. Generate the missing ones in fp16 and f32:

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\omnivoice_reference.py --adapter "$env:APPDATA\Jeu\JeuVoice\data\models\emirbakid__jeuvoice-omnivoice-tr2" --skip-product --taps-script s2,s3
engine\.venv\Scripts\python.exe -I tools\reference\omnivoice_reference.py --adapter "$env:APPDATA\Jeu\JeuVoice\data\models\emirbakid__jeuvoice-omnivoice-tr2" --out target\reference\omnivoice\f32 --dtype fp32 --skip-product --taps-script s2,s3
```

The deterministic mode (`position_temperature` 0, `class_temperature` 0) repeats exactly. The product mode does not: the Gumbel noise on the position score changes which positions are unmasked first, and the tokens differ on almost every position. Compare the product mode by frame count only.

The engine baseline, stage by stage, with the peak VRAM of the card:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\tts-baseline.ps1
```

The audio tokenizer runs on the CPU, as in the engine. With it on the GPU beside the model the 4 GB card thrashes and one render takes 202 s instead of 6 s. A voice prompt longer than about 10 s has the same effect (the model recommends 3 to 10 s).

## Make the audio decoder reference files (Phase 3)

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\audio_decoder_reference.py
engine\.venv\Scripts\python.exe -I tools\reference\audio_decoder_reference.py --device cuda
```

The tool reads `target\reference\omnivoice\s1.det.npz` and writes `target\reference\omnivoice\audio\s1.decoder.f32.safetensors` and `s1.decoder.fp16.safetensors`. The f32 file holds `tokens`, `rvq` `[1,1024,T]`, `fc2` `[1,256,T]`, `conv1`, each block and residual unit output, `snake1`, `conv2` and `wave` `[1,1,960·T]`. The f32 file is the reference. The engine decodes on the CPU in fp32 because its fp16 snake activation overflows and the fp16 waveform is NaN from block 0. Use the fp16 file for diagnosis only.

## Make the audio encoder reference file (Phase 4)

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\audio_encoder_reference.py
```

The tool reads `target\reference\omnivoice\prompt8.wav` and follows `create_voice_clone_prompt`: 24 kHz load, RMS check, silence trim and crop to whole 960-sample frames. It writes `target\reference\omnivoice\audio\s1.encoder.f32.safetensors` with `wave` `[1,178560]`, `semantic_features` `[1,186,768]`, `encoder_semantic` `[1,768,186]`, `acoustic_encoder` `[1,256,186]`, `fc` `[1,186,1024]` and `codes` `[8,186]`. The `codes` tensor equals the `prompt_tokens` of the Phase 2 npz files. There is no fp16 encoder fixture: HuBERT keeps F32 weights in this build.

## Make the training data prep reference (Phase 5, P6)

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\train_prep_reference.py
```

It makes a seven-clip set in `target\reference\omnivoice\train\clips\` (a voice-like clip, a clip with a burst, a stereo clip, a silent clip, a 0.4 s clip, a clipped clip and a text file with a `.wav` name), runs the engine's `make_clean_run` on it, then `make_hf_run` on a small dataset folder that needs no download, then `make_manifest_run`. It writes into `target\reference\omnivoice\train\`:

| Path | Content |
|---|---|
| `clips.json` | the clip list: `id`, `path`, `text`, `source` |
| `engine\<id>.wav`, `engine\results.json` | the engine's cleaned WAVs and clip dicts |
| `engine\float\<id>.in.f32`, `.hp.f32`, `.rms.f32`, `.gain.f32`, `.f32` | the engine's loaded clip and the steps inside `limit_bursts`, raw float32 |
| `hf\<n:05>.f32`, `hf\rows.json` | the samples, rate and text of each dataset row |
| `hf\<id>.wav`, `hf\results.json` | the engine's `make_hf_run` output |
| `manifest\input.json`, `manifest\train.jsonl`, `manifest\dev.jsonl` | the manifest call and its two files |

`crates\jeuvoice-core\tests\train_prep.rs` reads these files. Run the comparison with:

```powershell
scripts\cargo.cmd test -p jeuvoice-core --test train_prep -- --include-ignored
```

## The long-text chunking reference (Phase 5, P8)

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\chunk_reference.py
```

It reads `crates\jeuvoice-omnivoice\tests\data\long_script.json` (562 characters, 1005 frames) and
the reference voice from `omnivoice_scripts.json`. It renders the script through the engine's own
chunked path and writes `target\compare\voice\chunk_long.wav` and `chunk_long.json`. The JSON holds
`chunk_len`, the chunk texts, the frames and the seconds of every chunk, and the level of the wave.
`crates\jeuvoice-omnivoice\tests\service.rs` compares the Rust side against it:

```powershell
scripts\cargo.cmd oxide test -- -p jeuvoice-omnivoice --features cuda-kernels --release --test service -- --ignored --nocapture --test-threads 1
```

Without the model, the tool prints a skip message, writes the JSON with `"skipped": true` and
exits 0, so the rest of the measurement still runs.

## The style instruction vectors (Phase 5, WP-7)

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\instruct_reference.py
```

It calls the engine's `_resolve_instruct` on 29 cases: the English and Chinese items, the case
and separator fixes, the translation to the text's language, the dialect and accent rules, and
the errors. It writes `crates\jeuvoice-omnivoice\tests\data\instruct_vectors.json`, which is
committed. `crates\jeuvoice-omnivoice\tests\instruct.rs` reads it and needs no GPU:

```powershell
scripts\cargo.cmd test -p jeuvoice-omnivoice --test instruct
```

## The pitch reference (Phase 5, P4)

```powershell
engine\.venv\Scripts\python.exe -I tools\reference\pitch_reference.py
```

It shifts a 0.5 s 440 Hz tone, a two-tone wave and the finished engine part `engine_s1.wav` through
`librosa.effects.pitch_shift(..., res_type="scipy")` at +3, -3 and 0 semitones. It writes
`target\compare\voice\pitch_tone.safetensors`, `pitch_two_tone.safetensors` and `pitch_s1.safetensors`,
and copies the two tone files to `crates\jeuvoice-omnivoice\tests\data\`, which are committed.
`crates\jeuvoice-omnivoice\tests\pitch.rs` compares the Rust port with a 1e-3 tolerance:

```powershell
scripts\cargo.cmd test -p jeuvoice-omnivoice --test pitch
```

The rendered part case is ignored, because its file is large and not committed:

```powershell
scripts\cargo.cmd test -p jeuvoice-omnivoice --release --test pitch -- --ignored --nocapture
```

`res_type="scipy"` is the pinned resampler. `polyphase` needs an integer `orig_sr`, and
`24000 * 2 ** (n_steps / 12)` is not an integer at a nonzero shift. The plan section P4 records the
rule and the difference from the engine's default `soxr_hq`.
