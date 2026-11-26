"""Write the Higgs audio encoder reference taps for the Rust Phase 4 work.

Developer tool only. It never ships, and the app never calls it.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\audio_encoder_reference.py

It reads `target/reference/omnivoice/prompt8.wav` and writes, into
`target/reference/omnivoice/audio/`:

| File | Content |
|---|---|
| `s1.encoder.f32.safetensors` | 24 kHz input waveform, HuBERT mean features, semantic encoder output, acoustic encoder output, `fc` output and the 8 codebook ids |

Only `audio_tokenizer/` is loaded. The 2.45 GB main model is not needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torchaudio
from huggingface_hub import snapshot_download
from safetensors.numpy import save_file
from transformers import HiggsAudioV2TokenizerModel

from omnivoice.utils.audio import load_audio, remove_silence


def numpy_of(t: torch.Tensor) -> np.ndarray:
    # A transposed view must be made contiguous, or safetensors writes its flat data in
    # memory order while the header keeps the logical shape.
    return np.ascontiguousarray(t.detach().float().cpu().numpy(), dtype=np.float32)


def prepare(prompt: Path, rate: int) -> np.ndarray:
    """The parts of create_voice_clone_prompt that touch the waveform."""
    wave = load_audio(str(prompt), rate)  # [1, N] at 24 kHz
    rms = float(np.sqrt(np.mean(wave**2)))
    print(f"  input {wave.shape}, rms {rms:.6f}")
    if 0.0 < rms < 0.1:
        wave = wave * (0.1 / rms)
    wave = remove_silence(wave, rate, mid_sil=200, lead_sil=100, trail_sil=200)
    hop = 960
    wave = wave[:, : (wave.shape[-1] // hop) * hop]
    print(f"  trimmed {wave.shape}, {wave.shape[-1] // hop} frames")
    return wave


def run(model_name: str, dtype: torch.dtype, device: str, wave: np.ndarray, out: Path) -> None:
    path = Path(snapshot_download(model_name, allow_patterns=["audio_tokenizer/*"])) / "audio_tokenizer"
    model = HiggsAudioV2TokenizerModel.from_pretrained(str(path), dtype=dtype).to(device).eval()
    print(f"model {path}, dtype {dtype}, device {device}")

    taps: dict[str, np.ndarray] = {}
    handles = []

    def hook(name: str):
        def save(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            taps[name] = numpy_of(output)
        return save

    for name, module in [
        ("encoder_semantic", model.encoder_semantic),
        ("acoustic_encoder", model.acoustic_encoder),
        ("fc", model.fc),
    ]:
        handles.append(module.register_forward_hook(hook(name)))
    handles.append(model.semantic_model.feature_projection.register_forward_hook(hook("hubert_input")))
    hubert = model.semantic_model.encoder
    handles.append(hubert.pos_conv_embed.register_forward_hook(hook("hubert_pos_conv")))
    handles.append(hubert.layer_norm.register_forward_hook(hook("hubert_initial_norm")))
    for i, layer in enumerate(hubert.layers):
        handles.append(layer.register_forward_hook(hook(f"hubert_layer_{i:02d}")))
    first = hubert.layers[0]
    for name, module in [
        ("hubert_l0_attention", first.attention),
        ("hubert_l0_inter", first.feed_forward.intermediate_dense),
        ("hubert_l0_out", first.feed_forward.output_dense),
    ]:
        handles.append(module.register_forward_hook(hook(name)))

    x = torch.from_numpy(wave).unsqueeze(0).to(device)  # [1,1,N]
    with torch.inference_mode():
        # This helper already runs HuBERT, averages the 13 hidden states and downsamples by 2.
        semantic = model._extract_semantic_features(x)             # [1,186,768]
        taps["semantic_features"] = numpy_of(semantic)
        codes = model.encode(x).audio_codes                        # [1,8,186]
    for h in handles:
        h.remove()

    # The 16 kHz signal before the 160-sample pad, for the Rust feature extractor.
    wave16 = torchaudio.functional.resample(torch.from_numpy(wave).unsqueeze(0).to(device), 24000, 16000)[0].float().cpu().numpy()
    payload: dict[str, np.ndarray] = {
        "wave": wave.astype(np.float32),
        "wave16": np.ascontiguousarray(wave16, dtype=np.float32),
        "codes": codes[0].cpu().numpy().astype(np.int32),
    }
    for name, value in taps.items():
        payload[name] = value
        print(f"  {name}: {value.shape}")
    print(f"  codes: {payload['codes'].shape}")
    save_file(payload, str(out), metadata={"format": "pt"})
    print(f"wrote {out}")


if __name__ == "__main__":
    import sys

    out_dir = Path("target/reference/omnivoice/audio")
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("target/reference/omnivoice/prompt8.wav")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else out_dir / "s1.encoder.f32.safetensors"
    wave = prepare(prompt, 24000)
    run("k2-fsa/OmniVoice", torch.float32, "cpu", wave, out)
    # No fp16 run: HuBERT keeps F32 weights here, and the Phase 3 finding shows that the
    # engine's fp16 tokenizer path is unreliable. fp32 is the only usable reference.
