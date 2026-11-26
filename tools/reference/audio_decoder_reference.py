"""Write the Higgs audio decoder reference taps for the Rust Phase 3 work.

Developer tool only. It never ships, and the app never calls it.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\audio_decoder_reference.py

It reads the Phase 2 token fixture and writes, into `target/reference/omnivoice/audio/`:

| File | Content |
|---|---|
| `s1.decoder.f32.safetensors` | tokens, RVQ output, fc2 output, conv1 output, every decoder block output, and the final waveform, all fp32 |
| `s1.decoder.fp16.safetensors` | the same taps from a diagnostic fp16 run; NaN from block 0 onward |

The product engine always decodes on the CPU in fp32, so the f32 fixture is the reference. The fp16 fixture is diagnostic only: the engine's snake activation overflows in fp16 and every block after conv1 is NaN.

The model is `audio_tokenizer/` from the OmniVoice checkpoint. The main 2.45 GB model is not loaded.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.numpy import save_file
from transformers import HiggsAudioV2TokenizerModel


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="target/reference/omnivoice/audio")
    ap.add_argument("--tokens", default="target/reference/omnivoice/s1.det.npz")
    ap.add_argument("--model", default="k2-fsa/OmniVoice")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    return ap.parse_args()


def numpy_of(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().astype(np.float32)


def decode_with_taps(model: HiggsAudioV2TokenizerModel, tokens: torch.Tensor) -> dict[str, np.ndarray]:
    """Run the same path as HiggsAudioV2TokenizerModel.decode and keep every stage."""
    taps: dict[str, np.ndarray] = {}
    handles = []

    def hook(name: str):
        def save(_module, _inputs, output):
            taps[name] = numpy_of(output)
        return save

    dec = model.acoustic_decoder
    for name, module in [
        ("conv1", dec.conv1),
        ("snake1", dec.snake1),
        ("conv2", dec.conv2),
    ]:
        handles.append(module.register_forward_hook(hook(name)))
    for i, block in enumerate(dec.block):
        handles.append(block.register_forward_hook(hook(f"block{i}")))
        handles.append(block.conv_t1.register_forward_hook(hook(f"block{i}_conv_t")))
        for j, unit in enumerate([block.res_unit1, block.res_unit2, block.res_unit3]):
            handles.append(unit.register_forward_hook(hook(f"block{i}_res{j}")))

    try:
        codes = tokens.transpose(0, 1).contiguous()  # [8, B, T]
        rvq = model.quantizer.decode(codes)          # [B, 1024, T]
        taps["rvq"] = numpy_of(rvq)
        acoustic = model.fc2(rvq.transpose(1, 2)).transpose(1, 2).contiguous()
        taps["fc2"] = numpy_of(acoustic)
        wave = dec(acoustic)                         # [B, 1, 960*T]
        taps["wave"] = numpy_of(wave)
    finally:
        for h in handles:
            h.remove()
    return taps


def run(model_name: str, dtype: torch.dtype, device: str, tokens: np.ndarray, out: Path) -> None:
    path = Path(snapshot_download(model_name, allow_patterns=["audio_tokenizer/*"])) / "audio_tokenizer"
    model = HiggsAudioV2TokenizerModel.from_pretrained(str(path), dtype=dtype).to(device).eval()
    print(f"model: {path}, dtype {dtype}, device {device}")
    codes = torch.from_numpy(tokens.astype(np.int64)).to(device).unsqueeze(0)  # [1, 8, T]
    with torch.inference_mode():
        taps = decode_with_taps(model, codes)
    payload = {"tokens": tokens.astype(np.int32)}
    for name, value in taps.items():
        payload[name] = value
        print(f"  {name}: {value.shape}")
    save_file(payload, str(out), metadata={"format": "pt"})
    print(f"wrote {out}")


if __name__ == "__main__":
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    token_file = Path(args.tokens)
    tokens = np.load(token_file)["tokens"]
    print(f"tokens: {token_file}, {tokens.shape}")
    run(args.model, torch.float32, args.device, tokens, out_dir / "s1.decoder.f32.safetensors")
    if args.device == "cuda" and torch.cuda.is_available():
        run(args.model, torch.float16, args.device, tokens, out_dir / "s1.decoder.fp16.safetensors")
