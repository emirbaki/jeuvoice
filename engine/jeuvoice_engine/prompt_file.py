"""Read the clone prompt file the Rust encoder writes.

The layout is little-endian and documented in
`crates/jeuvoice-omnivoice/src/prompt_file.rs`:

    magic "JVPR" | version u32 | codes u32 | frames u32 | rms f32 | text_len u32 | text | ids

`ids` holds `codes * frames` i32 values in codebook-major order.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

CODES = 8
MAGIC = b"JVPR"
VERSION = 1


def read_prompt(path: str | Path) -> tuple[np.ndarray, float, str]:
    """The token tensor `(codes, frames)`, the reference RMS and the text."""
    data = Path(path).read_bytes()
    if len(data) < 28:
        raise ValueError("the prompt file is too short")
    if data[:4] != MAGIC:
        raise ValueError("this is not a JeuVoice prompt file")
    version, codes, frames, rms, text_len = struct.unpack("<IIIfI", data[4:24])
    if version != VERSION:
        raise ValueError(f"the prompt file has version {version}; this engine reads version {VERSION}")
    if codes != CODES:
        raise ValueError(f"the prompt file has {codes} codebooks; this engine needs {CODES}")
    start = 24 + text_len
    need = start + codes * frames * 4
    if len(data) < need:
        raise ValueError(f"the prompt file is too short: {need} bytes at least, got {len(data)}")
    text = data[24:start].decode("utf-8")
    ids = np.frombuffer(data[start:need], dtype="<i4").reshape(codes, frames)
    return ids, float(rms), text


def voice_clone_prompt(path: str | Path, text: str | None = None):
    """A `VoiceClonePrompt` for the model, built from a file written by the Rust encoder."""
    import torch
    from omnivoice.models.omnivoice import VoiceClonePrompt

    ids, rms, stored_text = read_prompt(path)
    return VoiceClonePrompt(
        ref_audio_tokens=torch.from_numpy(ids.astype(np.int64)),
        ref_text=stored_text if text is None else text,
        ref_rms=rms,
    )
