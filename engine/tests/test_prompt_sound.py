"""Prompt file test (GPU): a prompt read from our file sounds the same as the engine's own.

Needs the downloaded model. Run: `engine/.venv/Scripts/python -m pytest engine/tests -q -m gpu --gpu`.
The test takes the engine's own tokens for `prompt8.wav`, writes them in the file layout the Rust
encoder uses, and renders once with each prompt. The same ids must give the same sound.
"""

import struct
from pathlib import Path

import numpy as np
import pytest

from jeuvoice_engine import prompt_file

pytestmark = pytest.mark.gpu

REF_WAV = Path("../target/reference/omnivoice/prompt8.wav")
REF_TEXT = "Dünyanın öbür ucunda insanlar birbirine sarıldı."


def write_file(path: Path, ids: np.ndarray, rms: float, text: str) -> None:
    raw = text.encode("utf-8")
    head = b"JVPR" + struct.pack("<IIIfI", 1, ids.shape[0], ids.shape[1], rms, len(raw))
    path.write_bytes(head + raw + ids.astype("<i4").tobytes())


def test_a_prompt_file_sounds_like_the_engine_prompt(tmp_path):
    from jeuvoice_engine.omnivoice_backend import OmniVoiceBackend
    from jeuvoice_engine.text import plan_parts

    if not REF_WAV.exists():
        pytest.skip(f"missing reference clip: {REF_WAV}")

    backend = OmniVoiceBackend()
    backend.load("k2-fsa/OmniVoice", None, "cuda")
    try:
        engine_prompt = backend.make_prompt(str(REF_WAV), REF_TEXT)
        ids = engine_prompt.ref_audio_tokens.numpy()
        path = tmp_path / "ref.bin"
        write_file(path, ids, engine_prompt.ref_rms, REF_TEXT)
        file_prompt = prompt_file.voice_clone_prompt(path, REF_TEXT)

        assert np.array_equal(file_prompt.ref_audio_tokens.numpy(), ids)
        assert abs(file_prompt.ref_rms - engine_prompt.ref_rms) < 1e-6
        assert file_prompt.ref_text == engine_prompt.ref_text

        part = plan_parts("Kısa bir deneme.", [], [], [])[0]
        a = backend.render(part, engine_prompt, None, seed=2, guidance=2.5, num_step=4, speed=1.0)
        b = backend.render(part, file_prompt, None, seed=2, guidance=2.5, num_step=4, speed=1.0)
    finally:
        backend.unload()

    diff = float(np.max(np.abs(a - b)))
    print(f"max abs difference: {diff}")
    assert diff == 0.0, f"the prompt file changed the sound: {diff}"
