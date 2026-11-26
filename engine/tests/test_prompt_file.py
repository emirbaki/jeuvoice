"""The clone prompt file: the reader the app's Rust encoder feeds."""

import struct
from pathlib import Path

import numpy as np

from jeuvoice_engine.prompt_file import CODES, read_prompt, voice_clone_prompt


def write_prompt(path, ids: np.ndarray, rms: float, text: str) -> None:
    """The documented layout, written independently of the Rust code."""
    raw = text.encode("utf-8")
    head = b"JVPR" + struct.pack("<IIIfI", 1, ids.shape[0], ids.shape[1], rms, len(raw))
    path.write_bytes(head + raw + ids.astype("<i4").tobytes())


def test_reads_the_documented_layout(tmp_path):
    ids = np.arange(CODES * 5, dtype=np.int32).reshape(CODES, 5) % 1024
    path = tmp_path / "ref.bin"
    write_prompt(path, ids, 0.125, "merhaba dünya")

    got, rms, text = read_prompt(path)
    assert np.array_equal(got, ids)
    assert abs(rms - 0.125) < 1e-6
    assert text == "merhaba dünya"


def test_builds_a_voice_clone_prompt(tmp_path):
    ids = np.zeros((CODES, 3), dtype=np.int32)
    path = tmp_path / "ref.bin"
    write_prompt(path, ids, 0.2, "bir iki üç")

    prompt = voice_clone_prompt(path)
    assert tuple(prompt.ref_audio_tokens.shape) == (CODES, 3)
    assert prompt.ref_audio_tokens.dtype.is_floating_point is False
    assert prompt.ref_text == "bir iki üç"
    assert abs(prompt.ref_rms - 0.2) < 1e-6

    # A supplied text wins over the one in the file.
    assert voice_clone_prompt(path, "başka").ref_text == "başka"


def test_reads_the_rust_fixture():
    """`prompt8.prompt` was written by the Rust encoder from `prompt8.wav`."""
    path = Path(__file__).parent / "fixtures" / "prompt8.prompt"
    ids, rms, text = read_prompt(path)
    assert ids.shape == (CODES, 186)
    assert abs(rms - 0.12598) < 1e-4
    assert text == ""
    assert ids.dtype == np.dtype("<i4")
    assert int(ids.min()) >= 0 and int(ids.max()) < 1024
    # The first three ids of every codebook and the last three of the first.
    assert ids[:8, :3].tolist() == [
        [244, 800, 526],
        [644, 39, 14],
        [23, 485, 296],
        [880, 974, 215],
        [421, 799, 441],
        [890, 67, 303],
        [474, 53, 652],
        [25, 418, 12],
    ]
    assert ids[0, -3:].tolist() == [87, 809, 417]


def test_a_wrong_magic_is_refused(tmp_path):
    path = tmp_path / "ref.bin"
    path.write_bytes(b"NOPE" + bytes(40))
    try:
        read_prompt(path)
    except ValueError as e:
        assert "not a JeuVoice" in str(e)
    else:
        raise AssertionError("a wrong magic was accepted")


def test_a_truncated_file_is_refused(tmp_path):
    ids = np.zeros((CODES, 2), dtype=np.int32)
    path = tmp_path / "ref.bin"
    write_prompt(path, ids, 0.1, "")
    path.write_bytes(path.read_bytes()[:-4])
    try:
        read_prompt(path)
    except ValueError as e:
        assert "too short" in str(e)
    else:
        raise AssertionError("a truncated file was accepted")
