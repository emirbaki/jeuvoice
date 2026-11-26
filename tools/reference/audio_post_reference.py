"""Write the engine's post-process reference for Phase 5 work package P1.

Developer tool only. It runs the installed model's `_post_process_audio` on synthetic waves,
with no checkpoint and no GPU, and saves the input and the result.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\audio_post_reference.py

Writes `target/reference/omnivoice/audio/post.f32.safetensors` with:

| Key | Content |
|---|---|
| `wave` | the input, one long case, 24 kHz |
| `ref_rms` | the reference level that case was processed with |
| `processed` | the engine's `_post_process_audio` output |

and the same three keys with the `_peak` suffix for the no-reference case.
"""

from pathlib import Path

import numpy as np
from omnivoice.models.omnivoice import OmniVoice
from safetensors.numpy import save_file

RATE = 24_000


class Model:
    """Only the field `_post_process_audio` reads."""

    sampling_rate = RATE


class Config:
    """The engine's output settings."""

    postprocess_output = True
    pad_duration = 0.1
    fade_duration = 0.1


def tone(seconds: float, amp: float = 0.4, hz: float = 220.0) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def case() -> np.ndarray:
    """Lead silence, a tone, a long middle silence, a tone, trail silence."""
    return np.concatenate(
        [
            np.zeros(int(0.25 * RATE), dtype=np.float32),
            tone(0.5),
            np.zeros(int(0.7 * RATE), dtype=np.float32),
            tone(0.5),
            np.zeros(int(0.3 * RATE), dtype=np.float32),
        ]
    )


def main() -> None:
    out_dir = Path("target/reference/omnivoice/audio")
    out_dir.mkdir(parents=True, exist_ok=True)
    wave = case()[None, :]
    payload: dict[str, np.ndarray] = {}

    ref_rms = 0.05
    processed = OmniVoice._post_process_audio(Model(), wave.copy(), ref_rms, Config())
    payload["wave"] = wave[0].copy()
    payload["ref_rms"] = np.array([ref_rms], dtype=np.float32)
    payload["processed"] = np.ascontiguousarray(processed[0], dtype=np.float32)
    print(f"ref case: {wave.shape[-1]} in, {processed.shape[-1]} out, peak {np.abs(processed).max():.4f}")

    peak_case = OmniVoice._post_process_audio(Model(), wave.copy(), None, Config())
    payload["wave_peak"] = wave[0].copy()
    payload["processed_peak"] = np.ascontiguousarray(peak_case[0], dtype=np.float32)
    print(f"peak case: {peak_case.shape[-1]} out, peak {np.abs(peak_case).max():.4f}")

    path = out_dir / "post.f32.safetensors"
    save_file(payload, str(path), metadata={"format": "pt"})
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
