"""Write the librosa pitch references for Phase 5 work package P4.

Developer tool only. It never ships, and the app never calls it. It shifts tones and one rendered
part with the engine's own `librosa.effects.pitch_shift`, so the Rust port can be compared with
the library the engine uses.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\pitch_reference.py --out target\\compare\\voice

The resampler is pinned to `res_type="scipy"`: `librosa.effects.pitch_shift(..., res_type="scipy")`,
which is `scipy.signal.resample`, the Fourier method. Part C, point 3 of the Phase 5 briefs picks
this. `res_type="polyphase"` cannot run at 24 kHz with a fractional shift, because librosa
rejects a fractional `orig_sr` and `orig_sr = 24000 * 2 ** (n_steps / 12)` is not an integer. The
plan section P4 records the rule and the difference from the engine's default `soxr_hq`.

It writes one file per case into `--out`:

| File | Content |
|---|---|
| `pitch_tone.safetensors` | a 0.5 s 440 Hz tone at amplitude 0.4 |
| `pitch_two_tone.safetensors` | 0.25 s at 250 Hz, then 0.25 s at 1000 Hz |
| `pitch_s1.safetensors` | the finished part `engine_s1.wav`, when that file is there |

Every file holds the float32 arrays `wave` (the input), `plus3`, `minus3` and `zero` (the output
of +3, -3 and 0 semitones, where 0 is the input copied because the engine returns it untouched).
The tool copies the two tone fixtures to the crate's test data folder, so the plain suite checks
the 1e-3 tolerance without Python:

    copy <out>\\pitch_tone.safetensors crates\\jeuvoice-omnivoice\\tests\\data\\pitch_tone.safetensors

When librosa is missing, the tool prints a clear skip message and exits 0.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

RATE = 24_000


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="target/compare/voice")
    ap.add_argument("--part", default="target/compare/voice/engine_s1.wav")
    ap.add_argument("--data", default="crates/jeuvoice-omnivoice/tests/data")
    return ap.parse_args()


def tone(hz: float, seconds: float, amp: float = 0.4) -> np.ndarray:
    t = np.arange(int(seconds * RATE), dtype=np.float32) / RATE
    return (amp * np.sin(2 * np.pi * hz * t)).astype(np.float32)


def write_case(path: Path, wave: np.ndarray, pitch_shift, save_file) -> None:
    # The engine's `shift_pitch` returns the input itself at 0 semitones (`jobs.py`, line 206),
    # so the reference does the same. librosa at 0 steps still runs the stretch and the resample.
    zero = wave.copy()
    payload = {
        "wave": np.ascontiguousarray(wave, dtype=np.float32),
        "plus3": np.ascontiguousarray(pitch_shift(wave, 3.0), dtype=np.float32),
        "minus3": np.ascontiguousarray(pitch_shift(wave, -3.0), dtype=np.float32),
        "zero": np.ascontiguousarray(zero, dtype=np.float32),
    }
    for name, array in payload.items():
        assert array.shape == wave.shape, f"{path.name}:{name} is {array.shape}, not {wave.shape}"
    save_file(payload, str(path), metadata={"format": "pt"})
    print(f"wrote {path} ({wave.shape[0]} samples)")


def main() -> int:
    args = parse_args()
    try:
        import librosa
        from safetensors.numpy import save_file
    except ImportError as e:
        print(f"SKIP: librosa or safetensors is missing ({e}). Use engine\\.venv\\Scripts\\python.exe.")
        return 0

    def pitch_shift(wave: np.ndarray, semitones: float) -> np.ndarray:
        return librosa.effects.pitch_shift(wave, sr=RATE, n_steps=semitones, res_type="scipy")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    write_case(out / "pitch_tone.safetensors", tone(440.0, 0.5), pitch_shift, save_file)

    two_tone = np.concatenate([tone(250.0, 0.25), tone(1000.0, 0.25)])
    write_case(out / "pitch_two_tone.safetensors", two_tone, pitch_shift, save_file)

    part = Path(args.part)
    if part.is_file():
        import soundfile as sf

        wave, rate = sf.read(part, dtype="float32")
        if rate != RATE:
            print(f"SKIP {part}: {rate} Hz, not {RATE} Hz")
        else:
            write_case(out / "pitch_s1.safetensors", np.ascontiguousarray(wave), pitch_shift, save_file)
    else:
        print(f"SKIP {part}: the part is not there. Render the engine s1 script first.")

    fixture = out / "pitch_tone.safetensors"
    data = Path(args.data)
    if data.is_dir():
        for name in ("pitch_tone.safetensors", "pitch_two_tone.safetensors"):
            target = data / name
            shutil.copyfile(out / name, target)
            print(f"copied {out / name} to {target}")
    else:
        print(f"SKIP the copy to {data}: the folder is not there")
    return 0


if __name__ == "__main__":
    sys.exit(main())
