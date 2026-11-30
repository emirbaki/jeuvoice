"""Look for distortion in a 24 kHz wave: per-window level, spectral centroid, flatness and HNR.

Developer tool only, for the no-prompt voice work package. It prints one line per 0.25 s window so
the start, the middle and the end of an utterance can be compared between two files.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\wave_quality.py <wave.wav> [more.wav ...]
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np


def read(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return data.astype(np.float32) / 32768.0, rate


def hnr(frame: np.ndarray, rate: int) -> float:
    """The harmonic-to-noise ratio of one frame, from the autocorrelation peak in 70-400 Hz."""
    frame = frame - frame.mean()
    if not np.any(frame):
        return float("nan")
    spec = np.fft.rfft(frame, n=2 * len(frame))
    ac = np.fft.irfft(np.abs(spec) ** 2)[: len(frame)]
    ac /= ac[0] + 1e-12
    low = int(rate / 400)
    high = min(int(rate / 70), len(ac) - 1)
    if high <= low:
        return float("nan")
    peak = float(ac[low:high].max())
    if peak <= 1e-6 or peak >= 1.0:
        return float("nan")
    return 10.0 * np.log10(peak / (1.0 - peak))


def report(path: Path) -> None:
    wave_data, rate = read(path)
    n = len(wave_data)
    print(f"== {path.name}: {n} samples, {n / rate:.3f} s ==")
    win = rate // 4
    print(f"{'t':>6} {'rms_dB':>7} {'peak':>6} {'cent_Hz':>8} {'flat':>6} {'hnr_dB':>7} {'zcr':>6}")
    for start in range(0, n - win + 1, win):
        frame = wave_data[start : start + win]
        rms = float(np.sqrt(np.mean(frame**2)))
        peak = float(np.abs(frame).max())
        spec = np.abs(np.fft.rfft(frame * np.hanning(len(frame))))
        freqs = np.fft.rfftfreq(len(frame), 1.0 / rate)
        power = spec**2 + 1e-20
        centroid = float((freqs * power).sum() / power.sum())
        flat = float(np.exp(np.mean(np.log(power))) / np.mean(power))
        zcr = float(np.mean(np.abs(np.diff(np.signbit(frame).astype(np.int8)))))
        print(
            f"{start / rate:6.2f} {20 * np.log10(rms + 1e-12):7.1f} {peak:6.3f} "
            f"{centroid:8.0f} {flat:6.3f} {hnr(frame, rate):7.1f} {zcr:6.3f}"
        )
    print()


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: wave_quality.py <wave.wav> [more.wav ...]")
    for name in sys.argv[1:]:
        report(Path(name))


if __name__ == "__main__":
    main()
