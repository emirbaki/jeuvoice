"""Write the engine's training data prep reference for Phase 5 work package P6.

Developer tool only. It runs the engine's own helpers from `tools/reference/engine_ref/dataprep.py` on a
small clip set that this file makes, so the Rust port has values to compare with. There is
no model, no GPU and no network: the Hugging Face case reads a dataset folder on this disk.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\train_prep_reference.py

Writes `target/reference/omnivoice/train/`:

| Path | Content |
|---|---|
| `clips/*.wav` | the input clips, plus `bozuk.wav`, a text file with a WAV name |
| `clips.json` | the clip list: `id`, `path`, `text`, `source` |
| `engine/<id>.wav` | the engine's `clean_clip` output |
| `engine/results.json` | the engine's `clean_clip` dicts, in call order |
| `engine/float/<id>.f32` | the engine's cleaned array as raw float32, before the WAV write |
| `engine/float/<id>.hp.f32`, `.rms.f32`, `.gain.f32` | the steps inside `limit_bursts` |
| `hf/<n:05>.f32` | the array of each Hugging Face row, raw float32 |
| `hf/rows.json` | the rate and the text of each Hugging Face row |
| `hf/<id>.wav`, `hf/results.json` | the engine's `make_hf_run` output |
| `manifest/input.json` | the clips, the sources and the dev ratio of the manifest call |
| `manifest/train.jsonl`, `manifest/dev.jsonl` | the engine's `write_manifests` output |

The float files are raw little-endian float32, so a Rust test reads them with `from_le_bytes`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "reference"))

from engine_ref import dataprep  # noqa: E402

RATE = dataprep.TARGET_SR
OUT = ROOT / "target/reference/omnivoice/train"


class Job:
    """The fields the engine's run functions read and write."""

    def __init__(self) -> None:
        self.cancelled = False
        self.message = ""
        self.progress = 0.0


class Store:
    """`make_clean_run` and `make_hf_run` take a store and never use it."""


def voiced(seconds: float, seed: int, f0: float = 132.0, amp: float = 0.28) -> np.ndarray:
    """A voice-like signal: a pulse train with three formants, a vibrato and a little noise."""
    n = int(round(seconds * RATE))
    t = np.arange(n, dtype=np.float64) / RATE
    vib = 1.0 + 0.012 * np.sin(2 * np.pi * 5.2 * t)
    y = np.zeros(n, dtype=np.float64)
    for k, gain in ((1, 1.0), (2, 0.55), (3, 0.35), (4, 0.2), (5, 0.12)):
        y += gain * np.sin(2 * np.pi * f0 * k * vib * t)
    # Two formants: an amplitude envelope that opens and closes twice.
    y *= 0.55 + 0.45 * np.sin(2 * np.pi * 0.7 * t + 0.4)
    rng = np.random.default_rng(seed)
    y += 0.01 * rng.standard_normal(n)
    return (amp * y / np.abs(y).max()).astype(np.float32)


def burst(n: int, at: float, width: float) -> np.ndarray:
    """A short high peak, to make the limiter work."""
    out = np.zeros(n, dtype=np.float32)
    a = int(at * RATE)
    b = min(a + int(width * RATE), n)
    out[a:b] = 0.95
    return out


def write_clips(clips_dir: Path) -> list[dict]:
    """Write the input WAVs and answer the clip list."""
    clips_dir.mkdir(parents=True, exist_ok=True)
    a = voiced(3.0, 1)
    b = voiced(5.0, 2, f0=118.0)
    b = np.clip(b + burst(len(b), 1.0, 0.02), -1.0, 1.0).astype(np.float32)
    left = voiced(2.5, 3, f0=205.0, amp=0.2)
    right = voiced(2.5, 4, f0=330.0, amp=0.12)
    stereo = np.stack([left, right], axis=1)
    silent = np.zeros(int(2.0 * RATE), dtype=np.float32)
    short = voiced(0.4, 5, f0=240.0, amp=0.2)
    clipped = np.where(np.arange(int(1.5 * RATE)) % 2 == 0, 0.995, -0.995).astype(np.float32)

    rows = [
        ("konusma-a", a, "merhaba dünya, ışık ve gölge", "kayit"),
        ("konusma-b", b, "ikinci klip, bir patlama ile", "kayit"),
        ("stereo-c", stereo, "iki kanallı klip", "hf"),
        ("sessiz-d", silent, "", "hf"),
        ("kisa-e", short, "çok kısa klip", "kayit"),
        ("kirpik-g", clipped, "kırpılmış klip", "hf"),
    ]
    out = []
    for clip_id, data, text, source in rows:
        path = clips_dir / f"{clip_id}.wav"
        sf.write(path, data, RATE)
        out.append({"id": clip_id, "path": str(path), "text": text, "source": source})
    (clips_dir / "bozuk.wav").write_text("this is not audio\n", encoding="utf-8")
    out.append({"id": "bozuk-f", "path": str(clips_dir / "bozuk.wav"), "text": "okunamayan", "source": "kayit"})
    return out


def save_f32(path: Path, data: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(data, dtype=np.float32).tofile(path)


def inner_steps(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The steps of `dataprep.limit_bursts`, with the engine's own calls and dtypes."""
    y = sosfiltfilt(butter(4, 70, "hp", fs=RATE, output="sos"), y)
    rms = np.sqrt(uniform_filter1d(y * y, int(0.05 * RATE)) + 1e-12)
    level = float(np.median(rms[rms > 0.02])) if np.any(rms > 0.02) else float(rms.max())
    ceiling = np.full(len(y), dataprep.LIMIT)
    a = min(int(dataprep.ONSET_S * RATE), len(y))
    b = min(int((dataprep.ONSET_S + 0.2) * RATE), len(y))
    ceiling[:a] = dataprep.ONSET_LIMIT
    if b > a:
        ceiling[a:b] = np.linspace(dataprep.ONSET_LIMIT, dataprep.LIMIT, b - a)
    gain = np.minimum(1.0, ceiling * level / np.maximum(rms, 1e-12))
    gain = uniform_filter1d(1.0 - maximum_filter1d(1.0 - gain, int(0.03 * RATE)), int(0.02 * RATE))
    return y, rms, gain


def clean(clips: list[dict]) -> None:
    """Run the engine's `make_clean_run` and dump its floats and its results."""
    out_dir = OUT / "engine"
    out_dir.mkdir(parents=True, exist_ok=True)
    run = dataprep.make_clean_run(Store(), [{"id": c["id"], "audio": c["path"]} for c in clips], str(out_dir))
    job = Job()
    payload = run(job)
    (out_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"clean: {len(payload['clips'])} clips, progress {job.progress:.2f}")

    for clip, row in zip(clips, payload["clips"]):
        if row["excluded"]:
            print(f"  {row['id']}: {row['excluded']}")
            continue
        y, _ = dataprep.load_mono(clip["path"])
        save_f32(out_dir / "float" / f"{row['id']}.in.f32", y)
        hp, rms, gain = inner_steps(y)
        out = dataprep.limit_bursts(y, RATE)
        save_f32(out_dir / "float" / f"{row['id']}.f32", out)
        save_f32(out_dir / "float" / f"{row['id']}.hp.f32", hp)
        save_f32(out_dir / "float" / f"{row['id']}.rms.f32", rms)
        save_f32(out_dir / "float" / f"{row['id']}.gain.f32", gain)
        back, _ = sf.read(out_dir / f"{row['id']}.wav", dtype="float32")
        assert back.shape == out.shape, (back.shape, out.shape)
        diff = float(np.abs(back - out).max())
        assert diff <= 1.0 / 32768, diff
        print(f"  {row['id']}: {row['duration_s']} s, {row['band_khz']} kHz, wav diff {diff:.2e}")


def hf() -> None:
    """The Hugging Face case from a dataset folder, so no download runs."""
    from datasets import Dataset, load_from_disk

    ds_dir = OUT / "hf_dataset"
    ds_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        ("birinci satır, hızlı", voiced(2.0, 11, f0=150.0)),
        ("ikinci satır", voiced(2.6, 12, f0=180.0, amp=0.15)),
        ("", voiced(1.2, 13, f0=210.0, amp=0.2)),
    ]
    ds = Dataset.from_list(
        [{"audio": {"array": a.astype(np.float32), "sampling_rate": RATE, "path": f"r{i}.wav"}, "text": t} for i, (t, a) in enumerate(rows)]
    )
    if ds_dir.exists():
        for p in ds_dir.iterdir():
            if p.is_file():
                p.unlink()
            else:
                import shutil

                shutil.rmtree(p)
    ds.save_to_disk(str(ds_dir))

    out_dir = OUT / "hf"
    out_dir.mkdir(parents=True, exist_ok=True)
    req = {
        "repo": str(ds_dir),
        "split": "train",
        "audio_col": "audio",
        "text_col": "text",
        "out_dir": str(out_dir),
    }
    run = dataprep.make_hf_run(Store(), req)
    job = Job()
    payload = run(job)
    (out_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"hf: {len(payload['clips'])} clips")

    loaded = load_from_disk(str(ds_dir))
    row_list = []
    for n, (row, clip) in enumerate(zip(loaded, payload["clips"]), 1):
        audio = np.asarray(row["audio"]["array"], dtype=np.float32)
        save_f32(out_dir / f"{n:05d}.f32", audio)
        row_list.append({"rate": int(row["audio"]["sampling_rate"]), "text": row["text"] or ""})
        print(f"  {clip['id']}: {clip['duration_s']} s, {clip['band_khz']} kHz, text {clip['text']!r}")
    (out_dir / "rows.json").write_text(json.dumps(row_list, ensure_ascii=False, indent=2), encoding="utf-8")


def manifest(clips: list[dict]) -> None:
    """The manifest case, with clip paths that are plain file names."""
    out_dir = OUT / "manifest"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {"id": c["id"], "audio": f"{c['id']}.wav", "text": c["text"], "source": c["source"]}
        for c in clips
        if c["id"] != "bozuk-f"
    ]
    # One clip that the clean pass threw out comes back with its reason, as the app sends it.
    for row in rows:
        if row["id"] == "kirpik-g":
            row["excluded"] = dataprep.CLIPPED_MSG
    sources = [{"name": "kayit", "weight": 2}, {"name": "hf", "weight": 1}]
    dev_ratio = 0.25
    (out_dir / "input.json").write_text(
        json.dumps({"clips": rows, "sources": sources, "dev_ratio": dev_ratio}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    run = dataprep.make_manifest_run(Store(), rows, sources, dev_ratio, str(out_dir))
    job = Job()
    print("manifest:", run(job), f"progress {job.progress:.2f}")
    train = (out_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
    dev = (out_dir / "dev.jsonl").read_text(encoding="utf-8").splitlines()
    print(f"  train {len(train)} rows, dev {len(dev)} rows")
    for line in train[:2]:
        print("  ", line)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    clips = write_clips(OUT / "clips")
    (OUT / "clips.json").write_text(json.dumps(clips, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(clips)} clips into {OUT / 'clips'}")
    clean(clips)
    hf()
    manifest(clips)
    print(f"done: {OUT}")


if __name__ == "__main__":
    main()
