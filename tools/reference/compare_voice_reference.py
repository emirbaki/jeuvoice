"""Render s1, s2 and s3 with the Python engine, for the Phase 5 criteria tool.

Developer tool only. It never ships, and the app never calls it. `scripts/compare-voice.ps1`
runs it in its own process so the sound and the video memory can be measured against the Rust
service render of the same scripts.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\compare_voice_reference.py ^
        --out target\\compare\\voice --runs 5

It writes `<out>\\engine_<id>.wav` and `<out>\\engine.json` with the medians of the stages. The
engine path is the engine's own: the model in fp16 on the GPU, the audio tokenizer on the CPU,
`create_voice_clone_prompt` on the reference clip, then `generate` with the app's settings (the
product mode: `position_temperature` 5.0, `class_temperature` 0.0, guidance 2.5, 32 steps).

If the model folder is missing or the load fails, the tool prints a clear skip message, writes
`engine.json` with `"skipped": true` and exits 0, so the rest of the criteria table still runs.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="target/compare/voice")
    ap.add_argument("--scripts", default="tools/reference/omnivoice_scripts.json")
    ap.add_argument("--ref-audio", default=None, help="the voice prompt wav; default: the scripts file")
    ap.add_argument("--ref-text", default=None, help="its transcript; default: the scripts file")
    ap.add_argument("--model", default="k2-fsa/OmniVoice")
    ap.add_argument("--adapter", default=None, help="the LoRA adapter folder, if the voice preset uses one")
    ap.add_argument("--runs", type=int, default=5, help="timed renders per script")
    ap.add_argument("--seed", type=int, default=42, help="the decode seed; the Rust side uses the same")
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--num-step", type=int, default=32)
    return ap.parse_args()


def generation_config(args: argparse.Namespace) -> "object":
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    return OmniVoiceGenerationConfig(
        num_step=args.num_step,
        guidance_scale=args.guidance,
        t_shift=0.1,
        layer_penalty_factor=5.0,
        position_temperature=5.0,
        class_temperature=0.0,
        denoise=True,
        preprocess_prompt=True,
        postprocess_output=True,
    )


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    x = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    data = (x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def gpu_state() -> str:
    """The card's clock, temperature and power after one run, for the development log."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except Exception:  # noqa: BLE001 - the state is a note, not a result
        return "state unknown"


def render(model, prompt, script: dict, language: str, speed: float, cfg, seed: int) -> tuple[np.ndarray, float]:
    """One whole render. The seed comes before every run, so the tokens are repeatable."""
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    with torch.no_grad():
        audio = model.generate(
            text=script["text"],
            voice_clone_prompt=prompt,
            language=language,
            speed=speed,
            generation_config=cfg,
        )[0]
    return np.asarray(audio, dtype=np.float32), time.perf_counter() - t0


def tokens_only(model, prompt, script: dict, language: str, speed: float, cfg, seed: int) -> float:
    """The token stage alone, as `--bench` of `omnivoice_reference.py` times it."""
    torch.manual_seed(seed)
    task = model._preprocess_all(
        text=[script["text"]],
        language=[language],
        ref_text=[None],
        ref_audio=[None],
        voice_clone_prompt=[prompt],
        instruct=[None],
        preprocess_prompt=cfg.preprocess_prompt,
        speed=[speed],
        duration=[None],
        normalize_text=False,
    )
    frame_rate = model.audio_tokenizer.config.frame_rate
    idx, _ = task.get_indices(cfg, frame_rate)
    short_task = task.slice_task(idx)
    t0 = time.perf_counter()
    with torch.no_grad():
        model._generate_iterative(short_task, cfg)
    return time.perf_counter() - t0


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(args.scripts).read_text(encoding="utf-8"))
    language, speed = specs["language"], float(specs.get("speed", 1.0))
    ref_audio = args.ref_audio or specs["ref_audio"]
    ref_text = args.ref_text or specs["ref_text"]
    summary = {"runs": args.runs, "skipped": False, "reason": "", "scripts": []}

    def skip(reason: str) -> None:
        summary["skipped"] = True
        summary["reason"] = reason
        print(f"skip the engine render: {reason}")
        (out / "engine.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not ref_audio or not ref_text:
        skip("the scripts file has no ref_audio and ref_text")
        return

    try:
        from omnivoice import OmniVoice
        from omnivoice.utils.lora import load_lora_adapter

        started = time.perf_counter()
        model = OmniVoice.from_pretrained(args.model, device_map="cuda", dtype=torch.float16)
        if args.adapter:
            model = load_lora_adapter(model, args.adapter)
        model.eval()
        # As the engine does: the 800 MB audio tokenizer does not fit beside the model on a 4 GB
        # card, and its frames must match the Rust prompt ids.
        model.audio_tokenizer = model.audio_tokenizer.to("cpu")
        torch.cuda.empty_cache()
        prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
        print(f"model loaded in {time.perf_counter() - started:.1f} s, dtype fp16, sampling rate {model.sampling_rate}")
    except Exception as exc:  # noqa: BLE001 - any load failure is a skip, not a crash
        skip(f"the engine model did not load: {type(exc).__name__}: {exc}")
        return

    cfg = generation_config(args)
    rate = int(getattr(model, "sampling_rate", 24_000))

    for script in specs["scripts"]:
        script_id = script["id"]
        # One warm-up render, so the timed runs of this script do not pay the first-call cost.
        _, warm = render(model, prompt, script, language, speed, cfg, args.seed)
        print(f"{script_id}: warm-up {warm:.2f} s")

        total_s, token_s, decode_s = [], [], []
        states = []
        audio = None
        for run in range(1, args.runs + 1):
            audio, total = render(model, prompt, script, language, speed, cfg, args.seed)
            token = tokens_only(model, prompt, script, language, speed, cfg, args.seed)
            total_s.append(total)
            token_s.append(token)
            decode_s.append(total - token)
            state = gpu_state()
            states.append(state)
            print(f"{script_id} run {run}: total {total:.2f} s, token stage {token:.2f} s [{state}]")

        wav = out / f"engine_{script_id}.wav"
        write_wav(wav, audio, rate)
        summary["scripts"].append(
            {
                "id": script_id,
                "warm_s": warm,
                "token_median_s": statistics.median(token_s),
                "decode_median_s": statistics.median(decode_s),
                "total_median_s": statistics.median(total_s),
                "total_runs_s": total_s,
                "token_runs_s": token_s,
                "state": states,
                "audio_s": len(audio) / rate,
                "wav": str(wav),
            }
        )
        print(
            f"{script_id}: total {statistics.median(total_s):.2f} s, "
            f"token {statistics.median(token_s):.2f} s, decoder {statistics.median(decode_s):.2f} s, "
            f"{len(audio) / rate:.2f} s of audio, written to {wav}"
        )

    (out / "engine.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
