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

## The level-gap tables (WP-5)

The tool also renders seeds 42, 43 and 44 for every script. It wraps
`model._decode_and_post_process`, so it saves the `[8, T]` tokens that the render actually used.
For every script and seed it writes:

| File | Content |
|---|---|
| `tokens_engine_<id>_s<seed>.bin` | the tokens as little-endian i32, codebook-major |
| `engine_<id>_s<seed>.wav` | the finished wave of `generate` |
| `swap_<id>_s<seed>_<tokens>-<decoder>.raw` | one raw decode, little-endian f32, no post-process |

`<tokens>` is `rust` or `engine`, and `<decoder>` is `rust` or `engine`. The engine tokenizer
makes the `engine` decoder waves. `compare_voice.exe decode` makes the `rust` decoder waves from
the token files of the Rust render. Then one call of `_post_process_audio` with the prompt RMS
runs on all four raw waves, and one `compare_voice.exe stats` call measures each result. The four
finished waves go to `swap_<id>_s<seed>_<tokens>-<decoder>.wav`, and `swap.json` holds the four
statistics and the nine-draw table.

## Criterion 4, rule A2

The same nine draws give the criterion: the **median of the three seeds** of each side, within
5 percent of the engine's duration and within 1 dB of the engine's RMS, with the frame count
equal to the engine's for every script. The tool prints the table and writes it to `swap.json`
under `a2`, so `scripts\\compare-voice.ps1` can report the rule without a second render.

The Rust side must run first, so `tokens_rust_<id>_s<seed>.bin` and the example exist. Without
them, or with `--skip-swap`, the tool still writes the engine waves and skips the swap with a
clear message.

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
    ap.add_argument("--seeds", default="42,43,44", help="the seeds of the level-gap table")
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--num-step", type=int, default=32)
    ap.add_argument("--rust-exe", default="target/release/examples/compare_voice.exe")
    ap.add_argument("--skip-swap", action="store_true", help="skip the 2x2 swap table")
    return ap.parse_args()


def seed_list(text: str) -> list[int]:
    seeds = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not seeds:
        raise SystemExit("give at least one seed in --seeds")
    return seeds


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


def write_raw(path: Path, audio: np.ndarray) -> None:
    """The raw decoder output: little-endian f32 samples, no header, no post-process."""
    np.ascontiguousarray(audio, dtype="<f4").tofile(str(path))


def write_tokens(path: Path, tokens: np.ndarray) -> None:
    """The `[8, T]` tokens as little-endian i32, codebook-major, as the Rust side writes them."""
    np.ascontiguousarray(tokens, dtype="<i4").tofile(str(path))


def read_tokens(path: Path) -> np.ndarray:
    return np.fromfile(str(path), dtype="<i4").reshape(8, -1)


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


def captured_render(
    model, prompt, script: dict, language: str, speed: float, cfg, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One render with the tokens and the raw engine decode saved.

    `_decode_and_post_process` receives the tokens that the render used, so a wrapper there is
    the cleanest capture point: it sees the same tensor that the audio decoder gets. The wrapper
    also decodes that tensor once with no post-process, for the swap table.
    """
    box: dict[str, np.ndarray] = {}
    original = model._decode_and_post_process

    def wrapped(tokens, rms, config):
        one = tokens[0] if isinstance(tokens, list) else tokens
        ids = one.detach().to("cpu").numpy().astype(np.int32)
        box["tokens"] = ids
        device = model.audio_tokenizer.device
        with torch.no_grad():
            raw = model.audio_tokenizer.decode(
                torch.from_numpy(ids.astype(np.int64)).to(device).unsqueeze(0)
            ).audio_values[0]
        box["raw"] = raw.float().cpu().numpy()
        return original(tokens, rms, config)

    model._decode_and_post_process = wrapped
    try:
        torch.manual_seed(seed)
        with torch.no_grad():
            audio = model.generate(
                text=script["text"],
                voice_clone_prompt=prompt,
                language=language,
                speed=speed,
                generation_config=cfg,
            )[0]
    finally:
        model._decode_and_post_process = original
    return np.asarray(audio, dtype=np.float32), box["tokens"], box["raw"]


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


def engine_decode(model, tokens: np.ndarray) -> np.ndarray:
    """The engine audio tokenizer on a `[8, T]` token array, with no post-process."""
    device = model.audio_tokenizer.device
    t = torch.from_numpy(np.ascontiguousarray(tokens, dtype=np.int64)).to(device)
    with torch.no_grad():
        out = model.audio_tokenizer.decode(t.unsqueeze(0)).audio_values[0]
    return out.float().cpu().numpy()


def post_process(model, raw: np.ndarray, ref_rms: float, cfg) -> np.ndarray:
    """The engine's one post-process, the same call for all four waves of the swap table."""
    x = np.asarray(raw, dtype=np.float32).reshape(1, -1)
    with torch.no_grad():
        out = model._post_process_audio(x, ref_rms=ref_rms, gen_config=cfg)
    return np.asarray(out, dtype=np.float32).squeeze(0)


def rust_stats(exe: Path, wav: Path) -> dict:
    """The step 1 statistics of one wave, from the Rust `stats` mode."""
    out = subprocess.run(
        [str(exe), "stats", str(wav)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout)


def rust_decode(exe: Path, tokens: Path, raw: Path) -> None:
    """Decode one token file with the Rust decoder, with no post-process."""
    subprocess.run([str(exe), "decode", str(tokens), str(raw)], check=True)


def swap_table(model, prompt, specs: list[dict], seeds: list[int], out: Path, exe: Path, cfg) -> dict:
    """The four-way decode for every script and seed, then one post-process for all four."""
    rows = []
    for script in specs:
        script_id = script["id"]
        for seed in seeds:
            rust_tokens = out / f"tokens_rust_{script_id}_s{seed}.bin"
            engine_tokens = out / f"tokens_engine_{script_id}_s{seed}.bin"
            if not rust_tokens.is_file() or not engine_tokens.is_file():
                raise SystemExit(
                    f"the token files of {script_id} seed {seed} are missing; run the Rust example first"
                )
            raws = {
                ("rust", "engine"): engine_decode(model, read_tokens(rust_tokens)),
                ("engine", "engine"): np.fromfile(
                    str(out / f"swap_{script_id}_s{seed}_engine-engine.raw"), dtype="<f4"
                ),
            }
            for tokens_side in ("rust", "engine"):
                raw_path = out / f"swap_{script_id}_s{seed}_{tokens_side}-rust.raw"
                rust_decode(exe, out / f"tokens_{tokens_side}_{script_id}_s{seed}.bin", raw_path)
                raws[(tokens_side, "rust")] = np.fromfile(str(raw_path), dtype="<f4")

            for (tokens_side, decoder), raw in raws.items():
                name = f"swap_{script_id}_s{seed}_{tokens_side}-{decoder}"
                write_raw(out / f"{name}.raw", raw)
                finished = post_process(model, raw, prompt.ref_rms, cfg)
                wav = out / f"{name}.wav"
                write_wav(wav, finished, int(getattr(model, "sampling_rate", 24_000)))
                rows.append(
                    {
                        "id": script_id,
                        "seed": seed,
                        "tokens": tokens_side,
                        "decoder": decoder,
                        "wav": str(wav),
                        "stats": rust_stats(exe, wav),
                    }
                )
                s = rows[-1]["stats"]
                print(
                    f"{script_id} s{seed} {tokens_side:6s} tokens, {decoder:6s} decoder: "
                    f"{s['seconds']:.2f} s, RMS {s['rms_db']:.2f} dBFS, peak {s['peak_db']:.2f} dBFS, "
                    f"crest {s['crest']:.2f}, speech RMS {s['speech_rms_db']:.2f} dBFS, "
                    f"lead {s['lead_silence']:.3f} s, trail {s['trail_silence']:.3f} s"
                )

    # The product pair: Rust tokens through the Rust decoder against engine tokens through the
    # engine decoder. That is the difference criterion 4 measures.
    by_key = {(r["id"], r["seed"], r["tokens"], r["decoder"]): r["stats"] for r in rows}
    draws = []
    for script in specs:
        script_id = script["id"]
        for seed in seeds:
            rust = by_key[(script_id, seed, "rust", "rust")]
            engine = by_key[(script_id, seed, "engine", "engine")]
            draws.append(
                {
                    "id": script_id,
                    "seed": seed,
                    "rust": rust,
                    "engine": engine,
                    "duration_pct": (rust["seconds"] - engine["seconds"]) / engine["seconds"] * 100.0,
                    "rms_diff_db": rust["rms_db"] - engine["rms_db"],
                    "crest_diff": rust["crest"] - engine["crest"],
                    "speech_rms_diff_db": rust["speech_rms_db"] - engine["speech_rms_db"],
                }
            )

    print()
    print("The nine draws, Rust minus engine:")
    print(f"{'script':6s} {'seed':4s} {'dur %':>8s} {'rms dB':>8s} {'crest':>8s} {'speech dB':>10s}")
    for d in draws:
        print(
            f"{d['id']:6s} {d['seed']:<4d} {d['duration_pct']:+8.2f} {d['rms_diff_db']:+8.2f} "
            f"{d['crest_diff']:+8.2f} {d['speech_rms_diff_db']:+10.2f}"
        )
    medians = {
        "duration_s_rust": statistics.median(d["rust"]["seconds"] for d in draws),
        "duration_s_engine": statistics.median(d["engine"]["seconds"] for d in draws),
        "rms_db_rust": statistics.median(d["rust"]["rms_db"] for d in draws),
        "rms_db_engine": statistics.median(d["engine"]["rms_db"] for d in draws),
        "crest_rust": statistics.median(d["rust"]["crest"] for d in draws),
        "crest_engine": statistics.median(d["engine"]["crest"] for d in draws),
        "rms_diff_db": statistics.median(d["rms_diff_db"] for d in draws),
        "crest_diff": statistics.median(d["crest_diff"] for d in draws),
        "duration_pct": statistics.median(d["duration_pct"] for d in draws),
    }
    rms_negative = sum(1 for d in draws if d["rms_diff_db"] < 0)
    crest_positive = sum(1 for d in draws if d["crest_diff"] > 0)
    print(
        f"median: {medians['duration_s_rust']:.2f} s against {medians['duration_s_engine']:.2f} s, "
        f"RMS {medians['rms_db_rust']:.2f} against {medians['rms_db_engine']:.2f} dBFS "
        f"({medians['rms_diff_db']:+.2f} dB), crest {medians['crest_rust']:.2f} against "
        f"{medians['crest_engine']:.2f} ({medians['crest_diff']:+.2f})"
    )
    print(
        f"signs: the Rust RMS is lower in {rms_negative} of {len(draws)} draws; "
        f"the Rust crest is higher in {crest_positive} of {len(draws)} draws"
    )

    # Criterion 4, rule A2: the median of the three seeds of each side. The duration is the raw
    # wave, so the frame count must equal the engine's for every seed. The RMS median must stay
    # within 1 dB. The finished length (after the silence trim) is information only: the trim
    # follows the edge silence of each draw, not the code. The user chose this rule on
    # 2026-12-01, after s3 missed a 5% limit on the finished length with equal frames.
    limit_db = 1.0
    a2_rows = []
    for script in specs:
        script_id = script["id"]
        mine = [d for d in draws if d["id"] == script_id]
        dur_rust = statistics.median(d["rust"]["seconds"] for d in mine)
        dur_engine = statistics.median(d["engine"]["seconds"] for d in mine)
        rms_rust = statistics.median(d["rust"]["rms_db"] for d in mine)
        rms_engine = statistics.median(d["engine"]["rms_db"] for d in mine)
        crest_rust = statistics.median(d["rust"]["crest"] for d in mine)
        crest_engine = statistics.median(d["engine"]["crest"] for d in mine)
        paired = statistics.median(d["rms_diff_db"] for d in mine)
        frames_rust = sorted({int(read_tokens(out / f"tokens_rust_{script_id}_s{s}.bin").shape[1]) for s in seeds})
        frames_engine = sorted({int(read_tokens(out / f"tokens_engine_{script_id}_s{s}.bin").shape[1]) for s in seeds})
        duration_pct = (dur_rust - dur_engine) / dur_engine * 100.0
        rms_db = rms_rust - rms_engine
        frames_equal = frames_rust == frames_engine
        ok = frames_equal and abs(rms_db) <= limit_db
        a2_rows.append(
            {
                "id": script_id,
                "duration_s_rust": dur_rust,
                "duration_s_engine": dur_engine,
                "duration_pct": duration_pct,
                "rms_db_rust": rms_rust,
                "rms_db_engine": rms_engine,
                "rms_db": rms_db,
                "rms_db_paired_median": paired,
                "crest_rust": crest_rust,
                "crest_engine": crest_engine,
                "frames_rust": frames_rust,
                "frames_engine": frames_engine,
                "frames_equal": frames_equal,
                "pass": ok,
            }
        )

    print()
    print(f"The A2 rule: median of the three seeds, equal frames (the raw duration) "
          f"and RMS within {limit_db:g} dB. The finished duration is information only.")
    print(f"{'script':6s} {'rust s':>8s} {'eng s':>8s} {'dur %':>8s} {'rust dB':>8s} "
          f"{'eng dB':>8s} {'diff dB':>8s} {'rust cr':>8s} {'eng cr':>8s} {'state':>6s}")
    for r in a2_rows:
        print(
            f"{r['id']:6s} {r['duration_s_rust']:8.2f} {r['duration_s_engine']:8.2f} "
            f"{r['duration_pct']:+8.2f} {r['rms_db_rust']:8.2f} {r['rms_db_engine']:8.2f} "
            f"{r['rms_db']:+8.2f} {r['crest_rust']:8.2f} {r['crest_engine']:8.2f} "
            f"{'pass' if r['pass'] else 'FAIL':>6s}"
        )
    print("frames: " + ", ".join(
        f"{r['id']} rust {r['frames_rust']} against engine {r['frames_engine']}" for r in a2_rows
    ))
    a2_pass = all(r["pass"] for r in a2_rows)
    print(f"A2: {'PASS' if a2_pass else 'FAIL'} ({sum(r['pass'] for r in a2_rows)} of {len(a2_rows)} scripts)")

    return {
        "skip": False,
        "reason": "",
        "four_way": rows,
        "draws": draws,
        "medians": medians,
        "signs": {"rms_lower": rms_negative, "crest_higher": crest_positive, "draws": len(draws)},
        "a2": {
            "duration_rule": "equal frames (the raw duration)",
            "rms_limit_db": limit_db,
            "scripts": a2_rows,
            "pass": a2_pass,
        },
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = json.loads(Path(args.scripts).read_text(encoding="utf-8"))
    language, speed = specs["language"], float(specs.get("speed", 1.0))
    ref_audio = args.ref_audio or specs["ref_audio"]
    ref_text = args.ref_text or specs["ref_text"]
    seeds = seed_list(args.seeds)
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

        # The level-gap seeds: one render each, with the tokens and the raw decode captured.
        seed_rows = []
        for seed in seeds:
            seed_audio, tokens, raw = captured_render(model, prompt, script, language, speed, cfg, seed)
            tokens_path = out / f"tokens_engine_{script_id}_s{seed}.bin"
            write_tokens(tokens_path, tokens)
            wav = out / f"engine_{script_id}_s{seed}.wav"
            write_wav(wav, seed_audio, rate)
            if seed == args.seed:
                write_wav(out / f"engine_{script_id}.wav", seed_audio, rate)
            write_raw(out / f"swap_{script_id}_s{seed}_engine-engine.raw", raw)
            seed_rows.append(
                {
                    "seed": seed,
                    "frames": int(tokens.shape[1]),
                    "tokens": str(tokens_path),
                    "wav": str(wav),
                    "audio_s": len(seed_audio) / rate,
                }
            )
            print(f"{script_id} seed {seed}: {tokens.shape[1]} frames, {len(seed_audio) / rate:.2f} s of audio")

        wav = out / f"engine_{script_id}.wav"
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
                "seeds": seed_rows,
            }
        )
        print(
            f"{script_id}: total {statistics.median(total_s):.2f} s, "
            f"token {statistics.median(token_s):.2f} s, decoder {statistics.median(decode_s):.2f} s, "
            f"{len(audio) / rate:.2f} s of audio, written to {wav}"
        )

    (out / "engine.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # The 2x2 swap table. It needs the Rust token files and the example, so it can skip alone.
    exe = Path(args.rust_exe)
    swap = {"skip": True, "reason": "the swap table did not run", "four_way": [], "draws": [], "a2": None}
    if args.skip_swap:
        swap["reason"] = "--skip-swap"
        print("skip the swap table: --skip-swap")
    elif not exe.is_file():
        swap["reason"] = f"the Rust example is missing: {exe}"
        print(f"skip the swap table: {swap['reason']}")
    else:
        try:
            swap = swap_table(model, prompt, specs["scripts"], seeds, out, exe, cfg)
        except SystemExit as exc:
            swap["reason"] = str(exc)
            print(f"skip the swap table: {exc}")
        except Exception as exc:  # noqa: BLE001 - the table must not hide the engine numbers
            swap["reason"] = f"{type(exc).__name__}: {exc}"
            print(f"skip the swap table: {swap['reason']}")
    (out / "swap.json").write_text(json.dumps(swap, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
