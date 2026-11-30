"""Render one long script with the Python engine, for the long-text chunking case of WP-6.

Developer tool only. It never ships, and the app never calls it. The Rust service must produce the
same chunk texts as this tool, and the joined wave must match within rule A2.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\chunk_reference.py --out target\\compare\\voice

The script comes from `crates/jeuvoice-omnivoice/tests/data/long_script.json`. It is in the
cleaned form that `parts::plan_parts` hands over, so the engine and the Rust side split the same
bytes. The reference voice, the reference text, the language and the speed come from
`tools/reference/omnivoice_scripts.json`, as in `compare_voice_reference.py`.

The tool renders through the engine's own long path: `generate` sees 1005 estimated frames, which
is over the 750 frame threshold, so it calls `_generate_chunked`. Two wrappers record the rule
without a copy of it:

* `chunk_text_punctuation` is patched in the `omnivoice.models.omnivoice` namespace, so the tool
  saves the exact texts and the exact `chunk_len` that the render used.
* `model._decode_and_post_process` is patched to save the token list of the chunks. The tool then
  decodes every chunk once more with no post-process, for the raw length of each chunk.

It writes:

| File | Content |
|---|---|
| `<out>\\chunk_<id>.wav` | the finished wave of `generate` (joined and post-processed) |
| `<out>\\chunk_<id>.json` | the text, `chunk_len`, the chunk texts, the frames and seconds of every chunk, the stats of the wave and the settings |

If the model, the script or the prompt clip is missing, or the load fails, the tool prints a
clear skip message, writes the JSON with `"skipped": true` and exits 0. The rest of the
measurement then still reports the Rust side.
"""

from __future__ import annotations

import argparse
import json
import time
import wave
from pathlib import Path

import numpy as np
import torch


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="target/compare/voice")
    ap.add_argument("--script", default="crates/jeuvoice-omnivoice/tests/data/long_script.json")
    ap.add_argument("--scripts", default="tools/reference/omnivoice_scripts.json")
    ap.add_argument("--model", default="k2-fsa/OmniVoice")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--guidance", type=float, default=2.5)
    ap.add_argument("--num-step", type=int, default=32)
    return ap.parse_args()


def generation_config(args: argparse.Namespace) -> "object":
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    # The app's product settings, as `compare_voice_reference.py` uses them. The two chunk
    # settings stay at their defaults: 15 s per chunk and a 30 s threshold.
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


def level_db(value: float) -> float:
    return 20.0 * float(np.log10(value)) if value > 0.0 else float("-inf")


def wave_stats(audio: np.ndarray, rate: int) -> dict:
    x = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return {
        "samples": int(x.size),
        "seconds": x.size / rate,
        "rms": rms,
        "rms_db": level_db(rms),
        "peak": peak,
        "peak_db": level_db(peak),
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    script = json.loads(Path(args.script).read_text(encoding="utf-8"))
    specs = json.loads(Path(args.scripts).read_text(encoding="utf-8"))
    script_id = script["id"]
    text = script["text"]
    json_path = out / f"chunk_{script_id}.json"
    summary: dict = {
        "id": script_id,
        "skip": True,
        "reason": "",
        "text": text,
        "seed": args.seed,
        "settings": {
            "num_step": args.num_step,
            "guidance_scale": args.guidance,
            "t_shift": 0.1,
            "layer_penalty_factor": 5.0,
            "position_temperature": 5.0,
            "class_temperature": 0.0,
            "audio_chunk_duration": 15.0,
            "audio_chunk_threshold": 30.0,
        },
        "chunks": [],
    }

    def skip(reason: str) -> None:
        summary["skip"] = True
        summary["reason"] = reason
        print(f"skip the chunk reference: {reason}")
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        raise SystemExit(0)

    ref_audio = specs.get("ref_audio")
    ref_text = specs.get("ref_text")
    if not ref_audio or not ref_text:
        skip("the scripts file has no ref_audio and ref_text")
    if not Path(ref_audio).is_file():
        skip(f"the prompt clip is missing: {ref_audio}")

    try:
        from omnivoice import OmniVoice
        from omnivoice.utils.lora import load_lora_adapter

        started = time.perf_counter()
        model = OmniVoice.from_pretrained(args.model, device_map="cuda", dtype=torch.float16)
        if args.adapter:
            model = load_lora_adapter(model, args.adapter)
        model.eval()
        # As the app does: the audio tokenizer sits on the CPU, so the 4 GB card fits the model.
        model.audio_tokenizer = model.audio_tokenizer.to("cpu")
        torch.cuda.empty_cache()
        prompt = model.create_voice_clone_prompt(ref_audio=ref_audio, ref_text=ref_text)
        print(f"model loaded in {time.perf_counter() - started:.1f} s, sampling rate {model.sampling_rate}")
    except Exception as exc:  # noqa: BLE001 - any load failure is a skip, not a crash
        skip(f"the engine model did not load: {type(exc).__name__}: {exc}")

    rate = int(getattr(model, "sampling_rate", 24_000))
    frame_rate = int(model.audio_tokenizer.config.frame_rate)
    cfg = generation_config(args)

    # 1. Record the split rule that the render uses.
    import omnivoice.models.omnivoice as engine_module
    from omnivoice.utils.text import chunk_text_punctuation

    calls: list[dict] = []

    def recording_chunk_text(text: str, chunk_len: int, min_chunk_len=None):
        chunks = chunk_text_punctuation(text, chunk_len, min_chunk_len=min_chunk_len)
        calls.append({"chunk_len": int(chunk_len), "min_chunk_len": min_chunk_len, "chunks": list(chunks)})
        return chunks

    engine_module.chunk_text_punctuation = recording_chunk_text

    # 2. Record the task that reaches the chunked path: the frame count and the text length are
    # the two numbers of the `chunk_len` rule.
    box: dict[str, object] = {}
    original_chunked = model._generate_chunked

    def wrapped_chunked(task, config):
        box["target_len"] = int(task.target_lens[0])
        box["text_len"] = len(task.texts[0])
        return original_chunked(task, config)

    model._generate_chunked = wrapped_chunked

    # 3. Record the chunk tokens that the decoder receives.
    original = model._decode_and_post_process

    def wrapped(tokens, rms, config):
        if isinstance(tokens, list):
            box["chunks"] = [t.detach().to("cpu").numpy().astype(np.int32) for t in tokens]
        else:
            box["chunks"] = [tokens.detach().to("cpu").numpy().astype(np.int32)]
        return original(tokens, rms, config)

    model._decode_and_post_process = wrapped
    try:
        torch.manual_seed(args.seed)
        started = time.perf_counter()
        with torch.no_grad():
            audio = model.generate(
                text=text,
                voice_clone_prompt=prompt,
                language=specs.get("language", "tr"),
                speed=float(specs.get("speed", 1.0)),
                generation_config=cfg,
            )[0]
        render_s = time.perf_counter() - started
    finally:
        model._decode_and_post_process = original
        model._generate_chunked = original_chunked
        engine_module.chunk_text_punctuation = chunk_text_punctuation

    audio = np.asarray(audio, dtype=np.float32)
    wav_path = out / f"chunk_{script_id}.wav"
    write_wav(wav_path, audio, rate)

    token_chunks = box.get("chunks", [])
    if "target_len" not in box:
        skip("the render took the single path; the part did not pass the 750 frame threshold")
    if not calls or not token_chunks:
        skip("the render took no chunked path; the engine patched code did not run")
    rule = calls[0]
    if len(rule["chunks"]) != len(token_chunks):
        skip(f"the recorded rule found {len(rule['chunks'])} chunks and the decoder got {len(token_chunks)}")

    # The raw length of each chunk: one decode with no post-process, as the join does.
    device = model.audio_tokenizer.device
    chunk_rows = []
    total_frames = 0
    for index, (chunk_text, ids) in enumerate(zip(rule["chunks"], token_chunks)):
        total_frames += int(ids.shape[1])
        with torch.no_grad():
            raw = model.audio_tokenizer.decode(
                torch.from_numpy(ids.astype(np.int64)).to(device).unsqueeze(0)
            ).audio_values[0]
        raw = raw.float().cpu().numpy().reshape(-1)
        chunk_rows.append(
            {
                "index": index,
                "text": chunk_text,
                "chars": len(chunk_text),
                "frames": int(ids.shape[1]),
                "raw_samples": int(raw.size),
                "raw_seconds": raw.size / rate,
            }
        )

    summary.update(
        {
            "skip": False,
            "reason": "",
            "chunk_len": rule["chunk_len"],
            "min_chunk_len": rule["min_chunk_len"],
            "target_frames": box["target_len"],
            "text_len": box["text_len"],
            "frame_rate": frame_rate,
            "chunks": chunk_rows,
            "total_chunk_frames": total_frames,
            "render_s": render_s,
            "wav": str(wav_path),
            "wave": wave_stats(audio, rate),
        }
    )
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{script_id}: chunk_len {rule['chunk_len']} characters, {len(chunk_rows)} chunks, "
          f"{total_frames} frames in the chunks, render {render_s:.2f} s")
    for row in chunk_rows:
        print(f"  chunk {row['index']}: {row['chars']:4d} characters, {row['frames']:4d} frames, "
              f"{row['raw_seconds']:.2f} s")
        print(f"    {row['text']}")
    print(f"wave: {summary['wave']['seconds']:.2f} s, RMS {summary['wave']['rms_db']:.2f} dBFS, "
          f"peak {summary['wave']['peak_db']:.2f} dBFS")
    print(f"written to {wav_path} and {json_path}")


if __name__ == "__main__":
    main()
