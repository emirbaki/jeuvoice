"""Render one sentence with no voice prompt in the Python engine, for the no-prompt comparison.

Developer tool only. It never ships, and the app never calls it. It is the engine side of the
Phase 5 "no-prompt voice" work package: the same sentence, the same settings and the same seed as
`crates/jeuvoice-omnivoice/examples/no_prompt.rs`, but with `voice_clone_prompt=None`, no
`ref_text` and no `ref_audio`.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\noprompt_reference.py ^
        --out target\\compare\\voice

It writes, for the mode it renders:

| File | Content |
|---|---|
| `noprompt_engine_<mode>.wav` | the finished wave of `generate` |
| `noprompt_engine_<mode>.tokens` | the `[8, T]` tokens as little-endian i32, codebook-major |
| `noprompt_engine_<mode>.layout.json` | the style ids, the text ids, the combined text and the frame count |

The layout file is the piece-by-piece record: it holds the exact `style_text` that
`_prepare_inference_inputs` builds (no `<|denoise|>`, because there is no reference audio), the
token ids of that text, the exact `full_text` of `_combine_text` and its wrapped token ids, and
the target length that `_estimate_target_tokens` gave.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

TEXT = "Bugün hava çok güzeldi ve parkta yürüdük."
LANGUAGE = "tr"
SPEED = 1.0
SEED = 42


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="target/compare/voice")
    ap.add_argument("--mode", default="product", choices=("product", "det"))
    ap.add_argument("--model", default="k2-fsa/OmniVoice")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--text", default=TEXT)
    return ap.parse_args()


def generation_config(mode: str) -> "object":
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    return OmniVoiceGenerationConfig(
        num_step=32,
        guidance_scale=2.5,
        t_shift=0.1,
        layer_penalty_factor=5.0,
        position_temperature=5.0 if mode == "product" else 0.0,
        class_temperature=0.0,
        denoise=True,
        preprocess_prompt=True,
        postprocess_output=True,
    )


def write_wav(path: Path, audio: np.ndarray, rate: int) -> None:
    import wave

    x = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    data = (x * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())


def style_text_of(denoise: bool, has_ref_audio: bool, lang, instruct) -> str:
    """The `style_text` of `_prepare_inference_inputs`, character for character."""
    style_text = ""
    if denoise and has_ref_audio:
        style_text += "<|denoise|>"
    style_text += f"<|lang_start|>{lang if lang else 'None'}<|lang_end|>"
    style_text += f"<|instruct_start|>{instruct if instruct else 'None'}<|instruct_end|>"
    return style_text


def ids_of(tokenizer, text: str) -> list[int]:
    return tokenizer(text, return_tensors="pt").input_ids[0].tolist()


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from omnivoice import OmniVoice
    from omnivoice.models.omnivoice import _combine_text, _tokenize_with_nonverbal_tags
    from omnivoice.utils.lora import load_lora_adapter

    started = time.perf_counter()
    model = OmniVoice.from_pretrained(args.model, device_map="cuda", dtype=torch.float16)
    if args.adapter:
        model = load_lora_adapter(model, args.adapter)
    model.eval()
    model.audio_tokenizer = model.audio_tokenizer.to("cpu")
    torch.cuda.empty_cache()
    print(f"model loaded in {time.perf_counter() - started:.1f} s, no prompt")

    cfg = generation_config(args.mode)
    rate = int(getattr(model, "sampling_rate", 24_000))

    # The task, built exactly as `generate` builds it with no prompt and no reference audio.
    task = model._preprocess_all(
        text=[args.text],
        language=[LANGUAGE],
        ref_text=[None],
        ref_audio=[None],
        voice_clone_prompt=[None],
        instruct=[None],
        preprocess_prompt=cfg.preprocess_prompt,
        speed=[SPEED],
        duration=[None],
        normalize_text=False,
    )
    target_len = int(task.target_lens[0])
    lang = task.langs[0]
    instruct = task.instructs[0]
    ref_text = task.ref_texts[0]
    ref_tokens = task.ref_audio_tokens[0]
    style_text = style_text_of(cfg.denoise, ref_tokens is not None, lang, instruct)
    full_text = _combine_text(ref_text=ref_text, text=args.text)
    wrapped = f"<|text_start|>{full_text}<|text_end|>"
    style_ids = ids_of(model.text_tokenizer, style_text)
    text_ids = _tokenize_with_nonverbal_tags(wrapped, model.text_tokenizer)[0].tolist()
    layout = model._prepare_inference_inputs(
        args.text, target_len, ref_text, ref_tokens, lang, instruct, cfg.denoise
    )
    print(f"target length {target_len} frames, style ids {style_ids}, text ids {len(text_ids)}")

    box: dict[str, np.ndarray] = {}
    original = model._decode_and_post_process

    def wrapped_decode(tokens, rms, config):
        one = tokens[0] if isinstance(tokens, list) else tokens
        box["tokens"] = one.detach().to("cpu").numpy().astype(np.int32)
        return original(tokens, rms, config)

    model._decode_and_post_process = wrapped_decode
    try:
        torch.manual_seed(SEED)
        with torch.no_grad():
            audio = np.asarray(
                model.generate(
                    text=args.text,
                    voice_clone_prompt=None,
                    language=LANGUAGE,
                    speed=SPEED,
                    generation_config=cfg,
                )[0],
                dtype=np.float32,
            )
    finally:
        model._decode_and_post_process = original

    tokens = box["tokens"]
    stem = out / f"noprompt_engine_{args.mode}"
    write_wav(stem.with_suffix(".wav"), audio, rate)
    np.ascontiguousarray(tokens, dtype="<i4").tofile(str(stem.with_suffix(".tokens")))
    record = {
        "mode": args.mode,
        "text": args.text,
        "language": lang,
        "instruct": instruct,
        "ref_text": ref_text,
        "has_ref_audio_tokens": ref_tokens is not None,
        "style_text": style_text,
        "style_ids": [int(v) for v in style_ids],
        "combined_text": full_text,
        "text_ids": [int(v) for v in text_ids],
        "target_len": target_len,
        "tokens_frames": int(tokens.shape[1]),
        "input_len": int(layout["input_ids"].shape[2]),
        "audio_mask_ones": int(layout["audio_mask"].sum().item()),
        "input_ids_row0_head": [int(v) for v in layout["input_ids"][0, 0, :40].tolist()],
        "audio_s": len(audio) / rate,
        "seed": SEED,
    }
    stem.with_suffix(".layout.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(
        f"{args.mode}: {tokens.shape[1]} frames, {len(audio) / rate:.2f} s of audio, "
        f"input {record['input_len']} positions, {record['audio_mask_ones']} audio"
    )
    print(f"written to {stem.with_suffix('.wav')}")


if __name__ == "__main__":
    main()
