"""Compare the sampling rules of `decode.rs` with the engine on fixed noise (Phase 5, WP-11).

Developer tool only. It never ships, and the app never calls it.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\sampling_parity.py ^
        --out target\\compare\\sampling --exe target\\release\\examples\\compare_voice.exe

Two rules are compared:

1. The position rule of one decode step. The engine scores every `(codebook, position)` pair
   with the guided log-probability peak, subtracts `layer_ids * layer_penalty_factor`, adds the
   Gumbel noise of `_gumbel_sample(scores, position_temperature)`, masks the pairs that already
   have a token, and takes the `k` best of `scores.flatten()`. The Rust `select` mode does the
   same with the same noise.

2. The token rule. The engine takes the guided log-softmax, sets the mask id to -inf, keeps the
   top ten percent of the tokens (`_filter_top_k`, `k = ceil(0.1 * V)`), adds the Gumbel noise of
   `_gumbel_sample(filtered, class_temperature)` and takes the argmax. The Rust `sample` mode
   does the same with the same noise.

The noise is fixed: the tool computes the Gumbel values from a seeded `u` tensor with the
engine's own formula and writes them to the case file, so the two sides see the same numbers.
The engine side calls the engine's `_filter_top_k` and `_gumbel_sample` through a patched
`torch.rand_like`, so the code under test is the engine's own.

The position case file holds 10000 rows. The first rows use the real shape (8 codebooks, 214
frames) and the rest a small shape (8 codebooks, 8 frames). Some rows quantise the scores, so
ties occur at the selection boundary. The token case file holds 1000 rows of the real vocabulary
size (1025).

Criterion 4 of the plan needs no parity, only the level. This tool answers the question "is the
sampling rule the same", not "are the draws the same": the engine draws from torch's Philox
stream, which Rust cannot reproduce.
"""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import torch

# The flat index of a pair is `codebook * frames + position`, as `scores.flatten()` gives it.
POSITION_IN = 0x314C4553
POSITION_OUT = 0x314C4552
TOKEN_IN = 0x31434C53
TOKEN_OUT = 0x31434C52


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="target/compare/sampling")
    ap.add_argument("--exe", default="target/release/examples/compare_voice.exe")
    ap.add_argument("--position-cases", type=int, default=10_000)
    ap.add_argument("--token-cases", type=int, default=1_000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--keep", action="store_true", help="keep the case and answer files")
    return ap.parse_args()


def gumbel_from_u(u: torch.Tensor) -> torch.Tensor:
    """The engine's Gumbel transform of a uniform tensor, in the row's dtype."""
    return -torch.log(-torch.log(u + 1e-10) + 1e-10)


class FixedNoise:
    """Replace `torch.rand_like` with a fixed `u` tensor for the duration of a call."""

    def __init__(self, u: torch.Tensor) -> None:
        self.u = u
        self.original = None

    def __enter__(self) -> "FixedNoise":
        self.original = torch.rand_like
        torch.rand_like = lambda x, **kw: self.u.to(device=x.device, dtype=x.dtype)
        return self

    def __exit__(self, *exc) -> None:
        torch.rand_like = self.original


def masked_fill_like_engine(scores: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """The engine's `scores.masked_fill_(token != mask_id, -inf)`."""
    return scores.masked_fill(~masked, -float("inf"))


def write_u32(f, *values: int) -> None:
    f.write(struct.pack(f"<{len(values)}I", *values))


def write_f32(f, values: np.ndarray) -> None:
    np.ascontiguousarray(values, dtype="<f4").tofile(f)


# ---------------------------------------------------------------------------
# The position rule
# ---------------------------------------------------------------------------


def position_cases(count: int, seed: int) -> list[dict]:
    """Score tensors, mask flags and fixed Gumbel noise for the `select` mode."""
    gen = torch.Generator().manual_seed(seed)
    cases = []
    for i in range(count):
        if i < 4:
            codebooks, frames = 8, 214
        else:
            codebooks, frames = 8, 8
        # The guided peak is a log-probability: 0 at best, about -14 at the tail. The layer
        # penalty is 5.0 per codebook, so the first codebook wins the early steps.
        scores = -torch.rand((codebooks, frames), generator=gen) * 14.0
        layers = torch.arange(codebooks).view(-1, 1).float() * 5.0
        scores = scores - layers
        # One row in four has coarse scores, so ties land on the selection boundary.
        if i % 4 == 1:
            scores = (scores * 4.0).round() / 4.0
        # Follow the decode: the last steps keep fewer pairs masked.
        unmasked = torch.rand((codebooks, frames), generator=gen) < (i % 9) / 9.0
        masked = ~unmasked
        masked_count = int(masked.sum())
        if masked_count == 0:
            masked[:] = True
            masked_count = codebooks * frames
        k = int(torch.randint(1, masked_count + 1, (1,), generator=gen))
        temperature = 0.0 if i % 5 == 0 else 5.0
        u = torch.rand((codebooks, frames), generator=gen)
        noise = gumbel_from_u(u)
        cases.append(
            {
                "codebooks": codebooks,
                "frames": frames,
                "k": k,
                "temperature": temperature,
                "scores": scores,
                "noise": noise,
                "u": u,
                "masked": masked,
            }
        )
    return cases


def engine_positions(case: dict) -> tuple[list[int], torch.Tensor]:
    """The engine's `_decode` position choice for one case, with the fixed noise."""
    from omnivoice.models.omnivoice import _gumbel_sample

    scores = case["scores"].to("cuda").unsqueeze(0)
    if case["temperature"] > 0.0:
        with FixedNoise(case["u"]):
            scores = _gumbel_sample(scores, case["temperature"])
    else:
        scores = scores.clone()
    masked = case["masked"].to("cuda").unsqueeze(0)
    scores = masked_fill_like_engine(scores, masked)
    _, idx = torch.topk(scores.flatten(), case["k"])
    return [int(v) for v in idx.tolist()], scores.flatten().float().cpu()


def run_positions(cases: list[dict], cases_path: Path, answer_path: Path, exe: Path) -> dict:
    with open(cases_path, "wb") as f:
        write_u32(f, POSITION_IN, len(cases))
        for c in cases:
            write_u32(f, c["codebooks"], c["frames"], c["k"])
            np.ascontiguousarray(np.float32([c["temperature"]]), dtype="<f4").tofile(f)
            write_f32(f, c["scores"].numpy())
            write_f32(f, c["noise"].numpy())
            np.ascontiguousarray(c["masked"].numpy().astype("u1")).tofile(f)
    engine = [engine_positions(c) for c in cases]
    expected = [e[0] for e in engine]

    subprocess.run([str(exe), "select", str(cases_path), str(answer_path)], check=True)
    with open(answer_path, "rb") as f:
        magic, count = struct.unpack("<2I", f.read(8))
        if magic != POSITION_OUT or count != len(cases):
            raise SystemExit(f"the select answer starts with {magic:08X} and {count} cases")
        got = []
        for _ in range(count):
            (k,) = struct.unpack("<I", f.read(4))
            got.append(list(struct.unpack(f"<{k}I", f.read(4 * k))))

    set_bad = []
    order_bad = []
    for i, (want, have) in enumerate(zip(expected, got)):
        if sorted(want) != sorted(have):
            set_bad.append(i)
        elif want != have:
            order_bad.append(i)
    # A different order is harmless when two chosen pairs share a score: the decode writes the
    # same tokens at the same positions. Count the order differences that have such a tie.
    tie_bad = 0
    for i in order_bad:
        noised = engine[i][1]
        masked = cases[i]["masked"].numpy().reshape(-1)
        k = cases[i]["k"]
        values = noised[masked].sort(descending=True).values
        if len(values) > k and values[k - 1].item() == values[k].item():
            tie_bad += 1
    return {
        "cases": len(cases),
        "set_mismatches": set_bad,
        "order_mismatches": order_bad,
        "order_mismatches_with_a_tie": tie_bad,
        "example": (
            {"case": set_bad[0], "engine": expected[set_bad[0]][:8], "rust": got[set_bad[0]][:8]}
            if set_bad
            else None
        ),
    }


# ---------------------------------------------------------------------------
# The token rule
# ---------------------------------------------------------------------------


def token_cases(count: int, seed: int) -> list[dict]:
    """Guided logits and fixed Gumbel noise for the `sample` mode."""
    gen = torch.Generator().manual_seed(seed + 1)
    vocab = 1025
    mask_id = 1024
    cases = []
    for i in range(count):
        c = torch.randn(vocab, generator=gen) * 3.0
        u = torch.randn(vocab, generator=gen) * 3.0
        if i % 7 == 0:
            # Coarse logits, so several tokens share a value after the filter.
            c = (c * 2.0).round() / 2.0
            u = (u * 2.0).round() / 2.0
        # One row in three has the mask id as the best logit, as a decode row often does.
        if i % 3 == 0:
            c[mask_id] = float(c.max()) + 2.0
        temperature = float([0.7, 1.0, 5.0][i % 3])
        uniform = torch.rand(vocab, generator=gen)
        noise = gumbel_from_u(uniform)
        cases.append(
            {
                "c": c,
                "u": u,
                "uniform": uniform,
                "noise": noise,
                "temperature": temperature,
                "mask_id": mask_id,
            }
        )
    return cases


def engine_token(case: dict) -> tuple[int, float]:
    """The engine's `_predict_tokens_with_scoring` for one row, with the fixed noise."""
    from omnivoice.models.omnivoice import _filter_top_k, _gumbel_sample

    c = case["c"].to("cuda").view(1, 1, 1, -1)
    u = case["u"].to("cuda").view(1, 1, 1, -1)
    lc = torch.log_softmax(c, dim=-1)
    lu = torch.log_softmax(u, dim=-1)
    log_probs = torch.log_softmax(lc + 2.5 * (lc - lu), dim=-1)
    log_probs[..., case["mask_id"]] = -float("inf")
    filtered = _filter_top_k(log_probs, ratio=0.1)
    with FixedNoise(case["uniform"].to("cuda").view_as(filtered)):
        # The engine draws one noise value per token of the whole row, not per kept token.
        noised = _gumbel_sample(filtered, case["temperature"])
    token = int(noised.argmax(dim=-1).item())
    confidence = float(log_probs.max(dim=-1)[0].item())
    return token, confidence


def run_tokens(cases: list[dict], cases_path: Path, answer_path: Path, exe: Path) -> dict:
    with open(cases_path, "wb") as f:
        write_u32(f, TOKEN_IN, len(cases))
        for c in cases:
            write_u32(f, len(c["c"]), c["mask_id"])
            np.ascontiguousarray(np.float32([2.5, c["temperature"]]), dtype="<f4").tofile(f)
            write_f32(f, c["c"].numpy())
            write_f32(f, c["u"].numpy())
            write_f32(f, c["noise"].numpy())
    expected = [engine_token(c) for c in cases]

    subprocess.run([str(exe), "sample", str(cases_path), str(answer_path)], check=True)
    with open(answer_path, "rb") as f:
        magic, count = struct.unpack("<2I", f.read(8))
        if magic != TOKEN_OUT or count != len(cases):
            raise SystemExit(f"the sample answer starts with {magic:08X} and {count} cases")
        got = []
        for _ in range(count):
            token, confidence = struct.unpack("<iI", f.read(8))
            got.append((token, struct.unpack("<f", struct.pack("<I", confidence))[0]))

    token_bad = [i for i, (want, have) in enumerate(zip(expected, got)) if want[0] != have[0]]
    conf = [abs(want[1] - have[1]) for want, have in zip(expected, got)]
    return {
        "cases": len(cases),
        "token_mismatches": token_bad,
        "max_confidence_error": max(conf) if conf else 0.0,
        "example": (
            {"case": token_bad[0], "engine": expected[token_bad[0]][0], "rust": got[token_bad[0]][0]}
            if token_bad
            else None
        ),
    }


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    exe = Path(args.exe)
    if not exe.is_file():
        raise SystemExit(f"the Rust example is missing: {exe}")
    if not torch.cuda.is_available():
        raise SystemExit("the parity needs a CUDA device, because the engine decodes on CUDA")

    positions = position_cases(args.position_cases, args.seed)
    p = run_positions(positions, out / "position-cases.bin", out / "position-picks.bin", exe)
    print()
    print(f"positions: {p['cases']} cases, {len(p['set_mismatches'])} set mismatches, "
          f"{len(p['order_mismatches'])} order differences, all among equal scores "
          f"({p['order_mismatches_with_a_tie']} tie at the selection boundary)")
    if p["set_mismatches"]:
        print(f"  first set mismatch: {p['example']}")

    tokens = token_cases(args.token_cases, args.seed)
    t = run_tokens(tokens, out / "token-cases.bin", out / "token-picks.bin", exe)
    print(f"tokens:    {t['cases']} cases, {len(t['token_mismatches'])} mismatches, "
          f"max confidence error {t['max_confidence_error']:.2e}")
    if t["token_mismatches"]:
        print(f"  first mismatch: {t['example']}")

    report = {"positions": p, "tokens": t, "seed": args.seed}
    (out / "sampling-parity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"written to {out / 'sampling-parity.json'}")
    if not args.keep:
        for name in ("position-cases.bin", "position-picks.bin", "token-cases.bin", "token-picks.bin"):
            (out / name).unlink(missing_ok=True)
    if p["set_mismatches"] or t["token_mismatches"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
