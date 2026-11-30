"""Write the style-instruction vectors from the engine's `_resolve_instruct`.

Developer tool. It calls the engine's own normalizer, so the Rust port can be
compared with it exactly. It writes
`crates/jeuvoice-omnivoice/tests/data/instruct_vectors.json`, which is committed.

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\instruct_reference.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "crates/jeuvoice-omnivoice/tests/data/instruct_vectors.json"

sys.path.insert(0, str(ROOT / "engine/.venv/Lib/site-packages"))

from omnivoice.models.omnivoice import _resolve_instruct  # noqa: E402

ZH = re.compile(r"[\u4e00-\u9fff]")

CASES = [
    (None, "merhaba"),
    ("", "merhaba"),
    ("   ", "merhaba"),
    ("male", "hello"),
    ("Male", "hello"),
    ("  female  ", "hello"),
    ("male,young adult,high pitch", "hello"),
    ("male，young adult", "hello"),
    ("male,  young adult ,  high pitch", "hello"),
    ("MALE, YOUNG ADULT", "hello"),
    ("male, young adult, high pitch", "merhaba"),
    ("female, indian accent", "hello"),
    ("elderly, very low pitch, whisper", "hello"),
    ("child, moderate pitch", "hello"),
    ("male, young adult", "你好"),
    ("female, british accent", "你好"),
    ("男，青年", "你好"),
    ("男，青年", "hello"),
    ("耳语", "hello"),
    ("男，河南话", "hello"),
    ("male, british accent", "你好"),
    ("女，四川话", "你好"),
    ("male, femal", "hello"),
    ("male, female", "hello"),
    ("男，male", "hello"),
    ("女，河南话, american accent", "hello"),
    ("foo", "hello"),
    ("male, male", "hello"),
    ("young adult, child", "hello"),
]


def main() -> None:
    cases = []
    for instruct, text in CASES:
        use_zh = bool(text and ZH.search(text))
        case = {"instruct": instruct, "text": text, "use_zh": use_zh}
        try:
            case["ok"] = True
            case["out"] = _resolve_instruct(instruct, use_zh=use_zh)
        except ValueError:
            case["ok"] = False
            case["error"] = "ValueError"
        cases.append(case)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"cases": cases}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
