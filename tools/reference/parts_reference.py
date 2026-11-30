"""Write the engine's `plan_parts` reference for Phase 5 work package P2.

Developer tool only. It runs the engine's `plan_parts` (`tools/reference/engine_ref/text.py`), no model and no
GPU, and writes the parts as JSON:

    engine\\.venv\\Scripts\\python.exe -I tools\\reference\\parts_reference.py

| File | Content |
|---|---|
| `crates/jeuvoice-omnivoice/tests/data/parts_vectors.json` | cases with script, terms and parts |

The cases avoid digits, dates and abbreviations: the engine runs `trnorm.normalize` before the
cleaning and that step is not ported yet.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "tools/reference")
from engine_ref.text import plan_parts  # noqa: E402

ROOT = Path("tools/reference/engine_ref/fixtures")


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8").strip()


def cases() -> list[dict]:
    last = "The Last of Us"
    return [
        {"name": "turkish", "script": read("script_tr.txt"), "en": [], "quote": [], "respell": []},
        {"name": "mixed", "script": read("script_mixed.txt"), "en": [last], "quote": [last], "respell": []},
        {"name": "two_paragraphs", "script": read("script_two_para.txt"), "en": [], "quote": [], "respell": []},
        {
            "name": "apostrophe_and_respell",
            "script": "Invincible'da oynadık. İki cümle daha.",
            "en": [],
            "quote": [],
            "respell": [["Invincible", "İnvinsibl"]],
        },
        {
            "name": "english_in_the_middle",
            "script": "Bu Türkçe. The Last of Us harika. Yine Türkçe.",
            "en": [last],
            "quote": [],
            "respell": [],
        },
        {
            "name": "blanks_and_spaces",
            "script": "  Bir   iki.  \n\n\n  Üç   dört.  \n\n  Beş.  ",
            "en": [],
            "quote": [],
            "respell": [],
        },
        {
            "name": "digits_in_text",
            "script": "Bugün 2024 yılındayız. Saat 14.30'da görüşelim. %15 indirim var.",
            "en": [],
            "quote": [],
            "respell": [],
        },
        {
            "name": "money_and_date",
            "script": "21.11.2025'te 1.500,50 TL ödedim. 5 kg elma aldım.",
            "en": [],
            "quote": [],
            "respell": [],
        },
    ]


def main() -> None:
    out = Path("crates/jeuvoice-omnivoice/tests/data/parts_vectors.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for case in cases():
        parts = plan_parts(case["script"], case["en"], case["quote"], [tuple(r) for r in case["respell"]])
        payload.append(
            {
                **case,
                "parts": [
                    {"index": p.index, "paragraph": p.paragraph, "language": p.language, "text": p.text}
                    for p in parts
                ],
            }
        )
        print(f"{case['name']}: {len(parts)} parts")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
