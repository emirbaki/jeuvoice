"""Build the word set of the text sweep.

Sources: the Turkish word list, the bench sentences, and every sentence-like string of the
training files under data (jsonl, txt, tsv). Inflections of the list roots are added with the
vowel-harmony rules, because the list holds roots.

Writes `words.txt` (one written form per line, the capitalized variant wins), `sources.tsv`
(the lowercased form and the sources that hold it) and `sources.json` (the counts).
"""
import json
import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(r"D:\MLProjelerim\tts_lab")
REPO = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "text_sweep"
OUT.mkdir(parents=True, exist_ok=True)

TR = "abcçdefgğhıijklmnoöprsştuüvyzâîû"
WORD = re.compile("[" + TR + TR.upper() + "]+")
FULL = re.compile("^[" + TR + TR.upper() + "]{2,}$")


def tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def looks_like_text(value: str) -> bool:
    if len(value) < 3 or len(value) > 2000:
        return False
    if "\\" in value or "/" in value or "://" in value:
        return False
    if value.lower().endswith((".wav", ".npy", ".json", ".jsonl", ".txt", ".mp3", ".flac", ".tsv")):
        return False
    return True


forms: dict[str, list] = {}


def add(word: str, flag: str) -> None:
    low = tr_lower(word)
    if len(low) < 2:
        return
    entry = forms.get(low)
    if entry is None:
        forms[low] = [word, {flag}]
        return
    entry[1].add(flag)
    if not any(c.isupper() for c in entry[0]) and any(c.isupper() for c in word):
        entry[0] = word


raw = [w for w in (REPO / "crates/jeuvoice-core/data/turkish_words.txt").read_text(encoding="utf-8").split() if w]
roots = [w for w in raw if FULL.match(w)]
for root in roots:
    add(root, "list")
print(f"turkish_words.txt roots: {len(raw)}, kept {len(roots)}, dropped {len(raw) - len(roots)}")

for line in (ROOT / "data/bench/sentences.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    for word in WORD.findall(item["text"]):
        add(word, "bench")
print("words after the bench:", len(forms))

files = 0
for path in sorted((ROOT / "data").rglob("*")):
    if not path.is_file() or path.suffix.lower() not in (".jsonl", ".json", ".txt", ".tsv"):
        continue
    files += 1
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    if path.suffix.lower() == ".jsonl":
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            stack = [item]
            while stack:
                value = stack.pop()
                if isinstance(value, dict):
                    stack.extend(value.values())
                elif isinstance(value, list):
                    stack.extend(value)
                elif isinstance(value, str) and looks_like_text(value):
                    for word in WORD.findall(value):
                        add(word, "corpus")
    else:
        for word in WORD.findall(text):
            add(word, "corpus")
print("words after the corpus:", len(forms), "from", files, "files")

VO = {"a": "a", "ı": "ı", "e": "e", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}


def harmony(root: str, suffix: str) -> str:
    vowels = "aeıioöuü"
    last = next((c for c in reversed(root) if c in vowels), "a")
    two = "a" if last in "aı" else "e"
    four = VO[last]
    out = suffix.replace("A", two).replace("I", four)
    return out.replace("U", four)


SUFFIXES = [
    "lAr", "A", "yA", "I", "yI", "dA", "tA", "ndA", "dAn", "tAn", "ndAn",
    "In", "nIn", "sI", "lArI", "lArIn", "lArdA", "lArdAn", "lI", "lIk", "sIz",
    "cI", "cA", "ki", "dAki", "ImIz", "lArIndA",
]
before = len(forms)
for root in roots:
    for suffix in SUFFIXES:
        add(root + harmony(root, suffix), "inflection")
inflections = len(forms) - before
print("inflections added:", inflections)

lines = sorted(forms.items())
(OUT / "words.txt").write_text("\n".join(v[0] for _, v in lines) + "\n", encoding="utf-8")
(OUT / "sources.tsv").write_text("\n".join(f"{low}\t{','.join(sorted(v[1]))}" for low, v in lines) + "\n", encoding="utf-8")
counts = {
    "roots_in_file": len(raw),
    "roots_kept": len(roots),
    "roots_dropped_not_letters": len(raw) - len(roots),
    "words": len(forms),
    "inflections": inflections,
    "corpus_files": files,
    "with_corpus": sum(1 for _, v in lines if "corpus" in v[1]),
    "with_bench": sum(1 for _, v in lines if "bench" in v[1]),
    "with_list": sum(1 for _, v in lines if "list" in v[1]),
}
(OUT / "sources.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
print("total unique words:", len(forms))
print(json.dumps(counts, indent=1))
