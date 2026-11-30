r"""Write the engine's `trnorm.normalize` reference for Phase 5 work package P3.

Developer tool only. It runs the installed `trnorm.normalize`, no model and no GPU, over a
corpus of Turkish script lines, and writes the spoken form as JSON:

    engine\.venv\Scripts\python.exe -I tools\reference\trnorm_reference.py

| File | Content |
|---|---|
| `crates/jeuvoice-omnivoice/tests/data/trnorm_vectors.json` | `{category, input, output}` cases |

The corpus covers the rules of the speech path: cardinals 0 to 1000 and large numbers,
ordinals, decimals, percentages, thousands dots, dates, times, money, units, abbreviations,
symbols, ranges, phone-like numbers, brand names and clitics. A control group holds plain
sentences that must not change.

URLs, e-mail, IBAN and licence plates are not in the corpus: the Rust port leaves those rules
out on purpose. See the rule list in `docs/superpowers/plans/2026-11-26-rust-cuda-phase5-remove-engine.md`.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "engine")
from trnorm import normalize  # noqa: E402

ROOT = Path("tools/reference/engine_ref/fixtures")


def read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8").strip()


def corpus() -> list[tuple[str, list[str]]]:
    """(category, inputs). Keep the groups in the order of the normalizer's passes."""
    groups: list[tuple[str, list[str]]] = []

    groups.append(("cardinal", [str(n) for n in range(0, 1001)]))
    groups.append((
        "large",
        [
            "1001", "1234", "1.500", "12.345", "123.456", "1.000.000", "1.234.567",
            "2.500.000.000", "1.000.000.000.000", "9.999.999.999.999",
            "999.999.999.999.999", "1500000 kişi", "2.000.000 TL", "3 trilyon",
        ],
    ))
    groups.append((
        "ordinal",
        [
            "1. sınıf", "2. sırada", "3. Lig", "4. sıra", "5. kattayız", "10. yıl",
            "21. yüzyıl", "4'üncü", "2'nci", "3'ncü", "1'inci", "10'uncu", "100'üncü",
            "5'inci sınıf", "1. oldu", "II. Dünya Savaşı", "IV. Murat", "3. Ligde",
            "2024. yılında",
        ],
    ))
    groups.append((
        "decimal",
        [
            "3,5", "0,5", "1,5", "12,75", "3,14", "100,05", "2,50", "1.250,75",
            "5,5 kg", "1,5 litre", "0,25 oran", "3,5 milyon", "10,40 metre",
        ],
    ))
    groups.append((
        "percent",
        [
            "%15", "% 15", "%15'lik", "%15,5", "%5-10", "15%", "15%'lik", "‰5",
            "%50 indirim", "%100", "%0,5", "12,5%",
        ],
    ))
    groups.append((
        "thousands",
        [
            "1.500", "25.000", "1.250,75", "1.000.000", "12.500 TL", "1.500 kişi",
            "50.000", "25000", "25000 kişi", "2.500.000,50",
        ],
    ))
    groups.append((
        "date",
        [
            "21.11.2025", "21/11/2025", "21-11-2025", "1.5.2025", "2025-11-21",
            "2026/12/31", "2026.12.31", "11/2025", "01/2026", "21.11.2025'te",
            "2025-11-21'de", "3.11.2025 tarihinde", "21 Kasım 2025'te",
            "31.12.2025", "05.06.2024", "2024-01-05'te",
        ],
    ))
    groups.append((
        "time",
        [
            "14:30", "14.30", "saat 14.30", "saat 14.30'da", "09:05", "14:30:15",
            "14:30-16:00", "16.00-18.00 arası", "saat 3'te", "07:00", "23.59",
            "saat 09.15'te", "10:30'da",
        ],
    ))
    groups.append((
        "money",
        [
            "100 TL", "1.500,50 TL", "₺100", "$5", "€25", "£10", "5-10 TL",
            "25,50 TL'ye", "1000 dolar", "1.500 $", "100 TL'lik", "50 kuruş",
            "3,5 milyon TL", "₺1.250,75", "250 €", "10.000 TL'ye", "bin TL",
        ],
    ))
    groups.append((
        "unit",
        [
            "5 kg", "10 km", "30 °C", "20 m²", "5 GB", "3 kWh", "100 km/sa",
            "2,5 litre", "70 kg", "-5 derece", "12 cm", "500 MB", "3 m³",
            "20 °C'de", "10 m/sn",
        ],
    ))
    groups.append((
        "abbreviation",
        [
            "Dr. Ahmet", "Prof. Dr. Ayşe", "vb. devam", "No: 5", "No. 12", "Kat: 3",
            "D: 4", "Tel: 0555 555 55 55", "s. 12", "c. 3", "T.C.", "Sn. Müdür",
            "Ltd. Şti.", "A.Ş.", "M.Ö. 500", "Mah. Cumhuriyet Cad. No: 5",
            "yy. 20", "bkz. sayfa 5", "örn. bu", "Doç. Dr. Mehmet", "Arş. Gör. Zeynep",
            "Uzm. Dr. Ali", "Alb. Hasan", "Cad. 12", "Sok. 5", "faks: 0212",
        ],
    ))
    groups.append((
        "symbol",
        [
            "A & B", "3+5", "10-3", "x = 5", "±3", "~50 kişi", "#etiket",
            "@kullanici", "§5", "3x4", "12×8", "12*3", "Kadıköy/İstanbul",
            "ve/veya", "!!", "?!", "m²", "10²", "a³", "(a+b)²", "5 ≠ 6",
            "A4 kağıt", "5G", "MP3", "H2O", "COVID-19", "F-16", "GPT-3.5",
            "TR42648163",
        ],
    ))
    groups.append((
        "range",
        [
            "4-5", "13-17 arasında", "10-20 kg", "3-1", "6-6", "2023-24",
            "-5 - -2", "2-3 kişi", "1.000-2.000 TL", "5-10 dakika", "24-48 saat",
            "1-2", "90-95",
        ],
    ))
    groups.append((
        "web",
        [
            "https://example.com", "www.kaggle.com", "ali@example.com",
            "youtube.com/watch", "https://github.com/user/repo",
            "HTTP://WWW.EXAMPLE.COM/",
        ],
    ))
    groups.append((
        "iban",
        [
            "TR12 3456 7890 1234 5678 9012 34",
            "TR12 3456 7890 1234 5678 9012 34'e",
        ],
    ))
    groups.append((
        "plate",
        [
            "34 ABC 1234", "06 AB 123", "34 ABC 123 plaka", "07 K 1234'te",
        ],
    ))
    groups.append((
        "phone",
        [
            "0555 555 55 55", "0532 123 45 67", "+90 532 123 45 67",
            "(0212) 555 12 34", "0212 555 12 34", "444 1 555", "0850 222 33 44",
            "0212 555 12 34'ten", "numaranız 5551234567", "kod 4821",
            "PIN 1234", "sipariş numarası 2024001234", "TC 12345678901",
        ],
    ))
    groups.append((
        "name",
        [
            "Google'da ara", "iPhone'umdan", "Instagram'da", "YouTube'da",
            "WhatsApp'tan", "GitHub'da", "Python 3.12", "Excel'de", "Windows 11",
            "Netflix'te", "ChatGPT'ye", "Claude'a", "Rust dili", "Visual Studio Code",
        ],
    ))
    groups.append((
        "clitic",
        [
            "5 TL mi", "3 kişi mi?", "2 müdür", "2 müdür?", "2024'te mi",
            "5 lira de mi", "15.00'te mi", "4'üncü mü", "%15'lik mi",
        ],
    ))
    groups.append((
        "caps",
        [
            "İSTANBUL IŞIK altında parlıyordu.",
            "BU BİR TEST CÜMLESİDİR.",
            "SAAT 14:30'DA BAŞLAYACAK DÖRT ETKİNLİK",
            "TBMM BUGÜN TOPLANDI.",
        ],
    ))
    groups.append((
        "control",
        [
            read("script_tr.txt"),
            read("script_mixed.txt"),
            read("script_two_para.txt"),
            "Bugün hava çok güzel.",
            "Bir iki üç.",
            "Yarın sabah görüşürüz.",
            "The Last of Us harika bir oyun.",
            "Invincible'da oynadık. İki cümle daha.",
            "Kahvemi içip defterime bir şeyler yazdım.",
            "Joel sabah tünele giriyor.",
            "İkinci paragrafta Ellie bekliyordu.",
            "Bugün 2024 yılındayız.",
            "Saat üçte buluşalım.",
            "Yüzde elli indirim var.",
            "Birinci sınıf öğrencisi.",
            "Bu cümlede sayı yok.",
            "Türkçe konuşuyoruz.",
            "Kedim kanepede uyuyor.",
            "Kitabı masaya bıraktım.",
            "Hava çok soğuk, ceketini giy.",
            "Akşam yemeğinde balık var.",
        ],
    ))
    return groups


def main() -> None:
    out = Path("crates/jeuvoice-omnivoice/tests/data/trnorm_vectors.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for category, inputs in corpus():
        for text in inputs:
            payload.append({"category": category, "input": text, "output": normalize(text)})
        print(f"{category}: {len(inputs)} cases")
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out} with {len(payload)} cases")


if __name__ == "__main__":
    main()
