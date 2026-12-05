# Pronunciation data

The pronunciation dictionary of `jeuvoice_core::pronounce` uses these files:

| File | Content | Source |
|---|---|---|
| `pron_circumflex.tsv` | `plain<TAB>circumflex`, the circumflex restore | `turkce_vurgu/veri` and `turkce_vurgu/sapka.py` |
| `turkish_words.txt` | Turkish word list for the foreign flag | `turkce_vurgu/veri` (`kokler`, `ozel`, `adlar`) and the tr3 corpus `top_words` |
| `pron_builtin.tsv` | the user-approved foreign name table | the listening test of 2026-12-05 |

`turkce_vurgu` code is MIT. Its `veri/` dictionary files come from Vikisözlük and are
**CC BY-SA 4.0**. The output files keep this note. The generator is
`D:\MLProjelerim\tts_lab\scripts\build_pron_data.py`.

The homophone pairs and the English letter rules are in `src/pronounce.rs`.
