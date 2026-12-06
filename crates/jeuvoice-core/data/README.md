# Pronunciation data

The pronunciation dictionary of `jeuvoice_core::pronounce` uses these files:

| File | Content | Source |
|---|---|---|
| `pron_circumflex.tsv` | `plain<TAB>circumflex`, the circumflex restore | `turkce_vurgu/veri` and `turkce_vurgu/sapka.py` |
| `turkish_words.txt` | Turkish word list for the foreign flag | `turkce_vurgu/veri` (`kokler`, `ozel`, `adlar`) and the tr3 corpus `top_words` |
| `pron_builtin.tsv` | the user-approved foreign name table | the listening test of 2026-12-05 |
| `pron_foreign_open.tsv` | reviewed foreign name list, `written<TAB>spoken<TAB>source` | ahenk, seslen, chatterbox, user-review (below) |
| `pron_g2p_en.tsv` | compact CMUdict ARPAbet subset | CMUdict (BSD-2) |
| `pron_g2p_ipa.tsv` | IPA names for French, German, Spanish, Italian | ipa-dict, WikiPron (below) |
| `pron_g2p_known.tsv` | English keys already in the approved dictionary, so the spelling rule keeps their old vowels | the 2026-12-06 review |

`turkce_vurgu` code is MIT. Its `veri/` dictionary files come from Vikisözlük and are
**CC BY-SA 4.0**. The output files keep this note. The generator is
`D:\MLProjelerim\tts_lab\scripts\build_pron_data.py`.

The homophone pairs and the English letter rules are in `src/pronounce.rs`.

## pron_foreign_open.tsv

Merged by `D:\MLProjelerim\tts_lab\scripts\merge_pron_foreign.py`.

- **ahenk-turkish-tts**, `FOREIGN_NAMES`
  - URL: https://github.com/ozguradmin/ahenk-turkish-tts
  - License: Apache License 2.0.
  - Attribution: Copyright (c) the ahenk-turkish-tts contributors.
  - The full Apache-2.0 text is the repository `LICENSE` file (the app itself is Apache-2.0).
  - NOTICE: this product includes data developed by the ahenk-turkish-tts project.
- **seslen-tr/turkce-normalize**, `YABANCI_ADLAR`
  - URL: https://github.com/seslen-tr/turkce-normalize
  - License: MIT. Copyright (c) the seslen-tr/turkce-normalize contributors.
- **chatterbox-tr-tts**, `telaffuz.txt`
  - URL: https://github.com/CikolataliPuding/chatterbox-tr-tts
  - License: MIT. Copyright (c) the chatterbox-tr-tts contributors.

The 2026-12-06 review approved every row. It edited 27 merged rows and added 100
converter rows. The file now has 309 rows. `user-review` wins a conflict, then the user
table, ahenk, seslen, chatterbox. User-review rows are user-authored; they carry no
third-party license. Only rows whose source is `user-review` apply automatically. A row
from ahenk, seslen, chatterbox or the converter is a suggestion: the user accepts it in
the panel. The 10 names in `pron_builtin.tsv` still come first.

The merge tool is `D:\MLProjelerim\tts_lab\scripts\merge_pron_foreign.py`; the review
apply tool is `D:\MLProjelerim\tts_lab\scripts\apply_pron_review.py`.

## pron_g2p_en.tsv

A compact subset of **CMUdict** (Carnegie Mellon Pronouncing Dictionary).

- URL: http://www.speech.cs.cmu.edu/cgi-bin/cmudict
- License: BSD-2-Clause.
- Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.
- Redistribution and use in source and binary forms, with or without modification, are
  permitted provided that the copyright notice, this list of conditions and the following
  disclaimer are kept. Redistributions in binary form must reproduce them in the
  documentation. Neither the name of Carnegie Mellon University nor the names of its
  contributors may be used to endorse the product without written permission.
- THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY "AS IS" AND ANY EXPRESS OR
  IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
  MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL
  CARNEGIE MELLON UNIVERSITY BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
  EXEMPLARY, OR CONSEQUENTIAL DAMAGES ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE.

The subset keeps CMUdict entries that are in a 91,910-name US census list, plus every gold
word. The name list is `smashew/NameDatabases` (US Census names; facts, no license claimed).
The generator is `D:\MLProjelerim\tts_lab\scripts\build_pron_g2p_data.py`.

## pron_g2p_ipa.tsv

IPA names for French, German, Spanish and Italian. The file is a derived database.
Because it contains German and Italian CC BY-SA data, **the whole file is distributed
under CC BY-SA 4.0**. Attribution:

- **ipa-dict** (https://github.com/open-dict-data/ipa-dict), MIT repository.
  - French `fr_FR`: MIT (repository default).
  - Spanish `es_ES`: MIT (repository default; generated with the Spanish pronunciation
    rules script).
  - German `de`: **CC BY-SA 4.0**, from `devio-at/german-ipa-dict`, based on Wiktionary.
- **WikiPron** (https://github.com/CUNY-CL/wikipron), code Apache-2.0, data CC BY-SA 4.0.
  - Italian `ita_latn_broad`: CC BY-SA 4.0, from Wiktionary.
- **CC BY-SA 4.0**: https://creativecommons.org/licenses/by-sa/4.0/

The German subset is limited to capitalized names with common German name endings
(`-stein`, `-berg`, `-mann`, `-witz`, ...), because German capitalizes every noun.
The French, Spanish and Italian subsets keep capitalized proper names. The generator adds
every gold word. See `D:\MLProjelerim\tts_lab\docs\ipa_turkce_okunus.md` for sizes and
accuracy.

## Suggestion order

`src/pronounce.rs` uses this order for a flagged word:

1. the user dictionary (applied automatically),
2. `pron_builtin.tsv` (user-approved, applied automatically),
3. `pron_foreign_open.tsv` rows whose source is `user-review` (applied automatically);
   the other rows are suggestions that wait for the user,
4. `pron_g2p::suggest` (suggestion, waits for the user),
5. the old English letter rules (suggestion, waits for the user).
