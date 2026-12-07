# Text sweep: wrong rewrites before the tokenizer

Date: 2026-12-07
Branch: `text-sweep`, from `main` (5ed082e, the insan fix). Worktree
`C:\Users\emir-\orca\workspaces\jeuvoice\bench`. No merge, no push.

The insan bug was one row of the circumflex table plus a suffix chain: `insa` + `n` = `insan`. This
round runs a large word set through the same text path the model gets (`plan_parts_pron` with an
empty user table) and classifies every change.

**Result in one line:** 2,106,974 words swept, 326,182 changed. One wrong change on a normal
Turkish word, `Sap` -> `Es ey pi`, and it is fixed at the rule level. 18 changes need the user (six
given names that are homographs, twelve rows whose modern spelling has no circumflex). 577 folds
are on non-Turkish words of the training text and are left alone.

## 1. The word set

| source | words |
|---|---|
| `turkish_words.txt` | 22,273 entries, 46 not letter-only (dropped), 22,227 roots |
| the 47 bench sentences | 408 |
| the training data under `D:\MLProjelerim\tts_lab\data` (jsonl, json, txt, tsv; 533 files) | 1,559,839 |
| generated inflections of the roots (27 suffixes, vowel harmony) | 542,115 |
| **unique words** (case-insensitive) | **2,106,974** |

A word was run alone and in the sentence `Bu <word> bugün.`. The sentence added no change of its
own in any of the 2.1 million runs. The tool is
`crates/jeuvoice-omnivoice/tests/text_sweep.rs`, an `#[ignore]` test that reads `words.txt`, writes
`sweep.tsv` and asserts nothing. 16 threads, about 25 minutes.

## 2. The result

| rule | changed | correct | wrong | needs the user |
|---|---|---|---|---|
| case fold (`turkish_lower`) | 323,681 | 323,681 | 0 | 0 |
| circumflex table | 1,668 | 1,091 on listed words and inflections | 0 | 18 |
| dictionary (built-in + approved open rows) | 76 | 75 | 1 | 0 |
| normalize (acronyms, names, numbers) | 757 | 756 | 0 | 1 |
| **total** | **326,182** | | **1** | **19** |

The case fold is every capitalized word: the model reads lowercase Turkish, `I -> ı` and
`İ -> i`. No row gives anything other than that lowercasing.

## 3. The fix

`Sap` -> `Es ey pi`. The approved open list has the company row `SAP -> es ey pi`. The lookup
lowercased both sides, so the normal Turkish word `sap` (a stem, a handle) matched it and the model
was asked to spell the company name.

The rule in `jeuvoice-core/src/pronounce.rs`: an ALL-CAPS table key that is also a normal Turkish
word matches an ALL-CAPS token only.

* `SAP` -> `Es ey pi` (the company)
* `Sap`, `sap` -> `sap` (the Turkish word)
* `ibm` -> `aybiem` still, because `ibm` is not a Turkish word

`case_ok` and `is_all_caps` are the new helpers. `user_map` keeps the key as written, so the rule
reaches the project dictionary as well as the built-in tables and the phrase tables. The test is
`an_all_caps_row_matches_only_an_all_caps_word`; it also checks that a mixed-case row (`Beethoven`)
still matches in any case.

This is the same class as the insan bug: a table key that is too eager by case instead of by
suffix. It changes one word in the sweep and no test changed.

## 4. Needs the user

The full table with the two readings is in the report (`outputs/text_sweep/report.md`). Short form:

* **Six given names** that are homographs of a common noun: Erkan / *erkân*, Abide / *âbide*,
  Hadise / *hâdise*, Lale / *lâle*, Bela / *belâ*, Kamil / *kâmil*. The rule cannot tell a name
  from a sentence-initial noun without a name list.
* **Twelve rows whose modern TDK spelling has no circumflex**: bela, fani, hadise, halbuki, hatta,
  lale, nahoş, namevcut, namert, natamam, rengarenk, telaffuz. The table comes from Vikisözlük,
  which keeps the etymological hat. Removing a row is a data policy, not a rule, so nothing was
  changed.
* **`server` -> `sörvır`**: the English loan in the name table against the Turkish given name
  Server.
* **`AS`, `AF`, `EM`** in an ALL-CAPS line are spelled out (`a se`, ...), which is right for the
  acronym and wrong for the word. An ALL-CAPS word is not a normal Turkish word, so it is not
  counted.

## 5. Noise on non-Turkish words

577 of the 1,668 circumflex rows are on words that are not Turkish. The training text carries
German and English sentences, and a table root swallows a longer foreign word that the word list
does not hold: `Milliarde` -> `Millîarde` (`milli` + `arde`), `insalata` -> `inşâlata`,
`eskalieren` -> `eşkâlieren`, `Sikarier` -> `Şikârier`. The acronym rule spells German acronyms
(`ADHS` -> `a de he se`). These are not wrong by the task's definition and the app is a Turkish
voice, so they stay.

A real Turkish word that is missing from the word list can still be folded: `tuluk` -> `tulûk`
appears in the corpus. The guard reads the word list, so the fix is a word list entry, not a rule.

## 6. Files

| file | change |
|---|---|
| `crates/jeuvoice-core/src/pronounce.rs` | `is_all_caps`, `case_ok`, the user map keeps the written key, `builtin_word`/`table_word`/`table_phrase` apply the rule, the new test |
| `crates/jeuvoice-omnivoice/tests/text_sweep.rs` | the sweep tool (`#[ignore]`, 16 threads) |
| `tools/text_sweep/build_words.py` | the word set builder (developer tool, like `tools/reference`) |

Outside the repo, in `D:\MLProjelerim\tts_lab\outputs\text_sweep\`:
`report.md` (the grouped tables and the classification), `words.txt`, `sources.tsv`,
`sources.json`, `sweep.tsv` (326,182 rows, one per changed word), `sweep_before.tsv` (the run
before the fix).

## 7. Commands

```
python scripts\build_words.py            (from tools\text_sweep in the repo)
scripts\cargo.cmd test -p jeuvoice-omnivoice --test text_sweep -- --ignored --nocapture
```

`JEUVOICE_SWEEP_WORDS`, `JEUVOICE_SWEEP_OUT` and `JEUVOICE_SWEEP_THREADS` move the input, the
output and the thread count.

## 8. Gates

`scripts\check-all.cmd` passes, with the text vector tests of main (`trnorm_vectors`,
`parts_vectors`, `text_vectors`) and the release app build.

The f16 golden token test (`decode_golden`) is not on `main`; it exists on the `w8a8` branch. Its
input is `merhaba dünya`, which this change does not touch: the new rule only reads all-caps table
keys, and that text has none. The decode path does not call `pronounce::apply` either.

## 9. Open items

* ~~The eighteen "needs the user" rows~~: closed by the four decisions of section 10, which leave
  no wrong change and no open item.
* A word list that covers the corpus would close the `tuluk` class, and would make the foreign
  noise smaller.
* The bench renders and the golden tokens use `merhaba dünya`, which the fix does not touch.

## 10. The user's four decisions (2026-12-07)

The 19 open items are closed. The sweep ran again over the same 2,106,974 words after the change:
326,162 changed rows (from 326,182), circumflex 1,645 (from 1,668), and no wrong change and no
"needs the user" item left. `outputs/text_sweep/report.md` has the before and after; the raw runs
are `sweep_before_decisions.tsv` and `sweep.tsv`.

| decision | change | test |
|---|---|---|
| the hat stays on bela, hadise, halbuki, fani, nahoş, namert, natamam, namevcut, rengarenk, telaffuz, and comes off `hatta` | the `hatta` row is gone from `pron_circumflex.tsv` | `the_hat_comes_off_hatta_and_stays_on_bela` |
| a given name keeps its plain form when it is not the first word of a sentence; the sentence start still folds | `GIVEN_NAMES` (abide, bela, erkan, hadise, kamil, nigar) and `keeps_plain_name` in `pronounce.rs` | `a_given_name_keeps_its_plain_form_mid_sentence` |
| a whole line or sentence in capitals reads as words; a short caps token in mixed text stays an acronym | `lower_caps_headlines` accepts a short caps line (all letters upper case, at least two caps words); the known table acronyms stay acronyms | `a_caps_line_reads_as_words_and_a_mixed_line_keeps_the_acronyms` |
| `server` -> `sörvır` stays | no change | - |

The name rule is position-based, so the word-alone column of the sweep still folds a name (the word
by itself is a sentence start); the sentence column shows `bu erkan bugün.`.

`scripts\check-all.cmd` passes with these changes, and the text vectors and the caps vector case
stay as they were.
