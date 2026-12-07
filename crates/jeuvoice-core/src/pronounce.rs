//! The pronunciation dictionary: the written script stays as it is, the text sent to the
//! model changes.
//!
//! Four layers apply, in this order: the user's dictionary, the built-in foreign name table,
//! the approved rows of the open foreign list, then the circumflex restore of
//! `turkce_vurgu/sapka.py`. A suggestion for an unknown foreign word is never applied until
//! the user accepts it.
//!
//! The circumflex data and the Turkish word list come from `turkce_vurgu/veri`
//! (Vikisözlük, CC BY-SA 4.0; the code is MIT). See `data/README.md`.

use std::collections::HashSet;
use std::sync::LazyLock;

use crate::pron_g2p;
use crate::turkish::tr_lower;

/// A word the UI flags, and the spoken form it suggests.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FlagKind {
    /// A word the data writes with a circumflex: the form is applied automatically.
    Circumflex,
    /// A word that is also a word without the circumflex (`hala` / `hâlâ`): the user picks.
    Homophone,
    /// A word that looks foreign: the suggestion waits for the user.
    Foreign,
}

/// One row of the pronunciation panel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Flag {
    /// The word as the script writes it.
    pub word: String,
    pub kind: FlagKind,
    /// The spoken form the UI offers, if there is one.
    pub suggestion: Option<String>,
    /// True for the built-in table, false for the English rules.
    pub confirmed: bool,
}

/// The seven homophone pairs of `sapka.py`. The first form is the plain one.
pub const HOMOPHONES: &[(&str, &str)] =
    &[("hala", "hâlâ"), ("kar", "kâr"), ("kanun", "kânun"), ("ala", "âlâ"), ("hal", "hâl"), ("adet", "âdet"), ("alem", "âlem")];

/// The user-approved foreign names. The file keeps the licence note of the source.
const BUILTIN_TSV: &str = include_str!("../data/pron_builtin.tsv");
/// The merged open foreign list. A row is applied only when its source is `user-review`.
const OPEN_TSV: &str = include_str!("../data/pron_foreign_open.tsv");
/// `plain<TAB>circumflex`, from `turkce_vurgu/veri`.
const CIRCUMFLEX_TSV: &str = include_str!("../data/pron_circumflex.tsv");
/// Turkish words from `turkce_vurgu/veri` and the tr3 corpus.
const WORDS_TXT: &str = include_str!("../data/turkish_words.txt");

fn data_lines(text: &'static str) -> impl Iterator<Item = &'static str> {
    text.lines().filter(|line| !line.is_empty() && !line.starts_with('#'))
}

fn builtin() -> &'static Vec<(String, String)> {
    static TABLE: LazyLock<Vec<(String, String)>> = LazyLock::new(|| {
        data_lines(BUILTIN_TSV)
            .filter_map(|line| line.split_once('\t'))
            .map(|(written, spoken)| (written.to_string(), spoken.to_string()))
            .collect()
    });
    &TABLE
}

fn open() -> &'static Vec<(String, String)> {
    static TABLE: LazyLock<Vec<(String, String)>> = LazyLock::new(|| {
        data_lines(OPEN_TSV)
            .filter_map(|line| {
                let mut parts = line.split('\t');
                Some((parts.next()?.to_string(), parts.next()?.to_string()))
            })
            .collect()
    });
    &TABLE
}

/// The approved rows of the open list: the ones the user reviewed on 2026-12-06.
///
/// Other rows come from ahenk, seslen, chatterbox or the converter. They stay suggestions and
/// wait for the user in the panel.
fn open_approved() -> &'static Vec<(String, String)> {
    static TABLE: LazyLock<Vec<(String, String)>> = LazyLock::new(|| {
        data_lines(OPEN_TSV)
            .filter_map(|line| {
                let mut parts = line.split('\t');
                let written = parts.next()?.to_string();
                let spoken = parts.next()?.to_string();
                let source = parts.next().unwrap_or("");
                (source == "user-review").then_some((written, spoken))
            })
            .collect()
    });
    &TABLE
}

fn circumflex() -> &'static Vec<(String, String)> {
    static TABLE: LazyLock<Vec<(String, String)>> = LazyLock::new(|| {
        let mut rows: Vec<(String, String)> = data_lines(CIRCUMFLEX_TSV)
            .filter_map(|line| line.split_once('\t'))
            .map(|(plain, hat)| (plain.to_string(), hat.to_string()))
            .collect();
        rows.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
        rows
    });
    &TABLE
}

fn turkish_words() -> &'static HashSet<&'static str> {
    static WORDS: LazyLock<HashSet<&'static str>> = LazyLock::new(|| data_lines(WORDS_TXT).collect());
    &WORDS
}

/// Turkish consonant letters.
fn is_consonant(c: char) -> bool {
    "bcçdfgğhjklmnprsştvyz".contains(c)
}

/// The ``plain -> circumflex`` form of a written word, with its attached suffix kept.
///
/// The longest data root wins, and the rest must read as Turkish suffixes: `dükkanda` gives
/// `dükkânda`, while `mekanizma` stays as it is. A word that the Turkish word list knows and
/// that is longer than the root keeps its written form: `insan` is its own word, not `inşa` + `n`,
/// and `tulum` is not `tulu` + `m`.
pub fn circumflex_form(word: &str) -> Option<String> {
    if word.chars().any(|c| "âîûÂÎÛ".contains(c)) {
        return None;
    }
    let low = tr_lower(word);
    for (plain, hat) in circumflex().iter() {
        if let Some(rest) = low.strip_prefix(plain.as_str())
            && suffix_chain(rest)
        {
            // A longer word of the list wins over a shorter table root: `insan` is its own word,
            // not `inşa` + `n`, and `tulum` is not `tulu` + `m`. `dükkanda` keeps the fold,
            // because its own root is the table root.
            if longest_word_root(&low).is_some_and(|root| root > plain.chars().count()) {
                continue;
            }
            let cut = plain.chars().count();
            let prefix: String = word.chars().take(cut).collect();
            let tail: String = word.chars().skip(cut).collect();
            return Some(match_case(&prefix, hat) + &tail);
        }
    }
    None
}

/// True when `rest` is empty or reads as one or more Turkish suffixes.
///
/// The piece list is a small port of `_ek_zinciri` of `turkce_vurgu/vurgu.py`. It only has to
/// tell a suffix chain from the middle of a longer word (`-izma` is not a chain).
fn suffix_chain(rest: &str) -> bool {
    if rest.is_empty() {
        return true;
    }
    if rest.chars().count() > 14 {
        return false;
    }
    const PIECES: &[&str] = &[
        "leri", "ları", "ler", "lar", "sinde", "sında", "nde", "nda", "nden", "ndan", "nin", "nın", "nun", "nün", "yle", "yla", "yken",
        "ken", "dir", "dır", "dur", "dür", "tir", "tır", "tur", "tür", "lik", "lık", "luk", "lük", "luğ", "lığ", "liğ", "leğ", "siz",
        "sız", "suz", "süz", "cik", "cık", "cuk", "cük", "ceğ", "cağ", "mek", "mak", "arak", "erek", "acak", "ecek", "mez", "maz", "yor",
        "dan", "den", "tan", "ten", "de", "da", "te", "ta", "ye", "ya", "le", "la", "si", "sı", "su", "sü", "in", "ın", "un", "ün", "im",
        "ım", "um", "üm", "iz", "ız", "uz", "üz", "ci", "cı", "cu", "cü", "çi", "çı", "çu", "çü", "ce", "ca", "li", "lı", "lu", "lü", "ki",
        "ip", "ıp", "up", "üp", "er", "ar", "en", "an", "ır", "ir", "ur", "ür", "ğun", "ğın", "ğun", "ğün", "i", "ı", "u", "ü", "m", "n",
        "y", "s", "k",
    ];
    if PIECES.contains(&rest) {
        return true;
    }
    PIECES.iter().any(|piece| rest.strip_prefix(piece).is_some_and(|tail| !tail.is_empty() && suffix_chain(tail)))
}

/// The case shape of `written` on `spoken`: a capitalized word stays capitalized.
fn match_case(written: &str, spoken: &str) -> String {
    let mut chars = written.chars();
    let first = chars.next();
    let mut out: String = spoken.chars().collect();
    if first.is_some_and(char::is_uppercase) && out.chars().next().is_some_and(char::is_lowercase) {
        let mut up = out.chars();
        if let Some(c) = up.next() {
            // Turkish upper case: i -> İ, ı -> I. Excel -> İksel.
            let head = match c {
                'i' => "İ".to_string(),
                'ı' => "I".to_string(),
                _ => c.to_uppercase().collect::<String>(),
            };
            out = head + up.as_str();
        }
    }
    out
}

/// True when every letter of `text` is upper case: an acronym or a company name, `SAP`.
fn is_all_caps(text: &str) -> bool {
    let mut letters = text.chars().filter(|c| c.is_alphabetic());
    match letters.next() {
        Some(first) => first.is_uppercase() && letters.all(|c| !c.is_lowercase()),
        None => false,
    }
}

/// True when a table key may match `word`.
///
/// An ALL-CAPS key that is also a normal Turkish word names an acronym or a company (`SAP`, `AS`),
/// so it matches an ALL-CAPS token only: `Sap` and `sap` keep the Turkish reading. An ALL-CAPS key
/// that is not a Turkish word (`IBM`) still matches in any case.
fn case_ok(key: &str, word: &str) -> bool {
    !is_all_caps(key) || is_all_caps(word) || !known_turkish(key)
}

/// The given names that are also a common noun of the circumflex table.
///
/// `Erkan` is a name and `erkân` is a noun; the hat belongs to the noun. A capitalized name in
/// the middle of a sentence keeps its plain form, and the same word at the start of a sentence
/// still folds, because a sentence can begin with the noun. The list comes from the text sweep:
/// the capitalized words of the corpus that the table changed.
pub const GIVEN_NAMES: &[&str] = &["abide", "bela", "erkan", "hadise", "kamil", "nigar"];

/// True when `word` is a given name that keeps its plain form here: capitalized, known, and not
/// the first word of a sentence.
fn keeps_plain_name(text: &str, start: usize, word: &str) -> bool {
    word.chars().next().is_some_and(char::is_uppercase) && GIVEN_NAMES.contains(&tr_lower(word).as_str()) && !sentence_start(text, start)
}

/// The built-in spoken form of a whole word, case-insensitive.
fn builtin_word(word: &str) -> Option<String> {
    let low = tr_lower(word);
    builtin().iter().find(|(written, _)| tr_lower(written) == low && case_ok(written, word)).map(|(_, spoken)| spoken.clone())
}

/// A table lookup that accepts both Turkish lower case and plain Unicode lower case.
fn table_word(word: &str, table: &[(String, String)]) -> Option<String> {
    let low = tr_lower(word);
    let plain = word.to_lowercase();
    table
        .iter()
        .find(|(written, _)| (tr_lower(written) == low || written.to_lowercase() == plain) && case_ok(written, word))
        .map(|(_, spoken)| spoken.clone())
}

/// The open-list spoken form of a word, if it is there. A suggestion, not an approval.
pub fn open_word(word: &str) -> Option<String> {
    table_word(word, open())
}

/// The approved open-list spoken form of a word, if it is there.
fn open_approved_word(word: &str) -> Option<String> {
    table_word(word, open_approved())
}

/// The converter suggestion for a word, with the written case applied.
pub fn converter_spoken(word: &str) -> Option<String> {
    pron_g2p::suggest(word).map(|spoken| match_case(word, &spoken))
}

/// The suggestion order used by the panel: built-in, open list, converter, old rules.
pub fn suggestion_for_word(word: &str) -> Option<(String, bool)> {
    if let Some(spoken) = builtin_word(word) {
        return Some((spoken, true));
    }
    if let Some(spoken) = open_approved_word(word) {
        return Some((match_case(word, &spoken), true));
    }
    if let Some(spoken) = open_word(word) {
        return Some((match_case(word, &spoken), false));
    }
    if let Some(spoken) = pron_g2p::suggest(word) {
        return Some((match_case(word, &spoken), false));
    }
    if word.chars().any(|c| c.is_alphabetic()) {
        return Some((rule_spoken(word), false));
    }
    None
}

/// The English letter rules: a suggestion only, the user confirms it.
pub fn rule_spoken(word: &str) -> String {
    let mut s = tr_lower(word);
    for (from, to) in [("sh", "ş"), ("ch", "ç"), ("ph", "f"), ("th", "t"), ("ee", "i"), ("oo", "u"), ("ck", "k"), ("gh", "g")] {
        s = s.replace(from, to);
    }
    s = s.replace('j', "c").replace('w', "v").replace('x', "ks").replace('q', "k");
    // An English final e after a consonant is usually silent.
    if s.len() > 3 && s.ends_with('e') {
        let before = s.chars().rev().nth(1);
        if before.is_some_and(is_consonant) {
            s.pop();
        }
    }
    // An unstressed schwa-like vowel before a final n or r sounds like ı: Beethoven -> betovın.
    let chars: Vec<char> = s.chars().collect();
    if chars.len() > 2 {
        let last = chars[chars.len() - 1];
        let before = chars[chars.len() - 2];
        if (last == 'n' || last == 'r') && "aeiou".contains(before) {
            let mut out: String = chars[..chars.len() - 2].iter().collect();
            out.push('ı');
            out.push(last);
            s = out;
        }
    }
    match_case(word, &s)
}

/// The length in characters of the longest prefix of `low` that the word list knows and whose rest
/// reads as a suffix chain. `insanlarının` gives 5 (`insan`), `dükkanda` gives 6 (`dükkan`).
fn longest_word_root(low: &str) -> Option<usize> {
    let words = turkish_words();
    for cut in (1..=low.chars().count()).rev() {
        let prefix: String = low.chars().take(cut).collect();
        let rest: String = low.chars().skip(cut).collect();
        if !suffix_chain(&rest) {
            continue;
        }
        if words.contains(prefix.as_str()) {
            return Some(cut);
        }
    }
    None
}

/// True when `word` or one of its suffix-stripped roots is in the Turkish list.
///
/// The list holds roots, so an inflected word (`sadakati`, `kütüphanede`, `genellikle`) must
/// still count as Turkish. The softening forms (`boyunluğun` -> `boyunluk`) are tried too.
fn known_turkish(word: &str) -> bool {
    let low = tr_lower(word);
    if longest_word_root(&low).is_some() {
        return true;
    }
    let words = turkish_words();
    let soft = |root: &str| -> Vec<String> {
        let mut out = vec![root.to_string()];
        if let Some(last) = root.chars().last() {
            let hard = match last {
                'ğ' => Some('k'),
                'b' => Some('p'),
                'c' => Some('ç'),
                'd' => Some('t'),
                'g' => Some('k'),
                _ => None,
            };
            if let Some(hard) = hard {
                let mut s: String = root.chars().take(root.chars().count() - 1).collect();
                s.push(hard);
                out.push(s);
            }
        }
        out
    };
    for cut in (1..=low.chars().count()).rev() {
        let prefix: String = low.chars().take(cut).collect();
        let rest: String = low.chars().skip(cut).collect();
        if !suffix_chain(&rest) {
            continue;
        }
        // A softened root of three letters is too easy to confuse with a short Turkish
        // word (tab + le -> tap): the softening needs a longer root.
        if prefix.chars().count() >= 4 && soft(&prefix).iter().any(|root| words.contains(root.as_str())) {
            return true;
        }
    }
    false
}

/// The longest phrase at `tokens[i..]` from one table, with its spoken form and length.
fn table_phrase(text: &str, tokens: &[Tok], i: usize, table: &[(String, String)]) -> Option<(String, usize)> {
    for len in (2..=3).rev() {
        if i + len > tokens.len() {
            continue;
        }
        let span = &tokens[i..i + len];
        let joined = span.windows(2).all(|w| w[1].start >= w[0].end && text[w[0].end..w[1].start].chars().all(char::is_whitespace));
        if !joined {
            continue;
        }
        let written = span.iter().map(|t| split_suffix(&t.text).0).collect::<Vec<_>>().join(" ");
        let low = tr_lower(&written);
        if let Some((_, spoken)) =
            table.iter().find(|(key, _)| (tr_lower(key) == low || key.to_lowercase() == written.to_lowercase()) && case_ok(key, &written))
        {
            return Some((spoken.clone(), len));
        }
    }
    None
}

/// The longest built-in phrase at `tokens[i..]`, with its spoken form and length in words.
fn builtin_phrase(text: &str, tokens: &[Tok], i: usize) -> Option<(String, usize)> {
    table_phrase(text, tokens, i, builtin())
}

/// The longest open-list phrase at `tokens[i..]`, approved or not. A suggestion.
fn open_phrase(text: &str, tokens: &[Tok], i: usize) -> Option<(String, usize)> {
    table_phrase(text, tokens, i, open())
}

/// The longest approved open-list phrase at `tokens[i..]`.
fn open_approved_phrase(text: &str, tokens: &[Tok], i: usize) -> Option<(String, usize)> {
    table_phrase(text, tokens, i, open_approved())
}

/// A word token: start and end are byte offsets in the script.
#[derive(Clone, Debug)]
struct Tok {
    start: usize,
    end: usize,
    text: String,
}

fn tokens(text: &str) -> Vec<Tok> {
    let mut out = Vec::new();
    let mut start = None;
    for (i, c) in text.char_indices() {
        if c.is_alphabetic() {
            start.get_or_insert(i);
        } else if c == '\'' || c == '\u{2019}' {
            if start.is_none() {
                start = Some(i);
            }
        } else if let Some(s) = start.take() {
            let end = i;
            push_token(text, s, end, &mut out);
        }
    }
    if let Some(s) = start {
        push_token(text, s, text.len(), &mut out);
    }
    out
}

fn push_token(text: &str, start: usize, end: usize, out: &mut Vec<Tok>) {
    let raw = &text[start..end];
    let trimmed = raw.trim_end_matches(['\'', '\u{2019}']);
    if trimmed.is_empty() {
        return;
    }
    out.push(Tok { start, end: start + trimmed.len(), text: trimmed.to_string() });
}

/// Split a token at its apostrophe: the stem and the suffix with the apostrophe.
fn split_suffix(word: &str) -> (&str, &str) {
    match word.find(['\'', '\u{2019}']) {
        Some(i) => (&word[..i], &word[i..]),
        None => (word, ""),
    }
}

/// The user dictionary as a lookup: the lowercased key, the key as written, and the spoken form.
fn user_map(user: &[(String, String)]) -> Vec<(String, String, String)> {
    user.iter().map(|(word, spoken)| (tr_lower(word), word.clone(), spoken.clone())).collect()
}

fn user_spoken<'a>(map: &'a [(String, String, String)], word: &str) -> Option<&'a str> {
    let low = tr_lower(word);
    map.iter().find(|(key, written, _)| *key == low && case_ok(written, word)).map(|(_, _, spoken)| spoken.as_str())
}

/// The text the model reads: user dictionary, built-in table, approved open rows, circumflex.
///
/// The written script is never changed. `user` is the project's dictionary.
pub fn apply(text: &str, user: &[(String, String)]) -> String {
    apply_protected(text, user, &[])
}

/// As [`apply`], and no token that overlaps a span in `protected` changes.
///
/// The caller protects the quote terms and the English terms, so a pronunciation row cannot
/// rewrite the words inside them.
pub fn apply_protected(text: &str, user: &[(String, String)], protected: &[(usize, usize)]) -> String {
    let map = user_map(user);
    let toks = tokens(text);
    let inside = |tok: &Tok| protected.iter().any(|&(start, end)| tok.start < end && tok.end > start);
    let mut out = String::with_capacity(text.len());
    let mut last = 0usize;
    let mut i = 0usize;
    while i < toks.len() {
        let tok = &toks[i];
        if inside(tok) {
            i += 1;
            continue;
        }
        let (stem, suffix) = split_suffix(&tok.text);
        let spoken = if let Some(spoken) = user_spoken(&map, stem) {
            Some((spoken.to_string(), 1usize))
        } else if let Some((spoken, len)) = builtin_phrase(text, &toks, i)
            .or_else(|| open_approved_phrase(text, &toks, i))
            .filter(|(_, len)| (0..*len).all(|k| !inside(&toks[i + k]) && user_spoken(&map, split_suffix(&toks[i + k].text).0).is_none()))
        {
            let last_tok = &toks[i + len - 1];
            let (_, last_suffix) = split_suffix(&last_tok.text);
            let end = last_tok.end;
            out.push_str(&text[last..tok.start]);
            out.push_str(&match_case(stem, &spoken));
            out.push_str(last_suffix);
            last = end;
            i += len;
            continue;
        } else if let Some(spoken) = builtin_word(stem).or_else(|| open_approved_word(stem)) {
            Some((spoken, 1usize))
        } else if keeps_plain_name(text, tok.start, stem) {
            // A given name in the middle of a sentence keeps its plain form: "Dün Erkan geldi."
            None
        } else {
            circumflex_form(stem).map(|hat| (hat, 1usize))
        };
        if let Some((spoken, len)) = spoken {
            out.push_str(&text[last..tok.start]);
            out.push_str(&match_case(stem, &spoken));
            if len == 1 {
                out.push_str(suffix);
            }
            last = tok.end;
            i += len;
        } else {
            i += 1;
        }
    }
    out.push_str(&text[last..]);
    out
}

/// True when `word` starts a sentence or a clause.
fn sentence_start(text: &str, start: usize) -> bool {
    let before = &text[..start];
    let mut chars = before.chars().rev().peekable();
    while let Some(c) = chars.peek() {
        if c.is_whitespace() || "\"'“”‘’«»([{".contains(*c) {
            chars.next();
        } else {
            break;
        }
    }
    match chars.next() {
        None => true,
        Some(c) => ".!?…:;".contains(c),
    }
}

/// Why a word looks foreign, or `None` for a Turkish word.
///
/// The checks are the task's: q/w/x, a letter group Turkish does not use, a final e after a
/// borrowed onset cluster, or a capital letter away from a sentence start on a word the
/// Turkish list does not know.
fn foreign(word: &str, text: &str, start: usize) -> bool {
    let low = tr_lower(word);
    if low.is_empty() || known_turkish(word) {
        return false;
    }
    if low.chars().any(|c| "qwx".contains(c)) {
        return true;
    }
    if ["th", "sh", "ch", "ee", "oo", "gh", "ck", "ph"].iter().any(|g| low.contains(g)) {
        return true;
    }
    let chars: Vec<char> = low.chars().collect();
    if chars.len() >= 3 && chars[chars.len() - 1] == 'e' {
        let pair = (chars[chars.len() - 3], chars[chars.len() - 2]);
        if is_consonant(pair.0) && is_consonant(pair.1) {
            let onset = format!("{}{}", pair.0, pair.1);
            if matches!(onset.as_str(), "bl" | "br" | "pl" | "pr" | "tr" | "dr" | "kl" | "kr" | "fl" | "fr" | "gl" | "gr" | "vl") {
                return true;
            }
        }
    }
    let first_upper = word.chars().next().is_some_and(char::is_uppercase);
    first_upper && !sentence_start(text, start)
}

/// The homophone pair of a written word, when it is one.
fn homophone(word: &str) -> Option<&'static str> {
    if word.chars().any(|c| "âîûÂÎÛ".contains(c)) {
        return None;
    }
    let low = tr_lower(word);
    HOMOPHONES.iter().find(|(plain, _)| *plain == low).map(|(_, hat)| *hat)
}

/// The flags of `text`: one row per distinct word and kind, in order of appearance.
///
/// A word that the user dictionary already holds is skipped: the user has decided it.
pub fn analyze(text: &str, user: &[(String, String)]) -> Vec<Flag> {
    let map = user_map(user);
    let toks = tokens(text);
    let mut out: Vec<Flag> = Vec::new();
    let mut seen: HashSet<(String, FlagKind)> = HashSet::new();
    let mut push = |flag: Flag, out: &mut Vec<Flag>| {
        let key = (tr_lower(&flag.word), flag.kind);
        if seen.insert(key) {
            out.push(flag);
        }
    };
    let mut i = 0usize;
    while i < toks.len() {
        let tok = &toks[i];
        let (stem, _) = split_suffix(&tok.text);
        if user_spoken(&map, stem).is_some() {
            i += 1;
            continue;
        }
        // An automatic circumflex word: the panel shows it, but the user has no choice.
        if let Some(hat) = circumflex_form(stem) {
            push(Flag { word: stem.to_string(), kind: FlagKind::Circumflex, suggestion: Some(hat), confirmed: true }, &mut out);
            i += 1;
            continue;
        }
        if let Some(hat) = homophone(stem) {
            push(
                Flag { word: stem.to_string(), kind: FlagKind::Homophone, suggestion: Some(match_case(stem, hat)), confirmed: true },
                &mut out,
            );
            i += 1;
            continue;
        }
        // The user dictionary comes before the built-in table, so a phrase with one decided
        // word is not replaced by the table.
        let phrase = builtin_phrase(text, &toks, i)
            .map(|(spoken, len)| (spoken, len, true))
            .or_else(|| open_approved_phrase(text, &toks, i).map(|(spoken, len)| (spoken, len, true)))
            .or_else(|| open_phrase(text, &toks, i).map(|(spoken, len)| (spoken, len, false)))
            .filter(|(_, len, _)| (0..*len).all(|k| user_spoken(&map, split_suffix(&toks[i + k].text).0).is_none()));
        if let Some((spoken, len, confirmed)) = phrase {
            let word = toks[i..i + len].iter().map(|t| t.text.as_str()).collect::<Vec<_>>().join(" ");
            push(Flag { word, kind: FlagKind::Foreign, suggestion: Some(spoken), confirmed }, &mut out);
            i += len;
            continue;
        }
        if foreign(stem, text, tok.start) {
            let (suggestion, confirmed) = if let Some(spoken) = builtin_word(stem) {
                (Some(spoken), true)
            } else if let Some(spoken) = open_approved_word(stem) {
                (Some(match_case(stem, &spoken)), true)
            } else if let Some(spoken) = open_word(stem) {
                (Some(match_case(stem, &spoken)), false)
            } else if let Some(spoken) = pron_g2p::suggest(stem) {
                (Some(match_case(stem, &spoken)), false)
            } else {
                (Some(rule_spoken(stem)), false)
            };
            push(Flag { word: stem.to_string(), kind: FlagKind::Foreign, suggestion, confirmed }, &mut out);
        }
        i += 1;
    }
    out
}

/// The false foreign flags of a text: for the test and the handoff report.
pub fn foreign_flag_count(text: &str) -> usize {
    analyze(text, &[]).iter().filter(|f| f.kind == FlagKind::Foreign).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect()
    }

    #[test]
    fn a_given_name_keeps_its_plain_form_mid_sentence() {
        // The user's rule: a known name that is also a common noun of the table keeps the plain
        // form when it is not the first word, and the sentence start still folds.
        assert_eq!(apply("Dün Erkan geldi.", &[]), "Dün Erkan geldi.");
        assert_eq!(apply("Dün Kamil Bey geldi.", &[]), "Dün Kamil Bey geldi.");
        assert_eq!(apply("Dün Erkan'ın evi.", &[]), "Dün Erkan'ın evi.");
        assert_eq!(apply("Erkan geldi.", &[]), "Erkân geldi.", "the sentence start keeps the table rule");
        assert_eq!(apply("Dün Hadise ve Bela geldi.", &[]), "Dün Hadise ve Bela geldi.");
        // A common noun still folds, in any position.
        assert_eq!(apply("Dün bela geldi.", &[]), "Dün belâ geldi.");
    }

    #[test]
    fn the_hat_comes_off_hatta_and_stays_on_bela() {
        // The user's decision: "hatta" has a short final a, so its table row is gone.
        assert_eq!(apply("hatta", &[]), "hatta");
        assert_eq!(apply("Hatta dün geldi.", &[]), "Hatta dün geldi.");
        assert_eq!(apply("bela", &[]), "belâ");
        assert_eq!(apply("Bela", &[]), "Belâ");
    }

    #[test]
    fn an_all_caps_row_matches_only_an_all_caps_word() {
        // "SAP" is the company; "Sap" and "sap" are the Turkish word for a stem.
        let rows = user(&[("SAP", "es ey pi")]);
        assert_eq!(apply("Sap", &rows), "Sap");
        assert_eq!(apply("sap", &rows), "sap");
        assert_eq!(apply("SAP", &rows), "Es ey pi");
        // The approved open row for the company leaves the Turkish word alone.
        assert_eq!(apply("Sap'ın dalları", &[]), "Sap'ın dalları");
        assert_eq!(apply("SAP'ın", &[]), "Es ey pi'ın");
        // An acronym key that is not a Turkish word keeps matching in any case: "ibm" is the
        // company, not a word.
        assert_eq!(apply("ibm", &[]), "aybiem");
        // A mixed-case name still matches in any case.
        assert_eq!(apply("beethoven", &user(&[("Beethoven", "Betovın")])), "Betovın");
    }

    #[test]
    fn the_user_dictionary_keeps_the_apostrophe_suffix() {
        assert_eq!(apply("Beethoven'ın hikayesi", &user(&[("Beethoven", "Betovın")])), "Betovın'ın hikâyesi");
        assert_eq!(apply("beethoven'IN", &user(&[("Beethoven", "Betovın")])), "Betovın'IN");
    }

    #[test]
    fn the_circumflex_comes_back_with_the_suffix() {
        assert_eq!(apply("dükkanda hikaye", &[]), "dükkânda hikâye");
        assert_eq!(apply("Dükkanı rüzgarda gördüm", &[]), "Dükkânı rüzgârda gördüm");
        // The task examples also write the folded ASCII forms.
        assert_eq!(apply("dukkan ruzgar", &[]), "dükkân rüzgâr");
        assert_eq!(apply("mekanizma", &[]), "mekanizma", "the middle of a longer word stays");
        assert_eq!(apply("hala", &[]), "hala", "a homophone is not changed without the user");
        assert_eq!(apply("hâlâ", &[]), "hâlâ");
    }

    #[test]
    fn a_word_of_the_list_is_not_a_shorter_root_with_a_suffix() {
        // `insa -> inşâ` and `tulu -> tulû` are roots of the table. A known word that only covers
        // one more letter must keep its own form.
        assert_eq!(apply("insan", &[]), "insan");
        assert_eq!(apply("insanları", &[]), "insanları");
        assert_eq!(apply("insanlarının", &[]), "insanlarının");
        assert_eq!(apply("İnsanın dili", &[]), "İnsanın dili");
        assert_eq!(apply("tulum", &[]), "tulum");
        // The rows still apply to the whole words they name.
        assert_eq!(apply("inşa", &[]), "inşâ");
        assert_eq!(apply("insa", &[]), "inşâ", "the ASCII spelling is corrected as a whole word");
    }

    #[test]
    fn the_built_in_table_wins_over_the_rules() {
        assert_eq!(apply("Shakespeare ve Nietzsche", &[]), "Şekspir ve Niçe");
        assert_eq!(apply("Notre Dame'ın çanları", &[]), "Notır Dam'ın çanları");
        assert_eq!(apply("Leonardo da Vinci", &[]), "Leonardo da Vinçi");
        assert_eq!(apply("Stonehenge", &[]), "Stonhenç");
    }

    #[test]
    fn a_rule_suggestion_is_not_applied() {
        assert_eq!(apply("Zorbax", &[]), "Zorbax");
        let flags = analyze("Zorbax", &[]);
        assert_eq!(flags.len(), 1);
        assert_eq!(flags[0].kind, FlagKind::Foreign);
        assert!(!flags[0].confirmed, "a rule suggestion waits for the user");
        assert_eq!(flags[0].suggestion, Some(rule_spoken("Zorbax")));
        assert_eq!(apply("Zorbax", &user(&[("Zorbax", "Zorbaks")])), "Zorbaks");
    }

    #[test]
    fn the_converter_is_a_suggestion_only() {
        assert_eq!(apply("Wellington", &[]), "Wellington");
        assert_eq!(suggestion_for_word("Wellington"), Some(("Velingtın".into(), false)));
        assert_eq!(apply("Wellington", &user(&[("Wellington", "Velingtın")])), "Velingtın");
    }

    #[test]
    fn the_ten_user_names_are_applied() {
        for (written, spoken) in [
            ("Stonehenge", "Stonhenç"),
            ("Shakespeare", "Şekspir"),
            ("Michelangelo", "Mikelanjelo"),
            ("Leonardo da Vinci", "Leonardo da Vinçi"),
            ("Washington", "Vaşington"),
            ("Nietzsche", "Niçe"),
            ("Chopin", "Şopen"),
            ("Versailles", "Versay"),
            ("Beethoven", "Betovın"),
            ("Notre Dame", "Notır Dam"),
        ] {
            assert_eq!(apply(written, &[]), spoken, "{written}");
        }
    }

    #[test]
    fn twenty_open_list_rows_are_suggested() {
        for (written, spoken) in [
            ("Google", "gugıl"),
            ("Apple", "epıl"),
            ("YouTube", "yutub"),
            ("Microsoft", "maykrosoft"),
            ("Windows", "vindovs"),
            ("iPhone", "ayfon"),
            ("Netflix", "netfliks"),
            ("Spotify", "spotifay"),
            ("PlayStation", "pleysteyşın"),
            ("ChatGPT", "çet ci pi ti"),
            ("OpenAI", "opın ey ay"),
            ("Claude", "klod"),
            ("Juventus", "Yuventus"),
            ("Barcelona", "Barselona"),
            ("Chelsea", "Çelsi"),
            ("Liverpool", "Liverpul"),
            ("Manchester", "Mançestır"),
            ("Einstein", "Aynştayn"),
            ("Freud", "Froyd"),
            ("Mozart", "Mozart"),
        ] {
            assert_eq!(open_word(written).as_deref(), Some(spoken), "{written}");
        }
    }

    #[test]
    fn twenty_held_out_converter_cases() {
        for (written, spoken) in [
            ("Apple", "Epıl"),
            ("Barcelona", "Barselona"),
            ("Camus", "Kamü"),
            ("Docker", "Dokır"),
            ("Einstein", "Aynştayn"),
            ("George", "Corc"),
            ("Google", "Gugıl"),
            ("Javier", "Havyer"),
            ("John", "Con"),
            ("Juventus", "Yuventus"),
            ("Jürgen", "Yürgen"),
            ("Louis", "Lui"),
            ("Marie", "Mari"),
            ("Mozart", "Motsart"),
            ("Porsche", "Porşe"),
            ("Schumacher", "Şumahır"),
            ("Smith", "Smit"),
            ("Versailles", "Versay"),
            ("Leonardo da Vinci", "Leonardo da vinçi"),
            ("Chopin", "Şopen"),
        ] {
            assert_eq!(converter_spoken(written).as_deref(), Some(spoken), "{written}");
        }
    }

    #[test]
    fn only_the_approved_open_rows_are_applied() {
        // `user-review` rows apply automatically.
        assert_eq!(apply("Amazon ve Mario", &[]), "Amazon ve Mario");
        assert_eq!(apply("San Francisco", &[]), "San fransisko");
        assert_eq!(apply("DeepSeek", &[]), "Diipsiik");
        // Rows from ahenk, seslen and chatterbox wait for the user.
        assert_eq!(apply("Google", &[]), "Google");
        assert_eq!(apply("Microsoft", &[]), "Microsoft");
        assert_eq!(apply("Barcelona", &[]), "Barcelona");
        assert_eq!(apply("Google", &user(&[("Google", "Gugıl")])), "Gugıl");
    }

    #[test]
    fn an_unapproved_open_row_is_still_a_suggestion() {
        let (suggestion, confirmed) = suggestion_for_word("Google").expect("a suggestion");
        assert_eq!(suggestion, "Gugıl");
        assert!(!confirmed, "an ahenk row waits for the user");
        let (suggestion, confirmed) = suggestion_for_word("Amazon").expect("a suggestion");
        assert_eq!(suggestion, "Amazon");
        assert!(confirmed, "a user-review row is approved");
        let flags = analyze("Bugün Google geldi", &[]);
        let flag = flags.iter().find(|f| f.word == "Google").expect("a flag");
        assert_eq!(flag.suggestion.as_deref(), Some("Gugıl"));
        assert!(!flag.confirmed);
    }

    #[test]
    fn twenty_held_out_user_converter_cases() {
        for (written, spoken) in [
            ("Adobe", "Adobi"),
            ("Dark Souls", "Dark solz"),
            ("God of War", "Gad of vor"),
            ("Haaland", "Haalınd"),
            ("IBM", "Aybiem"),
            ("Intel", "İntel"),
            ("Kane", "Keyn"),
            ("Madrid", "Madrid"),
            ("Mahler", "Malır"),
            ("Messi", "Messi"),
            ("Neuer", "Noyır"),
            ("Nintendo", "Nintendo"),
            ("Pique", "Pik"),
            ("Pixar", "Piksar"),
            ("Prague", "Prag"),
            ("Ronaldo", "Ronaldo"),
            ("Schubert", "Şubırt"),
            ("Seoul", "Sol"),
            ("Tesla", "Tesla"),
            ("Zelda", "Zelda"),
        ] {
            assert_eq!(converter_spoken(written).as_deref(), Some(spoken), "{written}");
        }
    }

    #[test]
    fn the_user_dictionary_wins_over_the_table_and_the_circumflex() {
        assert_eq!(apply("hikaye", &user(&[("hikaye", "hikaye")])), "hikaye");
        assert_eq!(apply("Shakespeare", &user(&[("Shakespeare", "Şekspiır")])), "Şekspiır");
    }

    #[test]
    fn a_homophone_is_flagged_and_the_user_picks() {
        let flags = analyze("hala kar kanun ala hal adet alem", &[]);
        assert_eq!(flags.iter().filter(|f| f.kind == FlagKind::Homophone).count(), 7);
        let h = flags.iter().find(|f| f.word == "hala").unwrap();
        assert_eq!(h.suggestion.as_deref(), Some("hâlâ"));
        assert_eq!(apply("hala", &user(&[("hala", "hâlâ")])), "hâlâ");
        assert_eq!(apply("hala", &user(&[("hala", "hala")])), "hala");
    }

    #[test]
    fn the_foreign_flag_reads_the_task_rules() {
        assert!(foreign("qatar", "qatar geldi", 0));
        assert!(foreign("shuttle", "shuttle geldi", 0));
        assert!(foreign("green", "green geldi", 0));
        assert!(foreign("table", "table geldi", 0));
        // A Turkish word with a consonant cluster before e stays Turkish.
        assert!(!foreign("kahve", "kahve geldi", 0));
        assert!(!foreign("perde", "perde geldi", 0));
        assert!(!foreign("kalpte", "kalpte geldi", 0));
        // A capital word at the sentence start is not foreign by case.
        assert!(!foreign("Ankara", "Ankara geldi", 0));
        assert!(!foreign("Ankara", "Bugün Ankara geldi", 10));
    }

    #[test]
    fn a_capitalized_turkish_word_is_not_foreign() {
        assert!(!foreign("Türkiye", "Bugün Türkiye gündemde", 6));
        assert!(!foreign("Mehmet", "Bugün Mehmet geldi", 6));
        assert!(foreign("Beethoven", "Bugün Beethoven geldi", 6));
    }

    #[test]
    fn the_flags_are_unique_by_word_and_kind() {
        let flags = analyze("hikaye hikaye hikâye", &[]);
        assert_eq!(flags.iter().filter(|f| f.kind == FlagKind::Circumflex).count(), 1);
    }

    #[test]
    fn a_suffix_stripped_root_counts_as_turkish() {
        assert!(known_turkish("Sağlanır"), "sağla + nır");
        assert!(known_turkish("kütüphanede"), "kütüphane + de");
        assert!(known_turkish("genellikle"), "genel + lik + le");
        assert!(known_turkish("Sadakati"), "sadakat + i");
        assert!(!known_turkish("Shakespeare"));
    }
}
