//! Source pronunciation to Turkish spoken spelling.
//!
//! English uses a CMUdict subset (ARPAbet). French, German, Spanish and Italian
//! use IPA name lists. The output is a suggestion with Turkish letters, never IPA.
//! The table data is in `data/pron_g2p_en.tsv` and `data/pron_g2p_ipa.tsv`.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

const EN_TSV: &str = include_str!("../data/pron_g2p_en.tsv");
const IPA_TSV: &str = include_str!("../data/pron_g2p_ipa.tsv");
const KNOWN_TSV: &str = include_str!("../data/pron_g2p_known.tsv");

static KNOWN: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| KNOWN_TSV.lines().filter(|line| !line.is_empty() && !line.starts_with('#')).collect());

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lang {
    En,
    Fr,
    De,
    Es,
    It,
}

struct Lex {
    en: HashMap<&'static str, &'static str>,
    ipa: HashMap<(Lang, &'static str), &'static str>,
}

static LEX: LazyLock<Lex> = LazyLock::new(|| {
    let mut en = HashMap::new();
    for line in EN_TSV.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((word, phones)) = line.split_once('\t') {
            en.insert(word, phones);
        }
    }
    let mut ipa = HashMap::new();
    for line in IPA_TSV.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(3, '\t');
        let (Some(lang), Some(word), Some(form)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let lang = match lang {
            "fr" => Lang::Fr,
            "de" => Lang::De,
            "es" => Lang::Es,
            "it" => Lang::It,
            _ => continue,
        };
        ipa.insert((lang, word), form);
    }
    Lex { en, ipa }
});

/// A case and accent insensitive lookup key. English capital I becomes i.
pub fn query_key(text: &str) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in text.chars() {
        let mapped = match ch {
            'İ' | 'I' | 'ı' => 'i',
            'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'Á' | 'À' | 'Â' | 'Ä' | 'Ã' | 'Å' => 'a',
            'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'Ó' | 'Ò' | 'Ô' | 'Õ' => 'o',
            'Ú' | 'Ù' | 'Û' => 'u',
            'Ñ' => 'n',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'á' | 'à' | 'â' | 'ä' | 'ã' | 'å' => 'a',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' => 'o',
            'ú' | 'ù' | 'û' => 'u',
            'ñ' => 'n',
            other => other,
        };
        if mapped == 'æ' {
            out.push('a');
            out.push('e');
            continue;
        }
        for low in mapped.to_lowercase() {
            if low.is_whitespace() {
                pending_space = !out.is_empty();
            } else {
                if pending_space {
                    out.push(' ');
                    pending_space = false;
                }
                out.push(low);
            }
        }
    }
    out
}

fn get(lang: Lang, key: &str) -> Option<&'static str> {
    match lang {
        Lang::En => LEX.en.get(key).copied(),
        _ => LEX.ipa.get(&(lang, key)).copied(),
    }
}

/// One source entry, or one per word for a phrase.
fn entry(lang: Lang, key: &str) -> Option<Vec<&'static str>> {
    if let Some(form) = get(lang, key) {
        return Some(vec![form]);
    }
    if key.contains(' ') {
        let mut out = Vec::new();
        for part in key.split(' ') {
            out.push(get(lang, part)?);
        }
        return Some(out);
    }
    None
}

fn hint(key: &str) -> Option<Lang> {
    Some(match key {
        "michelangelo" | "leonardo" | "vinci" | "juventus" => Lang::It,
        "barcelona" | "madrid" | "sevilla" | "javier" | "jose" | "jorge" | "juan" | "carlos" | "felipe" => Lang::Es,
        "versailles" | "notre" | "dame" | "bordeaux" | "renault" | "peugeot" | "citroen" | "camus" | "rousseau" | "voltaire" | "hugo"
        | "jules" | "verne" | "jacques" | "pierre" | "marie" | "louis" | "chopin" | "notre dame" => Lang::Fr,
        "nietzsche" | "goethe" | "mozart" | "freud" | "einstein" | "zurich" | "leipzig" | "schmidt" | "schumacher" | "volkswagen"
        | "porsche" | "mercedes" | "benz" | "johannes" | "wolfgang" => Lang::De,
        "beethoven" | "gemini" => Lang::En,
        _ => return None,
    })
}

// Strong spelling markers. A score of 4 or more beats the English default.
fn pattern_score(word: &str, lang: Lang) -> i32 {
    let low = word.to_lowercase();
    let table: &[(&str, i32, bool)] = match lang {
        Lang::En => &[
            ("th", 4, false),
            ("sh", 4, false),
            ("ch", 3, false),
            ("ee", 3, false),
            ("oo", 3, false),
            ("ck", 3, false),
            ("ph", 3, false),
            ("gh", 2, false),
            ("qu", 4, false),
            ("w", 2, false),
            ("x", 2, false),
            ("j", 2, false),
            ("oi", 2, false),
            ("ay", 2, false),
            ("ey", 2, false),
            ("oy", 2, false),
        ],
        Lang::Fr => &[
            ("eaux", 6, true),
            ("eau", 5, true),
            ("eux", 5, true),
            ("oux", 5, true),
            ("ille", 5, true),
            ("ez", 5, true),
            ("ier", 4, true),
            ("ois", 4, true),
            ("oit", 4, true),
            ("aise", 4, true),
            ("bourg", 4, true),
            ("agne", 4, true),
            ("eille", 5, true),
            ("omme", 3, true),
            ("et", 3, true),
            ("er", 2, true),
            ("é", 3, false),
            ("è", 3, false),
            ("ê", 3, false),
            ("ë", 3, false),
            ("î", 3, false),
            ("ï", 3, false),
            ("ô", 3, false),
            ("û", 3, false),
            ("ù", 3, false),
            ("ç", 3, false),
            ("œ", 5, false),
            ("à", 3, false),
        ],
        Lang::De => &[
            ("sch", 6, false),
            ("tsch", 7, false),
            ("stein", 5, true),
            ("berg", 4, true),
            ("burg", 4, true),
            ("mann", 4, true),
            ("witz", 5, true),
            ("hausen", 5, true),
            ("dorf", 4, true),
            ("feld", 4, true),
            ("wald", 4, true),
            ("bach", 4, true),
            ("hof", 3, true),
            ("brück", 5, false),
            ("brunn", 4, false),
            ("ß", 6, false),
            ("ä", 4, false),
            ("ö", 4, false),
            ("ü", 4, false),
            ("zwei", 5, false),
            ("volks", 5, false),
            ("porsch", 6, false),
            ("mercedes", 5, false),
            ("nietz", 6, false),
            ("goeth", 6, false),
            ("mozart", 5, false),
            ("freud", 5, false),
            ("einstein", 6, false),
            ("schmidt", 6, false),
            ("schumacher", 7, false),
            ("leipzig", 5, false),
            ("zurich", 4, false),
        ],
        Lang::It => &[
            ("ini", 4, true),
            ("etti", 5, true),
            ("ello", 4, true),
            ("ino", 3, true),
            ("one", 3, true),
            ("zione", 6, true),
            ("aglia", 5, true),
            ("eggi", 5, true),
            ("aggio", 5, true),
            ("ucci", 5, true),
            ("uzzi", 5, true),
            ("ardi", 4, true),
            ("gli", 5, false),
            ("gn", 3, false),
            ("cc", 2, false),
            ("zz", 2, false),
            ("michelangelo", 7, false),
            ("leonardo", 6, false),
            ("vinci", 6, false),
            ("juventus", 6, false),
        ],
        Lang::Es => &[
            ("ñ", 6, false),
            ("ll", 3, false),
            ("ez", 4, true),
            ("ito", 4, true),
            ("illo", 5, true),
            ("ado", 4, true),
            ("ido", 4, true),
            ("dad", 4, true),
            ("ción", 6, true),
            ("sión", 6, true),
            ("os", 2, true),
            ("as", 2, true),
            ("es", 2, true),
            ("javier", 6, false),
            ("josé", 6, false),
            ("jorge", 6, false),
            ("juan", 6, false),
            ("barcelona", 6, false),
        ],
    };
    let mut score = 0;
    for (pattern, weight, at_end) in table {
        let hit = if *at_end { low.ends_with(pattern) } else { low.contains(pattern) };
        if hit {
            score += weight;
        }
    }
    score
}

fn lookup(word: &str) -> Option<(Lang, Vec<&'static str>)> {
    let key = query_key(word);
    let order = [Lang::En, Lang::Fr, Lang::De, Lang::Es, Lang::It];
    let mut candidates = Vec::new();
    for lang in order {
        if entry(lang, &key).is_some() {
            candidates.push(lang);
        }
    }
    if candidates.is_empty() {
        return None;
    }
    let lang = if let Some(h) = hint(&key).filter(|h| candidates.contains(h)) {
        h
    } else {
        let mut best = None;
        for lang in [Lang::Fr, Lang::De, Lang::It, Lang::Es] {
            if !candidates.contains(&lang) {
                continue;
            }
            let score = pattern_score(&key, lang);
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((lang, score));
            }
        }
        let en_score = pattern_score(&key, Lang::En);
        match best {
            Some((lang, score)) if score >= 4 && score > en_score => lang,
            _ if candidates.contains(&Lang::En) => Lang::En,
            Some((lang, _)) => lang,
            None => Lang::En,
        }
    };
    entry(lang, &key).map(|forms| (lang, forms))
}

/// The Turkish suggestion for a word, or `None` when no source entry exists.
pub fn suggest(word: &str) -> Option<String> {
    let (lang, forms) = lookup(word)?;
    let key = query_key(word);
    let known = KNOWN.contains(key.as_str());
    let parts: Vec<&str> = word.split_whitespace().collect();
    let mut out = Vec::new();
    for (i, form) in forms.iter().enumerate() {
        let part = parts.get(i).copied().unwrap_or(word);
        let text = match lang {
            Lang::En => {
                if forms.len() > 1 && part.len() >= 2 && part.len() <= 3 && part.chars().all(|c| c.is_ascii_uppercase()) {
                    spell_acronym(part)
                } else {
                    let part_key = query_key(part);
                    let spelling = !known && !KNOWN.contains(part_key.as_str());
                    english_post(part, &arpabet_to_tr(form, part, spelling))
                }
            }
            _ => ipa_post(part, &ipa_to_tr(form, lang), lang),
        };
        out.push(text);
    }
    Some(out.join(" "))
}

fn spell_acronym(part: &str) -> String {
    let mut out = Vec::new();
    for c in part.chars() {
        let name = match c {
            'A' => "ey",
            'B' => "bi",
            'C' => "si",
            'D' => "di",
            'E' => "i",
            'F' => "ef",
            'G' => "ci",
            'H' => "eyç",
            'I' => "ay",
            'J' => "cey",
            'K' => "key",
            'L' => "el",
            'M' => "em",
            'N' => "en",
            'O' => "o",
            'P' => "pi",
            'Q' => "kü",
            'R' => "ar",
            'S' => "es",
            'T' => "ti",
            'U' => "yu",
            'V' => "vi",
            'W' => "dabılyu",
            'X' => "eks",
            'Y' => "vay",
            'Z' => "zi",
            _ => continue,
        };
        out.push(name);
    }
    out.join(" ")
}

const VOWEL_LETTERS: &str = "aeiouy";
const VOWEL_PHONES: [&str; 15] = ["AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW"];

#[derive(Clone)]
struct VowelGroup {
    text: String,
    start: usize,
    end: usize,
    magic: bool,
}

fn is_vowel_letter(c: char) -> bool {
    VOWEL_LETTERS.contains(c)
}

fn phone_base(raw: &str) -> (&str, u8) {
    if raw.as_bytes().last().is_some_and(u8::is_ascii_digit) {
        (&raw[..raw.len() - 1], raw.as_bytes()[raw.len() - 1] - b'0')
    } else {
        (raw, 1)
    }
}

fn vowel_groups(word: &str) -> Vec<VowelGroup> {
    let low: Vec<char> = word.to_lowercase().chars().collect();
    let mut groups = Vec::new();
    let mut i = 0;
    while i < low.len() {
        if is_vowel_letter(low[i]) {
            let mut j = i;
            while j < low.len() && is_vowel_letter(low[j]) {
                j += 1;
            }
            groups.push(VowelGroup { text: low[i..j].iter().collect(), start: i, end: j, magic: false });
            i = j;
        } else {
            i += 1;
        }
    }
    for g in &mut groups {
        if g.text.chars().count() == 1
            && g.end + 1 < low.len()
            && !is_vowel_letter(low[g.end])
            && low[g.end + 1..].iter().collect::<String>() == "e"
        {
            g.magic = true;
        }
    }
    groups
}

fn group_tr(text: &str) -> String {
    match text {
        "ai" | "ay" => "ay".into(),
        "ei" | "ey" => "ey".into(),
        "oi" | "oy" => "oy".into(),
        "aa" | "ee" | "ii" | "oo" | "uu" => text.replace('e', "i").replace('o', "u"),
        "ea" | "ie" => "i".into(),
        "ua" => "ua".into(),
        _ => text
            .chars()
            .filter_map(|c| match c {
                'a' => Some('a'),
                'e' => Some('e'),
                'i' => Some('i'),
                'o' => Some('o'),
                'u' => Some('u'),
                'y' => Some('i'),
                _ => None,
            })
            .collect(),
    }
}

fn spelling_vowels(phones: &[&str], word: &str) -> HashMap<usize, String> {
    let groups = vowel_groups(word);
    let idxs: Vec<usize> = phones.iter().enumerate().filter(|(_, raw)| VOWEL_PHONES.contains(&phone_base(raw).0)).map(|(i, _)| i).collect();
    if idxs.is_empty() || groups.is_empty() {
        return HashMap::new();
    }
    let mut groups = groups;
    while groups.len() < idxs.len() {
        let mut split = false;
        for k in 0..groups.len() {
            let chars: Vec<char> = groups[k].text.chars().collect();
            if chars.len() > 1 {
                let g = groups[k].clone();
                let first = VowelGroup { text: chars[0].to_string(), start: g.start, end: g.start + 1, magic: false };
                let rest = VowelGroup { text: chars[1..].iter().collect(), start: g.start + 1, end: g.end, magic: false };
                groups.splice(k..k + 1, [first, rest]);
                split = true;
                break;
            }
        }
        if !split {
            break;
        }
    }
    let mut out = HashMap::new();
    for (k, &i) in idxs.iter().enumerate() {
        let Some(g) = groups.get(k) else { break };
        let (base, _stress) = phone_base(phones[i]);
        if !matches!(base, "AA" | "AE") {
            continue;
        }
        let single = g.text.chars().count() == 1;
        if base == "AA" {
            if single {
                out.insert(i, g.text.clone());
            } else {
                out.insert(
                    i,
                    if matches!(g.text.as_str(), "aa" | "ee" | "oo") {
                        group_tr(&g.text)
                    } else {
                        g.text.chars().next().unwrap_or('a').to_string()
                    },
                );
            }
        } else if base == "AE" {
            let nxt = phones.get(i + 1).copied().unwrap_or("");
            let nxt_base = phone_base(nxt).0;
            // AE before a nasal keeps the written a; other AE keeps the old e.
            if !(nxt_base.starts_with('N') || nxt_base.starts_with("NG")) {
                continue;
            }
            if single {
                let vowel = if g.text == "y" { "i" } else { g.text.as_str() };
                out.insert(i, vowel.to_string());
            } else {
                out.insert(i, g.text.chars().next().unwrap_or('a').to_string());
            }
        }
    }
    out
}

fn arpabet_to_tr(phones: &str, word: &str, spelling: bool) -> String {
    let low = word.to_lowercase();
    let list: Vec<&str> = phones.split_whitespace().collect();
    let vmap = if spelling { spelling_vowels(&list, word) } else { HashMap::new() };
    let mut out = String::new();
    for (idx, raw) in list.iter().enumerate() {
        let (base, stress) = if raw.as_bytes().last().is_some_and(u8::is_ascii_digit) {
            (&raw[..raw.len() - 1], raw.as_bytes()[raw.len() - 1] - b'0')
        } else {
            (*raw, 1)
        };
        if let Some(v) = vmap.get(&idx) {
            out.push_str(v);
            continue;
        }
        let initial = idx == 0;
        let text = match base {
            "AA" => {
                if low.contains('o') {
                    "o"
                } else {
                    "a"
                }
            }
            "AE" => "e",
            "AH" => {
                if stress == 1 || (stress == 0 && initial) {
                    "a"
                } else {
                    "ı"
                }
            }
            "AO" => "o",
            "AW" => "av",
            "AY" => "ay",
            "EH" => "e",
            "ER" => {
                if stress == 1 {
                    "er"
                } else {
                    "ır"
                }
            }
            "EY" => "ey",
            "IH" => "i",
            "IY" => "i",
            "OW" => "o",
            "OY" => "oy",
            "UH" => "u",
            "UW" => "u",
            "B" => "b",
            "CH" => "ç",
            "D" => "d",
            "DH" => "d",
            "F" => "f",
            "G" => "g",
            "HH" => "h",
            "JH" => "c",
            "K" => "k",
            "L" => "l",
            "M" => "m",
            "N" => "n",
            "NG" => {
                if low.contains("nk") {
                    "n"
                } else {
                    "ng"
                }
            }
            "P" => "p",
            "R" => "r",
            "S" => "s",
            "SH" => "ş",
            "T" => "t",
            "TH" => "t",
            "V" => "v",
            "W" => {
                if let Some(pos) = low.find("qu")
                    && low[pos..].contains("ua")
                {
                    ""
                } else {
                    "v"
                }
            }
            "Y" => "y",
            "Z" => "z",
            "ZH" => "j",
            _ => "",
        };
        out.push_str(text);
    }
    if out.ends_with("tr") {
        out.truncate(out.len() - 2);
        out.push_str("tır");
    }
    out
}

fn english_post(word: &str, text: &str) -> String {
    let low = word.to_lowercase();
    let mut out = text.to_string();
    if low.ends_with("ia")
        && let Some(head) = out.strip_suffix("iı")
    {
        out = format!("{head}iya");
    }
    if low.ends_with('a') || low.ends_with("ah") || low.ends_with("as") {
        if let Some(head) = out.strip_suffix("ıs") {
            out = format!("{head}as");
        } else if let Some(head) = out.strip_suffix('ı') {
            out = format!("{head}a");
        }
    }
    if low.ends_with("eth")
        && let Some(head) = out.strip_suffix("it").or_else(|| out.strip_suffix("ıt"))
    {
        out = format!("{head}et");
    }
    if low.starts_with("eli")
        && let Some(rest) = out.strip_prefix("ili")
    {
        out = format!("eli{rest}");
    }
    if low.ends_with("zsche")
        && let Some(head) = out.strip_suffix('i')
    {
        out = format!("{head}e");
    }
    if low.ends_with("ini") {
        out = out.replace("ınay", "inay").replace("ını", "ini");
    }
    if low.ends_with("ax")
        && let Some(head) = out.strip_suffix("eks")
    {
        out = format!("{head}aks");
    }
    if low.starts_with("new")
        && let Some(rest) = out.strip_prefix("nu")
    {
        out = format!("niv{rest}");
    }
    if low.starts_with("sea")
        && let Some(rest) = out.strip_prefix("sie")
    {
        out = format!("siya{rest}");
    }
    if low.starts_with("master")
        && let Some(rest) = out.strip_prefix("mest")
    {
        out = format!("mast{rest}");
    }
    if low.ends_with("berg") {
        out = out.replace("bırg", "berg");
    }
    if low.ends_with("cks")
        && let Some(head) = out.strip_suffix("ıks")
    {
        out = format!("{head}aks");
    }
    if low.ends_with("ows")
        && let Some(head) = out.strip_suffix("oz")
    {
        out = format!("{head}ovs");
    }
    if low.starts_with("ren")
        && let Some(rest) = out.strip_prefix("rın")
    {
        out = format!("ren{rest}");
    }
    if low == "god" {
        out = "gad".into();
    } else if low == "of" {
        out = "of".into();
    } else if low == "us" {
        out = "as".into();
    }
    out
}

fn strip_ipa(ipa: &str) -> String {
    let mut s = ipa.trim().trim_matches('/').trim_matches('[').trim_matches(']').to_string();
    for (from, to) in [
        ("t ʃ", "ʧ"),
        ("d ʒ", "ʤ"),
        ("t s", "ts"),
        ("d z", "dz"),
        ("t͡ʃ", "ʧ"),
        ("tʃ", "ʧ"),
        ("d͡ʒ", "ʤ"),
        ("dʒ", "ʤ"),
        ("t͡s", "ts"),
        ("d͡z", "dz"),
        ("ɑ̃", "an"),
        ("ɛ̃", "en"),
        ("ɔ̃", "on"),
        ("œ̃", "ön"),
        ("ã", "an"),
        ("ẽ", "en"),
        ("ĩ", "in"),
        ("õ", "on"),
        ("ũ", "un"),
        ("ɚ", "ər"),
        ("ɝ", "ɜr"),
        ("n̩", "ən"),
        ("l̩", "əl"),
        ("m̩", "əm"),
        ("r̩", "ər"),
    ] {
        s = s.replace(from, to);
    }
    let mut out = String::new();
    for c in s.chars() {
        if "ˈˌːˑ.‿̯̩ʰʷʲˠˤ̥̪̺̻̼̟̠̈˞̃ ".contains(c) {
            continue;
        }
        out.push(c);
    }
    out
}

fn w_glide(s: &str) -> String {
    let mut out = String::new();
    let mut prev = '\0';
    for c in s.chars() {
        if c == 'w' && "bcdfghjklmnpqrstvzxɣʃʒʁ".contains(prev) {
            out.push('u');
        } else {
            out.push(c);
        }
        prev = c;
    }
    out
}

fn ipa_to_tr(ipa: &str, lang: Lang) -> String {
    let mut s = strip_ipa(ipa);
    match lang {
        Lang::Fr => s = w_glide(&s),
        Lang::De => {
            s = s.replace('ɐ', "ɨr");
            if s.ends_with("ɪç") {
                s.truncate(s.len() - 2);
                s.push_str("ɪg");
            }
        }
        Lang::Es => {
            s = s.replace('θ', "s").replace('ʝ', "y").replace('β', "v");
            s = w_glide(&s);
        }
        _ => {}
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        if i + 1 < chars.len() {
            let pair: String = chars[i..i + 2].iter().collect();
            if let Some(text) = ipa_two(&pair) {
                out.push_str(text);
                i += 2;
                continue;
            }
        }
        out.push_str(ipa_char(chars[i]));
        i += 1;
    }
    collapse_repeats(&out)
}

fn collapse_repeats(text: &str) -> String {
    let mut out = String::new();
    let mut last = '\0';
    let mut run = 0;
    for c in text.chars() {
        if c == last {
            run += 1;
        } else {
            last = c;
            run = 1;
        }
        if run < 3 {
            out.push(c);
        }
    }
    out
}

fn ipa_two(pair: &str) -> Option<&'static str> {
    Some(match pair {
        "aɪ" => "ay",
        "aʊ" => "av",
        "ɔʏ" => "oy",
        "ɔɪ" => "oy",
        "eɪ" => "ey",
        "oʊ" => "o",
        "əʊ" => "o",
        "ts" => "ts",
        "dz" => "dz",
        _ => return None,
    })
}

fn ipa_char(c: char) -> &'static str {
    match c {
        'p' => "p",
        'b' => "b",
        't' => "t",
        'd' => "d",
        'k' => "k",
        'g' => "g",
        'ɡ' => "g",
        'f' => "f",
        'v' => "v",
        's' => "s",
        'z' => "z",
        'ʃ' => "ş",
        'ʒ' => "j",
        'm' => "m",
        'n' => "n",
        'ŋ' => "ng",
        'ɲ' => "ny",
        'ʎ' => "ly",
        'l' => "l",
        'ɫ' => "l",
        'r' => "r",
        'ɾ' => "r",
        'ʁ' => "r",
        'ʀ' => "r",
        'ɹ' => "r",
        'ɻ' => "r",
        'j' => "y",
        'w' => "v",
        'ɥ' => "ü",
        'ç' => "h",
        'x' => "h",
        'χ' => "h",
        'ħ' => "h",
        'θ' => "t",
        'ð' => "d",
        'ɸ' => "f",
        'β' => "b",
        'ɣ' => "g",
        'ɟ' => "g",
        'c' => "k",
        'q' => "k",
        'ʔ' => "",
        'ʕ' => "",
        'ʋ' => "v",
        'ɕ' => "ş",
        'ʑ' => "j",
        'ʂ' => "ş",
        'ʐ' => "j",
        'i' => "i",
        'y' => "ü",
        'u' => "u",
        'e' => "e",
        'ø' => "ö",
        'o' => "o",
        'ə' => "e",
        'ɛ' => "e",
        'ɔ' => "o",
        'a' => "a",
        'ɑ' => "a",
        'œ' => "ö",
        'ɪ' => "i",
        'ʊ' => "u",
        'ʏ' => "ü",
        'ɐ' => "a",
        'æ' => "e",
        'ʌ' => "a",
        'ɒ' => "o",
        'ɜ' => "er",
        'ɞ' => "ö",
        'ɨ' => "ı",
        'ɯ' => "ı",
        'ɤ' => "a",
        'ɵ' => "ö",
        'ɘ' => "e",
        'ʧ' => "ç",
        'ʤ' => "c",
        _ => "",
    }
}

fn ipa_post(word: &str, text: &str, lang: Lang) -> String {
    let mut out = text.to_string();
    match lang {
        Lang::Fr => {
            if let Some(head) = out.strip_suffix("tr") {
                out = format!("{head}tır");
            }
        }
        Lang::De => {
            out = out.replace("pts", "pz");
            let low = word.to_lowercase();
            if low.starts_with("johann")
                && let Some(rest) = out.strip_prefix("yoan")
            {
                out = format!("yohann{rest}");
            }
            if low.ends_with("ig")
                && let Some(head) = out.strip_suffix('k')
            {
                out = format!("{head}g");
            }
        }
        _ => {}
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_examples_convert() {
        assert_eq!(suggest("Google").as_deref(), Some("gugıl"));
        assert_eq!(suggest("Apple").as_deref(), Some("epıl"));
        assert_eq!(suggest("Versailles").as_deref(), Some("versay"));
        assert_eq!(suggest("Juventus").as_deref(), Some("yuventus"));
        assert_eq!(suggest("Barcelona").as_deref(), Some("barselona"));
        assert_eq!(suggest("Mozart").as_deref(), Some("motsart"));
    }
}
