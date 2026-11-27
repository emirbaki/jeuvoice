//! The Turkish normalizer: written text to the spoken form the model reads.
//!
//! This is the engine's `trnorm.normalize` in Rust (Phase 5, work package P3). The app does not
//! call it directly: it is a step of the speech pipeline, and `parts::clean` runs it before the
//! Turkish lowercasing, exactly where the engine runs it. The module sits beside `parts.rs` for
//! that reason. `jeuvoice_core::turkish` is the script check's normalizer and drops punctuation,
//! so only its number words are reused.
//!
//! The order of the passes is the engine's order, from the most specific pattern (names,
//! abbreviations, dates, times, money) to the most generic (bare numbers, acronyms, symbols).
//! Every numeric pass accepts an apostrophe suffix and re-agrees it with the spoken form:
//! `15.00'de` becomes `on beşte`, `4'üncü` becomes `dördüncü`.
//!
//! Known gap: a Roman numeral with an apostrophe suffix ("V'e") stays a letter, as in the
//! engine's letter-name rule. The rule list in the Phase 5 plan notes the same gap.

mod lexicon;
mod numbers;

use std::sync::OnceLock;

use fancy_regex::{Captures, Regex};
use jeuvoice_core::turkish::{number_to_words, ordinal_to_words, tr_lower};

use numbers::{
    attach_suffix, digits_to_words, harmonize_clitic, is_thousands, read_digit_group, read_long_digits, read_number,
    VOWELS,
};

use lexicon as l;

const LOW_EXTRA: &str = "çğıöşüâîû";
const UP_EXTRA: &str = "ÇĞİÖŞÜÂÎÛ";

fn is_low(c: char) -> bool {
    c.is_ascii_lowercase() || LOW_EXTRA.contains(c)
}

fn is_up(c: char) -> bool {
    c.is_ascii_uppercase() || UP_EXTRA.contains(c)
}

fn is_let(c: char) -> bool {
    is_low(c) || is_up(c)
}
const LET: &str = "a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ";

/// A private-use mark after an expansion that a clitic follows. `pass_clitics` consumes it.
const MARK: char = '\u{e000}';

macro_rules! regex {
    ($name:ident, $pat:expr) => {
        fn $name() -> &'static Regex {
            static RE: OnceLock<Regex> = OnceLock::new();
            RE.get_or_init(|| Regex::new($pat).unwrap_or_else(|e| panic!("{}: {e}", stringify!($name))))
        }
    };
}

fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() * 2);
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('\\');
            out.push(c);
        }
    }
    out
}

fn tr_upper(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'i' => out.push('İ'),
            'ı' => out.push('I'),
            _ => out.extend(c.to_uppercase()),
        }
    }
    out
}

fn tr_capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => tr_upper(&first.to_string()) + chars.as_str(),
    }
}

/// Python's locale-free capital form, used for the name table forms.
fn ascii_capitalize(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

fn is_all_caps(word: &str) -> bool {
    let letters: Vec<char> = word.chars().filter(|c| c.is_alphabetic()).collect();
    letters.len() >= 2 && letters.iter().all(|c| c.is_uppercase())
}

fn suffix_of(stem: &str, suffix: &str) -> String {
    if suffix.is_empty() { stem.to_string() } else { attach_suffix(stem, suffix) }
}

fn last_word(s: &str) -> String {
    s.split_whitespace().last().map(tr_lower).unwrap_or_default()
}

fn int_value(s: &str) -> Option<u64> {
    let cleaned = s.replace('.', "");
    if cleaned.chars().all(|c| c.is_ascii_digit()) { cleaned.parse().ok() } else { None }
}

fn is_decimal(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn word_set(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| tr_lower(s)).collect()
}

// --------------------------------------------------------------------------- substitution

/// `rx.sub(repl, text)`, plus a mark after an expansion that a clitic follows. Only a changed
/// last word counts: "NATO" -> "nato" keeps the writer's "NATO mu".
fn sub<F: Fn(&Captures) -> String>(re: &Regex, text: &str, repl: F) -> String {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    for caps in re.captures_iter(text) {
        let Ok(caps) = caps else { continue };
        let Some(whole) = caps.get(0) else { continue };
        let new = repl(&caps);
        out.push_str(&text[pos..whole.start()]);
        let count = is_bare_count(whole.as_str());
        out.push_str(&new);
        if !last_word(&new).is_empty() && last_word(&new) != last_word(whole.as_str()) && clitic_at(text, whole.end(), count).is_some() {
            out.push(MARK);
        }
        pos = whole.end();
    }
    out.push_str(&text[pos..]);
    out
}

regex!(bare_count_re, r"^[\d.,\s-]+$");
regex!(word_after_re, r"^([ \t]+)([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+)(?![\w'])");
regex!(question_next_re, r#"^\s*["'’”»)\]]*\s*\?"#);
regex!(
    nominal_suffix_re,
    r"^(?:[ıiuü]|s[ıiuü]|[ıiuü]?m(?:[ıiuü]z)?|[ıiuü]?n(?:[ıiuü]z)?|l[ae]r(?:[ıi](?:m[ıi]z|n[ıi]z|[mn])?)?|l[ıiuü]k?|s[ıiuü]z)?(?:n?[ıiuü]n|y?[ae]|n[ae]|n?[dt][ae]n?|y?l[ae]|y?[ıiuü]|n[ıiuü])?$"
);

/// The question particle `mI` and its copula forms, and the clitic `dA`, as whole words.
fn is_clitic(word: &str) -> bool {
    let v: Vec<char> = word.chars().collect();
    if v.len() == 2 && v[0] == 'd' && "ae".contains(v[1]) {
        return true;
    }
    if v.len() < 2 || v[0] != 'm' || !"ıiuü".contains(v[1]) {
        return false;
    }
    let s = &v[2..];
    let pers = |s: &[char]| match s {
        [] => true,
        ['m'] | ['n'] | ['k'] => true,
        ['n', x, 'z'] => "ıiuü".contains(*x),
        ['l', x, 'r'] => "ae".contains(*x),
        _ => false,
    };
    if s.is_empty() {
        return true;
    }
    if s.len() == 3 && s[0] == 'y' && "ıiuü".contains(s[1]) && "mz".contains(s[2]) {
        return true;
    }
    if s.len() >= 3 && s[0] == 's' && "ıiuü".contains(s[1]) && s[2] == 'n' {
        let t = &s[3..];
        if t.is_empty() || (t.len() == 2 && "ıiuü".contains(t[0]) && t[1] == 'z') {
            return true;
        }
    }
    if s.len() >= 3 && s[0] == 'd' && "ıiuü".contains(s[1]) && s[2] == 'r' {
        let t = &s[3..];
        if t.is_empty() || (t.len() == 3 && t[0] == 'l' && "ae".contains(t[1]) && t[2] == 'r') {
            return true;
        }
    }
    if s.len() >= 3 && s[0] == 'y' && s[1] == 'd' && "ıiuü".contains(s[2]) {
        return pers(&s[3..]);
    }
    if s.len() >= 4 && s[0] == 'y' && s[1] == 'm' && "ıiuü".contains(s[2]) && s[3] == 'ş' {
        let t = &s[4..];
        if t.is_empty()
            || (t.len() == 2 && "ıiuü".contains(t[0]) && "mz".contains(t[1]))
            || (t.len() == 3 && t[0] == 's' && "ıiuü".contains(t[1]) && t[2] == 'n')
            || (t.len() == 5 && t[0] == 's' && "ıiuü".contains(t[1]) && t[2] == 'n' && "ıiuü".contains(t[3]) && t[4] == 'z')
            || (t.len() == 3 && t[0] == 'l' && "ae".contains(t[1]) && t[2] == 'r')
        {
            return true;
        }
    }
    if s.len() >= 3 && s[0] == 'y' && s[1] == 's' && "ae".contains(s[2]) {
        return pers(&s[3..]);
    }
    false
}

fn is_bare_count(s: &str) -> bool {
    bare_count_re().is_match(s).unwrap_or(false)
}

/// Match " <clitic>" at `pos`: all-lowercase or all-caps `mI` / `dA` forms only.
fn clitic_at(text: &str, pos: usize, count: bool) -> Option<usize> {
    let tail = text.get(pos..)?;
    let caps = word_after_re().captures(tail).ok().flatten()?;
    let whole = caps.get(0)?;
    if whole.start() != 0 {
        return None;
    }
    let g = caps.get(2)?;
    let word = &tail[g.start()..g.end()];
    let low = tr_lower(word);
    if word != low && word != tr_upper(&low) {
        return None;
    }
    if !is_clitic(&low) {
        return None;
    }
    if low.starts_with("müdür") {
        let after = pos + whole.end();
        let question = question_next_re().find(&text[after..]).ok().flatten().is_some_and(|q| q.start() == 0);
        if count || !question {
            return None;
        }
    }
    Some(pos + whole.end())
}

/// Re-agree `mI` / `dA` after a marked expansion with its last spoken vowel.
fn pass_clitics(text: &str) -> String {
    let mut parts = text.split(MARK);
    let mut out = parts.next().unwrap_or("").to_string();
    for part in parts {
        let mut pos = 0;
        let mut prev = String::new();
        loop {
            let tail = &part[pos..];
            let Some(end) = clitic_at(part, pos, false) else { break };
            let caps = word_after_re().captures(tail).ok().flatten();
            let Some(caps) = caps else { break };
            let Some(g) = caps.get(2) else { break };
            let word = &tail[g.start()..g.end()];
            let low = tr_lower(word);
            let chained = prev == "da" || prev == "de";
            if !prev.is_empty() && !(chained && low.starts_with('m')) {
                break;
            }
            let head: String = {
                let chars: Vec<char> = out.chars().collect();
                chars[chars.len().saturating_sub(48)..].iter().collect()
            };
            let clitic = harmonize_clitic(&tr_lower(&(head + &tail[..g.start()])), &low);
            out.push_str(&tail[..g.start()]);
            let written = if word != low { tr_upper(&clitic) } else { clitic.clone() };
            out.push_str(&written);
            prev = clitic;
            pos = end;
        }
        out.push_str(&part[pos..]);
    }
    out
}

// --------------------------------------------------------------------------- context helpers

fn context_before(text: &str, pos: usize, width: usize) -> String {
    let mut start = pos.saturating_sub(width);
    while start < pos && !text.is_char_boundary(start) {
        start += 1;
    }
    tr_lower(&text[start..pos])
}

fn tail_words(context: &str) -> Vec<String> {
    let tail = match context.rfind(|c: char| c.is_ascii_digit()) {
        Some(i) => &context[i + 1..],
        None => context,
    };
    tail.split(|c: char| !is_low(c))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

fn month_words() -> Vec<String> {
    word_set(&l::MONTHS[1..])
}

fn has_word(context: &str, words: &[&str], last: usize) -> bool {
    let toks = tail_words(context);
    if toks.last().is_some_and(|t| month_words().contains(t)) {
        return false;
    }
    let len = toks.len();
    toks[len.saturating_sub(last)..]
        .iter()
        .any(|t| words.iter().any(|w| t.starts_with(&tr_lower(w))))
}

fn cue_word(tok: &str, cues: &[&str]) -> bool {
    cues.iter().any(|c| {
        let c = tr_lower(c);
        tok == c
            || (!l::ID_EXACT.contains(&c.as_str())
                && tok.starts_with(&c)
                && nominal_suffix_re().find(&tok[c.len()..]).ok().flatten().is_some_and(|m| m.start() == 0 && m.end() == tok.len() - c.len()))
    })
}

fn has_cue(context: &str, cues: &[&str], last: usize) -> bool {
    let toks = tail_words(context);
    if toks.last().is_some_and(|t| month_words().contains(t)) {
        return false;
    }
    let len = toks.len();
    toks[len.saturating_sub(last)..].iter().any(|t| cue_word(t, cues))
}

fn quantity_before(context: &str) -> bool {
    tail_words(context).last().is_some_and(|t| l::QUANTITY_BEFORE.contains(&t.as_str()))
}

fn quantity_after(after: &str) -> bool {
    after_word(after).is_some_and(|w| cue_word(&w, &l::QUANTITY_AFTER))
}

fn after_word(text: &str) -> Option<String> {
    let trimmed = text.trim_start_matches([' ', '\t']);
    let word: String = trimmed.chars().take_while(|c| is_low(*c)).collect();
    if word.is_empty() { None } else { Some(word) }
}

fn quantity(context: &str, after: &str) -> bool {
    quantity_before(context) || quantity_after(after)
}

// --------------------------------------------------------------------------- regexes

regex!(
    emoji_re,
    "[\u{1F000}-\u{1FAFF}\u{1FC00}-\u{1FFFD}\u{2600}-\u{27BF}\u{2B00}-\u{2BFF}\u{2300}-\u{23FF}\u{FE0E}\u{FE0F}\u{20E3}]+"
);
regex!(apostrophe_between_re, r"(?<=\w)[’‘`´ʼ′](?=\w)");
regex!(double_quote_re, r#"[“”„«»]"#);
regex!(single_quote_re, r"[’‘]");
regex!(dash_between_digits_re, r"(?<=\d)\s?[–—]\s?(?=\d)");
regex!(dash_space_re, r"\s[–—]\s");
regex!(spaces_re, r"[ \t]+");
regex!(
    product_re,
    r"(?<=\d)[ \t]?[x×*][ \t]?(?=[\d₺$€£])"
);
regex!(
    phone_re,
    r"(?<![\w+])(\+90[\s.-]?|0[\s.-]?)?\(?([2-58]\d{2})\)?[\s.-]?(\d{3})[\s.-]?(\d{2})[\s.-]?(\d{2})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w])"
);
regex!(phone_444_re, r"(?<![\w])(444)[\s.-]?(\d)[\s.-]?(\d{3})(?!\d)");
regex!(
    ymd_re,
    r"(?<![\w.,])((?:1[89]|20)\d{2})(?:/(\d{1,2})/(\d{1,2})|\.(\d{2})\.(\d{2}))(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,/]\d)"
);
regex!(
    iso_date_re,
    r"(?<![\w.,])(\d{4})-(\d{2})-(\d{2})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(
    dmy_re,
    r"(?<![\w.,])(\d{1,2})([./-])(\d{1,2})\2(\d{4}|\d{2})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(
    month_year_re,
    r"(?<![\w.,])(0?[1-9]|1[0-2])[./]((?:19|20)\d{2})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(
    time_range_re,
    r"(?<![\w.,])([01]?\d|2[0-4])[:.]([0-5]\d)\s?-\s?([01]?\d|2[0-4])[:.]([0-5]\d)(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(
    time_colon_re,
    r"(?<![\w.,])([01]?\d|2[0-4]):([0-5]\d)(?::([0-5]\d))?(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(
    time_dot_re,
    r"(?<![\w.,])([01]?\d|2[0-4])\.([0-5]\d)(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(between_re, r"^[ \t]+(?:arası|arasında|arasındaki|aralığı|aralığında)\b");
regex!(
    degree_re,
    r"(?<![\w.,])(-?(?:-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d+[.,]\d+|-?\d+))\s?°\s?([CF])?(?![a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ])(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?"
);
regex!(
    power_re,
    r"(?:(?<![\w])([A-Za-z]{1,2}|\d+(?:[.,]\d+)?)|(\)))([²³])(?![\w])"
);
regex!(
    alnum_re,
    r"(?<![\w'])(?=[a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ\d-]*\d)(?=[a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ\d-]*[A-ZÇĞİÖŞÜÂÎÛ])([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ\d]+(?:-[a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ\d]+)*(?:(?<=\d)[.,]\d+)?)(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(alnum_piece_re, r"[a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+|\d+(?:[.,]\d+)?");
regex!(
    range_re,
    r"(?:(?<![\w.,-])(-)|(?<![\w.,]))((?:-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?))\s?-\s?(-?)((?:-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?))(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w]|[.,]\d)"
);
regex!(ratio_re, r"(?<![\w.,])(\d+,\d+)/(\d{1,3})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w/]|[.,]\d)");
regex!(fraction_re, r"(?<![\w./,])(\d{1,3})/(\d{1,3})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w/]|[.,]\d)");
regex!(
    roman_re,
    r"(?<![\w.])(M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3}))\.(?=\s+([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ][a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ']*))"
);
regex!(
    ordinal_dot_re,
    r"(?<![\w.,])(\d{1,4})\.(?=\s+([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ][a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ']*))"
);
regex!(list_re, r"(?<![\w.,])\d+(?:,\d+){2,}(?![\w.,])");
regex!(version_x_re, r"(?<![\w.,])(\d+(?:\.\d+)*)\.[xX](?![\w])");
regex!(version_re, r"(?<![\w.,])\d+(?:\.\d+){2,}(?![\w]|[.,]\d)");
regex!(word_hyphen_num_re, r"(?<=[a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]{2})-(?=\d)");
regex!(
    number_re,
    r"(?<![\w.,])(-)?((?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+|\.\d+)?)(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+)|([a-zçğıöşüâîû]+))?(?![\w])"
);
regex!(letter_dot_digit_re, r"([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+)\.(?=\d)");
regex!(leftover_digits_re, r"(\d+)(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?");
regex!(sentence_split_re, r"(?<=[.!?])\s+");
regex!(caps_word_re, r"[a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+");
regex!(
    acronym_re,
    r"(?<![\w'])([A-ZÇĞİÖŞÜÂÎÛ][A-ZÇĞİÖŞÜÂÎÛ]+|PhD)(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w])"
);
regex!(
    single_letter_re,
    r"(?<![\w'.])([A-DF-NPR-ZÇĞİÖŞÜÂÎÛ])(?=\s+[a-zçğıöşüâîû])"
);
regex!(
    single_letter_suffix_re,
    r"(?<![\w'.])([A-NPR-ZÇĞİÖŞÜÂÎÛ])'([a-zçğıöşüâîû]+|[A-ZÇĞİÖŞÜÂÎÛ]+)(?![\w'])"
);
regex!(initial_re, r"(?<![\w'.])([A-ZÇĞİÖŞÜÂÎÛ])\.(?=\s+[A-ZÇĞİÖŞÜÂÎÛ])");
regex!(symbol_and_re, r"\s&\s|(?<=\w)&(?=\w)");
regex!(symbol_x_re, r"(?<=\d)\s?[x×]\s?(?=\d)");
regex!(symbol_eq_re, r"\s?=\s?");
regex!(symbol_plus_re, r"(?<=\w)\s\+\s(?=\w)|(?<=\d)\+(?=\d)");
regex!(symbol_pm_re, r"±");
regex!(symbol_about_re, r"[~≈]\s?(?=\w)");
regex!(symbol_hash_re, r"(?<!\w)#(?=\w)");
regex!(symbol_at_re, r"(?<!\w)@(?=\w)");
regex!(symbol_section_re, r"§\s?");
regex!(symbol_numero_re, r"№\s?");
regex!(symbol_drop_re, r"[*_|•→←▪►✓✔]");
regex!(symbol_city_slash_re, r"\b([A-ZÇĞİÖŞÜÂÎÛ][a-zçğıöşüâîû]+)/(?=[A-ZÇĞİÖŞÜÂÎÛ][a-zçğıöşüâîû])");
regex!(symbol_slash_re, r"(?<=[\w])/(?=[\w])");
regex!(symbol_repeat_re, r"([!?])\1+");
regex!(cleanup_space_punct_re, r"\s+([,.;:!?)])");
regex!(cleanup_paren_re, r"\(\s+");
regex!(cleanup_comma_re, r",\s*,");

// --------------------------------------------------------------------------- tables

fn push_form(table: &mut Vec<(String, String)>, form: String, spoken: &str) {
    if !table.iter().any(|(key, _)| *key == form) {
        table.push((form, spoken.to_string()));
    }
}

fn name_table() -> &'static Vec<(String, String)> {
    static TABLE: OnceLock<Vec<(String, String)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::new();
        for (key, spoken) in l::FOREIGN_NAMES {
            if l::FOREIGN_NAMES_EXACT_CASE.contains(key) {
                push_form(&mut table, key.to_string(), spoken);
                push_form(&mut table, key.to_uppercase(), spoken);
            } else {
                let low = key.to_lowercase();
                push_form(&mut table, key.to_string(), spoken);
                push_form(&mut table, key.to_uppercase(), spoken);
                push_form(&mut table, tr_upper(key), spoken);
                push_form(&mut table, low.clone(), spoken);
                push_form(&mut table, ascii_capitalize(&low), spoken);
                push_form(&mut table, tr_capitalize(&low), spoken);
            }
        }
        for (key, spoken) in l::FOREIGN_NAMES {
            if let Some(entry) = table.iter_mut().find(|(k, _)| k == key) {
                entry.1 = spoken.to_string();
            }
        }
        table
    })
}

fn name_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let mut keys: Vec<&str> = name_table().iter().map(|(k, _)| k.as_str()).collect();
        keys.sort_by_key(|k| std::cmp::Reverse(k.chars().count()));
        let alt = keys.iter().map(|k| escape(k)).collect::<Vec<_>>().join("|");
        Regex::new(&format!(
            r"(?<![\w@./:\\])(?<!\w')({alt})(?:'([{LET}]+))?(?![\w@+]|'[{LET}]|[./:]\w)"
        ))
        .expect("the name expression")
    })
}

fn spoken_name(written: &str) -> String {
    name_table()
        .iter()
        .find(|(k, _)| k == written)
        .map(|(_, v)| v.clone())
        .unwrap_or_else(|| written.to_string())
}

regex!(
    url_re,
    r"(?i)\b(?:https?://)?(?:www\.)?[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|gov|edu|io|ai|tr|co|info|biz|me|app|dev)(?:\.[a-z]{2})?(?:/[^\s]*)?"
);
regex!(email_re, r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b");
regex!(iban_re, r"\bTR\s?(\d{2})((?:\s?\d{4}){5})\s?(\d{2})\b");
regex!(
    plate_re,
    r"(?<![\w])(0[1-9]|[1-7]\d|8[01])\s([A-ZÇĞİÖŞÜÂÎÛ]{1,3})\s(\d{2,5})(?:'([a-zçğıöşüâîûA-ZÇĞİÖŞÜÂÎÛ]+))?(?![\w])"
);
regex!(iban_group_re, r"\d{4}");

fn abbreviation_table() -> &'static Vec<(String, String)> {
    static TABLE: OnceLock<Vec<(String, String)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table: Vec<(String, String)> = l::ABBREVIATIONS.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        for key in l::TITLE_ABBREVIATIONS {
            let spoken = l::ABBREVIATIONS.iter().find(|(k, _)| *k == *key).map(|(_, v)| *v).unwrap_or("");
            for form in [key.replace(". ", "."), tr_upper(key), tr_upper(key).replace(". ", ".")] {
                push_form(&mut table, form, spoken);
            }
        }
        table
    })
}

fn abbreviation_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let mut keys: Vec<&str> = abbreviation_table().iter().map(|(k, _)| k.as_str()).collect();
        keys.sort_by_key(|k| std::cmp::Reverse(k.chars().count()));
        let alt = keys.iter().map(|k| escape(k)).collect::<Vec<_>>().join("|");
        Regex::new(&format!(r#"(?<![\w.])({alt})(?=[\s,;:!?)"']|$)"#)).expect("the abbreviation expression")
    })
}

fn spoken_abbreviation(key: &str) -> String {
    abbreviation_table()
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.clone())
        .unwrap_or_else(|| key.to_string())
}

fn number_suffix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^(?:[ıiuü]?nc[ıiuü])(.*)$").expect("the ordinal suffix expression"))
}

fn unit_alternation() -> String {
    let mut keys: Vec<&str> = l::UNITS.iter().map(|(k, _)| *k).collect();
    keys.sort_by_key(|k| std::cmp::Reverse(k.chars().count()));
    keys.iter().map(|k| escape(k)).collect::<Vec<_>>().join("|")
}

fn speed_alternation() -> String {
    let mut keys: Vec<&str> = l::SPEED_UNITS.iter().map(|(k, _, _)| *k).collect();
    keys.sort_by_key(|k| std::cmp::Reverse(k.chars().count()));
    keys.iter().map(|k| escape(k)).collect::<Vec<_>>().join("|")
}

fn unit_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r"(?<![\w.,])(-?(?:-?\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|-?\d+[.,]\d+|-?\d+))(?:\s?-\s?((?:-?\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|-?\d+[.,]\d+|-?\d+)))?\s?({})(?![\w²³/])(?:'([{LET}]+))?",
            unit_alternation()
        ))
        .expect("the unit expression")
    })
}

fn speed_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r"(?<![\w.,])((?:-?\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|-?\d+[.,]\d+|-?\d+))(?:\s?-\s?((?:-?\d{{1,3}}(?:\.\d{{3}})+(?:,\d+)?|-?\d+[.,]\d+|-?\d+)))?\s?({})(?![\w])(?:'([{LET}]+))?",
            speed_alternation()
        ))
        .expect("the speed expression")
    })
}

fn money_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r"(?<![\w])(₺|\$|€|£|¥|₽)\s?({})(?:'([{LET}]+))?(?![\w]|[.,]\d)",
            numu()
        ))
        .expect("the money prefix expression")
    })
}

fn money_postfix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r"(?<![\w.,])({})(?:\s?-\s?({}))?\s?(₺|\$|€|£|¥|₽|(?:TL|TRY|USD|EUR|GBP|JPY|RUB|CHF)(?![\w]))(?:'([{LET}]+))?(?![\w]|[.,]\d)",
            numu(),
            numu()
        ))
        .expect("the money postfix expression")
    })
}

fn scale_money_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(r"\b(bin|milyon|milyar|trilyon)\s(₺|\$|€|£|¥|₽|TL|TRY|USD|EUR|GBP|JPY|RUB|CHF)(?![\w])(?:'([{LET}]+))?"))
            .expect("the scale money expression")
    })
}

fn percent_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(
            r"(?<![\w])([%‰])\s?({})(?:\s?-\s?%?\s?({}))?(?:'([{LET}]+))?(?![\w]|[.,]\d)",
            numu(),
            numu()
        ))
        .expect("the percent prefix expression")
    })
}

fn percent_postfix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(&format!(r"(?<![\w.,])({})\s?%(?:'([{LET}]+))?(?![\w])", numu())).expect("the percent postfix expression")
    })
}

fn numu() -> &'static str {
    r"(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+[.,]\d+|\d+)"
}

// --------------------------------------------------------------------------- passes

fn pass_preclean(text: &str) -> String {
    use unicode_normalization::UnicodeNormalization;
    let mut text: String = text.nfc().collect();
    text = text.replace(MARK, "");
    text = emoji_re().replace_all(&text, " ").into_owned();
    text.retain(|c| !matches!(c, '\u{200b}' | '\u{200c}' | '\u{200d}' | '\u{feff}'));
    text = text.replace('\u{00a0}', " ").replace('\u{202f}', " ");
    text = apostrophe_between_re().replace_all(&text, "'").into_owned();
    text = double_quote_re().replace_all(&text, "\"").into_owned();
    text = single_quote_re().replace_all(&text, "'").into_owned();
    text = text.replace('…', "...");
    text = dash_between_digits_re().replace_all(&text, "-").into_owned();
    text = dash_space_re().replace_all(&text, ", ").into_owned();
    text = text.replace('−', "-");
    text = spaces_re().replace_all(&text, " ").into_owned();
    text.trim().to_string()
}

fn pass_names(text: &str) -> String {
    sub(name_re(), text, &|caps: &Captures<'_>| {
        let written = group(caps, 1);
        let spoken = suffix_of(&spoken_name(written), group(caps, 2));
        let first_upper = written.chars().next().is_some_and(|c| c.is_uppercase());
        if first_upper && !is_all_caps(written) { tr_capitalize(&spoken) } else { spoken }
    })
}

fn pass_abbreviations(text: &str) -> String {
    let out = sub(abbreviation_re(), text, &|caps: &Captures<'_>| {
        let key = group(caps, 1);
        let mut out = spoken_abbreviation(key);
        if l::SENTENCE_FINAL_ABBR.contains(&key) {
            let rest = &text[caps.get(0).map(|m| m.end()).unwrap_or(0)..];
            let upper_next = rest.trim_start_matches(char::is_whitespace).chars().next().is_some_and(|c| c.is_uppercase());
            if rest.trim().is_empty() || (upper_next && rest.starts_with(char::is_whitespace)) {
                out.push('.');
            }
        }
        out
    });
    let out = number_abbreviation_re().replace_all(&out, "numara ").into_owned();
    let out = place_abbreviation_re()
        .replace_all(&out, |caps: &Captures<'_>| {
            let word = group(caps, 1);
            let spoken = match word {
                "D" => "daire",
                "Tel" => "telefon",
                "GSM" => "ge se me",
                other => other,
            };
            format!("{spoken} ")
        })
        .into_owned();
    page_re().replace_all(&out, |caps: &Captures<'_>| {
        if group(caps, 1) == "s" { "sayfa " } else { "cilt " }
    })
    .into_owned()
}

regex!(number_abbreviation_re, r"(?<![\w.])(No|Nu|NO)\s?[:.]\s?(?=\d)");
regex!(place_abbreviation_re, r"(?<![\w.])(Kat|Daire|Blok|D|Tel|GSM)\s?:\s?(?=\d)");
regex!(page_re, r"(?<![\w.])([sc])\.\s?(?=\d)");

fn pass_products(text: &str) -> String {
    product_re()
        .replace_all(text, |caps: &Captures<'_>| {
            let whole = caps.get(0).map(|m| m.as_str()).unwrap_or("");
            let start = caps.get(0).map(|m| m.start()).unwrap_or(0);
            let bytes = text.as_bytes();
            if whole.trim() == "x" && start > 0 && bytes.get(start - 1) == Some(&b'0') && (start < 2 || !bytes[start - 2].is_ascii_alphanumeric()) {
                return whole.to_string();
            }
            " çarpı ".to_string()
        })
        .into_owned()
}

fn split_keep(text: &str, separators: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut piece = String::new();
    for c in text.chars() {
        if separators.contains(c) {
            if !piece.is_empty() {
                out.push(std::mem::take(&mut piece));
            }
            out.push(c.to_string());
        } else {
            piece.push(c);
        }
    }
    if !piece.is_empty() {
        out.push(piece);
    }
    out
}

fn read_web_token(token: &str) -> String {
    let mut parts = Vec::new();
    for piece in split_keep(token, "./@_-") {
        let lower = piece.to_lowercase();
        let spoken = match piece.as_str() {
            "." => "nokta".to_string(),
            "/" => "eğik çizgi".to_string(),
            "@" => "et".to_string(),
            "_" => "alt çizgi".to_string(),
            "-" => "tire".to_string(),
            _ if lower == "www" => "ve ve ve".to_string(),
            _ if lower == "com" => "kom".to_string(),
            _ if lower == "tr" => "te re".to_string(),
            _ if lower == "net" => "net".to_string(),
            _ if lower == "org" => "org".to_string(),
            _ if lower == "gov" => "gov".to_string(),
            _ if lower == "edu" => "edu".to_string(),
            _ if lower == "io" => "ay o".to_string(),
            _ if lower == "ai" => "ey ay".to_string(),
            _ if is_decimal(&piece) => {
                if piece.len() <= 4 { read_digit_group(&piece) } else { digits_to_words(&piece) }
            }
            _ => tr_lower(&piece),
        };
        parts.push(spoken);
    }
    parts.join(" ")
}

fn pass_web(text: &str) -> String {
    let text = sub(email_re(), text, &|caps: &Captures<'_>| read_web_token(group(caps, 0)));
    sub(url_re(), &text, &|caps: &Captures<'_>| {
        let token = group(caps, 0);
        let lower = token.to_lowercase();
        let stripped = if lower.starts_with("https://") {
            &token["https://".len()..]
        } else if lower.starts_with("http://") {
            &token["http://".len()..]
        } else {
            token
        };
        read_web_token(stripped.trim_end_matches('/'))
    })
}

fn pass_iban(text: &str) -> String {
    sub(iban_re(), text, &|caps: &Captures<'_>| {
        let mut groups = vec![read_digit_group(group(caps, 1))];
        for found in iban_group_re().find_iter(group(caps, 2)).flatten() {
            groups.push(digits_to_words(found.as_str()));
        }
        groups.push(read_digit_group(group(caps, 3)));
        format!("te re {}", groups.join(", "))
    })
}

fn pass_plates(text: &str) -> String {
    sub(plate_re(), text, &|caps: &Captures<'_>| {
        let letters = letters(group(caps, 2));
        let num = group(caps, 3);
        let tail = if num.len() == 4 {
            format!("{} {}", read_digit_group(&num[..2]), read_digit_group(&num[2..]))
        } else {
            read_digit_group(num)
        };
        suffix_of(&format!("{} {letters} {tail}", read_digit_group(group(caps, 1))), group(caps, 4))
    })
}

fn pass_phones(text: &str) -> String {
    let out = sub(phone_re(), text, &|caps: &Captures<'_>| {
        let prefix = group(caps, 1);
        let area = group(caps, 2);
        let whole = caps.get(0).map(|m| m.as_str()).unwrap_or("");
        if prefix.is_empty() && !whole.chars().any(|c| " \t.()-".contains(c)) {
            return whole.to_string();
        }
        let mut parts: Vec<String> = Vec::new();
        if prefix.starts_with('+') {
            parts.push("artı doksan".to_string());
            parts.push(number_to_words(area.parse().unwrap_or(0)));
        } else if !prefix.is_empty() {
            parts.push(format!("sıfır {}", number_to_words(area.parse().unwrap_or(0))));
        } else {
            parts.push(number_to_words(area.parse().unwrap_or(0)));
        }
        parts.push(read_digit_group(group(caps, 3)));
        parts.push(read_digit_group(group(caps, 4)));
        parts.push(suffix_of(&read_digit_group(group(caps, 5)), group(caps, 6)));
        parts.join(", ")
    });
    sub(phone_444_re(), &out, &|caps: &Captures<'_>| {
        format!(
            "dört yüz kırk dört, {}, {}",
            read_digit_group(group(caps, 2)),
            read_digit_group(group(caps, 3))
        )
    })
}

fn date_words(d: u64, mo: u64, y: Option<&str>) -> String {
    let mut out = format!("{} {}", number_to_words(d), l::MONTHS[mo as usize]);
    if let Some(y) = y.filter(|y| !y.is_empty()) {
        out.push(' ');
        out.push_str(&number_to_words(y.parse().unwrap_or(0)));
    }
    out
}

fn pass_dates(text: &str) -> String {
    let text = sub(ymd_re(), text, &|caps: &Captures<'_>| {
        let y = group(caps, 1);
        let mo = group_opt(caps, 2).or_else(|| group_opt(caps, 4)).unwrap_or("");
        let d = group_opt(caps, 3).or_else(|| group_opt(caps, 5)).unwrap_or("");
        let (mo, d) = (mo.parse::<u64>().unwrap_or(0), d.parse::<u64>().unwrap_or(0));
        if (1..=12).contains(&mo) && (1..=31).contains(&d) {
            suffix_of(&date_words(d, mo, Some(y)), group(caps, 6))
        } else {
            original(caps)
        }
    });
    let text = sub(iso_date_re(), &text, &|caps: &Captures<'_>| {
        let y = group(caps, 1);
        let (mo, d) = (group(caps, 2).parse::<u64>().unwrap_or(0), group(caps, 3).parse::<u64>().unwrap_or(0));
        if (1..=12).contains(&mo) && (1..=31).contains(&d) {
            suffix_of(&date_words(d, mo, Some(y)), group(caps, 4))
        } else {
            original(caps)
        }
    });
    let text = sub(dmy_re(), &text, &|caps: &Captures<'_>| {
        let d = group(caps, 1).parse::<u64>().unwrap_or(0);
        let mo = group(caps, 3).parse::<u64>().unwrap_or(0);
        if (1..=12).contains(&mo) && (1..=31).contains(&d) {
            suffix_of(&date_words(d, mo, Some(group(caps, 4))), group(caps, 5))
        } else {
            original(caps)
        }
    });
    sub(month_year_re(), &text, &|caps: &Captures<'_>| {
        let mo = group(caps, 1).parse::<u64>().unwrap_or(0);
        let y = group(caps, 2).parse::<u64>().unwrap_or(0);
        suffix_of(
            &format!("{} {}", l::MONTHS[mo as usize], number_to_words(y)),
            group(caps, 3),
        )
    })
}

fn ila(text: &str, end: usize) -> &'static str {
    if between_re().find(&text[end..]).ok().flatten().is_some_and(|m| m.start() == 0) {
        "ile"
    } else {
        "ila"
    }
}

fn time_words(h: &str, mi: &str, s: Option<&str>) -> String {
    let mut out = number_to_words(h.parse().unwrap_or(0));
    if let Some(s) = s {
        out.push(' ');
        out.push_str(&read_digit_group(mi));
        out.push(' ');
        out.push_str(&read_digit_group(s));
        return out;
    }
    if mi != "00" {
        out.push(' ');
        out.push_str(&read_digit_group(mi));
    }
    out
}

fn pass_times(text: &str) -> String {
    let text = sub(time_range_re(), text, &|caps: &Captures<'_>| {
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        suffix_of(
            &format!(
                "{} {} {}",
                time_words(group(caps, 1), group(caps, 2), None),
                ila(text, end),
                time_words(group(caps, 3), group(caps, 4), None)
            ),
            group(caps, 5),
        )
    });
    let text = sub(time_colon_re(), &text, &|caps: &Captures<'_>| {
        let s = if group(caps, 3).is_empty() { None } else { Some(group(caps, 3)) };
        suffix_of(&time_words(group(caps, 1), group(caps, 2), s), group(caps, 4))
    });
    sub(time_dot_re(), &text, &|caps: &Captures<'_>| {
        let start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let before_start = start.saturating_sub(2);
        let before2 = &text[before_start..start];
        if symbol_before_time_re().is_match(before2).unwrap_or(false) {
            return original(caps);
        }
        let mi = group(caps, 2);
        let before = context_before(&text, start, 32);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let after = tr_lower(&text[end..(end + 16).min(text.len())]);
        let mut timey = !group(caps, 3).is_empty() || has_word(&before, &l::TIME_CONTEXT, 3) || mi == "00" || mi == "30";
        if !timey && after_time_re().find(&after).ok().flatten().is_some_and(|m| m.start() == 0) {
            timey = true;
        }
        if !timey {
            return original(caps);
        }
        suffix_of(&time_words(group(caps, 1), mi, None), group(caps, 3))
    })
}

regex!(symbol_before_time_re, r"[%‰₺$€£]\s?$");
regex!(after_time_re, r"^\s+(?:saat|sabah|akşam|öğle|öğlen|öğleden|gece|itibaren|kadar|sularında|civarında|arası|arasında|randevu)");

fn money_words(amount: &str, currency: &str) -> String {
    if let Some(sub) = l::subunit(currency) {
        let m = money_amount_re(amount);
        if let Some((major, minor)) = m {
            let major = number_to_words(major);
            let minor = minor.parse::<u64>().unwrap_or(0);
            return if minor == 0 {
                format!("{major} {currency}")
            } else {
                format!("{major} {currency} {} {sub}", number_to_words(minor))
            };
        }
    }
    format!("{} {currency}", read_number(amount, "virgül"))
}

/// `({INT_TH}|\d+)[.,](\d{2})`, but not a thousands number.
fn money_amount_re(amount: &str) -> Option<(u64, String)> {
    if is_thousands(amount) {
        return None;
    }
    let (major, minor) = amount.rsplit_once([',', '.'])?;
    if minor.len() != 2 || !is_decimal(minor) {
        return None;
    }
    Some((int_value(major)?, minor.to_string()))
}

fn pass_money(text: &str) -> String {
    let text = sub(money_prefix_re(), text, &|caps: &Captures<'_>| {
        let sym = group(caps, 1);
        let word = l::currency_word(sym).unwrap_or("");
        suffix_of(&money_words(group(caps, 2), word), group(caps, 3))
    });
    let text = sub(money_postfix_re(), &text, &|caps: &Captures<'_>| {
        let a = group(caps, 1);
        let b = group(caps, 2);
        let word = l::currency_word(group(caps, 3)).unwrap_or("");
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        if !b.is_empty() {
            suffix_of(
                &format!("{} {} {}", read_number(a, "virgül"), ila(&text, end), money_words(b, word)),
                group(caps, 4),
            )
        } else {
            suffix_of(&money_words(a, word), group(caps, 4))
        }
    });
    sub(scale_money_re(), &text, &|caps: &Captures<'_>| {
        let word = l::currency_word(group(caps, 2)).unwrap_or("");
        suffix_of(&format!("{} {word}", group(caps, 1)), group(caps, 3))
    })
}

fn pass_percent(text: &str) -> String {
    let text = sub(percent_prefix_re(), text, &|caps: &Captures<'_>| {
        let sym = group(caps, 1);
        let word = if sym == "%" { "yüzde" } else { "binde" };
        let a = group(caps, 2);
        let b = group(caps, 3);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let body = if b.is_empty() {
            read_number(a, "virgül")
        } else {
            format!("{} {} {}", read_number(a, "virgül"), ila(&text, end), read_number(b, "virgül"))
        };
        suffix_of(&format!("{word} {body}"), group(caps, 4))
    });
    sub(percent_postfix_re(), &text, &|caps: &Captures<'_>| {
        suffix_of(&format!("yüzde {}", read_number(group(caps, 1), "virgül")), group(caps, 2))
    })
}

fn pass_degrees(text: &str) -> String {
    sub(degree_re(), text, &|caps: &Captures<'_>| {
        let mut out = format!("{} derece", read_number(group(caps, 1), "virgül"));
        if group(caps, 2) == "F" {
            out.push_str(" fahrenhayt");
        }
        suffix_of(&out, group(caps, 3))
    })
}

fn pass_units(text: &str) -> String {
    let text = sub(speed_re(), text, &|caps: &Captures<'_>| {
        let unit = group(caps, 3);
        let (per, word) = l::speed_unit(unit).unwrap_or(("", ""));
        let a = group(caps, 1);
        let b = group(caps, 2);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let num = if b.is_empty() {
            read_number(a, "virgül")
        } else {
            format!("{} {} {}", read_number(a, "virgül"), ila(&text, end), read_number(b, "virgül"))
        };
        suffix_of(&format!("{per} {num} {word}"), group(caps, 4))
    });
    sub(unit_re(), &text, &|caps: &Captures<'_>| {
        let unit = group(caps, 3);
        let word = l::unit_word(unit).unwrap_or("");
        let a = group(caps, 1);
        let b = group(caps, 2);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let num = if b.is_empty() {
            read_number(a, "virgül")
        } else {
            format!("{} {} {}", read_number(a, "virgül"), ila(&text, end), read_number(b, "virgül"))
        };
        suffix_of(&format!("{num} {word}"), group(caps, 4))
    })
}

fn pass_powers(text: &str) -> String {
    sub(power_re(), text, &|caps: &Captures<'_>| {
        let base = if group(caps, 1).is_empty() { group(caps, 2) } else { group(caps, 1) };
        let sup = group(caps, 3);
        if let Some(word) = l::unit_word(&format!("{base}{sup}")) {
            return word.to_string();
        }
        let power = if sup == "²" { "kare" } else { "küp" };
        if base.chars().all(char::is_alphabetic) {
            if base.chars().count() > 1 {
                return original(caps);
            }
            let upper = tr_upper(base);
            let name = upper.chars().next().and_then(l::letter_name).unwrap_or(base);
            return format!("{name} {power}");
        }
        format!("{base} {power}")
    })
}

fn pronounceable(word: &str) -> bool {
    let w = tr_lower(word);
    let flags: Vec<bool> = w.chars().filter(|c| c.is_alphabetic()).map(|c| VOWELS.contains(c)).collect();
    let n = flags.len();
    if n <= 2 || !flags.iter().any(|v| *v) {
        return false;
    }
    let (mut run, mut maxrun) = (0, 0);
    for v in &flags {
        run = if *v { 0 } else { run + 1 };
        maxrun = maxrun.max(run);
    }
    if n >= 5 {
        return maxrun <= 3 && flags.iter().filter(|v| **v).count() as f64 / n as f64 >= 0.3;
    }
    let starts_cc = !flags[0] && !flags[1];
    let ends_cc = !flags[n - 1] && !flags[n - 2];
    maxrun <= 2 && !starts_cc && !ends_cc
}

fn letters(token: &str) -> String {
    let chars: Vec<char> = token.chars().filter(|c| c.is_alphabetic()).collect();
    let count = chars.len();
    chars
        .iter()
        .map(|c| {
            if *c == 'I' && count > 1 {
                "i".to_string()
            } else {
                l::letter_name(*c).map(str::to_string).unwrap_or_else(|| tr_lower(&c.to_string()))
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn read_alnum(token: &str) -> String {
    let mut out = Vec::new();
    for caps in alnum_piece_re().captures_iter(token) {
        let Ok(caps) = caps else { continue };
        let piece = caps.get(0).map(|m| m.as_str()).unwrap_or("");
        let first_digit = piece.chars().next().is_some_and(|c| c.is_ascii_digit());
        if !is_decimal(piece) && first_digit {
            out.push(read_number(piece, "nokta"));
        } else if is_decimal(piece) {
            out.push(if piece.len() >= 5 { digits_to_words(piece) } else { read_digit_group(piece) });
        } else if let Some(word) = l::acronym_word(piece) {
            out.push(word.to_string());
        } else if is_all_caps(piece) || piece.chars().count() == 1 {
            out.push(if pronounceable(piece) { tr_lower(piece) } else { letters(piece) });
        } else {
            out.push(piece.to_string());
        }
    }
    out.join(" ")
}

fn pass_alnum(text: &str) -> String {
    sub(alnum_re(), text, &|caps: &Captures<'_>| {
        suffix_of(&read_alnum(group(caps, 1)), group(caps, 2))
    })
}

fn attach_number_suffix(n: u64, words: &str, suffix: &str) -> String {
    if suffix.is_empty() {
        return words.to_string();
    }
    let s = tr_lower(suffix);
    if let Some(caps) = number_suffix_re().captures(&s).ok().flatten() {
        let rest = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let ordinal = ordinal_to_words(n);
        return if rest.is_empty() { ordinal } else { attach_suffix(&ordinal, rest) };
    }
    attach_suffix(words, &s)
}

fn pass_ranges(text: &str) -> String {
    sub(range_re(), text, &|caps: &Captures<'_>| {
        let sa = group(caps, 1);
        let a = group(caps, 2);
        let sb = group(caps, 3);
        let b = group(caps, 4);
        let suf = group(caps, 5);
        let start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        let mut av = a.split(',').next().and_then(int_value).map(|v| v as i64);
        let mut bv = b.split(',').next().and_then(int_value).map(|v| v as i64);
        if !sa.is_empty() {
            av = av.map(|v| -v);
        }
        if !sb.is_empty() {
            bv = bv.map(|v| -v);
        }
        let first = read_number(&format!("{sa}{a}"), "nokta");
        let last = |v: Option<i64>| {
            if let (Some(v), false) = (v, suf.is_empty()) {
                attach_number_suffix(v.unsigned_abs(), &read_number(b, "nokta"), suf)
            } else {
                suffix_of(&read_number(&format!("{sb}{b}"), "nokta"), suf)
            }
        };
        let descending = av.zip(bv).is_some_and(|(a, b)| b <= a);
        let before = context_before(text, start, 40);
        let after = tr_lower(&text[end..(end + 30).min(text.len())]);
        let score_after = l::SCORE_CONTEXT.iter().any(|w| after.trim_start().starts_with(&tr_lower(w)));
        if descending || has_word(&before, &l::SCORE_CONTEXT, 3) || score_after {
            return format!("{first} {}", last(bv));
        }
        format!("{first} {} {}", ila(text, end), last(int_value(b).map(|v| v as i64)))
    })
}

fn address_number(text: &str, start: usize, end: usize) -> bool {
    let context = context_before(text, start, 24);
    let words = context.split(|c: char| !is_let(c)).filter(|w| !w.is_empty()).collect::<Vec<_>>();
    if words.last().is_some_and(|w| l::ADDRESS_NUMBER_CONTEXT.contains(w)) {
        return true;
    }
    address_after_re()
        .find(&tr_lower(&text[end..(end + 16).min(text.len())]))
        .ok()
        .flatten()
        .is_some_and(|m| m.start() == 0)
}

regex!(address_after_re, r"^\s*(?:nolu|no'lu|numaralı)\b");

fn pass_fractions(text: &str) -> String {
    let text = sub(ratio_re(), text, &|caps: &Captures<'_>| {
        suffix_of(
            &format!("{} bölü {}", read_number(group(caps, 1), "nokta"), number_to_words(group(caps, 2).parse().unwrap_or(0))),
            group(caps, 3),
        )
    });
    sub(fraction_re(), &text, &|caps: &Captures<'_>| {
        let a = group(caps, 1).parse::<u64>().unwrap_or(0);
        let b = group(caps, 2).parse::<u64>().unwrap_or(0);
        let suf = group(caps, 3);
        let start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        if (a, b) == (24, 7) {
            return suffix_of("yirmi dört yedi", suf);
        }
        if address_number(&text, start, end) {
            return suffix_of(&format!("{} bölü {}", number_to_words(a), number_to_words(b)), suf);
        }
        if b == 0 {
            return original(caps);
        }
        if a >= b && (1..=31).contains(&a) && (1..=12).contains(&b) {
            return suffix_of(&date_words(a, b, None), suf);
        }
        if a < b {
            return suffix_of(&format!("{} {}", attach_suffix(&number_to_words(b), "de"), number_to_words(a)), suf);
        }
        suffix_of(&format!("{} bölü {}", number_to_words(a), number_to_words(b)), suf)
    })
}

fn roman_to_int(s: &str) -> u64 {
    let value = |c: char| match c {
        'I' => 1,
        'V' => 5,
        'X' => 10,
        'L' => 50,
        'C' => 100,
        'D' => 500,
        'M' => 1000,
        _ => 0,
    };
    let chars: Vec<char> = s.chars().collect();
    let mut total = 0i64;
    for (i, c) in chars.iter().enumerate() {
        let v = value(*c);
        if chars.get(i + 1).is_some_and(|n| value(*n) > v) {
            total -= v;
        } else {
            total += v;
        }
    }
    total.max(0) as u64
}

fn ordinal_noun(word: &str) -> bool {
    let word = if is_all_caps(word) { tr_capitalize(&tr_lower(word)) } else { word.to_string() };
    let before = word.split('\'').next().unwrap_or("");
    l::ORDINAL_CAP_NOUNS.contains(&before) || l::ORDINAL_CAP_PREFIXES.iter().any(|p| word.starts_with(p))
}

regex!(capital_initial_re, r"(?<![\w.])[A-ZÇĞİÖŞÜÂÎÛ]\.$");

fn title_before(text: &str, start: usize) -> bool {
    let from = start.saturating_sub(24);
    let before = &text[from..start];
    let trimmed = before.trim_end_matches([' ', '\t']);
    if let Some(word) = trimmed.split(|c: char| !is_low(c)).filter(|w| !w.is_empty()).next_back() {
        let full = trimmed.trim_end_matches('.').trim_end();
        if full.ends_with(word) && l::INITIAL_TITLES.contains(&word) {
            return true;
        }
    }
    capital_initial_re().is_match(trimmed).unwrap_or(false)
}

fn pass_roman(text: &str) -> String {
    sub(roman_re(), text, &|caps: &Captures<'_>| {
        let tok = group(caps, 1);
        let next = group(caps, 2);
        if tok.is_empty() || (tok.chars().count() == 1 && !"IVX".contains(tok)) {
            return original(caps);
        }
        if tok.chars().count() == 1 {
            let lower_next = next.chars().next().is_some_and(|c| c.is_lowercase());
            if !(lower_next || ordinal_noun(next)) {
                let start = caps.get(0).map(|m| m.start()).unwrap_or(0);
                if tok == "V" || title_before(text, start) {
                    return original(caps);
                }
            }
        }
        ordinal_to_words(roman_to_int(tok))
    })
}

fn pass_ordinals(text: &str) -> String {
    sub(ordinal_dot_re(), text, &|caps: &Captures<'_>| {
        let n = group(caps, 1).parse::<u64>().unwrap_or(0);
        let next = group(caps, 2);
        let lower_next = next.chars().next().is_some_and(|c| c.is_lowercase());
        if lower_next || ordinal_noun(next) { ordinal_to_words(n) } else { original(caps) }
    })
}

fn dotted(s: &str) -> String {
    s.split('.')
        .map(|p| if p.len() <= 3 { read_digit_group(p) } else { digits_to_words(p) })
        .collect::<Vec<_>>()
        .join(" nokta ")
}

fn number_words_set() -> &'static Vec<&'static str> {
    static SET: OnceLock<Vec<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        "sıfır bir iki üç dört beş altı yedi sekiz dokuz on yirmi otuz kırk elli altmış yetmiş seksen doksan yüz bin milyon milyar trilyon katrilyon".split_whitespace().collect()
    })
}

fn postcode(text: &str, start: usize, end: usize, num: &str) -> bool {
    let tail = &text[end..];
    let trimmed = tail.trim_start_matches([' ', '\t']);
    let next_upper = trimmed.chars().next().is_some_and(|c| c.is_uppercase());
    if num.len() != 5 || !next_upper || !("01" <= &num[..2] && &num[..2] <= "81") {
        return false;
    }
    let context = context_before(text, start, 100);
    let words: Vec<String> = context
        .split(|c: char| !(is_low(c) || c == '\''))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect();
    if !words.iter().any(|w| l::ADDRESS_CONTEXT.contains(&w.as_str())) {
        return false;
    }
    let head = text[..start].trim_end_matches([' ', '\t']);
    let prev = head
        .split(|c: char| !is_let(c))
        .filter(|w| !w.is_empty())
        .next_back()
        .map(tr_lower)
        .unwrap_or_default();
    let door = head.chars().next_back().is_some_and(|c| c.is_ascii_digit()) || number_words_set().contains(&prev.as_str());
    if is_all_caps(trimmed) {
        return door;
    }
    door || head.is_empty() || head.ends_with(|c: char| matches!(c, ',' | '/' | ':' | ';' | '\n')) || l::ADDRESS_CONTEXT.contains(&prev.as_str())
}

fn spoken_number(text: &str, start: usize, end: usize, sign: &str, num: &str, suffix: &str) -> String {
    let neg = !sign.is_empty() && (start == 0 || !text[..start].chars().next_back().is_some_and(char::is_alphanumeric));
    let prefix = if neg {
        "eksi ".to_string()
    } else if !sign.is_empty() {
        "-".to_string()
    } else {
        String::new()
    };
    let after = tr_lower(&text[end..(end + 24).min(text.len())]);
    if is_decimal(num) {
        let ctx = context_before(text, start, 32);
        let count = quantity(&ctx, &after);
        let id_like = num.len() >= 5
            && (num.starts_with('0')
                || num.len() >= 10
                || (!count && has_cue(&ctx, &l::ID_CONTEXT, 3))
                || id_after_re().find(&after).ok().flatten().is_some_and(|m| m.start() == 0)
                || postcode(text, start, end, num));
        let code_like = num.len() >= 4 && !count && has_cue(&ctx, &l::CODE_CONTEXT, 2);
        if id_like || code_like {
            let spoken = if num.len() <= 8 { digits_to_words(num) } else { read_long_digits(num) };
            return prefix + &suffix_of(&spoken, suffix);
        }
        if num.starts_with('0') && num.len() > 1 {
            return prefix + &suffix_of(&read_digit_group(num), suffix);
        }
        let n = num.parse().unwrap_or(0);
        return prefix + &attach_number_suffix(n, &number_to_words(n), suffix);
    }
    let ctx_before = context_before(text, start, 24);
    let unit_words = l::UNITS.iter().map(|(_, v)| *v).chain(["kilo", "lira", "dolar", "avro", "kuruş", "derece", "saat", "dakika", "saniye", "gün", "yıl", "ay", "hafta"].into_iter());
    let mut unit_sorted: Vec<&str> = unit_words.collect();
    unit_sorted.sort_by_key(|w| std::cmp::Reverse(w.chars().count()));
    let unit_alt = unit_sorted.iter().map(|w| escape(w)).collect::<Vec<_>>().join("|");
    let dot_word = if after_scale_re().is_match(&after).unwrap_or(false)
        || after_unit_re(&unit_alt).is_match(&after).unwrap_or(false)
        || has_word(&ctx_before, &["yüzde", "oran", "faiz", "puan", "not", "ortalama"], 3)
    {
        "virgül"
    } else {
        "nokta"
    };
    let words = read_number(num, dot_word);
    if !num.contains(',') && is_thousands(num) {
        let value = int_value(num).unwrap_or(0);
        return prefix + &attach_number_suffix(value, &words, suffix);
    }
    prefix + &suffix_of(&words, suffix)
}

regex!(id_after_re, r"^\s*(?:numara|no\b|nolu|kodu|kodlu)");
regex!(after_scale_re, r"^\s+(?:bin|milyon|milyar|trilyon)\b");

fn after_unit_re(alternation: &str) -> Regex {
    Regex::new(&format!(r"^\s+(?:{alternation})")).expect("the after unit expression")
}

fn pass_numbers(text: &str) -> String {
    let text = sub(list_re(), text, &|caps: &Captures<'_>| {
        caps.get(0)
            .map(|m| {
                m.as_str()
                    .split(',')
                    .map(|x| number_to_words(x.parse().unwrap_or(0)))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default()
    });
    let text = sub(version_x_re(), &text, |caps: &Captures<'_>| format!("{} nokta iks", dotted(group(caps, 1))));
    let text = sub(version_re(), &text, &|caps: &Captures<'_>| {
        let whole = caps.get(0).map(|m| m.as_str()).unwrap_or("");
        if is_thousands(whole) { whole.to_string() } else { dotted(whole) }
    });
    let text = word_hyphen_num_re().replace_all(&text, " ").into_owned();

    sub(number_re(), &text, &|caps: &Captures<'_>| {
        let sign = group(caps, 1);
        let num = group(caps, 2);
        let suffix = group(caps, 3);
        let bare = group(caps, 4);
        let start = caps.get(0).map(|m| m.start()).unwrap_or(0);
        let end = caps.get(0).map(|m| m.end()).unwrap_or(0);
        if !bare.is_empty() {
            if !l::BARE_NUMBER_SUFFIXES.contains(&tr_lower(bare).as_str()) {
                let word = if bare == "x" { "iks".to_string() } else { bare.to_string() };
                return format!("{} {word}", spoken_number(&text, start, end, sign, num, ""));
            }
            return spoken_number(&text, start, end, sign, num, &tr_lower(bare));
        }
        spoken_number(&text, start, end, sign, num, suffix)
    })
}

fn pass_leftover_digits(text: &str) -> String {
    let text = letter_dot_digit_re()
        .replace_all(text, |caps: &Captures<'_>| {
            let word = group(caps, 1);
            if number_words_set().contains(&tr_lower(word).as_str()) {
                format!("{word} nokta ")
            } else {
                format!("{word} ")
            }
        })
        .into_owned();
    leftover_digits_re()
        .replace_all(&text, |caps: &Captures<'_>| {
            let digits = group(caps, 1);
            let suffix = group(caps, 2);
            if digits.len() > 21 {
                return format!(" {} ", suffix_of(&digits_to_words(digits), suffix));
            }
            let words = read_digit_group(digits);
            if digits.starts_with('0') {
                return format!(" {} ", suffix_of(&words, suffix));
            }
            format!(" {} ", attach_number_suffix(digits.parse().unwrap_or(0), &words, suffix))
        })
        .into_owned()
}

fn expansion_stems() -> &'static Vec<&'static str> {
    static STEMS: OnceLock<Vec<&'static str>> = OnceLock::new();
    STEMS.get_or_init(|| {
        let mut stems: Vec<&'static str> = number_words_set().clone();
        stems.extend([
            "dörd", "nokta", "virgül", "buçuk", "yüzde", "binde", "eksi", "artı", "çarpı", "bölü", "ila", "lira",
            "kuruş", "dolar", "avro", "sent", "sterlin", "derece",
        ]);
        stems
    })
}

fn pronounceable_or_word(word: &str) -> bool {
    if l::CAPS_WORDS.contains(&word) || pronounceable(word) || word.chars().count() == 1 {
        return true;
    }
    !l::EVAL_ACRONYMS.contains(&word) && word_shaped(word)
}

const ONSETS: &[&str] = &[
    "bl", "br", "dr", "fl", "fr", "gl", "gr", "kl", "kr", "pl", "pr", "sf", "sk", "sl", "sm", "sn", "sp", "st",
    "şp", "şt", "tr", "skr", "spr", "str",
];
const CODAS: &[&str] = &[
    "rk", "rt", "rç", "rs", "rş", "rz", "rp", "rf", "rm", "rn", "rd", "rb", "rg", "nk", "nç", "nt", "ns", "nd",
    "ng", "nz", "lk", "lt", "lç", "lp", "lm", "lf", "ls", "şk", "şt", "st", "sk", "kt", "ks", "ft", "pt", "ps", "mp",
];

fn word_shaped(word: &str) -> bool {
    let low = tr_lower(word);
    if !low.chars().any(|c| VOWELS.contains(c)) {
        return false;
    }
    let lead: String = low.chars().take_while(|c| !VOWELS.contains(*c)).collect();
    let trail: String = low.chars().rev().take_while(|c| !VOWELS.contains(*c)).collect::<Vec<_>>().into_iter().rev().collect();
    if (lead.chars().count() > 1 && !ONSETS.contains(&lead.as_str()))
        || (trail.chars().count() > 1 && !CODAS.contains(&trail.as_str()))
    {
        return false;
    }
    let stripped: String = low.trim_matches(|c| VOWELS.contains(c)).to_string();
    let mut run = 0;
    for c in stripped.chars() {
        if VOWELS.contains(c) {
            run = 0;
        } else {
            run += 1;
            if run > 4 {
                return false;
            }
        }
    }
    true
}

fn lower_caps_headlines(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    for sentence in sentence_split_re().split(text).filter_map(|s| s.ok()) {
        let words: Vec<String> = caps_word_re()
            .find_iter(sentence)
            .filter_map(|m| m.ok().map(|m| m.as_str().to_string()))
            .filter(|w| !(w == &tr_lower(w) && expansion_stems().iter().any(|s| w.starts_with(s))))
            .collect();
        let letters: Vec<char> = words.iter().flat_map(|w| w.chars()).collect();
        let caps_words: Vec<&String> = words.iter().filter(|w| is_all_caps(w)).collect();
        let caps = letters.iter().filter(|c| c.is_uppercase()).count();
        if letters.len() >= 12
            && caps as f64 / letters.len() as f64 > 0.8
            && caps_words.len() >= 3
        {
            out.push(
                caps_word_re()
                    .replace_all(sentence, |caps: &Captures<'_>| {
                        let w = group(caps, 0);
                        if l::acronym_word(w).is_some() || !pronounceable_or_word(w) { w.to_string() } else { tr_lower(w) }
                    })
                    .into_owned(),
            );
        } else {
            out.push(sentence.to_string());
        }
    }
    out.join(" ")
}

fn pass_acronyms(text: &str) -> String {
    let text = sub(acronym_re(), text, &|caps: &Captures<'_>| {
        let tok = group(caps, 1);
        let suffix = group(caps, 2);
        let spoken = if let Some(word) = l::acronym_word(tok) {
            if suffix.is_empty() {
                return word.to_string();
            }
            word.to_string()
        } else if l::CAPS_WORDS.contains(&tok) || pronounceable(tok) {
            let mut out = tr_lower(tok);
            if !suffix.is_empty() {
                out.push('\'');
                out.push_str(&tr_lower(suffix));
            }
            return out;
        } else {
            letters(tok)
        };
        if suffix.is_empty() {
            return spoken;
        }
        if !spoken.contains(' ') {
            return format!("{spoken}'{}", tr_lower(suffix));
        }
        suffix_of(&spoken, suffix)
    });
    sub(single_letter_re(), &text, &|caps: &Captures<'_>| {
        let c = group(caps, 1).chars().next();
        c.and_then(l::letter_name).unwrap_or(group(caps, 1)).to_string()
    })
}

fn pass_letter_names(text: &str) -> String {
    let text = sub(single_letter_suffix_re(), text, &|caps: &Captures<'_>| {
        let c = group(caps, 1).chars().next();
        let name = c.and_then(l::letter_name).unwrap_or(group(caps, 1));
        suffix_of(name, group(caps, 2))
    });
    initial_re()
        .replace_all(&text, |caps: &Captures<'_>| {
            let c = group(caps, 1).chars().next();
            let name = c.and_then(l::letter_name).unwrap_or(group(caps, 1));
            format!("{name}.")
        })
        .into_owned()
}

fn pass_symbols(text: &str) -> String {
    let text = symbol_and_re().replace_all(text, " ve ").into_owned();
    let text = symbol_x_re().replace_all(&text, " çarpı ").into_owned();
    let text = symbol_eq_re().replace_all(&text, " eşittir ").into_owned();
    let text = symbol_plus_re().replace_all(&text, " artı ").into_owned();
    let text = symbol_pm_re().replace_all(&text, " artı eksi ").into_owned();
    let text = symbol_about_re().replace_all(&text, "yaklaşık ").into_owned();
    let text = symbol_hash_re().replace_all(&text, "").into_owned();
    let text = symbol_at_re().replace_all(&text, "").into_owned();
    let text = symbol_section_re().replace_all(&text, "paragraf ").into_owned();
    let text = symbol_numero_re().replace_all(&text, "numara ").into_owned();
    let text = symbol_drop_re().replace_all(&text, " ").into_owned();
    let text = symbol_city_slash_re().replace_all(&text, "$1, ").into_owned();
    let text = symbol_slash_re().replace_all(&text, " ").into_owned();
    symbol_repeat_re().replace_all(&text, "$1").into_owned()
}

fn cleanup(text: &str) -> String {
    let text = cleanup_space_punct_re().replace_all(text, "$1").into_owned();
    let text = cleanup_paren_re().replace_all(&text, "(").into_owned();
    let text = cleanup_comma_re().replace_all(&text, ",").into_owned();
    let text = spaces_re().replace_all(&text, " ").into_owned();
    text.trim().to_string()
}

/// Written Turkish in, the spoken form out. Case, punctuation and the apostrophes of proper
/// nouns stay, because the speech model uses them for prosody.
pub fn normalize(text: &str) -> String {
    let text = pass_preclean(text);
    let text = pass_names(&text);
    let text = pass_web(&text);
    let text = pass_abbreviations(&text);
    let text = pass_products(&text);
    let text = pass_iban(&text);
    let text = pass_phones(&text);
    let text = pass_plates(&text);
    let text = pass_dates(&text);
    let text = pass_times(&text);
    let text = pass_money(&text);
    let text = pass_percent(&text);
    let text = pass_degrees(&text);
    let text = pass_units(&text);
    let text = pass_powers(&text);
    let text = pass_alnum(&text);
    let text = pass_ranges(&text);
    let text = pass_fractions(&text);
    let text = pass_roman(&text);
    let text = pass_ordinals(&text);
    let text = pass_numbers(&text);
    let text = pass_leftover_digits(&text);
    let text = lower_caps_headlines(&text);
    let text = pass_acronyms(&text);
    let text = pass_letter_names(&text);
    let text = pass_symbols(&text);
    let text = pass_clitics(&text);
    cleanup(&text)
}

fn group<'a>(caps: &'a Captures<'a>, index: usize) -> &'a str {
    caps.get(index).map(|m| m.as_str()).unwrap_or("")
}

fn group_opt<'a>(caps: &'a Captures<'a>, index: usize) -> Option<&'a str> {
    caps.get(index).map(|m| m.as_str())
}

fn original(caps: &Captures) -> String {
    caps.get(0).map(|m| m.as_str().to_string()).unwrap_or_default()
}
