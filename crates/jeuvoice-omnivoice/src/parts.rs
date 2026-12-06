//! The engine's text pipeline: a script in, render parts out.
//!
//! This is `tools/reference/engine_ref/text.py` in Rust, with the same order: split the paragraphs,
//! split each paragraph into sentences and group them by language, run the Turkish normalizer,
//! clean each group, then apply the user's respell list. The engine runs `trnorm.normalize` before
//! the cleaning to read numbers, dates and abbreviations as words. `crate::trnorm` is that step.
//!
//! The sentence and paragraph rules are the engine's regular expressions, so the part list
//! matches.

use fancy_regex::Regex;
use std::sync::OnceLock;

/// One model input. `index` is 1-based, as in the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub index: usize,
    pub paragraph: usize,
    pub language: String,
    pub text: String,
}

fn paragraph_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\n\s*\n").expect("the paragraph expression"))
}

fn sentence_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?<=[.!?])\s+").expect("the sentence expression"))
}

fn apostrophe_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?<=\w)['’](?=\w)").expect("the apostrophe expression"))
}

/// `[(paragraph index, whole paragraph)]`: one model input per paragraph.
pub fn split_paragraphs(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let mut last = 0;
    let mut push = |piece: &str| {
        let joined: Vec<&str> = piece.split_whitespace().collect();
        let paragraph = joined.join(" ");
        if !paragraph.is_empty() {
            out.push((out.len(), paragraph));
        }
    };
    for found in paragraph_re().find_iter(text) {
        let Ok(found) = found else { continue };
        push(&text[last..found.start()]);
        last = found.end();
    }
    push(&text[last..]);
    out
}

/// `[(language, text)]`: sentences that hold an English term stay apart from the rest.
pub fn split_by_language(group: &str, en_terms: &[String]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut last = 0;
    let mut push = |sentence: &str| {
        let sentence = sentence.trim();
        if sentence.is_empty() {
            return;
        }
        let lower = sentence.to_lowercase();
        let lang = if en_terms.iter().any(|term| lower.contains(&term.to_lowercase())) { "en" } else { "tr" };
        match out.last_mut() {
            Some((last_lang, text)) if last_lang == lang => {
                text.push(' ');
                text.push_str(sentence);
            }
            _ => out.push((lang.to_string(), sentence.to_string())),
        }
    };
    for found in sentence_re().find_iter(group.trim()) {
        let Ok(found) = found else { continue };
        push(&group.trim()[last..found.start()]);
        last = found.end();
    }
    push(&group.trim()[last..]);
    out
}

/// The engine's `clean`: the Turkish normalizer first, then the Turkish-safe lowercasing, the
/// apostrophe rule for Turkish, and the quotes around an English term.
pub fn clean(text: &str, lang: &str, quote_terms: &[String]) -> String {
    // The engine runs `trnorm.normalize` here, before the lowercasing.
    let mut out = crate::trnorm::normalize(text);
    if lang == "tr" {
        // An English title keeps its apostrophe: "us'ta" must not become "usta".
        out = apostrophe_re().replace_all(&out, "").into_owned();
    }
    out = turkish_lower(&out);
    if lang == "en" {
        for term in quote_terms {
            out = out.replace(&term.to_lowercase(), &format!("\"{term}\""));
        }
    }
    out
}

/// `I` becomes `ı`, `İ` becomes `i`, everything else lowercases.
fn turkish_lower(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'I' => out.push('ı'),
            'İ' => out.push('i'),
            _ => out.extend(c.to_lowercase()),
        }
    }
    out
}

fn escape(pattern: &str) -> String {
    let mut out = String::with_capacity(pattern.len() * 2);
    for c in pattern.chars() {
        if c.is_alphanumeric() || c == '_' {
            out.push(c);
        } else {
            out.push('\\');
            out.push(c);
        }
    }
    out
}

/// Say `old` as `new` in the cleaned `text`. Only whole words change: "bir" never changes
/// inside "birlikte". Both sides get the same cleaning as the text.
pub fn apply_respell(text: &str, old: &str, new: &str, lang: &str) -> String {
    let key = clean(old, lang, &[]).trim_matches(|c: char| " .,;:!?\"'".contains(c)).to_string();
    if key.is_empty() {
        return text.to_string();
    }
    let value = clean(new, lang, &[]).trim().to_string();
    let pattern = format!(r"(?<!\w){}(?!\w)", escape(&key));
    let Ok(re) = Regex::new(&pattern) else { return text.to_string() };

    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for found in re.find_iter(text) {
        let Ok(found) = found else { continue };
        out.push_str(&text[last..found.start()]);
        out.push_str(&value);
        last = found.end();
    }
    out.push_str(&text[last..]);
    out
}

/// Split `script` into render parts, one model input per paragraph or per language group.
pub fn plan_parts(script: &str, en_terms: &[String], quote_terms: &[String], respell: &[(String, String)]) -> Vec<Part> {
    plan_parts_pron(script, en_terms, quote_terms, respell, &[])
}

/// As [`plan_parts`], and the project's pronunciation dictionary applies to the written
/// sentence before the clean. The user dictionary, the built-in table and the circumflex
/// restore then reach the engine through the same path as every other text rule.
///
/// The pronunciation layer does not touch a quote term or an English term. The engine reads
/// those words as they are written, so a dictionary row cannot break the quote.
pub fn plan_parts_pron(
    script: &str,
    en_terms: &[String],
    quote_terms: &[String],
    respell: &[(String, String)],
    pronounce: &[(String, String)],
) -> Vec<Part> {
    // A quote term is an English term too: alone in the quote list it must still make an
    // English part, or the quotes never reach the model.
    let mut en_terms = en_terms.to_vec();
    for term in quote_terms {
        if !en_terms.iter().any(|t| t.eq_ignore_ascii_case(term)) {
            en_terms.push(term.clone());
        }
    }
    let mut parts = Vec::new();
    for (paragraph, group) in split_paragraphs(script) {
        for (language, sentence) in split_by_language(&group, &en_terms) {
            let protect = term_spans(&sentence, &en_terms);
            let sentence = jeuvoice_core::pronounce::apply_protected(&sentence, pronounce, &protect);
            let mut text = clean(&sentence, &language, quote_terms);
            for (old, new) in respell {
                text = apply_respell(&text, old, new, &language);
            }
            parts.push(Part { index: parts.len() + 1, paragraph, language, text });
        }
    }
    parts
}

/// The byte ranges of `text` that hold one of `terms`, case-insensitive and on word edges.
fn term_spans(text: &str, terms: &[String]) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut spans = Vec::new();
    for term in terms {
        let needle: Vec<char> = term.chars().map(|c| c.to_lowercase().next().unwrap_or(c)).collect();
        if needle.is_empty() {
            continue;
        }
        let mut i = 0;
        while i + needle.len() <= chars.len() {
            let matched = needle
                .iter()
                .enumerate()
                .all(|(k, want)| chars[i + k].1.to_lowercase().eq(std::iter::once(*want)));
            if matched {
                let before_ok = i == 0 || !chars[i - 1].1.is_alphanumeric();
                let after_ok = chars.get(i + needle.len()).is_none_or(|(_, c)| !c.is_alphanumeric());
                if before_ok && after_ok {
                    let start = chars[i].0;
                    let end = chars.get(i + needle.len()).map_or(text.len(), |(at, _)| *at);
                    spans.push((start, end));
                    i += needle.len();
                    continue;
                }
            }
            i += 1;
        }
    }
    spans
}

/// The seed of one part, as the engine sets it: the base seed counts up per part only when
/// there is a voice prompt, so every part of a seed-only voice sounds the same.
pub fn seed_for(part_index: usize, base_seed: u64, has_prompt: bool) -> u64 {
    if has_prompt { base_seed + part_index as u64 } else { base_seed }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn en(terms: &[&str]) -> Vec<String> {
        terms.iter().map(|t| t.to_string()).collect()
    }

    #[test]
    fn paragraphs_keep_their_index_and_lose_the_extra_space() {
        let parts = split_paragraphs("Bir  iki.\n\n  Üç   dört.\n\n\n\nBeş.");
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], (0, "Bir iki.".to_string()));
        assert_eq!(parts[1], (1, "Üç dört.".to_string()));
        assert_eq!(parts[2], (2, "Beş.".to_string()));
        assert!(split_paragraphs("   \n\n   ").is_empty());
    }

    #[test]
    fn english_sentences_stay_apart() {
        let groups = split_by_language("Oyunun adı The Last of Us. Çok güzeldi. Biz de gittik.", &en(&["The Last of Us"]));
        assert_eq!(groups.len(), 2, "the two Turkish sentences join");
        assert_eq!(groups[0], ("en".to_string(), "Oyunun adı The Last of Us.".to_string()));
        assert_eq!(groups[1], ("tr".to_string(), "Çok güzeldi. Biz de gittik.".to_string()));
    }

    #[test]
    fn neighbours_of_one_language_join() {
        let groups = split_by_language("Bir. İki. Üç.", &en(&[]));
        assert_eq!(groups, vec![("tr".to_string(), "Bir. İki. Üç.".to_string())]);
    }

    #[test]
    fn the_apostrophe_goes_for_turkish_and_stays_for_english() {
        assert_eq!(clean("Invincible'da", "tr", &[]), "ınvincibleda", "the capital I becomes a dotless ı, as in the engine");
        assert_eq!(clean("Us'ta", "en", &[]), "us'ta");
        assert_eq!(clean("IŞIK İÇİN", "tr", &[]), "ışık için");
    }

    #[test]
    fn an_english_term_gets_quotes() {
        let text = clean("the last of us oyunu", "en", &en(&["The Last of Us"]));
        assert_eq!(text, "\"The Last of Us\" oyunu");
    }

    #[test]
    fn a_respell_changes_a_whole_word_only() {
        // The text arrives cleaned, as `plan_parts` hands it over.
        let text = clean("Invincible çok iyi", "tr", &[]);
        assert_eq!(text, "ınvincible çok iyi");
        assert_eq!(apply_respell(&text, "Invincible", "İnvinsibl", "tr"), "invinsibl çok iyi");
        let inside = clean("Invinciblela", "tr", &[]);
        assert_eq!(apply_respell(&inside, "Invincible", "İnvinsibl", "tr"), "ınvinciblela", "a piece of a longer word stays");
    }

    #[test]
    fn a_respell_survives_a_regex_character() {
        // The text arrives cleaned, as `plan_parts` hands it over.
        let text = clean("3+3 kaç eder", "tr", &[]);
        assert_eq!(apply_respell(&text, "3+3", "altı", "tr"), "altı kaç eder");
    }

    #[test]
    fn a_script_with_two_paragraphs_gives_two_or_more_parts() {
        let parts = plan_parts("Birinci paragraf.\n\nİkinci paragraf. İki cümle.", &en(&[]), &en(&[]), &[]);
        let pairs: Vec<(usize, usize)> = parts.iter().map(|p| (p.index, p.paragraph)).collect();
        assert_eq!(pairs, [(1usize, 0usize), (2, 1)]);
    }

    #[test]
    fn the_pronunciation_dictionary_reaches_the_cleaned_text() {
        let pronounce = vec![("Beethoven".to_string(), "Betovın".to_string())];
        let parts = plan_parts_pron("Beethoven'ın hikayesi", &[], &[], &[], &pronounce);
        // The pronunciation layer gives Betovın'ın hikâyesi, then the engine's clean
        // lowercases and drops the Turkish apostrophe.
        assert_eq!(parts[0].text, "betovının hikâyesi");
    }

    #[test]
    fn a_quote_term_is_not_rewritten_by_the_pronunciation_layer() {
        // The `mixed` case of tests/parts.rs. The open list holds `Last of Us`; without the
        // protection the phrase becomes `last of as` and the quote rule finds nothing.
        let terms = en(&["The Last of Us"]);
        let parts = plan_parts(
            "Joel sabah tünele giriyor. The Last of Us'ta bu sahne herkesin aklında kaldı.",
            &terms,
            &terms,
            &[],
        );
        assert_eq!(parts[1].text, "\"The Last of Us\"'ta bu sahne herkesin aklında kaldı.");

        // A user dictionary row is protected inside the term too. Outside it, it applies.
        let terms = en(&["The Last of Us"]);
        let pronounce = vec![("Us".to_string(), "as".to_string())];
        let parts = plan_parts_pron("The Last of Us'ta Us harika.", &terms, &terms, &[], &pronounce);
        assert_eq!(parts[0].text, "\"The Last of Us\"'ta as harika.");
        let parts = plan_parts_pron("The Last of Us'ta Us harika.", &[], &[], &[], &pronounce);
        assert_eq!(parts[0].text, "the last of asta as harika.");
    }

    #[test]
    fn a_quote_term_alone_makes_an_english_part() {
        // The user puts the title only in the quote list. Project dictionary rows for the
        // same words must not break it.
        let pronounce = vec![("The".to_string(), "Dı".to_string()), ("Last of Us'ta".to_string(), "last of asta".to_string())];
        let parts = plan_parts_pron(
            "Joel sabah tünele giriyor. The Last of Us'ta bu sahne herkesin aklında kaldı.",
            &[],
            &en(&["The Last of Us"]),
            &[],
            &pronounce,
        );
        assert_eq!(parts.len(), 2);
        assert_eq!((parts[1].language.as_str(), parts[1].text.as_str()), ("en", "\"The Last of Us\"'ta bu sahne herkesin aklında kaldı."));
    }

    #[test]
    fn a_seed_counts_up_only_with_a_voice_prompt() {
        assert_eq!(seed_for(1, 4, true), 5);
        assert_eq!(seed_for(3, 4, true), 7);
        assert_eq!(seed_for(3, 4, false), 4);
    }

    /// The engine's normalizer runs before the cleaning, so digits become words. Phase 5, P3.
    #[test]
    fn digits_become_words() {
        let parts = plan_parts("Bugün 2024 yılındayız.", &en(&[]), &en(&[]), &[]);
        assert_eq!(parts[0].text, "bugün iki bin yirmi dört yılındayız.");
        let parts = plan_parts("Saat 14.30'da %15 indirim var.", &en(&[]), &en(&[]), &[]);
        assert_eq!(parts[0].text, "saat on dört otuzda yüzde on beş indirim var.");
    }
}
