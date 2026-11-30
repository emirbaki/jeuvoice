//! The style instruction normalizer: the port of the engine's `_resolve_instruct`
//! (`omnivoice.py:1492`).
//!
//! A voice design can name a gender, an age, a pitch, a style, an accent or a Chinese
//! dialect. The engine checks each item, fixes the case and the separators, translates the
//! items to the language of the target text and refuses a conflict. The style ids of the
//! prompt layout come from the normal string, so this port keeps the two engines equal.

/// The English and Chinese words of the four closed categories.
const PAIRS: &[(&str, &str)] = &[
    ("male", "男"),
    ("female", "女"),
    ("child", "儿童"),
    ("teenager", "少年"),
    ("young adult", "青年"),
    ("middle-aged", "中年"),
    ("elderly", "老年"),
    ("very low pitch", "极低音调"),
    ("low pitch", "低音调"),
    ("moderate pitch", "中音调"),
    ("high pitch", "高音调"),
    ("very high pitch", "极高音调"),
    ("whisper", "耳语"),
];

/// The English accents. They have no Chinese word.
const ACCENTS: &[&str] = &[
    "american accent",
    "british accent",
    "australian accent",
    "chinese accent",
    "canadian accent",
    "indian accent",
    "korean accent",
    "portuguese accent",
    "russian accent",
    "japanese accent",
];

/// The Chinese dialects. They have no English word.
const DIALECTS: &[&str] = &[
    "河南话",
    "陕西话",
    "四川话",
    "贵州话",
    "云南话",
    "桂林话",
    "济南话",
    "石家庄话",
    "甘肃话",
    "宁夏话",
    "青岛话",
    "东北话",
];

const GENDER: &[&str] = &["male", "female", "男", "女"];
const AGE: &[&str] = &["child", "teenager", "young adult", "middle-aged", "elderly", "儿童", "少年", "青年", "中年", "老年"];
const PITCH: &[&str] = &[
    "very low pitch",
    "low pitch",
    "moderate pitch",
    "high pitch",
    "very high pitch",
    "极低音调",
    "低音调",
    "中音调",
    "高音调",
    "极高音调",
];
const STYLE: &[&str] = &["whisper", "耳语"];

/// True for a character in the engine's Chinese range.
fn is_cjk(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// True when the instruction names a known item.
fn known(item: &str) -> bool {
    PAIRS.iter().any(|(en, zh)| *en == item || *zh == item) || ACCENTS.contains(&item) || DIALECTS.contains(&item)
}

/// The item in the language of the instruction: Chinese when `zh`, else English.
fn mapped(item: &str, zh: bool) -> String {
    for (en, cn) in PAIRS {
        if zh && *en == item {
            return (*cn).to_string();
        }
        if !zh && *cn == item {
            return (*en).to_string();
        }
    }
    item.to_string()
}

/// Validate and normalize a voice-design instruction, as the engine does.
///
/// `text` is the target text of the render. It chooses the language of the result when the
/// instruction itself does not: a Chinese text gives Chinese words, every other text English.
/// A Chinese dialect forces Chinese and an English accent forces English.
///
/// `Ok(None)` means "no instruction". An empty item, a misspelled item, a dialect beside an
/// accent, or two items of one category is a plain error.
pub fn resolve_instruct(instruct: Option<&str>, text: &str) -> Result<Option<String>, String> {
    let Some(raw) = instruct else { return Ok(None) };
    let instruct = raw.trim();
    if instruct.is_empty() {
        return Ok(None);
    }

    let mut normalised = Vec::new();
    for item in instruct.split(|c| c == ',' || c == '，').map(str::trim).filter(|s| !s.is_empty()) {
        let lower = item.to_lowercase();
        if !known(&lower) {
            return Err(format!("The instruction item '{item}' is not supported."));
        }
        normalised.push(lower);
    }

    let has_dialect = normalised.iter().any(|n| n.ends_with('话'));
    let has_accent = normalised.iter().any(|n| n.contains(" accent"));
    if has_dialect && has_accent {
        return Err("The instruction cannot mix a Chinese dialect with an English accent.".into());
    }
    let use_zh = if has_dialect {
        true
    } else if has_accent {
        false
    } else {
        text.chars().any(is_cjk)
    };

    let normalised: Vec<String> = normalised.into_iter().map(|n| mapped(&n, use_zh)).collect();
    for category in [GENDER, AGE, PITCH, STYLE, ACCENTS, DIALECTS] {
        let hits: Vec<&str> = normalised.iter().filter(|n| category.contains(&n.as_str())).map(String::as_str).collect();
        if hits.len() > 1 {
            let listed = hits.iter().map(|h| format!("'{h}'")).collect::<Vec<_>>().join(" and ");
            return Err(format!("The instruction has more than one item for the same category: {listed}."));
        }
    }

    let separator = if normalised.iter().any(|n| n.chars().any(is_cjk)) { "，" } else { ", " };
    Ok(Some(normalised.join(separator)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_instruction_is_none() {
        assert_eq!(resolve_instruct(None, "merhaba").unwrap(), None);
        assert_eq!(resolve_instruct(Some("   "), "merhaba").unwrap(), None);
    }

    #[test]
    fn the_case_and_the_separators_are_fixed() {
        assert_eq!(resolve_instruct(Some("MALE,  Young Adult"), "hello").unwrap().as_deref(), Some("male, young adult"));
        assert_eq!(resolve_instruct(Some("male，young adult"), "hello").unwrap().as_deref(), Some("male, young adult"));
    }

    #[test]
    fn the_text_chooses_the_language() {
        assert_eq!(resolve_instruct(Some("male, young adult"), "你好").unwrap().as_deref(), Some("男，青年"));
        assert_eq!(resolve_instruct(Some("男，青年"), "hello").unwrap().as_deref(), Some("male, young adult"));
    }

    #[test]
    fn a_dialect_or_an_accent_decides_the_language() {
        assert_eq!(resolve_instruct(Some("男，河南话"), "hello").unwrap().as_deref(), Some("男，河南话"));
        assert_eq!(
            resolve_instruct(Some("female, british accent"), "你好").unwrap().as_deref(),
            Some("female, british accent")
        );
    }

    #[test]
    fn a_bad_item_or_a_conflict_is_an_error() {
        assert!(resolve_instruct(Some("male, femal"), "hello").is_err());
        assert!(resolve_instruct(Some("male, female"), "hello").is_err());
        assert!(resolve_instruct(Some("男，河南话, american accent"), "hello").is_err());
    }
}
