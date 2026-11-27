//! The number words and the Turkish suffix harmony of the speech normalizer.
//!
//! The cardinal words come from `jeuvoice_core::turkish`, which the script check also uses.
//! This module adds the readings that only the speech path needs: decimals, digit groups,
//! long identifiers, ordinals and the suffix harmony that follows a spoken number
//! ("5'te" -> "beşte", "4'üncü" -> "dördüncü").

use jeuvoice_core::turkish::number_to_words;

use super::tr_lower;

pub(crate) const VOWELS: &str = "aeıioöuüâîû";
const BACK_VOWELS: &str = "aıouâû";
const ROUNDED_VOWELS: &str = "oöuüû";
const VOICELESS: &str = "fstkçşhp";

/// Loanword stems whose suffixes take front harmony despite a back last vowel.
const FRONT_EXCEPTIONS: [&str; 9] = ["saat", "kontrol", "gol", "rol", "alkol", "petrol", "protokol", "hal", "kalp"];

const ONES: [&str; 10] = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz"];

fn last_vowel(word: &str) -> Option<char> {
    word.chars().rev().find(|c| VOWELS.contains(*c))
}

/// `(is_back, is_rounded)` of the stem's last vowel, with the loanword exceptions.
fn harmony_state(stem: &str) -> (bool, bool) {
    let last_word = stem.split_whitespace().last().unwrap_or(stem);
    if FRONT_EXCEPTIONS.contains(&last_word) || last_word.ends_with("saat") {
        let v = last_vowel(last_word).unwrap_or('e');
        return (false, ROUNDED_VOWELS.contains(v));
    }
    match last_vowel(stem) {
        None => (false, false),
        Some(v) => (BACK_VOWELS.contains(v), ROUNDED_VOWELS.contains(v)),
    }
}

fn vowel4(back: bool, rounded: bool) -> char {
    if back {
        if rounded { 'u' } else { 'ı' }
    } else if rounded {
        'ü'
    } else {
        'i'
    }
}

fn vowel2(back: bool) -> char {
    if back { 'a' } else { 'e' }
}

/// Re-agree a suffix with the spoken stem. The writer harmonizes with the reading, and often
/// gets it wrong ("15.00'de"); this rebuilds the vowels and the d/t, c/ç changes.
pub(crate) fn harmonize_suffix(stem: &str, suffix: &str) -> String {
    if suffix.is_empty() {
        return String::new();
    }
    let mut s: Vec<char> = tr_lower(suffix).chars().collect();
    let stem_l = tr_lower(stem);
    let stem_last = stem_l.chars().last();
    let stem_ends_vowel = stem_last.is_some_and(|c| VOWELS.contains(c));

    let starts_with = |s: &[char], set: &str| s.first().is_some_and(|c| set.contains(*c));
    if !stem_ends_vowel && s.len() >= 2 && starts_with(&s, "ysnm") {
        let c0 = s[0];
        let c1 = s[1];
        if c0 == 'y' && VOWELS.contains(c1) {
            s.remove(0);
        } else if c0 == 's' && "ıiuü".contains(c1) {
            s.remove(0);
        } else if c0 == 'n' && "ıiuü".contains(c1) && s.get(2) == Some(&'n') {
            s.remove(0);
        } else if (c0 == 'm' || c0 == 'n') && !VOWELS.contains(c1) && !(s[0] == 'n' && c1 == 'c')
            || (c0 == 'm' || c0 == 'n') && "ıiuü".contains(c1) && s.get(2) == Some(&'z')
        {
            s.insert(0, 'ı');
        }
    } else if !stem_ends_vowel && s.len() == 1 && (s[0] == 'm' || s[0] == 'n') {
        s.insert(0, 'ı');
    } else if stem_ends_vowel && s.first().is_some_and(|c| VOWELS.contains(*c)) {
        let genitive = "ıiuü".contains(s[0])
            && s.get(1) == Some(&'n')
            && !s.get(2).is_some_and(|c| VOWELS.contains(*c));
        if genitive {
            s.insert(0, 'n');
        } else {
            s.insert(0, 'y');
        }
    }

    // -ki after a locative never harmonizes and sets the harmony of what follows.
    let fixed_i: Vec<usize> = (2..s.len().saturating_sub(1))
        .filter(|&i| {
            s[i] == 'k' && "ıi".contains(s[i + 1]) && "dt".contains(s[i - 2]) && "ae".contains(s[i - 1])
        })
        .collect();

    let (mut back, mut rounded) = harmony_state(&stem_l);
    let mut prev = stem_last.unwrap_or(' ');
    let mut out = String::new();
    for (i, mut ch) in s.into_iter().enumerate() {
        if fixed_i.contains(&i) {
            ch = 'i';
            back = false;
            rounded = false;
        } else if ch == 'a' || ch == 'e' || ch == 'â' {
            ch = vowel2(back);
            back = BACK_VOWELS.contains(ch);
            rounded = false;
        } else if "ıiuü".contains(ch) {
            ch = vowel4(back, rounded);
            rounded = ROUNDED_VOWELS.contains(ch);
        } else if ch == 'o' || ch == 'ö' {
            back = ch == 'o';
            rounded = true;
        } else if (ch == 'd' || ch == 't') && i == 0 {
            ch = if VOICELESS.contains(prev) { 't' } else { 'd' };
        } else if (ch == 'c' || ch == 'ç') && i == 0 {
            ch = if VOICELESS.contains(prev) { 'ç' } else { 'c' };
        }
        out.push(ch);
        prev = ch;
    }
    out
}

/// Re-agree a separately written question particle or `dA` with the spoken stem.
pub(crate) fn harmonize_clitic(stem: &str, clitic: &str) -> String {
    let (mut back, mut rounded) = harmony_state(stem);
    let mut out = String::new();
    for ch in clitic.chars() {
        let ch = if ch == 'a' || ch == 'e' {
            let c = vowel2(back);
            back = BACK_VOWELS.contains(c);
            rounded = false;
            c
        } else if "ıiuü".contains(ch) {
            let c = vowel4(back, rounded);
            rounded = ROUNDED_VOWELS.contains(c);
            c
        } else {
            ch
        };
        out.push(ch);
    }
    out
}

/// Attach a re-agreed suffix to a spoken stem, with "dört" -> "dörd" before a vowel.
pub(crate) fn attach_suffix(stem: &str, suffix: &str) -> String {
    if suffix.is_empty() {
        return stem.to_string();
    }
    let suf = harmonize_suffix(stem, suffix);
    let mut stem = stem.to_string();
    if suf.chars().next().is_some_and(|c| VOWELS.contains(c)) && stem.ends_with("dört") {
        stem.truncate(stem.len() - "dört".len());
        stem.push_str("dörd");
    }
    stem + &suf
}

/// Read a digit string one digit at a time: "054" -> "sıfır beş dört".
pub(crate) fn digits_to_words(digits: &str) -> String {
    digits
        .chars()
        .filter(|c| c.is_ascii_digit())
        .map(|c| ONES[c as usize - '0' as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

/// Read the part after the decimal comma: "05" -> "sıfır beş", "25" -> "yirmi beş".
pub(crate) fn read_decimal_fraction(digits: &str) -> String {
    if digits.is_empty() {
        return String::new();
    }
    if digits.len() > 3 {
        return digits_to_words(digits);
    }
    let zeros = digits.chars().take_while(|c| *c == '0').count();
    let rest = &digits[zeros..];
    let mut parts = vec!["sıfır".to_string(); zeros];
    if !rest.is_empty() {
        parts.push(number_to_words(rest.parse().unwrap_or(0)));
    }
    parts.join(" ")
}

/// Read a digit group keeping the leading zeros: "05" -> "sıfır beş".
pub(crate) fn read_digit_group(group: &str) -> String {
    let zeros = group.chars().take_while(|c| *c == '0').count();
    let rest = &group[zeros..];
    let mut parts = vec!["sıfır".to_string(); zeros];
    if !rest.is_empty() {
        parts.push(number_to_words(rest.parse().unwrap_or(0)));
    }
    parts.join(" ")
}

/// Read an identifier-like digit string in speakable groups (3-3-2-2 style).
pub(crate) fn read_long_digits(digits: &str) -> String {
    let n = digits.len();
    if n <= 4 {
        return read_digit_group(digits);
    }
    let sizes: Vec<usize> = match n {
        5 => vec![3, 2],
        6 => vec![3, 3],
        7 => vec![3, 2, 2],
        8 => vec![3, 3, 2],
        9 => vec![3, 3, 3],
        10 => vec![3, 3, 2, 2],
        11 => vec![3, 3, 3, 2],
        _ => {
            let mut sizes = vec![3; n / 3];
            if n % 3 == 1 {
                // A lone digit at the end would be unreadable, so the last group folds into two.
                if let Some(last) = sizes.last_mut() {
                    *last = 2;
                }
                sizes.push(2);
            } else if n % 3 == 2 {
                sizes.push(2);
            }
            sizes
        }
    };
    let mut groups = Vec::new();
    let mut i = 0;
    for size in sizes {
        groups.push(read_digit_group(&digits[i..i + size]));
        i += size;
    }
    groups.join(", ")
}

/// True for "1.500", "1.234.567": groups of one to three digits joined by dots of three.
pub(crate) fn is_thousands(s: &str) -> bool {
    let groups: Vec<&str> = s.split('.').collect();
    if groups.len() < 2 {
        return false;
    }
    (1..=3).contains(&groups[0].len())
        && groups[0].chars().all(|c| c.is_ascii_digit())
        && groups[1..].iter().all(|g| g.len() == 3 && g.chars().all(|c| c.is_ascii_digit()))
}

fn int_of(s: &str) -> u64 {
    s.replace('.', "").parse().unwrap_or(0)
}

/// Read "1.500", "3,5", "1.250,75", "1.5" (dot decimal), "-5".
pub(crate) fn read_number(s: &str, dot_word: &str) -> String {
    let s = s.trim();
    let neg = s.starts_with('-') || s.starts_with('−');
    let s = if neg { &s[1..] } else { s };
    let out = if let Some((ip, fp)) = s.split_once(',') {
        let ipv = int_of(ip);
        if fp == "5" && ipv > 0 {
            format!("{} buçuk", number_to_words(ipv))
        } else {
            format!("{} virgül {}", number_to_words(ipv), read_decimal_fraction(fp))
        }
    } else if let Some((ip, fp)) = s.split_once('.') {
        if is_thousands(s) {
            number_to_words(int_of(s))
        } else if dot_word == "virgül" && fp == "5" && int_of(ip) > 0 {
            format!("{} buçuk", number_to_words(int_of(ip)))
        } else {
            format!(
                "{} {} {}",
                number_to_words(int_of(ip)),
                dot_word,
                read_decimal_fraction(&fp.replace('.', ""))
            )
        }
    } else if s.len() <= 21 {
        number_to_words(s.parse().unwrap_or(0))
    } else {
        digits_to_words(s)
    };
    if neg { format!("eksi {out}") } else { out }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jeuvoice_core::turkish::ordinal_to_words;

    #[test]
    fn a_suffix_follows_the_spoken_number() {
        assert_eq!(attach_suffix("beş", "te"), "beşte");
        assert_eq!(attach_suffix("dört", "e"), "dörde");
        assert_eq!(attach_suffix("on beş", "de"), "on beşte");
        assert_eq!(attach_suffix("altı", "a"), "altıya");
        assert_eq!(attach_suffix("bin iki yüz elli", "ye"), "bin iki yüz elliye");
        assert_eq!(attach_suffix("kırk", "ıncı"), "kırkıncı");
    }

    #[test]
    fn a_clitic_follows_the_spoken_number() {
        assert_eq!(harmonize_clitic("lira", "mi"), "mı");
        assert_eq!(harmonize_clitic("altı", "de"), "da");
        assert_eq!(harmonize_clitic("dokuz", "misiniz"), "musunuz");
    }

    #[test]
    fn the_ordinal_agrees_with_the_engine() {
        assert_eq!(ordinal_to_words(1), "birinci");
        assert_eq!(ordinal_to_words(4), "dördüncü");
        assert_eq!(ordinal_to_words(20), "yirminci");
        assert_eq!(ordinal_to_words(100), "yüzüncü");
        assert_eq!(ordinal_to_words(1000), "bininci");
    }

    #[test]
    fn decimals_and_groups_keep_their_zeros() {
        assert_eq!(read_number("3,5", "nokta"), "üç buçuk");
        assert_eq!(read_number("0,5", "nokta"), "sıfır virgül beş");
        assert_eq!(read_number("1.250,75", "nokta"), "bin iki yüz elli virgül yetmiş beş");
        assert_eq!(read_digit_group("054"), "sıfır elli dört", "a leading zero stays, the rest is a number");
        assert_eq!(read_number("1.5", "virgül"), "bir buçuk");
        assert_eq!(read_number("-5", "nokta"), "eksi beş");
    }
}
