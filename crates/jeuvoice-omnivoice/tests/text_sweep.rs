//! The text sweep: every word of the word set through the text path the model gets.
//!
//! The test is a tool, not a check. It reads `JEUVOICE_SWEEP_WORDS` (one word per line), runs each
//! word alone and each word in the sentence "Bu <word> bugün." through `plan_parts_pron`, and
//! writes a row per changed word: the written form, the model text, the output of
//! `pronounce::apply`, the output of `trnorm::normalize`, the group of the rule that changed it,
//! and the sentence output when the sentence adds a change of its own.
//!
//!     scripts\cargo.cmd test -p jeuvoice-omnivoice --test text_sweep -- --ignored --nocapture
//!
//!     JEUVOICE_SWEEP_WORDS=... JEUVOICE_SWEEP_OUT=... JEUVOICE_SWEEP_THREADS=16

use std::io::{BufWriter, Write};
use std::path::PathBuf;

use jeuvoice_omnivoice::parts::plan_parts_pron;

/// The model text of one input, as the parts planner gives it.
fn model_text(text: &str) -> String {
    plan_parts_pron(text, &[], &[], &[], &[]).first().map(|part| part.text.clone()).unwrap_or_default()
}

/// The group of the rule that changed the word.
fn group_of(word: &str, applied: &str, normalized: &str) -> &'static str {
    if applied != word {
        if jeuvoice_core::pronounce::circumflex_form(word).is_some() { "circumflex" } else { "dictionary" }
    } else if normalized != applied {
        "normalize"
    } else {
        "case"
    }
}

/// One word: the model text alone and in the sentence, the stage outputs and the group.
fn one(word: &str) -> Option<String> {
    let model = model_text(word);
    let applied = jeuvoice_core::pronounce::apply(word, &[]);
    let normalized = jeuvoice_omnivoice::trnorm::normalize(&applied);
    let sentence = format!("Bu {word} bugün.");
    let sentence_model = model_text(&sentence);
    // The sentence adds a change of its own when its model text is not the word's own model text
    // in the same frame.
    let expected = format!("bu {model} bugün.");
    let sentence_out = if sentence_model == expected { String::new() } else { sentence_model };
    if model == word && sentence_out.is_empty() {
        return None;
    }
    let group = group_of(word, &applied, &normalized);
    Some(format!("{word}\t{model}\t{applied}\t{normalized}\t{group}\t{sentence_out}"))
}

#[test]
#[ignore = "a sweep tool: it reads a word list and writes a table, no assertion"]
fn sweep() {
    let words_path =
        std::env::var("JEUVOICE_SWEEP_WORDS").unwrap_or_else(|_| r"D:\MLProjelerim\tts_lab\outputs\text_sweep\words.txt".into());
    let out_path = PathBuf::from(
        std::env::var("JEUVOICE_SWEEP_OUT").unwrap_or_else(|_| r"D:\MLProjelerim\tts_lab\outputs\text_sweep\sweep.tsv".into()),
    );
    let threads: usize = std::env::var("JEUVOICE_SWEEP_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    let text = std::fs::read_to_string(&words_path).expect("the word list");
    let words: Vec<&str> = text.lines().filter(|line| !line.is_empty()).collect();
    let chunk = words.len().div_ceil(threads.max(1));
    eprintln!("{} words, {threads} threads", words.len());

    let started = std::time::Instant::now();
    let parts: Vec<(PathBuf, usize, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = words
            .chunks(chunk)
            .enumerate()
            .map(|(index, slice)| {
                let out_path = out_path.clone();
                scope.spawn(move || {
                    let path = out_path.with_extension(format!("part{index}"));
                    let mut out = BufWriter::new(std::fs::File::create(&path).expect("a part file"));
                    let mut changed = 0usize;
                    for word in slice {
                        if let Some(row) = one(word) {
                            writeln!(out, "{row}").unwrap();
                            changed += 1;
                        }
                    }
                    out.flush().unwrap();
                    (path, slice.len(), changed)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut out = BufWriter::new(std::fs::File::create(&out_path).expect("the output table"));
    writeln!(out, "word\tmodel\tapplied\tnormalized\tgroup\tsentence").unwrap();
    let mut read = 0usize;
    let mut changed = 0usize;
    for (path, count, hits) in &parts {
        read += count;
        changed += hits;
        let mut part = std::fs::read_to_string(path).expect("a part file");
        out.write_all(part.as_bytes()).unwrap();
        part.clear();
        std::fs::remove_file(path).unwrap();
    }
    out.flush().unwrap();
    eprintln!("{read} words read, {changed} changed, {:.1} s, {}", started.elapsed().as_secs_f64(), out_path.display());
}
