//! `trnorm::normalize` against the engine's `trnorm.normalize` (Phase 5, work package P3).
//!
//! The vectors come from `tools/reference/trnorm_reference.py`, which runs the engine's own
//! normalizer. Regenerate them when the engine's rules change.
//!
//! One test per rule group, so a group can be ported and checked on its own. Every case of a
//! group must match the engine word for word.

use std::path::Path;

use jeuvoice_omnivoice::trnorm::normalize;
use serde_json::Value;

fn cases() -> Vec<(String, String, String)> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/trnorm_vectors.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let value: Value = serde_json::from_slice(&bytes).expect("the vectors parse");
    value
        .as_array()
        .expect("a list of cases")
        .iter()
        .map(|case| {
            let text = |key: &str| case[key].as_str().unwrap_or_else(|| panic!("a string: {key}")).to_string();
            (text("category"), text("input"), text("output"))
        })
        .collect()
}

fn check(category: &str) {
    let mut checked = 0;
    let mut failures = Vec::new();
    for (cat, input, want) in cases() {
        if cat != category {
            continue;
        }
        checked += 1;
        let got = normalize(&input);
        if got != want {
            failures.push(format!("{input:?}\n  engine: {want:?}\n  rust:   {got:?}"));
        }
    }
    assert!(checked > 0, "{category}: no cases in the vector file");
    assert!(
        failures.is_empty(),
        "{category}: {} of {checked} cases differ from the engine:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!("{category}: {checked} cases match the engine");
}

#[test]
fn cardinal() {
    check("cardinal");
}

#[test]
fn large() {
    check("large");
}

#[test]
fn ordinal() {
    check("ordinal");
}

#[test]
fn decimal() {
    check("decimal");
}

#[test]
fn percent() {
    check("percent");
}

#[test]
fn thousands() {
    check("thousands");
}

#[test]
fn date() {
    check("date");
}

#[test]
fn time() {
    check("time");
}

#[test]
fn money() {
    check("money");
}

#[test]
fn unit() {
    check("unit");
}

#[test]
fn abbreviation() {
    check("abbreviation");
}

#[test]
fn symbol() {
    check("symbol");
}

#[test]
fn range() {
    check("range");
}

#[test]
fn web() {
    check("web");
}

#[test]
fn iban() {
    check("iban");
}

#[test]
fn plate() {
    check("plate");
}

#[test]
fn phone() {
    check("phone");
}

#[test]
fn name() {
    check("name");
}

#[test]
fn clitic() {
    check("clitic");
}

#[test]
fn caps() {
    check("caps");
}

#[test]
fn control() {
    check("control");
}

/// The corpus holds the whole rule set: at least 300 cases.
#[test]
fn the_corpus_is_large_enough() {
    let count = cases().len();
    assert!(count >= 300, "the corpus holds {count} cases, 300 or more are expected");
    println!("the corpus holds {count} cases");
}
