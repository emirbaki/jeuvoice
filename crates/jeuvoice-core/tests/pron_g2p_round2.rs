//! The new spelling-aware converter against the 100 reviewed converter rows.

use jeuvoice_core::pronounce::converter_spoken;

const FIXTURE: &str = include_str!("data/g2p_round2.tsv");

#[test]
fn the_round_two_converter_matches_the_python_reference() {
    let mut bad = Vec::new();
    for line in FIXTURE.lines() {
        let Some((word, expected)) = line.split_once('\t') else { continue };
        match converter_spoken(word) {
            Some(got) if got == expected => {}
            other => bad.push(format!("{word}: expected {expected:?}, got {other:?}")),
        }
    }
    assert!(bad.is_empty(), "{} mismatches:\n{}", bad.len(), bad.join("\n"));
}
