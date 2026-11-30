//! The style instruction vectors from the engine's `_resolve_instruct`.
//!
//! `tools\reference\instruct_reference.py` writes the JSON with the engine's own normalizer.
//! The plain test runs with no GPU and no model.

use std::path::Path;

use jeuvoice_omnivoice::instruct::resolve_instruct;

#[test]
fn the_normalizer_matches_the_engine_vectors() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/instruct_vectors.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let data: serde_json::Value = serde_json::from_slice(&bytes).expect("the vectors parse");
    let cases = data["cases"].as_array().expect("the cases");

    let mut valid = 0;
    let mut rejected = 0;
    for (i, case) in cases.iter().enumerate() {
        let instruct = case["instruct"].as_str();
        let text = case["text"].as_str().expect("the target text");
        let got = resolve_instruct(instruct, text);
        if case["ok"].as_bool().expect("the ok flag") {
            let want = case["out"].as_str().map(str::to_string);
            assert_eq!(got, Ok(want), "case {i}: {instruct:?} with {text:?}");
            valid += 1;
        } else {
            assert!(got.is_err(), "case {i}: {instruct:?} must be an error");
            rejected += 1;
        }
    }
    assert_eq!(valid + rejected, cases.len());
    assert!(valid >= 20, "the vectors cover the valid items: {valid}");
    assert!(rejected >= 4, "the vectors cover the bad items: {rejected}");
}
