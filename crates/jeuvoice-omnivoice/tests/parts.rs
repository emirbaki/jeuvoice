//! `parts::plan_parts` against the engine's part list (Phase 5, work package P2).
//!
//! The vectors come from `tools/reference/parts_reference.py`, which runs the engine's own
//! `plan_parts`. Regenerate them when the engine's text rules change.

use std::path::Path;

use jeuvoice_omnivoice::parts::plan_parts;
use serde_json::Value;

fn text(v: &Value) -> String {
    v.as_str().expect("a string").to_string()
}

fn list(v: &Value) -> Vec<String> {
    v.as_array().expect("a list").iter().map(text).collect()
}

#[test]
fn the_part_list_matches_the_engine() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/parts_vectors.json");
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cases: Value = serde_json::from_slice(&bytes).expect("the vectors parse");

    let mut checked = 0;
    for case in cases.as_array().expect("a list of cases") {
        let name = text(&case["name"]);
        let respell: Vec<(String, String)> = case["respell"]
            .as_array()
            .expect("a respell list")
            .iter()
            .map(|pair| (text(&pair[0]), text(&pair[1])))
            .collect();
        let got = plan_parts(&text(&case["script"]), &list(&case["en"]), &list(&case["quote"]), &respell);
        let want = case["parts"].as_array().expect("a part list");
        assert_eq!(got.len(), want.len(), "{name}: part count");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(g.index, w["index"].as_u64().expect("an index") as usize, "{name}: part {i} index");
            assert_eq!(g.paragraph, w["paragraph"].as_u64().expect("a paragraph") as usize, "{name}: part {i} paragraph");
            assert_eq!(g.language, text(&w["language"]), "{name}: part {i} language");
            assert_eq!(g.text, text(&w["text"]), "{name}: part {i} text");
        }
        checked += 1;
    }
    assert_eq!(checked, 8, "the vector file holds eight cases");
}
