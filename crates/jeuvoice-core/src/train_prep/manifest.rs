//! The two manifests: `train.jsonl` and `dev.jsonl`, with the engine's rows and order.
//!
//! `manifest_rows` repeats a clip by its source weight, shuffles with `random.Random(0)` and
//! cuts the dev rows from the front. The rows are written the way `json.dumps` writes them,
//! separators `", "` and `": "`, UTF-8, one row per line.

use std::path::Path;

use super::{PrepError, folder_error, rng::Mt19937, write_error};

/// One clip of a `/prep/manifest` request. The app sends the cleaned clips back with the
/// text the user edited, so `excluded` and `source` come with them.
#[derive(Clone, Debug, PartialEq)]
pub struct ManifestClip {
    pub id: String,
    pub audio: String,
    pub text: String,
    /// The source name, when the caller has one. A weight of 2 repeats the clip.
    pub source: Option<String>,
    /// The plain reason when the clip is left out of the manifest.
    pub excluded: Option<String>,
}

/// One manifest line: the trainer reads `id`, `audio_path` and `text`.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub id: String,
    pub audio_path: String,
    pub text: String,
}

/// Expand, shuffle and split, as the engine's `manifest_rows` does.
pub fn manifest_rows(clips: &[ManifestClip], sources: &[(String, u32)], dev_ratio: f64) -> (Vec<Row>, Vec<Row>) {
    let weight_of = |name: &str| -> u32 {
        sources.iter().find(|(n, _)| n == name).map(|(_, w)| (*w).max(1)).unwrap_or(1)
    };
    let mut rows: Vec<Row> = Vec::new();
    for clip in clips {
        if clip.excluded.as_deref().is_some_and(|r| !r.is_empty()) {
            continue;
        }
        let times = clip.source.as_deref().map(weight_of).unwrap_or(1);
        for k in 0..times {
            rows.push(Row {
                id: if k == 0 { clip.id.clone() } else { format!("{}-x{}", clip.id, k + 1) },
                audio_path: clip.audio.clone(),
                text: clip.text.clone(),
            });
        }
    }
    Mt19937::new(0).shuffle(&mut rows);
    let dev_n = (round_half_even(dev_ratio * rows.len() as f64) as usize).min(rows.len());
    let dev = rows[..dev_n].to_vec();
    let train = rows[dev_n..].to_vec();
    (train, dev)
}

/// The row end of the engine's files: Python opens them in text mode, so the platform line
/// end comes out, and the engine on Windows writes CRLF.
const EOL: &str = if cfg!(windows) { "\r\n" } else { "\n" };

/// Write `<out_dir>/train.jsonl` and `<out_dir>/dev.jsonl`.
pub fn write_manifests(train: &[Row], dev: &[Row], out_dir: &Path) -> Result<(), PrepError> {
    std::fs::create_dir_all(out_dir).map_err(|e| folder_error(out_dir, e.to_string()))?;
    for (name, rows) in [("train", train), ("dev", dev)] {
        let mut text = String::new();
        for row in rows {
            text.push_str(&row_line(row));
            text.push_str(EOL);
        }
        let path = out_dir.join(format!("{name}.jsonl"));
        std::fs::write(&path, text).map_err(|e| write_error(&path, e.to_string()))?;
    }
    Ok(())
}

/// Write both manifests and answer `(train rows, dev rows)`, as `/prep/manifest` does.
pub fn prep_manifest(
    clips: &[ManifestClip],
    sources: &[(String, u32)],
    dev_ratio: f64,
    out_dir: &Path,
) -> Result<(usize, usize), PrepError> {
    let (train, dev) = manifest_rows(clips, sources, dev_ratio);
    write_manifests(&train, &dev, out_dir)?;
    Ok((train.len(), dev.len()))
}

/// Python's `round` for a positive value: ties go to the even side.
fn round_half_even(x: f64) -> f64 {
    let f = x.floor();
    let d = x - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// One line, exactly as `json.dumps(row, ensure_ascii=False)` writes it.
fn row_line(row: &Row) -> String {
    format!(
        "{{\"id\": {}, \"audio_path\": {}, \"text\": {}, \"language_id\": \"tr\"}}",
        json_string(&row.id),
        json_string(&row.audio_path),
        json_string(&row.text)
    )
}

/// A JSON string with Python's escapes: quotes, backslashes and the short control escapes.
fn json_string(s: &str) -> String {
    serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clip(id: &str, source: Option<&str>) -> ManifestClip {
        ManifestClip {
            id: id.into(),
            audio: format!("{id}.wav"),
            text: String::new(),
            source: source.map(Into::into),
            excluded: None,
        }
    }

    #[test]
    fn the_weight_repeats_a_clip_in_order() {
        let clips = vec![clip("a", Some("s")), clip("b", None)];
        let (train, dev) = manifest_rows(&clips, &[("s".into(), 3)], 0.0);
        assert!(dev.is_empty());
        let ids: Vec<&str> = train.iter().map(|r| r.id.as_str()).collect();
        assert!(ids.contains(&"a-x3"), "{ids:?}");
        assert_eq!(ids.len(), 4);
    }

    #[test]
    fn a_weight_of_zero_still_keeps_one_row() {
        let clips = vec![clip("a", Some("s"))];
        let (train, _) = manifest_rows(&clips, &[("s".into(), 0)], 0.0);
        assert_eq!(train.len(), 1);
        assert_eq!(train[0].id, "a");
    }

    #[test]
    fn a_dev_ratio_rounds_like_python() {
        let clips: Vec<ManifestClip> = (0..3).map(|i| clip(&format!("r{i}"), None)).collect();
        // 0.02 * 3 = 0.06 → 0 rows; 0.5 * 3 = 1.5 → 2 rows (round half even).
        assert_eq!(manifest_rows(&clips, &[], 0.02).1.len(), 0);
        assert_eq!(manifest_rows(&clips, &[], 0.5).1.len(), 2);
    }

    #[test]
    fn an_exclusion_is_not_a_row() {
        let mut gone = clip("b", None);
        gone.excluded = Some("The clip is clipped.".into());
        let (train, dev) = manifest_rows(&[clip("a", None), gone], &[], 0.0);
        assert_eq!(train.len() + dev.len(), 1);
        assert_eq!(train[0].id, "a");
    }

    #[test]
    fn a_row_is_pythons_json() {
        let row = Row { id: "a".into(), audio_path: "C:\\x\\a.wav".into(), text: "ışık \"ve\" gölge".into() };
        assert_eq!(
            row_line(&row),
            "{\"id\": \"a\", \"audio_path\": \"C:\\\\x\\\\a.wav\", \"text\": \"ışık \\\"ve\\\" gölge\", \"language_id\": \"tr\"}"
        );
    }

    #[test]
    fn a_newline_in_the_text_is_escaped() {
        let row = Row { id: "a".into(), audio_path: "a.wav".into(), text: "bir\niki\ttab".into() };
        assert_eq!(json_string(&row.text), "\"bir\\niki\\ttab\"");
    }
}
