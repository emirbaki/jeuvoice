//! The Hugging Face dataset reader on a fake dataset viewer.
//!
//! The fake answers the same JSON shapes as `https://datasets-server.huggingface.co`:
//! `/splits` lists the configs and splits, `/rows` gives one page of rows, and every audio
//! cell is a list of `{"src", "type"}` assets.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use jeuvoice_core::train_prep::{HfQuery, Viewer, ViewerError, read_rows};

/// A WAV file of `n` samples at `rate`, as bytes.
fn wav_bytes(n: usize, rate: u32, value: i16) -> Vec<u8> {
    let mut out = std::io::Cursor::new(Vec::new());
    let spec = hound::WavSpec { channels: 1, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::new(&mut out, spec).unwrap();
    for _ in 0..n {
        w.write_sample(value).unwrap();
    }
    w.finalize().unwrap();
    out.into_inner()
}

#[derive(Default)]
struct FakeViewer {
    /// The answer for each API path: the status and the body.
    api: HashMap<String, (u16, String)>,
    assets: HashMap<String, Vec<u8>>,
    /// The API paths in the order of the calls, with the token that came with them.
    calls: Mutex<Vec<(String, Option<String>)>>,
}

impl Viewer for FakeViewer {
    fn api(&self, path: &str, token: Option<&str>) -> Result<(u16, Vec<u8>), ViewerError> {
        self.calls.lock().unwrap().push((path.to_string(), token.map(str::to_string)));
        let (status, body) = self.api.get(path).cloned().unwrap_or((404, r#"{"error":"not found"}"#.into()));
        Ok((status, body.into_bytes()))
    }

    fn asset(&self, url: &str) -> Result<Vec<u8>, ViewerError> {
        self.assets.get(url).cloned().ok_or(ViewerError::Download)
    }
}

const SPLITS: &str = r#"{"splits":[
    {"dataset":"user/turkish","config":"default","split":"train"},
    {"dataset":"user/turkish","config":"default","split":"test"},
    {"dataset":"user/turkish","config":"extra","split":"train"}]}"#;

/// One `/rows` page with `n` rows from `first`, out of `total`.
fn page(first: usize, n: usize, total: usize) -> String {
    let rows: Vec<String> = (first..first + n)
        .map(|i| {
            format!(
                r#"{{"row_idx":{i},"row":{{"audio":[{{"src":"https://assets/{i}.wav?sig=x","type":"audio/wav"}}],"sentence":"cümle {i}"}},"truncated_cells":[]}}"#
            )
        })
        .collect();
    format!(r#"{{"rows":[{}],"num_rows_total":{total},"num_rows_per_page":100,"partial":false}}"#, rows.join(","))
}

fn viewer(total: usize) -> FakeViewer {
    let mut v = FakeViewer::default();
    v.api.insert("/splits?dataset=user/turkish".into(), (200, SPLITS.into()));
    let mut offset = 0;
    while offset < total {
        let n = (total - offset).min(100);
        // The reader asks for a full page. The last page is shorter.
        v.api.insert(
            format!("/rows?dataset=user/turkish&config=default&split=train&offset={offset}&length=100"),
            (200, page(offset, n, total)),
        );
        offset += n;
    }
    for i in 0..total {
        v.assets.insert(format!("https://assets/{i}.wav?sig=x"), wav_bytes(800 + i, 16_000, 1000));
    }
    v
}

fn query() -> HfQuery {
    HfQuery {
        repo: "user/turkish".into(),
        config: None,
        split: "train".into(),
        audio_col: "audio".into(),
        text_col: Some("sentence".into()),
        limit: None,
        token: None,
    }
}

fn read(v: &dyn Viewer, q: &HfQuery, dir: &Path) -> Result<Vec<jeuvoice_core::train_prep::HfRow>, ViewerError> {
    read_rows(v, q, dir, &mut |_| {}, &|| false)
}

#[test]
fn the_rows_come_with_their_audio_and_text() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(3);
    let rows = read(&v, &query(), dir.path()).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].rate, 16_000);
    assert_eq!(rows[0].samples.len(), 800);
    assert_eq!(rows[2].samples.len(), 802);
    assert!((rows[0].samples[0] - 1000.0 / 32768.0).abs() < 1e-4, "{}", rows[0].samples[0]);
    assert_eq!(rows[1].text, "cümle 1");
}

#[test]
fn the_reader_pages_through_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(230);
    let rows = read(&v, &query(), dir.path()).unwrap();
    assert_eq!(rows.len(), 230);
    assert_eq!(rows[229].text, "cümle 229");
    let calls: Vec<String> = v.calls.lock().unwrap().iter().map(|c| c.0.clone()).collect();
    assert_eq!(calls.len(), 4, "the splits and three pages: {calls:?}");
}

#[test]
fn the_limit_stops_the_reader_early() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = viewer(230);
    v.api.insert(
        "/rows?dataset=user/turkish&config=default&split=train&offset=0&length=5".into(),
        (200, page(0, 5, 230)),
    );
    let q = HfQuery { limit: Some(5), ..query() };
    let mut seen = Vec::new();
    let rows = read_rows(&v, &q, dir.path(), &mut |n| seen.push(n), &|| false).unwrap();
    assert_eq!(rows.len(), 5);
    assert_eq!(seen, vec![1, 2, 3, 4, 5], "one progress call per clip");
}

#[test]
fn a_given_config_picks_its_own_split() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = viewer(0);
    v.api.insert(
        "/rows?dataset=user/turkish&config=extra&split=train&offset=0&length=100".into(),
        (200, page(0, 1, 1)),
    );
    v.assets.insert("https://assets/0.wav?sig=x".into(), wav_bytes(10, 24_000, 0));
    let q = HfQuery { config: Some("extra".into()), ..query() };
    let rows = read(&v, &q, dir.path()).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].rate, 24_000);
}

#[test]
fn a_missing_text_column_gives_empty_text() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(2);
    let q = HfQuery { text_col: None, ..query() };
    let rows = read(&v, &q, dir.path()).unwrap();
    assert_eq!(rows[0].text, "", "Whisper makes the text later");
}

#[test]
fn the_token_goes_with_every_api_call() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(1);
    let q = HfQuery { token: Some("hf_secret".into()), ..query() };
    read(&v, &q, dir.path()).unwrap();
    for (path, token) in v.calls.lock().unwrap().iter() {
        assert_eq!(token.as_deref(), Some("hf_secret"), "{path}");
    }
}

#[test]
fn a_wrong_split_name_is_a_plain_error() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(1);
    let q = HfQuery { split: "validation".into(), ..query() };
    let e = read(&v, &q, dir.path()).unwrap_err();
    assert_eq!(e, ViewerError::NoSplit("validation".into()));
    assert!(e.to_string().contains("validation"), "{e}");
}

#[test]
fn a_wrong_audio_column_is_a_plain_error() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(1);
    let q = HfQuery { audio_col: "speech".into(), ..query() };
    let e = read(&v, &q, dir.path()).unwrap_err();
    assert_eq!(e, ViewerError::NoColumn("speech".into()));
}

#[test]
fn the_status_codes_become_plain_errors() {
    let dir = tempfile::tempdir().unwrap();
    for (status, want) in [
        (401, ViewerError::Token),
        (403, ViewerError::Token),
        (404, ViewerError::NotFound("user/turkish".into())),
        (501, ViewerError::NoViewer("user/turkish".into())),
        (422, ViewerError::NoViewer("user/turkish".into())),
    ] {
        let mut v = FakeViewer::default();
        v.api.insert("/splits?dataset=user/turkish".into(), (status, r#"{"error":"x"}"#.into()));
        assert_eq!(read(&v, &query(), dir.path()).unwrap_err(), want, "status {status}");
    }
    assert!(ViewerError::Token.to_string().contains("Hugging Face token"));
}

#[test]
fn a_cancel_stops_between_clips() {
    let dir = tempfile::tempdir().unwrap();
    let v = viewer(10);
    let count = std::cell::Cell::new(0);
    let rows = read_rows(&v, &query(), dir.path(), &mut |n| count.set(n), &|| count.get() >= 3).unwrap();
    assert_eq!(rows.len(), 3, "the reader keeps the clips it read before the cancel");
}

#[test]
fn an_object_audio_cell_also_works() {
    // Some viewer answers give the audio cell as one object, not a list.
    let dir = tempfile::tempdir().unwrap();
    let mut v = viewer(0);
    v.api.insert(
        "/rows?dataset=user/turkish&config=default&split=train&offset=0&length=100".into(),
        (200, r#"{"rows":[{"row_idx":0,"row":{"audio":{"src":"https://assets/a.flac","type":"audio/wav"},"sentence":"bir"}}],"num_rows_total":1}"#.into()),
    );
    v.assets.insert("https://assets/a.flac".into(), wav_bytes(20, 16_000, 0));
    let rows = read(&v, &query(), dir.path()).unwrap();
    assert_eq!(rows[0].samples.len(), 20);
}

#[test]
fn names_with_spaces_are_encoded_in_the_query() {
    let dir = tempfile::tempdir().unwrap();
    let mut v = FakeViewer::default();
    v.api.insert(
        "/splits?dataset=user/my%20set".into(),
        (200, r#"{"splits":[{"config":"a b","split":"train"}]}"#.into()),
    );
    v.api.insert("/rows?dataset=user/my%20set&config=a%20b&split=train&offset=0&length=100".into(), (200, r#"{"rows":[],"num_rows_total":0}"#.into()));
    let q = HfQuery { repo: "user/my set".into(), ..query() };
    assert_eq!(read(&v, &q, dir.path()).unwrap(), Vec::new());
}

/// The real viewer on a small public dataset. Needs the network.
/// `scripts\cargo.cmd test -p jeuvoice-core --test hf_viewer -- --ignored --nocapture`
#[test]
#[ignore = "needs the network"]
fn the_real_viewer_reads_a_public_dataset() {
    let dir = tempfile::tempdir().unwrap();
    let q = HfQuery {
        repo: "hf-internal-testing/librispeech_asr_dummy".into(),
        config: None,
        split: "validation".into(),
        audio_col: "audio".into(),
        text_col: Some("text".into()),
        limit: Some(3),
        token: None,
    };
    let rows = read(&jeuvoice_core::train_prep::HttpViewer::default(), &q, dir.path()).unwrap();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0].rate, 16_000);
    assert!(rows[0].samples.len() > 16_000, "more than one second");
    assert!(rows[0].text.starts_with("MISTER QUILTER"), "{}", rows[0].text);
    eprintln!("{} rows, the first is {:.2} s", rows.len(), rows[0].samples.len() as f64 / 16_000.0);
}
