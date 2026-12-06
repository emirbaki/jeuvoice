//! The base OmniVoice model download with a fake hub. No test uses the network.
//!
//! The fake serves ranges, ignores a range with a 200, and can send a short file. The one
//! real download is `#[ignore]`: it writes about 3.3 GB into a temporary folder.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use jeuvoice_core::model_download::{
    MODEL_FILES, MODEL_REPO, ModelError, ModelProgress, PINNED_REVISION, bytes_to_download, disk_message, disk_ok, ensure_model_with,
    is_complete, total_bytes,
};
use jeuvoice_core::train_prep::{FetchError, FileBody, Hub, RepoFile, Snapshot};

/// What the fake server does with a range request.
#[derive(Clone, Copy, PartialEq)]
enum Range {
    /// Answers 206 from the offset.
    Honour,
    /// Answers 200 with the whole file, as a server without range support does.
    Ignore,
    /// Sends fewer bytes than the snapshot announced.
    Short,
}

/// The four files, small enough for a test.
fn content(path: &str) -> Vec<u8> {
    format!("the bytes of {path}").into_bytes()
}

struct FakeHub {
    revision: &'static str,
    files: Vec<(&'static str, Vec<u8>)>,
    range: Range,
    fail: Option<FetchError>,
    /// The offset of each `open_file` call, per file.
    offsets: Mutex<Vec<(String, u64)>>,
    snapshots: Mutex<usize>,
}

impl FakeHub {
    fn new() -> Self {
        let files = ["config.json", "tokenizer.json", "model.safetensors", "audio_tokenizer/model.safetensors"]
            .iter()
            .map(|p| (*p, content(p)))
            .collect();
        Self { revision: "abc123", files, range: Range::Honour, fail: None, offsets: Mutex::new(Vec::new()), snapshots: Mutex::new(0) }
    }

    fn failing() -> Self {
        Self { fail: Some(FetchError::Download), ..Self::new() }
    }

    fn untouched(&self) -> bool {
        *self.snapshots.lock().unwrap() == 0 && self.offsets.lock().unwrap().is_empty()
    }

    fn offset_of(&self, file: &str) -> Option<u64> {
        self.offsets.lock().unwrap().iter().find(|(f, _)| f == file).map(|(_, o)| *o)
    }
}

impl Hub for FakeHub {
    fn files(&self, _repo: &str, _token: Option<&str>) -> Result<Vec<String>, FetchError> {
        Ok(self.files.iter().map(|(p, _)| p.to_string()).collect())
    }

    fn download(&self, _repo: &str, file: &str, _token: Option<&str>, dest: &Path) -> Result<(), FetchError> {
        std::fs::create_dir_all(dest.parent().expect("a parent")).ok();
        std::fs::write(dest, content(file)).map_err(|e| FetchError::Save(e.to_string()))
    }

    fn snapshot(&self, _repo: &str, _token: Option<&str>) -> Result<Snapshot, FetchError> {
        *self.snapshots.lock().unwrap() += 1;
        if let Some(e) = &self.fail {
            return Err(e.clone());
        }
        let files = self.files.iter().map(|(path, bytes)| RepoFile { path: path.to_string(), size: bytes.len() as u64 }).collect();
        Ok(Snapshot { revision: self.revision.to_string(), files })
    }

    fn open_file(&self, _repo: &str, _revision: &str, file: &str, _token: Option<&str>, offset: u64) -> Result<FileBody, FetchError> {
        self.offsets.lock().unwrap().push((file.to_string(), offset));
        if let Some(e) = &self.fail {
            return Err(e.clone());
        }
        let bytes = self.files.iter().find(|(p, _)| *p == file).map(|(_, b)| b.clone()).ok_or(FetchError::Download)?;
        let (start, restarted) = match self.range {
            Range::Honour if (offset as usize) < bytes.len() => (offset as usize, false),
            Range::Honour | Range::Ignore => (0, offset > 0),
            Range::Short => (offset as usize, false),
        };
        let mut served = bytes[start..].to_vec();
        if self.range == Range::Short {
            served.pop();
        }
        Ok(FileBody { reader: Box::new(Cursor::new(served)), restarted })
    }
}

fn cache(tmp: &Path) -> PathBuf {
    tmp.join("hub")
}

fn snapshot_dir(tmp: &Path, revision: &str) -> PathBuf {
    cache(tmp).join("models--k2-fsa--OmniVoice").join("snapshots").join(revision)
}

/// Every `.part` file under `root`.
fn parts(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else { return out };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(parts(&path));
        } else if path.extension().is_some_and(|e| e == "part") {
            out.push(path);
        }
    }
    out
}

fn write_complete(dir: &Path) {
    for (path, bytes) in FakeHub::new().files {
        let dest = dir.join(path);
        std::fs::create_dir_all(dest.parent().unwrap()).unwrap();
        std::fs::write(dest, bytes).unwrap();
    }
}

#[test]
fn the_file_list_is_the_four_files_the_loaders_open() {
    let paths: Vec<&str> = MODEL_FILES.iter().map(|f| f.path).collect();
    assert_eq!(
        paths,
        ["config.json", "tokenizer.json", "model.safetensors", "audio_tokenizer/model.safetensors"],
        "the loaders open these four files, and nothing else"
    );
    assert_eq!(MODEL_FILES[0].size, 2_238);
    assert_eq!(MODEL_FILES[1].size, 11_423_986);
    assert_eq!(MODEL_FILES[2].size, 2_450_344_112);
    assert_eq!(MODEL_FILES[3].size, 805_665_628);
    assert_eq!(total_bytes(), 3_267_435_964);
    assert_eq!(MODEL_REPO, "k2-fsa/OmniVoice");
}

#[test]
fn a_fresh_download_writes_the_snapshot_layout() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = FakeHub::new();
    let mut seen: Vec<ModelProgress> = Vec::new();
    let dir = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |p| seen.push(p)).expect("the download");
    assert_eq!(dir, snapshot_dir(tmp.path(), "abc123"));
    for (path, bytes) in &hub.files {
        assert_eq!(&std::fs::read(dir.join(path)).expect(path), bytes, "{path}");
    }
    assert!(is_complete(&dir));
    assert!(parts(&cache(tmp.path())).is_empty(), "no .part file is left");
    let last = seen.last().expect("progress");
    assert_eq!(last.fraction(), 1.0);
    assert_eq!(last.bytes_done, last.bytes_total);
    assert!(seen.iter().any(|p| p.file == "model.safetensors"), "the file name is reported");
    assert!(hub.offsets.lock().unwrap().iter().all(|(_, o)| *o == 0), "a fresh file starts at zero");
}

#[test]
fn a_half_file_resumes_from_its_length() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = snapshot_dir(tmp.path(), "abc123");
    std::fs::create_dir_all(&dir).unwrap();
    let full = content("model.safetensors");
    std::fs::write(dir.join("model.safetensors.part"), &full[..5]).unwrap();

    let hub = FakeHub::new();
    let out = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |_| {}).expect("the download");
    assert_eq!(std::fs::read(out.join("model.safetensors")).unwrap(), full);
    assert_eq!(hub.offset_of("model.safetensors"), Some(5), "the range starts at the half file");
    assert!(parts(&cache(tmp.path())).is_empty());
}

#[test]
fn a_200_on_a_range_restarts_the_file() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = snapshot_dir(tmp.path(), "abc123");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors.part"), b"wrong").unwrap();

    let hub = FakeHub { range: Range::Ignore, ..FakeHub::new() };
    let out = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |_| {}).expect("the download");
    assert_eq!(
        std::fs::read(out.join("model.safetensors")).unwrap(),
        content("model.safetensors"),
        "the whole file, not the old bytes plus the whole file"
    );
}

#[test]
fn a_wrong_final_size_is_an_error_and_leaves_no_file() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = FakeHub { range: Range::Short, ..FakeHub::new() };
    let err = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |_| {}).unwrap_err();
    match err {
        ModelError::Size { ref file, expected, got } => {
            assert_eq!(file, "config.json");
            assert_eq!(expected, content("config.json").len() as u64);
            assert_eq!(got, expected - 1);
        }
        other => panic!("expected a size error, got {other:?}"),
    }
    assert!(parts(&cache(tmp.path())).is_empty(), "the short file is removed");
    assert!(!snapshot_dir(tmp.path(), "abc123").join("config.json").exists());
}

#[test]
fn an_already_present_model_skips_the_hub() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = snapshot_dir(tmp.path(), "abc123");
    write_complete(&dir);

    let hub = FakeHub::new();
    let out = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |_| {}).expect("the model");
    assert_eq!(out, dir);
    assert!(hub.untouched(), "a complete snapshot needs no request");
}

#[test]
fn a_resume_counts_only_the_missing_bytes() {
    // F7: the disk check of a resumed download. Two files are done, one is half there, one
    // is missing: only the rest of the half file and the missing file need new space.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().join("snap");
    std::fs::create_dir_all(dir.join("audio_tokenizer")).unwrap();
    std::fs::write(dir.join("config.json"), vec![0u8; 10]).unwrap();
    std::fs::write(dir.join("tokenizer.json"), vec![0u8; 20]).unwrap();
    std::fs::write(dir.join("model.safetensors.part"), vec![0u8; 30]).unwrap();
    let files = [("config.json", 10), ("tokenizer.json", 20), ("model.safetensors", 100), ("audio_tokenizer/model.safetensors", 40)];
    assert_eq!(bytes_to_download(&dir, &files), 70 + 40);
    // A final file of another size counts in full: the download removes it and starts again.
    std::fs::write(dir.join("config.json"), vec![0u8; 9]).unwrap();
    assert_eq!(bytes_to_download(&dir, &files), 10 + 70 + 40);
    // A part file longer than the file counts in full too.
    std::fs::write(dir.join("model.safetensors.part"), vec![0u8; 101]).unwrap();
    assert_eq!(bytes_to_download(&dir, &files), 10 + 100 + 40);
    assert_eq!(bytes_to_download(&tmp.path().join("nothing"), &files), 170);
}

#[test]
fn a_pinned_snapshot_with_wrong_sizes_is_downloaded_again() {
    // F8: the pinned revision has known sizes. A snapshot of it with a short file (a crash, a
    // copy that stopped) is not trusted: the setup asks the hub instead of handing a broken
    // file to the loader.
    let tmp = tempfile::tempdir().unwrap();
    write_complete(&snapshot_dir(tmp.path(), PINNED_REVISION));
    let hub = FakeHub::new();
    let out = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |_| {}).expect("the download");
    assert!(!hub.untouched(), "a pinned snapshot with wrong sizes skipped the hub");
    assert_eq!(out, snapshot_dir(tmp.path(), "abc123"));
}

#[test]
fn the_env_override_wins_without_a_request() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("Çağrı modeli");
    write_complete(&model);

    let hub = FakeHub::new();
    let out = ensure_model_with(&hub, &cache(tmp.path()), Some(model.to_str().unwrap()), None, &mut |_| {}).expect("the model");
    assert_eq!(out, model);
    assert!(hub.untouched());
}

#[test]
fn an_incomplete_override_is_plain() {
    let tmp = tempfile::tempdir().unwrap();
    let model = tmp.path().join("yarim");
    std::fs::create_dir_all(&model).unwrap();
    std::fs::write(model.join("config.json"), b"{}").unwrap();

    let hub = FakeHub::new();
    let err = ensure_model_with(&hub, &cache(tmp.path()), Some(model.to_str().unwrap()), None, &mut |_| {}).unwrap_err();
    assert!(matches!(err, ModelError::Incomplete(_)), "{err:?}");
    assert!(err.to_string().contains("not complete"), "{err}");
    assert!(err.to_string().contains("Settings"), "the user can act: {err}");
}

#[test]
fn the_disk_check_keeps_10_percent_spare() {
    let need = 10_000;
    assert!(disk_ok(Some(11_000), need));
    assert!(!disk_ok(Some(10_999), need));
    assert!(disk_ok(None, need), "an unreadable probe never blocks setup");

    let m = disk_message(need, 1_000, Path::new("D:\\JeuVoice"));
    assert!(m.contains("free space"), "{m}");
    assert!(m.contains("Try again"), "{m}");
    assert!(!m.contains("os error"), "no OS code: {m}");
}

#[test]
fn a_refused_token_and_a_missing_repo_are_plain() {
    let tmp = tempfile::tempdir().unwrap();
    let token = FakeHub { fail: Some(FetchError::Token), ..FakeHub::new() };
    let err = ensure_model_with(&token, &cache(tmp.path()), None, Some("bad"), &mut |_| {}).unwrap_err();
    assert_eq!(err.to_string(), "Add your Hugging Face token in Settings.");

    let missing = FakeHub { fail: Some(FetchError::NotFound("k2-fsa/OmniVoice".into())), ..FakeHub::new() };
    let err = ensure_model_with(&missing, &cache(tmp.path()), None, None, &mut |_| {}).unwrap_err();
    assert!(err.to_string().contains("k2-fsa/OmniVoice"), "{err}");
}

#[test]
fn a_failed_first_request_leaves_no_part_file() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = FakeHub::failing();
    let err = ensure_model_with(&hub, &cache(tmp.path()), None, None, &mut |_| {}).unwrap_err();
    assert_eq!(err, ModelError::Network);
    assert!(parts(&cache(tmp.path())).is_empty(), "no partial file on a failed start");
}

/// The real HTTPS client against a loopback server: the revision, the sizes and the range.
#[test]
fn the_http_hub_reads_the_revision_and_sends_the_range() {
    use std::io::{Read, Write};

    use jeuvoice_core::model_download::MODEL_REPO;
    use jeuvoice_core::train_prep::{HttpHub, Hub, RepoFile};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    std::thread::spawn(move || {
        for i in 0..2 {
            let Ok((mut sock, _)) = listener.accept() else { return };
            let mut request = Vec::new();
            let mut chunk = [0u8; 2048];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                match sock.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => request.extend_from_slice(&chunk[..n]),
                }
            }
            let text = String::from_utf8_lossy(&request).into_owned();
            log.lock().unwrap().push(text.clone());
            let (status, body): (u16, String) = if i == 0 {
                (200, r#"{"sha":"abc123","siblings":[{"rfilename":"config.json","size":2238}]}"#.to_string())
            } else if text.to_ascii_lowercase().contains("range: bytes=4-") {
                (206, "tail".to_string())
            } else {
                (200, "whole".to_string())
            };
            let head = format!("HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = sock.write_all(head.as_bytes());
            let _ = sock.write_all(body.as_bytes());
        }
    });

    let hub = HttpHub { endpoint: format!("http://127.0.0.1:{port}") };
    let snapshot = hub.snapshot(MODEL_REPO, None).expect("the snapshot");
    assert_eq!(snapshot.revision, "abc123");
    assert_eq!(snapshot.files, vec![RepoFile { path: "config.json".into(), size: 2_238 }]);

    let mut body = hub.open_file(MODEL_REPO, &snapshot.revision, "config.json", None, 4).expect("the file");
    assert!(!body.restarted, "a 206 keeps the range");
    let mut text = String::new();
    body.reader.read_to_string(&mut text).expect("read");
    assert_eq!(text, "tail");

    let second = seen.lock().unwrap()[1].clone();
    assert!(second.contains("/k2-fsa/OmniVoice/resolve/abc123/config.json"), "{second}");
}

/// The real download, ignored: about 3.3 GB into a temporary folder.
///
/// `scripts\cargo.cmd test -p jeuvoice-core --release --test model_download -- --ignored --nocapture`
#[test]
#[ignore]
fn downloads_the_base_model_from_hugging_face() {
    use jeuvoice_core::model_download::ensure_model_with;
    use jeuvoice_core::train_prep::HttpHub;

    let tmp = tempfile::tempdir().unwrap();
    let mut tenth = usize::MAX;
    let dir = ensure_model_with(&HttpHub::default(), &tmp.path().join("hub"), None, None, &mut |p| {
        let now = (p.fraction() * 10.0) as usize;
        if now != tenth {
            tenth = now;
            println!("{:>3}% {}", now * 10, p.file);
        }
    })
    .expect("the real download");
    assert!(is_complete(&dir));
    for file in MODEL_FILES {
        let size = std::fs::metadata(dir.join(file.path)).expect(file.path).len();
        assert_eq!(size, file.size, "{}", file.path);
    }
}
