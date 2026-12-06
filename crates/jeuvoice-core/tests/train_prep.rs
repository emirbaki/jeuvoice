//! The engine's training data preparation, and the comparison with the engine's own output.
//!
//! The plain tests make their own clips, so they run on a machine without the reference
//! files. The `reference_*` tests need `target/reference/omnivoice/train`, which
//! `tools/reference/train_prep_reference.py` writes, so they are `#[ignore]`d.

use std::path::{Path, PathBuf};

use jeuvoice_core::train_prep::{
    ClipSpec, HfRow, ManifestClip, clean_clip, fetch_adapter_with, limit_bursts, load_mono,
    manifest_rows, prep_hf, prep_manifest, write_manifests,
};

const RATE: u32 = 24_000;

fn write_wav(path: &Path, samples: &[f32], rate: u32, channels: u16) {
    let spec = hound::WavSpec { channels, sample_rate: rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).expect("wav");
    for &v in samples {
        w.write_sample((v * 32768.0).clamp(-32768.0, 32767.0) as i16).expect("sample");
    }
    w.finalize().expect("finalize");
}

fn read_wav(path: &Path) -> (Vec<i16>, hound::WavSpec) {
    let mut r = hound::WavReader::open(path).expect("open wav");
    let spec = r.spec();
    let samples = r.samples::<i16>().map(|s| s.expect("sample")).collect();
    (samples, spec)
}

fn tone(seconds: f32, hz: f32, amp: f32) -> Vec<f32> {
    tone_at(seconds, hz, amp, RATE)
}

fn tone_at(seconds: f32, hz: f32, amp: f32, rate: u32) -> Vec<f32> {
    let n = (seconds * rate as f32) as usize;
    (0..n).map(|i| amp * (2.0 * std::f32::consts::PI * hz * i as f32 / rate as f32).sin()).collect()
}

fn reference_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/reference/omnivoice/train")
}

fn read_f32(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn clip(id: &str, source: Option<&str>) -> ManifestClip {
    ManifestClip {
        id: id.into(),
        audio: format!("{id}.wav"),
        text: format!("metin {id}"),
        source: source.map(Into::into),
        excluded: None,
    }
}

#[test]
fn clipped_clips_are_left_out() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("kirpik.wav");
    let square: Vec<f32> = (0..(1.5 * RATE as f32) as usize).map(|i| if i % 2 == 0 { 0.995 } else { -0.995 }).collect();
    write_wav(&src, &square, RATE, 1);

    let r = clean_clip("kirpik", &src, &tmp.path().join("out")).expect("clean");
    assert_eq!(r.excluded.as_deref(), Some("The clip is clipped."));
    assert_eq!(r.audio, "");
    assert_eq!(r.duration_s, 0.0);
    assert_eq!(r.band_khz, 0.0);
    assert!(!tmp.path().join("out/kirpik.wav").exists(), "no WAV for a clip that is left out");
}

#[test]
fn unreadable_clips_are_left_out() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("bozuk.wav");
    std::fs::write(&src, "this is not audio\n").unwrap();

    let r = clean_clip("bozuk", &src, &tmp.path().join("out")).expect("clean");
    assert_eq!(r.excluded.as_deref(), Some("The clip could not be read."));
    assert_eq!(r.audio, "");
}

#[test]
fn a_clean_clip_is_24k_mono_pcm16_at_the_engine_level() {
    let tmp = tempfile::tempdir().unwrap();
    // A stereo clip at 48 kHz: the mean of the channels, then the resample.
    let left = tone_at(1.0, 220.0, 0.3, 48_000);
    let right = tone_at(1.0, 220.0, 0.1, 48_000);
    let stereo: Vec<f32> = (0..left.len()).flat_map(|i| [left[i], right[i]]).collect();
    let src = tmp.path().join("konusma.wav");
    write_wav(&src, &stereo, 48_000, 2);

    let out_dir = tmp.path().join("out");
    let r = clean_clip("konusma", &src, &out_dir).expect("clean");
    assert_eq!(r.excluded, None);
    assert_eq!(r.duration_s, 1.0);
    // A pure tone of 220 Hz puts 99 % of its magnitude at 0.22 kHz.
    assert!((0.15..0.35).contains(&r.band_khz), "a tone reports its band, {} kHz", r.band_khz);

    let dest = out_dir.join("konusma.wav");
    assert_eq!(r.audio, dest.display().to_string());
    let (samples, spec) = read_wav(&dest);
    assert_eq!(spec.channels, 1);
    assert_eq!(spec.sample_rate, RATE);
    assert_eq!(spec.bits_per_sample, 16);
    assert!((samples.len() as i64 - RATE as i64).abs() <= 2, "{} samples", samples.len());
    let peak = samples.iter().map(|s| s.unsigned_abs()).max().unwrap();
    assert!((23_000..=23_700).contains(&peak), "peak {peak} sits near 0.72");
}

#[test]
fn a_silent_clip_stays_and_reports_a_zero_band() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("sessiz.wav");
    write_wav(&src, &vec![0.0; 2 * RATE as usize], RATE, 1);

    let r = clean_clip("sessiz", &src, &tmp.path().join("out")).expect("clean");
    assert_eq!(r.excluded, None);
    assert_eq!(r.duration_s, 2.0);
    assert_eq!(r.band_khz, 0.0);
    let (samples, _) = read_wav(&tmp.path().join("out/sessiz.wav"));
    assert!(samples.iter().all(|&s| s == 0));
}

#[test]
fn a_clip_under_one_fft_frame_has_no_band() {
    let tmp = tempfile::tempdir().unwrap();
    // 0.05 s is 1200 samples, under the engine's 2048-sample frame.
    let src = tmp.path().join("kisa.wav");
    write_wav(&src, &tone(0.05, 240.0, 0.2), RATE, 1);

    let r = clean_clip("kisa", &src, &tmp.path().join("out")).expect("clean");
    assert_eq!(r.excluded, None);
    assert_eq!(r.duration_s, 0.05);
    assert_eq!(r.band_khz, 0.0);
}

#[test]
fn the_high_pass_removes_a_constant_offset() {
    let constant = vec![0.3f32; RATE as usize];
    let out = limit_bursts(&constant, RATE);
    let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak < 0.01, "a constant has no sound left, peak {peak}");
}

#[test]
fn the_limiter_scales_a_tone_to_the_engine_peak() {
    let out = limit_bursts(&tone(1.0, 220.0, 0.3), RATE);
    let peak = out.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!((peak - 0.72).abs() < 1e-3, "peak {peak}");
    // The onset ceiling is lower, so the first samples sit below the later ones.
    let first = out[..1200].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let later = out[12_000..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(first <= later, "onset {first} against later {later}");
}

#[test]
fn a_loud_burst_comes_down() {
    let mut y = tone(2.0, 220.0, 0.1);
    for v in y.iter_mut().skip(24_000).take(480) {
        *v = 0.9;
    }
    let out = limit_bursts(&y, RATE);
    let burst = out[24_000..24_480].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let rest = out[36_000..].iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // The input has a burst 9 times the tone. The limiter brings that ratio down to about 3.
    let ratio = burst / rest.max(1e-9);
    assert!(ratio < 5.0, "burst {burst} against rest {rest}, ratio {ratio}");
    assert!((burst - 0.72).abs() < 1e-3, "the peak is still the engine peak, {burst}");
}

#[test]
fn manifest_rows_repeat_by_weight_and_shuffle_with_seed_zero() {
    let clips = vec![clip("c1", Some("a")), clip("c2", Some("b")), clip("c3", None)];
    let sources = vec![("a".to_string(), 2), ("b".to_string(), 1)];
    let (train, dev) = manifest_rows(&clips, &sources, 0.25);
    // Python: random.Random(0).shuffle(["c1", "c1-x2", "c2", "c3"]) → that order, dev_n 1.
    assert_eq!(dev.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["c2"]);
    assert_eq!(train.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["c1", "c1-x2", "c3"]);
    assert_eq!(train[1].audio_path, "c1.wav");
    assert_eq!(train[0].text, "metin c1");
}

#[test]
fn a_longer_row_list_keeps_the_engine_order() {
    let clips: Vec<ManifestClip> = (0..8).map(|i| clip(&format!("r{i}"), None)).collect();
    let (train, dev) = manifest_rows(&clips, &[], 0.25);
    let order: Vec<&str> = dev.iter().chain(train.iter()).map(|r| r.id.as_str()).collect();
    assert_eq!(order, ["r4", "r1", "r5", "r2", "r0", "r3", "r7", "r6"]);
    assert_eq!(dev.len(), 2);
}

#[test]
fn excluded_clips_are_not_rows() {
    let mut gone = clip("c2", None);
    gone.excluded = Some("The clip is clipped.".into());
    let clips = vec![clip("c1", None), gone, clip("c3", None)];
    let (train, dev) = manifest_rows(&clips, &[], 0.0);
    let ids: Vec<&str> = train.iter().chain(dev.iter()).map(|r| r.id.as_str()).collect();
    assert!(!ids.contains(&"c2"), "{ids:?}");
    assert_eq!(ids.len(), 2);
}

#[test]
fn manifest_lines_look_like_pythons_json() {
    let tmp = tempfile::tempdir().unwrap();
    let mut row = clip("konusma", None);
    row.text = "merhaba dünya, \"ışık\"".into();
    let (train, dev) = manifest_rows(&[row], &[], 0.0);
    write_manifests(&train, &dev, tmp.path()).expect("write");

    let text = std::fs::read_to_string(tmp.path().join("train.jsonl")).expect("read");
    let eol = if cfg!(windows) { "\r\n" } else { "\n" };
    assert_eq!(
        text,
        format!("{{\"id\": \"konusma\", \"audio_path\": \"konusma.wav\", \"text\": \"merhaba dünya, \\\"ışık\\\"\", \"language_id\": \"tr\"}}{eol}")
    );
    assert_eq!(std::fs::read_to_string(tmp.path().join("dev.jsonl")).unwrap(), "");
}

#[test]
fn prep_manifest_answers_the_row_counts() {
    let tmp = tempfile::tempdir().unwrap();
    let clips: Vec<ManifestClip> = (0..8).map(|i| clip(&format!("r{i}"), None)).collect();
    let (train, dev) = prep_manifest(&clips, &[], 0.25, tmp.path()).expect("manifest");
    assert_eq!((train, dev), (6, 2));
    assert_eq!(std::fs::read_to_string(tmp.path().join("train.jsonl")).unwrap().lines().count(), 6);
}

#[test]
fn hf_rows_get_the_engine_names() {
    let tmp = tempfile::tempdir().unwrap();
    let rows = vec![
        HfRow { samples: tone(1.0, 220.0, 0.2), rate: RATE, text: "birinci".into() },
        HfRow { samples: tone(0.5, 330.0, 0.2), rate: RATE, text: String::new() },
    ];
    let out = prep_hf(&rows, "org/veri-seti", tmp.path()).expect("hf");
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].id, "org__veri-seti-00001");
    assert_eq!(out[1].id, "org__veri-seti-00002");
    assert_eq!(out[0].text, "birinci");
    assert_eq!(out[1].text, "");
    assert_eq!(out[0].duration_s, 1.0);
    assert!(tmp.path().join("org__veri-seti-00001.wav").is_file());
    // No limiter and no level change on this path: the samples are the row's samples.
    let (samples, _) = read_wav(&tmp.path().join("org__veri-seti-00001.wav"));
    assert_eq!(samples.len(), RATE as usize);
}

#[test]
fn load_mono_mixes_the_channels() {
    let tmp = tempfile::tempdir().unwrap();
    let src = tmp.path().join("iki.wav");
    write_wav(&src, &[0.5, -0.5, 0.25, 0.75, -0.5, -0.5], RATE, 2);
    let mono = load_mono(&src).expect("load");
    assert_eq!(mono.len(), 3);
    assert_eq!(mono, vec![0.0, 0.5, -0.5]);
}

// -- the adapter download, with a fake hub and no network --

struct FakeHub {
    files: Vec<String>,
    fail: Option<jeuvoice_core::train_prep::FetchError>,
}

impl jeuvoice_core::train_prep::Hub for FakeHub {
    fn files(&self, _repo: &str, _token: Option<&str>) -> Result<Vec<String>, jeuvoice_core::train_prep::FetchError> {
        if let Some(e) = &self.fail {
            return Err(e.clone());
        }
        Ok(self.files.clone())
    }

    fn download(&self, _repo: &str, file: &str, _token: Option<&str>, dest: &Path) -> Result<(), jeuvoice_core::train_prep::FetchError> {
        std::fs::create_dir_all(dest.parent().unwrap()).ok();
        std::fs::write(dest, format!("fake {file}")).map_err(|e| jeuvoice_core::train_prep::FetchError::Save(e.to_string()))
    }

    // This fake serves the adapter path only.
    fn snapshot(&self, _repo: &str, _token: Option<&str>) -> Result<jeuvoice_core::train_prep::Snapshot, jeuvoice_core::train_prep::FetchError> {
        Err(jeuvoice_core::train_prep::FetchError::Download)
    }

    fn open_file(
        &self,
        _repo: &str,
        _revision: &str,
        _file: &str,
        _token: Option<&str>,
        _offset: u64,
    ) -> Result<jeuvoice_core::train_prep::FileBody, jeuvoice_core::train_prep::FetchError> {
        Err(jeuvoice_core::train_prep::FetchError::Download)
    }
}

#[test]
fn the_adapter_folder_uses_the_engine_layout() {
    let data = Path::new("D:/Jeu/data");
    let dir = jeuvoice_core::train_prep::adapter_dir(data, "emirbakid/jeuvoice-x", Some("lora"));
    assert_eq!(dir, Path::new("D:/Jeu/data/models/emirbakid__jeuvoice-x/lora"));
    let root = jeuvoice_core::train_prep::adapter_dir(data, "emirbakid/jeuvoice-x", None);
    assert_eq!(root, Path::new("D:/Jeu/data/models/emirbakid__jeuvoice-x"));
}

#[test]
fn the_adapter_download_tries_the_subfolder_then_the_root() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = FakeHub {
        files: vec!["README.md".into(), "adapter_config.json".into(), "adapter_model.safetensors".into()],
        fail: None,
    };
    let dir = fetch_adapter_with(&hub, tmp.path(), "org/repo", Some("lora"), None).expect("fetch");
    assert_eq!(dir, tmp.path().join("models/org__repo"));
    assert!(dir.join("adapter_config.json").is_file());
    assert!(dir.join("adapter_model.safetensors").is_file());
}

#[test]
fn a_bad_token_and_a_missing_repo_are_plain() {
    let tmp = tempfile::tempdir().unwrap();
    let token = FakeHub { files: vec![], fail: Some(jeuvoice_core::train_prep::FetchError::Token) };
    let err = fetch_adapter_with(&token, tmp.path(), "org/repo", None, Some("bad")).unwrap_err();
    assert_eq!(err.to_string(), "Add your Hugging Face token in Settings.");

    let missing = FakeHub {
        files: vec![],
        fail: Some(jeuvoice_core::train_prep::FetchError::NotFound("org/repo".into())),
    };
    let err = fetch_adapter_with(&missing, tmp.path(), "org/repo", None, None).unwrap_err();
    assert_eq!(err.to_string(), "The model repository org/repo was not found. Check the name.");
}

#[test]
fn a_repo_without_the_adapter_files_is_plain() {
    let tmp = tempfile::tempdir().unwrap();
    let hub = FakeHub { files: vec!["README.md".into()], fail: None };
    let err = fetch_adapter_with(&hub, tmp.path(), "org/repo", None, None).unwrap_err();
    assert_eq!(err.to_string(), "The model files could not be downloaded. Check the connection and try again.");
}

#[test]
fn a_clip_spec_is_just_an_id_and_a_path() {
    // The route bodies of `/prep/clean` carry nothing else.
    let spec = ClipSpec { id: "x".into(), audio: "y.wav".into() };
    assert_eq!(spec.id, "x");
}

// -- the same download over a loopback HTTP server, so the real client is covered --

/// A tiny server for `(path, status, body)` routes. It answers in the given order.
fn local_hub(routes: Vec<(&'static str, u16, &'static str)>) -> String {
    use std::io::{Read, Write};

    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("addr").port();
    std::thread::spawn(move || {
        for _ in 0..routes.len() {
            let Ok((mut sock, _)) = listener.accept() else { return };
            let mut request = Vec::new();
            let mut chunk = [0u8; 1024];
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                match sock.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => request.extend_from_slice(&chunk[..n]),
                }
            }
            let text = String::from_utf8_lossy(&request);
            let path = text.split_whitespace().nth(1).unwrap_or("");
            let (status, body) = routes
                .iter()
                .find(|(p, _, _)| *p == path)
                .map(|(_, s, b)| (*s, *b))
                .unwrap_or((404, "{}"));
            let head = format!("HTTP/1.1 {status} X\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
            let _ = sock.write_all(head.as_bytes());
            let _ = sock.write_all(body.as_bytes());
            let _ = sock.flush();
        }
    });
    format!("http://127.0.0.1:{port}")
}

#[test]
fn the_http_client_maps_the_status_codes_and_writes_the_files() {
    let endpoint = local_hub(vec![
        (
            "/api/models/org/demo?blobs=true",
            200,
            r#"{"sha":"abc","siblings":[{"rfilename":"lora/adapter_config.json"},{"rfilename":"lora/adapter_model.safetensors"},{"rfilename":"README.md"}]}"#,
        ),
        ("/org/demo/resolve/main/lora/adapter_config.json", 200, "{}"),
        ("/org/demo/resolve/main/lora/adapter_model.safetensors", 200, "weights"),
    ]);
    let hub = jeuvoice_core::train_prep::HttpHub { endpoint };
    let tmp = tempfile::tempdir().unwrap();
    let dir = fetch_adapter_with(&hub, tmp.path(), "org/demo", Some("lora"), Some("tok")).expect("fetch");
    assert_eq!(dir, tmp.path().join("models/org__demo/lora"));
    assert_eq!(std::fs::read_to_string(dir.join("adapter_model.safetensors")).unwrap(), "weights");
    assert!(!tmp.path().join("models/org__demo/README.md").exists());
}

#[test]
fn the_http_client_tells_a_bad_token_from_a_missing_repo() {
    let endpoint = local_hub(vec![("/api/models/org/locked?blobs=true", 401, "{}")]);
    let hub = jeuvoice_core::train_prep::HttpHub { endpoint };
    let tmp = tempfile::tempdir().unwrap();
    let err = fetch_adapter_with(&hub, tmp.path(), "org/locked", None, Some("bad")).unwrap_err();
    assert_eq!(err.to_string(), "Add your Hugging Face token in Settings.");

    let endpoint = local_hub(vec![("/api/models/org/yok?blobs=true", 404, "{}")]);
    let hub = jeuvoice_core::train_prep::HttpHub { endpoint };
    let err = fetch_adapter_with(&hub, tmp.path(), "org/yok", None, None).unwrap_err();
    assert_eq!(err.to_string(), "The model repository org/yok was not found. Check the name.");
}

// -- the comparison with the engine, when the reference files are there --

#[test]
#[ignore = "needs target/reference/omnivoice/train from tools/reference/train_prep_reference.py"]
fn reference_clips_match_the_engine() {
    let root = reference_dir();
    let clips: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("clips.json")).expect("clips.json")).expect("json");
    let results: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("engine/results.json")).expect("results.json")).expect("json");
    let tmp = tempfile::tempdir().unwrap();

    for (clip, want) in clips.as_array().unwrap().iter().zip(results["clips"].as_array().unwrap()) {
        let id = clip["id"].as_str().unwrap();
        let path = Path::new(clip["path"].as_str().unwrap());
        let r = clean_clip(id, path, tmp.path()).expect("clean");
        assert_eq!(r.id, id);
        assert_eq!(r.excluded.as_deref(), want["excluded"].as_str(), "{id}");
        assert_eq!(r.duration_s, want["duration_s"].as_f64().unwrap() as f32, "{id} duration");
        assert_eq!(r.band_khz, want["band_khz"].as_f64().unwrap() as f32, "{id} band");
        if r.excluded.is_some() {
            continue;
        }

        let engine = read_f32(&root.join(format!("engine/float/{id}.f32")));
        let mine = load_mono(path).expect("load");
        let loaded = read_f32(&root.join(format!("engine/float/{id}.in.f32")));
        assert_eq!(mine.len(), loaded.len(), "{id} input length");
        let load_diff = mine.iter().zip(&loaded).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(load_diff <= 1e-6, "{id} input diff {load_diff}");

        let out = limit_bursts(&mine, RATE);
        assert_eq!(out.len(), engine.len(), "{id} length");
        let diff = out.iter().zip(&engine).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert!(diff <= 1e-6, "{id} clean diff {diff}");

        let (mine_wav, _) = read_wav(&tmp.path().join(format!("{id}.wav")));
        let (engine_wav, _) = read_wav(&root.join(format!("engine/{id}.wav")));
        assert_eq!(mine_wav, engine_wav, "{id} WAV samples");

        let (hp, rms, gain) = jeuvoice_core::train_prep::steps(&mine, RATE);
        for (kind, mine, path) in [
            ("hp", hp, format!("engine/float/{id}.hp.f32")),
            ("rms", rms, format!("engine/float/{id}.rms.f32")),
            ("gain", gain, format!("engine/float/{id}.gain.f32")),
        ] {
            let want = read_f32(&root.join(path));
            let diff = mine.iter().zip(&want).fold(0.0f64, |m, (a, b)| m.max((a - *b as f64).abs()));
            assert!(diff <= 1e-6, "{id} {kind} diff {diff}");
        }
    }
}

#[test]
#[ignore = "needs target/reference/omnivoice/train from tools/reference/train_prep_reference.py"]
fn reference_manifest_matches_the_engine_line_by_line() {
    let root = reference_dir();
    let input: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("manifest/input.json")).expect("input.json")).expect("json");
    let clips: Vec<ManifestClip> = input["clips"]
        .as_array()
        .unwrap()
        .iter()
        .map(|c| ManifestClip {
            id: c["id"].as_str().unwrap().into(),
            audio: c["audio"].as_str().unwrap().into(),
            text: c["text"].as_str().unwrap().into(),
            source: c["source"].as_str().map(Into::into),
            excluded: c["excluded"].as_str().map(Into::into),
        })
        .collect();
    let sources: Vec<(String, u32)> = input["sources"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| (s["name"].as_str().unwrap().into(), s["weight"].as_u64().unwrap() as u32))
        .collect();
    let dev_ratio = input["dev_ratio"].as_f64().unwrap();

    let tmp = tempfile::tempdir().unwrap();
    let (train, dev) = prep_manifest(&clips, &sources, dev_ratio, tmp.path()).expect("manifest");
    let want_train = std::fs::read_to_string(root.join("manifest/train.jsonl")).expect("train.jsonl");
    let want_dev = std::fs::read_to_string(root.join("manifest/dev.jsonl")).expect("dev.jsonl");
    assert_eq!(std::fs::read_to_string(tmp.path().join("train.jsonl")).unwrap(), want_train);
    assert_eq!(std::fs::read_to_string(tmp.path().join("dev.jsonl")).unwrap(), want_dev);
    assert_eq!(train, want_train.lines().count());
    assert_eq!(dev, want_dev.lines().count());
}

#[test]
#[ignore = "needs target/reference/omnivoice/train from tools/reference/train_prep_reference.py"]
fn reference_hf_rows_match_the_engine() {
    let root = reference_dir();
    let rows: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("hf/rows.json")).expect("rows.json")).expect("json");
    let input: Vec<HfRow> = rows
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, r)| HfRow {
            samples: read_f32(&root.join(format!("hf/{:05}.f32", i + 1))),
            rate: r["rate"].as_u64().unwrap() as u32,
            text: r["text"].as_str().unwrap().into(),
        })
        .collect();

    let tmp = tempfile::tempdir().unwrap();
    let got = prep_hf(&input, "hf_dataset", tmp.path()).expect("hf");
    let want: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(root.join("hf/results.json")).expect("results.json")).expect("json");
    let want = want["clips"].as_array().unwrap();
    assert_eq!(got.len(), want.len());
    for (mine, want) in got.iter().zip(want) {
        assert_eq!(mine.id, want["id"].as_str().unwrap());
        assert_eq!(mine.text, want["text"].as_str().unwrap());
        assert_eq!(mine.duration_s, want["duration_s"].as_f64().unwrap() as f32);
        assert_eq!(mine.band_khz, want["band_khz"].as_f64().unwrap() as f32);
        let (a, _) = read_wav(&tmp.path().join(format!("{}.wav", mine.id)));
        let (b, _) = read_wav(&root.join(format!("hf/{}.wav", mine.id)));
        assert_eq!(a, b, "{} WAV samples", mine.id);
    }
}
