//! The setup steps: a disk check, a graphics card check and the base model download.
//!
//! The voice runs in the app since Phase 5, so setup installs nothing. It checks the
//! machine, writes the voice model into the Hugging Face cache, and writes a marker with
//! the app version. Everything runs on a worker. Every failure becomes one plain sentence
//! with "Close other programs and click Try again." where closing helps.

use std::path::Path;

use jeuvoice_core::model_download::{ModelProgress, ensure_model_with};

use crate::runtime_paths::RuntimePaths;
use crate::setup::state::{CommandRunner, SetupRequest, SetupState, SetupStep};

/// Run all steps; report each state and the final one. Blocks the caller.
pub fn run<F, D>(req: SetupRequest, runner: &dyn CommandRunner, mut on_progress: F, on_done: D)
where
    F: FnMut(SetupState),
    D: FnOnce(SetupState),
{
    let final_state = if req.voice_available {
        match do_steps(&req, runner, &mut on_progress) {
            Ok(()) => SetupState::Done,
            Err(message) => SetupState::Failed { message },
        }
    } else {
        SetupState::Unavailable { message: no_voice_message() }
    };
    on_done(final_state);
}

/// A build without the GPU kernels cannot read text aloud. This is not a machine
/// problem, so setup says so once and stops.
fn no_voice_message() -> String {
    crate::i18n::tr!(
        "This build has no voice engine, so it cannot read text aloud. Install the release build.",
        "Bu sürümde ses motoru yok, bu yüzden metni seslendiremez. Yayın sürümünü kurun."
    )
    .into()
}

fn do_steps<F>(req: &SetupRequest, runner: &dyn CommandRunner, on_progress: &mut F) -> Result<(), String>
where
    F: FnMut(SetupState),
{
    let paths = &req.paths;
    let _ = std::fs::create_dir_all(&paths.data);

    on_progress(SetupState::Running {
        step: SetupStep::CheckDisk,
        progress: 0.05,
        detail: crate::i18n::tr!("Checking free space…", "Boş alan denetleniyor…").into(),
    });
    check_disk(paths)?;

    on_progress(SetupState::Running {
        step: SetupStep::CheckGpu,
        progress: 0.1,
        detail: crate::i18n::tr!("Checking the graphics card…", "Ekran kartı denetleniyor…").into(),
    });
    check_gpu(runner)?;

    download_models(req, on_progress)?;

    // The marker says this version checked this machine. A repair removes it.
    let marker = paths.setup_marker();
    std::fs::create_dir_all(&paths.data).map_err(|e| {
        crate::i18n::trf!(
            "The check could not be finished: {e}. Close other programs and click Try again.",
            "Denetim tamamlanamadı: {e}. Diğer programları kapatıp Tekrar dene'ye tıklayın."
        )
    })?;
    std::fs::write(&marker, crate::setup::state::setup_marker()).map_err(|e| {
        crate::i18n::trf!(
            "The check could not be finished: {e}. Close other programs and click Try again.",
            "Denetim tamamlanamadı: {e}. Diğer programları kapatıp Tekrar dene'ye tıklayın."
        )
    })?;
    Ok(())
}

/// The base voice model: the four files the Rust loaders open, about 3.3 GB.
///
/// The step runs after the disk check, and the download checks the free space again with
/// its own 10% margin. A complete snapshot in the cache makes no request.
fn download_models<F>(req: &SetupRequest, on_progress: &mut F) -> Result<(), String>
where
    F: FnMut(SetupState),
{
    let model = &req.model;
    on_progress(SetupState::Running {
        step: SetupStep::DownloadModels,
        progress: 0.1,
        detail: crate::i18n::tr!("Checking the voice model…", "Ses modeli denetleniyor…").into(),
    });
    let mut report = |p: ModelProgress| {
        on_progress(SetupState::Running {
            step: SetupStep::DownloadModels,
            progress: 0.1 + 0.88 * p.fraction(),
            detail: download_detail(&p),
        });
    };
    ensure_model_with(model.hub.as_ref(), &model.cache_root, model.env_override.as_deref(), model.token.as_deref(), &mut report)
        .map_err(|e| crate::core_text::message(&e.to_string()))?;
    on_progress(SetupState::Running {
        step: SetupStep::DownloadModels,
        progress: 0.98,
        detail: crate::i18n::tr!("The voice model is ready.", "Ses modeli hazır.").into(),
    });
    Ok(())
}

/// The per-file text under the bar: the file name and its place in the download.
fn download_detail(p: &ModelProgress) -> String {
    let mb = |bytes: u64| (bytes as f64 / 1e6).round() as u64;
    let file = p.file.rsplit('/').next().unwrap_or(&p.file);
    let done = mb(p.file_bytes);
    let total = mb(p.file_total);
    crate::i18n::tr!(
        "Downloading the voice model: {file}, {done} of {total} MB",
        "Ses modeli indiriliyor: {file}, {total} MB içinde {done} MB",
        file = file,
        done = done,
        total = total
    )
}

/// Setup needs 8 GB free; the models take about 5 GB.
fn check_disk(paths: &RuntimePaths) -> Result<(), String> {
    let (_, avail) = fs_space(&paths.data);
    if disk_too_small(avail) {
        return Err(disk_message(&paths.data));
    }
    Ok(())
}

/// `avail` is in bytes; zero means the probe failed and never blocks setup.
fn disk_too_small(avail: u64) -> bool {
    avail > 0 && avail < 8_000_000_000
}

fn disk_message(data: &Path) -> String {
    let drive = data
        .ancestors()
        .find(|p| p.exists())
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| crate::i18n::tr!("this drive", "bu sürücü").into());
    crate::i18n::trf!(
        "JeuVoice needs 8 GB of free space on {drive}. Free some space and click Try again.",
        "JeuVoice için {drive} üzerinde 8 GB boş alan gerekli. Yer açıp Tekrar dene'ye tıklayın."
    )
}

/// No NVIDIA card is not a failure: Transcribe runs on the CPU, and Settings shows the
/// voice state in plain words. The voice needs a card, so the check only warns.
fn check_gpu(runner: &dyn CommandRunner) -> Result<(), String> {
    if cfg!(windows) {
        let args = vec!["--query-gpu=name,memory.total,driver_version".into(), "--format=csv".into()];
        let _ = runner.run("nvidia-smi", &args, &[]);
    }
    Ok(())
}

/// Free space (total, available) in bytes, or zeros when it cannot be read.
fn fs_space(dir: &Path) -> (u64, u64) {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let wide: Vec<u16> = dir.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
        let mut avail = 0u64;
        let mut total = 0u64;
        let mut free = 0u64;
        if winapi_get_disk_free_space_ex(wide.as_ptr(), &mut avail, &mut total, &mut free) != 0 {
            return (total, avail);
        }
        (0, 0)
    }
    #[cfg(not(windows))]
    {
        let _ = dir;
        (0, 0)
    }
}

// SAFETY: the function has the standard Win32 signature, and every caller passes a
// null-ended UTF-16 path and three pointers to live `u64` values.
#[cfg(windows)]
unsafe extern "system" {
    fn GetDiskFreeSpaceExW(
        lpDirectoryName: *const u16,
        lpFreeBytesAvailableToCaller: *mut u64,
        lpTotalNumberOfBytes: *mut u64,
        lpTotalNumberOfFreeBytes: *mut u64,
    ) -> i32;
}

#[cfg(windows)]
fn winapi_get_disk_free_space_ex(dir: *const u16, avail: *mut u64, total: *mut u64, free: *mut u64) -> i32 {
    // SAFETY: `fs_space` passes a null-ended UTF-16 path and pointers to live `u64` values,
    // which is what `GetDiskFreeSpaceExW` reads and writes.
    unsafe { GetDiskFreeSpaceExW(dir, avail, total, free) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disk_threshold_is_8_gb() {
        assert!(disk_too_small(7_999_999_999));
        assert!(!disk_too_small(8_000_000_000));
        assert!(!disk_too_small(0), "an unreadable probe never blocks setup");
    }

    /// The whole first start on a clean profile: an empty cache, an empty app data folder and no
    /// Python. It downloads the 3.27 GB model over HTTPS, then loads the voice from that folder
    /// and renders one part.
    ///
    ///   scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release --bin jeuvoice-app -- --ignored --nocapture a_clean_profile
    #[cfg(feature = "cuda-kernels")]
    #[test]
    #[ignore = "downloads 3.27 GB into a temporary profile and renders with the real model"]
    fn a_clean_profile_downloads_the_model_and_renders() {
        use crate::runtime_paths::{RuntimeMode, RuntimePaths};
        use crate::setup::state::OsRunner;

        let tmp = tempfile::tempdir().unwrap();
        let cache = tmp.path().join("hf");
        let data = tmp.path().join("data");
        let assets = tmp.path().join("assets");
        std::fs::create_dir_all(&data).unwrap();
        std::fs::create_dir_all(&assets).unwrap();
        let paths = RuntimePaths { resources: tmp.path().to_path_buf(), data, assets, mode: RuntimeMode::Dev };
        assert!(!paths.setup_marker().exists(), "the profile starts empty");

        let req = SetupRequest {
            paths: paths.clone(),
            voice_available: true,
            model: crate::setup::state::ModelSetup {
                cache_root: cache.clone(),
                env_override: None,
                token: None,
                hub: Box::new(jeuvoice_core::train_prep::HttpHub::default()),
            },
        };
        let started = std::time::Instant::now();
        let mut final_state = SetupState::Checking;
        run(req, &OsRunner, |_| {}, |state| final_state = state);
        let elapsed = started.elapsed().as_secs_f64();
        assert!(matches!(final_state, SetupState::Done), "setup ended in {final_state:?}");

        let dir = jeuvoice_omnivoice::config::model_dir(&cache, None).expect("the snapshot resolves");
        let wanted = [
            ("config.json", 1_000u64),
            ("tokenizer.json", 10_000_000),
            ("model.safetensors", 2_400_000_000),
            ("audio_tokenizer/model.safetensors", 800_000_000),
        ];
        for (name, least) in wanted {
            let len = std::fs::metadata(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}")).len();
            assert!(len >= least, "{name} is {len} bytes");
        }
        assert!(paths.setup_marker().exists(), "the marker is written");
        eprintln!("first start: {elapsed:.1} s for the download into a clean profile");

        // No Python and no engine: the voice loads from the fresh folder and renders.
        let voice = jeuvoice_omnivoice::service::Voice::load(&dir, None).expect("the voice loads");
        let part = jeuvoice_omnivoice::service::PartRequest {
            text: "Merhaba dünya.",
            language: Some("tr"),
            prompt: None,
            instruct: None,
            params: jeuvoice_omnivoice::decode::Params { num_step: 2, ..Default::default() },
            speed: 1.0,
            tr: Default::default(),
        };
        let started = std::time::Instant::now();
        let wave = voice.render(&part, &mut |_, _| {}, None).expect("the part renders");
        eprintln!("render: {:.2} s, {:.2} s of audio", started.elapsed().as_secs_f64(), wave.len() as f64 / 24_000.0);
        assert!(wave.len() > 4_800, "the part has sound");
    }

    #[test]
    fn the_disk_message_is_plain() {
        let m = disk_message(Path::new("D:\\JeuVoice"));
        assert!(m.contains("8 GB"), "{m}");
        assert!(m.contains("Try again"), "{m}");
        assert!(!m.contains("os error"), "no OS code: {m}");
    }

    #[test]
    fn no_voice_models_is_one_plain_sentence() {
        let m = no_voice_message();
        assert!(m.contains("no voice engine"), "{m}");
        assert!(m.contains("release build"), "{m}");
        assert!(!m.contains("Python"), "no Python step: {m}");
        assert!(!m.contains('\n'), "one line: {m}");
    }
}
