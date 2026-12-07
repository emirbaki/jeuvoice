//! The rolling log file, the startup lines, the panic hook and the report text.
//!
//! Every line holds the local time, the level, the module and the text. The file
//! rotates at [`MAX_BYTES`] and the app keeps [`KEEP_FILES`] files in
//! `<app data>/logs`. Secrets never reach the log: the startup lines hold no token
//! and no key.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::settings::Settings;

/// The log file name inside the log folder.
pub const LOG_FILE: &str = "jeuvoice.log";
/// A log file rotates when the next line would pass this size.
pub const MAX_BYTES: u64 = 5_000_000;
/// The current file and the two older ones.
pub const KEEP_FILES: usize = 3;
/// The log lines the report copies.
pub const REPORT_LINES: usize = 200;

/// `<app data>/logs`, following `JEUVOICE_DATA_DIR` as the rest of the app does.
pub fn log_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("JEUVOICE_DATA_DIR")
        && !dir.is_empty()
    {
        return PathBuf::from(dir).join("logs");
    }
    directories::ProjectDirs::from("com", "Jeu", "JeuVoice")
        .map(|d| d.data_dir().join("logs"))
        .unwrap_or_else(|| std::env::temp_dir().join("jeuvoice-logs"))
}

/// `<app data>/logs/jeuvoice.log`.
pub fn log_path() -> PathBuf {
    log_dir().join(LOG_FILE)
}

/// One rolling file: the open file, its size and the rotation settings.
pub struct LogStore {
    path: PathBuf,
    max_bytes: u64,
    keep: usize,
    file: File,
    size: u64,
}

impl LogStore {
    /// Open `path` for appending, creating the folder when needed.
    pub fn open(path: impl Into<PathBuf>, max_bytes: u64, keep: usize) -> io::Result<Self> {
        let path = path.into();
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir)?;
        }
        let file = OpenOptions::new().create(true).append(true).open(&path)?;
        let size = file.metadata()?.len();
        Ok(Self { path, max_bytes, keep: keep.max(1), file, size })
    }

    /// Write one entry. A text with newlines becomes one line per newline. Errors are
    /// ignored: a full disk must not stop the app.
    pub fn write(&mut self, level: log::Level, module: &str, text: &str) {
        if text.is_empty() {
            self.write_line(level, module, "");
            return;
        }
        for line in text.lines() {
            self.write_line(level, module, line);
        }
    }

    fn write_line(&mut self, level: log::Level, module: &str, text: &str) {
        let line = format!("{} {:<5} {}: {}\n", timestamp(), level, module, text);
        if self.size > 0 && self.size + line.len() as u64 > self.max_bytes {
            self.rotate();
        }
        let _ = self.file.write_all(line.as_bytes());
        self.size += line.len() as u64;
    }

    fn rotate(&mut self) {
        let old = |i: usize| self.path.with_extension(format!("log.{i}"));
        let _ = self.file.flush();
        if self.keep > 1 {
            let _ = fs::remove_file(old(self.keep - 1));
            for i in (1..self.keep - 1).rev() {
                let _ = fs::rename(old(i), old(i + 1));
            }
            let _ = fs::rename(&self.path, old(1));
        }
        match OpenOptions::new().create(true).write(true).truncate(true).open(&self.path) {
            Ok(file) => {
                self.file = file;
                self.size = 0;
            }
            Err(_) => {
                // Keep the old handle: the log can still grow.
            }
        }
    }
}

/// The newest `n` lines, oldest first, across the current file and the older ones.
pub fn tail_lines(dir: &Path, n: usize) -> Vec<String> {
    if n == 0 {
        return Vec::new();
    }
    let mut paths: Vec<PathBuf> = Vec::new();
    for i in (1..KEEP_FILES).rev() {
        paths.push(dir.join(format!("{LOG_FILE}.{i}")));
    }
    paths.push(dir.join(LOG_FILE));
    let mut lines: Vec<String> = Vec::new();
    for path in paths {
        if let Ok(text) = fs::read_to_string(path) {
            lines.extend(text.lines().map(str::to_string));
        }
    }
    let start = lines.len().saturating_sub(n);
    lines.split_off(start)
}

/// The report text: the startup lines, then the newest log lines.
pub fn report_text_from(dir: &Path, header: &[String]) -> String {
    let mut out = header.join("\n");
    out.push_str("\n\nLast ");
    out.push_str(&REPORT_LINES.to_string());
    out.push_str(" log lines:\n");
    for line in tail_lines(dir, REPORT_LINES) {
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// The graphics card line of the startup log and the report.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuSummary {
    pub name: String,
    pub vram_gb: f64,
    pub driver: String,
}

impl GpuSummary {
    fn line(&self) -> String {
        format!("GPU: {} ({:.1} GB), driver {}", self.name, self.vram_gb, self.driver)
    }
}

/// The lines the app logs at start. They hold no token and no key.
pub fn startup_lines(settings: &Settings, gpu: Option<&GpuSummary>) -> Vec<String> {
    let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
    let whisper = jeuvoice_whisper::model_path().file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "none".into());
    let voice = std::env::var(jeuvoice_core::model_download::ENV_MODEL)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| "k2-fsa/OmniVoice (Hugging Face cache)".into());
    let adapter = settings.local_adapter_dir.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_else(|| "preset default".into());
    vec![
        format!("JeuVoice {}", env!("CARGO_PKG_VERSION")),
        format!("OS: {os}"),
        gpu.map_or_else(|| "GPU: none found".to_string(), GpuSummary::line),
        format!("Whisper model: {whisper}"),
        format!("Voice model: {voice}"),
        format!("Adapter: {adapter}"),
        format!("Settings: use_gpu={}, language={}, ui={}", settings.use_gpu, settings.whisper_language, settings.ui_language),
    ]
}

fn probe_gpu() -> Option<GpuSummary> {
    crate::services::gpu::probe_details(&crate::setup::state::OsRunner).map(|g| GpuSummary {
        name: g.name,
        vram_gb: g.vram_gb,
        driver: g.driver,
    })
}

static STARTUP: OnceLock<Vec<String>> = OnceLock::new();

/// Log the start lines and remember them for the report.
pub fn log_startup(settings: &Settings) {
    let gpu = probe_gpu();
    let lines = startup_lines(settings, gpu.as_ref());
    let _ = STARTUP.set(lines.clone());
    for line in lines {
        log::info!("{line}");
    }
    log::info!("Log file: {}", log_path().display());
}

/// The report the button copies: the start lines and the newest log lines.
pub fn report_text() -> String {
    let header = STARTUP.get().cloned().unwrap_or_else(|| {
        let mut lines =
            vec![format!("JeuVoice {}", env!("CARGO_PKG_VERSION")), format!("OS: {} {}", std::env::consts::OS, std::env::consts::ARCH)];
        if let Some(gpu) = probe_gpu() {
            lines.push(gpu.line());
        }
        lines
    });
    report_text_from(&log_dir(), &header)
}

/// Open the log folder in Explorer (Finder on macOS, `xdg-open` elsewhere).
pub fn open_log_folder() -> io::Result<()> {
    let dir = log_dir();
    fs::create_dir_all(&dir)?;
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer").arg(&dir).spawn()?;
    }
    #[cfg(target_os = "macos")]
    {
        std::process::Command::new("open").arg(&dir).spawn()?;
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        std::process::Command::new("xdg-open").arg(&dir).spawn()?;
    }
    Ok(())
}

/// The real log behind the `log` macros: the rolling file and stderr.
struct FileLogger {
    store: Mutex<LogStore>,
}

impl log::Log for FileLogger {
    fn enabled(&self, _metadata: &log::Metadata<'_>) -> bool {
        true
    }

    fn log(&self, record: &log::Record<'_>) {
        let module = record.module_path().unwrap_or("jeuvoice");
        let text = record.args().to_string();
        if let Ok(mut store) = self.store.lock() {
            store.write(record.level(), module, &text);
        }
        // Developers still see the line on the console in a debug build.
        eprintln!("[{:<5}] {module}: {text}", record.level());
    }

    fn flush(&self) {
        if let Ok(mut store) = self.store.lock() {
            let _ = store.file.flush();
        }
    }
}

static LOGGER: OnceLock<()> = OnceLock::new();

/// Start the log file. Returns its path when the file opened.
pub fn init() -> Option<PathBuf> {
    let path = log_path();
    let store = LogStore::open(&path, MAX_BYTES, KEEP_FILES).ok()?;
    let logger = FileLogger { store: Mutex::new(store) };
    let _ = LOGGER.set(());
    let _ = log::set_boxed_logger(Box::new(logger));
    log::set_max_level(log::LevelFilter::Info);
    Some(path)
}

/// Write a panic and its backtrace to the log, then let the default hook print it.
pub fn install_panic_hook() {
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let message = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| (*s).to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_else(|| "a panic without a message".into());
        let place = info.location().map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column())).unwrap_or_default();
        log::error!("panic at {place}: {message}");
        log::error!("backtrace:\n{}", std::backtrace::Backtrace::force_capture());
        previous(info);
    }));
}

/// `2026-12-06 18:00:00.123` in UTC.
/// The local wall-clock time of one line.
///
/// The log is for the user, so it shows the local time, not UTC. `GetLocalTime` gives the
/// Windows wall clock with the daylight rule already applied; a build without it falls back to
/// UTC.
fn timestamp() -> String {
    #[cfg(windows)]
    {
        let mut now = WinTime::default();
        // SAFETY: the pointer is to a local SYSTEMTIME that the call fills.
        unsafe { GetLocalTime(&mut now) };
        if now.year != 0 {
            return format!(
                "{:04}-{:02}-{:02} {:02}:{:02}:{:02}.{:03}",
                now.year, now.month, now.day, now.hour, now.minute, now.second, now.milliseconds
            );
        }
    }
    let time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    utc_stamp(time.as_secs() as i64, time.subsec_millis())
}

/// The UTC stamp, for a build without the Windows local time.
#[cfg_attr(windows, allow(dead_code))]
fn utc_stamp(secs: i64, millis: u32) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let (year, month, day) = civil_from_days(days);
    format!("{year:04}-{month:02}-{day:02} {:02}:{:02}:{:02}.{millis:03}", rem / 3_600, rem / 60 % 60, rem % 60)
}

/// The Windows wall clock, as `kernel32!GetLocalTime` fills it.
#[cfg(windows)]
#[repr(C)]
#[derive(Default)]
struct WinTime {
    year: u16,
    month: u16,
    day_of_week: u16,
    day: u16,
    hour: u16,
    minute: u16,
    second: u16,
    milliseconds: u16,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetLocalTime(time: *mut WinTime);
}

/// The Gregorian date from days since 1970-01-01 (Howard Hinnant's algorithm).
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(dir: &Path, limit: u64) -> LogStore {
        LogStore::open(dir.join(LOG_FILE), limit, KEEP_FILES).unwrap()
    }

    #[test]
    fn a_line_holds_the_time_level_module_and_text() {
        let tmp = tempfile::tempdir().unwrap();
        let mut log = store(tmp.path(), MAX_BYTES);
        log.write(log::Level::Info, "jeuvoice_app::test", "the model loads in 9.0 s");
        let text = fs::read_to_string(tmp.path().join(LOG_FILE)).unwrap();
        let line = text.lines().next().unwrap();
        assert!(line.contains("INFO"));
        assert!(line.contains("jeuvoice_app::test: the model loads in 9.0 s"));
        assert!(line.len() > 24, "the line starts with a timestamp: {line}");
    }

    #[test]
    fn the_log_rotates_at_the_limit_and_keeps_three_files() {
        let tmp = tempfile::tempdir().unwrap();
        let mut log = store(tmp.path(), 400);
        for i in 0..80 {
            log.write(log::Level::Info, "test", &format!("line {i:03} abcdefghij"));
        }
        let names: Vec<String> =
            fs::read_dir(tmp.path()).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names.len(), KEEP_FILES, "the folder holds the current file and two older ones: {names:?}");
        assert!(tmp.path().join(LOG_FILE).exists());
        assert!(tmp.path().join(format!("{LOG_FILE}.1")).exists());
        assert!(tmp.path().join(format!("{LOG_FILE}.2")).exists());
        let tail = tail_lines(tmp.path(), 5);
        assert_eq!(tail.len(), 5);
        assert!(tail.last().unwrap().contains("line 079"), "{tail:?}");
    }

    #[test]
    fn the_report_holds_the_last_lines() {
        let tmp = tempfile::tempdir().unwrap();
        let mut log = store(tmp.path(), MAX_BYTES);
        for i in 0..250 {
            log.write(log::Level::Info, "test", &format!("line {i:03}"));
        }
        log.file.flush().unwrap();
        let report = report_text_from(tmp.path(), &["JeuVoice test".to_string()]);
        assert!(report.starts_with("JeuVoice test"));
        assert!(report.contains("Last 200 log lines:"));
        assert!(report.contains("line 249"), "the newest line is in the report");
        assert!(report.contains("line 050"), "the oldest of the last 200 is in the report");
        assert!(!report.contains("line 049"), "older lines are not in the report");
    }

    #[test]
    fn the_start_lines_hold_no_secret() {
        // The report reads no token and no key, so neither environment value shows up.
        unsafe {
            std::env::set_var("HF_TOKEN", "hf_SUPERSECRET1234567890");
            std::env::set_var("KAGGLE_KEY", "kaggle-secret-value");
        }
        let lines = startup_lines(&Settings::default(), None);
        let text = lines.join("\n");
        unsafe {
            std::env::remove_var("HF_TOKEN");
            std::env::remove_var("KAGGLE_KEY");
        }
        assert!(!text.contains("SUPERSECRET"), "{text}");
        assert!(!text.contains("kaggle-secret"), "{text}");
        assert!(!text.to_lowercase().contains("token"), "{text}");
        assert!(text.contains("JeuVoice 0.0.1"), "{text}");
        assert!(text.contains("use_gpu=true"), "{text}");
    }

    #[test]
    fn a_gpu_line_has_the_name_vram_and_driver() {
        let gpu = GpuSummary { name: "NVIDIA RTX 3050".into(), vram_gb: 4.0, driver: "581.57".into() };
        let lines = startup_lines(&Settings::default(), Some(&gpu));
        assert!(lines.iter().any(|l| l == "GPU: NVIDIA RTX 3050 (4.0 GB), driver 581.57"));
    }
}
