//! Voice project model: script, takes, splices and history (pure logic).
//!
//! A project is one script rendered with one preset. Each paragraph has takes (whole
//! paragraph renders); the base take plus splices make the paragraph's audio. Files
//! live in `Documents/JeuVoice/Training/<name>/` (Plan 3) or `Documents/JeuVoice/<name>/`
//! (Plan 2): `project.json` plus `audio/`. `Take.file` is relative to `audio/`.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::atomic::{AtomicU64, Ordering};

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::terms::Terms;
use crate::transcript::Word;

/// Project file format version. Bumped when the JSON layout changes.
pub const PROJECT_VERSION: u32 = 1;

fn version_one() -> u32 {
    PROJECT_VERSION
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Project {
    #[serde(default = "version_one")]
    pub version: u32,
    pub name: String,
    pub script: String,
    pub preset: String,
    #[serde(default)]
    pub terms: Terms,
    #[serde(default)]
    pub render: RenderSettings,
    pub paragraphs: Vec<Paragraph>,
}

/// How the next render runs: Advanced panel values, saved with the project.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    pub guidance: f32,
    pub base_seed: u64,
    pub pause: f64,
    pub para_pause: f64,
    /// Use the Turkish syllable length rule. On by default.
    #[serde(default = "tr_rule_on")]
    pub tr_rule: bool,
    /// Per-paragraph overrides, keyed by paragraph index.
    #[serde(default)]
    pub overrides: std::collections::HashMap<usize, ParaOverride>,
}

fn tr_rule_on() -> bool {
    true
}

/// Guidance and seed for one paragraph's render jobs.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ParaOverride {
    pub guidance: Option<f32>,
    pub seed: Option<u64>,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self { guidance: 2.5, base_seed: 1, pause: 0.1, para_pause: 0.3, tr_rule: true, overrides: Default::default() }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Paragraph {
    pub index: usize,
    pub text: String,
    pub takes: Vec<Take>,
    pub base_take: usize,
    #[serde(default)]
    pub splices: Vec<Splice>,
    #[serde(default)]
    pub words: Vec<Word>,
}

/// One whole-paragraph render.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Take {
    pub id: u32,
    pub seed: u64,
    pub guidance: f32,
    #[serde(default)]
    pub parts: Vec<TakePart>,
    /// Joined paragraph WAV, relative to `audio/`.
    pub file: String,
    /// The take's words in take time (for splicing and A/B play).
    #[serde(default)]
    pub words: Vec<Word>,
}

/// One rendered engine part inside a take.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TakePart {
    pub index: usize,
    pub file: String,
    pub language: String,
    pub text: String,
    pub audio_s: f32,
}

/// Replace `dst` (seconds, in the paragraph timeline before this splice) with `src`
/// (seconds, in the take `take`). Splices apply in order.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Splice {
    pub take: u32,
    pub src: (f64, f64),
    pub dst: (f64, f64),
}

/// Undo/redo over whole-project snapshots. Projects are small JSON.
#[derive(Clone, Debug, Default)]
pub struct History {
    undo: Vec<Project>,
    redo: Vec<Project>,
}

impl History {
    /// Remember `current` before changing it. Clears the redo stack.
    pub fn push(&mut self, current: Project) {
        self.undo.push(current);
        self.redo.clear();
    }

    /// Go back: remembers `current` for redo and returns the previous project.
    pub fn undo(&mut self, current: Project) -> Option<Project> {
        let prev = self.undo.pop()?;
        self.redo.push(current);
        Some(prev)
    }

    /// Go forward again: remembers `current` for undo and returns the next project.
    pub fn redo(&mut self, current: Project) -> Option<Project> {
        let next = self.redo.pop()?;
        self.undo.push(current);
        Some(next)
    }

    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }
}

/// Why a project file could not be read. `Display` is plain words for the file list.
#[derive(Debug)]
pub enum ProjectError {
    NotFound(PathBuf),
    Damaged(String),
}

impl std::fmt::Display for ProjectError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound(p) => write!(f, "Cannot find the project {}.", p.display()),
            Self::Damaged(_) => write!(f, "The project file is damaged. Open a backup or start a new project."),
        }
    }
}

impl std::error::Error for ProjectError {}

pub fn project_file(dir: &Path) -> PathBuf {
    dir.join("project.json")
}

/// Save the project: a unique temp file, then a sync, the backup, and the rename.
pub fn save(project: &Project, dir: &Path) -> io::Result<()> {
    save_json(project, dir, "project.json")
}

/// The name of the one backup file next to a project file.
pub fn backup_file(dir: &Path, name: &str) -> PathBuf {
    dir.join(format!("{name}.bak"))
}

/// Serialize `value` into `dir/name` in one atomic step.
///
/// The previous `name` becomes `name.bak` when it parses, so a damaged file never replaces
/// the last good backup.
pub fn save_json<T: Serialize + DeserializeOwned>(value: &T, dir: &Path, name: &str) -> io::Result<()> {
    let json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    let backup = read_json::<T>(&dir.join(name)).is_ok();
    write_atomic(dir, name, &json, backup)
}

/// Write `bytes` to `dir/name`: a unique temp file in the same folder, flush, sync, backup,
/// rename. The temp file is removed on error.
pub fn write_atomic(dir: &Path, name: &str, bytes: &[u8], backup: bool) -> io::Result<()> {
    use std::io::Write;
    static NEXT: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    let target = dir.join(name);
    let tmp = dir.join(format!(".{name}.tmp-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    let write = (|| -> io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        drop(file);
        if backup && target.exists() {
            let bak = backup_file(dir, name);
            std::fs::copy(&target, &bak)?;
            let bak_file = std::fs::OpenOptions::new().write(true).open(&bak)?;
            bak_file.sync_all()?;
        }
        std::fs::rename(&tmp, &target)
    })();
    if write.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    write
}

fn read_json<T: DeserializeOwned>(path: &Path) -> Result<T, ProjectError> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            ProjectError::NotFound(path.to_path_buf())
        } else {
            ProjectError::Damaged(e.to_string())
        }
    })?;
    serde_json::from_slice(&bytes).map_err(|e| ProjectError::Damaged(e.to_string()))
}

/// Read `dir/name`; when it does not parse, read `dir/name.bak`. The flag says the backup ran.
pub fn load_json_backup<T: DeserializeOwned>(dir: &Path, name: &str) -> Result<(T, bool), ProjectError> {
    match read_json::<T>(&dir.join(name)) {
        Ok(value) => Ok((value, false)),
        Err(ProjectError::Damaged(why)) => match read_json::<T>(&backup_file(dir, name)) {
            Ok(value) => Ok((value, true)),
            Err(_) => Err(ProjectError::Damaged(why)),
        },
        Err(e) => Err(e),
    }
}

/// One background writer for one project file.
///
/// The newest snapshot wins: older snapshots that wait in the channel are dropped unread.
pub struct SaveWorker<T> {
    tx: mpsc::Sender<SaveJob<T>>,
}

struct SaveJob<T> {
    snapshot: T,
    dir: PathBuf,
    name: &'static str,
    done: Box<dyn FnOnce(io::Result<()>) + Send>,
}

impl<T: Serialize + DeserializeOwned + Send + 'static> SaveWorker<T> {
    /// Start the writer thread. It exits when the tab drops the worker.
    pub fn spawn() -> Self {
        let (tx, rx) = mpsc::channel::<SaveJob<T>>();
        std::thread::spawn(move || {
            while let Ok(mut job) = rx.recv() {
                // Keep the newest snapshot and forget the ones behind it.
                while let Ok(next) = rx.try_recv() {
                    job = next;
                }
                let result = save_json(&job.snapshot, &job.dir, job.name);
                (job.done)(result);
            }
        });
        Self { tx }
    }

    /// Queue a snapshot. `done` runs after this snapshot is written, or never when a newer
    /// snapshot replaces it.
    pub fn send(&self, snapshot: T, dir: PathBuf, name: &'static str, done: impl FnOnce(io::Result<()>) + Send + 'static) {
        let _ = self.tx.send(SaveJob { snapshot, dir, name, done: Box::new(done) });
    }
}

/// Load the project in `dir`, with the backup when the file does not parse.
///
/// The flag is true when the backup was used, so the caller can tell the user.
pub fn load_with_backup(dir: &Path) -> Result<(Project, bool), ProjectError> {
    let (project, restored) = load_json_backup::<Project>(dir, "project.json")?;
    if project.version != PROJECT_VERSION {
        return Err(ProjectError::Damaged(format!("version {}", project.version)));
    }
    Ok((project, restored))
}

/// Load the project in `dir`.
pub fn load(dir: &Path) -> Result<Project, ProjectError> {
    load_with_backup(dir).map(|(project, _)| project)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(name: &str) -> Project {
        Project {
            version: PROJECT_VERSION,
            name: name.into(),
            script: "Bir metin.".into(),
            preset: "test".into(),
            terms: Default::default(),
            render: Default::default(),
            paragraphs: vec![],
        }
    }

    #[test]
    fn two_quick_saves_keep_the_newest_and_the_previous_file_is_the_backup() {
        let dir = tempfile::tempdir().unwrap();
        save(&named("first"), dir.path()).unwrap();
        save(&named("second"), dir.path()).unwrap();
        assert_eq!(load(dir.path()).unwrap().name, "second");
        let bak: Project = serde_json::from_slice(&std::fs::read(backup_file(dir.path(), "project.json")).unwrap()).unwrap();
        assert_eq!(bak.name, "first", "the backup holds the previous good file");
        let leftovers: Vec<_> = std::fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "no temp file stays behind");
    }

    #[test]
    fn the_worker_keeps_only_the_newest_snapshot() {
        let dir = tempfile::tempdir().unwrap();
        let worker = SaveWorker::<Project>::spawn();
        let (tx, rx) = mpsc::channel();
        for name in ["one", "two", "three"] {
            let done = tx.clone();
            worker.send(named(name), dir.path().to_path_buf(), "project.json", move |result| {
                let _ = done.send(result.is_ok());
            });
        }
        drop(tx);
        // Only the newest write reports; older queued snapshots are dropped without a report.
        while let Ok(ok) = rx.recv_timeout(std::time::Duration::from_millis(300)) {
            assert!(ok);
        }
        assert_eq!(load(dir.path()).unwrap().name, "three");
    }

    #[test]
    fn a_damaged_project_file_falls_back_to_the_backup() {
        let dir = tempfile::tempdir().unwrap();
        save(&named("good"), dir.path()).unwrap();
        save(&named("newer"), dir.path()).unwrap();
        std::fs::write(project_file(dir.path()), b"{ this is not json").unwrap();
        let (project, restored) = load_with_backup(dir.path()).unwrap();
        assert!(restored, "the backup answered");
        assert_eq!(project.name, "good");
        assert_eq!(load(dir.path()).unwrap().name, "good", "plain load uses the backup too");
    }
}
