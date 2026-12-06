//! Voice tab state: generate, play, export, projects — plus retakes, fix word and undo.
//!
//! Generate and retakes run on workers: load the preset model, render, join the parts,
//! run Whisper on each take, save the project. Progress and results come back through a
//! channel that `poll` drains on the UI thread. The engine client in use comes from the
//! shared [`EngineService`]; tests inject a fake.

mod actions;
mod fields;
mod playback;
mod poll;
mod project;
mod workers;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime};

use crate::services::engine_api::{EngineApi, InpaintSpec, JobId};
use jeuvoice_core::audio::{self, Audio};
use jeuvoice_core::peaks::{PEAKS_PER_SECOND, Peaks, peaks};
use jeuvoice_core::preset::{AdapterRef, Preset, list_presets};
use jeuvoice_core::project::{History, Paragraph, Project, RenderSettings, SaveWorker, Take};
use jeuvoice_core::pronounce::Flag;
use jeuvoice_core::script_diff::{DiffOp, script_diff, script_word_for};
use jeuvoice_core::splice::{plan_splice, timeline};
use jeuvoice_core::subtitles::to_srt;
use jeuvoice_core::transcript::{Transcript, Word, word_stretch};
use jeuvoice_omnivoice::inpaint::{CONTEXT_S, PAD_S, TimedWord, context_window, pick_span, take_frames};
use jeuvoice_omnivoice::token_file;
use jeuvoice_whisper::Transcriber;
use rune::{FileDialogOptions, TextEdit, Tx, Waker};

use crate::services::engine::EngineService;
use crate::services::jobs::{JobEnd, wait_job};
use crate::services::models::{ResolveCtx, resolve_adapter};
use crate::services::player::{PlayerOwner, SharedPlayer};
use crate::settings::{Settings, TokenStore, default_terms};
use crate::voice::autofix::{self, AutofixEvent, AutofixStats, BurstChange, BurstFlag, Target};
use crate::voice::pipeline::{self, Source, Stop, TakeBuilder};
use crate::voice::take_parts::{self, NewPart, TakeParts};
use crate::waveform::WaveView;

/// The voice engine runs on this OS (flipped by the Mac spike result; default on).
#[cfg(target_os = "macos")]
pub const VOICE_SUPPORTED: bool = false;
/// The voice engine runs on this OS (flipped by the Mac spike result; default on).
#[cfg(not(target_os = "macos"))]
pub const VOICE_SUPPORTED: bool = true;

/// Project audio lives here, relative to the project folder.
const TAKE_PREFIX: &str = "audio";

/// The takes of one "Redo word" run. One seed gave two other words in the prototype, so the
/// user picks by ear from four.
const INPAINT_TAKES: usize = 4;

/// At most this many projects in the recent list.
pub(crate) const RECENT_MAX: usize = 8;

/// One row of the recent projects list: the folder name and its age.
pub struct RecentProject {
    pub name: String,
    pub dir: PathBuf,
    /// Seconds since `project.json` changed, counted at the last refresh.
    pub age_secs: u64,
}

impl RecentProject {
    /// A short age: "now", "2 min", "3 h", "2 d".
    pub fn age_text(&self) -> String {
        if self.age_secs < 60 {
            return crate::i18n::tr!("now", "şimdi").to_string();
        }
        if self.age_secs < 3_600 {
            let n = self.age_secs / 60;
            return crate::i18n::trf!("{n} min", "{n} dk");
        }
        if self.age_secs < 86_400 {
            let n = self.age_secs / 3_600;
            return crate::i18n::trf!("{n} h", "{n} sa");
        }
        let n = self.age_secs / 86_400;
        crate::i18n::trf!("{n} d", "{n} g")
    }
}

/// The project folders under `root`, newest `project.json` first, at most [`RECENT_MAX`].
fn recent_projects(root: &Path) -> Vec<RecentProject> {
    let Ok(entries) = std::fs::read_dir(root) else { return Vec::new() };
    let mut found: Vec<(SystemTime, PathBuf, String)> = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        let Ok(modified) = std::fs::metadata(jeuvoice_core::project::project_file(&dir)).and_then(|m| m.modified()) else {
            continue;
        };
        let Some(name) = dir.file_name().map(|n| n.to_string_lossy().into_owned()) else { continue };
        found.push((modified, dir, name));
    }
    found.sort_by_key(|a| std::cmp::Reverse(a.0));
    let now = SystemTime::now();
    found
        .into_iter()
        .take(RECENT_MAX)
        .map(|(modified, dir, name)| RecentProject { name, dir, age_secs: now.duration_since(modified).map(|d| d.as_secs()).unwrap_or(0) })
        .collect()
}

/// The work one engine render is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobKind {
    Generate,
    Retakes,
    Inpaint,
}

/// The one state of the Voice tab: what runs, what waits, and what the user sees.
///
/// A single value decides whether the tab is busy, so two flags can never disagree. Modes
/// that outlive a job, such as the stretch session, the burst walk and the full-take flag,
/// stay as data next to this state.
// The `Starting`/`Autofixing` payloads are one-shot state; boxing would complicate every match.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum VoiceState {
    /// Nothing runs and the tab has no result yet.
    Idle,
    /// Nothing runs and the last action finished.
    Ready,
    /// An action waits for the engine to reach Ready. It replays as itself, never as Generate.
    Starting(PendingAction),
    /// A render runs: Generate, a retake or a word fix. The text is the status line.
    Rendering { kind: JobKind, progress: String },
    /// The burst fix runs. Its Cancel button shows, and `autofix_job` is the job in hand.
    Autofixing { progress: String },
    /// No job runs and the burst picker shows its words.
    PickingBurst,
    /// The last action failed with this plain text.
    Failed(String),
}

/// What the Voice play bar shows: Play, Pause or Resume.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoiceTransport {
    /// Nothing plays and the playhead sits at the start or the end: the Play icon.
    #[default]
    Stopped,
    /// The sound moves the playhead: the Pause icon.
    Playing,
    /// Paused part-way: the Play icon and "Resume", which continues from here.
    Paused,
}

/// The times of one render, for the line under the status.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderStats {
    /// The length of the joined audio, in seconds.
    pub audio_s: f64,
    /// The render job, from the request to the last part, in seconds.
    pub render_s: f64,
    /// The model load before the render, in seconds. A loaded model takes almost no time.
    pub load_s: f64,
}

/// A model load shorter than this is a model that was already on the card: the line omits it.
const SHOWN_LOAD_S: f64 = 1.0;

/// "8.8 s of audio in 2.4 s (3.6× real time).", with the model load when it took a while.
pub fn render_time_text(stats: &RenderStats) -> String {
    let speed = if stats.render_s > 0.0 { stats.audio_s / stats.render_s } else { 0.0 };
    let num = |v: f64| match crate::i18n::lang() {
        crate::i18n::Lang::En => format!("{v:.1}"),
        crate::i18n::Lang::Tr => format!("{v:.1}").replace('.', ","),
    };
    let (audio, render, speed, load) = (num(stats.audio_s), num(stats.render_s), num(speed), num(stats.load_s));
    let mut line = crate::i18n::trf!(
        "{audio} s of audio in {render} s ({speed}× real time).",
        "{audio} sn ses, {render} sn'de üretildi (gerçek zamanın {speed} katı)."
    );
    if stats.load_s >= SHOWN_LOAD_S {
        line.push(' ');
        line.push_str(&crate::i18n::trf!("The model load took {load} s.", "Model {load} sn'de yüklendi."));
    }
    line
}

/// The open project's timeline: joined audio with words in timeline seconds.
pub struct VoiceTimeline {
    pub audio: Audio,
    pub words: Vec<Word>,
    pub language: String,
    pub peaks: Peaks,
    pub duration: f64,
}

/// News from the Generate and retake workers.
// The large `Preload`/`Done` payloads cross one channel per event; boxing them buys nothing.
#[allow(clippy::large_enum_variant)]
enum VoiceEvent {
    /// The background voice load ended.
    Preloaded(Preload),
    Progress(String),
    Done(Box<VoiceDone>),
    /// `full` says the takes are full paragraphs from the inpaint path: "Use this take" then
    /// replaces the paragraph's take, with no splice.
    TakesDone {
        takes: Vec<(usize, Take)>,
        stretch: Option<String>,
        full: bool,
    },
    Failed(String),
    /// The user stopped the render. The parts finished before the stop stay on disk.
    Stopped,
    Notice(String),
    /// The engine job the autofix loop waits for, so Cancel can stop it.
    Job(JobId),
    /// The burst detector finished on a worker. `gen` drops a result from an older project.
    Bursts {
        generation: u64,
        flags: Vec<BurstFlag>,
    },
    /// One autofix run ended. The project carries the new takes.
    AutofixDone {
        project: Project,
        changes: Vec<BurstChange>,
        picks: Vec<crate::voice::autofix::BurstPick>,
        stats: AutofixStats,
        stopped: bool,
    },
}

struct VoiceDone {
    /// The seconds of the model load and of the render job, measured by the worker.
    load_s: f64,
    render_s: f64,
    project: Project,
    audio: Audio,
    words: Vec<Word>,
    language: String,
    starts: Vec<(usize, f64)>,
}

/// Fix one word: its timeline index and the "say it as" field.
pub struct FixWord {
    pub index: usize,
    pub field: TextEdit,
}

/// The takes of one "Fix stretch" run, with the score of each.
pub struct StretchSession {
    /// The paragraph the takes belong to.
    pub para: usize,
    /// The script word the takes are scored on.
    pub word: String,
    /// The take id and its seconds per syllable. `None` = the word was not heard.
    pub scores: Vec<(u32, Option<f64>)>,
}

impl StretchSession {
    /// The take with the lowest score, or `None` when no take has the word.
    pub fn best(&self) -> Option<u32> {
        self.scores.iter().filter_map(|&(id, score)| score.map(|s| (id, s))).min_by(|a, b| a.1.total_cmp(&b.1)).map(|(id, _)| id)
    }

    /// The score of `take`, or `None` when the take is not in this session.
    pub fn score(&self, take: u32) -> Option<Option<f64>> {
        self.scores.iter().find(|&&(id, _)| id == take).map(|&(_, score)| score)
    }
}

/// The state of the background voice load that starts with the app.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Preload {
    #[default]
    Idle,
    Running,
    Ready(f64),
    Failed(String),
}

/// The burst picker: the candidate takes of every flagged word, one word in focus.
pub struct BurstWalk {
    pub picks: Vec<crate::voice::autofix::BurstPick>,
    pub step: usize,
}

impl BurstWalk {
    /// The word the picker shows now.
    pub fn current(&self) -> Option<&crate::voice::autofix::BurstPick> {
        self.picks.get(self.step)
    }
}

/// One word to render again on the inpaint path, with the audio it comes from.
///
/// The take keeps its parts (`take_parts`), so the fix renders one part again from that part's
/// own tokens. An old take without a part folder falls back to its WAV: `parts` is `None` and
/// the engine encodes the whole take.
#[derive(Debug)]
pub struct InpaintPlan {
    pub para: usize,
    /// The take WAV of the paragraph.
    pub take: PathBuf,
    /// The frames of the part to render again.
    pub span: (usize, usize),
    /// The new length of the span, from the Turkish length rule with consonants.
    pub new_frames: usize,
    /// The span runs to the end of the part: add the silence tail.
    pub tail: bool,
    /// The paragraph region the result replaces. An inpaint result is a full part, so the
    /// region is the whole take.
    pub region: (f64, f64),
    /// The text of the part the decode sees.
    pub text: String,
    /// The language of that part.
    pub language: String,
    /// The part index in the script, for the part file name.
    pub part_index: usize,
    /// The tokens of the part, when the take has them.
    pub tokens: Option<PathBuf>,
    /// The take's parts and the one to render again. `None` falls back to the whole take.
    pub parts: Option<(TakeParts, usize)>,
    /// The pause the render put between the parts, for the rebuild.
    pub pause: f64,
    /// The short context around the span. `None` reads the whole part.
    pub window: Option<(usize, usize)>,
    /// The part wave the windowed result is spliced into.
    pub part_samples: Vec<f32>,
}

/// One voice action that waited for the engine. It runs later as itself, never as Generate.
// Each variant is one queued action; boxing only adds an allocation on every dequeue.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
pub enum PendingAction {
    Generate,
    Retakes { regions: Vec<(usize, (f64, f64))>, count: usize, stretch: Option<String> },
    Inpaint { plan: InpaintPlan, word: String, count: usize },
    Autofix { targets: Vec<Target>, pick: bool, seeds: [u64; 3] },
}

/// What the Voice tab runs on.
pub struct VoiceDeps {
    pub transcriber: Arc<dyn Transcriber>,
    pub presets_dir: PathBuf,
    pub projects_dir: PathBuf,
    /// `<app data>`, the folder of the burst pick training log.
    pub picks_dir: PathBuf,
}

/// `Documents/JeuVoice`, or a temp folder when the system has no Documents folder.
pub fn projects_root() -> PathBuf {
    directories::UserDirs::new().and_then(|d| d.document_dir().map(|p| p.join("JeuVoice"))).unwrap_or_else(std::env::temp_dir)
}

/// A word in Latin letters with inner capitals (`iPhone`, `NATO`) is likely a foreign
/// name: Turkish text is lowercase except at sentence starts.
pub fn looks_foreign(word: &str) -> bool {
    let w = word.trim_matches(|c: char| !c.is_alphabetic());
    w.len() > 1
        && w.chars().all(|c| c.is_ascii_alphabetic() || c == '\'' || c == '\u{2019}')
        && w[1..].chars().any(|c| c.is_ascii_uppercase())
}

pub struct VoiceTab {
    pub project: Option<Project>,
    pub script_field: TextEdit,
    pub name_field: TextEdit,
    pub presets: Vec<Preset>,
    pub preset_name: String,
    /// What the tab does now: the one field that decides busy.
    pub state: VoiceState,
    /// The times of the last render: the audio length, the render time and the model load.
    pub render_stats: Option<RenderStats>,
    pub notice: Option<String>,
    pub timeline: Option<VoiceTimeline>,
    pub diff: Vec<DiffOp>,
    pub view: WaveView,
    pub(crate) engine_api: Option<Arc<dyn EngineApi>>,
    pub history: History,
    pub active_para: Option<usize>,
    pub picked_take: Option<u32>,
    pub retake_regions: Vec<(usize, (f64, f64))>,
    pub fix_word: Option<FixWord>,
    /// The scored takes of the last "Fix stretch" run.
    pub stretch: Option<StretchSession>,
    /// The paragraph whose last takes are full inpaint results. "Use this take" then replaces
    /// the paragraph's take instead of splicing a region.
    pub full_take: Option<usize>,
    pub term_suggest: Option<usize>,
    pub advanced_open: bool,
    pub adv_guidance: TextEdit,
    pub adv_seed: TextEdit,
    pub adv_pause: TextEdit,
    pub adv_para_pause: TextEdit,
    /// The Turkish syllable length rule, saved with the project. On by default.
    pub adv_tr_rule: bool,
    pub adv_en: TextEdit,
    pub adv_quote: TextEdit,
    pub adv_respell: TextEdit,
    pub adv_para_guidance: TextEdit,
    pub adv_para_seed: TextEdit,
    /// The pronunciation panel: the project's user dictionary and the add/edit form.
    pub pronounce: Vec<(String, String)>,
    pub pron_word: TextEdit,
    pub pron_say: TextEdit,
    /// The entry the form edits, when it edits one.
    pub pron_editing: Option<usize>,
    pub pron_open: bool,
    /// The pronunciation flags of the current script, cached by the text and the dictionary.
    pub pron_flags: Vec<Flag>,
    pron_flags_text: String,
    pron_flags_dict: Vec<(String, String)>,
    /// How many times `analyze` ran, so a test can prove the same text is not analysed twice.
    #[cfg(test)]
    pub pron_flags_runs: usize,
    /// The words the burst detector marks on the timeline.
    pub bursts: Vec<BurstFlag>,
    /// Bumped for every detector run. A result from an older run is dropped.
    burst_gen: u64,
    /// The words an autofix run changed, for the A/B listen and the revert.
    pub autofix_changes: Vec<BurstChange>,
    /// The last autofix timing, for the line under the status.
    pub autofix_stats: Option<AutofixStats>,
    /// The background voice load, so the first render does not wait.
    pub preload: Preload,
    /// True once the background load started. One start per app run.
    pub preload_started: bool,
    /// The burst picker session: the candidate takes of the flagged words.
    pub burst_walk: Option<BurstWalk>,
    /// The next picker result adds to the current word instead of replacing the session.
    pub burst_merge: bool,
    /// Log the picker decisions for training. Read from the setting when a run starts.
    log_picks: bool,
    /// The engine job in hand, for Cancel. It lives beside the state: only `Autofixing` reads it.
    pub autofix_job: Option<JobId>,
    /// Set by Cancel. The worker stops before the next candidate.
    pub autofix_cancel: Arc<AtomicBool>,
    /// A render ended with "Fix bursts after render" on. Not a busy flag: the next poll starts
    /// the run when the setting is on.
    pub auto_fix_after_render: bool,
    /// The recent projects on the left of the tab, newest first.
    pub recent: Vec<RecentProject>,
    recent_dirty: bool,
    recent_shown: bool,
    /// One background writer for this tab's project files. The newest snapshot wins.
    saver: SaveWorker<Project>,
    pub(crate) deps: VoiceDeps,
    waker: Waker,
    events_tx: mpsc::Sender<VoiceEvent>,
    events: mpsc::Receiver<VoiceEvent>,
    para_starts: Vec<(usize, f64)>,
    /// Whether the shared player holds the full timeline (not a single take).
    timeline_in_player: bool,
    was_playing: bool,
    synced_playhead: f64,
    /// What the play bar shows: Play, Pause or Resume.
    transport: VoiceTransport,
}

impl VoiceTab {
    pub fn new(deps: VoiceDeps) -> Self {
        let presets = list_presets(&deps.presets_dir);
        let preset_name = presets
            .iter()
            .find(|p| p.name == jeuvoice_core::preset::BUILTIN_PRESET)
            .or(presets.first())
            .map(|p| p.name.clone())
            .unwrap_or_default();
        let (events_tx, events) = mpsc::channel();
        Self {
            project: None,
            script_field: TextEdit::new(""),
            name_field: TextEdit::new(crate::i18n::tr!("Untitled", "Adsız")),
            presets,
            preset_name,
            state: VoiceState::Idle,
            render_stats: None,
            notice: None,
            timeline: None,
            diff: Vec::new(),
            view: WaveView { start: 0.0, span: 1.0, selection: None, playhead: 0.0 },
            engine_api: None,
            history: History::default(),
            active_para: None,
            picked_take: None,
            retake_regions: Vec::new(),
            fix_word: None,
            stretch: None,
            full_take: None,
            term_suggest: None,
            advanced_open: false,
            adv_guidance: TextEdit::new(""),
            adv_seed: TextEdit::new(""),
            adv_pause: TextEdit::new(""),
            adv_para_pause: TextEdit::new(""),
            adv_tr_rule: true,
            adv_en: TextEdit::new(""),
            adv_quote: TextEdit::new(""),
            adv_respell: TextEdit::new(""),
            adv_para_guidance: TextEdit::new(""),
            adv_para_seed: TextEdit::new(""),
            pronounce: Vec::new(),
            pron_word: TextEdit::new(""),
            pron_say: TextEdit::new(""),
            pron_editing: None,
            pron_open: true,
            pron_flags: Vec::new(),
            pron_flags_text: String::new(),
            pron_flags_dict: Vec::new(),
            #[cfg(test)]
            pron_flags_runs: 0,
            bursts: Vec::new(),
            burst_gen: 0,
            autofix_changes: Vec::new(),
            autofix_stats: None,
            preload: Preload::Idle,
            preload_started: false,
            burst_walk: None,
            burst_merge: false,
            log_picks: true,
            autofix_job: None,
            autofix_cancel: Arc::new(AtomicBool::new(false)),
            auto_fix_after_render: false,
            recent: Vec::new(),
            recent_dirty: true,
            recent_shown: false,
            saver: SaveWorker::spawn(),
            deps,
            waker: Arc::new(|| {}),
            events_tx,
            events,
            para_starts: Vec::new(),
            timeline_in_player: false,
            was_playing: false,
            synced_playhead: 0.0,
            transport: VoiceTransport::Stopped,
        }
    }

    pub fn setup(&mut self, waker: Waker) {
        self.waker = waker;
    }

    /// Point the tab at other folders (tests). Reloads the presets.
    pub(crate) fn set_dirs(&mut self, presets_dir: PathBuf, projects_dir: PathBuf) {
        self.deps.presets_dir = presets_dir;
        self.deps.projects_dir = projects_dir;
        self.mark_recent_dirty();
        self.presets = list_presets(&self.deps.presets_dir);
        if self.presets.iter().all(|p| p.name != self.preset_name) {
            self.preset_name = self.presets.first().map(|p| p.name.clone()).unwrap_or_default();
        }
    }

    /// Read the recent list again on the next poll (a save, a new project, an open).
    pub(crate) fn mark_recent_dirty(&mut self) {
        self.recent_dirty = true;
    }

    /// Read the recent list when the tab appears or a change marked it dirty.
    /// Returns true when it read the folder. The other frames touch no disk.
    pub(crate) fn sync_recent(&mut self, shown: bool) -> bool {
        let appeared = shown && !self.recent_shown;
        self.recent_shown = shown;
        if !appeared && !self.recent_dirty {
            return false;
        }
        self.recent_dirty = false;
        self.recent = recent_projects(&self.deps.projects_dir);
        true
    }

    pub(crate) fn refresh_presets(&mut self) {
        self.presets = list_presets(&self.deps.presets_dir);
    }

    /// Paragraph for the takes panel: the retake context, else paragraph 0.
    /// The whole paragraph of the takes panel as one retake region, from 0 to its last word.
    fn whole_paragraph(&self) -> Option<Vec<(usize, (f64, f64))>> {
        let para = self.panel_para()?;
        let p = self.project.as_ref()?.paragraphs.iter().find(|p| p.index == para)?;
        let end = p.words.last().map(|w| w.end)?;
        Some(vec![(para, (0.0, end))])
    }

    pub fn panel_para(&self) -> Option<usize> {
        self.active_para
            .or_else(|| self.retake_regions.first().map(|&(p, _)| p))
            .or_else(|| self.project.as_ref().and_then(|p| p.paragraphs.first().map(|q| q.index)))
    }

    /// Start the voice model in the background, after setup and the card check. The first
    /// render then finds the model in place. The UI never waits for this call.
    pub fn start_preload(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>) {
        if self.preload_started || !VOICE_SUPPORTED {
            return;
        }
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else { return };
        // The preset list may still be empty at the first poll. Wait for it instead of giving
        // up on the background load.
        let Some(preset) = self.presets.iter().find(|p| p.name == self.preset_name).cloned().or_else(|| self.presets.first().cloned())
        else {
            return;
        };
        self.preload_started = true;
        self.preload = Preload::Running;
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        let settings = settings.clone();
        std::thread::spawn(move || {
            let started = Instant::now();
            let result = (|| -> Result<(), String> {
                let adapter = resolved_adapter(&api, &preset, &settings, store.as_ref())?;
                let job = api.load(&preset.model.base, adapter.as_deref(), preset.adapter_strength(), "auto").map_err(|e| e.to_string())?;
                if wait_job(&api, &job, Duration::from_secs(900)) != JobEnd::Done {
                    return Err(crate::i18n::tr!("The voice model could not be loaded.", "Ses modeli yüklenemedi.").into());
                }
                Ok(())
            })();
            let state = match result {
                Ok(()) => Preload::Ready(started.elapsed().as_secs_f64()),
                Err(e) => Preload::Failed(e),
            };
            let _ = events_tx.send(VoiceEvent::Preloaded(state));
            wake();
        });
    }
}

fn nonempty(s: &str, fallback: &str) -> String {
    let s = s.trim().to_string();
    if s.is_empty() { fallback.into() } else { s }
}

/// A fresh project when there is none, or the script changed since.
fn project_fresh(project: &Option<Project>, script: &str) -> bool {
    project.as_ref().is_none_or(|p| p.script != script)
}

/// Render settings from a preset (the Advanced starting point).
fn render_from_preset(preset: &Preset) -> RenderSettings {
    RenderSettings {
        guidance: preset.guidance,
        base_seed: preset.seed,
        pause: preset.pause as f64,
        para_pause: preset.para_pause as f64,
        tr_rule: true,
        overrides: HashMap::new(),
    }
}

/// Paragraph texts of a script, like the engine splits them: blank lines apart,
/// whitespace folded to single spaces.
fn paragraphs_of(script: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for line in script.split('\n') {
        if line.trim().is_empty() {
            if !cur.trim().is_empty() {
                out.push(cur.split_whitespace().collect::<Vec<_>>().join(" "));
                cur.clear();
            }
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(line.trim());
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.split_whitespace().collect::<Vec<_>>().join(" "));
    }
    out
}

/// The script word for timeline word `i`, or `None` when it has none (an added word).
/// The timeline lists each paragraph's words in order.
fn script_word_at(project: &Project, mut i: usize) -> Option<String> {
    for para in &project.paragraphs {
        if i < para.words.len() {
            let heard = Transcript { language: String::new(), words: para.words.clone() };
            return script_word_for(&para.text, &heard, i);
        }
        i -= para.words.len();
    }
    None
}

/// The paragraph and the word inside it for timeline word `i`, like [`script_word_at`].
/// The timeline index of word `local` of paragraph `para`.
fn timeline_index(project: &Project, para: usize, local: usize) -> Option<usize> {
    let mut i = 0;
    for p in &project.paragraphs {
        if p.index == para {
            return (local < p.words.len()).then_some(i + local);
        }
        i += p.words.len();
    }
    None
}

fn para_word_at(project: &Project, mut i: usize) -> Option<(usize, usize)> {
    for para in &project.paragraphs {
        if i < para.words.len() {
            return Some((para.index, i));
        }
        i -= para.words.len();
    }
    None
}

/// Timeline words of a project with paragraph `starts` (seconds), like [`timeline`].
fn timeline_words(project: &Project, starts: &[(usize, f64)]) -> Vec<Word> {
    let mut words = Vec::new();
    for (para, &(_, start)) in project.paragraphs.iter().zip(starts.iter()) {
        for w in &para.words {
            words.push(Word { text: w.text.clone(), start: start + w.start, end: start + w.end, prob: w.prob });
        }
    }
    words
}

fn split_list(s: &str) -> Vec<String> {
    s.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect()
}

/// The respell pairs of the Advanced field. The words stay as typed: the engine cleans
/// them like the script text (Rust lowercase would turn "İ" into "i̇", not "i").
fn split_respell(s: &str) -> Vec<(String, String)> {
    s.split(',')
        .filter_map(|pair| {
            let (o, n) = pair.split_once('=')?;
            let (o, n) = (o.trim().to_string(), n.trim().to_string());
            (!o.is_empty() && !n.is_empty()).then_some((o, n))
        })
        .collect()
}

fn parse_opt<T: std::str::FromStr>(s: &str) -> Result<Option<T>, ()> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(None);
    }
    s.parse().map(Some).map_err(|_| ())
}

/// Resolve the preset's adapter to a folder. A remote adapter downloads here,
/// on the worker: never on the UI thread.
pub(crate) fn resolved_adapter(
    api: &Arc<dyn EngineApi>,
    preset: &Preset,
    settings: &Settings,
    store: &dyn TokenStore,
) -> Result<Option<String>, String> {
    match &preset.model.adapter {
        AdapterRef::None => Ok(None),
        other => {
            let ctx = ResolveCtx { store, engine: Some(api.clone()) };
            resolve_adapter(other, settings, &ctx).map(|dir| Some(dir.to_string_lossy().into_owned()))
        }
    }
}

/// The samples of a part WAV the engine wrote, or `None` when the file does not read.
pub(crate) fn read_part(path: &str) -> Option<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).ok()?;
    Some(reader.samples::<i16>().filter_map(|s| s.ok()).map(|s| s as f32 / i16::MAX as f32).collect())
}

pub(crate) fn write_wav_16(path: &Path, audio: &Audio) -> std::io::Result<()> {
    let spec = hound::WavSpec { channels: 1, sample_rate: audio.rate, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
    let mut w = hound::WavWriter::create(path, spec).map_err(std::io::Error::other)?;
    for s in &audio.samples {
        w.write_sample((s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16).map_err(std::io::Error::other)?;
    }
    w.finalize().map_err(std::io::Error::other)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::looks_foreign;

    #[test]
    fn inner_capitals_look_foreign() {
        assert!(looks_foreign("iPhone"));
        assert!(looks_foreign("NATO"));
        assert!(looks_foreign("McDonald"));
        assert!(!looks_foreign("Joel"));
        assert!(!looks_foreign("The"));
        assert!(!looks_foreign("girdi"));
        assert!(!looks_foreign("damara"));
        assert!(!looks_foreign("a"));
        assert!(!looks_foreign("50"));
    }
}
