//! Voice tab state: generate, play, export, projects — plus retakes, fix word and undo.
//!
//! Generate and retakes run on workers: load the preset model, render, join the parts,
//! run Whisper on each take, save the project. Progress and results come back through a
//! channel that `poll` drains on the UI thread. The engine client in use comes from the
//! shared [`EngineService`]; tests inject a fake.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant, SystemTime};

use jeuvoice_core::audio::{self, Audio};
use jeuvoice_core::peaks::{PEAKS_PER_SECOND, Peaks, peaks};
use jeuvoice_core::preset::{AdapterRef, Preset, list_presets};
use jeuvoice_core::project::{History, Paragraph, Project, RenderSettings, SaveWorker, Take};
use jeuvoice_core::script_diff::{DiffOp, script_diff, script_word_for};
use jeuvoice_core::splice::{plan_splice, timeline};
use jeuvoice_core::subtitles::to_srt;
use jeuvoice_core::transcript::{Transcript, Word, word_stretch};
use jeuvoice_omnivoice::inpaint::{CONTEXT_S, PAD_S, TimedWord, context_window, pick_span, take_frames};
use jeuvoice_omnivoice::join::join_parts;
use jeuvoice_omnivoice::token_file;
use crate::services::engine_api::{EngineApi, InpaintSpec, JobId};
use jeuvoice_whisper::{TranscribeOptions, Transcriber};
use rune::{FileDialogOptions, TextEdit, Tx, Waker};

use crate::services::engine::EngineService;
use crate::services::models::{ResolveCtx, resolve_adapter};
use crate::services::player::{PlayerOwner, SharedPlayer};
use crate::settings::{Settings, TokenStore, default_terms};
use crate::voice::take_parts::{self, NewPart, TakeParts};
use crate::voice::autofix::{self, AutofixEvent, AutofixStats, BurstChange, BurstFlag, Target};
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
    found.sort_by(|a, b| b.0.cmp(&a.0));
    let now = SystemTime::now();
    found
        .into_iter()
        .take(RECENT_MAX)
        .map(|(modified, dir, name)| RecentProject {
            name,
            dir,
            age_secs: now.duration_since(modified).map(|d| d.as_secs()).unwrap_or(0),
        })
        .collect()
}

/// What Generate is doing.
#[derive(Clone, Debug, PartialEq)]
pub enum VoiceStatus {
    Idle,
    StartingEngine,
    Working(String),
    Ready,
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
enum VoiceEvent {
    /// The background voice load ended.
    Preloaded(Preload),
    Progress(String),
    Done(Box<VoiceDone>),
    /// `full` says the takes are full paragraphs from the inpaint path: "Use this take" then
    /// replaces the paragraph's take, with no splice.
    TakesDone { takes: Vec<(usize, Take)>, stretch: Option<String>, full: bool },
    Failed(String),
    /// The user stopped the render. The parts finished before the stop stay on disk.
    Stopped,
    Notice(String),
    /// The engine job the autofix loop waits for, so Cancel can stop it.
    Job(JobId),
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
        self.scores
            .iter()
            .filter_map(|&(id, score)| score.map(|s| (id, s)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(id, _)| id)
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
pub enum PendingAction {
    Generate,
    Retakes {
        regions: Vec<(usize, (f64, f64))>,
        count: usize,
        stretch: Option<String>,
    },
    Inpaint {
        plan: InpaintPlan,
        word: String,
        count: usize,
    },
    Autofix {
        targets: Vec<Target>,
        pick: bool,
        seeds: [u64; 3],
    },
    /// A render ended with "Fix bursts after render" on.
    AutofixAfterRender,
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
    directories::UserDirs::new()
        .and_then(|d| d.document_dir().map(|p| p.join("JeuVoice")))
        .unwrap_or_else(std::env::temp_dir)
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
    pub status: VoiceStatus,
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
    /// The words the burst detector marks on the timeline.
    pub bursts: Vec<BurstFlag>,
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
    /// True while an autofix run works. The Cancel button shows then.
    pub autofixing: bool,
    /// The engine job in hand, for Cancel.
    pub autofix_job: Option<JobId>,
    /// Set by Cancel. The worker stops before the next candidate.
    pub autofix_cancel: Arc<AtomicBool>,
    /// A voice action that waits for the engine. One at a time.
    pub pending: Option<PendingAction>,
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
            status: VoiceStatus::Idle,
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
            bursts: Vec::new(),
            autofix_changes: Vec::new(),
            autofix_stats: None,
            preload: Preload::Idle,
            preload_started: false,
            burst_walk: None,
            burst_merge: false,
            log_picks: true,
            autofixing: false,
            autofix_job: None,
            autofix_cancel: Arc::new(AtomicBool::new(false)),
            pending: None,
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
    pub fn start_preload(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
    ) {
        if self.preload_started || !VOICE_SUPPORTED {
            return;
        }
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else { return };
        // The preset list may still be empty at the first poll. Wait for it instead of giving
        // up on the background load.
        let Some(preset) =
            self.presets.iter().find(|p| p.name == self.preset_name).cloned().or_else(|| self.presets.first().cloned())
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
                let job = api
                    .load(&preset.model.base, adapter.as_deref(), preset.adapter_strength(), "auto")
                    .map_err(|e| e.to_string())?;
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

    /// Start a Generate run with the shared engine service and settings.
    pub fn generate(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if !VOICE_SUPPORTED || self.is_busy() {
            return;
        }
        self.start_generate(engine, settings, store, force_cpu);
    }

    /// The Generate body: queued when the engine is not there yet.
    fn start_generate(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        self.pending = None;
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.status = VoiceStatus::StartingEngine;
            self.pending = Some(PendingAction::Generate);
            return;
        };
        let Some(preset) = self.presets.iter().find(|p| p.name == self.preset_name).cloned() else {
            self.status = VoiceStatus::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
            return;
        };
        let script = self.script_field.text.clone();
        if script.trim().is_empty() {
            self.status = VoiceStatus::Failed(crate::i18n::tr!("Paste a script first.", "Önce bir metin yapıştırın.").into());
            return;
        }
        // The adapter may come from Hugging Face: resolve it in the worker, not
        // here, or the first download freezes the window.
        let preset_dir = self.deps.presets_dir.join(&preset.name);
        let ref_audio =
            preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let ref_prompt = preset.ref_prompt.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        if project_fresh(&self.project, &script) {
            let mut terms = settings.terms.clone();
            terms.pronounce = self.pronounce.clone();
            self.project = Some(Project {
                version: 1,
                name: nonempty(&self.name_field.text, crate::i18n::tr!("Untitled", "Adsız")),
                script: script.clone(),
                preset: preset.name.clone(),
                terms,
                render: render_from_preset(&preset),
                paragraphs: paragraphs_of(&script)
                    .into_iter()
                    .enumerate()
                    .map(|(index, text)| Paragraph { index, text, takes: vec![], base_take: 0, splices: vec![], words: vec![] })
                    .collect(),
            });
        }
        let project = self.project.clone().expect("a project exists now");
        self.autofix_changes.clear();
        self.autofix_stats = None;
        self.bursts.clear();
        let transcriber = self.deps.transcriber.clone();
        let projects_dir = self.deps.projects_dir.clone();
        let language = settings.whisper_language.clone();
        let use_gpu = settings.use_gpu && !force_cpu;
        let worker_settings = settings.clone();
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        let say = move |e: VoiceEvent| {
            let _ = events_tx.send(e);
            wake();
        };
        self.status = VoiceStatus::Working(crate::i18n::tr!("Starting…", "Başlıyor…").into());
        std::thread::spawn(move || {
            run_generate(api, transcriber, preset, store, worker_settings, ref_audio, ref_prompt, project, projects_dir, language, use_gpu, say);
        });
    }

    /// New project with the name field. The script comes from the script field.
    pub fn new_project(&mut self) {
        // A new project needs no typed name: an empty field becomes Untitled, as Generate does.
        let name = nonempty(&self.name_field.text, crate::i18n::tr!("Untitled", "Adsız"));
        let script = self.script_field.text.clone();
        let preset = self.presets.iter().find(|p| p.name == self.preset_name).cloned();
        let (preset_name, render) = match preset {
            Some(p) => (p.name.clone(), render_from_preset(&p)),
            None => ("".into(), RenderSettings::default()),
        };
        self.pronounce.clear();
        self.pron_word = TextEdit::new("");
        self.pron_say = TextEdit::new("");
        self.pron_editing = None;
        self.project = Some(Project {
            version: 1,
            name: name.clone(),
            script: script.clone(),
            preset: preset_name,
            terms: default_terms(),
            render,
            paragraphs: paragraphs_of(&script)
                .into_iter()
                .enumerate()
                .map(|(index, text)| Paragraph { index, text, takes: vec![], base_take: 0, splices: vec![], words: vec![] })
                .collect(),
        });
        self.history = History::default();
        // Forget the old project's audio, waveform and selections, so the tab shows a new project.
        self.timeline = None;
        self.diff.clear();
        self.para_starts.clear();
        self.view = WaveView { start: 0.0, span: 1.0, selection: None, playhead: 0.0 };
        self.synced_playhead = 0.0;
        self.timeline_in_player = false;
        self.was_playing = false;
        self.transport = VoiceTransport::Stopped;
        self.active_para = None;
        self.picked_take = None;
        self.retake_regions.clear();
        self.fix_word = None;
        self.stretch = None;
        self.term_suggest = None;
        self.autofix_changes.clear();
        self.autofix_stats = None;
        self.bursts.clear();
        self.autofixing = false;
        self.pending = None;
        self.status = VoiceStatus::Ready;
        self.sync_advanced_fields();
        self.mark_recent_dirty();
        self.save_project_async();
        self.notice = Some(crate::i18n::trf!("New project {name}.", "Yeni proje: {name}."));
    }

    /// Open `dir` (a folder with a `project.json`) and rebuild its timeline.
    pub fn open_project(&mut self, dir: &Path) {
        match jeuvoice_core::project::load_with_backup(dir) {
            Ok((project, restored)) => {
                self.script_field = TextEdit::new(project.script.clone());
                self.name_field = TextEdit::new(project.name.clone());
                self.preset_name = jeuvoice_core::preset::canonical_preset_name(&project.preset).to_string();
                self.refresh_presets();
                self.pronounce = project.terms.pronounce.clone();
                self.project = Some(project);
                self.history = History::default();
                self.autofix_changes.clear();
                self.autofix_stats = None;
                self.pending = None;
                self.rebuild_timeline();
                self.sync_advanced_fields();
                self.status = VoiceStatus::Ready;
                self.notice = restored.then(|| {
                    crate::i18n::tr!(
                        "The project file was damaged. JeuVoice opened the backup.",
                        "Proje dosyası bozuktu. JeuVoice yedeği açtı."
                    )
                    .to_string()
                });
                self.mark_recent_dirty();
                if self.presets.iter().all(|p| p.name != self.preset_name) {
                    // The project's voice was deleted: use Sami and say so.
                    let gone = std::mem::replace(&mut self.preset_name, jeuvoice_core::preset::BUILTIN_PRESET.into());
                    self.notice = Some(crate::i18n::trf!(
                        "The voice {gone} is gone. This project uses Sami now.",
                        "{gone} sesi artık yok. Bu proje artık Sami'yi kullanıyor."
                    ));
                }
            }
            Err(e) => self.notice = Some(crate::core_text::project_error(&e)),
        }
    }

    /// Ask for a project folder and open the `project.json` inside.
    pub fn open_dialog(&mut self, tx: &mut Tx) {
        let options =
            FileDialogOptions { title: crate::i18n::tr!("Open project", "Proje aç").into(), directory: Some(self.deps.projects_dir.clone()), ..Default::default() }
                .filter(crate::i18n::tr!("Project", "Proje"), &["json"]);
        tx.open_file(options, |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(file)) => {
                if let Some(dir) = file.parent().map(Path::to_path_buf) {
                    s.voice.open_project(&dir);
                }
            }
            Ok(None) => {}
            Err(e) => s.voice.notice = Some(crate::i18n::trf!("The Open window could not open: {e}", "Aç penceresi açılamadı: {e}")),
        });
    }

    /// Save the open project on a worker.
    fn save_project_async(&self) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        let name = project.name.clone();
        self.saver.send(project, dir, "project.json", move |result| {
            let _ = events_tx.send(match result {
                Ok(()) => VoiceEvent::Notice(crate::i18n::tr!("Saved {}.", "{} kaydedildi.", name)),
                Err(e) => VoiceEvent::Notice(crate::i18n::trf!("The project could not be saved: {e}", "Proje kaydedilemedi: {e}")),
            });
            wake();
        });
    }

    /// Rebuild the timeline from the open project's takes (local files only).
    fn rebuild_timeline(&mut self) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let audio_dir = dir.join(TAKE_PREFIX);
        let load = |f: &str| audio::decode(&audio_dir.join(f)).unwrap_or(Audio { samples: vec![], rate: 24_000 });
        let para_pause = project.render.para_pause;
        let (joined, starts) = timeline(&project, &load, para_pause);
        self.set_timeline(joined, timeline_words(&project, &starts), project, &starts);
    }

    fn set_timeline(&mut self, audio: Audio, words: Vec<Word>, project: Project, starts: &[(usize, f64)]) {
        let duration = audio.samples.len() as f64 / f64::from(audio.rate.max(1));
        let peaks = peaks(&audio, PEAKS_PER_SECOND);
        self.view = WaveView { start: 0.0, span: duration.max(0.001), selection: None, playhead: 0.0 };
        self.synced_playhead = 0.0;
        self.para_starts = starts.to_vec();
        self.timeline = Some(VoiceTimeline { audio, words, language: "tr".into(), peaks, duration });
        self.stretch = None;
        self.timeline_in_player = false;
        self.transport = VoiceTransport::Stopped;
        self.project = Some(project);
        self.refresh_diff();
        self.refresh_bursts();
    }

    fn refresh_diff(&mut self) {
        self.diff = match (&self.project, &self.timeline) {
            (Some(p), Some(t)) if !p.script.trim().is_empty() => {
                let heard = Transcript { language: t.language.clone(), words: t.words.clone() };
                script_diff(&p.script, &heard)
            }
            _ => Vec::new(),
        };
    }

    /// The timeline transcript, for export and the script check.
    pub fn transcript(&self) -> Option<Transcript> {
        self.timeline.as_ref().map(|t| Transcript { language: t.language.clone(), words: t.words.clone() })
    }

    /// Retake the dragged region (or the stored one for "try 3 more").
    pub fn retake(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
        if self.is_busy() {
            return;
        }
        if self.timeline.is_none() {
            self.notice = Some(crate::i18n::tr!("Generate first.", "Önce üretin.").into());
            return;
        }
        let Some(region) = self.view.selection else {
            if self.retake_regions.is_empty() {
                // No region: retake the whole paragraph of the takes panel.
                let Some(regions) = self.whole_paragraph() else {
                    self.notice = Some(crate::i18n::tr!("Drag a region on the wave first.", "Önce dalga üzerinde bir bölge sürükleyin.").into());
                    return;
                };
                self.retake_regions = regions.clone();
                self.stretch = None;
                self.start_retakes(engine, settings, store, force_cpu, regions, 3, None);
            } else {
                self.stretch = None;
                self.start_retakes(engine, settings, store, force_cpu, self.retake_regions.clone(), 3, None);
            }
            return;
        };
        let Some(project) = self.project.clone() else {
            self.notice = Some(crate::i18n::tr!("Generate first.", "Önce üretin.").into());
            return;
        };
        let mut regions = Vec::new();
        for (para, &(_, start)) in project.paragraphs.iter().zip(self.para_starts.iter()) {
            let len = para.words.last().map(|w| w.end).unwrap_or(0.0);
            if region.0 < start + len && region.1 > start {
                regions.push((para.index, ((region.0 - start).max(0.0), (region.1 - start).max(0.0))));
            }
        }
        if regions.is_empty() {
            self.notice = Some(crate::i18n::tr!("Drag a region over spoken words.", "Konuşulan sözcüklerin üzerinde bir bölge sürükleyin.").into());
            return;
        }
        self.retake_regions = regions.clone();
        self.stretch = None;
        self.start_retakes(engine, settings, store, force_cpu, regions, 3, None);
    }

    /// Three more takes for the last retake region. A stretch session keeps its word and scores.
    pub fn try_more(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
        if self.is_busy() {
            return;
        }
        if self.retake_regions.is_empty() {
            // A reopened project has takes but no region: use the whole panel paragraph.
            let Some(regions) = self.whole_paragraph() else {
                self.notice = Some(crate::i18n::tr!("Drag a region on the wave first.", "Önce dalga üzerinde bir bölge sürükleyin.").into());
                return;
            };
            self.retake_regions = regions;
        }
        let stretch = self.stretch.as_ref().map(|s| s.word.clone());
        self.start_retakes(engine, settings, store, force_cpu, self.retake_regions.clone(), 3, stretch);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_retakes(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
        regions: Vec<(usize, (f64, f64))>,
        count: usize,
        stretch: Option<String>,
    ) {
        self.pending = None;
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.status = VoiceStatus::StartingEngine;
            self.pending = Some(PendingAction::Retakes { regions, count, stretch });
            return;
        };
        let Some(project) = self.project.clone() else {
            self.notice = Some(crate::i18n::tr!("Generate first.", "Önce üretin.").into());
            return;
        };
        let wanted = jeuvoice_core::preset::canonical_preset_name(&project.preset);
        let Some(preset) = self.presets.iter().find(|p| p.name == wanted).cloned().or_else(|| {
            self.presets.iter().find(|p| p.name == self.preset_name).cloned()
        }) else {
            self.status = VoiceStatus::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
            return;
        };
        let preset_dir = self.deps.presets_dir.join(&preset.name);
        let ref_audio =
            preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let ref_prompt = preset.ref_prompt.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        // The takes of a retake splice over their region, so the inpaint flag of an earlier run
        // must not turn "Use this take" into a full replacement.
        self.full_take = None;
        // Sync terms and render (the Advanced panel may have changed them).
        let mut project = project;
        if let Err(e) = self.read_advanced(&mut project) {
            self.notice = Some(e);
            return;
        }
        self.project = Some(project.clone());
        self.save_project_async();
        let transcriber = self.deps.transcriber.clone();
        let projects_dir = self.deps.projects_dir.clone();
        let language = settings.whisper_language.clone();
        let use_gpu = settings.use_gpu && !force_cpu;
        let worker_settings = settings.clone();
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        let say = move |e: VoiceEvent| {
            let _ = events_tx.send(e);
            wake();
        };
        self.status = VoiceStatus::Working(
            if stretch.is_some() {
                crate::i18n::tr!("Fixing the stretched word…", "Uzama düzeltiliyor…")
            } else {
                crate::i18n::tr!("Retaking…", "Yeniden çekiliyor…")
            }
            .into(),
        );
        self.active_para = regions.first().map(|&(p, _)| p);
        std::thread::spawn(move || {
            run_retakes(api, transcriber, preset, store, worker_settings, ref_audio, ref_prompt, project, projects_dir, regions, language, use_gpu, count, stretch, say);
        });
    }

    /// Play a take in the shared player (and select it for "Use this take").
    pub fn play_take(&mut self, player: &mut SharedPlayer, para: usize, take_id: u32) {
        let Some(project) = &self.project else { return };
        let Some(p) = project.paragraphs.iter().find(|p| p.index == para) else { return };
        let Some(take) = p.takes.iter().find(|t| t.id == take_id) else { return };
        let path = self.deps.projects_dir.join(&project.name).join(TAKE_PREFIX).join(&take.file);
        let Ok(a) = audio::decode(&path) else {
            self.notice = Some(crate::i18n::tr!("The take {} could not be played.", "{} numaralı çekim çalınamadı.", take.id));
            return;
        };
        let start = self.para_starts.iter().find(|&&(i, _)| i == para).map(|&(_, s)| s).unwrap_or(0.0);
        self.picked_take = Some(take_id);
        self.active_para = Some(para);
        self.view.playhead = start;
        self.sync_para_override_fields();
        self.timeline_in_player = false;
        player.load(PlayerOwner::Voice, a);
        if let Some(pb) = player.player(PlayerOwner::Voice) {
            pb.seek(0.0);
            pb.play();
            // A take sounds through the same player: the bar shows Pause.
            self.transport = VoiceTransport::Playing;
            self.was_playing = true;
        }
    }

    /// Use the picked take: splice it over its region and remember undo.
    ///
    /// A take from the inpaint path is a full paragraph: it becomes the paragraph's take, with
    /// no splice, and its words replace the paragraph's words.
    pub fn use_take(&mut self) {
        let (Some(para_idx), Some(take_id)) = (self.active_para.or(self.retake_regions.first().map(|&(p, _)| p)), self.picked_take) else {
            self.notice = Some(crate::i18n::tr!("Pick a take first.", "Önce bir çekim seçin.").into());
            return;
        };
        let Some(mut project) = self.project.clone() else { return };
        // A take with no region in this session (a reopened project, or a whole-paragraph
        // retake) replaces the whole paragraph.
        let has_region = self.retake_regions.iter().any(|&(p, _)| p == para_idx);
        if self.full_take == Some(para_idx) || !has_region {
            let Some(para_no) = project.paragraphs.iter().position(|p| p.index == para_idx) else { return };
            let Some(pos) = project.paragraphs[para_no].takes.iter().position(|t| t.id == take_id) else {
                self.notice = Some(crate::i18n::tr!("Pick a take first.", "Önce bir çekim seçin.").into());
                return;
            };
            let words = project.paragraphs[para_no].takes[pos].words.clone();
            self.history.push(project.clone());
            let para = &mut project.paragraphs[para_no];
            // One decode, one wave: the take replaces the part, so the old splices go.
            para.base_take = pos;
            para.splices.clear();
            para.words = words;
            self.project = Some(project);
            self.rebuild_timeline();
            self.save_project_async();
            self.status = VoiceStatus::Ready;
            self.burst_after_use(take_id);
            return;
        }
        let Some(region) = self.retake_regions.iter().find(|&&(p, _)| p == para_idx).map(|&(_, r)| r) else {
            self.notice = Some(crate::i18n::tr!("Retake first.", "Önce yeniden çekin.").into());
            return;
        };
        let Some(para_no) = project.paragraphs.iter().position(|p| p.index == para_idx) else { return };
        let (old_audio, new_audio, take, new_words) = {
            let para = &project.paragraphs[para_no];
            let Some(take) = para.takes.iter().find(|t| t.id == take_id).cloned() else {
                self.notice = Some(crate::i18n::tr!("Pick a take first.", "Önce bir çekim seçin.").into());
                return;
            };
            let dir = self.deps.projects_dir.join(&project.name).join(TAKE_PREFIX);
            let load = |f: &str| audio::decode(&dir.join(f)).unwrap_or(Audio { samples: vec![], rate: 24_000 });
            let Some(base) = para.takes.get(para.base_take) else { return };
            (load(&base.file), load(&take.file), take.clone(), take.words.clone())
        };
        let sp = {
            let para = &project.paragraphs[para_no];
            plan_splice(para, &old_audio, &take, &new_audio, &new_words, region)
        };
        self.history.push(project.clone());
        project.paragraphs[para_no].splices.push(sp);
        self.project = Some(project);
        self.rebuild_timeline();
        self.save_project_async();
        self.status = VoiceStatus::Ready;
    }

    /// After a burst take is used: log the pick, record the change for A/B and move to the next
    /// word.
    fn burst_after_use(&mut self, take_id: u32) {
        let Some(pick) = self.burst_walk.as_ref().and_then(|w| w.current()).cloned() else { return };
        if self.log_picks
            && let Some(project) = self.project.as_ref()
        {
            autofix::log_pick(
                &self.deps.picks_dir,
                project,
                &self.deps.projects_dir,
                &pick,
                autofix::PickChoice::Take(take_id),
            );
        }
        let local = self
            .project
            .as_ref()
            .and_then(|p| p.paragraphs.iter().find(|p| p.index == pick.para))
            .map(|p| p.takes.iter().find(|t| t.id == take_id))
            .and_then(|t| {
                let key = autofix::norm(&pick.word);
                t.as_ref().and_then(|take| {
                    let mut seen = 0;
                    for (i, w) in take.words.iter().enumerate() {
                        if autofix::norm(&w.text) == key {
                            if seen == pick.occurrence {
                                return Some((i, w.start, w.end));
                            }
                            seen += 1;
                        }
                    }
                    None
                })
            });
        let Some((new_local, start, end)) = local else {
            self.burst_advance();
            return;
        };
        let new_p = pick.score(take_id).unwrap_or(pick.old_p);
        self.autofix_changes.push(BurstChange {
            para: pick.para,
            local: new_local,
            before_local: pick.local,
            word: pick.word.clone(),
            before_take: pick.before_take,
            after_take: take_id,
            before_words: pick.before_words.clone(),
            old_p: pick.old_p,
            new_p,
            start,
            end,
        });
        let word = pick.word.clone();
        self.notice = Some(crate::i18n::trf!(
            "Took the {new_p:.2} take for {word}.",
            "{word} için {new_p:.2} çekimi kullanıldı."
        ));
        self.burst_advance();
    }

    /// Open the "say it as" field for timeline word `i`. The field shows the script
    /// word, because the fix must name the word as the script writes it.
    pub fn fix_word(&mut self, i: usize) {
        let Some(w) = self.timeline.as_ref().and_then(|t| t.words.get(i)).cloned() else { return };
        let shown = self.project.as_ref().and_then(|p| script_word_at(p, i)).unwrap_or(w.text.clone());
        let mut field = TextEdit::new(shown);
        (field.anchor, field.focus) = (0, field.text.len());
        field.focused = true;
        self.fix_word = Some(FixWord { index: i, field });
        self.term_suggest = None;
    }

    pub fn cancel_fix(&mut self) {
        self.fix_word = None;
    }

    /// Add the respell and retake the word's paragraph.
    pub fn retake_word(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let (Some(fix), Some(project)) = (self.fix_word.take(), self.project.clone()) else { return };
        let Some(word) = self.timeline.as_ref().and_then(|t| t.words.get(fix.index)).cloned() else { return };
        let new_text = fix.field.text.trim().to_string();
        if new_text.is_empty() {
            return;
        }
        // Key the fix on the script word. Whisper writes what it heard, and a misheard
        // word ("invinciblada") is not in the script, so a fix keyed on it does nothing.
        // The engine cleans both words like the script text (case, apostrophes).
        let key = script_word_at(&project, fix.index).unwrap_or_else(|| word.text.clone());
        let mut project = project;
        project.terms.respell.push((key, new_text));
        self.adv_respell = TextEdit::new(
            project.terms.respell.iter().map(|(o, n)| format!("{o}={n}")).collect::<Vec<_>>().join(", "),
        );
        self.project = Some(project);
        self.save_project_async();
        // The word's paragraph, in paragraph time.
        let Some((para, region)) = self.word_region(&word) else { return };
        self.retake_regions = vec![(para, region)];
        self.stretch = None;
        self.start_retakes(engine, settings, store, force_cpu, self.retake_regions.clone(), 3, None);
    }

    /// The paragraph and the word's span in paragraph time.
    fn word_region(&self, word: &Word) -> Option<(usize, (f64, f64))> {
        let project = self.project.as_ref()?;
        for (para, &(_, start)) in project.paragraphs.iter().zip(self.para_starts.iter()) {
            let len = para.words.last().map(|w| w.end).unwrap_or(0.0);
            if word.start >= start && word.start < start + len {
                let local = ((word.start - start).max(0.0), (word.end - start).max(0.0));
                return Some((para.index, local));
            }
        }
        // Fallback: the first paragraph, with the timeline times as they are.
        project.paragraphs.first().map(|p| (p.index, (word.start, word.end)))
    }

    /// Render six takes of the word's paragraph and score the word in each one.
    ///
    /// The inpaint path does the same work in place when it can: four takes of the word's span
    /// with every other token of the take kept. The paragraph retake stays the fallback, and
    /// the notice says why.
    pub fn fix_stretch(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let (Some(fix), Some(project)) = (self.fix_word.take(), self.project.clone()) else { return };
        let Some(word) = self.timeline.as_ref().and_then(|t| t.words.get(fix.index)).cloned() else { return };
        // The score compares the script word with what Whisper hears in each take.
        let key = script_word_at(&project, fix.index).unwrap_or_else(|| word.text.clone());
        match self.inpaint_plan(fix.index) {
            Ok(plan) => self.start_inpaint(engine, settings, store, force_cpu, plan, key, INPAINT_TAKES),
            Err(why) => {
                let Some((para, region)) = self.word_region(&word) else { return };
                self.retake_regions = vec![(para, region)];
                self.stretch = None;
                self.full_take = None;
                self.notice = Some(why);
                self.start_retakes(engine, settings, store, force_cpu, self.retake_regions.clone(), 6, Some(key));
            }
        }
    }

    /// "Redo word": render the word's span again on the inpaint path.
    ///
    /// Every other token of the take stays as it was, so the take keeps its other words. Four
    /// seeds come back scored, and the best one is picked for "Use this take".
    pub fn redo_word(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let (Some(fix), Some(project)) = (self.fix_word.take(), self.project.clone()) else { return };
        let Some(word) = self.timeline.as_ref().and_then(|t| t.words.get(fix.index)).cloned() else { return };
        let key = script_word_at(&project, fix.index).unwrap_or_else(|| word.text.clone());
        match self.inpaint_plan(fix.index) {
            Ok(plan) => self.start_inpaint(engine, settings, store, force_cpu, plan, key, INPAINT_TAKES),
            Err(why) => self.notice = Some(why),
        }
    }

    /// The burst words of the open project. Cheap: the mel front end runs on the CPU.
    pub fn refresh_bursts(&mut self) {
        self.bursts = match &self.project {
            Some(project) => autofix::detect_project(project, &self.deps.projects_dir),
            None => Vec::new(),
        };
    }

    /// The waveform marks of the burst words.
    pub fn burst_marks(&self) -> Vec<(usize, crate::waveform::Mark)> {
        self.bursts.iter().map(|b| (b.index, crate::waveform::Mark::Burst)).collect()
    }

    /// Fix every flagged word of the open project.
    pub fn fix_all_bursts(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let Some(project) = self.project.clone() else {
            self.notice = Some(crate::i18n::tr!("Generate first.", "Önce üretin.").into());
            return;
        };
        let targets = Target::for_flags(&project, &self.bursts);
        if targets.is_empty() {
            self.notice = Some(crate::i18n::tr!("No burst word on this take.", "Bu çekimde patlamalı sözcük yok.").into());
            return;
        }
        self.burst_walk = None;
        self.burst_merge = false;
        self.start_autofix(engine, settings, store, force_cpu, targets, true, autofix::CANDIDATE_SEEDS);
    }

    /// Fix one timeline word with the burst loop. The word menu uses this.
    pub fn fix_burst_word(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
        index: usize,
    ) {
        if self.is_busy() {
            return;
        }
        let Some(project) = self.project.clone() else { return };
        let Some(target) = Target::for_timeline(&project, index) else {
            self.notice = Some(crate::i18n::tr!("Click a word in the timeline first.", "Önce zaman çizelgesinde bir sözcüğe tıklayın.").into());
            return;
        };
        self.burst_walk = None;
        self.burst_merge = false;
        self.start_autofix(engine, settings, store, force_cpu, vec![target], true, autofix::CANDIDATE_SEEDS);
    }

    /// The automatic mode: fix every flagged word that passes the strong rule.
    pub fn auto_fix_bursts(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let Some(project) = self.project.clone() else { return };
        let targets = Target::for_flags(&project, &self.bursts);
        if targets.is_empty() {
            return;
        }
        self.burst_walk = None;
        self.burst_merge = false;
        self.start_autofix(engine, settings, store, force_cpu, targets, false, autofix::CANDIDATE_SEEDS);
    }

    /// The burst picker: the word in focus.
    pub fn burst_current(&self) -> Option<&crate::voice::autofix::BurstPick> {
        self.burst_walk.as_ref().and_then(|w| w.current())
    }

    /// Put the picker on its current word and pick the best take.
    fn show_burst_step(&mut self) {
        let Some((step, count, pick)) = self
            .burst_walk
            .as_ref()
            .and_then(|w| w.current().map(|p| (w.step, w.picks.len(), p.clone())))
        else {
            self.burst_walk = None;
            return;
        };
        self.active_para = Some(pick.para);
        self.picked_take = pick.best();
        self.full_take = Some(pick.para);
        self.status = VoiceStatus::Ready;
        let (n, word) = (step + 1, pick.word.clone());
        self.notice = Some(crate::i18n::trf!(
            "Burst {n} of {count}: {word}. The takes are scored; listen and pick one.",
            "Patlama {n}/{count}: {word}. Çekimler puanlandı; dinleyip birini seçin."
        ));
    }

    /// Apply the picked take of the current burst word, then move to the next word.
    pub fn burst_use(&mut self) {
        if self.picked_take.is_none() {
            self.notice = Some(crate::i18n::tr!("Pick a take first.", "Önce bir çekim seçin.").into());
            return;
        }
        self.use_take();
    }

    /// Leave the current burst word as it is and move to the next one.
    pub fn burst_skip(&mut self) {
        if self.log_picks
            && let Some(project) = self.project.as_ref()
            && let Some(pick) = self.burst_walk.as_ref().and_then(|w| w.current()).cloned()
        {
            autofix::log_pick(&self.deps.picks_dir, project, &self.deps.projects_dir, &pick, autofix::PickChoice::Skip);
        }
        self.burst_advance();
    }

    /// Leave the picker. The takes stay in the project.
    pub fn burst_close(&mut self) {
        self.burst_walk = None;
        self.full_take = None;
        self.picked_take = None;
        self.refresh_bursts();
    }

    fn burst_advance(&mut self) {
        let Some(walk) = self.burst_walk.as_mut() else { return };
        walk.step += 1;
        if walk.step >= walk.picks.len() {
            self.burst_walk = None;
            self.full_take = None;
            self.picked_take = None;
            self.refresh_bursts();
            self.notice = Some(crate::i18n::tr!("The burst words are done.", "Patlama sözcükleri bitti.").into());
        } else {
            self.show_burst_step();
        }
    }

    /// Three more takes for the word in focus.
    pub fn burst_try_more(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
    ) {
        if self.is_busy() {
            return;
        }
        let Some((pick, group)) = self.burst_walk.as_ref().and_then(|w| {
            w.current().map(|p| (p.clone(), w.picks.get(w.step).map(|p| p.candidates.len() / 3).unwrap_or(0)))
        }) else {
            return;
        };
        let Some(project) = self.project.clone() else { return };
        let index = timeline_index(&project, pick.para, pick.local);
        let Some(target) = index.and_then(|i| Target::for_timeline(&project, i)) else { return };
        self.burst_merge = true;
        self.start_autofix(engine, settings, store, force_cpu, vec![target], true, autofix::more_seeds(group));
    }

    /// The current word in focus, for the panel.
    pub fn burst_heading(&self) -> Option<(usize, usize, crate::voice::autofix::BurstPick)> {
        let walk = self.burst_walk.as_ref()?;
        walk.current().map(|p| (walk.step + 1, walk.picks.len(), p.clone()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_autofix(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
        targets: Vec<Target>,
        pick: bool,
        seeds: [u64; 3],
    ) {
        self.pending = None;
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.status = VoiceStatus::StartingEngine;
            self.pending = Some(PendingAction::Autofix { targets, pick, seeds });
            return;
        };
        let Some(project) = self.project.clone() else { return };
        let wanted = jeuvoice_core::preset::canonical_preset_name(&project.preset);
        let Some(preset) = self.presets.iter().find(|p| p.name == wanted).cloned().or_else(|| {
            self.presets.iter().find(|p| p.name == self.preset_name).cloned()
        }) else {
            self.status = VoiceStatus::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
            return;
        };
        let preset_dir = self.deps.presets_dir.join(&preset.name);
        let ref_audio = preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let ref_prompt = preset.ref_prompt.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let mut project = project;
        if let Err(e) = self.read_advanced(&mut project) {
            self.notice = Some(e);
            return;
        }
        self.project = Some(project.clone());
        self.save_project_async();
        let transcriber = self.deps.transcriber.clone();
        let projects_dir = self.deps.projects_dir.clone();
        let language = settings.whisper_language.clone();
        let use_gpu = settings.use_gpu && !force_cpu;
        self.log_picks = settings.burst_save_picks;
        let worker_settings = settings.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        self.autofix_cancel = cancel.clone();
        self.autofix_job = None;
        self.autofix_stats = None;
        self.autofixing = true;
        self.fix_word = None;
        self.picked_take = None;
        self.full_take = None;
        self.active_para = targets.first().map(|t| t.para);
        self.status = VoiceStatus::Working(
            if pick {
                crate::i18n::tr!("Rendering three burst takes…", "Üç patlama çekimi üretiliyor…")
            } else {
                crate::i18n::tr!("Fixing the bursts…", "Patlamalar düzeltiliyor…")
            }
            .into(),
        );
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        let say = move |e: AutofixEvent| {
            let event = match e {
                AutofixEvent::Progress(m) => VoiceEvent::Progress(m),
                AutofixEvent::Job(job) => VoiceEvent::Job(job),
                AutofixEvent::Done { project, changes, picks, stats, stopped } => {
                    VoiceEvent::AutofixDone { project, changes, picks, stats, stopped }
                }
                AutofixEvent::Failed(e) => VoiceEvent::Failed(e),
            };
            let _ = events_tx.send(event);
            wake();
        };
        std::thread::spawn(move || {
            autofix::run(
                api,
                transcriber,
                preset,
                store,
                worker_settings,
                ref_audio,
                ref_prompt,
                project,
                projects_dir,
                language,
                use_gpu,
                targets,
                seeds,
                pick,
                cancel,
                say,
            );
        });
    }

    /// Stop the autofix run at the next safe point and the engine job in hand.
    pub fn cancel_autofix(&mut self, engine: &mut EngineService) {
        if !self.autofixing {
            return;
        }
        self.autofix_cancel.store(true, Ordering::SeqCst);
        if let Some(job) = &self.autofix_job
            && let Some(api) = self.engine_api.clone().or_else(|| engine.api())
        {
            let _ = api.cancel(job);
        }
        self.status = VoiceStatus::Working(crate::i18n::tr!("Stopping the fix…", "Düzeltme durduruluyor…").into());
    }

    /// Put back the paragraph take from before change `i`.
    pub fn revert_burst(&mut self, i: usize) {
        let Some(change) = self.autofix_changes.get(i).cloned() else { return };
        let Some(mut project) = self.project.clone() else { return };
        let Some(para_no) = project.paragraphs.iter().position(|p| p.index == change.para) else { return };
        let Some(take_no) = project.paragraphs[para_no].takes.iter().position(|t| t.id == change.before_take) else { return };
        self.history.push(project.clone());
        {
            let para = &mut project.paragraphs[para_no];
            para.base_take = take_no;
            para.words = change.before_words.clone();
            para.splices.clear();
        }
        self.project = Some(project);
        self.autofix_changes.remove(i);
        self.rebuild_timeline();
        self.save_project_async();
        self.status = VoiceStatus::Ready;
        let word = change.word.clone();
        self.notice = Some(crate::i18n::trf!("Put the word {word} back.", "{word} sözcüğü geri kondu."));
    }

    /// Play the take before or after change `i`, starting at the changed word.
    pub fn play_burst_ab(&mut self, i: usize, before: bool, player: &mut SharedPlayer) {
        let Some(change) = self.autofix_changes.get(i).cloned() else { return };
        let Some(project) = &self.project else { return };
        let Some(para) = project.paragraphs.iter().find(|p| p.index == change.para) else { return };
        let take_id = if before { change.before_take } else { change.after_take };
        let Some(take) = para.takes.iter().find(|t| t.id == take_id) else { return };
        let path = self.deps.projects_dir.join(&project.name).join(TAKE_PREFIX).join(&take.file);
        let Ok(audio) = audio::decode(&path) else {
            self.notice = Some(crate::i18n::tr!("The take could not be played.", "Çekim çalınamadı.").into());
            return;
        };
        let (start, end) = if before {
            change.before_words.get(change.before_local).map(|w| (w.start, w.end)).unwrap_or((change.start, change.end))
        } else {
            (change.start, change.end)
        };
        let rate = audio.rate as f64;
        let a = (((start - 0.25).max(0.0)) * rate) as usize;
        let b = (((end + 0.25) * rate) as usize).min(audio.samples.len());
        let samples = audio.samples[a.min(b)..b].to_vec();
        self.timeline_in_player = false;
        player.load(PlayerOwner::Voice, Audio { samples, rate: audio.rate });
        if let Some(pb) = player.player(PlayerOwner::Voice) {
            pb.seek(0.0);
            pb.play();
            // The burst sounds through the same player: the bar shows Pause.
            self.transport = VoiceTransport::Playing;
            self.was_playing = true;
        }
    }

    /// The inpaint plan of timeline word `i`: the span words, the frame span and the take WAV.
    ///
    /// The plan fails in plain words when the timeline has no take or no word times, so the
    /// caller can fall back to the paragraph retake.
    pub fn inpaint_plan(&self, i: usize) -> Result<InpaintPlan, String> {        let project = self.project.as_ref().ok_or_else(|| crate::i18n::tr!("Open a project first.", "Önce bir proje açın.").to_string())?;
        let (para_no, local) = para_word_at(project, i).ok_or_else(|| {
            crate::i18n::tr!("Click a word in the timeline first.", "Önce zaman çizelgesinde bir sözcüğe tıklayın.").to_string()
        })?;
        let para = project.paragraphs.iter().find(|p| p.index == para_no).ok_or_else(|| {
            crate::i18n::tr!("The paragraph of the word is not in the project.", "Sözcüğün paragrafı projede yok.").to_string()
        })?;
        let take = para.takes.get(para.base_take).ok_or_else(|| {
            crate::i18n::tr!(
                "This paragraph has no take to fix a word in. Generate first.",
                "Bu paragrafta düzeltilecek çekim yok. Önce üretin."
            )
            .to_string()
        })?;
        let path = self.deps.projects_dir.join(&project.name).join(TAKE_PREFIX).join(&take.file);
        let audio = audio::decode(&path).map_err(|e| crate::core_text::audio_error(&e))?;
        if audio.rate != 24_000 {
            return Err(crate::i18n::tr!(
                "The take is not a 24 kHz render, so a word cannot be fixed in place.",
                "Çekim 24 kHz değil, bu yüzden sözcük yerinde düzeltilemez."
            )
            .to_string());
        }
        let seconds = audio.samples.len() as f64 / f64::from(audio.rate.max(1));
        let pause = project.render.pause.max(0.0);
        let Some(word) = para.words.get(local) else {
            return Err(crate::i18n::tr!(
                "The word has no time in the take. Transcribe it again.",
                "Sözcüğün çekimde zamanı yok. Yeniden yazıya dökün."
            )
            .to_string());
        };

        // The take keeps its parts, so the fix renders the part that holds the word again and
        // every other part comes back unchanged.
        if let Some(parts) = take_parts::load(&path)
            && let Some(at) = parts.part_at(word.start)
            && let Some((start_s, end_s)) = parts.span_seconds(at)
            && let Some(tokens) = take_parts::tokens_path(&path, &parts.parts[at])
            && let Ok(known) = token_file::read(&tokens)
        {
            // The words of the part, and the clicked one among them.
            let mut part_words = Vec::new();
            let mut clicked = None;
            for (k, w) in para.words.iter().enumerate() {
                if w.start + 1e-6 >= start_s && w.start < end_s {
                    if k == local {
                        clicked = Some(part_words.len());
                    }
                    part_words.push(TimedWord { text: w.text.clone(), start: w.start - start_s, end: w.end - start_s });
                }
            }
            if let Some(clicked) = clicked
                && let Some(pick) = pick_span(&part_words, clicked, known.len, PAD_S)
            {
                let part = &parts.parts[at];
                let window = context_window(&part_words, pick.frames.clone(), known.len, PAD_S, CONTEXT_S);
                let span_part = &parts.parts[at];
                let a = span_part.offset.min(audio.samples.len());
                let b = (span_part.offset + span_part.samples).min(audio.samples.len());
                return Ok(InpaintPlan {
                    para: para_no,
                    take: path,
                    span: (pick.frames.start, pick.frames.end),
                    new_frames: pick.new_frames,
                    tail: pick.tail,
                    region: (0.0, seconds),
                    text: part.text.clone(),
                    language: part.language.clone(),
                    part_index: part.index,
                    tokens: Some(tokens),
                    parts: Some((parts, at)),
                    pause,
                    window: Some((window.start, window.end)),
                    part_samples: audio.samples[a..b].to_vec(),
                });
            }
        }

        // An old take has no part tokens: the engine encodes the whole WAV. The log line says
        // which take took this path.
        eprintln!(
            "the take {} has no part tokens: the whole WAV is encoded for the word fix",
            path.display()
        );
        let frames = take_frames(audio.samples.len());
        if frames == 0 {
            return Err(crate::i18n::tr!("The take is too short to fix one word.", "Çekim tek sözcüğü düzeltmek için çok kısa.").to_string());
        }
        let words: Vec<TimedWord> = para.words.iter().map(|w| TimedWord { text: w.text.clone(), start: w.start, end: w.end }).collect();
        let pick = pick_span(&words, local, frames, PAD_S).ok_or_else(|| {
            crate::i18n::tr!(
                "The word has no time in the take. Transcribe it again.",
                "Sözcüğün çekimde zamanı yok. Yeniden yazıya dökün."
            )
            .to_string()
        })?;
        let language = take.parts.first().map(|p| p.language.clone()).unwrap_or_else(|| "tr".into());
        let part_index = take.parts.first().map(|p| p.index).unwrap_or(1);
        Ok(InpaintPlan {
            para: para_no,
            take: path,
            span: (pick.frames.start, pick.frames.end),
            new_frames: pick.new_frames,
            tail: pick.tail,
            region: (0.0, seconds),
            text: para.text.clone(),
            language,
            part_index,
            tokens: None,
            parts: None,
            pause,
            window: None,
            part_samples: Vec::new(),
        })
    }

    /// Start `count` inpaint takes of `plan`, scored on `word`.
    ///
    /// The setup is the retake setup: the encoder goes first, then the model. The engine takes
    /// the take's tokens and renders only the span.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start_inpaint(
        &mut self,
        engine: &mut EngineService,
        settings: &Settings,
        store: Arc<dyn TokenStore>,
        force_cpu: bool,
        plan: InpaintPlan,
        word: String,
        count: usize,
    ) {
        self.pending = None;
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.status = VoiceStatus::StartingEngine;
            self.pending = Some(PendingAction::Inpaint { plan, word, count });
            return;
        };
        let Some(project) = self.project.clone() else { return };
        let wanted = jeuvoice_core::preset::canonical_preset_name(&project.preset);
        let Some(preset) = self.presets.iter().find(|p| p.name == wanted).cloned().or_else(|| {
            self.presets.iter().find(|p| p.name == self.preset_name).cloned()
        }) else {
            self.status = VoiceStatus::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
            return;
        };
        let preset_dir = self.deps.presets_dir.join(&preset.name);
        let ref_audio = preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let ref_prompt = preset.ref_prompt.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
        let mut project = project;
        if let Err(e) = self.read_advanced(&mut project) {
            self.notice = Some(e);
            return;
        }
        self.project = Some(project.clone());
        self.save_project_async();
        let transcriber = self.deps.transcriber.clone();
        let projects_dir = self.deps.projects_dir.clone();
        let language = settings.whisper_language.clone();
        let use_gpu = settings.use_gpu && !force_cpu;
        let worker_settings = settings.clone();
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        let say = move |e: VoiceEvent| {
            let _ = events_tx.send(e);
            wake();
        };
        self.status = VoiceStatus::Working(crate::i18n::tr!("Redoing the word…", "Sözcük yeniden üretiliyor…").into());
        self.active_para = Some(plan.para);
        // The result replaces the whole part, so the region is the whole take.
        self.retake_regions = vec![(plan.para, plan.region)];
        self.stretch = None;
        self.full_take = None;
        std::thread::spawn(move || {
            run_inpaint_takes(
                api,
                transcriber,
                preset,
                store,
                worker_settings,
                ref_audio,
                ref_prompt,
                project,
                projects_dir,
                plan,
                language,
                use_gpu,
                count,
                word,
                say,
            );
        });
    }

    /// Click a word: play from it, and offer the English-terms hint for foreign words.
    pub fn select_word(&mut self, i: usize) {
        self.seek_word(i);
        self.term_suggest = self
            .timeline
            .as_ref()
            .and_then(|t| t.words.get(i))
            .filter(|w| looks_foreign(&w.text))
            .map(|_| i);
    }

    /// Add the suggested word to the project English terms.
    pub fn add_en_term(&mut self) {
        let Some(i) = self.term_suggest.take() else { return };
        let Some(project) = self.project.clone() else { return };
        let Some(word) = self.timeline.as_ref().and_then(|t| t.words.get(i)).map(|w| w.text.to_lowercase()) else { return };
        let mut project = project;
        if !project.terms.en.iter().any(|e| e == &word) {
            project.terms.en.push(word.clone());
        }
        self.adv_en = TextEdit::new(project.terms.en.join(", "));
        self.project = Some(project);
        self.save_project_async();
        self.notice = Some(crate::i18n::trf!("Added {word} to English terms.", "{word} İngilizce terimlere eklendi."));
    }

    /// Add or replace a user dictionary entry and save the project.
    ///
    /// Matching is case-insensitive: `Beethoven` replaces an older `beethoven` entry. The
    /// written script never changes; only the text sent to the engine does.
    pub fn pron_accept(&mut self, word: &str, spoken: &str) {
        let word = word.trim();
        let spoken = spoken.trim();
        if word.is_empty() || spoken.is_empty() {
            return;
        }
        let low = jeuvoice_core::turkish::tr_lower(word);
        if let Some(entry) = self.pronounce.iter_mut().find(|(w, _)| jeuvoice_core::turkish::tr_lower(w) == low) {
            entry.1 = spoken.to_string();
        } else {
            self.pronounce.push((word.to_string(), spoken.to_string()));
        }
        self.pron_editing = None;
        self.pron_word = TextEdit::new("");
        self.pron_say = TextEdit::new("");
        self.sync_pron_to_project();
        self.notice = Some(crate::i18n::tr!(
            "Pronunciation saved. Generate again to hear it.",
            "Okunuş kaydedildi. Duymak için yeniden üretin."
        ).into());
    }

    /// Start editing dictionary entry `index` in the form.
    pub fn pron_begin_edit(&mut self, index: usize) {
        let Some((word, spoken)) = self.pronounce.get(index).cloned() else { return };
        let mut word_field = TextEdit::new(word);
        let mut say_field = TextEdit::new(spoken);
        word_field.focused = true;
        say_field.focused = false;
        self.pron_word = word_field;
        self.pron_say = say_field;
        self.pron_editing = Some(index);
    }

    /// Save the form: replace the edited entry, or add a new one.
    pub fn pron_save_form(&mut self) {
        let word = self.pron_word.text.trim().to_string();
        let spoken = self.pron_say.text.trim().to_string();
        if word.is_empty() || spoken.is_empty() {
            return;
        }
        if let Some(index) = self.pron_editing.take() {
            let low = jeuvoice_core::turkish::tr_lower(&word);
            if let Some(entry) = self.pronounce.get_mut(index) {
                entry.0 = word;
                entry.1 = spoken;
            }
            // A renamed entry must not leave a duplicate behind.
            let mut first = true;
            self.pronounce.retain(|(w, _)| {
                let keep = first || jeuvoice_core::turkish::tr_lower(w) != low;
                first = false;
                keep
            });
            self.pron_word = TextEdit::new("");
            self.pron_say = TextEdit::new("");
            self.sync_pron_to_project();
        } else {
            self.pron_accept(&word, &spoken);
        }
    }

    pub fn pron_cancel_edit(&mut self) {
        self.pron_editing = None;
        self.pron_word = TextEdit::new("");
        self.pron_say = TextEdit::new("");
    }

    /// Remove dictionary entry `index`.
    pub fn pron_remove(&mut self, index: usize) {
        if index >= self.pronounce.len() {
            return;
        }
        self.pronounce.remove(index);
        self.pron_editing = None;
        self.pron_word = TextEdit::new("");
        self.pron_say = TextEdit::new("");
        self.sync_pron_to_project();
        self.notice = Some(crate::i18n::tr!(
            "Pronunciation removed. Generate again to hear it.",
            "Okunuş kaldırıldı. Duymak için yeniden üretin."
        ).into());
    }

    /// Write the tab's dictionary into the open project and save it.
    fn sync_pron_to_project(&mut self) {
        if let Some(project) = self.project.as_mut() {
            project.terms.pronounce = self.pronounce.clone();
        }
        self.save_project_async();
    }

    pub fn undo(&mut self) {
        let Some(project) = self.project.clone() else { return };
        if let Some(prev) = self.history.undo(project) {
            self.project = Some(prev);
            self.rebuild_timeline();
            self.save_project_async();
            self.status = VoiceStatus::Ready;
        }
    }

    pub fn redo(&mut self) {
        let Some(project) = self.project.clone() else { return };
        if let Some(next) = self.history.redo(project) {
            self.project = Some(next);
            self.rebuild_timeline();
            self.save_project_async();
            self.status = VoiceStatus::Ready;
        }
    }

    /// Fill the Advanced fields from the open project (or defaults).
    pub fn sync_advanced_fields(&mut self) {
        let (render, terms) = self
            .project
            .as_ref()
            .map(|p| (p.render.clone(), p.terms.clone()))
            .unwrap_or_else(|| (RenderSettings::default(), default_terms()));
        self.adv_guidance = TextEdit::new(render.guidance.to_string());
        self.adv_seed = TextEdit::new(render.base_seed.to_string());
        self.adv_pause = TextEdit::new(render.pause.to_string());
        self.adv_para_pause = TextEdit::new(render.para_pause.to_string());
        self.adv_tr_rule = render.tr_rule;
        self.adv_en = TextEdit::new(terms.en.join(", "));
        self.adv_quote = TextEdit::new(terms.quote.join(", "));
        self.adv_respell = TextEdit::new(
            terms.respell.iter().map(|(o, n)| format!("{o}={n}")).collect::<Vec<_>>().join(", "),
        );
        self.sync_para_override_fields();
    }

    fn sync_para_override_fields(&mut self) {
        let para = self.panel_para();
        let ov = para.and_then(|p| self.project.as_ref()?.render.overrides.get(&p)).cloned().unwrap_or_default();
        self.adv_para_guidance = TextEdit::new(ov.guidance.map(|g| g.to_string()).unwrap_or_default());
        self.adv_para_seed = TextEdit::new(ov.seed.map(|s| s.to_string()).unwrap_or_default());
    }

    /// Read the Advanced panel into the project. Plain errors, nothing applied on error.
    pub fn apply_advanced(&mut self) {
        let Some(mut project) = self.project.clone() else {
            self.notice = Some(crate::i18n::tr!("Open a project first.", "Önce bir proje açın.").into());
            return;
        };
        if let Err(e) = self.read_advanced(&mut project) {
            self.notice = Some(e);
            return;
        }
        self.project = Some(project);
        self.save_project_async();
        self.notice = Some(crate::i18n::tr!("Advanced settings saved.", "Gelişmiş ayarlar kaydedildi.").into());
    }

    /// Read the Advanced panel into `project` (retakes and Generate share this).
    fn read_advanced(&self, project: &mut Project) -> Result<(), String> {
        let guidance: f32 =
            self.adv_guidance.text.trim().parse().map_err(|_| crate::i18n::tr!("Guidance must be a number.", "Yönlendirme bir sayı olmalı.").to_string())?;
        let base_seed: u64 =
            self.adv_seed.text.trim().parse().map_err(|_| crate::i18n::tr!("The base seed must be a whole number.", "Temel tohum bir tam sayı olmalı.").to_string())?;
        let pause: f64 = self.adv_pause.text.trim().parse().map_err(|_| crate::i18n::tr!("Pause must be a number.", "Duraklama bir sayı olmalı.").to_string())?;
        let para_pause: f64 =
            self.adv_para_pause.text.trim().parse().map_err(|_| crate::i18n::tr!("Paragraph pause must be a number.", "Paragraf duraklaması bir sayı olmalı.").to_string())?;
        project.render.guidance = guidance;
        project.render.base_seed = base_seed;
        project.render.pause = pause.max(0.0);
        project.render.para_pause = para_pause.max(0.0);
        project.render.tr_rule = self.adv_tr_rule;
        project.terms.en = split_list(&self.adv_en.text);
        project.terms.quote = split_list(&self.adv_quote.text);
        project.terms.respell = split_respell(&self.adv_respell.text);
        project.terms.pronounce = self.pronounce.clone();
        if let Some(para) = self.panel_para() {
            let guidance = parse_opt::<f32>(&self.adv_para_guidance.text)
                .map_err(|_| crate::i18n::tr!("Paragraph guidance must be a number or empty.", "Paragraf yönlendirmesi bir sayı ya da boş olmalı.").to_string())?;
            let seed = parse_opt::<u64>(&self.adv_para_seed.text)
                .map_err(|_| crate::i18n::tr!("Paragraph seed must be a whole number or empty.", "Paragraf tohumu bir tam sayı ya da boş olmalı.").to_string())?;
            if guidance.is_none() && seed.is_none() {
                project.render.overrides.remove(&para);
            } else {
                project.render.overrides.insert(para, jeuvoice_core::project::ParaOverride { guidance, seed });
            }
        }
        Ok(())
    }

    /// Ask where to save the timeline as a 24 kHz 16-bit WAV.
    pub fn export_wav(&mut self, tx: &mut Tx) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let options = FileDialogOptions {
            title: crate::i18n::tr!("Export WAV", "WAV dışa aktar").into(),
            directory: Some(dir),
            file_name: Some(format!("{}.wav", project.name)),
            ..Default::default()
        }
        .filter(crate::i18n::tr!("WAV audio", "WAV ses"), &["wav"]);
        tx.save_file(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(to)) => s.voice.write_wav(to),
            Ok(None) => {}
            Err(e) => s.voice.notice = Some(crate::i18n::trf!("The Save window could not open: {e}", "Kaydet penceresi açılamadı: {e}")),
        });
    }

    fn write_wav(&mut self, to: PathBuf) {
        let Some(t) = &self.timeline else { return };
        let (audio, name) = (t.audio.clone(), to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            let _ = events_tx.send(VoiceEvent::Notice(match write_wav_16(&to, &audio) {
                Ok(()) => crate::i18n::trf!("Saved {name}.", "{name} kaydedildi."),
                Err(e) => crate::i18n::trf!("{name} could not be saved: {e}", "{name} kaydedilemedi: {e}"),
            }));
            wake();
        });
    }

    /// Ask where to save the timeline words as SRT.
    pub fn export_srt(&mut self, tx: &mut Tx) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let options = FileDialogOptions {
            title: crate::i18n::tr!("Export SRT", "SRT dışa aktar").into(),
            directory: Some(dir),
            file_name: Some(format!("{}.srt", project.name)),
            ..Default::default()
        }
        .filter(crate::i18n::tr!("SRT subtitles", "SRT altyazı"), &["srt"]);
        tx.save_file(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(to)) => s.voice.write_srt(to),
            Ok(None) => {}
            Err(e) => s.voice.notice = Some(crate::i18n::trf!("The Save window could not open: {e}", "Kaydet penceresi açılamadı: {e}")),
        });
    }

    fn write_srt(&mut self, to: PathBuf) {
        let Some(t) = self.transcript() else { return };
        let text = to_srt(&t);
        let name = to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            let _ = events_tx.send(VoiceEvent::Notice(match std::fs::write(&to, text) {
                Ok(()) => crate::i18n::trf!("Saved {name}.", "{name} kaydedildi."),
                Err(e) => crate::i18n::trf!("{name} could not be saved: {e}", "{name} kaydedilemedi: {e}"),
            }));
            wake();
        });
    }

    /// What the play bar shows: Play, Pause or Resume.
    pub fn transport(&self) -> VoiceTransport {
        self.transport
    }

    /// How long the timeline runs, in seconds.
    pub fn duration(&self) -> f64 {
        self.timeline.as_ref().map_or(0.0, |t| t.duration)
    }

    /// Whether a timeline with sound is ready to play.
    pub fn can_play(&self) -> bool {
        self.timeline.as_ref().is_some_and(|t| !t.audio.samples.is_empty())
    }

    pub fn toggle_play(&mut self, player: &mut SharedPlayer) {
        if !self.can_play() {
            return;
        }
        if self.transport == VoiceTransport::Playing {
            if player.owner() == Some(PlayerOwner::Voice)
                && let Some(pb) = player.player(PlayerOwner::Voice)
            {
                pb.pause();
            }
            self.transport = VoiceTransport::Paused;
            return;
        }
        // Generate stores the timeline but does not load it into the shared
        // player. Take the player here too: Transcribe may still own it.
        if !self.timeline_in_player || player.owner() != Some(PlayerOwner::Voice) {
            let audio = self.timeline.as_ref().expect("checked above").audio.clone();
            player.load(PlayerOwner::Voice, audio);
            // A failed device leaves no playback; try again on the next press.
            self.timeline_in_player = player.player(PlayerOwner::Voice).is_some();
        }
        // From a stopped bar or the end, Play starts over; Resume keeps the place.
        let duration = self.duration();
        let at = if self.transport == VoiceTransport::Stopped || self.view.playhead >= duration - 0.01 {
            0.0
        } else {
            self.view.playhead
        };
        self.view.playhead = at;
        if let Some(pb) = player.player(PlayerOwner::Voice) {
            pb.seek(at);
            pb.play();
        } else if let Some(e) = player.take_error() {
            self.notice = Some(e);
        }
        // The bar follows the press even when the device is off or missing. A live
        // device corrects it in `follow_playback` when the sound stops.
        self.transport = VoiceTransport::Playing;
        self.was_playing = true;
        self.synced_playhead = at;
    }

    /// Stop the sound and put the playhead at the start of the timeline.
    pub fn stop(&mut self, player: &mut SharedPlayer) {
        if player.owner() == Some(PlayerOwner::Voice)
            && let Some(pb) = player.player(PlayerOwner::Voice)
        {
            pb.pause();
            pb.seek(0.0);
        }
        self.view.playhead = 0.0;
        self.synced_playhead = 0.0;
        self.was_playing = false;
        self.transport = VoiceTransport::Stopped;
    }

    /// Move the playhead `delta` seconds, keeping the sound with it. Clamped to the timeline.
    pub fn nudge(&mut self, delta: f64, player: &mut SharedPlayer) {
        if !self.can_play() {
            return;
        }
        self.seek_to(self.view.playhead + delta, player);
    }

    /// Put the playhead at `t` seconds (clamped) and move the sound to it. A seek while
    /// playing keeps playing from the new place; the end stops.
    pub fn seek_to(&mut self, t: f64, player: &mut SharedPlayer) {
        if !self.can_play() {
            return;
        }
        let duration = self.duration();
        let to = if t.is_finite() { t.clamp(0.0, duration) } else { 0.0 };
        self.view.playhead = to;
        self.synced_playhead = to;
        if player.owner() == Some(PlayerOwner::Voice)
            && let Some(pb) = player.player(PlayerOwner::Voice)
        {
            pb.seek(to);
        }
        if to >= duration {
            // The end stops the sound; Play then starts over.
            if player.owner() == Some(PlayerOwner::Voice)
                && let Some(pb) = player.player(PlayerOwner::Voice)
            {
                pb.pause();
            }
            self.was_playing = false;
            self.transport = VoiceTransport::Stopped;
        } else if self.transport != VoiceTransport::Playing {
            // A moved playhead away from the start is paused part-way: Resume continues here.
            self.transport = if to > 0.0 { VoiceTransport::Paused } else { VoiceTransport::Stopped };
        }
    }

    pub fn is_playing(&self, player: &SharedPlayer) -> bool {
        self.transport == VoiceTransport::Playing && player.is_playing_for(PlayerOwner::Voice)
    }

    /// Seek to the start of word `i` of the timeline.
    pub fn seek_word(&mut self, i: usize) {
        if let Some(w) = self.timeline.as_ref().and_then(|t| t.words.get(i)) {
            self.view.playhead = w.start;
        }
    }

    /// Keep the playhead and playback together (mirrors the Transcribe tab).
    pub fn follow_playback(&mut self, player: &mut SharedPlayer, tx: &mut Tx) -> bool {
        // Another tab took the player: this bar shows stopped.
        if player.owner() != Some(PlayerOwner::Voice) {
            self.transport = VoiceTransport::Stopped;
            return false;
        }
        let Some(pb) = player.player(PlayerOwner::Voice) else { return false };
        if self.timeline.is_none() {
            return false;
        }
        if self.view.playhead != self.synced_playhead {
            pb.seek(self.view.playhead);
        }
        let playing = pb.is_playing();
        if !playing && self.transport == VoiceTransport::Playing {
            // The sound reached the end (or stopped): the bar shows Play again.
            self.transport = VoiceTransport::Stopped;
        }
        let changed = playing || self.was_playing;
        if changed {
            self.view.playhead = pb.position();
        }
        if playing {
            tx.wake_after(Duration::from_millis(33));
        }
        self.was_playing = playing;
        self.synced_playhead = self.view.playhead;
        changed
    }

    /// Whether a Voice job runs right now, or one waits for the engine.
    ///
    /// Every voice action checks this. While it is true, no second job can start.
    pub fn is_busy(&self) -> bool {
        let waiting = matches!(&self.pending, Some(action) if !matches!(action, PendingAction::AutofixAfterRender));
        self.autofixing || waiting || matches!(self.status, VoiceStatus::StartingEngine | VoiceStatus::Working(_))
    }

    /// Take in what the workers finished.
    pub fn poll(&mut self) -> bool {
        let mut changed = false;
        while let Ok(e) = self.events.try_recv() {
            changed = true;
            match e {
                VoiceEvent::Preloaded(state) => {
                    // A failed preload is only a log line: the first render loads again and
                    // shows its own error.
                    if let Preload::Failed(why) = &state {
                        eprintln!("the background voice load failed: {why}");
                    }
                    self.preload = state;
                }
                VoiceEvent::Progress(m) => self.status = VoiceStatus::Working(m),
                VoiceEvent::Done(done) => {
                    let done = *done;
                    let audio_s = done.audio.samples.len() as f64 / f64::from(done.audio.rate.max(1));
                    self.render_stats = Some(RenderStats { audio_s, render_s: done.render_s, load_s: done.load_s });
                    let starts = done.starts.clone();
                    self.set_timeline(done.audio, done.words, done.project, &starts);
                    self.status = VoiceStatus::Ready;
                    self.sync_advanced_fields();
                    self.save_project_async();
                    // The settings switch decides in `App::poll` whether the run starts.
                    self.pending = Some(PendingAction::AutofixAfterRender);
                }
                VoiceEvent::TakesDone { takes, stretch, full } => {
                    let mut project = match self.project.clone() {
                        Some(p) => p,
                        None => continue,
                    };
                    for (para, take) in &takes {
                        if let Some(p) = project.paragraphs.iter_mut().find(|p| p.index == *para) {
                            p.takes.push(take.clone());
                        }
                    }
                    self.active_para = self.panel_para();
                    self.sync_para_override_fields();
                    self.project = Some(project);
                    self.save_project_async();
                    self.status = VoiceStatus::Ready;
                    if full {
                        self.full_take = takes.first().map(|&(p, _)| p);
                    }
                    if let Some(word) = stretch {
                        let para = takes.first().map(|&(p, _)| p).unwrap_or(0);
                        // "Try 3 more" adds to the session; a new word starts an empty one.
                        let mut scores = match self.stretch.take() {
                            Some(old) if old.para == para && old.word == word => old.scores,
                            _ => Vec::new(),
                        };
                        scores.extend(takes.iter().map(|(_, take)| (take.id, word_stretch(&take.words, &word))));
                        let session = StretchSession { para, word, scores };
                        if session.scores.iter().any(|&(_, score)| score.is_some()) {
                            self.picked_take = session.best();
                        }
                        self.active_para = Some(para);
                        self.stretch = Some(session);
                    }
                }
                VoiceEvent::Failed(e) => {
                    self.status = VoiceStatus::Failed(e);
                    self.autofixing = false;
                    self.autofix_job = None;
                }
                VoiceEvent::Stopped => {
                    self.status = VoiceStatus::Ready;
                    self.notice = Some(
                        crate::i18n::tr!(
                            "The render stopped. The finished parts are kept.",
                            "Seslendirme durdu. Tamamlanan bölümler korundu."
                        )
                        .into(),
                    );
                }
                VoiceEvent::Notice(n) => {
                    self.notice = Some(n);
                    // A save worker says "Saved …" after the file lands: read the list again.
                    self.mark_recent_dirty();
                }
                VoiceEvent::Job(job) => {
                    if self.autofixing {
                        self.autofix_job = Some(job);
                    }
                }
                VoiceEvent::AutofixDone { project, changes, picks, stats, stopped } => {
                    self.project = Some(project);
                    self.rebuild_timeline();
                    self.autofix_changes.extend(changes);
                    let kept = stats.kept;
                    let words = stats.words;
                    let seconds = stats.seconds;
                    self.autofix_stats = Some(stats);
                    self.autofixing = false;
                    self.autofix_job = None;
                    self.autofix_cancel = Arc::new(AtomicBool::new(false));
                    self.status = VoiceStatus::Ready;
                    if !picks.is_empty() {
                        // The picker: show the first word, the extra takes add to its scores.
                        if self.burst_merge
                            && let Some(walk) = self.burst_walk.as_mut()
                            && let Some(first) = picks.first()
                            && let Some(cur) = walk.current().cloned()
                            && cur.para == first.para
                            && cur.word == first.word
                        {
                            if let Some(step) = walk.picks.get_mut(walk.step) {
                                step.candidates.extend(first.candidates.iter().cloned());
                                step.old_p = cur.old_p;
                                step.old_band0 = cur.old_band0;
                                step.old_features = cur.old_features.clone();
                            }
                        } else {
                            self.burst_walk = Some(BurstWalk { picks: picks.clone(), step: 0 });
                        }
                        self.burst_merge = false;
                        self.show_burst_step();
                        self.notice = Some(if stopped {
                            crate::i18n::tr!("The burst takes stopped. The finished takes stay.", "Patlama çekimleri durdu. Tamamlanan çekimler korundu.").into()
                        } else {
                            let n = self.burst_walk.as_ref().map(|w| w.picks.len()).unwrap_or(picks.len());
                            crate::i18n::trf!("{n} burst words have takes. Listen and pick one.", "{n} patlamalı sözcük için çekim var. Dinleyip birini seçin.")
                        });
                    } else {
                        self.notice = Some(if stopped {
                            crate::i18n::tr!(
                                "The burst fix stopped. The words fixed before the stop stay.",
                                "Patlama düzeltmesi durdu. Durmadan önce düzeltilen sözcükler korundu."
                            )
                            .into()
                        } else if kept == 0 {
                            crate::i18n::tr!(
                                "No take sat 3 dB under the word and was the lowest. The words stay flagged.",
                                "Hiçbir çekim sözcüğün 3 dB altında ve en düşük değildi. Sözcükler işaretli kalır."
                            )
                            .into()
                        } else {
                            crate::i18n::trf!(
                                "Fixed {kept} of {words} words in {seconds:.1} s.",
                                "{words} sözcüğün {kept} tanesi {seconds:.1} sn'de düzeltildi."
                            )
                        });
                        self.refresh_bursts();
                    }
                    self.save_project_async();
                }
            }
        }
        changed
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

/// The Generate worker: load, render, join, whisper, save. Reports through `say`.
#[allow(clippy::too_many_arguments)]
fn run_generate(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: Preset,
    store: Arc<dyn TokenStore>,
    settings: Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    mut project: Project,
    projects_dir: PathBuf,
    language: String,
    use_gpu: bool,
    say: impl Fn(VoiceEvent) + Send + 'static,
) {
    let fail = |e: String| say(VoiceEvent::Failed(e));
    say(VoiceEvent::Progress(crate::i18n::tr!("Preparing the voice model…", "Ses modeli hazırlanıyor…").into()));
    // The encoder and the main model share the card.
    if let Err(e) = crate::services::clone_prompt::release() {
        return fail(e);
    }
    let adapter_dir = match resolved_adapter(&api, &preset, &settings, store.as_ref()) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    say(VoiceEvent::Progress(crate::i18n::tr!("Loading the voice model…", "Ses modeli yükleniyor…").into()));
    let load_started = Instant::now();
    let load = match api.load(&preset.model.base, adapter_dir.as_deref(), preset.adapter_strength(), "auto") {
        Ok(job) => job,
        Err(e) => return fail(e.to_string()),
    };
    if wait_job(&api, &load, Duration::from_secs(600)) != JobEnd::Done {
        return fail(crate::i18n::tr!("The voice model could not be loaded.", "Ses modeli yüklenemedi.").into());
    }
    let load_s = load_started.elapsed().as_secs_f64();
    let render = project.render.clone();
    let mut wire = match serde_json::from_value::<crate::services::engine_api::Preset>(jeuvoice_core::preset::to_engine_json(
        &preset,
        None,
        None,
    )) {
        Ok(w) => w,
        Err(_) => return fail(crate::i18n::tr!("The preset is broken. Make it again in the preset editor.", "Hazır ayar bozuk. Hazır ayar düzenleyicide yeniden oluşturun.").into()),
    };
    wire.guidance = render.guidance;
    wire.tr_rule = render.tr_rule;
    wire.ref_audio = ref_audio;
    wire.ref_prompt = ref_prompt;
    wire.ref_text = preset.ref_text.clone();
    let req = crate::services::engine_api::RenderRequest {
        script: project.script.clone(),
        paragraphs: None,
        preset: wire,
        terms: project.terms.clone(),
        base_seed: render.base_seed,
        part_overrides: Default::default(),
        out_dir: PathBuf::from(projects_dir.join(&project.name).join(TAKE_PREFIX).join(".parts").to_string_lossy().into_owned()),
    };
    let render_started = Instant::now();
    let render_job = match api.render(&req) {
        Ok(job) => job,
        Err(e) => return fail(e.to_string()),
    };
    let render_end = wait_job(&api, &render_job, Duration::from_secs(1800));
    let render_s = render_started.elapsed().as_secs_f64();
    match render_end {
        JobEnd::Done => {}
        JobEnd::Cancelled => {
            // The parts finished before the stop are on disk. Keep the project as it is.
            return say(VoiceEvent::Stopped);
        }
        JobEnd::Failed => {
            return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
        }
    }
    let result = match api.job(&render_job).ok().and_then(|s| s.render_result()) {
        Some(r) => r,
        None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
    };
    say(VoiceEvent::Progress(crate::i18n::tr!("Joining the takes…", "Çekimler birleştiriliyor…").into()));
    let audio_dir = projects_dir.join(&project.name).join(TAKE_PREFIX);
    if std::fs::create_dir_all(&audio_dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let take_id = project.paragraphs.iter().flat_map(|p| p.takes.iter().map(|t| t.id)).max().unwrap_or(0) + 1;
    for (para_no, para) in project.paragraphs.iter_mut().enumerate() {
        let mut parts: Vec<_> = result.parts.iter().filter(|pt| pt.paragraph == para_no).collect();
        parts.sort_by_key(|pt| pt.index);
        if parts.is_empty() {
            continue;
        }
        // The parts and the pauses between them, as the engine joins them.
        let mut items: Vec<(usize, Vec<f32>)> = Vec::with_capacity(parts.len());
        for pt in &parts {
            match read_part(&pt.file) {
                Some(wave) => items.push((0, wave)),
                None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
            }
        }
        let samples = join_parts(&items, render.pause as f32, render.pause as f32, 24_000);
        let file = format!("p{para_no:02}_t{take_id}.wav");
        if write_wav_16(&audio_dir.join(&file), &Audio { samples, rate: 24_000 }).is_err() {
            return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
        }
        let path = audio_dir.join(&file);
        // Keep the parts with the take, so a word fix renders one part again and needs no
        // re-encode of the joined WAV.
        let drafts: Vec<NewPart<'_>> = parts
            .iter()
            .zip(&items)
            .map(|(pt, (_, wave))| NewPart {
                index: pt.index,
                text: pt.text.clone(),
                language: pt.language.clone(),
                samples: wave,
                tokens: pt.tokens_file.clone().map(PathBuf::from),
            })
            .collect();
        if take_parts::save_take(&path, &drafts, render.pause, 24_000).is_err() {
            return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
        }
        let data = match audio::decode(&path) {
            Ok(a) => audio::to_whisper(&a),
            Err(e) => return fail(crate::core_text::audio_error(&e)),
        };
        let opts = TranscribeOptions { language: language.clone(), use_gpu };
        let words = match transcriber.transcribe(&data, &opts, &mut |_| {}) {
            Ok(t) => t.words,
            Err(e) => return fail(e.to_string()),
        };
        para.takes.push(Take {
            id: take_id,
            seed: render.base_seed,
            guidance: render.guidance,
            parts: parts
                .iter()
                .map(|pt| {
                    jeuvoice_core::project::TakePart {
                        index: pt.index,
                        file: pt.file.clone(),
                        language: pt.language.clone(),
                        text: pt.text.clone(),
                        audio_s: pt.audio_s,
                    }
                })
                .collect(),
            file: format!("p{para_no:02}_t{take_id}.wav"),
            words: words.clone(),
        });
        para.base_take = para.takes.len() - 1;
        para.words = words;
    }
    let dir = projects_dir.join(&project.name);
    if jeuvoice_core::project::save(&project, &dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let _ = std::fs::remove_dir_all(dir.join(TAKE_PREFIX).join(".parts"));
    // Joined timeline audio and words for the reply.
    let load = |f: &str| audio::decode(&dir.join(TAKE_PREFIX).join(f)).unwrap_or(Audio { samples: vec![], rate: 24_000 });
    let (joined, starts) = timeline(&project, &load, render.para_pause);
    let words = timeline_words(&project, &starts);
    say(VoiceEvent::Done(Box::new(VoiceDone { load_s, render_s, project, audio: joined, words, language, starts })));
}

/// The retake worker: one render job per seed for each covering paragraph.
#[allow(clippy::too_many_arguments)]
fn run_retakes(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: Preset,
    store: Arc<dyn TokenStore>,
    settings: Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    project: Project,
    projects_dir: PathBuf,
    regions: Vec<(usize, (f64, f64))>,
    language: String,
    use_gpu: bool,
    count: usize,
    stretch: Option<String>,
    say: impl Fn(VoiceEvent) + Send + 'static,
) {
    let fail = |e: String| say(VoiceEvent::Failed(e));
    say(VoiceEvent::Progress(crate::i18n::tr!("Preparing the voice model…", "Ses modeli hazırlanıyor…").into()));
    // The encoder and the main model share the card.
    if let Err(e) = crate::services::clone_prompt::release() {
        return fail(e);
    }
    let adapter_dir = match resolved_adapter(&api, &preset, &settings, store.as_ref()) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    say(VoiceEvent::Progress(crate::i18n::tr!("Loading the voice model…", "Ses modeli yükleniyor…").into()));
    let load = match api.load(&preset.model.base, adapter_dir.as_deref(), preset.adapter_strength(), "auto") {
        Ok(job) => job,
        Err(e) => return fail(e.to_string()),
    };
    if wait_job(&api, &load, Duration::from_secs(600)) != JobEnd::Done {
        return fail(crate::i18n::tr!("The voice model could not be loaded.", "Ses modeli yüklenemedi.").into());
    }
    let audio_dir = projects_dir.join(&project.name).join(TAKE_PREFIX);
    if std::fs::create_dir_all(&audio_dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let mut next_id = project.paragraphs.iter().flat_map(|p| p.takes.iter().map(|t| t.id)).max().unwrap_or(0) + 1;
    // Render every take first, then transcribe them all. Whisper and the voice model do not fit
    // on the card together, so a transcription after each take swapped the card twice per take.
    let mut rendered: Vec<(usize, Take, PathBuf)> = Vec::new();
    for &(para_no, _) in &regions {
        let ov = project.render.overrides.get(&para_no).cloned().unwrap_or_default();
        for _ in 0..count {
            let take_id = next_id;
            next_id += 1;
            let base = ov.seed.unwrap_or_else(|| project.render.base_seed + 1000 * take_id as u64);
            let mut wire = match serde_json::from_value::<crate::services::engine_api::Preset>(
                jeuvoice_core::preset::to_engine_json(&preset, None, None),
            ) {
                Ok(w) => w,
                Err(_) => return fail(crate::i18n::tr!("The preset is broken. Make it again in the preset editor.", "Hazır ayar bozuk. Hazır ayar düzenleyicide yeniden oluşturun.").into()),
            };
            wire.guidance = ov.guidance.unwrap_or(project.render.guidance);
            wire.tr_rule = project.render.tr_rule;
            wire.ref_audio = ref_audio.clone();
            wire.ref_prompt = ref_prompt.clone();
            wire.ref_text = preset.ref_text.clone();
            let req = crate::services::engine_api::RenderRequest {
                script: project.script.clone(),
                paragraphs: Some(vec![para_no]),
                preset: wire,
                terms: project.terms.clone(),
                base_seed: base,
                part_overrides: Default::default(),
                out_dir: PathBuf::from(
                    projects_dir.join(&project.name).join(TAKE_PREFIX).join(".parts").to_string_lossy().into_owned(),
                ),
            };
            say(VoiceEvent::Progress(crate::i18n::trf!("Take {take_id}…", "Çekim {take_id}…")));
            let job = match api.render(&req) {
                Ok(job) => job,
                Err(e) => return fail(e.to_string()),
            };
            match wait_job(&api, &job, Duration::from_secs(1800)) {
                JobEnd::Done => {}
                JobEnd::Cancelled => {
                    if !rendered.is_empty() {
                        match transcribe_takes(rendered, transcriber.as_ref(), &language, use_gpu, &say) {
                            Ok(done) => say(VoiceEvent::TakesDone { takes: done, stretch: stretch.clone(), full: false }),
                            Err(e) => return fail(e),
                        }
                    }
                    return say(VoiceEvent::Stopped);
                }
                JobEnd::Failed => {
                    return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
                }
            }
            let result = match api.job(&job).ok().and_then(|s| s.render_result()) {
                Some(r) => r,
                None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
            };
            let mut parts: Vec<_> = result.parts.iter().filter(|pt| pt.paragraph == para_no).collect();
            parts.sort_by_key(|pt| pt.index);
            if parts.is_empty() {
                return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
            }
            let mut items: Vec<(usize, Vec<f32>)> = Vec::with_capacity(parts.len());
            for pt in &parts {
                match read_part(&pt.file) {
                    Some(wave) => items.push((0, wave)),
                    None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
                }
            }
            let samples = join_parts(&items, project.render.pause as f32, project.render.pause as f32, 24_000);
            let file = format!("p{para_no:02}_t{take_id}.wav");
            if write_wav_16(&audio_dir.join(&file), &Audio { samples, rate: 24_000 }).is_err() {
                return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
            }
            let path = audio_dir.join(&file);
            let drafts: Vec<NewPart<'_>> = parts
                .iter()
                .zip(&items)
                .map(|(pt, (_, wave))| NewPart {
                    index: pt.index,
                    text: pt.text.clone(),
                    language: pt.language.clone(),
                    samples: wave,
                    tokens: pt.tokens_file.clone().map(PathBuf::from),
                })
                .collect();
            if take_parts::save_take(&path, &drafts, project.render.pause, 24_000).is_err() {
                return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
            }
            rendered.push((
                para_no,
                Take {
                    id: take_id,
                    seed: base,
                    guidance: ov.guidance.unwrap_or(project.render.guidance),
                    parts: parts
                        .iter()
                        .map(|pt| {
                            jeuvoice_core::project::TakePart {
                                index: pt.index,
                                file: pt.file.clone(),
                                language: pt.language.clone(),
                                text: pt.text.clone(),
                                audio_s: pt.audio_s,
                            }
                        })
                        .collect(),
                    file,
                    words: Vec::new(),
                },
                path,
            ));
        }
    }
    let done = match transcribe_takes(rendered, transcriber.as_ref(), &language, use_gpu, &say) {
        Ok(done) => done,
        Err(e) => return fail(e),
    };
    let dir = projects_dir.join(&project.name);
    if jeuvoice_core::project::save(&project, &dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let _ = std::fs::remove_dir_all(dir.join(TAKE_PREFIX).join(".parts"));
    say(VoiceEvent::TakesDone { takes: done, stretch, full: false });
}

/// Transcribe rendered takes in one pass, so Whisper takes the card once for all of them.
fn transcribe_takes(
    rendered: Vec<(usize, Take, PathBuf)>,
    transcriber: &dyn Transcriber,
    language: &str,
    use_gpu: bool,
    say: &impl Fn(VoiceEvent),
) -> Result<Vec<(usize, Take)>, String> {
    let opts = TranscribeOptions { language: language.to_string(), use_gpu };
    let mut done = Vec::with_capacity(rendered.len());
    for (para_no, mut take, path) in rendered {
        let id = take.id;
        say(VoiceEvent::Progress(crate::i18n::trf!("Checking take {id}…", "Çekim {id} kontrol ediliyor…")));
        let data = audio::decode(&path).map(|a| audio::to_whisper(&a)).map_err(|e| crate::core_text::audio_error(&e))?;
        take.words = transcriber.transcribe(&data, &opts, &mut |_| {}).map_err(|e| e.to_string())?.words;
        done.push((para_no, take));
    }
    Ok(done)
}

/// The inpaint worker: one inpaint job per seed, one rebuilt take each, scored on `word`.
///
/// The engine renders the part that holds the word again from that part's own tokens. The take
/// is then rebuilt: the other parts come back as they were, the new part goes in its place, and
/// the parts join with the pauses of the render. An old take without part tokens falls back to
/// the whole WAV (`plan.parts` is `None`).
#[allow(clippy::too_many_arguments)]
fn run_inpaint_takes(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: Preset,
    store: Arc<dyn TokenStore>,
    settings: Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    project: Project,
    projects_dir: PathBuf,
    plan: InpaintPlan,
    language: String,
    use_gpu: bool,
    count: usize,
    word: String,
    say: impl Fn(VoiceEvent) + Send + 'static,
) {
    let fail = |e: String| say(VoiceEvent::Failed(e));
    say(VoiceEvent::Progress(crate::i18n::tr!("Preparing the voice model…", "Ses modeli hazırlanıyor…").into()));
    // The encoder and the main model share the card. The engine asks for the encoder again only
    // when the take has no token file.
    if let Err(e) = crate::services::clone_prompt::release() {
        return fail(e);
    }
    let adapter_dir = match resolved_adapter(&api, &preset, &settings, store.as_ref()) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    say(VoiceEvent::Progress(crate::i18n::tr!("Loading the voice model…", "Ses modeli yükleniyor…").into()));
    let load = match api.load(&preset.model.base, adapter_dir.as_deref(), preset.adapter_strength(), "auto") {
        Ok(job) => job,
        Err(e) => return fail(e.to_string()),
    };
    if wait_job(&api, &load, Duration::from_secs(600)) != JobEnd::Done {
        return fail(crate::i18n::tr!("The voice model could not be loaded.", "Ses modeli yüklenemedi.").into());
    }
    let audio_dir = projects_dir.join(&project.name).join(TAKE_PREFIX);
    if std::fs::create_dir_all(&audio_dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let ov = project.render.overrides.get(&plan.para).cloned().unwrap_or_default();
    let mut next_id = project.paragraphs.iter().flat_map(|p| p.takes.iter().map(|t| t.id)).max().unwrap_or(0) + 1;
    // Render every candidate first, then transcribe them all: Whisper and the voice model do not
    // fit on the card together, so a transcription after each candidate swapped the card twice.
    let mut rendered: Vec<InpaintDraft> = Vec::new();
    // The take the word sits in, and its words: the rebuild keeps the parts the fix does not
    // touch, and the words after the new part move by the length change.
    let old_audio = match audio::decode(&plan.take) {
        Ok(a) => a,
        Err(e) => return fail(crate::core_text::audio_error(&e)),
    };
    let old_words = project
        .paragraphs
        .iter()
        .find(|p| p.index == plan.para)
        .map(|p| p.words.clone())
        .unwrap_or_default();
    for _ in 0..count {
        let take_id = next_id;
        next_id += 1;
        let base = ov.seed.unwrap_or_else(|| project.render.base_seed + 1000 * take_id as u64);
        let mut wire = match serde_json::from_value::<crate::services::engine_api::Preset>(
            jeuvoice_core::preset::to_engine_json(&preset, None, None),
        ) {
            Ok(w) => w,
            Err(_) => {
                return fail(crate::i18n::tr!(
                    "The preset is broken. Make it again in the preset editor.",
                    "Hazır ayar bozuk. Hazır ayar düzenleyicide yeniden oluşturun."
                )
                .into());
            }
        };
        wire.guidance = ov.guidance.unwrap_or(project.render.guidance);
        wire.tr_rule = project.render.tr_rule;
        wire.ref_audio = ref_audio.clone();
        wire.ref_prompt = ref_prompt.clone();
        wire.ref_text = preset.ref_text.clone();
        let req = crate::services::engine_api::RenderRequest {
            script: project.script.clone(),
            paragraphs: Some(vec![plan.para]),
            preset: wire,
            terms: project.terms.clone(),
            base_seed: base,
            part_overrides: Default::default(),
            out_dir: PathBuf::from(
                projects_dir.join(&project.name).join(TAKE_PREFIX).join(".parts").to_string_lossy().into_owned(),
            ),
        };
        let spec = InpaintSpec {
            take_wav: plan.take.clone(),
            tokens_file: plan.tokens.clone(),
            span: plan.span,
            new_frames: plan.new_frames,
            tail: plan.tail,
            text: plan.text.clone(),
            language: plan.language.clone(),
            part_index: Some(plan.part_index),
            window: plan.window,
            part_samples: plan.part_samples.clone(),
        };
        say(VoiceEvent::Progress(crate::i18n::trf!("Take {take_id}…", "Çekim {take_id}…")));
        let job = match api.inpaint(&req, &spec) {
            Ok(job) => job,
            Err(e) => return fail(e.to_string()),
        };
        match wait_job(&api, &job, Duration::from_secs(1800)) {
            JobEnd::Done => {}
            JobEnd::Cancelled => {
                if !rendered.is_empty() {
                    match transcribe_inpaints(rendered, &old_words, transcriber.as_ref(), &language, use_gpu, &say) {
                        Ok(done) => say(VoiceEvent::TakesDone { takes: done, stretch: Some(word.clone()), full: true }),
                        Err(e) => return fail(e),
                    }
                }
                return say(VoiceEvent::Stopped);
            }
            JobEnd::Failed => {
                return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
            }
        }
        let result = match api.job(&job).ok().and_then(|s| s.render_result()) {
            Some(r) => r,
            None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
        };
        let Some(part) = result.parts.iter().find(|pt| pt.paragraph == plan.para) else {
            return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
        };
        let Some(new_part) = read_part(&part.file) else {
            return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
        };

        // Rebuild the take: the other parts as they were, the new part in its place, the same
        // pauses as the render.
        let mut waves: Vec<Vec<f32>> = Vec::new();
        let mut drafts: Vec<(usize, String, String)> = Vec::new();
        let (at, part_start, part_end, delta) = match &plan.parts {
            Some((parts, at)) => {
                for span in &parts.parts {
                    let start = span.offset.min(old_audio.samples.len());
                    let end = (span.offset + span.samples).min(old_audio.samples.len());
                    waves.push(old_audio.samples[start..end].to_vec());
                }
                let old_samples = waves[*at].len();
                waves[*at] = new_part;
                for span in &parts.parts {
                    drafts.push((span.index, span.text.clone(), span.language.clone()));
                }
                let (start, end) = parts.span_seconds(*at).unwrap_or((0.0, 0.0));
                let delta = (waves[*at].len() as f64 - old_samples as f64) / 24_000.0;
                (*at, start, end, delta)
            }
            None => {
                let old_samples = old_audio.samples.len();
                waves.push(new_part);
                drafts.push((plan.part_index, plan.text.clone(), plan.language.clone()));
                let delta = (waves[0].len() as f64 - old_samples as f64) / 24_000.0;
                (0, 0.0, old_samples as f64 / 24_000.0, delta)
            }
        };
        let joined: Vec<(usize, Vec<f32>)> = waves.iter().cloned().map(|w| (0, w)).collect();
        let samples = join_parts(&joined, plan.pause as f32, plan.pause as f32, 24_000);
        let file = format!("p{:02}_t{take_id}.wav", plan.para);
        if write_wav_16(&audio_dir.join(&file), &Audio { samples, rate: 24_000 }).is_err() {
            return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
        }
        let path = audio_dir.join(&file);
        // Keep the parts of the new take too: a second word fix of it needs no encode.
        let new_tokens = part.tokens_file.clone().map(PathBuf::from);
        let keep: Vec<NewPart<'_>> = drafts
            .iter()
            .enumerate()
            .map(|(i, (index, text, language))| NewPart {
                index: *index,
                text: text.clone(),
                language: language.clone(),
                samples: &waves[i],
                tokens: if i == at {
                    new_tokens.clone()
                } else {
                    plan.parts
                        .as_ref()
                        .and_then(|(parts, _)| parts.parts.get(i))
                        .and_then(|span| take_parts::tokens_path(&plan.take, span))
                },
            })
            .collect();
        let kept = match take_parts::save_take(&path, &keep, plan.pause, 24_000) {
            Ok(kept) => kept,
            Err(_) => return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into()),
        };

        rendered.push(InpaintDraft {
            para: plan.para,
            part_wave: waves[at].clone(),
            part_start,
            part_end,
            delta,
            take: Take {
                id: take_id,
                seed: base,
                guidance: ov.guidance.unwrap_or(project.render.guidance),
                parts: kept
                    .parts
                    .iter()
                    .map(|span| jeuvoice_core::project::TakePart {
                        index: span.index,
                        file: take_parts::tokens_path(&path, span)
                            .map(|p| p.to_string_lossy().into_owned())
                            .unwrap_or_default(),
                        language: span.language.clone(),
                        text: span.text.clone(),
                        audio_s: span.samples as f32 / 24_000.0,
                    })
                    .collect(),
                file,
                words: Vec::new(),
            },
        });
    }
    let done = match transcribe_inpaints(rendered, &old_words, transcriber.as_ref(), &language, use_gpu, &say) {
        Ok(done) => done,
        Err(e) => return fail(e),
    };
    let dir = projects_dir.join(&project.name);
    if jeuvoice_core::project::save(&project, &dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let _ = std::fs::remove_dir_all(dir.join(TAKE_PREFIX).join(".parts"));
    say(VoiceEvent::TakesDone { takes: done, stretch: Some(word), full: true });
}

/// One rendered word fix that still needs its words.
struct InpaintDraft {
    para: usize,
    take: Take,
    /// The new part, at 24 kHz.
    part_wave: Vec<f32>,
    part_start: f64,
    part_end: f64,
    delta: f64,
}

/// Transcribe the new part of each word fix in one pass, then put its words in the take: the
/// words before the part stay, and the words after it move by the length change.
fn transcribe_inpaints(
    rendered: Vec<InpaintDraft>,
    old_words: &[Word],
    transcriber: &dyn Transcriber,
    language: &str,
    use_gpu: bool,
    say: &impl Fn(VoiceEvent),
) -> Result<Vec<(usize, Take)>, String> {
    let opts = TranscribeOptions { language: language.to_string(), use_gpu };
    let mut done = Vec::with_capacity(rendered.len());
    for draft in rendered {
        let InpaintDraft { para, mut take, part_wave, part_start, part_end, delta } = draft;
        let id = take.id;
        say(VoiceEvent::Progress(crate::i18n::trf!("Checking take {id}…", "Çekim {id} kontrol ediliyor…")));
        let data = audio::to_whisper(&Audio { samples: part_wave, rate: 24_000 });
        let part_words = transcriber.transcribe(&data, &opts, &mut |_| {}).map_err(|e| e.to_string())?.words;
        let shifted: Vec<Word> = part_words
            .iter()
            .map(|w| Word { start: w.start + part_start, end: w.end + part_start, ..w.clone() })
            .collect();
        take.words = take_parts::merge_words(old_words, part_start, part_end, delta, &shifted);
        done.push((para, take));
    }
    Ok(done)
}

/// How a waited engine job ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum JobEnd {
    Done,
    Cancelled,
    Failed,
}

/// Wait for an engine job and say how it ended.
pub(crate) fn wait_job(api: &Arc<dyn EngineApi>, job: &JobId, timeout: Duration) -> JobEnd {
    let start = std::time::Instant::now();
    let mut read_errors = 0;
    loop {
        match api.job(job) {
            Ok(s) => {
                read_errors = 0;
                match s.state {
                    crate::services::engine_api::JobState::Done => return JobEnd::Done,
                    crate::services::engine_api::JobState::Cancelled => return JobEnd::Cancelled,
                    crate::services::engine_api::JobState::Failed => return JobEnd::Failed,
                    _ => {}
                }
            }
            // A truncated read must not fail a minutes-long job.
            Err(_) => {
                read_errors += 1;
                if read_errors >= 5 {
                    return JobEnd::Failed;
                }
            }
        }
        if start.elapsed() >= timeout {
            return JobEnd::Failed;
        }
        std::thread::sleep(Duration::from_millis(500));
    }
}

/// The samples of a part WAV the engine wrote, or `None` when the file does not read.
pub(crate) fn read_part(path: &str) -> Option<Vec<f32>> {
    let mut reader = hound::WavReader::open(path).ok()?;
    Some(reader.samples::<i16>().filter_map(|s| s.ok()).map(|s| s as f32 / i16::MAX as f32).collect())
}

pub(crate) fn write_wav_16(path: &Path, audio: &Audio) -> std::io::Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: audio.rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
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
