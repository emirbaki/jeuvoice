//! Train tab, step 1 (data): sources, clips, review and the training project file.
//!
//! Local clips go decode → Whisper ([`SpeechService`] `Samples` jobs) →
//! `/prep/clean`. A Hugging Face source goes `/prep/hf` → Whisper only for clips
//! with empty text → `/prep/clean`. Each stage runs on a worker; results come
//! back through a channel that `poll` drains on the UI thread. The engine client
//! comes from the shared [`EngineService`](crate::services::engine::EngineService);
//! tests inject a fake with [`TrainData::set_engine`].
//!
//! Data lives in a training project folder
//! (`Documents/JeuVoice/Training/<name>/`) with a `train_project.json` holding
//! sources, clips, settings and the run (later tasks).

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

use crate::services::engine_api::{EngineApi, HfPrep, PrepClip, parse_prep_clips};
use jeuvoice_core::audio::{self, to_whisper};
use jeuvoice_core::project::SaveWorker;
use jeuvoice_core::queue::Update;
use jeuvoice_core::train::{Clip, Source, SourceKind, TrainSettings, minutes_by_source};
use jeuvoice_kaggle::{KaggleAuth, KeyStore};
use rune::{TextEdit, Waker};

use crate::services::player::{PlayerOwner, SharedPlayer};
use crate::services::speech::{JobTicket, SpeechJobHandle, WhisperService};
use crate::settings::{HF_TOKEN_KEY, Settings, TokenStore};
use crate::train::run::{KaggleClient, RunEvent, RunRecord, RunState};
use crate::transcribe_tab::MEDIA;

/// Minutes with one decimal, or none past ten. Normalizes -0.0 to 0.0.
pub(crate) fn fmt_minutes(min: f32) -> String {
    let min = min + 0.0;
    if min >= 9.95 { format!("{min:.0}") } else { format!("{min:.1}") }
}

/// What a source row shows while its clips travel the pipeline.
/// A tile of the Train board. `Setup` holds the model and the training place.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainTile {
    Data,
    Setup,
    Run,
}

#[derive(Clone, Debug, PartialEq)]
pub enum SourceStatus {
    Working(String),
    Ready,
    Failed(String),
}

/// One training clip with its measured band. The review list shows the band and
/// the excluded reason; `clip.excluded` being `Some` leaves the clip out.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainClip {
    #[serde(flatten)]
    pub clip: Clip,
    pub band_khz: f32,
}

/// Where the run trains. Only Kaggle runs in this plan.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TrainTarget {
    ThisPc,
    #[default]
    Kaggle,
    RunPod,
}

/// What `train_project.json` holds.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TrainProject {
    pub name: String,
    pub sources: Vec<Source>,
    pub clips: Vec<TrainClip>,
    pub settings: TrainSettings,
    #[serde(default)]
    pub target: TrainTarget,
}

/// News from the decode, fetch and clean workers.
enum TrainEvent {
    Decoded { source: String, id: String, samples: Arc<Vec<f32>> },
    DecodeFailed { source: String, id: String, reason: String },
    HfDone { source: String, clips: Vec<PrepClip> },
    HfFailed { source: String, reason: String },
    Cleaned { source: String, clips: Vec<PrepClip> },
    CleanFailed { source: String, reason: String },
}

/// `Documents/JeuVoice/Training`, or a temp folder without Documents.
pub fn training_root() -> PathBuf {
    directories::UserDirs::new()
        .and_then(|d| d.document_dir().map(|p| p.join("JeuVoice").join("Training")))
        .unwrap_or_else(std::env::temp_dir)
}

fn default_settings() -> TrainSettings {
    TrainSettings {
        steps: 6000,
        lora_r: 32,
        lora_alpha: 64,
        batch_tokens: 2048,
        save_steps: 1000,
        learning_rate: 0.0001,
        start_from: jeuvoice_core::train::StartFrom::Base,
    }
}

pub struct TrainData {
    pub project: TrainProject,
    /// The Hugging Face form is open.
    pub show_hf: bool,
    pub repo_field: TextEdit,
    pub split_field: TextEdit,
    pub audio_field: TextEdit,
    pub text_field: TextEdit,
    pub limit_field: TextEdit,
    /// The source whose clips the review list shows.
    pub review: Option<String>,
    /// The clip whose text is open for editing.
    pub editing: Option<String>,
    pub edit_field: TextEdit,
    /// The Kaggle key form is open.
    pub show_kaggle_form: bool,
    /// The recipe page that is open (the recipe name), if any.
    pub show_recipe: Option<String>,
    /// The open tile. `None` shows the board. Not saved: the board shows on each start.
    pub open_tile: Option<TrainTile>,
    pub kaggle_user_field: TextEdit,
    pub kaggle_key_field: TextEdit,
    /// The keychain user name, if the user saved a key.
    pub kaggle_user: Option<String>,
    /// The Settings profile the run uses (`None` means the single legacy key).
    pub active_profile: Option<String>,
    /// The run the tab follows, if one started.
    pub run: Option<RunRecord>,
    /// The latest polled run state.
    pub run_status: Option<jeuvoice_kaggle::KernelStatus>,
    /// The last 30 log lines.
    pub run_log: Vec<String>,
    /// `(step, loss)` points from `train.log` (or the live tail).
    pub losses: Vec<(u32, f32)>,
    /// Checkpoint folders under `runs/<name>/`.
    pub checkpoints: Vec<String>,
    /// Bytes of the dataset upload so far.
    pub upload: Option<(u64, u64)>,
    /// Bytes of the output download so far.
    pub download: Option<(u64, u64)>,
    /// The built bundle (`runs/<name>/<id>.zip`).
    pub bundle_path: Option<PathBuf>,
    /// The "Start on Kaggle" confirm dialog is open.
    pub confirm_start: bool,
    /// The full notebook text is shown.
    pub show_script: bool,
    /// A bundle export waits for the worker.
    pub export_pending: bool,
    /// How often the run worker polls Kaggle (tests shrink this).
    pub run_poll_interval: std::time::Duration,
    /// Settings editors (applied with Apply).
    pub steps_field: TextEdit,
    pub lora_r_field: TextEdit,
    pub lora_alpha_field: TextEdit,
    pub batch_field: TextEdit,
    pub save_steps_field: TextEdit,
    /// Checkpoints with a kept replay (`(name, wav)`), newest last, at most two.
    pub ck_replays: Vec<(String, PathBuf)>,
    /// The checkpoint rendering now, if any.
    pub ck_working: Option<String>,
    /// The last thing to tell the user.
    pub notice: Option<String>,
    pub(crate) engine_api: Option<Arc<dyn EngineApi>>,
    pub(crate) client: Option<Arc<dyn KaggleClient>>,
    pub(crate) dir: PathBuf,
    /// One background writer for `train_project.json`. The newest snapshot wins.
    saver: SaveWorker<TrainProject>,
    token_store: Arc<dyn TokenStore>,
    kaggle_store: Arc<dyn KeyStore>,
    pub(crate) run_events_tx: mpsc::Sender<RunEvent>,
    run_events: mpsc::Receiver<RunEvent>,
    statuses: HashMap<String, SourceStatus>,
    /// Clip ids waiting for Whisper text.
    pending: HashSet<String>,
    /// Sources with a clean job out.
    cleaning: HashSet<String>,
    /// Whether the poll loop runs now (set on Start, cleared at the end).
    polling: bool,
    tickets: HashMap<JobTicket, (String, String, SpeechJobHandle)>,
    speech: Arc<WhisperService>,
    player: SharedPlayer,
    events_tx: mpsc::Sender<TrainEvent>,
    events: mpsc::Receiver<TrainEvent>,
    pub(crate) waker: Waker,
}

impl TrainData {
    pub fn new(
        name: &str,
        dir: PathBuf,
        whisper: Arc<WhisperService>,
        token_store: Arc<dyn TokenStore>,
        kaggle_store: Arc<dyn KeyStore>,
        sound: bool,
    ) -> Self {
        let (events_tx, events) = mpsc::channel();
        let (run_events_tx, run_events) = mpsc::channel();
        let mut s = Self {
            project: TrainProject {
                name: name.into(),
                sources: Vec::new(),
                clips: Vec::new(),
                settings: default_settings(),
                target: TrainTarget::default(),
            },
            show_hf: false,
            repo_field: TextEdit::new(""),
            split_field: TextEdit::new("train"),
            audio_field: TextEdit::new("audio"),
            text_field: TextEdit::new(""),
            limit_field: TextEdit::new(""),
            review: None,
            editing: None,
            edit_field: TextEdit::new(""),
            show_kaggle_form: false,
            show_recipe: None,
            open_tile: None,
            kaggle_user_field: TextEdit::new(""),
            kaggle_key_field: TextEdit::new(""),
            kaggle_user: None,
            active_profile: None,
            run: None,
            run_status: None,
            run_log: Vec::new(),
            losses: Vec::new(),
            checkpoints: Vec::new(),
            upload: None,
            download: None,
            bundle_path: None,
            confirm_start: false,
            show_script: false,
            export_pending: false,
            run_poll_interval: crate::train::run::POLL_INTERVAL,
            steps_field: TextEdit::new(""),
            lora_r_field: TextEdit::new(""),
            lora_alpha_field: TextEdit::new(""),
            batch_field: TextEdit::new(""),
            save_steps_field: TextEdit::new(""),
            notice: None,
            ck_replays: Vec::new(),
            ck_working: None,
            engine_api: None,
            client: None,
            dir,
            saver: SaveWorker::spawn(),
            token_store,
            kaggle_store,
            run_events_tx,
            run_events,
            statuses: HashMap::new(),
            pending: HashSet::new(),
            cleaning: HashSet::new(),
            polling: false,
            tickets: HashMap::new(),
            speech: whisper,
            player: SharedPlayer::new(sound),
            events_tx,
            events,
            waker: Arc::new(|| {}),
        };
        // Reopening the project folder restores everything. A damaged file opens the backup.
        if let Ok((saved, restored)) = jeuvoice_core::project::load_json_backup::<TrainProject>(&s.dir, "train_project.json") {
            s.project = saved;
            for src in &s.project.sources {
                s.statuses.insert(src.name.clone(), SourceStatus::Ready);
            }
            if restored {
                s.notice = Some(
                    crate::i18n::tr!(
                        "The training project file was damaged. JeuVoice opened the backup.",
                        "Eğitim projesi dosyası bozuktu. JeuVoice yedeği açtı."
                    )
                    .into(),
                );
            }
        }
        s.refresh_kaggle_user();
        s.sync_settings_fields();
        // A run from the last session keeps going: resume its polling in setup.
        s.run = crate::train::run::discover_run(&s.dir);
        s
    }

    /// Point the tab at a Kaggle client (tests inject the fake).
    /// Later Train steps call the client the tab builds from the keychain key.
    #[allow(dead_code)]
    pub fn set_client(&mut self, client: Arc<dyn KaggleClient>) {
        self.client = Some(client);
    }

    /// Point the tab at an engine (tests only; the app shares the Voice engine).
    /// Later Train steps call the engine through the shared client.
    #[allow(dead_code)]
    pub fn set_engine(&mut self, api: Arc<dyn EngineApi>) {
        self.engine_api = Some(api);
    }

    /// Point the tab at another key store (tests use memory).
    pub fn set_kaggle_store(&mut self, store: Arc<dyn KeyStore>) {
        self.kaggle_store = store;
        self.refresh_kaggle_user();
    }

    pub(crate) fn setup(&mut self, waker: Waker) {
        self.speech.setup(waker.clone());
        self.waker = waker;
        // The keychain key becomes the run client; a live run keeps polling.
        self.kaggle_client();
        self.resume_if_active();
    }

    // -- queries for the view and the tests --

    pub fn sources(&self) -> &[Source] {
        &self.project.sources
    }

    /// All clips, kept and left out alike. Later Train steps read the mix here.
    #[allow(dead_code)]
    pub fn clips(&self) -> &[TrainClip] {
        &self.project.clips
    }

    pub fn clips_of(&self, source: &str) -> Vec<&TrainClip> {
        self.project.clips.iter().filter(|c| c.clip.source == source).collect()
    }

    pub fn status_of(&self, source: &str) -> SourceStatus {
        self.statuses.get(source).cloned().unwrap_or(SourceStatus::Ready)
    }

    /// All sources idle with nothing waiting: the tab is done for now.
    /// The later Train steps poll this before they build the bundle.
    #[allow(dead_code)]
    pub fn ready(&self) -> bool {
        self.pending.is_empty() && self.cleaning.is_empty() && self.statuses.values().all(|s| matches!(s, SourceStatus::Ready))
    }

    pub fn excluded_count(&self) -> usize {
        self.project.clips.iter().filter(|c| c.clip.excluded.is_some()).count()
    }

    /// Raw and weighted minutes per source (excluded clips do not count).
    /// The source rows and the later Train steps read the mix here.
    #[allow(dead_code)]
    pub fn minutes(&self) -> Vec<(String, f32, f32)> {
        let clips: Vec<Clip> = self.project.clips.iter().map(|c| c.clip.clone()).collect();
        minutes_by_source(&clips, &self.project.sources)
    }

    /// The chips line: "N clips · M min", "K left out", "Band: B kHz".
    pub fn chips(&self) -> String {
        let included: Vec<&TrainClip> = self.project.clips.iter().filter(|c| c.clip.excluded.is_none()).collect();
        let min: f32 = included.iter().map(|c| c.clip.duration_s).sum::<f32>() / 60.0;
        let mut chips = crate::i18n::tr!("{} clips · {} min", "{} klip · {} dk", included.len(), fmt_minutes(min));
        let left_out = self.excluded_count();
        if left_out > 0 {
            chips += &crate::i18n::trf!(" · {left_out} left out", " · {left_out} dışarıda");
        }
        if !included.is_empty() {
            let mut bands: Vec<f32> = included.iter().map(|c| c.band_khz).collect();
            bands.sort_by(f32::total_cmp);
            chips += &crate::i18n::tr!(" · Band: {:.0} kHz", " · Bant: {:.0} kHz", bands[bands.len() / 2]);
        }
        chips
    }

    // -- actions --

    /// Open `tile`. The other tiles move into the side column.
    pub fn open(&mut self, tile: TrainTile) {
        self.open_tile = Some(tile);
    }

    /// Go back to the board.
    pub fn close_tile(&mut self) {
        self.open_tile = None;
    }

    /// Drop files or folders. Each drop is one source; folders keep their name.
    pub fn add_files(&mut self, paths: &[PathBuf]) {
        // A drop on the board shows the clips it adds.
        self.open_tile = Some(TrainTile::Data);
        let mut files: Vec<PathBuf> = Vec::new();
        for p in paths {
            if p.is_dir() {
                let mut found: Vec<PathBuf> = Vec::new();
                if let Ok(entries) = std::fs::read_dir(&p) {
                    for e in entries.flatten() {
                        let path = e.path();
                        if path.is_file() && has_media_ext(&path) {
                            found.push(path);
                        }
                    }
                }
                found.sort();
                files.extend(found);
            } else if has_media_ext(p) {
                files.push(p.clone());
            }
        }
        if files.is_empty() {
            self.notice = Some(
                crate::i18n::tr!(
                    "No audio files in the drop. Drop WAV, MP3 or video files.",
                    "Bırakılanlarda ses dosyası yok. WAV, MP3 veya video dosyaları bırakın."
                )
                .into(),
            );
            return;
        }
        let base = if files.iter().all(|f| f.parent() == files[0].parent()) {
            files[0].parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "Local clips".into())
        } else {
            "Local clips".into()
        };
        let name = unique_name(&self.project.sources, &base);
        let dir: Option<String> = files[0].parent().map(|p| p.to_string_lossy().into_owned());
        self.project.sources.push(Source {
            name: name.clone(),
            kind: SourceKind::LocalFiles { paths: files.iter().map(|f| f.to_string_lossy().into_owned()).collect() },
            weight: 1,
            license: None,
            note: dir.map(|d| crate::i18n::trf!("Added from this folder: {d}", "Bu klasörden eklendi: {d}")),
        });
        self.statuses.insert(name.clone(), SourceStatus::Working(crate::i18n::tr!("Reading the clips…", "Klipler okunuyor…").into()));
        self.ingest(&name, files);
        self.save();
    }

    /// Read local files into an existing source: decode, Whisper, clean.
    fn ingest(&mut self, source: &str, files: Vec<PathBuf>) {
        let start = self.project.clips.iter().filter(|c| c.clip.source == source).count();
        let mut ids = Vec::with_capacity(files.len());
        for (k, path) in files.iter().enumerate() {
            let id = format!("{source}-{i:04}", i = start + k);
            self.project.clips.push(TrainClip {
                clip: Clip {
                    id: id.clone(),
                    audio: path.to_string_lossy().into_owned(),
                    text: String::new(),
                    duration_s: 0.0,
                    source: source.into(),
                    excluded: None,
                },
                band_khz: 0.0,
            });
            self.pending.insert(id.clone());
            ids.push(id);
        }
        self.decode_ids_on_worker(source.into(), ids, files);
    }

    /// Add a Hugging Face dataset source from the form. Hides the form when the
    /// fetch starts.
    pub fn add_hf(&mut self) {
        let repo = self.repo_field.text.trim().to_string();
        if repo.is_empty() {
            self.notice = Some(
                crate::i18n::tr!(
                    "Name the dataset first: a link or user/name.",
                    "Önce veri kümesini girin: bir bağlantı veya kullanıcı/ad."
                )
                .into(),
            );
            return;
        }
        let split = nonempty(&self.split_field.text, "train");
        let audio_col = nonempty(&self.audio_field.text, "audio");
        let text_col = self.text_field.text.trim().to_string();
        let text_col = (!text_col.is_empty()).then_some(text_col);
        let limit = self.limit_field.text.trim().to_string();
        let limit = if limit.is_empty() { None } else { limit.parse::<u32>().ok() };
        if !self.limit_field.text.trim().is_empty() && limit.is_none() {
            self.notice = Some(
                crate::i18n::tr!(
                    "“Use at most N clips” takes a whole number, or stays empty.",
                    "“En fazla N klip kullan” bir tam sayı alır ya da boş kalır."
                )
                .into(),
            );
            return;
        }
        let short = repo.rsplit('/').next().unwrap_or(&repo).to_string();
        let name = unique_name(&self.project.sources, &short);
        self.show_hf = false;
        self.add_hf_source(name, repo, None, split, audio_col, text_col, limit, 1, None, None);
    }

    /// Add an HF source with a fixed name and config (the form and the tr2 recipe share this).
    #[allow(clippy::too_many_arguments)]
    pub fn add_hf_source(
        &mut self,
        name: String,
        repo: String,
        config: Option<String>,
        split: String,
        audio_col: String,
        text_col: Option<String>,
        limit: Option<u32>,
        weight: u32,
        license: Option<String>,
        note: Option<String>,
    ) {
        let name = unique_name(&self.project.sources, &name);
        let Some(api) = self.engine_api.clone() else {
            self.notice = Some(
                crate::i18n::tr!(
                    "The voice engine is off. Open the Voice tab once to start it, then try again.",
                    "Ses motoru kapalı. Başlatmak için Ses sekmesini bir kez açın, sonra tekrar deneyin."
                )
                .into(),
            );
            return;
        };
        self.project.sources.push(Source {
            name: name.clone(),
            kind: SourceKind::HfDataset {
                repo: repo.clone(),
                config: config.clone(),
                split: split.clone(),
                audio_col: audio_col.clone(),
                text_col: text_col.clone(),
            },
            weight,
            license,
            note: note.or_else(|| Some(crate::i18n::trf!("Hugging Face dataset {repo}.", "Hugging Face veri kümesi {repo}."))),
        });
        self.statuses
            .insert(name.clone(), SourceStatus::Working(crate::i18n::tr!("Fetching the dataset…", "Veri kümesi alınıyor…").into()));
        self.notice = None;
        let (events, wake) = (self.events_tx.clone(), self.waker.clone());
        let out_dir = self.dir.join("hf").join(&name);
        let token = self.token_store.get(HF_TOKEN_KEY);
        std::thread::spawn(move || {
            let event = match api.prep_hf(&HfPrep { repo, config, split, audio_col, text_col, limit, token, out_dir }) {
                Ok(job) => match crate::services::jobs::wait_status_with(
                    &api,
                    &job,
                    crate::i18n::tr!("Preparing the data failed. Try again.", "Veri hazırlanamadı. Tekrar deneyin.").into(),
                    crate::i18n::tr!("Preparing the data stopped.", "Veri hazırlama durdu.").into(),
                ) {
                    Ok(status) => match parse_prep_clips(&status) {
                        Some(clips) => TrainEvent::HfDone { source: name, clips },
                        None => TrainEvent::HfFailed {
                            source: name,
                            reason: crate::i18n::tr!("The dataset gave no clips.", "Veri kümesinden klip çıkmadı.").into(),
                        },
                    },
                    Err(e) => TrainEvent::HfFailed { source: name, reason: e },
                },
                Err(e) => TrainEvent::HfFailed { source: name, reason: e.to_string() },
            };
            let _ = events.send(event);
            wake();
        });
        self.save();
    }

    pub fn set_weight(&mut self, source: &str, weight: u32) {
        let weight = weight.clamp(1, 5);
        if let Some(s) = self.project.sources.iter_mut().find(|s| s.name == source) {
            s.weight = weight;
            self.save();
        }
    }

    /// Fill the data step from the named recipe: its settings, its HF sources
    /// (downloads start at once), its local sources (the user points at a folder).
    pub fn train_like(&mut self, name: &str) {
        // The recipe page closes and the Data tile shows the new sources.
        self.show_recipe = None;
        self.open_tile = Some(TrainTile::Data);
        let Some(recipe) = crate::train::recipe_page::recipe(name) else {
            self.notice = Some(crate::i18n::tr!("This recipe is not in the app.", "Bu tarif uygulamada yok.").into());
            return;
        };
        self.project.settings = recipe.settings.clone();
        self.sync_settings_fields();
        for src in recipe.sources {
            match src.kind {
                SourceKind::HfDataset { repo, config, split, audio_col, text_col } => {
                    self.add_hf_source(src.name, repo, config, split, audio_col, text_col, None, src.weight, src.license, src.note);
                }
                SourceKind::LocalFolder { .. } | SourceKind::LocalFiles { .. } => {
                    let name = unique_name(&self.project.sources, &src.name);
                    self.project.sources.push(Source {
                        name: name.clone(),
                        kind: SourceKind::LocalFolder { dir: String::new() },
                        weight: src.weight,
                        license: src.license,
                        note: src.note,
                    });
                    self.statuses.insert(name, SourceStatus::Ready);
                }
            }
        }
        self.show_recipe = None;
        self.save();
    }

    /// Ask for the folder behind an unpointed local source.
    pub fn pick_local_folder(&mut self, source: &str, tx: &mut rune::Tx) {
        let options = rune::FileDialogOptions {
            title: crate::i18n::tr!("Pick the clip folder", "Klip klasörünü seçin").into(),
            ..Default::default()
        };
        let source = source.to_string();
        tx.open_folder(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(dir)) => s.train.point_local_source(&source, &dir),
            Ok(None) => {}
            Err(e) => s.train.notice = Some(crate::i18n::trf!("The Open window could not open: {e}", "Aç penceresi açılamadı: {e}")),
        });
    }

    /// Point a local source at a folder and read its clips in.
    pub fn point_local_source(&mut self, source: &str, dir: &std::path::Path) {
        let Some(s) = self.project.sources.iter_mut().find(|x| x.name == source) else { return };
        s.kind = SourceKind::LocalFolder { dir: dir.to_string_lossy().into_owned() };
        s.note = Some(crate::i18n::tr!("Added from this folder: {}", "Bu klasörden eklendi: {}", dir.display()));
        let mut files: Vec<PathBuf> = Vec::new();
        if let Ok(entries) = std::fs::read_dir(dir) {
            for e in entries.flatten() {
                let path = e.path();
                if path.is_file() && has_media_ext(&path) {
                    files.push(path);
                }
            }
        }
        files.sort();
        if files.is_empty() {
            self.notice = Some(crate::i18n::tr!("No audio files in {}.", "{} içinde ses dosyası yok.", dir.display()));
            return;
        }
        self.statuses.insert(source.into(), SourceStatus::Working(crate::i18n::tr!("Reading the clips…", "Klipler okunuyor…").into()));
        self.ingest(source, files);
        self.save();
    }

    pub fn remove_source(&mut self, source: &str) {
        self.project.sources.retain(|s| s.name != source);
        self.project.clips.retain(|c| c.clip.source != source);
        self.statuses.remove(source);
        self.cleaning.remove(source);
        if self.review.as_deref() == Some(source) {
            self.review = None;
        }
        self.save();
    }

    /// Where the run trains (This PC is off below 12 GB, RunPod is coming later).
    pub fn set_target(&mut self, target: TrainTarget) {
        if self.project.target != target {
            self.project.target = target;
            self.save();
        }
    }

    /// What the run starts from: the base model or a checkpoint.
    pub fn set_start(&mut self, start: jeuvoice_core::train::StartFrom) {
        if self.project.settings.start_from != start {
            self.project.settings.start_from = start;
            self.save();
        }
    }

    /// Read the keychain user name again (after saving or forgetting a key).
    pub fn refresh_kaggle_user(&mut self) {
        self.kaggle_user = self.active_auth().map(|a| a.username);
    }

    /// The key the run uses: the active profile, else the single legacy key.
    fn active_auth(&self) -> Option<KaggleAuth> {
        if let Some(name) = self.active_profile.as_deref() {
            self.kaggle_store.load_profile(name).or_else(|| self.kaggle_store.load())
        } else {
            self.kaggle_store.load()
        }
    }

    /// Save the Kaggle form: into the active profile, else the single key.
    /// Empty user or key stays on the form.
    pub fn save_kaggle_key(&mut self) {
        let username = self.kaggle_user_field.text.trim().to_string();
        let key = self.kaggle_key_field.text.trim().to_string();
        if username.is_empty() || key.is_empty() {
            self.notice = Some(
                crate::i18n::tr!("Name the Kaggle user and paste the key.", "Kaggle kullanıcısını girin ve anahtarı yapıştırın.").into(),
            );
            return;
        }
        let auth = KaggleAuth { username, key };
        let done = match self.active_profile.clone() {
            Some(name) => self.kaggle_store.save_profile(&name, &auth),
            None => self.kaggle_store.save(&auth),
        };
        match done {
            Ok(()) => {
                self.notice = Some(crate::i18n::tr!("Saved the Kaggle key.", "Kaggle anahtarı kaydedildi.").into());
                self.show_kaggle_form = false;
                self.kaggle_user_field = TextEdit::new("");
                self.kaggle_key_field = TextEdit::new("");
                self.refresh_kaggle_user();
            }
            Err(e) => self.notice = Some(e.to_string()),
        }
    }

    /// Read a `kaggle.json` file into the keychain.
    pub fn import_kaggle_key(&mut self, path: &std::path::Path) {
        match jeuvoice_kaggle::import_kaggle_json(path) {
            Ok(auth) => match self.kaggle_store.save(&auth) {
                Ok(()) => {
                    self.notice = Some(crate::i18n::tr!("Saved the Kaggle key.", "Kaggle anahtarı kaydedildi.").into());
                    self.show_kaggle_form = false;
                    self.refresh_kaggle_user();
                }
                Err(e) => self.notice = Some(e.to_string()),
            },
            Err(e) => self.notice = Some(e.to_string()),
        }
    }

    /// Ask for a `kaggle.json` file and read it into the keychain.
    pub fn open_kaggle_import(&mut self, tx: &mut rune::Tx) {
        let options = rune::FileDialogOptions {
            title: crate::i18n::tr!("Import kaggle.json", "kaggle.json içe aktar").into(),
            file_name: Some("kaggle.json".into()),
            ..Default::default()
        }
        .filter(crate::i18n::tr!("Kaggle key", "Kaggle anahtarı"), &["json"]);
        tx.open_file(options, |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(path)) => s.train.import_kaggle_key(&path),
            Ok(None) => {}
            Err(e) => s.train.notice = Some(crate::i18n::trf!("The Open window could not open: {e}", "Aç penceresi açılamadı: {e}")),
        });
    }

    /// Forget the saved Kaggle key.
    pub fn forget_kaggle_key(&mut self) {
        match self.kaggle_store.delete() {
            Ok(()) => {
                self.notice = Some(crate::i18n::tr!("Removed the Kaggle key.", "Kaggle anahtarı kaldırıldı.").into());
                self.refresh_kaggle_user();
            }
            Err(e) => self.notice = Some(e.to_string()),
        }
    }

    /// Copy the settings into the edit fields.
    pub(crate) fn sync_settings_fields(&mut self) {
        let s = &self.project.settings;
        self.steps_field = TextEdit::new(&s.steps.to_string());
        self.lora_r_field = TextEdit::new(&s.lora_r.to_string());
        self.lora_alpha_field = TextEdit::new(&s.lora_alpha.to_string());
        self.batch_field = TextEdit::new(&s.batch_tokens.to_string());
        self.save_steps_field = TextEdit::new(&s.save_steps.to_string());
    }

    /// Parse the edit fields back into the settings.
    pub fn apply_settings(&mut self) {
        let parse = |t: &TextEdit, name: &str| {
            t.text
                .trim()
                .parse::<u32>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| crate::i18n::trf!("{name} takes a whole number above 0.", "{name} 0'dan büyük bir tam sayı alır."))
        };
        let settings = (|| {
            let steps = parse(&self.steps_field, crate::i18n::tr!("Steps", "Adım"))?;
            let lora_r = parse(&self.lora_r_field, "LoRA r")?;
            let lora_alpha = parse(&self.lora_alpha_field, "LoRA alpha")?;
            let batch_tokens = parse(&self.batch_field, crate::i18n::tr!("Batch tokens", "Toplu token"))?;
            let save_steps = parse(&self.save_steps_field, crate::i18n::tr!("Save steps", "Kayıt adımı"))?;
            Ok::<_, String>((steps, lora_r, lora_alpha, batch_tokens, save_steps))
        })();
        match settings {
            Ok((steps, lora_r, lora_alpha, batch_tokens, save_steps)) => {
                let s = &mut self.project.settings;
                s.steps = steps;
                s.lora_r = lora_r;
                s.lora_alpha = lora_alpha;
                s.batch_tokens = batch_tokens;
                s.save_steps = save_steps;
                self.notice = None;
                self.save();
            }
            Err(e) => self.notice = Some(e),
        }
    }

    /// Clips the run trains on: kept ones with their cleaned audio and text.
    pub fn included_clips(&self) -> Vec<crate::train::run::ClipRef> {
        self.project
            .clips
            .iter()
            .filter(|c| c.clip.excluded.is_none() && !c.clip.audio.is_empty())
            .map(|c| crate::train::run::ClipRef { id: c.clip.id.clone(), audio: c.clip.audio.clone(), text: c.clip.text.clone() })
            .collect()
    }

    /// The next free run name: `run-1`, `run-2`, …
    pub fn next_run_name(&self) -> String {
        for n in 1.. {
            let name = format!("run-{n}");
            if !self.dir.join("runs").join(&name).exists() {
                return name;
            }
        }
        unreachable!()
    }

    /// Whether a run is going now (polling, uploading or downloading).
    pub fn run_active(&self) -> bool {
        matches!(self.run.as_ref().map(|r| r.state), Some(RunState::Queued | RunState::Running))
    }

    /// A client for the run: the injected one, or the keychain key.
    fn kaggle_client(&mut self) -> Option<Arc<dyn KaggleClient>> {
        if self.client.is_none()
            && let Some(auth) = self.active_auth()
        {
            self.client = Some(Arc::new(jeuvoice_kaggle::Kaggle::new(auth)));
        }
        self.client.clone()
    }

    /// Start the confirmed run on Kaggle: manifests, bundle, upload, push, poll.
    pub fn start_run(&mut self) {
        self.confirm_start = false;
        if self.run_active() {
            return;
        }
        if self.project.target != TrainTarget::Kaggle {
            self.notice =
                Some(crate::i18n::tr!("Pick Kaggle under “Where to train” first.", "Önce “Eğitim yeri” altında Kaggle'ı seçin.").into());
            return;
        }
        let Some(kaggle) = self.kaggle_client() else {
            self.notice = Some(crate::i18n::tr!("Add your Kaggle key first.", "Önce Kaggle anahtarınızı ekleyin.").into());
            self.show_kaggle_form = true;
            return;
        };
        let Some(engine) = self.engine_api.clone() else {
            self.notice = Some(
                crate::i18n::tr!(
                    "The voice engine is off. Open the Voice tab once to start it.",
                    "Ses motoru kapalı. Başlatmak için Ses sekmesini bir kez açın."
                )
                .into(),
            );
            return;
        };
        let clips = self.included_clips();
        if clips.is_empty() {
            self.notice = Some(
                crate::i18n::tr!("Add clips first: there is nothing to train on.", "Önce klip ekleyin: eğitilecek bir şey yok.").into(),
            );
            return;
        }
        let run_name = self.next_run_name();
        let req = crate::train::run::StartRequest {
            project_dir: self.dir.clone(),
            project_name: self.project.name.clone(),
            run_name,
            clips,
            sources: self.project.sources.iter().map(|s| (s.name.clone(), s.weight)).collect(),
            settings: self.project.settings.clone(),
            train_template: jeuvoice_core::kaggle_bundle::train_template(),
            owner: self.kaggle_user.clone().unwrap_or_default(),
            engine,
            kaggle,
            poll_interval: self.run_poll_interval,
        };
        self.run_status = None;
        self.run_log.clear();
        self.losses.clear();
        self.checkpoints.clear();
        self.upload = None;
        self.download = None;
        let (events, waker) = (self.run_events_tx.clone(), self.waker.clone());
        self.polling = true;
        std::thread::spawn(move || crate::train::run::start_run(req, events, waker));
    }

    /// A Queued or Running `run.json` keeps polling after an app restart.
    /// Only the poll loop resumes: manifests, bundle and push already happened.
    pub fn resume_if_active(&mut self) {
        if self.polling {
            return;
        }
        let Some(record) = self.run.clone() else { return };
        if !matches!(record.state, RunState::Queued | RunState::Running) {
            return;
        }
        let Some(kaggle) = self.client.clone() else { return };
        let run_dir = self.dir.join("runs").join(&record.name);
        // Rebuild what the last session already found.
        self.bundle_path = std::fs::read_dir(&run_dir)
            .ok()
            .and_then(|entries| entries.flatten().map(|e| e.path()).find(|p| p.extension().is_some_and(|e| e == "zip")));
        self.checkpoints = crate::train::run::find_checkpoints(&run_dir);
        self.losses = crate::train::run::find_file(&run_dir, "train.log")
            .and_then(|p| std::fs::read_to_string(p).ok())
            .map(|t| crate::train::run::parse_losses(&t))
            .unwrap_or_default();
        let kernel = record.kernel.clone();
        let interval = self.run_poll_interval;
        let (events, waker) = (self.run_events_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            crate::train::run::poll_loop(&kaggle, interval, &run_dir, &kernel, &events, &waker);
        });
        self.polling = true;
    }

    /// "Download bundle only": save the zip and the notebook with a Save dialog.
    /// Builds the bundle first when the run never got that far.
    pub fn export_bundle(&mut self, tx: &mut rune::Tx) {
        if let Some(path) = self.bundle_path.clone().filter(|p| p.is_file()) {
            self.save_bundle_dialog(tx, path);
            return;
        }
        if self.run_active() || self.included_clips().is_empty() {
            self.notice = Some(
                crate::i18n::tr!("There is no bundle yet. Start the run first.", "Henüz paket yok. Önce çalıştırmayı başlatın.").into(),
            );
            return;
        }
        let Some(engine) = self.engine_api.clone() else {
            self.notice = Some(
                crate::i18n::tr!(
                    "The voice engine is off. Open the Voice tab once to start it.",
                    "Ses motoru kapalı. Başlatmak için Ses sekmesini bir kez açın."
                )
                .into(),
            );
            return;
        };
        self.export_pending = true;
        self.notice = Some(crate::i18n::tr!("Building the bundle…", "Paket hazırlanıyor…").into());
        // A fixed scratch folder: never confused with a real run.
        let run_name = "bundle-only".to_string();
        let (events, waker) = (self.run_events_tx.clone(), self.waker.clone());
        let project_dir = self.dir.clone();
        let project_name = self.project.name.clone();
        let clips = self.included_clips();
        let sources: Vec<(String, u32)> = self.project.sources.iter().map(|s| (s.name.clone(), s.weight)).collect();
        let settings = self.project.settings.clone();
        std::thread::spawn(move || {
            match crate::train::run::build_bundle_flow(
                &project_dir,
                &run_name,
                &project_name,
                &clips,
                &sources,
                &settings,
                &jeuvoice_core::kaggle_bundle::train_template(),
                &engine,
            ) {
                Ok(built) => {
                    let _ = events.send(RunEvent::BundleReady(built.bundle));
                    waker();
                }
                Err(e) => {
                    let _ = events.send(RunEvent::RunFailed(e));
                    waker();
                }
            }
        });
    }

    fn save_bundle_dialog(&mut self, tx: &mut rune::Tx, path: PathBuf) {
        let stem = path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "bundle".into());
        let options = rune::FileDialogOptions {
            title: crate::i18n::tr!("Save the Kaggle bundle", "Kaggle paketini kaydet").into(),
            directory: path.parent().map(Path::to_path_buf),
            file_name: Some(format!("{stem}.zip")),
            ..Default::default()
        }
        .filter("Zip", &["zip"]);
        tx.save_file(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(to)) => s.train.finish_bundle_export(to),
            Ok(None) => s.train.export_pending = false,
            Err(e) => s.train.notice = Some(crate::i18n::trf!("The Save window could not open: {e}", "Kaydet penceresi açılamadı: {e}")),
        });
    }

    fn finish_bundle_export(&mut self, to: PathBuf) {
        self.export_pending = false;
        let Some(from) = self.bundle_path.clone() else { return };
        let out = (|| {
            std::fs::copy(&from, &to).map_err(|e| crate::i18n::trf!("The bundle could not be saved: {e}", "Paket kaydedilemedi: {e}"))?;
            let nb_to = to.with_extension("ipynb");
            let nb_from = from.parent().map(|d| d.join("notebook.ipynb"));
            if let Some(nb_from) = nb_from.filter(|p| p.is_file()) {
                std::fs::copy(&nb_from, &nb_to)
                    .map_err(|e| crate::i18n::trf!("The notebook could not be saved: {e}", "Not defteri kaydedilemedi: {e}"))?;
            }
            Ok::<_, String>(nb_to)
        })();
        match out {
            Ok(nb_to) => {
                self.notice = Some(crate::i18n::tr!(
                    "Saved {} and {}.",
                    "{} ve {} kaydedildi.",
                    to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                    nb_to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                ));
            }
            Err(e) => self.notice = Some(e),
        }
    }

    /// Drain run worker news. `true` when the view changed.
    fn poll_run(&mut self, tx: &mut rune::Tx) -> bool {
        let mut changed = false;
        while let Ok(e) = self.run_events.try_recv() {
            changed = true;
            match e {
                RunEvent::UploadProgress(done, total) => self.upload = Some((done, total)),
                RunEvent::Started(record) => {
                    self.run = Some(record.clone());
                    self.polling = true;
                    self.upload = None;
                    self.notice = None;
                    self.save_record(&record);
                }
                RunEvent::Status(status) => {
                    let state = match status.state {
                        jeuvoice_kaggle::KernelState::Queued => RunState::Queued,
                        jeuvoice_kaggle::KernelState::Running => RunState::Running,
                        jeuvoice_kaggle::KernelState::Complete
                        | jeuvoice_kaggle::KernelState::Error
                        | jeuvoice_kaggle::KernelState::Cancelled => continue,
                    };
                    self.run_status = Some(status);
                    if let Some(r) = self.run.as_mut() {
                        r.state = state;
                        let record = r.clone();
                        self.save_record(&record);
                    }
                }
                RunEvent::LogTail(tail) => {
                    self.run_log = tail.lines().map(str::to_string).collect();
                    self.losses = crate::train::run::parse_losses(&tail);
                }
                RunEvent::PollFailed(message) => {
                    // Transient: the loop keeps polling, the notice shows it.
                    self.notice = Some(message);
                }
                RunEvent::DownloadProgress(done, total) => self.download = Some((done, total)),
                RunEvent::Downloaded { checkpoints, losses } => {
                    self.checkpoints = checkpoints;
                    self.download = None;
                    self.polling = false;
                    if !losses.is_empty() {
                        self.losses = losses;
                    }
                    if let Some(r) = self.run.as_mut() {
                        r.state = RunState::Complete;
                        r.message = None;
                        let record = r.clone();
                        self.save_record(&record);
                    }
                }
                RunEvent::RunFailed(message) => {
                    self.polling = false;
                    if let Some(r) = self.run.as_mut() {
                        r.state = RunState::Error;
                        r.message = Some(message.clone());
                        let record = r.clone();
                        self.save_record(&record);
                    } else {
                        self.notice = Some(message);
                    }
                }
                RunEvent::RunCancelled => {
                    self.polling = false;
                    if let Some(r) = self.run.as_mut() {
                        r.state = RunState::Cancelled;
                        r.message = Some(crate::i18n::tr!("The run was cancelled.", "Çalıştırma iptal edildi.").into());
                        let record = r.clone();
                        self.save_record(&record);
                    }
                }
                RunEvent::BundleReady(path) => {
                    self.bundle_path = Some(path.clone());
                    // "Download bundle only" before the run built one waits for this.
                    if self.export_pending {
                        self.export_pending = false;
                        self.save_bundle_dialog(tx, path);
                    }
                }
                RunEvent::CkDone { checkpoint, wav } => {
                    self.ck_working = None;
                    self.ck_replays.retain(|(c, _)| c != &checkpoint);
                    self.ck_replays.push((checkpoint, wav));
                    while self.ck_replays.len() > 2 {
                        self.ck_replays.remove(0);
                    }
                    // Play the fresh take at once.
                    if let Some((_, path)) = self.ck_replays.last() {
                        let path = path.clone();
                        self.replay_file(&path);
                    }
                }
                RunEvent::CkFailed(message) => {
                    self.ck_working = None;
                    self.notice = Some(message);
                }
            }
        }
        changed
    }

    fn save_record(&self, record: &RunRecord) {
        let _ = crate::train::run::save_record(&self.dir.join("runs").join(&record.name), record);
    }

    /// Leave a clip out of the mix (`excluded`), or bring it back.
    pub fn set_excluded(&mut self, id: &str, excluded: bool) {
        if let Some(c) = self.project.clips.iter_mut().find(|c| c.clip.id == id) {
            c.clip.excluded = excluded.then(|| "Left out in Review.".to_string());
            self.save();
        }
    }

    pub fn set_text(&mut self, id: &str, text: &str) {
        if let Some(c) = self.project.clips.iter_mut().find(|c| c.clip.id == id) {
            let text = text.trim().to_string();
            if c.clip.text != text {
                c.clip.text = text;
                self.save();
            }
        }
    }

    /// Play a kept checkpoint replay (or pause it).
    pub fn replay_file(&mut self, path: &Path) {
        if self.player.is_playing_for(PlayerOwner::Train) {
            if let Some(pb) = self.player.player(PlayerOwner::Train) {
                pb.pause();
            }
            return;
        }
        match audio::decode(path) {
            Ok(a) => {
                self.player.load(PlayerOwner::Train, a);
                if let Some(pb) = self.player.player(PlayerOwner::Train) {
                    pb.play();
                }
                if let Some(e) = self.player.take_error() {
                    self.notice = Some(e);
                }
            }
            Err(e) => self.notice = Some(crate::core_text::audio_error(&e)),
        }
    }

    /// Play or pause a review clip through the shared sound player.
    pub fn toggle_play(&mut self, id: &str) {
        let clip = self.project.clips.iter().find(|c| c.clip.id == id);
        let Some(path) = clip.map(|c| c.clip.audio.clone()) else { return };
        if self.player.is_playing_for(PlayerOwner::Train) {
            if let Some(pb) = self.player.player(PlayerOwner::Train) {
                pb.pause();
            }
            return;
        }
        match audio::decode(Path::new(&path)) {
            Ok(a) => {
                self.player.load(PlayerOwner::Train, a);
                if let Some(pb) = self.player.player(PlayerOwner::Train) {
                    pb.play();
                }
                if let Some(e) = self.player.take_error() {
                    self.notice = Some(e);
                }
            }
            Err(e) => self.notice = Some(crate::core_text::audio_error(&e)),
        }
    }

    /// Drain worker news, speech results and the edit field. `true` when the
    /// view changed.
    pub(crate) fn poll(&mut self, settings: &Settings, tx: &mut rune::Tx) -> bool {
        let mut changed = self.poll_run(tx);
        while let Ok(e) = self.events.try_recv() {
            changed = true;
            self.take_event(e, settings);
        }
        let mut finished = Vec::new();
        let mut results = Vec::new();
        {
            for (ticket, (source, id, handle)) in &mut self.tickets {
                for u in handle.drain() {
                    changed = true;
                    if matches!(u, Update::Progress(_)) {
                        continue;
                    }
                    finished.push(*ticket);
                    results.push((source.clone(), id.clone(), u));
                }
            }
        }
        for ticket in finished {
            self.tickets.remove(&ticket);
        }
        for (source, id, u) in results {
            match u {
                Update::Progress(_) => {}
                Update::Done(t) => {
                    let text = t.words.iter().map(|w| w.text.as_str()).collect::<Vec<_>>().join(" ");
                    self.pending.remove(&id);
                    self.set_text_quiet(&id, &text);
                    self.maybe_start_clean(&source);
                    self.save();
                }
                Update::Failed(e) => {
                    self.pending.remove(&id);
                    self.notice = Some(crate::i18n::trf!("Whisper could not hear a clip: {e}", "Whisper bir klibi duyamadı: {e}"));
                    self.maybe_start_clean(&source);
                    self.save();
                }
            }
        }
        // The open text field writes back as the user types.
        if let Some(id) = self.editing.clone()
            && self.project.clips.iter().find(|c| c.clip.id == id).is_some_and(|c| c.clip.text != self.edit_field.text)
        {
            self.set_text(&id, &self.edit_field.text.clone());
            changed = true;
        }
        changed
    }

    fn take_event(&mut self, e: TrainEvent, settings: &Settings) {
        match e {
            TrainEvent::Decoded { source, id, samples } => {
                let opts = jeuvoice_whisper::TranscribeOptions { language: settings.whisper_language.clone(), use_gpu: settings.use_gpu };
                let handle = self.speech.submit_samples(samples, opts);
                self.tickets.insert(handle.ticket(), (source, id, handle));
                self.set_status_quiet();
            }
            TrainEvent::DecodeFailed { source, id, reason } => {
                self.pending.remove(&id);
                if let Some(c) = self.project.clips.iter_mut().find(|c| c.clip.id == id) {
                    c.clip.excluded = Some(reason);
                }
                self.maybe_start_clean(&source);
                self.save();
            }
            TrainEvent::HfDone { source, clips } => {
                let mut silent: Vec<(String, PathBuf)> = Vec::new();
                for p in clips {
                    let id = format!("{source}-{}", p.id);
                    self.project.clips.push(TrainClip {
                        clip: Clip {
                            id: id.clone(),
                            audio: p.audio.clone(),
                            text: p.text.clone(),
                            duration_s: 0.0,
                            source: source.clone(),
                            excluded: p.excluded.clone(),
                        },
                        band_khz: 0.0,
                    });
                    if p.excluded.is_none() && p.text.is_empty() {
                        self.pending.insert(id.clone());
                        silent.push((id, PathBuf::from(p.audio)));
                    }
                }
                if !silent.is_empty() {
                    let names: Vec<String> = silent.iter().map(|(id, _)| id.clone()).collect();
                    let paths: Vec<PathBuf> = silent.into_iter().map(|(_, p)| p).collect();
                    self.decode_ids_on_worker(source.clone(), names, paths);
                    if let Some(s) = self.statuses.get_mut(&source) {
                        *s = SourceStatus::Working(crate::i18n::tr!("Hearing the clips…", "Klipler dinleniyor…").into());
                    }
                }
                self.maybe_start_clean(&source);
                self.save();
            }
            TrainEvent::HfFailed { source, reason } => {
                self.statuses.insert(source, SourceStatus::Failed(reason));
                self.save();
            }
            TrainEvent::Cleaned { source, clips } => {
                self.cleaning.remove(&source);
                for p in clips {
                    if let Some(c) = self.project.clips.iter_mut().find(|c| c.clip.source == source && c.clip.id == p.id) {
                        if !p.audio.is_empty() {
                            c.clip.audio = p.audio;
                        }
                        c.clip.duration_s = p.duration_s;
                        c.band_khz = p.band_khz;
                        if p.excluded.is_some() {
                            c.clip.excluded = p.excluded;
                        }
                    }
                }
                self.statuses.insert(source, SourceStatus::Ready);
                self.save();
            }
            TrainEvent::CleanFailed { source, reason } => {
                self.cleaning.remove(&source);
                self.statuses.insert(source, SourceStatus::Failed(reason));
                self.save();
            }
        }
    }

    /// Start `/prep/clean` once every clip of the source has text (or Whisper
    /// gave up on it).
    fn maybe_start_clean(&mut self, source: &str) {
        if self.cleaning.contains(source) {
            return;
        }
        let waiting = self.project.clips.iter().any(|c| c.clip.source == source && self.pending.contains(&c.clip.id));
        if waiting {
            return;
        }
        if !self.project.clips.iter().any(|c| c.clip.source == source && c.clip.excluded.is_none()) {
            self.statuses.insert(source.into(), SourceStatus::Ready);
            return;
        }
        let Some(api) = self.engine_api.clone() else {
            self.statuses
                .insert(source.into(), SourceStatus::Failed(crate::i18n::tr!("The voice engine is off.", "Ses motoru kapalı.").into()));
            return;
        };
        let pairs: Vec<(String, String)> = self
            .project
            .clips
            .iter()
            .filter(|c| c.clip.source == source && c.clip.excluded.is_none())
            .map(|c| (c.clip.id.clone(), c.clip.audio.clone()))
            .collect();
        self.cleaning.insert(source.into());
        self.statuses.insert(source.into(), SourceStatus::Working(crate::i18n::tr!("Cleaning the clips…", "Klipler temizleniyor…").into()));
        let (events, wake) = (self.events_tx.clone(), self.waker.clone());
        let source = source.to_string();
        let out_dir = self.dir.join("clean").join(&source);
        std::thread::spawn(move || {
            let event = match api.prep_clean(&pairs, &out_dir) {
                Ok(job) => match crate::services::jobs::wait_status_with(
                    &api,
                    &job,
                    crate::i18n::tr!("Preparing the data failed. Try again.", "Veri hazırlanamadı. Tekrar deneyin.").into(),
                    crate::i18n::tr!("Preparing the data stopped.", "Veri hazırlama durdu.").into(),
                ) {
                    Ok(status) => match parse_prep_clips(&status) {
                        Some(clips) => TrainEvent::Cleaned { source, clips },
                        None => TrainEvent::CleanFailed {
                            source,
                            reason: crate::i18n::tr!("The cleaning gave no clips.", "Temizlikten klip çıkmadı.").into(),
                        },
                    },
                    Err(e) => TrainEvent::CleanFailed { source, reason: e },
                },
                Err(e) => TrainEvent::CleanFailed { source, reason: e.to_string() },
            };
            let _ = events.send(event);
            wake();
        });
    }

    fn decode_ids_on_worker(&self, source: String, ids: Vec<String>, files: Vec<PathBuf>) {
        let (events, wake) = (self.events_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            for (id, path) in ids.into_iter().zip(files) {
                let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| id.clone());
                match audio::decode(&path) {
                    Ok(a) => {
                        let _ = events.send(TrainEvent::Decoded { source: source.clone(), id, samples: Arc::new(to_whisper(&a)) });
                    }
                    Err(_) => {
                        let _ = events.send(TrainEvent::DecodeFailed {
                            source: source.clone(),
                            id,
                            reason: crate::i18n::trf!("JeuVoice cannot read this file: {name}.", "JeuVoice bu dosyayı okuyamıyor: {name}."),
                        });
                    }
                }
            }
            wake();
        });
    }

    fn set_status_quiet(&mut self) {
        for (source, id, _) in self.tickets.values() {
            if self.pending.contains(id)
                && let Some(s) = self.statuses.get_mut(source)
                && matches!(s, SourceStatus::Working(_))
            {
                *s = SourceStatus::Working(crate::i18n::tr!("Hearing the clips…", "Klipler dinleniyor…").into());
            }
        }
    }

    fn set_text_quiet(&mut self, id: &str, text: &str) {
        if let Some(c) = self.project.clips.iter_mut().find(|c| c.clip.id == id) {
            c.clip.text = text.to_string();
        }
    }

    fn save(&self) {
        self.saver.send(self.project.clone(), self.dir.clone(), "train_project.json", |_| {});
    }

    /// Save on this thread, for a test that reads the file at once.
    #[cfg(test)]
    pub fn save_now_for_tests(&self) {
        let _ = jeuvoice_core::project::save_json(&self.project, &self.dir, "train_project.json");
    }
}

fn has_media_ext(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| MEDIA.contains(&e.to_lowercase().as_str()))
}

fn nonempty(text: &str, fallback: &str) -> String {
    let text = text.trim();
    if text.is_empty() { fallback.into() } else { text.into() }
}

pub(crate) fn unique_name(sources: &[Source], base: &str) -> String {
    if !sources.iter().any(|s| s.name == base) {
        return base.into();
    }
    for n in 2.. {
        let name = format!("{base} {n}");
        if !sources.iter().any(|s| s.name == name) {
            return name;
        }
    }
    unreachable!()
}
