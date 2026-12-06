//! The automatic burst fix: detect burst words, inpaint each one twice, keep a fix when the
//! detector and Whisper agree, and rebuild the take.
//!
//! The loop has two phases so the 4 GB card holds one model at a time:
//!
//! 1. The voice model loads once. Every flagged word gets three inpaint candidates with
//!    different seeds. The candidate audio stays in memory, and the voice model is not touched.
//! 2. The voice model is freed. Whisper runs on a short window around each candidate word to
//!    check the text. The detector then scores the candidate word, and the best candidate that
//!    passes the keep rule replaces its part. Every changed paragraph is transcribed once for
//!    the new word times.
//!
//! The picker ranks the candidates by the word's mel band-0 max, lowest first. The automatic
//! rule is `jeuvoice_core::burst::keep_band`: the word text must match, the band-0 max must be
//! the lowest of the candidates, and it must sit at least 3 dB under the original word.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use jeuvoice_core::audio::{self, Audio};
use jeuvoice_core::burst::{BurstDetector, MEL_BAND0_MAX, TakeFeatures, WordScore, keep_band};
use jeuvoice_core::project::{Project, Take, TakePart};
use jeuvoice_core::transcript::Word;
use jeuvoice_omnivoice::inpaint::{CONTEXT_S, PAD_S, TimedWord, context_window, pick_span, take_frames};
use jeuvoice_omnivoice::join::join_parts;
use jeuvoice_omnivoice::token_file;
use jeuvoice_whisper::{TranscribeOptions, Transcriber};
use serde::Serialize;

use crate::services::engine_api::{EngineApi, JobId};
use crate::services::jobs::{JobEnd, wait_job};
use crate::voice::state::{read_part, resolved_adapter, write_wav_16};
use crate::voice::take_parts::{self, NewPart, TakeParts};

const RATE: u32 = 24_000;
/// Three inpaint seeds per word: the picker shows three takes, and the automatic mode picks
/// the best of three.
pub const CANDIDATE_SEEDS: [u64; 3] = [101, 102, 103];
/// The three seeds of "Try 3 more". Each click moves to the next group.
pub fn more_seeds(group: usize) -> [u64; 3] {
    let base = 201 + 100 * group as u64;
    [base, base + 1, base + 2]
}
/// The guard window grows by this many seconds around the word.
const GUARD_PAD_S: f64 = 1.0;

/// One word the detector marks on the timeline.
#[derive(Clone, Debug, PartialEq)]
pub struct BurstFlag {
    /// The word index in the joined timeline, for the waveform mark.
    pub index: usize,
    pub para: usize,
    pub local: usize,
    pub word: String,
    pub prob: f32,
}

/// One changed word of an autofix run. The take before the fix still sits in the project, so the
/// user can listen to both and put it back.
#[derive(Clone, Debug, PartialEq)]
pub struct BurstChange {
    pub para: usize,
    /// The word index in the paragraph after the fix.
    pub local: usize,
    /// The word index in the paragraph before the fix.
    pub before_local: usize,
    pub word: String,
    pub before_take: u32,
    pub after_take: u32,
    pub before_words: Vec<Word>,
    pub old_p: f32,
    pub new_p: f32,
    /// The word times in the paragraph after the fix, for the A/B listen.
    pub start: f64,
    pub end: f64,
}

/// What one autofix run did, for the notice and the handoff note.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AutofixStats {
    pub words: usize,
    pub kept: usize,
    pub candidates: usize,
    /// Candidates decoded in a short window instead of the whole part.
    pub windowed: usize,
    /// Candidates that needed the whole part.
    pub whole: usize,
    /// Seconds for the loop after the model load.
    pub seconds: f64,
}

impl AutofixStats {
    /// Mean seconds per attempted word, without the model load.
    pub fn per_word_mean(&self) -> f64 {
        self.seconds / self.words.max(1) as f64
    }
}

/// One word to fix.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub para: usize,
    pub local: usize,
    pub word: String,
    /// The word start before the fix, to find it again after a part re-render.
    pub start: f64,
    /// The number of the same normalized word before this one in its paragraph.
    pub occurrence: usize,
}

impl Target {
    /// The target of timeline word `i` of a project.
    pub fn for_timeline(project: &Project, i: usize) -> Option<Self> {
        let (para, local) = para_word_at(project, i)?;
        let p = project.paragraphs.iter().find(|p| p.index == para)?;
        let word = p.words.get(local)?;
        let key = norm(&word.text);
        let occurrence = p.words[..local].iter().filter(|w| norm(&w.text) == key).count();
        Some(Self { para, local, word: word.text.clone(), start: word.start, occurrence })
    }

    /// The targets of the detector flags, deduplicated by paragraph and word.
    pub fn for_flags(project: &Project, flags: &[BurstFlag]) -> Vec<Self> {
        let mut out: Vec<Self> = Vec::new();
        for flag in flags {
            if let Some(t) = Self::for_timeline(project, flag.index)
                && !out.iter().any(|o| o.para == t.para && o.word == t.word && o.occurrence == t.occurrence)
            {
                out.push(t);
            }
        }
        out
    }
}

pub enum AutofixEvent {
    Progress(String),
    /// The engine job in hand, so the tab can cancel it.
    Job(JobId),
    Done {
        project: Project,
        changes: Vec<BurstChange>,
        /// The candidate takes of a picker run, one entry per word.
        picks: Vec<BurstPick>,
        stats: AutofixStats,
        stopped: bool,
    },
    Failed(String),
}

/// One scored candidate take of a picker word.
#[derive(Clone, Debug, PartialEq)]
pub struct PickCandidate {
    pub take: u32,
    pub prob: f32,
    /// The word's mel band-0 maximum in dB: the picker rank.
    pub band0: f32,
    /// The inpaint seed that made this take.
    pub seed: u64,
    /// The 129 v1 features of the candidate word, for the training log.
    pub features: Vec<f32>,
}

/// The candidate takes of one flagged word, for the burst picker.
#[derive(Clone, Debug, PartialEq)]
pub struct BurstPick {
    pub para: usize,
    /// The word index in the paragraph.
    pub local: usize,
    pub word: String,
    pub occurrence: usize,
    pub old_p: f32,
    /// The original word's band-0 max, the bar of the automatic rule.
    pub old_band0: f32,
    /// The 129 v1 features of the original word, for the training log.
    pub old_features: Vec<f32>,
    /// The takes in the order the loop scored them.
    pub candidates: Vec<PickCandidate>,
    /// The take that was in use before the run.
    pub before_take: u32,
    pub before_words: Vec<Word>,
}

/// The picker rank of a candidate: the word's band-0 max, lowest first. The probability breaks
/// a tie, so the order is total.
pub fn rank_key(c: &PickCandidate) -> (f32, f32) {
    (c.band0, c.prob)
}

/// The picker order: the lowest band-0 max first.
pub fn rank_cmp(a: &PickCandidate, b: &PickCandidate) -> std::cmp::Ordering {
    let (ab, ap) = rank_key(a);
    let (bb, bp) = rank_key(b);
    ab.total_cmp(&bb).then(ap.total_cmp(&bp))
}

impl BurstPick {
    /// The take with the lowest band-0 max.
    pub fn best(&self) -> Option<u32> {
        self.candidates.iter().min_by(|a, b| rank_cmp(a, b)).map(|c| c.take)
    }

    /// The score of `take`, or `None` when the take is not in this pick.
    pub fn score(&self, take: u32) -> Option<f32> {
        self.candidate(take).map(|c| c.prob)
    }

    /// The band-0 max of `take`, or `None` when the take is not in this pick.
    pub fn band0(&self, take: u32) -> Option<f32> {
        self.candidate(take).map(|c| c.band0)
    }

    pub fn candidate(&self, take: u32) -> Option<&PickCandidate> {
        self.candidates.iter().find(|c| c.take == take)
    }
}

/// Detect the burst words of every paragraph of a project. The mel front end is cheap, so this
/// runs on the UI thread after a render and after every fix.
pub fn detect_project(project: &Project, projects_dir: &Path) -> Vec<BurstFlag> {
    let detector = BurstDetector::load_default();
    let audio_dir = projects_dir.join(&project.name).join("audio");
    let mut out = Vec::new();
    let mut index = 0;
    for para in &project.paragraphs {
        if let Some(take) = para.takes.get(para.base_take)
            && let Ok(audio) = audio::decode(&audio_dir.join(&take.file))
        {
            let samples16 = audio::to_whisper(&audio);
            let features = detector.prepare(&samples16);
            for (local, w) in para.words.iter().enumerate() {
                let score = WordScore { text: w.text.clone(), start: w.start, end: w.end, index: local, total: para.words.len() };
                let p = detector.probability(&features, &score);
                if p >= detector.threshold() {
                    out.push(BurstFlag { index: index + local, para: para.index, local, word: w.text.clone(), prob: p });
                }
            }
        }
        index += para.words.len();
    }
    out
}

/// Run the whole loop. Blocking: call it on a worker thread.
#[allow(clippy::too_many_arguments)]
pub fn run(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: jeuvoice_core::preset::Preset,
    store: Arc<dyn crate::settings::TokenStore>,
    settings: crate::settings::Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    mut project: Project,
    projects_dir: PathBuf,
    language: String,
    use_gpu: bool,
    targets: Vec<Target>,
    // The seeds of the three candidates.
    seeds: [u64; 3],
    // True: keep every candidate as a take and score it, for the picker. False: the automatic
    // mode picks the best candidate of each word and applies it.
    pick: bool,
    cancel: Arc<AtomicBool>,
    say: impl Fn(AutofixEvent) + Send + 'static,
) {
    let fail = |e: String| say(AutofixEvent::Failed(e));
    if targets.is_empty() {
        return say(AutofixEvent::Done {
            project,
            changes: Vec::new(),
            picks: Vec::new(),
            stats: AutofixStats::default(),
            stopped: false,
        });
    }
    say(AutofixEvent::Progress(crate::i18n::tr!("Preparing the voice model…", "Ses modeli hazırlanıyor…").into()));
    if let Err(e) = crate::services::clone_prompt::release() {
        return fail(e);
    }
    let adapter_dir = match resolved_adapter(&api, &preset, &settings, store.as_ref()) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    say(AutofixEvent::Progress(crate::i18n::tr!("Loading the voice model…", "Ses modeli yükleniyor…").into()));
    let load = match api.load(&preset.model.base, adapter_dir.as_deref(), preset.adapter_strength(), "auto") {
        Ok(job) => job,
        Err(e) => return fail(e.to_string()),
    };
    if wait_job(&api, &load, Duration::from_secs(600)) != JobEnd::Done {
        return fail(crate::i18n::tr!("The voice model could not be loaded.", "Ses modeli yüklenemedi.").into());
    }
    let loop_started = Instant::now();

    let audio_dir = projects_dir.join(&project.name).join("audio");
    let work_dir = audio_dir.join(".autofix");
    let _ = std::fs::remove_dir_all(&work_dir);
    if std::fs::create_dir_all(&work_dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let detector = BurstDetector::load_default();
    let pause = project.render.pause.max(0.0);
    let mut works: HashMap<usize, Work> = HashMap::new();
    let mut stats = AutofixStats { words: targets.len(), ..AutofixStats::default() };
    let mut stopped = false;
    let total = targets.len();

    // Phase 1: the voice model renders both candidates of every word. No model switch here.
    let mut planned: Vec<Planned> = Vec::new();
    for (n, target) in targets.iter().enumerate() {
        if cancel.load(Ordering::SeqCst) {
            stopped = true;
            break;
        }
        let shown = n + 1;
        let word = target.word.clone();
        say(AutofixEvent::Progress(crate::i18n::trf!(
            "Fixing {shown} of {total}: {word}…",
            "{shown}/{total} düzeltiliyor: {word}…"
        )));
        if !works.contains_key(&target.para) {
            match load_work(&project, &audio_dir, target.para, &detector, pause) {
                Ok(w) => {
                    works.insert(target.para, w);
                }
                Err(e) => return fail(e),
            }
        }
        let Some(work) = works.get(&target.para) else { continue };
        let Some(local) = find_target(&work.words, target) else {
            continue;
        };
        let plan = match plan_for(&detector, work, local) {
            Ok(p) => p,
            Err(e) => return fail(e),
        };
        let old_p = work.features_score(local, &detector);
        let old_score = WordScore {
            text: target.word.clone(),
            start: work.words[local].start,
            end: work.words[local].end,
            index: local,
            total: work.words.len(),
        };
        let old_features = detector.features(&work.features, &old_score);
        let old_band0 = old_features.get(MEL_BAND0_MAX).copied().unwrap_or(0.0);
        let mut candidates = Vec::new();
        let mut cancelled = false;
        for seed in seeds {
            if cancel.load(Ordering::SeqCst) {
                cancelled = true;
                break;
            }
            let base = project.render.base_seed + 2000 * (work.take_id as u64 + 1) + seed;
            let req = render_request(&project, &preset, &ref_audio, &ref_prompt, &audio_dir, target.para, base);
            let spec = crate::services::engine_api::InpaintSpec {
                take_wav: work.take.clone(),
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
            let job = match api.inpaint(&req, &spec) {
                Ok(job) => job,
                Err(e) => return fail(e.to_string()),
            };
            say(AutofixEvent::Job(job.clone()));
            match wait_job(&api, &job, Duration::from_secs(1800)) {
                JobEnd::Done => {}
                JobEnd::Cancelled => {
                    cancelled = true;
                    break;
                }
                JobEnd::Failed => {
                    let why = api.job(&job).ok().and_then(|s| s.error).unwrap_or_default();
                    let message = if why.is_empty() {
                        crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").to_string()
                    } else {
                        crate::i18n::trf!("The render failed: {why}", "Seslendirme başarısız oldu: {why}")
                    };
                    return fail(message);
                }
            }
            let result = match api.job(&job).ok().and_then(|s| s.render_result()) {
                Some(r) => r,
                None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
            };
            let Some(part) = result.parts.iter().find(|p| p.paragraph == target.para) else { continue };
            let Some(part_samples) = read_part(&part.file) else { continue };
            let tokens = copy_tokens(part.tokens_file.as_deref(), &work_dir, &format!("w{local}_s{seed}.tokens"));
            candidates.push(Candidate {
                at: plan.at,
                part_index: plan.part_index,
                part_text: plan.text.clone(),
                part_language: plan.language.clone(),
                part_samples,
                tokens,
                old_p,
                seed,
                window_start: (work.words[local].start - GUARD_PAD_S).max(0.0),
                window_dur: work.words[local].end - work.words[local].start + 2.0 * GUARD_PAD_S,
                guard16: Vec::new(),
                candidate16: Vec::new(),
            });
        }
        if cancelled {
            stopped = true;
            break;
        }
        // Build the guard audio and the full 16 kHz candidate now, before the card changes.
        for cand in &mut candidates {
            let audio = candidate_audio(work, &plan, cand);
            let samples16 = audio::to_whisper(&audio);
            let a = ((cand.window_start * 16_000.0) as usize).min(samples16.len().saturating_sub(1));
            let b = ((cand.window_start + cand.window_dur) * 16_000.0) as usize;
            let b = b.min(samples16.len()).max((a + 1).min(samples16.len()));
            cand.guard16 = samples16.get(a..b).unwrap_or(&[]).to_vec();
            cand.candidate16 = samples16;
        }
        stats.candidates += candidates.len();
        if plan.window.is_some() && !plan.part_samples.is_empty() {
            stats.windowed += candidates.len();
        } else {
            stats.whole += candidates.len();
        }
        planned.push(Planned {
            para: target.para,
            local,
            word: target.word.clone(),
            occurrence: target.occurrence,
            old_features,
            old_band0,
            candidates,
        });
    }

    // Phase 2: free the voice. Whisper gives the word time in each candidate, the detector
    // scores it, and the automatic mode keeps the candidate with the lowest band-0 max when it
    // also sits 3 dB under the original word. A picker run keeps every candidate as a take,
    // scored, for the user.
    let mut chosen: Vec<Chosen> = Vec::new();
    let mut picks: Vec<BurstPick> = Vec::new();
    if !stopped {
        let _ = api.unload();
        for (k, planned_word) in planned.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                stopped = true;
                break;
            }
            let Some(work) = works.get(&planned_word.para) else { continue };
            let shown = k + 1;
            let word = planned_word.word.clone();
            say(AutofixEvent::Progress(crate::i18n::trf!(
                "Checking {shown} of {total}: {word}…",
                "{shown}/{total} denetleniyor: {word}…"
            )));
            let mut best: Option<(Chosen, f32)> = None;
            let mut lowest = f32::INFINITY;
            let mut candidates: Vec<PickCandidate> = Vec::new();
            for cand in &planned_word.candidates {
                let opts = TranscribeOptions { language: language.clone(), use_gpu };
                let heard = transcriber.transcribe(&cand.guard16, &opts, &mut |_| {}).ok();
                let heard_word = heard.as_ref().and_then(|h| find_heard(&h.words, &planned_word.word, cand.window_start));
                // The word time in the candidate: the heard one, or the old one moved by the
                // length change of the part.
                let (start, end) = heard_word.unwrap_or_else(|| {
                    let old_part = match cand.at {
                        Some(at) => work.part_waves.get(at).map(|w| w.len()).unwrap_or(work.total_samples),
                        None => work.total_samples,
                    };
                    let delta = (cand.part_samples.len() as f64 - old_part as f64) / RATE as f64;
                    let w = &work.words[planned_word.local.min(work.words.len().saturating_sub(1))];
                    (w.start + delta, w.end + delta)
                });
                let score = WordScore {
                    text: planned_word.word.clone(),
                    start,
                    end,
                    index: planned_word.local,
                    total: work.words.len(),
                };
                let take = detector.prepare(&cand.candidate16);
                let features = detector.features(&take, &score);
                let band0 = features.get(MEL_BAND0_MAX).copied().unwrap_or(f32::INFINITY);
                let mut new_p = detector.probability_of(&features);
                if heard_word.is_none() {
                    // A word that Whisper did not hear in the candidate is the worst take.
                    new_p = 1.0;
                }
                lowest = lowest.min(band0);
                if pick {
                    let words = candidate_words(work, cand, planned_word.local, (start, end), heard_word.is_some());
                    if let Some(id) = save_pick_take(&mut project, &audio_dir, work, cand, words, pause) {
                        candidates.push(PickCandidate { take: id, prob: new_p, band0, seed: cand.seed, features });
                    }
                    continue;
                }
                if heard_word.is_some() {
                    let chosen_word = Chosen {
                        para: planned_word.para,
                        local: planned_word.local,
                        occurrence: planned_word.occurrence,
                        word: planned_word.word.clone(),
                        at: cand.at,
                        part_index: cand.part_index,
                        part_text: cand.part_text.clone(),
                        part_language: cand.part_language.clone(),
                        part_samples: cand.part_samples.clone(),
                        tokens: cand.tokens.clone(),
                        old_p: cand.old_p,
                        new_p,
                    };
                    if best.as_ref().is_none_or(|&(_, b)| band0 < b) {
                        best = Some((chosen_word, band0));
                    }
                }
            }
            if pick && !candidates.is_empty() {
                picks.push(BurstPick {
                    para: planned_word.para,
                    local: planned_word.local,
                    word: planned_word.word.clone(),
                    occurrence: planned_word.occurrence,
                    old_p: planned_word.candidates.first().map(|c| c.old_p).unwrap_or(1.0),
                    old_band0: planned_word.old_band0,
                    old_features: planned_word.old_features.clone(),
                    candidates,
                    before_take: work.take_id,
                    before_words: work.words.clone(),
                });
            } else if let Some((best, band0)) = best
                && keep_band(planned_word.old_band0, band0, band0 <= lowest, true)
            {
                chosen.push(best);
            }
        }
    }

    let mut all_changes: Vec<BurstChange> = Vec::new();
    if !chosen.is_empty() {
        // One take rebuild per paragraph, so two words in different parts both stay.
        let mut by_para: HashMap<usize, Vec<Chosen>> = HashMap::new();
        for c in chosen {
            by_para.entry(c.para).or_default().push(c);
        }
        for (para, chosen_words) in by_para {
            let Some(work) = works.get(&para) else { continue };
            if let Some(changes) = apply_group(&mut project, &audio_dir, work, chosen_words, &transcriber, &language, use_gpu, pause) {
                stats.kept += changes.len();
                all_changes.extend(changes);
            }
        }
    }

    let dir = projects_dir.join(&project.name);
    if jeuvoice_core::project::save(&project, &dir).is_err() {
        return fail(crate::i18n::tr!("The project folder could not be saved.", "Proje klasörü kaydedilemedi.").into());
    }
    let _ = std::fs::remove_dir_all(&work_dir);
    stats.seconds = loop_started.elapsed().as_secs_f64();
    say(AutofixEvent::Done { project, changes: all_changes, picks, stats, stopped });
}

/// The words of a candidate take: the old words, the fixed word at its heard time, and the
/// words after it moved by the length change of the part.
fn candidate_words(work: &Work, cand: &Candidate, local: usize, heard: (f64, f64), heard_ok: bool) -> Vec<Word> {
    let mut words = work.words.clone();
    if words.is_empty() {
        return words;
    }
    let old_part = match cand.at {
        Some(at) => work.part_waves.get(at).map(|w| w.len()).unwrap_or(work.total_samples),
        None => work.total_samples,
    };
    let delta = (cand.part_samples.len() as f64 - old_part as f64) / RATE as f64;
    let local = local.min(words.len() - 1);
    if heard_ok {
        words[local].start = heard.0;
        words[local].end = heard.1;
    }
    let after = work.words[local].end;
    for w in words.iter_mut().skip(local + 1) {
        if w.start >= after {
            w.start += delta;
            w.end += delta;
        }
    }
    words
}

/// Keep one candidate take under a new id, scored or not. The paragraph's active take stays.
fn save_pick_take(
    project: &mut Project,
    audio_dir: &Path,
    work: &Work,
    cand: &Candidate,
    words: Vec<Word>,
    pause: f64,
) -> Option<u32> {
    let para_no = project.paragraphs.iter().position(|p| p.index == work.para)?;
    let take_id = project.paragraphs.iter().flat_map(|p| p.takes.iter().map(|t| t.id)).max().unwrap_or(0) + 1;
    let (waves, tokens, texts) = match cand.at {
        Some(at) if at < work.part_waves.len() => {
            let mut waves = work.part_waves.clone();
            let mut tokens = work.part_tokens.clone();
            let mut texts: Vec<(usize, String, String)> = work
                .parts
                .as_ref()
                .map(|p| p.parts.iter().map(|s| (s.index, s.text.clone(), s.language.clone())).collect())
                .unwrap_or_else(|| vec![(1, String::new(), "tr".into())]);
            waves[at] = cand.part_samples.clone();
            tokens[at] = cand.tokens.clone();
            if at < texts.len() {
                texts[at] = (cand.part_index, cand.part_text.clone(), cand.part_language.clone());
            }
            (waves, tokens, texts)
        }
        _ => (
            vec![cand.part_samples.clone()],
            vec![cand.tokens.clone()],
            vec![(cand.part_index, cand.part_text.clone(), cand.part_language.clone())],
        ),
    };
    let file = format!("p{:02}_t{take_id}.wav", work.para);
    let items: Vec<(usize, Vec<f32>)> = waves.iter().cloned().map(|w| (0, w)).collect();
    let samples = join_parts(&items, pause as f32, pause as f32, RATE);
    let path = audio_dir.join(&file);
    write_wav_16(&path, &Audio { samples, rate: RATE }).ok()?;
    let drafts: Vec<NewPart<'_>> = waves
        .iter()
        .enumerate()
        .map(|(i, wave)| {
            let (index, text, language) = texts.get(i).cloned().unwrap_or((i + 1, String::new(), "tr".into()));
            NewPart { index, text, language, samples: wave, tokens: tokens.get(i).cloned().flatten() }
        })
        .collect();
    let kept = take_parts::save_take(&path, &drafts, pause, RATE).ok()?;
    let para = &mut project.paragraphs[para_no];
    para.takes.push(Take {
        id: take_id,
        seed: project.render.base_seed,
        guidance: project.render.guidance,
        parts: kept
            .parts
            .iter()
            .map(|span| TakePart {
                index: span.index,
                file: take_parts::tokens_path(&path, span).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
                language: span.language.clone(),
                text: span.text.clone(),
                audio_s: span.samples as f32 / RATE as f32,
            })
            .collect(),
        file,
        words,
    });
    Some(take_id)
}

/// One paragraph as the loop sees it: the take, its parts, and its words.
struct Work {
    para: usize,
    take: PathBuf,
    take_id: u32,
    features: TakeFeatures,
    parts: Option<TakeParts>,
    part_waves: Vec<Vec<f32>>,
    part_tokens: Vec<Option<PathBuf>>,
    words: Vec<Word>,
    para_text: String,
    total_samples: usize,
    pause: f64,
}

impl Work {
    fn features_score(&self, local: usize, detector: &BurstDetector) -> f32 {
        let w = &self.words[local];
        let score = WordScore { text: w.text.clone(), start: w.start, end: w.end, index: local, total: self.words.len() };
        detector.probability(&self.features, &score)
    }
}

struct Plan {
    /// The part to render again, `None` when the take has no part tokens.
    at: Option<usize>,
    span: (usize, usize),
    new_frames: usize,
    tail: bool,
    text: String,
    language: String,
    part_index: usize,
    tokens: Option<PathBuf>,
    /// The short context around the span. `None` reads the whole part.
    window: Option<(usize, usize)>,
    /// The part wave the windowed result is spliced into.
    part_samples: Vec<f32>,
}

struct Candidate {
    at: Option<usize>,
    part_index: usize,
    part_text: String,
    part_language: String,
    part_samples: Vec<f32>,
    tokens: Option<PathBuf>,
    old_p: f32,
    seed: u64,
    window_start: f64,
    window_dur: f64,
    guard16: Vec<f32>,
    candidate16: Vec<f32>,
}

struct Planned {
    para: usize,
    local: usize,
    word: String,
    occurrence: usize,
    old_features: Vec<f32>,
    old_band0: f32,
    candidates: Vec<Candidate>,
}

struct Chosen {
    para: usize,
    local: usize,
    occurrence: usize,
    word: String,
    at: Option<usize>,
    part_index: usize,
    part_text: String,
    part_language: String,
    part_samples: Vec<f32>,
    tokens: Option<PathBuf>,
    old_p: f32,
    new_p: f32,
}

fn load_work(project: &Project, audio_dir: &Path, para_index: usize, detector: &BurstDetector, pause: f64) -> Result<Work, String> {
    let para = project
        .paragraphs
        .iter()
        .find(|p| p.index == para_index)
        .ok_or_else(|| crate::i18n::tr!("The paragraph of the word is not in the project.", "Sözcüğün paragrafı projede yok.").to_string())?;
    let take = para.takes.get(para.base_take).ok_or_else(|| {
        crate::i18n::tr!("This paragraph has no take to fix a word in. Generate first.", "Bu paragrafta düzeltilecek çekim yok. Önce üretin.").to_string()
    })?;
    let path = audio_dir.join(&take.file);
    let audio = audio::decode(&path).map_err(|e| crate::core_text::audio_error(&e))?;
    let (parts, part_waves, part_tokens) = match take_parts::load(&path) {
        Some(parts) if parts.rate == RATE => {
            let mut waves = Vec::new();
            let mut tokens = Vec::new();
            for span in &parts.parts {
                let a = span.offset.min(audio.samples.len());
                let b = (span.offset + span.samples).min(audio.samples.len());
                waves.push(audio.samples[a..b].to_vec());
                tokens.push(take_parts::tokens_path(&path, span));
            }
            (Some(parts), waves, tokens)
        }
        _ => (None, vec![audio.samples.clone()], vec![None]),
    };
    let samples16 = audio::to_whisper(&audio);
    let features = detector.prepare(&samples16);
    Ok(Work {
        para: para_index,
        take: path,
        take_id: take.id,
        features,
        parts,
        part_waves,
        part_tokens,
        words: para.words.clone(),
        para_text: para.text.clone(),
        total_samples: audio.samples.len(),
        pause,
    })
}

/// The part and frame span of local word `local`.
fn plan_for(_detector: &BurstDetector, work: &Work, local: usize) -> Result<Plan, String> {
    let word = work.words.get(local).ok_or_else(|| {
        crate::i18n::tr!("The word has no time in the take. Transcribe it again.", "Sözcüğün çekimde zamanı yok. Yeniden yazıya dökün.").to_string()
    })?;
    if let Some(parts) = &work.parts
        && let Some(at) = parts.part_at(word.start)
        && let Some((start_s, end_s)) = parts.span_seconds(at)
        && let Some(tokens) = work.part_tokens.get(at).cloned().flatten()
        && let Ok(known) = token_file::read(&tokens)
    {
        let mut part_words = Vec::new();
        let mut clicked = None;
        for (k, w) in work.words.iter().enumerate() {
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
            return Ok(Plan {
                at: Some(at),
                span: (pick.frames.start, pick.frames.end),
                new_frames: pick.new_frames,
                tail: pick.tail,
                text: part.text.clone(),
                language: part.language.clone(),
                part_index: part.index,
                tokens: Some(tokens),
                window: Some((window.start, window.end)),
                part_samples: work.part_waves.get(at).cloned().unwrap_or_default(),
            });
        }
    }
    // An old take without part tokens: the engine encodes the whole WAV. The rebuild replaces
    // the whole take as one part.
    let frames = take_frames(work.total_samples);
    if frames == 0 {
        return Err(crate::i18n::tr!("The take is too short to fix one word.", "Çekim tek sözcüğü düzeltmek için çok kısa.").to_string());
    }
    let words: Vec<TimedWord> = work.words.iter().map(|w| TimedWord { text: w.text.clone(), start: w.start, end: w.end }).collect();
    let pick = pick_span(&words, local, frames, PAD_S).ok_or_else(|| {
        crate::i18n::tr!("The word has no time in the take. Transcribe it again.", "Sözcüğün çekimde zamanı yok. Yeniden yazıya dökün.").to_string()
    })?;
    Ok(Plan {
        at: None,
        span: (pick.frames.start, pick.frames.end),
        new_frames: pick.new_frames,
        tail: pick.tail,
        text: work.para_text.clone(),
        language: "tr".into(),
        part_index: 1,
        tokens: None,
        window: None,
        part_samples: Vec::new(),
    })
}

fn render_request(
    project: &Project,
    preset: &jeuvoice_core::preset::Preset,
    ref_audio: &Option<String>,
    ref_prompt: &Option<String>,
    audio_dir: &Path,
    para: usize,
    base_seed: u64,
) -> crate::services::engine_api::RenderRequest {
    let mut wire: crate::services::engine_api::Preset =
        serde_json::from_value(jeuvoice_core::preset::to_engine_json(preset, None, None)).unwrap_or_default();
    wire.guidance = project.render.guidance;
    wire.tr_rule = project.render.tr_rule;
    wire.ref_audio = ref_audio.clone();
    wire.ref_prompt = ref_prompt.clone();
    wire.ref_text = preset.ref_text.clone();
    crate::services::engine_api::RenderRequest {
        script: project.script.clone(),
        paragraphs: Some(vec![para]),
        preset: wire,
        terms: project.terms.clone(),
        base_seed,
        part_overrides: Default::default(),
        out_dir: audio_dir.join(".parts"),
    }
}

/// The candidate take audio: the paragraph with its part replaced.
fn candidate_audio(work: &Work, plan: &Plan, cand: &Candidate) -> Audio {
    match plan.at {
        Some(at) if at < work.part_waves.len() => {
            let mut waves = work.part_waves.clone();
            waves[at] = cand.part_samples.clone();
            let items: Vec<(usize, Vec<f32>)> = waves.into_iter().map(|w| (0, w)).collect();
            Audio { samples: join_parts(&items, work.pause as f32, work.pause as f32, RATE), rate: RATE }
        }
        _ => Audio { samples: cand.part_samples.clone(), rate: RATE },
    }
}

fn copy_tokens(src: Option<&str>, dir: &Path, name: &str) -> Option<PathBuf> {
    let src = Path::new(src?);
    let to = dir.join(name);
    std::fs::copy(src, &to).ok()?;
    Some(to)
}

/// The normalized form of a word for matching: lowercase Turkish, no punctuation.
pub fn norm(word: &str) -> String {
    word.replace('I', "ı").replace('İ', "i").to_lowercase().chars().filter(|c| c.is_alphanumeric() || *c == '_').collect()
}

fn find_target(words: &[Word], target: &Target) -> Option<usize> {
    let key = norm(&target.word);
    let mut seen = 0;
    let mut nearest: Option<(f64, usize)> = None;
    for (i, w) in words.iter().enumerate() {
        if norm(&w.text) == key {
            if seen == target.occurrence {
                return Some(i);
            }
            seen += 1;
            let d = (w.start - target.start).abs();
            if nearest.is_none_or(|(bd, _)| d < bd) {
                nearest = Some((d, i));
            }
        }
    }
    // The count changed: take the nearest same word.
    nearest.map(|(_, i)| i)
}

/// The target word in a guard transcription, with its times in take seconds.
fn find_heard(words: &[Word], target: &str, offset: f64) -> Option<(f64, f64)> {
    let key = norm(target);
    let matches = |w: &Word| {
        let got = norm(&w.text);
        got == key || (got.len() >= 3 && (got.starts_with(&key) || key.starts_with(&got)))
    };
    words
        .iter()
        .filter(|w| matches(w))
        .min_by(|a, b| a.start.total_cmp(&b.start))
        .map(|w| (w.start + offset, w.end + offset))
}

/// Apply the kept words of one paragraph: rebuild the take once, transcribe it once, and
/// remember each change.
#[allow(clippy::too_many_arguments)]
fn apply_group(
    project: &mut Project,
    audio_dir: &Path,
    work: &Work,
    chosen: Vec<Chosen>,
    transcriber: &Arc<dyn Transcriber>,
    language: &str,
    use_gpu: bool,
    pause: f64,
) -> Option<Vec<BurstChange>> {
    let first = chosen.first()?;
    let para_no = project.paragraphs.iter().position(|p| p.index == first.para)?;
    // One fix per part: two words in the same part cannot both replace it.
    let mut per_part: HashMap<Option<usize>, Chosen> = HashMap::new();
    for c in chosen {
        match per_part.get(&c.at) {
            Some(old) if old.new_p <= c.new_p => {}
            _ => {
                per_part.insert(c.at, c);
            }
        }
    }
    let mut waves = work.part_waves.clone();
    let mut tokens = work.part_tokens.clone();
    let mut texts: Vec<(usize, String, String)> = work
        .parts
        .as_ref()
        .map(|p| p.parts.iter().map(|s| (s.index, s.text.clone(), s.language.clone())).collect())
        .unwrap_or_else(|| vec![(1, String::new(), "tr".into())]);
    let mut word_meta: Vec<Chosen> = Vec::new();
    for (at, c) in per_part {
        match at {
            Some(at) if at < waves.len() => {
                waves[at] = c.part_samples.clone();
                tokens[at] = c.tokens.clone();
                if at < texts.len() {
                    texts[at] = (c.part_index, c.part_text.clone(), c.part_language.clone());
                }
                word_meta.push(c);
            }
            _ => {
                waves = vec![c.part_samples.clone()];
                tokens = vec![c.tokens.clone()];
                texts = vec![(c.part_index, c.part_text.clone(), c.part_language.clone())];
                word_meta.clear();
                word_meta.push(c);
            }
        }
    }
    let take_id = project.paragraphs.iter().flat_map(|p| p.takes.iter().map(|t| t.id)).max().unwrap_or(0) + 1;
    let file = format!("p{:02}_t{take_id}.wav", project.paragraphs[para_no].index);
    let items: Vec<(usize, Vec<f32>)> = waves.iter().cloned().map(|w| (0, w)).collect();
    let samples = join_parts(&items, pause as f32, pause as f32, RATE);
    let path = audio_dir.join(&file);
    write_wav_16(&path, &Audio { samples: samples.clone(), rate: RATE }).ok()?;
    let drafts: Vec<NewPart<'_>> = waves
        .iter()
        .enumerate()
        .map(|(i, wave)| {
            let (index, text, language) = texts.get(i).cloned().unwrap_or((i + 1, String::new(), "tr".into()));
            NewPart { index, text, language, samples: wave, tokens: tokens.get(i).cloned().flatten() }
        })
        .collect();
    let kept = take_parts::save_take(&path, &drafts, pause, RATE).ok()?;
    // One Whisper pass on the changed paragraph for the new word times.
    let samples16 = audio::to_whisper(&Audio { samples, rate: RATE });
    let opts = TranscribeOptions { language: language.into(), use_gpu };
    let words = transcriber.transcribe(&samples16, &opts, &mut |_| {}).map(|t| t.words).unwrap_or_else(|_| work.words.clone());
    let mut changes = Vec::new();
    for c in &word_meta {
        let key = norm(&c.word);
        let mut seen = 0;
        let mut local = None;
        for (i, w) in words.iter().enumerate() {
            if norm(&w.text) == key {
                if seen == c.occurrence {
                    local = Some(i);
                    break;
                }
                seen += 1;
            }
        }
        let local = local.or_else(|| words.iter().position(|w| norm(&w.text) == key)).unwrap_or(c.local);
        let (start, end) = words.get(local).map(|w| (w.start, w.end)).unwrap_or((0.0, 0.0));
        changes.push(BurstChange {
            para: c.para,
            local,
            before_local: c.local,
            word: c.word.clone(),
            before_take: work.take_id,
            after_take: take_id,
            before_words: work.words.clone(),
            old_p: c.old_p,
            new_p: c.new_p,
            start,
            end,
        });
    }
    let para = &mut project.paragraphs[para_no];
    para.takes.push(Take {
        id: take_id,
        seed: project.render.base_seed,
        guidance: project.render.guidance,
        parts: kept
            .parts
            .iter()
            .map(|span| TakePart {
                index: span.index,
                file: take_parts::tokens_path(&path, span).map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
                language: span.language.clone(),
                text: span.text.clone(),
                audio_s: span.samples as f32 / RATE as f32,
            })
            .collect(),
        file,
        words: words.clone(),
    });
    para.base_take = para.takes.len() - 1;
    para.words = words;
    Some(changes)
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

/// One picker decision, for the training log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PickChoice {
    /// The user kept the original word.
    Skip,
    /// The user used this candidate take.
    Take(u32),
}

/// The pad of a training clip around the word: 0.3 s on each side.
const PICK_PAD_S: f64 = 0.3;
/// The training clips folder stays under this size; the oldest files go first.
const PICKS_CAP_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// One line of `burst_picks.jsonl`.
#[derive(Serialize)]
struct PickLine {
    /// Seconds since the Unix epoch.
    time: f64,
    /// The project name, the project id of this app.
    project: String,
    word: String,
    /// The word index in the joined timeline.
    word_index: usize,
    para: usize,
    local: usize,
    /// A candidate take id as text, or "skip" / "original".
    chosen: String,
    original: PickWord,
    candidates: Vec<PickWord>,
}

/// One word of a pick: the candidate or the original.
#[derive(Serialize)]
struct PickWord {
    /// A take id as text, or "original".
    take: String,
    /// The 129 v1 detector features.
    features: Vec<f32>,
    /// The v1 burst probability.
    prob: f32,
    /// The mel band-0 maximum in dB.
    band0_max: f32,
    seed: u64,
    /// The copied 16 kHz word clip.
    audio: String,
}

/// Write one picker decision to `<root>/burst_picks.jsonl` and copy the word clips into
/// `<root>/burst_picks/`. A failure is a log line, never a dialog: the pick already happened.
pub fn log_pick(root: &Path, project: &Project, projects_dir: &Path, pick: &BurstPick, chosen: PickChoice) {
    if let Err(e) = log_pick_to(root, project, projects_dir, pick, chosen) {
        eprintln!("the burst pick log line is not written: {e}");
    }
}

/// The blocking form of [`log_pick`], for tests and the press path.
pub fn log_pick_to(
    root: &Path,
    project: &Project,
    projects_dir: &Path,
    pick: &BurstPick,
    chosen: PickChoice,
) -> Result<PathBuf, String> {
    let dir = root.join("burst_picks");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let time = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let millis = (time * 1000.0) as u64;
    let audio_dir = projects_dir.join(&project.name).join("audio");
    let para = project
        .paragraphs
        .iter()
        .find(|p| p.index == pick.para)
        .ok_or_else(|| "the pick paragraph is not in the project".to_string())?;
    let base = para.takes.iter().find(|t| t.id == pick.before_take);
    let chosen = match chosen {
        PickChoice::Skip => "skip".to_string(),
        PickChoice::Take(id) if id == pick.before_take => "original".to_string(),
        PickChoice::Take(id) => id.to_string(),
    };
    let mut keep: Vec<PathBuf> = Vec::new();
    let base_file = base.map(|t| audio_dir.join(&t.file));
    let base_word = pick.before_words.get(pick.local);
    let original = clip_record(
        &dir,
        &format!("{millis}_{}_{}_original.wav", pick.para, pick.local),
        base_file.as_deref(),
        base_word,
        pick.old_features.clone(),
        pick.old_p,
        pick.old_band0,
        base.map(|t| t.seed).unwrap_or(0),
        "original",
        &mut keep,
    );
    let mut candidates = Vec::with_capacity(pick.candidates.len());
    for cand in &pick.candidates {
        let take = para.takes.iter().find(|t| t.id == cand.take);
        let words = take.filter(|t| !t.words.is_empty()).map(|t| t.words.as_slice()).unwrap_or(&pick.before_words);
        candidates.push(clip_record(
            &dir,
            &format!("{millis}_{}_{}_t{}.wav", pick.para, pick.local, cand.take),
            take.map(|t| audio_dir.join(&t.file)).as_deref(),
            words.get(pick.local),
            cand.features.clone(),
            cand.prob,
            cand.band0,
            cand.seed,
            &cand.take.to_string(),
            &mut keep,
        ));
    }
    let line = PickLine {
        time,
        project: project.name.clone(),
        word: pick.word.clone(),
        word_index: timeline_word_index(project, pick.para, pick.local).unwrap_or(pick.local),
        para: pick.para,
        local: pick.local,
        chosen,
        original,
        candidates,
    };
    let text = serde_json::to_string(&line).map_err(|e| e.to_string())?;
    let log = root.join("burst_picks.jsonl");
    use std::io::Write;
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&log).map_err(|e| e.to_string())?;
    writeln!(file, "{text}").map_err(|e| e.to_string())?;
    prune_picks(&dir, PICKS_CAP_BYTES, &keep);
    Ok(log)
}

/// The word index in the joined timeline of a paragraph word.
fn timeline_word_index(project: &Project, para: usize, local: usize) -> Option<usize> {
    let mut index = 0;
    for p in &project.paragraphs {
        if p.index == para {
            return Some(index + local.min(p.words.len().saturating_sub(1)));
        }
        index += p.words.len();
    }
    None
}

/// One pick word record with its 16 kHz clip: the word span plus 0.3 s on each side.
#[allow(clippy::too_many_arguments)]
fn clip_record(
    dir: &Path,
    name: &str,
    take_file: Option<&Path>,
    word: Option<&Word>,
    features: Vec<f32>,
    prob: f32,
    band0: f32,
    seed: u64,
    take: &str,
    keep: &mut Vec<PathBuf>,
) -> PickWord {
    let audio = take_file
        .zip(word)
        .and_then(|(file, word)| Some((audio::to_whisper(&audio::decode(file).ok()?), word)))
        .and_then(|(samples, word)| {
            let a = ((word.start - PICK_PAD_S).max(0.0) * 16000.0) as usize;
            let b = (((word.end + PICK_PAD_S).max(0.0)) * 16000.0) as usize;
            let a = a.min(samples.len().saturating_sub(1));
            let b = b.min(samples.len()).max((a + 1).min(samples.len()));
            let clip = Audio { samples: samples.get(a..b)?.to_vec(), rate: 16000 };
            let path = dir.join(name);
            crate::voice::state::write_wav_16(&path, &clip).ok()?;
            Some(path)
        });
    if let Some(path) = &audio {
        keep.push(path.clone());
    }
    PickWord {
        take: take.to_string(),
        features,
        prob,
        band0_max: band0,
        seed,
        audio: audio.map(|p| p.to_string_lossy().into_owned()).unwrap_or_default(),
    }
}

/// Delete the oldest clips until the folder fits the cap. The clips of this pick stay.
fn prune_picks(dir: &Path, cap: u64, keep: &[PathBuf]) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(meta) = entry.metadata() else { continue };
        if !meta.is_file() {
            continue;
        }
        total += meta.len();
        files.push((meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len(), path));
    }
    if total <= cap {
        return;
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, size, path) in files {
        if total <= cap {
            break;
        }
        if keep.contains(&path) {
            continue;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, start: f64, end: f64) -> Word {
        Word { text: text.into(), start, end, prob: 1.0 }
    }

    fn take(id: u32, file: &str, seed: u64, words: Vec<Word>) -> Take {
        Take { id, seed, guidance: 2.5, parts: vec![], file: file.into(), words }
    }

    #[test]
    fn the_picker_ranks_the_lowest_band0_first() {
        let candidate = |take, band0, prob| PickCandidate { take, prob, band0, seed: 101, features: Vec::new() };
        let mut list = vec![candidate(2, -6.0, 0.9), candidate(3, -9.0, 0.8), candidate(4, -7.0, 0.2)];
        list.sort_by(rank_cmp);
        assert_eq!(list.iter().map(|c| c.take).collect::<Vec<_>>(), vec![3, 4, 2], "the lowest band 0 first");
        assert_eq!(rank_key(&list[0]), (-9.0, 0.8));
    }

    #[test]
    fn the_pick_log_line_has_every_field_and_a_16k_clip() {
        let tmp = tempfile::tempdir().unwrap();
        let projects = tmp.path().join("projects");
        let audio_dir = projects.join("p").join("audio");
        std::fs::create_dir_all(&audio_dir).unwrap();
        for (name, level) in [("p00_t1.wav", 0.02f32), ("p00_t2.wav", 0.01)] {
            crate::voice::state::write_wav_16(&audio_dir.join(name), &Audio { samples: vec![level; 48_000], rate: RATE }).unwrap();
        }
        let words = vec![word("bir", 0.5, 1.0)];
        let project = Project {
            version: 1,
            name: "p".into(),
            script: "bir".into(),
            preset: String::new(),
            terms: Default::default(),
            render: Default::default(),
            paragraphs: vec![jeuvoice_core::project::Paragraph {
                index: 0,
                text: "bir".into(),
                takes: vec![take(1, "p00_t1.wav", 7, words.clone()), take(2, "p00_t2.wav", 1, words.clone())],
                base_take: 0,
                splices: vec![],
                words: words.clone(),
            }],
        };
        let mut features = vec![0.0f32; 129];
        features[MEL_BAND0_MAX] = -9.0;
        let mut old_features = vec![0.0f32; 129];
        old_features[MEL_BAND0_MAX] = -5.0;
        let pick = BurstPick {
            para: 0,
            local: 0,
            word: "bir".into(),
            occurrence: 0,
            old_p: 0.9,
            old_band0: -5.0,
            old_features,
            candidates: vec![PickCandidate { take: 2, prob: 0.3, band0: -9.0, seed: 101, features }],
            before_take: 1,
            before_words: words,
        };
        let log = log_pick_to(tmp.path(), &project, &projects, &pick, PickChoice::Take(2)).unwrap();
        let first = std::fs::read_to_string(&log).unwrap();
        let v: serde_json::Value = serde_json::from_str(first.lines().next().unwrap()).unwrap();
        assert!(v["time"].as_f64().unwrap() > 0.0, "the pick has a time");
        assert_eq!(v["project"], "p");
        assert_eq!(v["word"], "bir");
        assert_eq!(v["word_index"], 0);
        assert_eq!(v["chosen"], "2");
        assert_eq!(v["original"]["take"], "original");
        assert_eq!(v["original"]["band0_max"], -5.0);
        assert_eq!(v["original"]["seed"], 7);
        assert_eq!(v["original"]["features"].as_array().unwrap().len(), 129);
        assert_eq!(v["candidates"][0]["take"], "2");
        assert_eq!(v["candidates"][0]["seed"], 101);
        assert_eq!(v["candidates"][0]["features"].as_array().unwrap().len(), 129);
        let clip = v["candidates"][0]["audio"].as_str().expect("the clip path");
        let reader = hound::WavReader::open(clip).unwrap();
        assert_eq!(reader.spec().sample_rate, 16_000);
        let secs = f64::from(reader.len()) / 16_000.0;
        assert!((secs - 1.1).abs() < 0.05, "the word span plus 0.3 s on each side: {secs}");
        // A skip is a second line in the same file, and the old word is the original take.
        log_pick_to(tmp.path(), &project, &projects, &pick, PickChoice::Skip).unwrap();
        let second = std::fs::read_to_string(&log).unwrap();
        assert_eq!(second.lines().count(), 2);
        let v: serde_json::Value = serde_json::from_str(second.lines().nth(1).unwrap()).unwrap();
        assert_eq!(v["chosen"], "skip");
    }

    #[test]
    fn the_pick_folder_drops_the_oldest_files_over_the_cap() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("old.wav"), vec![0u8; 1000]).unwrap();
        std::fs::write(dir.join("new.wav"), vec![0u8; 1000]).unwrap();
        let keep = vec![dir.join("new.wav")];
        prune_picks(dir, 1000, &keep);
        assert!(!dir.join("old.wav").exists(), "the old file goes at the cap");
        assert!(dir.join("new.wav").exists(), "the clip of this pick stays");
    }

    #[test]
    fn norm_folds_turkish_case_and_punctuation() {
        assert_eq!(norm("Kılıçdaroğlu'na"), "kılıçdaroğluna");
        assert_eq!(norm("İSTANBUL,"), "istanbul");
        assert_eq!(norm("…"), "");
    }

    #[test]
    fn a_guard_word_matches_its_punctuation_and_suffix() {
        let heard = vec![word("önce", 0.0, 0.3), word("keloğlan,", 0.4, 0.9), word("geldi.", 1.0, 1.3)];
        let (s, e) = find_heard(&heard, "keloğlan", 2.0).expect("the word is heard");
        assert!((s - 2.4).abs() < 1e-9 && (e - 2.9).abs() < 1e-9, "times move by the window start");
        assert!(find_heard(&heard, "yok", 0.0).is_none());
    }

    #[test]
    fn a_target_finds_its_occurrence_after_a_change() {
        let project = Project {
            version: 1,
            name: "p".into(),
            script: "bir iki bir".into(),
            preset: String::new(),
            terms: Default::default(),
            render: Default::default(),
            paragraphs: vec![jeuvoice_core::project::Paragraph {
                index: 7,
                text: "bir iki bir".into(),
                takes: vec![],
                base_take: 0,
                splices: vec![],
                words: vec![word("bir", 0.0, 0.2), word("iki", 0.3, 0.5), word("bir", 0.6, 0.8)],
            }],
        };
        let t = Target::for_timeline(&project, 2).expect("the third timeline word");
        assert_eq!((t.para, t.local, t.occurrence), (7, 2, 1));
        let words = vec![word("bir", 0.0, 0.2), word("iki", 0.3, 0.5), word("bir", 0.7, 0.9)];
        assert_eq!(find_target(&words, &t), Some(2));
    }

    /// The real loop on one real take: render s1 with the real model, transcribe it, detect the
    /// burst words, fix one, and print the time per word. Ignored: it needs the GPU and both
    /// model files.
    ///
    ///     scripts\cargo.cmd oxide test -- -p jeuvoice-app --features cuda-kernels --release \
    ///       --bin jeuvoice-app -- --ignored --nocapture --test-threads 1 a_real_take_is_fixed
    #[test]
    #[ignore = "needs the GPU, the voice model, the Whisper model and the text fixture"]
    fn a_real_take_is_fixed() {
        #[cfg(not(feature = "cuda-kernels"))]
        {
            eprintln!("this test needs the cuda-kernels feature");
        }
        #[cfg(feature = "cuda-kernels")]
        {
            use std::sync::Mutex;
            use jeuvoice_omnivoice::config::{default_cache_root, model_dir};
            use jeuvoice_omnivoice::prompt_file::ClonePrompt;
            use jeuvoice_whisper::cuda::transcriber::CudaWhisper;
            use crate::services::local_engine::rust_engine;

            let Ok(dir) = model_dir(&default_cache_root(), std::env::var("JEUVOICE_OMNIVOICE_MODEL").ok().as_deref()) else {
                eprintln!("no voice model folder, test skipped");
                return;
            };
            if !jeuvoice_whisper::model_path().exists() {
                eprintln!("no Whisper model, test skipped");
                return;
            }
            let vectors = Path::new(env!("CARGO_MANIFEST_DIR")).join("../jeuvoice-omnivoice/tests/data/text_vectors.json");
            let data: serde_json::Value = serde_json::from_slice(&std::fs::read(&vectors).expect("the vectors")).expect("the vectors parse");
            let script = data["scripts"].as_array().expect("scripts").iter().find(|s| s["id"] == "s1").expect("s1");
            let text = script["text"].as_str().expect("the s1 text").to_string();
            let ref_text = data["ref_text"].as_str().unwrap_or("").to_string();
            let prompt_ids: Vec<i32> = script["prompt_ids"]
                .as_array()
                .expect("prompt rows")
                .iter()
                .flat_map(|row| row.as_array().expect("a row").iter().map(|v| v.as_i64().expect("an id") as i32))
                .collect();
            let prompt = ClonePrompt::new(prompt_ids, 0.1260, ref_text.clone()).expect("a prompt");
            let tmp = tempfile::tempdir().expect("a temp folder");
            let prompt_path = tmp.path().join("ref.bin");
            prompt.write(&prompt_path).expect("the prompt file");
            let audio_dir = tmp.path().join("proj").join("audio");
            std::fs::create_dir_all(&audio_dir).expect("the audio folder");

            let api = rust_engine().expect("the Rust engine");
            api.load(dir.to_string_lossy().as_ref(), None, 1.0, "auto").expect("the model loads");
            let mut wire: crate::services::engine_api::Preset = serde_json::from_value(
                jeuvoice_core::preset::to_engine_json(&jeuvoice_core::preset::default_preset(), None, None),
            )
            .expect("a preset");
            wire.ref_prompt = Some(prompt_path.to_string_lossy().into_owned());
            wire.ref_text = Some(ref_text.clone());
            let out_dir = tmp.path().join("parts");
            let req = crate::services::engine_api::RenderRequest {
                script: text.clone(),
                paragraphs: None,
                preset: wire,
                terms: Default::default(),
                base_seed: 1,
                part_overrides: Default::default(),
                out_dir: out_dir.clone(),
            };
            let job = api.render(&req).expect("the render starts");
            let status = wait_job(&api, &job, Duration::from_secs(600));
            let why = api.job(&job).ok().and_then(|s| s.error).unwrap_or_default();
            assert_eq!(status, JobEnd::Done, "the render finishes: {why}");
            let result = api.job(&job).ok().and_then(|s| s.render_result()).expect("a render result");
            let part = &result.parts[0];
            let samples = read_part(&part.file).expect("the part WAV");
            let take_file = "p00_t1.wav".to_string();
            write_wav_16(&audio_dir.join(&take_file), &Audio { samples: samples.clone(), rate: RATE }).expect("the take WAV");
            let waves = vec![samples];
            let drafts = vec![NewPart {
                index: part.index,
                text: part.text.clone(),
                language: part.language.clone(),
                samples: &waves[0],
                tokens: part.tokens_file.clone().map(PathBuf::from),
            }];
            let kept = take_parts::save_take(&audio_dir.join(&take_file), &drafts, 0.1, RATE).expect("the take parts");
            api.unload().ok();

            // The words of the real take. The guard uses the same lazy Whisper after the voice
            // model is free.
            struct LazyGuard(Mutex<Option<CudaWhisper>>);
            impl Transcriber for LazyGuard {
                fn transcribe(
                    &self,
                    samples: &[f32],
                    opts: &TranscribeOptions,
                    progress: &mut dyn FnMut(f32),
                ) -> Result<jeuvoice_core::transcript::Transcript, jeuvoice_whisper::WhisperError> {
                    let mut held = self.0.lock().unwrap();
                    if held.is_none() {
                        *held = Some(CudaWhisper::load(&jeuvoice_whisper::model_path())?);
                    }
                    held.as_ref().unwrap().transcribe(samples, opts, progress)
                }
            }
            let guard = Arc::new(LazyGuard(Mutex::new(None)));
            let opts = TranscribeOptions { language: "tr".into(), use_gpu: true };
            let audio = audio::decode(&audio_dir.join(&take_file)).expect("the take decodes");
            let words = guard.transcribe(&audio::to_whisper(&audio), &opts, &mut |_| {}).expect("the take transcribes").words;
            // Free the Whisper model: phase 1 of the loop needs the whole card for the voice.
            *guard.0.lock().unwrap() = None;

            let mut preset = jeuvoice_core::preset::default_preset();
            preset.model.base = dir.to_string_lossy().into_owned();
            preset.model.adapter = jeuvoice_core::preset::AdapterRef::None;
            preset.ref_text = Some(ref_text.clone());
            let mut project = Project {
                version: 1,
                name: "proj".into(),
                script: text.clone(),
                preset: preset.name.clone(),
                terms: Default::default(),
                render: jeuvoice_core::project::RenderSettings::default(),
                paragraphs: vec![jeuvoice_core::project::Paragraph {
                    index: 0,
                    text: text.clone(),
                    takes: vec![Take {
                        id: 1,
                        seed: 1,
                        guidance: 2.5,
                        parts: kept
                            .parts
                            .iter()
                            .map(|span| TakePart {
                                index: span.index,
                                file: take_parts::tokens_path(&audio_dir.join(&take_file), span)
                                    .map(|p| p.to_string_lossy().into_owned())
                                    .unwrap_or_default(),
                                language: span.language.clone(),
                                text: span.text.clone(),
                                audio_s: span.samples as f32 / RATE as f32,
                            })
                            .collect(),
                        file: take_file.clone(),
                        words: words.clone(),
                    }],
                    base_take: 0,
                    splices: vec![],
                    words,
                }],
            };
            let flags = detect_project(&project, tmp.path());
            eprintln!("the detector flags {} of {} words", flags.len(), project.paragraphs[0].words.len());
            let targets = if flags.is_empty() {
                vec![Target::for_timeline(&project, 0).expect("a word")]
            } else {
                Target::for_flags(&project, &flags)
            };
            let target_count = targets.len();
            let done = Arc::new(Mutex::new(None::<(bool, Option<String>, Option<AutofixStats>)>));
            let seen = done.clone();
            let say = move |e: AutofixEvent| match e {
                AutofixEvent::Done { stats, stopped, .. } => {
                    *seen.lock().unwrap() = Some((!stopped, None, Some(stats)));
                }
                AutofixEvent::Failed(e) => {
                    *seen.lock().unwrap() = Some((false, Some(e), None));
                }
                _ => {}
            };
            let settings = crate::settings::Settings { whisper_language: "tr".into(), use_gpu: true, ..Default::default() };
            run(
                api,
                guard,
                preset,
                Arc::new(crate::settings::MemStore::default()),
                settings,
                None,
                Some(prompt_path.to_string_lossy().into_owned()),
                project,
                tmp.path().to_path_buf(),
                "tr".into(),
                true,
                targets,
                CANDIDATE_SEEDS,
                false,
                Arc::new(AtomicBool::new(false)),
                say,
            );
            let (ok, err, stats) = done.lock().unwrap().clone().expect("the run ends");
            let stats = stats.unwrap_or_default();
            eprintln!(
                "real autofix: ok {ok}, error {err:?}, {} words, {} kept, {} candidates ({} windowed, {} whole), {:.1} s, {:.2} s per word",
                stats.words,
                stats.kept,
                stats.candidates,
                stats.windowed,
                stats.whole,
                stats.seconds,
                stats.per_word_mean()
            );
            assert!(ok, "the loop finishes: {err:?}");
            assert_eq!(stats.words, target_count);
            assert!(stats.seconds > 0.0);
        }
    }
}
