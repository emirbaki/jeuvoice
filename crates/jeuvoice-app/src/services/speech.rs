//! One Whisper service for the whole app.
//!
//! The Transcribe tab submits `SpeechJob::File`, the Train tab submits
//! `SpeechJob::Samples`, and the Voice tab and autofix call `transcribe` (the `Transcriber`
//! impl for this service), which submits a samples job and waits for it.
//!
//! One worker thread owns the model, so whisper.cpp has one owner and one job runs at a
//! time. The cache key is the device and the model path: a request for another device
//! reloads. The service is also the `Whisper` card family. A voice load that needs the card
//! pauses the queue and waits for the running job, then drops the model. A transcription
//! that needs the card while the voice renders waits the same way; it never fails after 5
//! seconds.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use jeuvoice_core::audio::{self, to_whisper};
use jeuvoice_core::queue::Update;
use jeuvoice_core::transcript::Transcript;
use jeuvoice_whisper::{TranscribeOptions, Transcriber, WhisperError};
use rune::Waker;

use crate::cache;
use crate::services::card::{CardFamily, CardOwner, CardTry, Family};
use crate::state::ModelHost;

/// Makes sure the speech model file is on disk before a job runs. It reports (bytes done,
/// bytes total), with a total of 0 when the size is unknown. The error is plain words.
pub type EnsureModel = Arc<dyn Fn(&mut dyn FnMut(u64, u64)) -> Result<(), String> + Send + Sync>;

/// A submitted job. Maps back to a queue row in the tab that submitted it.
pub type JobTicket = usize;

/// The text when a job panics. The app compares against it to show its own words.
const INTERNAL_ERROR: &str = "Transcription stopped because of an internal error.";

/// The text for a job that the user cancelled.
pub const CANCELLED: &str = "The transcription was cancelled.";

/// Which device a job asks for. It is also the first half of the cache key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    Cpu,
    Gpu,
}

impl Device {
    fn of(opts: &TranscribeOptions) -> Self {
        if opts.use_gpu { Self::Gpu } else { Self::Cpu }
    }

    pub fn on_gpu(self) -> bool {
        matches!(self, Self::Gpu)
    }
}

/// A model the loader built and the device it really runs on.
pub struct LoadedModel {
    pub model: Arc<dyn Transcriber>,
    /// `Some(true)` on the GPU, `Some(false)` on the CPU, `None` when the model has no device.
    pub on_gpu: Option<bool>,
}

/// Builds a model for a device. The real loader tries the Rust Whisper, then whisper.cpp.
pub type ModelLoader = Arc<dyn Fn(Device) -> Result<LoadedModel, WhisperError> + Send + Sync>;

/// What the service needs to run. `main` passes the real pieces, tests pass fakes.
pub struct WhisperConfig {
    pub loader: ModelLoader,
    pub ensure_model: Option<EnsureModel>,
    pub cache_dir: Option<PathBuf>,
    pub card: Arc<CardOwner>,
    /// The model file. With the device, it is the cache key.
    pub model_path: PathBuf,
}

/// News from a running job that belongs to no queue row.
pub enum ServiceEvent {
    /// Speech model download progress in percent, `None` when the size is unknown.
    Download(Option<u8>),
    /// A line for the user: a file saved, or why it was not.
    Notice(String),
    /// Why the running job waits for the card, `None` when it runs. The Transcribe tab
    /// shows this line while the job waits.
    Waiting(Option<String>),
}

/// One submitted UI job with its own update channel, so several tabs can poll one service.
pub struct SpeechJobHandle {
    ticket: JobTicket,
    updates: Receiver<Update>,
    #[cfg_attr(not(test), allow(dead_code))]
    cancel: Arc<AtomicBool>,
}

impl SpeechJobHandle {
    pub fn ticket(&self) -> JobTicket {
        self.ticket
    }

    /// All worker updates since the last call.
    pub fn drain(&self) -> Vec<Update> {
        self.updates.try_iter().collect()
    }

    /// Stop the job. A job that still waits for the card never takes it. A running
    /// transcription stops at the next progress step and frees the model.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

/// The progress sink of a job: a UI row, or a caller that waits for the answer.
enum Sink {
    Updates(Sender<Update>),
    Blocked(Sender<Blocked>),
}

/// A message to a caller of `transcribe_blocking`.
enum Blocked {
    Progress(f32),
    Done(Result<Transcript, WhisperError>),
}

/// One transcription input.
enum Kind {
    /// A dropped file (the Transcribe and Train tabs).
    File(PathBuf),
    /// Decoded samples (the Train and Voice tabs, autofix).
    Samples(Arc<Vec<f32>>),
}

/// One job in the queue.
struct Job {
    kind: Kind,
    opts: TranscribeOptions,
    cancel: Arc<AtomicBool>,
    sink: Sink,
    /// Make sure the model file is on disk before the job (the UI jobs).
    ensure: bool,
    /// Send "why it waits" lines to the Transcribe tab.
    report: bool,
    /// True after the current waiting line went out, so it is sent once.
    told_waiting: AtomicBool,
}

impl Job {
    fn progress(&self, inner: &Inner, p: f32) {
        match &self.sink {
            Sink::Updates(tx) => {
                let _ = tx.send(Update::Progress(p));
                inner.wake();
            }
            Sink::Blocked(tx) => {
                let _ = tx.send(Blocked::Progress(p));
            }
        }
    }

    /// Tell the Transcribe tab why the job waits, or that it runs now.
    fn say_waiting(&self, inner: &Inner, why: Option<&str>) {
        if !self.report {
            return;
        }
        match why {
            Some(text) => {
                if !self.told_waiting.swap(true, Ordering::SeqCst) {
                    inner.event(ServiceEvent::Waiting(Some(text.to_string())));
                }
            }
            None => {
                if self.told_waiting.swap(false, Ordering::SeqCst) {
                    inner.event(ServiceEvent::Waiting(None));
                }
            }
        }
    }
}

/// One loaded model and its cache key.
struct Cached {
    device: Device,
    path: PathBuf,
    model: Arc<dyn Transcriber>,
    on_gpu: Option<bool>,
}

/// A GPU model that clears the card flag after it drops. `CudaWhisper` frees the card in
/// its own drop (it joins its worker), so the flag turns false only after that.
struct Tracked {
    inner: Option<Arc<dyn Transcriber>>,
    alive: Arc<AtomicBool>,
}

impl Transcriber for Tracked {
    fn transcribe(&self, samples_16k: &[f32], opts: &TranscribeOptions, progress: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
        self.inner.as_ref().expect("the model exists until drop").transcribe(samples_16k, opts, progress)
    }
}

impl Drop for Tracked {
    fn drop(&mut self) {
        drop(self.inner.take());
        self.alive.store(false, Ordering::SeqCst);
    }
}

/// What the already running job and the card handover share.
#[derive(Default)]
struct Control {
    queue: VecDeque<Job>,
    /// A voice load asked for the card: no job starts until the handover ends.
    handover: bool,
    /// A job is in hand now.
    running: bool,
    stopped: bool,
}

/// The pieces the worker and the callers share.
struct Inner {
    card: Arc<CardOwner>,
    loader: ModelLoader,
    ensure_model: Option<EnsureModel>,
    cache_dir: Option<PathBuf>,
    model_path: PathBuf,
    slot: Mutex<Option<Cached>>,
    /// True while a GPU model exists anywhere: in the slot or in a running job.
    alive: Arc<AtomicBool>,
    control: Mutex<Control>,
    cv: Condvar,
    /// One blocking handover at a time.
    handover_lock: Mutex<()>,
    waker: Mutex<Waker>,
    events: Mutex<Sender<ServiceEvent>>,
}

impl Inner {
    fn push(&self, job: Job) {
        let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        control.queue.push_back(job);
        drop(control);
        self.cv.notify_all();
    }

    fn handover(&self) -> bool {
        self.control.lock().unwrap_or_else(|e| e.into_inner()).handover
    }

    fn wake(&self) {
        (self.waker.lock().unwrap_or_else(|e| e.into_inner()))();
    }

    fn event(&self, e: ServiceEvent) {
        let _ = self.events.lock().unwrap_or_else(|e| e.into_inner()).send(e);
        self.wake();
    }

    fn cached(&self, device: Device) -> Option<Arc<dyn Transcriber>> {
        let slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        slot.as_ref().filter(|c| c.device == device && c.path == self.model_path).map(|c| c.model.clone())
    }

    /// Drop the loaded model now. A running job keeps its clone until it ends. The next job
    /// loads the model again, so a changed device setting takes effect.
    fn forget_model(&self) {
        let cached = self.slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        let was_gpu = cached.as_ref().is_some_and(|c| c.on_gpu == Some(true));
        drop(cached);
        if was_gpu {
            self.card.release(Family::Whisper);
        }
    }

    /// The voice load wants the card. Stop starting jobs, drop the model, and wait until the
    /// running job and its model clone are gone. The card owner calls this with its turn
    /// held, so no new card request can start in between.
    fn hand_over(&self) {
        let _one = self.handover_lock.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
            control.handover = true;
        }
        self.cv.notify_all();
        self.forget_model();
        let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        // A job that waits for the card sees the handover and gives up its place. The model
        // clone of a job that already transcribes drops when the job ends.
        while control.running || self.alive.load(Ordering::SeqCst) {
            let (guard, _) = self.cv.wait_timeout(control, Duration::from_millis(20)).unwrap_or_else(|e| e.into_inner());
            control = guard;
        }
        control.handover = false;
        drop(control);
        self.cv.notify_all();
    }

    fn stop(&self) {
        let mut control = self.control.lock().unwrap_or_else(|e| e.into_inner());
        control.stopped = true;
        drop(control);
        self.cv.notify_all();
    }
}

/// The one Whisper worker of the app.
pub struct WhisperService {
    inner: Arc<Inner>,
    events: Mutex<Receiver<ServiceEvent>>,
    next: AtomicUsize,
}

impl WhisperService {
    /// Start the worker thread. One service serves every tab.
    pub fn start(config: WhisperConfig) -> Arc<Self> {
        let (events_tx, events) = mpsc::channel();
        let inner = Arc::new(Inner {
            card: config.card,
            loader: config.loader,
            ensure_model: config.ensure_model,
            cache_dir: config.cache_dir,
            model_path: config.model_path,
            slot: Mutex::new(None),
            alive: Arc::new(AtomicBool::new(false)),
            control: Mutex::new(Control::default()),
            cv: Condvar::new(),
            handover_lock: Mutex::new(()),
            waker: Mutex::new(Arc::new(|| {})),
            events: Mutex::new(events_tx),
        });
        let worker = inner.clone();
        std::thread::Builder::new()
            .name("jeuvoice-whisper".into())
            .spawn(move || worker_loop(worker))
            .expect("the Whisper worker thread starts");
        Arc::new(Self { inner, events: Mutex::new(events), next: AtomicUsize::new(0) })
    }

    /// A service for tests: every device loads this transcriber and no card is involved.
    #[cfg(test)]
    pub fn for_tests(transcriber: Arc<dyn Transcriber>) -> Arc<Self> {
        Self::for_tests_with(transcriber, None, None)
    }

    /// A test service that also keeps the real model download and file cache.
    #[cfg(test)]
    pub fn for_tests_with(transcriber: Arc<dyn Transcriber>, ensure_model: Option<EnsureModel>, cache_dir: Option<PathBuf>) -> Arc<Self> {
        Self::start(WhisperConfig {
            loader: Arc::new(move |_device| Ok(LoadedModel { model: transcriber.clone(), on_gpu: None })),
            ensure_model,
            cache_dir,
            card: Arc::new(CardOwner::new(Vec::new())),
            model_path: PathBuf::from("test-model.bin"),
        })
    }

    /// The window wakes after an update.
    pub fn setup(&self, waker: Waker) {
        *self.inner.waker.lock().unwrap_or_else(|e| e.into_inner()) = waker;
    }

    /// Queue a dropped file. The Transcribe tab shows its rows and service events.
    pub fn submit_file(&self, path: PathBuf, opts: TranscribeOptions) -> SpeechJobHandle {
        self.submit(Kind::File(path), opts, true, true)
    }

    /// Queue decoded samples with updates, for a tab that shows a row. Only the Transcribe
    /// tab reads the service events, so a Train job keeps them quiet.
    pub fn submit_samples(&self, samples: Arc<Vec<f32>>, opts: TranscribeOptions) -> SpeechJobHandle {
        self.submit(Kind::Samples(samples), opts, true, false)
    }

    fn submit(&self, kind: Kind, opts: TranscribeOptions, ensure: bool, report: bool) -> SpeechJobHandle {
        let ticket = self.next.fetch_add(1, Ordering::SeqCst);
        let (tx, updates) = mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        self.inner.push(Job {
            kind,
            opts,
            cancel: cancel.clone(),
            sink: Sink::Updates(tx),
            ensure,
            report,
            told_waiting: AtomicBool::new(false),
        });
        SpeechJobHandle { ticket, updates, cancel }
    }

    /// Download progress and notices since the last call.
    pub fn drain_events(&self) -> Vec<ServiceEvent> {
        self.events.lock().unwrap_or_else(|e| e.into_inner()).try_iter().collect()
    }

    /// Drop the loaded model when nothing runs. The next job loads it again.
    pub fn forget_model(&self) {
        self.inner.forget_model();
    }

    /// Run one transcription and wait for it. The Voice tab and autofix use this through
    /// the `Transcriber` impl; the sample data is copied into the queue.
    pub fn transcribe_blocking(
        &self,
        samples_16k: &[f32],
        opts: &TranscribeOptions,
        progress: &mut dyn FnMut(f32),
    ) -> Result<Transcript, WhisperError> {
        let (tx, messages) = mpsc::channel();
        self.inner.push(Job {
            kind: Kind::Samples(Arc::new(samples_16k.to_vec())),
            opts: opts.clone(),
            cancel: Arc::new(AtomicBool::new(false)),
            sink: Sink::Blocked(tx),
            ensure: false,
            report: false,
            told_waiting: AtomicBool::new(false),
        });
        loop {
            match messages.recv() {
                Ok(Blocked::Progress(p)) => progress(p),
                Ok(Blocked::Done(result)) => return result,
                Err(_) => return Err(WhisperError::Transcribe(INTERNAL_ERROR.to_string())),
            }
        }
    }
}

impl Drop for WhisperService {
    fn drop(&mut self) {
        self.inner.stop();
    }
}

impl Transcriber for WhisperService {
    fn transcribe(&self, samples_16k: &[f32], opts: &TranscribeOptions, progress: &mut dyn FnMut(f32)) -> Result<Transcript, WhisperError> {
        self.transcribe_blocking(samples_16k, opts, progress)
    }
}

impl ModelHost for WhisperService {
    fn file_exists(&self) -> bool {
        self.inner.model_path.exists()
    }

    fn loaded_on_gpu(&self) -> Option<bool> {
        self.inner.slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|c| c.on_gpu)
    }

    fn unload(&self) {
        self.forget_model();
    }
}

impl CardFamily for WhisperService {
    fn family(&self) -> Family {
        Family::Whisper
    }

    /// True while the GPU model exists, also in a transcription that still runs.
    fn holds_card(&self) -> bool {
        self.inner.alive.load(Ordering::SeqCst)
    }

    /// The measured peak of CudaWhisper with the large-v3-turbo model, MiB above idle.
    fn peak_mb(&self) -> Option<u32> {
        Some(1772)
    }

    fn unload(&self) -> Result<(), String> {
        self.inner.hand_over();
        Ok(())
    }
}

/// What one job ended with.
enum Outcome {
    Done(Transcript),
    Failed(String),
    Cancelled,
    /// A voice load took the card first. Put the job back and start it after the handover.
    Retry,
}

/// What `ensure_model` ended with.
enum ModelOutcome {
    Ready(Arc<dyn Transcriber>),
    Retry,
    Cancelled,
    Failed(String),
}

/// One job at a time, in order. A handover stops the next job from starting.
fn worker_loop(inner: Arc<Inner>) {
    loop {
        let job = {
            let mut control = inner.control.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if control.stopped {
                    return;
                }
                if !control.handover
                    && let Some(job) = control.queue.pop_front()
                {
                    control.running = true;
                    break job;
                }
                control = inner.cv.wait(control).unwrap_or_else(|e| e.into_inner());
            }
        };
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(&inner, &job)))
            .unwrap_or_else(|_| Outcome::Failed(INTERNAL_ERROR.to_string()));
        let mut control = inner.control.lock().unwrap_or_else(|e| e.into_inner());
        control.running = false;
        if matches!(&outcome, Outcome::Retry) {
            control.queue.push_front(job);
            drop(control);
            inner.cv.notify_all();
            continue;
        }
        drop(control);
        if matches!(&outcome, Outcome::Cancelled) {
            // A cancelled transcription gives the card back at once.
            inner.forget_model();
        }
        finish(&inner, &job, outcome);
        inner.cv.notify_all();
    }
}

/// Run one job: make sure the model file is there, load the right device, transcribe.
fn run(inner: &Arc<Inner>, job: &Job) -> Outcome {
    if job.cancel.load(Ordering::SeqCst) {
        return Outcome::Cancelled;
    }
    if job.ensure
        && let Some(ensure) = &inner.ensure_model
    {
        let mut last = None;
        let done = ensure(&mut |bytes, total| {
            let pct = (total > 0).then(|| (bytes.saturating_mul(100) / total).min(100) as u8);
            if last != Some(pct) {
                last = Some(pct);
                if job.report {
                    inner.event(ServiceEvent::Download(pct));
                }
            }
        });
        if let Err(e) = done {
            return Outcome::Failed(e);
        }
    }
    let device = Device::of(&job.opts);
    let model = match ensure_model(inner, device, job) {
        ModelOutcome::Ready(model) => model,
        ModelOutcome::Retry => return Outcome::Retry,
        ModelOutcome::Cancelled => return Outcome::Cancelled,
        ModelOutcome::Failed(e) => return Outcome::Failed(e),
    };
    if job.cancel.load(Ordering::SeqCst) {
        return Outcome::Cancelled;
    }
    let samples = match &job.kind {
        Kind::Samples(samples) => samples.clone(),
        Kind::File(path) => match audio::decode(path) {
            Ok(audio) => Arc::new(to_whisper(&audio)),
            Err(e) => return Outcome::Failed(crate::core_text::audio_error(&e)),
        },
    };
    let result = model.transcribe(&samples, &job.opts, &mut |p| job.progress(inner, p));
    if job.cancel.load(Ordering::SeqCst) {
        return Outcome::Cancelled;
    }
    match result {
        Ok(t) => {
            if let Kind::File(path) = &job.kind
                && let Some(dir) = &inner.cache_dir
                && let Err(e) = cache::save(dir, path, &job.opts.language, &t)
            {
                inner.event(ServiceEvent::Notice(e));
            }
            Outcome::Done(t)
        }
        Err(e) => {
            // The user sees the plain sentence; the log keeps the cause.
            eprintln!("the transcription failed: {}", e.detail());
            Outcome::Failed(e.to_string())
        }
    }
}

/// Load the model for the job's device, or reuse the cached one with the same key.
fn ensure_model(inner: &Arc<Inner>, device: Device, job: &Job) -> ModelOutcome {
    if let Some(model) = inner.cached(device) {
        job.say_waiting(inner, None);
        return ModelOutcome::Ready(model);
    }
    // Another device: the old model goes. The card is free until the new one loads.
    inner.forget_model();
    if device == Device::Gpu {
        // Ask the card owner. A voice render holds the card until it ends, so wait instead
        // of failing. A job that waits sees a handover and gives its place back.
        loop {
            if job.cancel.load(Ordering::SeqCst) {
                return ModelOutcome::Cancelled;
            }
            if inner.handover() {
                return ModelOutcome::Retry;
            }
            match inner.card.try_acquire(Family::Whisper) {
                CardTry::Ok => break,
                CardTry::Busy => {
                    job.say_waiting(inner, Some(crate::i18n::tr!("Waiting for the graphics card…", "Ekran kartı bekleniyor…")));
                    std::thread::sleep(Duration::from_millis(40));
                }
                CardTry::Refused(e) => {
                    if inner.card.others_busy(Family::Whisper) {
                        job.say_waiting(
                            inner,
                            Some(crate::i18n::tr!("Waiting for the voice render to finish…", "Seslendirmenin bitmesi bekleniyor…")),
                        );
                        std::thread::sleep(Duration::from_millis(150));
                        continue;
                    }
                    // A family that will not let go at all: transcribe on the CPU, as before.
                    log::warn!("the graphics card is not free, so whisper.cpp runs on the CPU: {e}");
                    return load(inner, Device::Cpu, job);
                }
            }
        }
        if inner.handover() {
            inner.card.release(Family::Whisper);
            return ModelOutcome::Retry;
        }
    }
    load(inner, device, job)
}

/// Load the model on `device` and put it in the cache. A GPU load that fell back to the CPU
/// gives the card back.
fn load(inner: &Arc<Inner>, device: Device, job: &Job) -> ModelOutcome {
    if inner.handover() {
        inner.card.release(Family::Whisper);
        return ModelOutcome::Retry;
    }
    let mut loaded = (inner.loader)(device);
    // The voice may sit on the card and the new model may not fit next to it: free the voice and
    // try one more time.
    if let Err(e) = &loaded
        && device == Device::Gpu
        && crate::services::card::is_out_of_memory(e.detail())
        && inner.card.holds(Family::Voice)
    {
        log::warn!("the transcription model did not fit next to the voice model ({e}); the voice model unloads and the load runs again");
        if inner.card.evict(Family::Voice).is_ok() && !inner.handover() {
            loaded = (inner.loader)(device);
        }
    }
    let loaded = match loaded {
        Ok(loaded) => loaded,
        Err(e) => {
            eprintln!("the speech model did not load: {}", e.detail());
            inner.card.release(Family::Whisper);
            job.say_waiting(inner, None);
            return ModelOutcome::Failed(e.to_string());
        }
    };
    // A voice load took the card while the model loaded: the model is too late.
    if inner.handover() {
        drop(loaded);
        inner.card.release(Family::Whisper);
        return ModelOutcome::Retry;
    }
    let model: Arc<dyn Transcriber> = if loaded.on_gpu == Some(true) {
        inner.alive.store(true, Ordering::SeqCst);
        Arc::new(Tracked { inner: Some(loaded.model), alive: inner.alive.clone() })
    } else {
        if device == Device::Gpu {
            inner.card.release(Family::Whisper);
        }
        loaded.model
    };
    let cached = Cached { device, path: inner.model_path.clone(), model: model.clone(), on_gpu: loaded.on_gpu };
    *inner.slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(cached);
    job.say_waiting(inner, None);
    ModelOutcome::Ready(model)
}

/// Send the result to the tab row or to the caller that waits.
fn finish(inner: &Inner, job: &Job, outcome: Outcome) {
    match &job.sink {
        Sink::Updates(tx) => {
            let update = match outcome {
                Outcome::Done(t) => Update::Done(t),
                Outcome::Failed(e) => Update::Failed(e),
                Outcome::Cancelled => Update::Failed(CANCELLED.to_string()),
                Outcome::Retry => unreachable!("a retry goes back to the queue"),
            };
            let _ = tx.send(update);
        }
        Sink::Blocked(tx) => {
            let result = match outcome {
                Outcome::Done(t) => Ok(t),
                Outcome::Failed(e) => Err(WhisperError::Transcribe(e)),
                Outcome::Cancelled => Err(WhisperError::Transcribe(CANCELLED.to_string())),
                Outcome::Retry => unreachable!("a retry goes back to the queue"),
            };
            let _ = tx.send(Blocked::Done(result));
        }
    }
    job.say_waiting(inner, None);
    inner.wake();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::time::Instant;

    /// A transcriber that records the devices it was asked for and the calls inside at once.
    struct Recorder {
        devices: Mutex<Vec<bool>>,
        inside: AtomicUsize,
        peak: AtomicUsize,
        sleep: Duration,
    }

    impl Recorder {
        fn new(sleep: Duration) -> Arc<Self> {
            Arc::new(Self { devices: Mutex::new(Vec::new()), inside: AtomicUsize::new(0), peak: AtomicUsize::new(0), sleep })
        }

        fn devices(&self) -> Vec<bool> {
            self.devices.lock().unwrap().clone()
        }
    }

    impl Transcriber for Recorder {
        fn transcribe(
            &self,
            _samples_16k: &[f32],
            opts: &TranscribeOptions,
            progress: &mut dyn FnMut(f32),
        ) -> Result<Transcript, WhisperError> {
            self.devices.lock().unwrap().push(opts.use_gpu);
            let now = self.inside.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            progress(0.0);
            std::thread::sleep(self.sleep);
            progress(1.0);
            self.inside.fetch_sub(1, Ordering::SeqCst);
            Ok(Transcript::default())
        }
    }

    fn opts(use_gpu: bool) -> TranscribeOptions {
        TranscribeOptions { language: "tr".into(), use_gpu }
    }

    /// A loader that builds `Recorder`s and keeps one per device, so a test can see both.
    fn loader(cpu: Arc<Recorder>, gpu: Arc<Recorder>, loads: Arc<AtomicUsize>) -> ModelLoader {
        Arc::new(move |device| {
            loads.fetch_add(1, Ordering::SeqCst);
            let model = if device == Device::Gpu { gpu.clone() } else { cpu.clone() };
            let on_gpu = if device == Device::Gpu { Some(true) } else { Some(false) };
            Ok(LoadedModel { model, on_gpu })
        })
    }

    fn service(loader: ModelLoader, card: Arc<CardOwner>) -> Arc<WhisperService> {
        WhisperService::start(WhisperConfig {
            loader,
            ensure_model: None,
            cache_dir: None,
            card,
            model_path: PathBuf::from("test-model.bin"),
        })
    }

    #[test]
    fn a_gpu_request_after_a_cpu_load_reloads_on_the_gpu() {
        let loads = Arc::new(AtomicUsize::new(0));
        let cpu = Recorder::new(Duration::ZERO);
        let gpu = Recorder::new(Duration::ZERO);
        let card = Arc::new(CardOwner::new(Vec::new()));
        let svc = service(loader(cpu.clone(), gpu.clone(), loads.clone()), card);

        svc.transcribe_blocking(&[0.0; 16], &opts(false), &mut |_| {}).unwrap();
        svc.transcribe_blocking(&[0.0; 16], &opts(false), &mut |_| {}).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 1, "a second CPU job reuses the CPU model");
        svc.transcribe_blocking(&[0.0; 16], &opts(true), &mut |_| {}).unwrap();
        assert_eq!(loads.load(Ordering::SeqCst), 2, "the GPU request reloads");
        assert_eq!(cpu.devices(), vec![false, false]);
        assert_eq!(gpu.devices(), vec![true]);
    }

    #[test]
    fn two_callers_run_one_after_the_other() {
        let loads = Arc::new(AtomicUsize::new(0));
        let once = Recorder::new(Duration::from_millis(80));
        let card = Arc::new(CardOwner::new(Vec::new()));
        let svc = service(loader(once.clone(), once.clone(), loads), card);

        let start = Arc::new(std::sync::Barrier::new(3));
        let mut threads = Vec::new();
        for _ in 0..2 {
            let svc = svc.clone();
            let start = start.clone();
            threads.push(std::thread::spawn(move || {
                start.wait();
                svc.transcribe_blocking(&[0.0; 16], &opts(false), &mut |_| {})
            }));
        }
        start.wait();
        for t in threads {
            t.join().unwrap().unwrap();
        }
        assert_eq!(once.peak.load(Ordering::SeqCst), 1, "two transcriptions ran at the same time");
        assert_eq!(once.devices().len(), 2);
    }

    /// A GPU transcriber that runs until the test lets it go, and records when it starts.
    struct Long {
        started: Mutex<Option<Sender<()>>>,
        release: Mutex<Receiver<()>>,
    }

    impl Transcriber for Long {
        fn transcribe(
            &self,
            _samples_16k: &[f32],
            _opts: &TranscribeOptions,
            progress: &mut dyn FnMut(f32),
        ) -> Result<Transcript, WhisperError> {
            progress(0.0);
            if let Some(tx) = self.started.lock().unwrap().take() {
                let _ = tx.send(());
            }
            let release = self.release.lock().unwrap().recv_timeout(Duration::from_secs(10));
            match release {
                Ok(()) => Ok(Transcript::default()),
                Err(_) => Err(WhisperError::Transcribe("the test never let go".into())),
            }
            .inspect(|_| {
                progress(1.0);
            })
        }
    }

    /// A voice family that holds the card while a render runs.
    struct FakeVoice {
        holds: AtomicBool,
        busy: AtomicBool,
        unloads: AtomicUsize,
    }

    impl FakeVoice {
        fn new(holds: bool, busy: bool) -> Arc<Self> {
            Arc::new(Self { holds: AtomicBool::new(holds), busy: AtomicBool::new(busy), unloads: AtomicUsize::new(0) })
        }
    }

    impl CardFamily for FakeVoice {
        fn family(&self) -> Family {
            Family::Voice
        }

        fn holds_card(&self) -> bool {
            self.holds.load(Ordering::SeqCst)
        }

        fn unload(&self) -> Result<(), String> {
            self.unloads.fetch_add(1, Ordering::SeqCst);
            if self.busy.load(Ordering::SeqCst) {
                return Err("The voice model is busy with a render.".into());
            }
            self.holds.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn busy(&self) -> bool {
            self.busy.load(Ordering::SeqCst)
        }
    }

    /// A GPU model that only the test can release.
    fn long_gpu() -> (Arc<Long>, Sender<()>, Receiver<()>) {
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let long = Arc::new(Long { started: Mutex::new(Some(started_tx)), release: Mutex::new(release_rx) });
        (long, release_tx, started_rx)
    }

    #[test]
    fn a_voice_load_during_a_long_transcription_waits_then_loads() {
        let (long, release, started) = long_gpu();
        let model = long.clone() as Arc<dyn Transcriber>;
        let loader: ModelLoader = Arc::new(move |_device| Ok(LoadedModel { model: model.clone(), on_gpu: Some(true) }));
        let card = Arc::new(CardOwner::new(Vec::new()));
        let svc = service(loader, card.clone());
        card.register(svc.clone());

        let worker = {
            let svc = svc.clone();
            std::thread::spawn(move || svc.transcribe_blocking(&[0.0; 16], &opts(true), &mut |_| {}))
        };
        started.recv_timeout(Duration::from_secs(5)).expect("the transcription starts");
        assert!(svc.holds_card(), "the GPU model holds the card");

        let voice = {
            let card = card.clone();
            std::thread::spawn(move || {
                let started = Instant::now();
                card.acquire(Family::Voice).map(|()| started.elapsed())
            })
        };
        // The voice load waits instead of failing after 5 s.
        std::thread::sleep(Duration::from_millis(300));
        assert!(!voice.is_finished(), "the voice acquire did not wait for the transcription");

        release.send(()).unwrap();
        worker.join().unwrap().unwrap();
        let waited = voice.join().unwrap().expect("the voice takes the card after the job");
        assert!(waited >= Duration::from_millis(250), "the voice waited {waited:?}");
        assert!(card.holds(Family::Voice), "the voice holds the card now");
        assert!(!svc.holds_card(), "the transcription model let go");
    }

    #[test]
    fn a_gpu_job_waits_for_a_voice_render_then_runs() {
        let loads = Arc::new(AtomicUsize::new(0));
        let gpu = Recorder::new(Duration::ZERO);
        let model = gpu.clone() as Arc<dyn Transcriber>;
        let counter = loads.clone();
        let loader: ModelLoader = Arc::new(move |_device| {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(LoadedModel { model: model.clone(), on_gpu: Some(true) })
        });
        let voice = FakeVoice::new(true, true);
        let card = Arc::new(CardOwner::new(vec![voice.clone()]));
        let svc = service(loader, card.clone());

        let worker = {
            let svc = svc.clone();
            std::thread::spawn(move || svc.transcribe_blocking(&[0.0; 16], &opts(true), &mut |_| {}))
        };
        std::thread::sleep(Duration::from_millis(250));
        assert_eq!(loads.load(Ordering::SeqCst), 0, "the transcription did not wait for the render");
        // The render ends; the voice model still holds the card until Whisper asks.
        voice.busy.store(false, Ordering::SeqCst);
        worker.join().unwrap().expect("the transcription finishes after the render");
        assert_eq!(loads.load(Ordering::SeqCst), 1);
        assert_eq!(gpu.devices(), vec![true]);
        assert!(voice.unloads.load(Ordering::SeqCst) >= 1, "the voice let go for Whisper");
        assert!(card.holds(Family::Whisper));
    }

    #[test]
    fn a_cancelled_transcription_frees_the_card() {
        // The fake reads the job's own cancel flag, so a cancel ends it at once.
        struct Stopper(Arc<AtomicBool>);
        impl Transcriber for Stopper {
            fn transcribe(
                &self,
                _samples_16k: &[f32],
                _opts: &TranscribeOptions,
                progress: &mut dyn FnMut(f32),
            ) -> Result<Transcript, WhisperError> {
                progress(0.0);
                while !self.0.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Ok(Transcript::default())
            }
        }

        let cancels: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));
        let c = cancels.clone();
        let loader: ModelLoader = Arc::new(move |_device| {
            let flag = Arc::new(AtomicBool::new(false));
            *c.lock().unwrap() = Some(flag.clone());
            Ok(LoadedModel { model: Arc::new(Stopper(flag)), on_gpu: Some(true) })
        });
        let card = Arc::new(CardOwner::new(Vec::new()));
        let svc = service(loader, card.clone());
        card.register(svc.clone());

        let handle = svc.submit_samples(Arc::new(vec![0.0; 16]), opts(true));
        let started = Instant::now();
        while !svc.holds_card() {
            assert!(started.elapsed() < Duration::from_secs(5), "the GPU model never loaded");
            std::thread::sleep(Duration::from_millis(5));
        }
        // Cancel through the same flag the fake watches.
        let flag = cancels.lock().unwrap().clone().expect("the loader ran");
        handle.cancel();
        flag.store(true, Ordering::SeqCst);

        let start = Instant::now();
        while svc.holds_card() {
            assert!(start.elapsed() < Duration::from_secs(5), "the cancelled job kept the card");
            std::thread::sleep(Duration::from_millis(5));
        }
        let acquired = Arc::new(AtomicBool::new(false));
        let card2 = card.clone();
        let acquired2 = acquired.clone();
        let voice = std::thread::spawn(move || card2.acquire(Family::Voice).map(|()| acquired2.store(true, Ordering::SeqCst)));
        voice.join().unwrap().expect("the voice takes the freed card");
        assert!(acquired.load(Ordering::SeqCst));
    }
}
