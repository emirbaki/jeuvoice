//! The card owner: which model family holds the graphics card.
//!
//! The card is 4 GB on this laptop. The clone encoder needs the card alone. The voice model and
//! Whisper reloaded each other on every check, which cost a few seconds per check, until the
//! 8-bit voice made them fit together: a voice render peaks at +1171 MiB in W8A8 (749 MB of
//! weights) and CudaWhisper at +1772 MiB, so both fit a 4096 MiB card with room to spare. A load
//! now leaves the other model alone when the measured free memory covers the known peak of the
//! new family plus a margin; otherwise it unloads it and waits, as before. The encoder and the
//! f16 voice keep the old rule, where the measured peaks do not leave the margin.
//!
//! The families report their own state through [`CardFamily`], so the app tests the rule with
//! fakes and no GPU.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

/// A model family that can hold video memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    /// The transcription model (whisper.cpp or the Rust Whisper).
    Whisper,
    /// The main voice model with its audio decoder. Only a GPU build has it.
    #[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
    Voice,
    /// The clone encoder that turns a reference clip into prompt ids. Only a GPU build has it.
    #[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
    Encoder,
}

impl Family {
    /// The name the user sees when a family does not free the card.
    pub fn plain_name(self) -> &'static str {
        match self {
            Family::Whisper => crate::i18n::tr!("the transcription model", "yazıya çevirme modeli"),
            Family::Voice => crate::i18n::tr!("the voice model", "ses modeli"),
            Family::Encoder => crate::i18n::tr!("the voice encoder", "ses kodlayıcı"),
        }
    }
}

/// One model family, as the card owner sees it.
pub trait CardFamily: Send + Sync {
    fn family(&self) -> Family;
    /// True while this family holds video memory.
    fn holds_card(&self) -> bool;
    /// Free the memory and wait until the model is dropped.
    fn unload(&self) -> Result<(), String>;
    /// True while work runs that must finish before this family can let go. The Whisper
    /// worker reads it to wait for a render instead of failing, and the voice load reads it
    /// the same way.
    fn busy(&self) -> bool {
        false
    }
    /// The measured peak of this family on the card, in MiB above idle, when it is known. A
    /// family that does not give one never shares the card.
    fn peak_mb(&self) -> Option<u32> {
        None
    }
}

/// How long the owner waits for a family to let go of the card.
const WAIT_LIMIT: Duration = Duration::from_secs(5);

/// The room the owner keeps free between the sum of the peaks and the card size, in MiB. The
/// driver and a second CUDA context take a part of the card that nvidia-smi does not name, and
/// the peaks are measurements, not bounds.
const SHARE_MARGIN_MB: u32 = 300;

/// What a non-blocking [`CardOwner::try_acquire`] found.
#[derive(Debug)]
pub enum CardTry {
    /// The family may load.
    Ok,
    /// Another acquire holds the turn. Try again in a moment.
    Busy,
    /// A family holds the card and did not let go now. The text says why.
    Refused(String),
}

/// How often the owner looks again while it waits.
const POLL: Duration = Duration::from_millis(20);

/// The rule: which family holds the card, and which one may take it.
pub struct CardOwner {
    families: Mutex<Vec<Arc<dyn CardFamily>>>,
    /// The families that hold the card now: the voice and Whisper can hold it together.
    holders: Mutex<Vec<Family>>,
    /// One `acquire` at a time. The `families` and `holder` locks are held only for a moment,
    /// never during an unload: the voice worker reads `holds()` in its own load step, so a
    /// long hold of that lock makes the worker and the owner wait for each other.
    turn: Mutex<()>,
    limit: Duration,
    /// A test's free-memory answer, in MiB.
    #[cfg(test)]
    test_free: Mutex<Option<u32>>,
}

impl CardOwner {
    pub fn new(families: Vec<Arc<dyn CardFamily>>) -> Self {
        Self {
            families: Mutex::new(families),
            holders: Mutex::new(Vec::new()),
            turn: Mutex::new(()),
            limit: WAIT_LIMIT,
            #[cfg(test)]
            test_free: Mutex::new(None),
        }
    }

    /// A test sets its own limit, so it does not wait 5 s for a stuck family.
    #[cfg(test)]
    fn with_limit(families: Vec<Arc<dyn CardFamily>>, limit: Duration) -> Self {
        Self {
            families: Mutex::new(families),
            holders: Mutex::new(Vec::new()),
            turn: Mutex::new(()),
            limit,
            #[cfg(test)]
            test_free: Mutex::new(None),
        }
    }

    /// A test sets the free video memory, in MiB.
    #[cfg(test)]
    fn set_free_mb(&self, free: u32) {
        *self.test_free.lock().unwrap_or_else(|e| e.into_inner()) = Some(free);
    }

    /// Add a family. The app registers each model when it is built, so a family that no tab
    /// made yet cannot hold the card.
    pub fn register(&self, family: Arc<dyn CardFamily>) {
        self.families.lock().unwrap_or_else(|e| e.into_inner()).push(family);
    }

    /// The families that hold the card now, oldest first.
    #[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn holders(&self) -> Vec<Family> {
        self.holders.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// True when `family` holds the card now.
    pub fn holds(&self, family: Family) -> bool {
        self.holders.lock().unwrap_or_else(|e| e.into_inner()).contains(&family)
    }

    /// Make room for `family`: unload every other family that holds the card and wait until
    /// each one is free. A family that does not let go gives a plain error.
    #[cfg(any(feature = "cuda-kernels", test))]
    pub fn acquire(&self, family: Family) -> Result<(), String> {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.acquire_locked(family, &mut |_| {})
    }

    /// `acquire` with a callback for the user. It runs for each family that must let go
    /// before `family` can load, so a waiting tab can say why it waits.
    #[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
    pub fn acquire_waiting(&self, family: Family, on_wait: &mut dyn FnMut(Family)) -> Result<(), String> {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        self.acquire_locked(family, on_wait)
    }

    /// `acquire`, but it does not wait for another `acquire` to finish. `Busy` means one
    /// holds the turn now. The Whisper worker polls this, so a waiting transcription never
    /// blocks the voice load that asks for the card.
    pub fn try_acquire(&self, family: Family) -> CardTry {
        let Ok(_turn) = self.turn.try_lock() else { return CardTry::Busy };
        match self.acquire_locked(family, &mut |_| {}) {
            Ok(()) => CardTry::Ok,
            Err(e) => CardTry::Refused(e),
        }
    }

    /// True when a family other than `family` runs work that must finish first.
    pub fn others_busy(&self, family: Family) -> bool {
        self.families.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|f| f.family() != family && f.busy())
    }

    /// The rule, with the turn already held by the caller.
    fn acquire_locked(&self, family: Family, on_wait: &mut dyn FnMut(Family)) -> Result<(), String> {
        // A copy of the list, so a family can register while an unload runs.
        let others: Vec<Arc<dyn CardFamily>> =
            self.families.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|f| f.family() != family).cloned().collect();
        for other in &others {
            if !other.holds_card() {
                continue;
            }
            if self.shares(family, other.family()) {
                continue;
            }
            on_wait(other.family());
            other.unload()?;
            self.wait_free(other.as_ref())?;
            self.drop_holder(other.family());
        }
        self.add_holder(family);
        Ok(())
    }

    /// True when `family` may load next to `other` without unloading it.
    fn shares(&self, family: Family, other: Family) -> bool {
        // A dev switch keeps the old swap for a measurement.
        if std::env::var("JEUVOICE_CARD_SHARE").map(|v| v == "0").unwrap_or(false) {
            return false;
        }
        // Only the voice and Whisper share: the encoder needs the whole card for its own load.
        let pair_ok = matches!((family, other), (Family::Voice, Family::Whisper) | (Family::Whisper, Family::Voice));
        if !pair_ok {
            return false;
        }
        let (Some(new_peak), Some(_other_peak)) = (self.peak_of(family), self.peak_of(other)) else {
            return false;
        };
        self.free_mb().is_some_and(|free| free >= new_peak + SHARE_MARGIN_MB)
    }

    /// The peak a registered family reports, in MiB.
    fn peak_of(&self, family: Family) -> Option<u32> {
        self.families.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|f| f.family() == family).and_then(|f| f.peak_mb())
    }

    /// The free video memory of the whole card, in MiB.
    #[cfg(not(test))]
    fn free_mb(&self) -> Option<u32> {
        free_vram_mb()
    }

    /// A test gives the usage directly; without one, the real card answers, so a GPU test can
    /// exercise the sharing.
    #[cfg(test)]
    fn free_mb(&self) -> Option<u32> {
        let set = *self.test_free.lock().unwrap_or_else(|e| e.into_inner());
        set.or_else(free_vram_mb)
    }

    fn add_holder(&self, family: Family) {
        let mut holders = self.holders.lock().unwrap_or_else(|e| e.into_inner());
        if !holders.contains(&family) {
            holders.push(family);
        }
    }

    fn drop_holder(&self, family: Family) {
        self.holders.lock().unwrap_or_else(|e| e.into_inner()).retain(|f| *f != family);
    }

    /// Note that `family` let go of the card. Another family can take it.
    pub fn release(&self, family: Family) {
        self.drop_holder(family);
    }

    /// Unload one family and wait until it is free, for a load that did not fit next to it.
    pub fn evict(&self, family: Family) -> Result<(), String> {
        let _turn = self.turn.lock().unwrap_or_else(|e| e.into_inner());
        let target = self.families.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|f| f.family() == family).cloned();
        if let Some(target) = target
            && target.holds_card()
        {
            target.unload()?;
            self.wait_free(target.as_ref())?;
        }
        self.drop_holder(family);
        Ok(())
    }

    /// Poll until the family reports that it is free. The driver returns the memory a moment
    /// after the free (measured: about 0.2 s for the encoder), so one read is not enough.
    fn wait_free(&self, family: &dyn CardFamily) -> Result<(), String> {
        let started = Instant::now();
        while family.holds_card() {
            if started.elapsed() >= self.limit {
                let name = family.family().plain_name();
                let secs = self.limit.as_secs();
                return Err(crate::i18n::trf!(
                    "{name} did not free the graphics card within {secs} seconds. Close other apps that use the graphics card and try again.",
                    "{name} {secs} saniye içinde ekran kartını boşaltmadı. Ekran kartını kullanan diğer uygulamaları kapatıp tekrar deneyin."
                ));
            }
            std::thread::sleep(POLL);
        }
        Ok(())
    }
}

static OWNER: OnceLock<Arc<CardOwner>> = OnceLock::new();

/// The one card owner of the process.
pub fn owner() -> &'static Arc<CardOwner> {
    OWNER.get_or_init(|| Arc::new(CardOwner::new(Vec::new())))
}

/// True when an error is the driver refusing an allocation: a model that does not fit next to
/// the other one. The text comes from the CUDA layer in plain words, so the check reads words.
pub fn is_out_of_memory(text: &str) -> bool {
    let text = text.to_lowercase();
    text.contains("out of memory")
        || text.contains("out_of_memory")
        || text.contains("outofmemory")
        || text.contains("memory allocation")
        || text.contains("free memory")
}

/// The free video memory of the whole card, in MiB. WDDM does not report per process, so the
/// whole-card figure is the one that decides.
fn free_vram_mb() -> Option<u32> {
    let out = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// A family that remembers what the owner did to it.
    struct Fake {
        family: Family,
        loaded: AtomicBool,
        unloads: AtomicUsize,
        peak: Option<u32>,
    }

    impl Fake {
        fn new(family: Family, loaded: bool) -> Arc<Self> {
            Arc::new(Self { family, loaded: AtomicBool::new(loaded), unloads: AtomicUsize::new(0), peak: None })
        }

        fn with_peak(family: Family, loaded: bool, peak: u32) -> Arc<Self> {
            Arc::new(Self { family, loaded: AtomicBool::new(loaded), unloads: AtomicUsize::new(0), peak: Some(peak) })
        }

        fn unload_count(&self) -> usize {
            self.unloads.load(Ordering::SeqCst)
        }
    }

    impl CardFamily for Fake {
        fn family(&self) -> Family {
            self.family
        }

        fn holds_card(&self) -> bool {
            self.loaded.load(Ordering::SeqCst)
        }

        fn unload(&self) -> Result<(), String> {
            self.unloads.fetch_add(1, Ordering::SeqCst);
            self.loaded.store(false, Ordering::SeqCst);
            Ok(())
        }

        fn peak_mb(&self) -> Option<u32> {
            self.peak
        }
    }

    #[test]
    fn a_voice_load_unloads_whisper_and_the_encoder() {
        let whisper = Fake::new(Family::Whisper, true);
        let voice = Fake::new(Family::Voice, false);
        let encoder = Fake::new(Family::Encoder, true);
        let owner = CardOwner::new(vec![whisper.clone(), voice.clone(), encoder.clone()]);

        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 1, "Whisper holds the card");
        assert_eq!(encoder.unload_count(), 1, "the encoder holds the card");
        assert_eq!(voice.unload_count(), 0, "the voice does not unload itself");
        assert!(owner.holds(Family::Voice));
    }

    #[test]
    fn a_free_family_is_left_alone() {
        let whisper = Fake::new(Family::Whisper, false);
        let reason = Fake::new(Family::Voice, false);
        let owner = CardOwner::new(vec![whisper.clone(), reason]);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 0, "a family that holds nothing is not unloaded");
    }

    #[test]
    fn a_stuck_family_gives_a_plain_error() {
        struct Stuck(AtomicUsize);

        impl CardFamily for Stuck {
            fn family(&self) -> Family {
                Family::Whisper
            }

            fn holds_card(&self) -> bool {
                true
            }

            fn unload(&self) -> Result<(), String> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Ok(())
            }
        }

        let stuck = Arc::new(Stuck(AtomicUsize::new(0)));
        let voice = Fake::new(Family::Voice, false);
        let owner = CardOwner::with_limit(vec![stuck.clone(), voice], Duration::from_millis(60));
        let err = owner.acquire(Family::Voice).unwrap_err();
        assert_eq!(stuck.0.load(Ordering::SeqCst), 1, "the owner asks once");
        assert!(err.contains("graphics card") || err.contains("ekran kartı"), "{err}");
        assert!(err.contains("Close other apps") || err.contains("diğer uygulamaları"), "the error says what to do: {err}");
    }

    #[test]
    fn the_owner_waits_for_a_slow_family() {
        // The unload returns before the memory is free, as the encoder thread does today.
        struct Slow(Arc<AtomicBool>, Duration);

        impl CardFamily for Slow {
            fn family(&self) -> Family {
                Family::Encoder
            }

            fn holds_card(&self) -> bool {
                self.0.load(Ordering::SeqCst)
            }

            fn unload(&self) -> Result<(), String> {
                let flag = Arc::clone(&self.0);
                let linger = self.1;
                std::thread::spawn(move || {
                    std::thread::sleep(linger);
                    flag.store(false, Ordering::SeqCst);
                });
                Ok(())
            }
        }

        // The one timing test of the wait loop: the unload frees the card after 150 ms, and the
        // owner must not return before 120 ms of that. The 30 ms slack absorbs a slow machine.
        let slow = Arc::new(Slow(Arc::new(AtomicBool::new(true)), Duration::from_millis(150)));
        let owner = CardOwner::new(vec![slow]);
        let started = Instant::now();
        owner.acquire(Family::Voice).unwrap();
        assert!(started.elapsed() >= Duration::from_millis(120), "the owner did not wait: {:?}", started.elapsed());
    }

    #[test]
    fn the_same_family_twice_unloads_nothing() {
        let whisper = Fake::new(Family::Whisper, true);
        let voice = Fake::new(Family::Voice, true);
        let owner = CardOwner::new(vec![whisper.clone(), voice]);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 1);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 1, "a second voice load unloads nothing");
    }

    #[test]
    fn a_registered_family_is_unloaded_too() {
        let whisper = Fake::new(Family::Whisper, true);
        let owner = CardOwner::new(Vec::new());
        owner.register(whisper.clone());
        owner.acquire(Family::Encoder).unwrap();
        assert_eq!(whisper.unload_count(), 1, "a family registered after the owner still counts");
        assert!(owner.holds(Family::Encoder));
    }

    #[test]
    fn holder_answers_while_an_acquire_waits_for_an_unload() {
        // A family whose unload blocks until the test releases it. The voice worker reads
        // `holds()` in its own load step, so `holds()` must not wait for the unload: else the
        // worker and the owner wait for each other.
        struct Slow {
            loaded: Arc<AtomicBool>,
            unloading: std::sync::mpsc::Sender<()>,
            release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
        }

        impl CardFamily for Slow {
            fn family(&self) -> Family {
                Family::Voice
            }

            fn holds_card(&self) -> bool {
                self.loaded.load(Ordering::SeqCst)
            }

            fn unload(&self) -> Result<(), String> {
                self.unloading.send(()).ok();
                let _ = self.release.lock().unwrap().recv();
                self.loaded.store(false, Ordering::SeqCst);
                Ok(())
            }
        }

        let (unloading_tx, unloading_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let loaded = Arc::new(AtomicBool::new(true));
        let slow = Arc::new(Slow { loaded, unloading: unloading_tx, release: std::sync::Mutex::new(release_rx) });
        let owner = Arc::new(CardOwner::new(vec![slow]));
        let o = owner.clone();
        let t = std::thread::spawn(move || o.acquire(Family::Encoder));
        // The acquire is now inside the blocked unload.
        unloading_rx.recv_timeout(Duration::from_secs(10)).expect("the unload starts");
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let o = owner.clone();
        let h = std::thread::spawn(move || {
            let _ = o.holders();
            done_tx.send(()).ok();
        });
        done_rx.recv_timeout(Duration::from_secs(5)).expect("holders() waited for the unload");
        release_tx.send(()).ok();
        t.join().unwrap().unwrap();
        h.join().unwrap();
        assert!(owner.holds(Family::Encoder));
    }

    #[test]
    fn a_family_registers_while_an_acquire_waits() {
        // The `families` list is not locked during an unload, so a new family can register.
        struct Slow {
            unloading: std::sync::mpsc::Sender<()>,
            release: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
        }

        impl CardFamily for Slow {
            fn family(&self) -> Family {
                Family::Voice
            }

            fn holds_card(&self) -> bool {
                true
            }

            fn unload(&self) -> Result<(), String> {
                self.unloading.send(()).ok();
                let _ = self.release.lock().unwrap().recv();
                Err("busy".into())
            }
        }

        let (unloading_tx, unloading_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let owner = Arc::new(CardOwner::new(vec![Arc::new(Slow { unloading: unloading_tx, release: std::sync::Mutex::new(release_rx) })]));
        let o = owner.clone();
        let t = std::thread::spawn(move || o.acquire(Family::Encoder));
        unloading_rx.recv_timeout(Duration::from_secs(10)).expect("the unload starts");
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let o = owner.clone();
        let r = std::thread::spawn(move || {
            o.register(Fake::new(Family::Whisper, false));
            done_tx.send(()).ok();
        });
        done_rx.recv_timeout(Duration::from_secs(5)).expect("register waited for the unload");
        release_tx.send(()).ok();
        r.join().unwrap();
        assert!(t.join().unwrap().is_err());
    }

    #[test]
    fn the_voice_and_whisper_share_the_card_when_it_fits() {
        // The measured peaks: 8-bit voice 1171, Whisper 1772. The voice is loaded, so the card
        // holds about 133 (desktop) + 1171; a whisper load needs 1772 and a 300 MiB margin.
        let whisper = Fake::with_peak(Family::Whisper, false, 1772);
        let voice = Fake::with_peak(Family::Voice, true, 1171);
        let owner = CardOwner::new(vec![whisper.clone(), voice.clone()]);
        owner.acquire(Family::Voice).unwrap();
        owner.set_free_mb(4096 - 133 - 1171);
        owner.acquire(Family::Whisper).unwrap();
        assert_eq!(voice.unload_count(), 0, "the voice stays next to Whisper");
        assert!(owner.holds(Family::Voice) && owner.holds(Family::Whisper));

        // The voice loads next to a loaded Whisper too.
        let whisper = Fake::with_peak(Family::Whisper, true, 1772);
        let voice = Fake::with_peak(Family::Voice, false, 1171);
        let owner = CardOwner::new(vec![whisper.clone(), voice.clone()]);
        owner.acquire(Family::Whisper).unwrap();
        owner.set_free_mb(4096 - 133 - 1772);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 0, "Whisper stays next to the voice");
        assert!(owner.holds(Family::Voice) && owner.holds(Family::Whisper));
    }

    #[test]
    fn a_full_card_keeps_the_swap() {
        // The f16 voice needs 1689 and 300 MiB of margin; with 4096 - 133 - 1772 = 2191 free,
        // that is still enough, so the f16 example needs a second app on the card to fail.
        let whisper = Fake::with_peak(Family::Whisper, true, 1772);
        let voice = Fake::with_peak(Family::Voice, false, 1689);
        let owner = CardOwner::new(vec![whisper.clone(), voice.clone()]);
        owner.set_free_mb(1600);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 1, "1600 MiB free is not enough for the f16 voice");
        assert!(!owner.holds(Family::Whisper) && owner.holds(Family::Voice));
    }

    #[test]
    fn the_encoder_never_shares() {
        let encoder = Fake::with_peak(Family::Encoder, true, 500);
        let whisper = Fake::with_peak(Family::Whisper, false, 1772);
        let owner = CardOwner::new(vec![encoder.clone(), whisper.clone()]);
        owner.set_free_mb(3500);
        owner.acquire(Family::Whisper).unwrap();
        assert_eq!(encoder.unload_count(), 1, "the encoder needs the card alone");
    }

    #[test]
    fn a_family_without_a_peak_does_not_share() {
        let whisper = Fake::new(Family::Whisper, true);
        let voice = Fake::with_peak(Family::Voice, false, 1171);
        let owner = CardOwner::new(vec![whisper.clone(), voice]);
        owner.set_free_mb(3500);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(whisper.unload_count(), 1, "no peak, no sharing");
    }

    #[test]
    fn an_out_of_memory_line_is_recognised() {
        assert!(is_out_of_memory("The GPU failed: CUDA_ERROR_OUT_OF_MEMORY"));
        assert!(is_out_of_memory("the graphics card needs 93 MB of free memory, but only 85 MB is free"));
        assert!(!is_out_of_memory("the model file is missing"));
    }

    #[test]
    fn evicting_one_family_frees_it_and_keeps_the_others() {
        let whisper = Fake::with_peak(Family::Whisper, true, 1772);
        let voice = Fake::with_peak(Family::Voice, true, 1171);
        let owner = CardOwner::new(vec![whisper.clone(), voice.clone()]);
        owner.acquire(Family::Voice).unwrap();
        owner.evict(Family::Whisper).unwrap();
        assert_eq!(whisper.unload_count(), 1);
        assert!(owner.holds(Family::Voice) && !owner.holds(Family::Whisper));
    }

    #[test]
    fn a_release_lets_another_family_take_the_card() {
        let voice = Fake::new(Family::Voice, false);
        let owner = CardOwner::new(vec![voice]);
        owner.acquire(Family::Voice).unwrap();
        assert!(owner.holds(Family::Voice));
        owner.release(Family::Voice);
        assert!(owner.holders().is_empty());
        owner.release(Family::Whisper);
        assert!(owner.holders().is_empty(), "a release of another family changes nothing");
    }
}
