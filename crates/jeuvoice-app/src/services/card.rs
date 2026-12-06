//! The card owner: one model family on the graphics card at a time.
//!
//! The card is 4 GB on this laptop. The main voice model needs about 1.4 GB, the clone encoder
//! about 0.5 GB and Whisper about 1.8 GB, so two of them do not fit together. A render with a
//! full card took 202 s instead of 6 s (measured). This module keeps the rule: a load of one
//! family unloads the others first and waits until each one has let go.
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
}

/// How long the owner waits for a family to let go of the card.
const WAIT_LIMIT: Duration = Duration::from_secs(5);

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
    holder: Mutex<Option<Family>>,
    /// One `acquire` at a time. The `families` and `holder` locks are held only for a moment,
    /// never during an unload: the voice worker reads `holder()` in its own load step, so a
    /// long hold of that lock makes the worker and the owner wait for each other.
    turn: Mutex<()>,
    limit: Duration,
}

impl CardOwner {
    pub fn new(families: Vec<Arc<dyn CardFamily>>) -> Self {
        Self { families: Mutex::new(families), holder: Mutex::new(None), turn: Mutex::new(()), limit: WAIT_LIMIT }
    }

    /// A test sets its own limit, so it does not wait 5 s for a stuck family.
    #[cfg(test)]
    fn with_limit(families: Vec<Arc<dyn CardFamily>>, limit: Duration) -> Self {
        Self { families: Mutex::new(families), holder: Mutex::new(None), turn: Mutex::new(()), limit }
    }

    /// Add a family. The app registers each model when it is built, so a family that no tab
    /// made yet cannot hold the card.
    pub fn register(&self, family: Arc<dyn CardFamily>) {
        self.families.lock().unwrap_or_else(|e| e.into_inner()).push(family);
    }

    /// The family that holds the card, if any. The voice worker of a GPU build reads it.
    #[cfg_attr(not(feature = "cuda-kernels"), allow(dead_code))]
    pub fn holder(&self) -> Option<Family> {
        *self.holder.lock().unwrap_or_else(|e| e.into_inner())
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
            on_wait(other.family());
            other.unload()?;
            self.wait_free(other.as_ref())?;
        }
        *self.holder.lock().unwrap_or_else(|e| e.into_inner()) = Some(family);
        Ok(())
    }

    /// Note that `family` let go of the card. Another family can take it.
    pub fn release(&self, family: Family) {
        let mut holder = self.holder.lock().unwrap_or_else(|e| e.into_inner());
        if *holder == Some(family) {
            *holder = None;
        }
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// A family that remembers what the owner did to it.
    struct Fake {
        family: Family,
        loaded: AtomicBool,
        unloads: AtomicUsize,
    }

    impl Fake {
        fn new(family: Family, loaded: bool) -> Arc<Self> {
            Arc::new(Self { family, loaded: AtomicBool::new(loaded), unloads: AtomicUsize::new(0) })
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
        assert_eq!(owner.holder(), Some(Family::Voice));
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
        assert_eq!(owner.holder(), Some(Family::Encoder));
    }

    #[test]
    fn holder_answers_while_an_acquire_waits_for_an_unload() {
        // A family whose unload blocks until the test releases it. The voice worker reads
        // `holder()` in its own load step, so `holder()` must not wait for the unload: else the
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
            let _ = o.holder();
            done_tx.send(()).ok();
        });
        done_rx.recv_timeout(Duration::from_secs(5)).expect("holder() waited for the unload");
        release_tx.send(()).ok();
        t.join().unwrap().unwrap();
        h.join().unwrap();
        assert_eq!(owner.holder(), Some(Family::Encoder));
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
    fn a_release_lets_another_family_take_the_card() {
        let voice = Fake::new(Family::Voice, false);
        let owner = CardOwner::new(vec![voice]);
        owner.acquire(Family::Voice).unwrap();
        assert_eq!(owner.holder(), Some(Family::Voice));
        owner.release(Family::Voice);
        assert_eq!(owner.holder(), None);
        owner.release(Family::Whisper);
        assert_eq!(owner.holder(), None, "a release of another family changes nothing");
    }
}
