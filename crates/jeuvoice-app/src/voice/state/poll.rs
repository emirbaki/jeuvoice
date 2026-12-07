//! Worker events, busy checks and progress text.

use super::*;

impl VoiceTab {
    /// Whether a Voice job runs right now, or one waits for the engine.
    ///
    /// Every voice action checks this. While it is true, no second job can start.
    pub fn is_busy(&self) -> bool {
        match &self.state {
            VoiceState::Starting(_) | VoiceState::Rendering { .. } | VoiceState::Autofixing { .. } => true,
            VoiceState::Idle | VoiceState::Ready | VoiceState::PickingBurst | VoiceState::Failed(_) => false,
        }
    }

    /// Whether an action waits for the engine.
    pub(crate) fn has_starting(&self) -> bool {
        matches!(self.state, VoiceState::Starting(_))
    }

    /// Take the action that waited for the engine. The tab becomes Ready; the caller replays
    /// the action, which sets its own state.
    pub(crate) fn take_starting(&mut self) -> Option<PendingAction> {
        if !self.has_starting() {
            return None;
        }
        match std::mem::replace(&mut self.state, VoiceState::Ready) {
            VoiceState::Starting(action) => Some(action),
            _ => None,
        }
    }

    /// Put a progress text on the running state. A late message from an old run is dropped.
    fn set_progress(&mut self, message: String) {
        match &mut self.state {
            VoiceState::Rendering { progress, .. } => *progress = message,
            VoiceState::Autofixing { progress } => *progress = message,
            _ => {}
        }
    }

    /// Recompute the pronunciation flags only when the script or the dictionary changed.
    ///
    /// The view runs every frame, including playback. `analyze` scans the whole script and the
    /// Turkish word list, so the flags are cached here and the view reads the cache.
    pub(crate) fn sync_pron_flags(&mut self) -> bool {
        if self.pron_flags_text == self.script_field.text && self.pron_flags_dict == self.pronounce {
            return false;
        }
        self.pron_flags = jeuvoice_core::pronounce::analyze(&self.script_field.text, &self.pronounce);
        self.pron_flags_text = self.script_field.text.clone();
        self.pron_flags_dict = self.pronounce.clone();
        #[cfg(test)]
        {
            self.pron_flags_runs += 1;
        }
        true
    }

    /// Set the burst marks directly in a test, dropping any detector run still in flight.
    #[cfg(test)]
    pub fn set_bursts_for_tests(&mut self, bursts: Vec<BurstFlag>) {
        self.burst_gen = self.burst_gen.wrapping_add(1);
        self.bursts = bursts;
    }

    /// Take in what the workers finished.
    pub fn poll(&mut self) -> bool {
        let mut changed = self.sync_pron_flags();
        while let Ok(e) = self.events.try_recv() {
            changed = true;
            match e {
                VoiceEvent::Preloaded(state) => {
                    // A failed preload is only a log line: the first render loads again and
                    // shows its own error.
                    if let Preload::Failed(why) = &state {
                        log::error!("the background voice load failed: {why}");
                    }
                    self.preload = state;
                }
                VoiceEvent::Progress(m) => self.set_progress(m),
                VoiceEvent::Done(done) => {
                    let done = *done;
                    let audio_s = done.audio.samples.len() as f64 / f64::from(done.audio.rate.max(1));
                    self.render_stats = Some(RenderStats { audio_s, render_s: done.render_s, load_s: done.load_s });
                    let starts = done.starts.clone();
                    self.set_timeline(done.audio, done.words, done.project, &starts);
                    self.state = VoiceState::Ready;
                    self.sync_advanced_fields();
                    self.save_project_async();
                    // The settings switch decides in `App::poll` whether the run starts.
                    self.auto_fix_after_render = true;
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
                    self.state = VoiceState::Ready;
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
                    self.state = VoiceState::Failed(e);
                    self.autofix_job = None;
                }
                VoiceEvent::Stopped => {
                    self.state = VoiceState::Ready;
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
                    if matches!(self.state, VoiceState::Autofixing { .. }) {
                        self.autofix_job = Some(job);
                    }
                }
                VoiceEvent::Bursts { generation, flags } => {
                    if generation == self.burst_gen {
                        self.bursts = flags;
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
                    self.autofix_job = None;
                    self.autofix_cancel = Arc::new(AtomicBool::new(false));
                    self.state = VoiceState::Ready;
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
                            crate::i18n::tr!(
                                "The burst takes stopped. The finished takes stay.",
                                "Patlama çekimleri durdu. Tamamlanan çekimler korundu."
                            )
                            .into()
                        } else {
                            let n = self.burst_walk.as_ref().map(|w| w.picks.len()).unwrap_or(picks.len());
                            crate::i18n::trf!(
                                "{n} burst words have takes. Listen and pick one.",
                                "{n} patlamalı sözcük için çekim var. Dinleyip birini seçin."
                            )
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
