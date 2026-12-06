//! Voice actions: Generate, retakes, word fixes and the burst loop.

use super::workers::{run_generate, run_inpaint_takes, run_retakes};
use super::*;

impl VoiceTab {
    /// Start a Generate run with the shared engine service and settings.
    pub fn generate(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
        if !VOICE_SUPPORTED || self.is_busy() {
            return;
        }
        self.start_generate(engine, settings, store, force_cpu);
    }

    /// The Generate body: queued when the engine is not there yet.
    fn start_generate(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.state = VoiceState::Starting(PendingAction::Generate);
            return;
        };
        let Some(preset) = self.presets.iter().find(|p| p.name == self.preset_name).cloned() else {
            self.state = VoiceState::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
            return;
        };
        let script = self.script_field.text.clone();
        if script.trim().is_empty() {
            self.state = VoiceState::Failed(crate::i18n::tr!("Paste a script first.", "Önce bir metin yapıştırın.").into());
            return;
        }
        // The adapter may come from Hugging Face: resolve it in the worker, not
        // here, or the first download freezes the window.
        let preset_dir = self.deps.presets_dir.join(&preset.name);
        let ref_audio = preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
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
        // Every Generate records the preset and its render settings, so later retakes and the
        // autofix read the settings the user just rendered with.
        if let Some(project) = self.project.as_mut() {
            project.preset = preset.name.clone();
            project.render = render_from_preset(&preset);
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
        self.state = VoiceState::Rendering { kind: JobKind::Generate, progress: crate::i18n::tr!("Starting…", "Başlıyor…").into() };
        std::thread::spawn(move || {
            run_generate(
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
                say,
            );
        });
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
                    self.notice =
                        Some(crate::i18n::tr!("Drag a region on the wave first.", "Önce dalga üzerinde bir bölge sürükleyin.").into());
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
            self.notice =
                Some(crate::i18n::tr!("Drag a region over spoken words.", "Konuşulan sözcüklerin üzerinde bir bölge sürükleyin.").into());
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
                self.notice =
                    Some(crate::i18n::tr!("Drag a region on the wave first.", "Önce dalga üzerinde bir bölge sürükleyin.").into());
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
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.state = VoiceState::Starting(PendingAction::Retakes { regions, count, stretch });
            return;
        };
        let Some(project) = self.project.clone() else {
            self.notice = Some(crate::i18n::tr!("Generate first.", "Önce üretin.").into());
            return;
        };
        let wanted = jeuvoice_core::preset::canonical_preset_name(&project.preset);
        let Some(preset) = self
            .presets
            .iter()
            .find(|p| p.name == wanted)
            .cloned()
            .or_else(|| self.presets.iter().find(|p| p.name == self.preset_name).cloned())
        else {
            self.state = VoiceState::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
            return;
        };
        let preset_dir = self.deps.presets_dir.join(&preset.name);
        let ref_audio = preset.ref_audio.as_ref().map(|r| preset_dir.join(r).to_string_lossy().into_owned());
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
        self.state = VoiceState::Rendering {
            kind: JobKind::Retakes,
            progress: if stretch.is_some() {
                crate::i18n::tr!("Fixing the stretched word…", "Uzama düzeltiliyor…")
            } else {
                crate::i18n::tr!("Retaking…", "Yeniden çekiliyor…")
            }
            .into(),
        };
        self.active_para = regions.first().map(|&(p, _)| p);
        std::thread::spawn(move || {
            run_retakes(
                api,
                transcriber,
                preset,
                store,
                worker_settings,
                ref_audio,
                ref_prompt,
                project,
                projects_dir,
                regions,
                language,
                use_gpu,
                count,
                stretch,
                say,
            );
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
            self.state = VoiceState::Ready;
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
        self.state = VoiceState::Ready;
    }

    /// After a burst take is used: log the pick, record the change for A/B and move to the next
    /// word.
    fn burst_after_use(&mut self, take_id: u32) {
        let Some(pick) = self.burst_walk.as_ref().and_then(|w| w.current()).cloned() else { return };
        if self.log_picks
            && let Some(project) = self.project.as_ref()
        {
            autofix::log_pick(&self.deps.picks_dir, project, &self.deps.projects_dir, &pick, autofix::PickChoice::Take(take_id));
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
        self.notice = Some(crate::i18n::trf!("Took the {new_p:.2} take for {word}.", "{word} için {new_p:.2} çekimi kullanıldı."));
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
    pub fn retake_word(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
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
        self.adv_respell = TextEdit::new(project.terms.respell.iter().map(|(o, n)| format!("{o}={n}")).collect::<Vec<_>>().join(", "));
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
    pub fn fix_stretch(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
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
    pub fn redo_word(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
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

    /// Start the burst detector for the open project on a worker.
    ///
    /// It decodes every paragraph and runs the mel front end, so it must not run on the UI
    /// thread after every edit. The result comes back as a `VoiceEvent::Bursts`; an older run
    /// that finishes late is dropped by its generation.
    pub fn refresh_bursts(&mut self) {
        self.burst_gen = self.burst_gen.wrapping_add(1);
        let generation = self.burst_gen;
        let Some(project) = self.project.clone() else {
            self.bursts.clear();
            return;
        };
        let projects_dir = self.deps.projects_dir.clone();
        let tx = self.events_tx.clone();
        let wake = self.waker.clone();
        std::thread::spawn(move || {
            let flags = autofix::detect_project(&project, &projects_dir);
            let _ = tx.send(VoiceEvent::Bursts { generation, flags });
            wake();
        });
    }

    /// The waveform marks of the burst words.
    pub fn burst_marks(&self) -> Vec<(usize, crate::waveform::Mark)> {
        self.bursts.iter().map(|b| (b.index, crate::waveform::Mark::Burst)).collect()
    }

    /// Fix every flagged word of the open project.
    pub fn fix_all_bursts(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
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
            self.notice =
                Some(crate::i18n::tr!("Click a word in the timeline first.", "Önce zaman çizelgesinde bir sözcüğe tıklayın.").into());
            return;
        };
        self.burst_walk = None;
        self.burst_merge = false;
        self.start_autofix(engine, settings, store, force_cpu, vec![target], true, autofix::CANDIDATE_SEEDS);
    }

    /// The automatic mode: fix every flagged word that passes the strong rule.
    pub fn auto_fix_bursts(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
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
    pub(super) fn show_burst_step(&mut self) {
        let Some((step, count, pick)) = self.burst_walk.as_ref().and_then(|w| w.current().map(|p| (w.step, w.picks.len(), p.clone())))
        else {
            self.burst_walk = None;
            return;
        };
        self.active_para = Some(pick.para);
        self.picked_take = pick.best();
        self.full_take = Some(pick.para);
        self.state = VoiceState::PickingBurst;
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
        if matches!(self.state, VoiceState::PickingBurst) {
            self.state = VoiceState::Ready;
        }
        self.refresh_bursts();
    }

    fn burst_advance(&mut self) {
        let Some(walk) = self.burst_walk.as_mut() else { return };
        walk.step += 1;
        if walk.step >= walk.picks.len() {
            self.burst_walk = None;
            self.full_take = None;
            self.picked_take = None;
            self.state = VoiceState::Ready;
            self.refresh_bursts();
            self.notice = Some(crate::i18n::tr!("The burst words are done.", "Patlama sözcükleri bitti.").into());
        } else {
            self.show_burst_step();
        }
    }

    /// Three more takes for the word in focus.
    pub fn burst_try_more(&mut self, engine: &mut EngineService, settings: &Settings, store: Arc<dyn TokenStore>, force_cpu: bool) {
        if self.is_busy() {
            return;
        }
        let Some((pick, group)) = self
            .burst_walk
            .as_ref()
            .and_then(|w| w.current().map(|p| (p.clone(), w.picks.get(w.step).map(|p| p.candidates.len() / 3).unwrap_or(0))))
        else {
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
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.state = VoiceState::Starting(PendingAction::Autofix { targets, pick, seeds });
            return;
        };
        let Some(project) = self.project.clone() else { return };
        let wanted = jeuvoice_core::preset::canonical_preset_name(&project.preset);
        let Some(preset) = self
            .presets
            .iter()
            .find(|p| p.name == wanted)
            .cloned()
            .or_else(|| self.presets.iter().find(|p| p.name == self.preset_name).cloned())
        else {
            self.state = VoiceState::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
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
        self.fix_word = None;
        self.picked_take = None;
        self.full_take = None;
        self.active_para = targets.first().map(|t| t.para);
        self.state = VoiceState::Autofixing {
            progress: if pick {
                crate::i18n::tr!("Rendering three burst takes…", "Üç patlama çekimi üretiliyor…")
            } else {
                crate::i18n::tr!("Fixing the bursts…", "Patlamalar düzeltiliyor…")
            }
            .into(),
        };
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
        if !matches!(self.state, VoiceState::Autofixing { .. }) {
            return;
        }
        self.autofix_cancel.store(true, Ordering::SeqCst);
        if let Some(job) = &self.autofix_job
            && let Some(api) = self.engine_api.clone().or_else(|| engine.api())
        {
            let _ = api.cancel(job);
        }
        self.state = VoiceState::Autofixing { progress: crate::i18n::tr!("Stopping the fix…", "Düzeltme durduruluyor…").into() };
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
        self.state = VoiceState::Ready;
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
    pub fn inpaint_plan(&self, i: usize) -> Result<InpaintPlan, String> {
        let project = self.project.as_ref().ok_or_else(|| crate::i18n::tr!("Open a project first.", "Önce bir proje açın.").to_string())?;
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
        log::info!("the take {} has no part tokens: the whole WAV is encoded for the word fix", path.display());
        let frames = take_frames(audio.samples.len());
        if frames == 0 {
            return Err(
                crate::i18n::tr!("The take is too short to fix one word.", "Çekim tek sözcüğü düzeltmek için çok kısa.").to_string()
            );
        }
        let words: Vec<TimedWord> = para.words.iter().map(|w| TimedWord { text: w.text.clone(), start: w.start, end: w.end }).collect();
        let pick = pick_span(&words, local, frames, PAD_S).ok_or_else(|| {
            crate::i18n::tr!("The word has no time in the take. Transcribe it again.", "Sözcüğün çekimde zamanı yok. Yeniden yazıya dökün.")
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
        let Some(api) = self.engine_api.clone().or_else(|| engine.api()) else {
            self.state = VoiceState::Starting(PendingAction::Inpaint { plan, word, count });
            return;
        };
        let Some(project) = self.project.clone() else { return };
        let wanted = jeuvoice_core::preset::canonical_preset_name(&project.preset);
        let Some(preset) = self
            .presets
            .iter()
            .find(|p| p.name == wanted)
            .cloned()
            .or_else(|| self.presets.iter().find(|p| p.name == self.preset_name).cloned())
        else {
            self.state = VoiceState::Failed(crate::i18n::tr!("Choose a preset first.", "Önce bir hazır ayar seçin.").into());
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
        self.state = VoiceState::Rendering {
            kind: JobKind::Inpaint,
            progress: crate::i18n::tr!("Redoing the word…", "Sözcük yeniden üretiliyor…").into(),
        };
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
}
