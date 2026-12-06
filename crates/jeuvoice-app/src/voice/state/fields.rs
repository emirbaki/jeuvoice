//! The advanced fields, the pronunciation dictionary and undo.

use super::*;

impl VoiceTab {
    /// Click a word: play from it, and offer the English-terms hint for foreign words.
    pub fn select_word(&mut self, i: usize) {
        self.seek_word(i);
        self.term_suggest = self.timeline.as_ref().and_then(|t| t.words.get(i)).filter(|w| looks_foreign(&w.text)).map(|_| i);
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
        self.notice = Some(
            crate::i18n::tr!("Pronunciation saved. Generate again to hear it.", "Okunuş kaydedildi. Duymak için yeniden üretin.").into(),
        );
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
            // A renamed entry must not leave a duplicate behind. Keep the edited entry, not
            // the first one with the same word.
            let mut at = 0;
            self.pronounce.retain(|(w, _)| {
                let keep = at == index || jeuvoice_core::turkish::tr_lower(w) != low;
                at += 1;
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
        self.notice = Some(
            crate::i18n::tr!("Pronunciation removed. Generate again to hear it.", "Okunuş kaldırıldı. Duymak için yeniden üretin.").into(),
        );
    }

    /// Write the tab's dictionary into the open project and save it.
    fn sync_pron_to_project(&mut self) {
        if let Some(project) = self.project.as_ref() {
            // A dictionary edit is undoable: remember the project before the edit.
            self.history.push(project.clone());
        }
        if let Some(project) = self.project.as_mut() {
            project.terms.pronounce = self.pronounce.clone();
        }
        self.save_project_async();
    }

    /// Reload the fields that come from the project after the project itself changed.
    pub(super) fn refresh_from_project(&mut self) {
        self.pronounce = self.project.as_ref().map(|p| p.terms.pronounce.clone()).unwrap_or_default();
        self.sync_advanced_fields();
    }

    pub fn undo(&mut self) {
        let Some(project) = self.project.clone() else { return };
        if let Some(prev) = self.history.undo(project) {
            self.project = Some(prev);
            self.rebuild_timeline();
            self.refresh_from_project();
            self.save_project_async();
            self.state = VoiceState::Ready;
        }
    }

    pub fn redo(&mut self) {
        let Some(project) = self.project.clone() else { return };
        if let Some(next) = self.history.redo(project) {
            self.project = Some(next);
            self.rebuild_timeline();
            self.refresh_from_project();
            self.save_project_async();
            self.state = VoiceState::Ready;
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
        self.adv_respell = TextEdit::new(terms.respell.iter().map(|(o, n)| format!("{o}={n}")).collect::<Vec<_>>().join(", "));
        self.sync_para_override_fields();
    }

    pub(super) fn sync_para_override_fields(&mut self) {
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
    pub(super) fn read_advanced(&self, project: &mut Project) -> Result<(), String> {
        let guidance: f32 = self
            .adv_guidance
            .text
            .trim()
            .parse()
            .map_err(|_| crate::i18n::tr!("Guidance must be a number.", "Yönlendirme bir sayı olmalı.").to_string())?;
        let base_seed: u64 = self
            .adv_seed
            .text
            .trim()
            .parse()
            .map_err(|_| crate::i18n::tr!("The base seed must be a whole number.", "Temel tohum bir tam sayı olmalı.").to_string())?;
        let pause: f64 = self
            .adv_pause
            .text
            .trim()
            .parse()
            .map_err(|_| crate::i18n::tr!("Pause must be a number.", "Duraklama bir sayı olmalı.").to_string())?;
        let para_pause: f64 = self
            .adv_para_pause
            .text
            .trim()
            .parse()
            .map_err(|_| crate::i18n::tr!("Paragraph pause must be a number.", "Paragraf duraklaması bir sayı olmalı.").to_string())?;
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
            let guidance = parse_opt::<f32>(&self.adv_para_guidance.text).map_err(|_| {
                crate::i18n::tr!("Paragraph guidance must be a number or empty.", "Paragraf yönlendirmesi bir sayı ya da boş olmalı.")
                    .to_string()
            })?;
            let seed = parse_opt::<u64>(&self.adv_para_seed.text).map_err(|_| {
                crate::i18n::tr!("Paragraph seed must be a whole number or empty.", "Paragraf tohumu bir tam sayı ya da boş olmalı.")
                    .to_string()
            })?;
            if guidance.is_none() && seed.is_none() {
                project.render.overrides.remove(&para);
            } else {
                project.render.overrides.insert(para, jeuvoice_core::project::ParaOverride { guidance, seed });
            }
        }
        Ok(())
    }
}
