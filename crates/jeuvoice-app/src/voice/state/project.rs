//! Project open, save, timeline, recent list and export.

use super::*;

impl VoiceTab {
    /// New project with the name field. The script comes from the script field, and the terms
    /// from the Settings profile, like a direct Generate.
    pub fn new_project(&mut self, terms: &jeuvoice_core::terms::Terms) {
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
            terms: terms.clone(),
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
        self.state = VoiceState::Ready;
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
                self.rebuild_timeline();
                self.sync_advanced_fields();
                self.state = VoiceState::Ready;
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
        let options = FileDialogOptions {
            title: crate::i18n::tr!("Open project", "Proje aç").into(),
            directory: Some(self.deps.projects_dir.clone()),
            ..Default::default()
        }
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
    pub(super) fn save_project_async(&self) {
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
    pub(super) fn rebuild_timeline(&mut self) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let audio_dir = dir.join(TAKE_PREFIX);
        let load = |f: &str| audio::decode(&audio_dir.join(f)).unwrap_or(Audio { samples: vec![], rate: 24_000 });
        let para_pause = project.render.para_pause;
        let (joined, starts) = timeline(&project, &load, para_pause);
        self.set_timeline(joined, timeline_words(&project, &starts), project, &starts);
    }

    pub(super) fn set_timeline(&mut self, audio: Audio, words: Vec<Word>, project: Project, starts: &[(usize, f64)]) {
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

    /// Ask where to save the timeline as audio: WAV or MP3, with the chosen loudness.
    pub fn export_audio(&mut self, tx: &mut Tx) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let format = self.export_format;
        let (title, filter) = match format {
            crate::settings::ExportFormat::Wav => {
                (crate::i18n::tr!("Export WAV", "WAV dışa aktar"), crate::i18n::tr!("WAV audio", "WAV ses"))
            }
            crate::settings::ExportFormat::Mp3 => {
                (crate::i18n::tr!("Export MP3", "MP3 dışa aktar"), crate::i18n::tr!("MP3 audio", "MP3 ses"))
            }
        };
        let options = FileDialogOptions {
            title: title.into(),
            directory: Some(dir),
            file_name: Some(format!("{}.{}", project.name, format.ext())),
            ..Default::default()
        }
        .filter(filter, &[format.ext()]);
        tx.save_file(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(to)) => s.voice.write_audio(to),
            Ok(None) => {}
            Err(e) => s.voice.notice = Some(crate::i18n::trf!("The Save window could not open: {e}", "Kaydet penceresi açılamadı: {e}")),
        });
    }

    fn write_audio(&mut self, to: PathBuf) {
        let Some(t) = &self.timeline else { return };
        let audio = t.audio.clone();
        let transcript = self.transcript();
        let script = self.project.as_ref().map(|p| p.script.clone()).unwrap_or_default();
        let (format, loudness, subtitles) = (self.export_format, self.export_loudness.target_lufs(), self.export_subtitles);
        let name = to.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let srt_path = to.with_extension("srt");
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            // The normalization and the MP3 encoder read the copy, never the take or the project.
            let exported = match loudness {
                Some(target) => jeuvoice_core::loudness::normalize(&audio, target, jeuvoice_core::loudness::TRUE_PEAK_DBTP),
                None => audio,
            };
            let saved = match format {
                crate::settings::ExportFormat::Wav => jeuvoice_core::audio::write_wav_16(&to, &exported).map_err(|e| e.to_string()),
                crate::settings::ExportFormat::Mp3 => crate::export::write_mp3(&to, &exported),
            };
            let message = match saved {
                Err(e) => crate::i18n::trf!("{name} could not be saved: {e}", "{name} kaydedilemedi: {e}"),
                Ok(()) if subtitles => match transcript {
                    Some(t) => match std::fs::write(&srt_path, to_srt_scripted(&t, &script)) {
                        Ok(()) => {
                            let srt = srt_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                            crate::i18n::trf!("Saved {name} and {srt}.", "{name} ve {srt} kaydedildi.")
                        }
                        Err(e) => crate::i18n::trf!(
                            "Saved {name}. The subtitles could not be saved: {e}",
                            "{name} kaydedildi. Altyazı kaydedilemedi: {e}"
                        ),
                    },
                    None => crate::i18n::trf!("Saved {name}.", "{name} kaydedildi."),
                },
                Ok(()) => crate::i18n::trf!("Saved {name}.", "{name} kaydedildi."),
            };
            let _ = events_tx.send(VoiceEvent::Notice(message));
            wake();
        });
    }

    /// Ask where to save the timeline words as subtitles. `vtt` picks VTT, else SRT.
    pub fn export_subtitles(&mut self, tx: &mut Tx, vtt: bool) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let (ext, title, filter) = if vtt {
            ("vtt", crate::i18n::tr!("Export VTT", "VTT dışa aktar"), crate::i18n::tr!("VTT subtitles", "VTT altyazı"))
        } else {
            ("srt", crate::i18n::tr!("Export SRT", "SRT dışa aktar"), crate::i18n::tr!("SRT subtitles", "SRT altyazı"))
        };
        let options = FileDialogOptions {
            title: title.into(),
            directory: Some(dir),
            file_name: Some(format!("{}.{ext}", project.name)),
            ..Default::default()
        }
        .filter(filter, &[ext]);
        tx.save_file(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(to)) => s.voice.write_subtitles(to, vtt),
            Ok(None) => {}
            Err(e) => s.voice.notice = Some(crate::i18n::trf!("The Save window could not open: {e}", "Kaydet penceresi açılamadı: {e}")),
        });
    }

    fn write_subtitles(&mut self, to: PathBuf, vtt: bool) {
        let Some(t) = self.transcript() else { return };
        let script = self.project.as_ref().map(|p| p.script.clone()).unwrap_or_default();
        let text = if vtt { to_vtt_scripted(&t, &script) } else { to_srt_scripted(&t, &script) };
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

    /// Ask where to put one WAV per paragraph. The files go next to the chosen path.
    pub fn export_paragraphs(&mut self, tx: &mut Tx) {
        let Some(project) = self.project.clone() else { return };
        let dir = self.deps.projects_dir.join(&project.name);
        let options = FileDialogOptions {
            title: crate::i18n::tr!("Export paragraphs", "Paragrafları dışa aktar").into(),
            directory: Some(dir),
            file_name: Some(format!("{}_p01.wav", project.name)),
            ..Default::default()
        }
        .filter(crate::i18n::tr!("WAV audio", "WAV ses"), &["wav"]);
        tx.save_file(options, move |s: &mut crate::state::App, result, _tx| match result {
            Ok(Some(to)) => s.voice.write_paragraphs(to),
            Ok(None) => {}
            Err(e) => s.voice.notice = Some(crate::i18n::trf!("The Save window could not open: {e}", "Kaydet penceresi açılamadı: {e}")),
        });
    }

    fn write_paragraphs(&mut self, to: PathBuf) {
        let Some(project) = self.project.clone() else { return };
        let out_dir = to.parent().map(Path::to_path_buf).unwrap_or_else(|| self.deps.projects_dir.clone());
        let audio_dir = self.deps.projects_dir.join(&project.name).join(TAKE_PREFIX);
        let prefix = project.name.clone();
        let target = self.export_loudness.target_lufs();
        let (events_tx, wake) = (self.events_tx.clone(), self.waker.clone());
        std::thread::spawn(move || {
            let load = |file: &str| audio::decode(&audio_dir.join(file)).unwrap_or(Audio { samples: vec![], rate: 24_000 });
            let message = match jeuvoice_core::video_export::write_paragraph_wavs(&project, &load, &out_dir, &prefix, target) {
                Ok(files) => {
                    let n = files.len();
                    crate::i18n::trf!("Saved {n} paragraph files.", "{n} paragraf dosyası kaydedildi.")
                }
                Err(e) => crate::i18n::trf!("The paragraph files could not be saved: {e}", "Paragraf dosyaları kaydedilemedi: {e}"),
            };
            let _ = events_tx.send(VoiceEvent::Notice(message));
            wake();
        });
    }
}
