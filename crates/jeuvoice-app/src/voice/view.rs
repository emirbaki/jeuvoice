//! The Voice tab: project bar, script or timeline, takes, play bar and status.

use jeuvoice_core::pronounce::{FlagKind, analyze};
use jeuvoice_core::transcript::STRETCH_WARN;
use rune::tok::{space, type_};
use rune::{Color, Drag, El, Key, KeyEvent, Phase, ScrollSpec, TextEdit, Tx, col, el, row, text, text_input};

use crate::i18n::{tr, trf};
use crate::marks::{counts_text, marks};
use crate::state::App;
use crate::transcribe_tab::{button, red, section};
use crate::voice::state::{VOICE_SUPPORTED, VoiceState, VoiceTimeline};
use crate::waveform::waveform;

const LEFT_W: f32 = 200.0;
/// One recent row: a text line with 4 pt above and below.
const RECENT_ROW_H: f32 = 28.0;
/// The height cap of the recent list (six rows). The takes stay visible below it.
const RECENT_H: f32 = 6.0 * RECENT_ROW_H;

use crate::style::green;

pub fn view(s: &App) -> El {
    if !VOICE_SUPPORTED {
        return col().w_full().grow(1.0).center().child(
            text(tr!("The voice engine does not run on this Mac yet.", "Ses motoru bu Mac'te henüz çalışmıyor."))
                .font(type_::BODY)
                .color(crate::style::theme().text),
        );
    }
    col()
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .gap(space::S3)
        .padding(space::S3)
        .child(
            row()
                .w_full()
                .grow(1.0)
                .min_h(0.0)
                .gap(space::S3)
                .child(crate::style::glass_blur("glass-voice-takes", side_column(s).padding(space::S3)))
                .child(
                    crate::style::glass_blur("glass-voice-editor", main_column(s).w_full().padding(space::S3))
                        .grow(1.0)
                        .min_w(0.0)
                        .h_full()
                        .min_h(0.0),
                ),
        )
        .child(crate::style::glass_blur("glass-voice-play", play_bar(s)))
        .on_key(|s: &mut App, ev: &KeyEvent, _tx: &mut Tx| {
            if voice_field_focused(s) {
                return false;
            }
            match &ev.key {
                Key::Text(space_key) if space_key == " " && !ev.mods.cmd && !ev.mods.ctrl && !ev.mods.alt => {
                    if !s.voice.can_play() {
                        return false;
                    }
                    let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                    voice.toggle_play(transcribe.player_mut());
                    true
                }
                Key::Left => {
                    let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                    voice.nudge(-5.0, transcribe.player_mut());
                    true
                }
                Key::Right => {
                    let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                    voice.nudge(5.0, transcribe.player_mut());
                    true
                }
                Key::Command('z') if ev.mods.cmd && !ev.mods.shift => {
                    s.voice.undo();
                    true
                }
                Key::Command('y') if ev.mods.cmd => {
                    s.voice.redo();
                    true
                }
                Key::Command('Z') if ev.mods.cmd => {
                    s.voice.redo();
                    true
                }
                _ => false,
            }
        })
}

/// Text fields that keep keyboard shortcuts for themselves while focused.
fn voice_field_focused(s: &App) -> bool {
    let v = &s.voice;
    v.script_field.focused
        || v.name_field.focused
        || v.fix_word.as_ref().is_some_and(|f| f.field.focused)
        || v.adv_guidance.focused
        || v.adv_seed.focused
        || v.adv_pause.focused
        || v.adv_para_pause.focused
        || v.adv_en.focused
        || v.adv_quote.focused
        || v.adv_respell.focused
        || v.adv_para_guidance.focused
        || v.adv_para_seed.focused
        || v.pron_word.focused
        || v.pron_say.focused
}

fn side_column(s: &App) -> El {
    let t = crate::style::theme();
    let v = &s.voice;
    let mut list = col().w_full().gap(space::S1);
    for p in &v.presets {
        let on = p.name == v.preset_name;
        let name = p.name.clone();
        let label = name.clone();
        list = list.child(
            el().key(format!("preset-{name}"))
                .role("radio")
                .checked(on)
                .label(label.as_str())
                .focusable(true)
                .padding(space::S2)
                .radius(10.0)
                .fill(if on { crate::style::palette().accent.alpha(0.22) } else { t.control_track })
                .hover(if on { crate::style::palette().accent.alpha(0.30) } else { crate::style::hover_fill() })
                .cursor(rune::Cursor::Pointer)
                .on_press(move |s: &mut App| s.voice.preset_name = name.clone())
                .child(text(label).font(type_::LABEL).color(t.text)),
        );
    }
    let mut side = col()
        .w(LEFT_W)
        .h_full()
        .min_h(0.0)
        .gap(space::S2)
        .child(section(tr!("Recent", "Son projeler")))
        .child(recent_list(s))
        .child(section(tr!("Voice", "Ses")))
        .child(list);
    side = side.child(section(tr!("Takes", "Çekimler"))).child(takes_panel(s));
    side.child(col().w_full().grow(1.0).min_h(0.0).scroll(ScrollSpec { stick_bottom: false }).child(takes_list(s)))
}

/// The most recent projects: a tap opens one.
fn recent_list(s: &App) -> El {
    let t = crate::style::theme();
    let mut list = col().w_full().gap(space::S1);
    if s.voice.recent.is_empty() {
        list = list
            .child(text(tr!("No projects yet.", "Henüz proje yok.")).key("voice-recent-empty").font(type_::LABEL).color(t.text_secondary));
    }
    for (i, p) in s.voice.recent.iter().enumerate() {
        let dir = p.dir.clone();
        let age = p.age_text();
        list = list.child(
            el().key(format!("voice-recent-{i}"))
                .role("button")
                .label(p.name.as_str())
                .w_full()
                .center_y()
                .gap(space::S1)
                .px(space::S2)
                .py(space::S1)
                .radius(10.0)
                .fill(t.card)
                .hover(crate::style::hover_fill())
                .cursor(rune::Cursor::Pointer)
                .on_press(move |s: &mut App| s.voice.open_project(&dir))
                .child(
                    text(p.name.clone())
                        .key(format!("voice-recent-name-{i}"))
                        .font(type_::BODY)
                        .color(t.text)
                        .grow(1.0)
                        .min_w(0.0)
                        .truncate(),
                )
                .child(text(age).key(format!("voice-recent-age-{i}")).font(type_::LABEL).color(t.text_secondary)),
        );
    }
    col()
        .key("voice-recent")
        .w_full()
        .h(recent_height(s.voice.recent.len()))
        .min_h(0.0)
        .scroll(ScrollSpec { stick_bottom: false })
        .child(list)
}

/// The list height: as tall as its rows, but at most [`RECENT_H`].
fn recent_height(rows: usize) -> f32 {
    (rows.max(1) as f32 * RECENT_ROW_H).min(RECENT_H)
}

/// Takes of the panel paragraph: play/select, use, and three more.
fn takes_panel(s: &App) -> El {
    col()
        .w_full()
        .gap(space::S1)
        .child(
            row()
                .w_full()
                .center_y()
                .gap(space::S2)
                .flex_wrap()
                .child(button(
                    "voice-retake",
                    tr!("Retake region", "Bölgeyi yeniden çek"),
                    !s.voices.is_busy() && !s.voice.is_busy(),
                    |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.retake(engine.engine_mut(), &settings, store, cpu)
                    },
                ))
                .child(button(
                    "voice-try-more",
                    tr!("+ Try 3 more", "+ 3 tane daha dene"),
                    !s.voices.is_busy() && !s.voice.is_busy(),
                    |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.try_more(engine.engine_mut(), &settings, store, cpu)
                    },
                )),
        )
        .child(button("voice-use-take", tr!("Use this take", "Bu çekimi kullan"), !s.voice.is_busy(), |s, _| s.voice.use_take()))
        .child(
            row()
                .w_full()
                .center_y()
                .gap(space::S2)
                .child(button("voice-undo", tr!("Undo", "Geri al"), s.voice.history.can_undo(), |s, _| s.voice.undo()))
                .child(button("voice-redo", tr!("Redo", "Yinele"), s.voice.history.can_redo(), |s, _| s.voice.redo())),
        )
}

/// One take row: tap to play and pick it for "Use this take".
fn takes_list(s: &App) -> El {
    let t = crate::style::theme();
    let mut list = col().w_full().gap(space::S1);
    let mut takes: Vec<(usize, u32)> = s
        .voice
        .panel_para()
        .and_then(|p| {
            s.voice
                .project
                .as_ref()?
                .paragraphs
                .iter()
                .find(|q| q.index == p)
                .map(|q| (p, q.takes.iter().map(|t| t.id).collect::<Vec<_>>()))
        })
        .map(|(p, ids)| ids.into_iter().map(|id| (p, id)).collect())
        .unwrap_or_default();
    if takes.is_empty() {
        return list.child(text(tr!("No takes yet.", "Henüz çekim yok.")).font(type_::LABEL).color(t.text_secondary));
    }
    // The burst picker lists the candidate takes of the word in focus, lowest score first.
    let burst =
        s.voice.burst_walk.as_ref().and_then(|w| w.current()).filter(|p| takes.first().is_some_and(|&(para, _)| p.para == para)).cloned();
    if let Some(p) = &burst {
        takes.sort_by(|a, b| match (p.candidate(a.1), p.candidate(b.1)) {
            (Some(x), Some(y)) => crate::voice::autofix::rank_cmp(x, y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        });
    }
    // A stretch session puts the shortest word first. A take without a score keeps its place.
    let session = s.voice.stretch.as_ref().filter(|st| takes.first().is_some_and(|&(para, _)| st.para == para));
    if let Some(st) = session {
        if st.scores.iter().all(|&(_, score)| score.is_none()) {
            list = list.child(
                text(tr!(
                    "The word was not found in the new takes. Listen and pick one.",
                    "Sözcük yeni çekimlerde bulunamadı. Dinleyip birini seçin."
                ))
                .key("voice-stretch-missing")
                .font(type_::LABEL)
                .color(t.text_secondary)
                .wrap(),
            );
        }
        takes.sort_by(|a, b| match (st.score(a.1).flatten(), st.score(b.1).flatten()) {
            (Some(x), Some(y)) => x.total_cmp(&y),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => std::cmp::Ordering::Equal,
        });
    }
    for (para, id) in takes {
        let on = s.voice.picked_take == Some(id);
        let mut row = el()
            .key(format!("take-{id}"))
            .role("button")
            .label(trf!("Take {id}", "Çekim {id}").as_str())
            .w_full()
            .px(space::S2)
            .py(space::S1)
            .gap(space::S2)
            .radius(10.0)
            .fill(if on { crate::style::palette().accent.alpha(0.18) } else { t.card })
            .hover(if on { crate::style::palette().accent.alpha(0.28) } else { crate::style::hover_fill() })
            .cursor(rune::Cursor::Pointer)
            .on_press(move |s: &mut App| {
                let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                voice.play_take(transcribe.player_mut(), para, id)
            })
            .child(text(trf!("▶ Take {id}", "▶ Çekim {id}")).font(type_::BODY).color(t.text).grow(1.0).min_w(0.0));
        if let Some((p, c)) = burst.as_ref().and_then(|p| p.candidate(id).map(|c| (p, c))) {
            let best = p.best() == Some(id);
            let (score, band) = (c.prob, c.band0);
            let value = trf!("burst {score:.2} · {band:.1} dB", "patlama {score:.2} · {band:.1} dB");
            row = row.child(
                text(if best { format!("★ {value}") } else { value }).key(format!("take-score-{id}")).font(type_::LABEL).color(if best {
                    crate::style::green()
                } else {
                    t.text_secondary
                }),
            );
        }
        if let Some(score) = session.and_then(|st| st.score(id)).flatten() {
            let value = tr!("{score:.2} s/syllable", "{score:.2} sn/hece", score = score);
            let warn = score > STRETCH_WARN;
            row = row.child(
                text(if warn { format!("⚠ {value}") } else { value }).key(format!("take-score-{id}")).font(type_::LABEL).color(if warn {
                    crate::style::orange()
                } else {
                    t.text_secondary
                }),
            );
        }
        list = list.child(row);
    }
    list
}

fn main_column(s: &App) -> El {
    let t = crate::style::theme();
    let v = &s.voice;
    let title = v.project.as_ref().map(|p| p.name.clone()).unwrap_or_else(|| tr!("No project", "Proje yok").into());
    let audio_label = match v.export_format {
        crate::settings::ExportFormat::Wav => tr!("Export WAV", "WAV dışa aktar"),
        crate::settings::ExportFormat::Mp3 => tr!("Export MP3", "MP3 dışa aktar"),
    };
    let header = row()
        .w_full()
        .center_y()
        .gap(space::S1)
        .child(text(title).key("voice-project").font(type_::TITLE).color(t.text).grow(1.0).truncate())
        .child(button("voice-open", tr!("Open…", "Aç…"), true, |s, tx| s.voice.open_dialog(tx)))
        .child(button("voice-new", tr!("New", "Yeni"), true, |s, _| {
            s.voice.new_project(&s.settings.terms);
            s.transcribe.player_mut().clear(crate::services::player::PlayerOwner::Voice);
        }))
        .child(crate::style::button_kind(
            "voice-generate",
            tr!("Generate", "Üret"),
            crate::style::ButtonKind::Main,
            (v.project.is_some() || !v.script_field.text.trim().is_empty()) && !s.voices.is_busy() && !v.is_busy(),
            |s, _| s.generate_voice(),
        ))
        .child(button("voice-export-options", tr!("Export options", "Dışa aktarma seçenekleri"), v.timeline.is_some(), |s, _| {
            s.voice.export_open = !s.voice.export_open
        }))
        .child(button("voice-export-wav", audio_label, v.timeline.is_some(), |s, tx| s.voice.export_audio(tx)))
        .child(button("voice-export-srt", tr!("Export SRT", "SRT dışa aktar"), v.timeline.is_some(), |s, tx| {
            s.voice.export_subtitles(tx, false)
        }));

    let mut main = col()
        .key("voice-main")
        .grow(1.0)
        .min_w(0.0)
        .h_full()
        .min_h(0.0)
        .gap(space::S2)
        .scroll(ScrollSpec { stick_bottom: false })
        .child(header)
        .child(name_row(s));
    if v.export_open {
        main = main.child(export_panel(s));
    }
    match (v.timeline.as_ref(), v.project.as_ref()) {
        (Some(tl), Some(_)) => {
            main = main.child(wave_card(s, tl));
        }
        _ => {
            main = main.child(script_field(s));
        }
    }
    main = main.child(status_row(s));
    if let Some((n, count, pick)) = v.burst_heading() {
        main = main.child(burst_pick_panel(s, &pick, n, count));
    }
    if let Some(stats) = &v.render_stats {
        main = main.child(
            text(crate::voice::state::render_time_text(stats)).key("voice-render-time").font(type_::BODY).color(t.text_secondary).wrap(),
        );
    }
    if !v.diff.is_empty() {
        main = main.child(text(counts_text(&v.diff)).key("voice-counts").font(type_::BODY).color(t.text).wrap());
    }
    if v.term_suggest.is_some() {
        main = main.child(button("voice-add-en-term", tr!("Add to English terms?", "İngilizce terimlere eklensin mi?"), true, |s, _| {
            s.voice.add_en_term()
        }));
    }
    if v.fix_word.is_some() {
        main = main.child(fix_panel(s));
    }
    main = main.child(advanced_block(s));
    main = main.child(burst_extra(s));
    main = main.child(pronunciation_panel(s));
    if let Some(n) = &v.notice {
        main = main.child(text(crate::core_text::message(n)).key("voice-notice").font(type_::LABEL).color(t.text_secondary).wrap());
    }
    main
}

/// The export choices for video work: format, loudness, subtitle sidecar and the
/// per-paragraph export. The choices are saved with the settings.
fn export_panel(s: &App) -> El {
    use crate::settings::{ExportFormat, ExportLoudness};
    let t = crate::style::theme();
    let v = &s.voice;
    let format = row()
        .center_y()
        .gap(space::S1)
        .child(text(tr!("Format", "Biçim")).font(type_::LABEL).color(t.text_secondary))
        .child(export_pill("voice-export-format-wav", "WAV", v.export_format == ExportFormat::Wav, |s, _| {
            s.set_export_format(ExportFormat::Wav)
        }))
        .child(export_pill("voice-export-format-mp3", "MP3", v.export_format == ExportFormat::Mp3, |s, _| {
            s.set_export_format(ExportFormat::Mp3)
        }));
    let loudness = row()
        .center_y()
        .gap(space::S1)
        .child(text(tr!("Loudness", "Ses düzeyi")).font(type_::LABEL).color(t.text_secondary))
        .child(export_pill("voice-export-loudness-off", tr!("Off", "Kapalı"), v.export_loudness == ExportLoudness::Off, |s, _| {
            s.set_export_loudness(ExportLoudness::Off)
        }))
        .child(export_pill("voice-export-loudness-minus16", "-16 LUFS", v.export_loudness == ExportLoudness::Minus16, |s, _| {
            s.set_export_loudness(ExportLoudness::Minus16)
        }))
        .child(export_pill("voice-export-loudness-minus14", "-14 LUFS", v.export_loudness == ExportLoudness::Minus14, |s, _| {
            s.set_export_loudness(ExportLoudness::Minus14)
        }));
    col()
        .key("voice-export-options-panel")
        .w_full()
        .gap(space::S2)
        .padding(space::S2)
        .radius(10.0)
        .fill(t.card)
        .child(section(tr!("Export for video", "Video için dışa aktar")))
        .child(format)
        .child(loudness)
        .child(
            row()
                .center_y()
                .gap(space::S2)
                .child(export_switch(v.export_subtitles))
                .child(text(tr!("Write an SRT next to the audio", "Sesin yanına SRT yaz")).font(type_::LABEL).color(t.text)),
        )
        .child(
            row()
                .gap(space::S1)
                .child(button("voice-export-vtt", tr!("Export VTT", "VTT dışa aktar"), true, |s, tx| {
                    s.voice.export_subtitles(tx, true)
                }))
                .child(button("voice-export-paragraphs", tr!("Each paragraph", "Her paragraf"), true, |s, tx| {
                    s.voice.export_paragraphs(tx)
                })),
        )
        .child(
            text(tr!(
                "WAV or MP3 for the timeline, and one WAV for each paragraph. The loudness change touches only the exported files.",
                "Zaman çizgisi için WAV ya da MP3, her paragraf için bir WAV. Ses düzeyi değişikliği yalnızca dışa aktarılan dosyalara dokunur."
            ))
            .font(type_::LABEL)
            .color(t.text_secondary)
            .wrap(),
        )
}

fn export_pill(key: &str, label: &str, on: bool, on_press: impl Fn(&mut App, ()) + 'static) -> El {
    let t = crate::style::theme();
    el().key(key)
        .role("radio")
        .checked(on)
        .label(label)
        .focusable(true)
        .padding(space::S2)
        .radius(10.0)
        .fill(if on { crate::style::palette().accent.alpha(0.22) } else { t.control_track })
        .hover(if on { crate::style::palette().accent.alpha(0.30) } else { crate::style::hover_fill() })
        .cursor(rune::Cursor::Pointer)
        .on_press(move |s: &mut App| on_press(s, ()))
        .child(text(label).font(type_::LABEL).color(t.text))
}

fn export_switch(on: bool) -> El {
    let t = crate::style::theme();
    let knob = el().w(18.0).h(18.0).radius(9.0).fill(t.text);
    let track = el()
        .key("voice-export-subtitles")
        .role("switch")
        .checked(on)
        .label(tr!("Write an SRT next to the audio", "Sesin yanına SRT yaz"))
        .focusable(true)
        .w(44.0)
        .h(24.0)
        .padding(3.0)
        .radius(12.0)
        .fill(if on { crate::style::palette().accent } else { t.control_track });
    let track = track.hover(if on { crate::style::palette().accent.mix(rune::Color::WHITE, 0.14) } else { crate::style::hover_fill() });
    let track = if on { track.justify_end() } else { track.justify_start() };
    track.cursor(rune::Cursor::Pointer).on_press(move |s: &mut App| s.set_export_subtitles(!on)).child(knob)
}
fn fix_panel(s: &App) -> El {
    let t = crate::style::theme();
    let fix = s.voice.fix_word.as_ref().expect("fix panel shows for a word");
    let heard = s.voice.timeline.as_ref().and_then(|tl| tl.words.get(fix.index)).map(|w| w.text.clone()).unwrap_or_default();
    let field = text_input(&fix.field, type_::BODY)
        .key("voice-say-as")
        .single_line()
        .w(220.0)
        .padding(space::S1)
        .radius(10.0)
        .fill(crate::style::field_fill())
        .border(1.0, crate::style::field_border())
        .on_edit(|s: &mut App| &mut s.voice.fix_word.as_mut().expect("fix panel shows").field);
    col()
        .gap(space::S1)
        .child(
            text(trf!("Say it as (heard “{heard}”):", "Şöyle söylensin (duyulan: “{heard}”):"))
                .font(type_::LABEL)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(
            row()
                .gap(space::S2)
                .flex_wrap()
                .child(field)
                .child(button(
                    "voice-retake-word",
                    tr!("Retake word", "Sözcüğü yeniden çek"),
                    !s.voices.is_busy() && !s.voice.is_busy(),
                    |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.retake_word(engine.engine_mut(), &settings, store, cpu)
                    },
                ))
                .child(button(
                    "voice-fix-stretch",
                    tr!("Fix stretch", "Uzamayı düzelt"),
                    !s.voices.is_busy() && !s.voice.is_busy(),
                    |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.fix_stretch(engine.engine_mut(), &settings, store, cpu)
                    },
                ))
                .child(button(
                    "voice-redo-word",
                    tr!("Redo word", "Kelimeyi yeniden üret"),
                    !s.voices.is_busy() && !s.voice.is_busy(),
                    |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.redo_word(engine.engine_mut(), &settings, store, cpu)
                    },
                ))
                .child(button("voice-fix-burst", tr!("Fix", "Düzelt"), !s.voices.is_busy() && !s.voice.is_busy(), {
                    let index = fix.index;
                    move |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.fix_burst_word(engine.engine_mut(), &settings, store, cpu, index)
                    }
                }))
                .child(button("voice-fix-cancel", tr!("Cancel", "İptal"), true, |s, _| s.voice.cancel_fix())),
        )
}

/// The pronunciation dictionary: written words that the engine should hear differently.
///
/// The text field keeps the user's spelling. The panel offers a suggestion for a foreign
/// word, a pick for a homophone, and an editable word -> spoken form list.
fn pronunciation_panel(s: &App) -> El {
    let t = crate::style::theme();
    let v = &s.voice;
    let flags = analyze(&v.script_field.text, &v.pronounce);
    let count = flags.len();
    let toggle_label = trf!("Pronunciation ({count} flagged)", "Telaffuz ({count} işaretli)");
    let mut block = col().key("voice-pronounce").w_full().gap(space::S2).child(
        row()
            .w_full()
            .center_y()
            .gap(space::S2)
            .child(button("voice-pronounce-toggle", &toggle_label, true, |s, _| s.voice.pron_open = !s.voice.pron_open))
            .child(button("voice-pronounce-add", tr!("Add a word", "Sözcük ekle"), true, |s, _| {
                s.voice.pron_open = true;
                s.voice.pron_editing = None;
                s.voice.pron_word = TextEdit::new("");
                s.voice.pron_say = TextEdit::new("");
            })),
    );
    if !v.pron_open {
        return block;
    }
    if flags.is_empty() && v.pronounce.is_empty() {
        block = block.child(
            text(tr!("No circumflex or foreign word in this script.", "Bu metinde şapkalı ya da yabancı sözcük yok."))
                .font(type_::LABEL)
                .color(t.text_secondary)
                .wrap(),
        );
    }
    for flag in &flags {
        let word = flag.word.clone();
        let suggestion = flag.suggestion.clone().unwrap_or_default();
        let word_key = word.to_lowercase().replace([' ', '\'', '’'], "-");
        let mut row_el = row().w_full().center_y().gap(space::S1).flex_wrap();
        let kind = match flag.kind {
            FlagKind::Circumflex => tr!("circumflex", "şapka"),
            FlagKind::Homophone => tr!("homophone", "eşsesli"),
            FlagKind::Foreign if flag.confirmed => tr!("foreign", "yabancı"),
            FlagKind::Foreign => tr!("foreign, unconfirmed rule", "yabancı, onaysız kural"),
        };
        let label = if flag.kind == FlagKind::Circumflex {
            trf!("{word} -> {suggestion} (applied)", "{word} -> {suggestion} (uygulanır)")
        } else {
            trf!("{word} -> {suggestion}", "{word} -> {suggestion}")
        };
        row_el = row_el.child(
            text(format!("{label}  [{kind}]"))
                .key(format!("voice-pron-flag-{}", word.to_lowercase()))
                .font(type_::LABEL)
                .color(if flag.kind == FlagKind::Homophone { crate::style::orange() } else { t.text })
                .wrap(),
        );
        match flag.kind {
            FlagKind::Homophone => {
                let (w1, s1) = (word.clone(), suggestion.clone());
                let w2 = word.clone();
                row_el = row_el
                    .child(button(
                        &format!("voice-pron-hat-{word_key}"),
                        tr!("Use the circumflex", "Şapkalıyı kullan"),
                        true,
                        move |s, _| s.voice.pron_accept(&w1, &s1),
                    ))
                    .child(button(&format!("voice-pron-plain-{word_key}"), tr!("Keep it plain", "Düz kalsın"), true, move |s, _| {
                        let w = w2.clone();
                        s.voice.pron_accept(&w, &w)
                    }));
            }
            FlagKind::Foreign => {
                let (w1, s1) = (word.clone(), suggestion.clone());
                let (w2, s2) = (word.clone(), suggestion.clone());
                let accept_label = if flag.confirmed { tr!("Add to dictionary", "Sözlüğe ekle") } else { tr!("Accept", "Kabul et") };
                row_el = row_el
                    .child(button(&format!("voice-pron-accept-{word_key}"), accept_label, true, move |s, _| s.voice.pron_accept(&w1, &s1)))
                    .child(button(&format!("voice-pron-edit-suggest-{word_key}"), tr!("Edit", "Düzenle"), true, move |s, _| {
                        s.voice.pron_open = true;
                        s.voice.pron_editing = None;
                        s.voice.pron_word = TextEdit::new(w2.clone());
                        s.voice.pron_say = TextEdit::new(s2.clone());
                    }));
            }
            FlagKind::Circumflex => {}
        }
        block = block.child(row_el);
    }
    if !v.pronounce.is_empty() {
        block = block.child(text(tr!("Your dictionary:", "Sözlüğünüz:")).font(type_::LABEL).color(t.text_secondary));
    }
    for (i, (word, spoken)) in v.pronounce.iter().enumerate() {
        block = block.child(
            row()
                .w_full()
                .center_y()
                .gap(space::S1)
                .child(
                    text(format!("{word} -> {spoken}"))
                        .key(format!("voice-pron-entry-{i}"))
                        .font(type_::LABEL)
                        .color(t.text)
                        .grow(1.0)
                        .wrap(),
                )
                .child(button(&format!("voice-pron-entry-edit-{i}"), tr!("Edit", "Düzenle"), true, move |s, _| s.voice.pron_begin_edit(i)))
                .child(button(&format!("voice-pron-entry-remove-{i}"), tr!("Remove", "Kaldır"), true, move |s, _| s.voice.pron_remove(i))),
        );
    }
    let word_field = text_input(&v.pron_word, type_::BODY)
        .key("voice-pron-word")
        .single_line()
        .w(160.0)
        .padding(space::S1)
        .radius(10.0)
        .fill(crate::style::field_fill())
        .border(1.0, crate::style::field_border())
        .on_edit(|s: &mut App| &mut s.voice.pron_word);
    let say_field = text_input(&v.pron_say, type_::BODY)
        .key("voice-pron-say")
        .single_line()
        .w(160.0)
        .padding(space::S1)
        .radius(10.0)
        .fill(crate::style::field_fill())
        .border(1.0, crate::style::field_border())
        .on_edit(|s: &mut App| &mut s.voice.pron_say);
    let editing = v.pron_editing.is_some();
    block.child(
        row()
            .w_full()
            .center_y()
            .gap(space::S2)
            .flex_wrap()
            .child(text(tr!("Word", "Sözcük")).font(type_::LABEL).color(t.text_secondary))
            .child(word_field)
            .child(text(tr!("Say it as", "Okunuşu")).font(type_::LABEL).color(t.text_secondary))
            .child(say_field)
            .child(button("voice-pron-save", if editing { tr!("Save", "Kaydet") } else { tr!("Add", "Ekle") }, true, |s, _| {
                s.voice.pron_save_form()
            }))
            .child(button("voice-pron-cancel", tr!("Cancel", "İptal"), editing, |s, _| s.voice.pron_cancel_edit())),
    )
}

/// Advanced render settings, closed by default.
fn advanced_block(s: &App) -> El {
    let mut block = col().gap(space::S2);
    block =
        block.child(button("voice-advanced", tr!("Advanced", "Gelişmiş"), true, |s, _| s.voice.advanced_open = !s.voice.advanced_open));
    if !s.voice.advanced_open {
        return block;
    }
    let para =
        s.voice.panel_para().map(|p| trf!("Paragraph {p}", "Paragraf {p}")).unwrap_or_else(|| tr!("Paragraph –", "Paragraf –").into());
    block
        .child(adv_text(s, "voice-guidance", tr!("Guidance", "Yönlendirme"), |s| &s.voice.adv_guidance, |s| &mut s.voice.adv_guidance))
        .child(adv_text(s, "voice-seed", tr!("Base seed", "Temel tohum"), |s| &s.voice.adv_seed, |s| &mut s.voice.adv_seed))
        .child(adv_text(s, "voice-pause", tr!("Pause", "Duraklama"), |s| &s.voice.adv_pause, |s| &mut s.voice.adv_pause))
        .child(adv_text(
            s,
            "voice-para-pause",
            tr!("Paragraph pause", "Paragraf duraklaması"),
            |s| &s.voice.adv_para_pause,
            |s| &mut s.voice.adv_para_pause,
        ))
        .child(tr_rule_switch(s.voice.adv_tr_rule))
        .child(auto_fix_switch(s.settings.voice_auto_fix))
        .child(picks_switch(s.settings.burst_save_picks))
        .child(adv_text(s, "voice-en", tr!("English terms (,)", "İngilizce terimler (,)"), |s| &s.voice.adv_en, |s| &mut s.voice.adv_en))
        .child(adv_text(
            s,
            "voice-quote",
            tr!("Quote terms (,)", "Tırnaklı terimler (,)"),
            |s| &s.voice.adv_quote,
            |s| &mut s.voice.adv_quote,
        ))
        .child(adv_text(
            s,
            "voice-respell",
            tr!("Respell OLD=NEW (,)", "Okunuş ESKİ=YENİ (,)"),
            |s| &s.voice.adv_respell,
            |s| &mut s.voice.adv_respell,
        ))
        .child(
            text(trf!("{para} guidance/seed (empty = default)", "{para} yönlendirme/tohum (boş = varsayılan)"))
                .font(type_::LABEL)
                .color(crate::style::theme().text_secondary),
        )
        .child(adv_text(
            s,
            "voice-para-guidance",
            tr!("Guidance", "Yönlendirme"),
            |s| &s.voice.adv_para_guidance,
            |s| &mut s.voice.adv_para_guidance,
        ))
        .child(adv_text(s, "voice-para-seed", tr!("Seed", "Tohum"), |s| &s.voice.adv_para_seed, |s| &mut s.voice.adv_para_seed))
        .child(button("voice-adv-apply", tr!("Apply", "Uygula"), true, |s, _| s.voice.apply_advanced()))
}

/// The Turkish syllable length rule: on by default, off compares the old estimate.
fn tr_rule_switch(on: bool) -> El {
    let t = crate::style::theme();
    let knob = el().w(18.0).h(18.0).radius(9.0).fill(t.text);
    let track = el()
        .key("voice-tr-rule")
        .role("switch")
        .checked(on)
        .label(tr!("Turkish syllable length", "Türkçe hece uzunluğu"))
        .focusable(true)
        .w(44.0)
        .h(24.0)
        .padding(3.0)
        .radius(12.0)
        .fill(if on { crate::style::palette().accent } else { t.control_track })
        .hover(if on { crate::style::palette().accent.mix(rune::Color::WHITE, 0.14) } else { crate::style::hover_fill() });
    let track = if on { track.justify_end() } else { track.justify_start() };
    row()
        .center_y()
        .gap(space::S2)
        .child(track.cursor(rune::Cursor::Pointer).on_press(move |s: &mut App| s.voice.adv_tr_rule = !on).child(knob))
        .child(text(tr!("Turkish syllable length", "Türkçe hece uzunluğu")).font(type_::LABEL).color(t.text_secondary))
}

fn adv_text(s: &App, key: &str, label: &str, get: fn(&App) -> &TextEdit, set: fn(&mut App) -> &mut TextEdit) -> El {
    let t = crate::style::theme();
    row().gap(space::S2).child(text(label).font(type_::LABEL).color(t.text_secondary).w(140.0)).child(
        text_input(get(s), type_::BODY)
            .key(key)
            .single_line()
            .w(220.0)
            .padding(space::S1)
            .radius(10.0)
            .fill(crate::style::field_fill())
            .border(1.0, crate::style::field_border())
            .on_edit(move |s: &mut App| set(s)),
    )
}

fn name_row(s: &App) -> El {
    let t = crate::style::theme();
    let field = text_input(&s.voice.name_field, type_::BODY)
        .key("voice-name")
        .single_line()
        .w(220.0)
        .padding(space::S1)
        .radius(10.0)
        .fill(crate::style::field_fill())
        .border(1.0, crate::style::field_border())
        .on_edit(|s: &mut App| &mut s.voice.name_field);
    row().gap(space::S2).child(text(tr!("Project:", "Proje:")).font(type_::LABEL).color(t.text_secondary)).child(field)
}

fn script_field(s: &App) -> El {
    let t = crate::style::theme();
    let field = text_input(&s.voice.script_field, type_::BODY)
        .key("voice-script")
        .w_full()
        .padding(space::S2)
        .placeholder(
            tr!("Paste the script here, one paragraph per block", "Metni buraya yapıştırın, her blokta bir paragraf"),
            t.text_secondary,
        )
        .on_edit(|s: &mut App| &mut s.voice.script_field);
    // A multi-line field paints its whole text, so a fixed height on the field itself
    // would spill the lines over the status below. The scroll viewport clips them and
    // keeps the caret in view.
    col()
        .key("voice-script-viewport")
        .w_full()
        .h(220.0)
        .min_h(0.0)
        .radius(10.0)
        .fill(crate::style::field_fill())
        .border(1.0, crate::style::field_border())
        .scroll(ScrollSpec { stick_bottom: false })
        .scroll_margin(space::S2)
        .child(field)
}

fn wave_card(s: &App, tl: &VoiceTimeline) -> El {
    let t = crate::style::theme();
    let card = col().w_full().padding(space::S2).radius(12.0).fill(t.card).gap(space::S2);
    let mut word_marks = marks(&s.voice.diff, &tl.words);
    word_marks.extend(s.voice.burst_marks());
    card.child(waveform(
        "voice-wave",
        &s.voice.view,
        &tl.peaks,
        &tl.words,
        &word_marks,
        tl.duration,
        |s: &mut App| &mut s.voice.view,
        |s: &mut App, i| s.voice.select_word(i),
        |s: &mut App, i| s.voice.fix_word(i),
        None,
    ))
}

/// The burst picker: the word in focus, its scored takes, and the actions.
fn burst_pick_panel(s: &App, pick: &crate::voice::autofix::BurstPick, n: usize, count: usize) -> El {
    let t = crate::style::theme();
    let word = pick.word.clone();
    let best = pick.best().and_then(|id| pick.score(id)).unwrap_or(pick.old_p);
    let old = pick.old_p;
    let heading = trf!(
        "Burst {n} of {count}: {word} ({old:.2} → {best:.2}). Pick a take.",
        "Patlama {n}/{count}: {word} ({old:.2} → {best:.2}). Bir çekim seçin."
    );
    let mut plays = row().w_full().gap(space::S2).flex_wrap();
    let mut ranked: Vec<&crate::voice::autofix::PickCandidate> = pick.candidates.iter().collect();
    ranked.sort_by(|a, b| crate::voice::autofix::rank_cmp(a, b));
    for c in ranked {
        let para = pick.para;
        let (id, p, b) = (c.take, c.prob, c.band0);
        let label = trf!("▶ take {id} · p {p:.2} · {b:.1} dB", "▶ çekim {id} · p {p:.2} · {b:.1} dB");
        plays = plays.child(button(&format!("voice-burst-play-{id}"), &label, true, move |s, _| {
            let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
            voice.play_take(transcribe.player_mut(), para, id)
        }));
    }
    col()
        .key("voice-burst-pick")
        .w_full()
        .gap(space::S1)
        .child(text(heading).key("voice-burst-heading").font(type_::BODY).color(t.text).wrap())
        .child(plays)
        .child(
            row()
                .gap(space::S2)
                .flex_wrap()
                .child(button("voice-burst-use", tr!("Use this take", "Bu çekimi kullan"), !s.voice.is_busy(), |s, _| s.voice.burst_use()))
                .child(button(
                    "voice-burst-more",
                    tr!("Try 3 more", "3 tane daha dene"),
                    !s.voices.is_busy() && !s.voice.is_busy(),
                    |s, _| {
                        let store = s.token_store();
                        let settings = s.settings.clone();
                        let cpu = false;
                        let (engine, voice) = (&mut s.transcribe, &mut s.voice);
                        voice.burst_try_more(engine.engine_mut(), &settings, store, cpu)
                    },
                ))
                .child(button("voice-burst-skip", tr!("Skip", "Atla"), true, |s, _| s.voice.burst_skip()))
                .child(button("voice-burst-close", tr!("Close", "Kapat"), true, |s, _| s.voice.burst_close())),
        )
}

/// The status line, with the burst fix button and Cancel in the same row.
fn status_row(s: &App) -> El {
    let v = &s.voice;
    let status =
        text(status_text(&v.state)).key("voice-status").font(type_::BODY).color(status_color(&v.state)).wrap().grow(1.0).min_w(0.0);
    let mut row_el = row().w_full().center_y().gap(space::S2).flex_wrap().child(status);
    match &v.preload {
        crate::voice::state::Preload::Running => {
            row_el = row_el.child(
                text(tr!("The voice model is loading in the background…", "Ses modeli arka planda yükleniyor…"))
                    .key("voice-preload")
                    .font(type_::LABEL)
                    .color(crate::style::theme().text_secondary),
            );
        }
        crate::voice::state::Preload::Ready(secs) => {
            row_el = row_el.child(
                text(trf!("The voice model is ready ({secs:.1} s).", "Ses modeli hazır ({secs:.1} sn)."))
                    .key("voice-preload")
                    .font(type_::LABEL)
                    .color(crate::style::theme().text_secondary),
            );
        }
        _ => {}
    }
    if v.timeline.is_some() {
        let n = v.bursts.len();
        let label = trf!("Fix bursts ({n})", "Patlamaları düzelt ({n})");
        row_el = row_el.child(button("voice-autofix-all", &label, n > 0 && !s.voices.is_busy() && !v.is_busy(), |s, _| {
            let store = s.token_store();
            let settings = s.settings.clone();
            let cpu = false;
            let (engine, voice) = (&mut s.transcribe, &mut s.voice);
            voice.fix_all_bursts(engine.engine_mut(), &settings, store, cpu)
        }));
    }
    if matches!(v.state, VoiceState::Autofixing { .. }) {
        row_el = row_el.child(button("voice-autofix-cancel", tr!("Cancel", "İptal"), true, |s, _| {
            let engine = &mut s.transcribe;
            s.voice.cancel_autofix(engine.engine_mut());
        }));
    }
    row_el
}

/// The burst run result and the changed words. Empty until a run changes something, so the tab
/// keeps its layout otherwise.
fn burst_extra(s: &App) -> El {
    let t = crate::style::theme();
    let v = &s.voice;
    let mut block = col().w_full().gap(space::S1);
    if let Some(stats) = &v.autofix_stats {
        let (kept, words, secs, mean) = (stats.kept, stats.words, stats.seconds, stats.per_word_mean());
        block = block.child(
            text(trf!(
                "Burst fix: {kept} kept, {words} tried, {secs:.1} s ({mean:.1} s per word).",
                "Patlama düzeltmesi: {kept} tutuldu, {words} denendi, {secs:.1} sn (sözcük başına {mean:.1} sn)."
            ))
            .key("voice-autofix-stats")
            .font(type_::LABEL)
            .color(t.text_secondary)
            .wrap(),
        );
    }
    for (i, ch) in v.autofix_changes.iter().enumerate() {
        let word = ch.word.clone();
        let (old, new) = (ch.old_p, ch.new_p);
        let scores = trf!("{word} ({old:.2} → {new:.2})", "{word} ({old:.2} → {new:.2})");
        block = block.child(
            row()
                .w_full()
                .center_y()
                .gap(space::S2)
                .flex_wrap()
                .child(text(scores).key(format!("voice-autofix-change-{i}")).font(type_::LABEL).color(t.text))
                .child(button(&format!("voice-autofix-before-{i}"), tr!("Before", "Önce"), true, move |s, _| {
                    let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                    voice.play_burst_ab(i, true, transcribe.player_mut())
                }))
                .child(button(&format!("voice-autofix-after-{i}"), tr!("After", "Sonra"), true, move |s, _| {
                    let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                    voice.play_burst_ab(i, false, transcribe.player_mut())
                }))
                .child(button(&format!("voice-autofix-revert-{i}"), tr!("Revert", "Geri al"), true, move |s, _| s.voice.revert_burst(i))),
        );
    }
    block
}

/// The "Fix bursts after render" switch. Off by default and saved with the settings.
fn auto_fix_switch(on: bool) -> El {
    let t = crate::style::theme();
    let knob = el().w(18.0).h(18.0).radius(9.0).fill(t.text);
    let track = el()
        .key("voice-auto-fix")
        .role("switch")
        .checked(on)
        .label(tr!("Fix bursts after render", "Render sonrası otomatik düzelt"))
        .focusable(true)
        .w(44.0)
        .h(24.0)
        .padding(3.0)
        .radius(12.0)
        .fill(if on { crate::style::palette().accent } else { t.control_track })
        .hover(if on { crate::style::palette().accent.mix(rune::Color::WHITE, 0.14) } else { crate::style::hover_fill() });
    let track = if on { track.justify_end() } else { track.justify_start() };
    row()
        .center_y()
        .gap(space::S2)
        .child(track.cursor(rune::Cursor::Pointer).on_press(move |s: &mut App| s.set_voice_auto_fix(!on)).child(knob))
        .child(
            text(tr!("Fix bursts after render", "Render sonrası otomatik düzelt"))
                .key("voice-auto-fix-label")
                .font(type_::LABEL)
                .color(t.text_secondary),
        )
}

/// The "Save my picks for training" switch. On by default and saved with the settings.
fn picks_switch(on: bool) -> El {
    let t = crate::style::theme();
    let knob = el().w(18.0).h(18.0).radius(9.0).fill(t.text);
    let track = el()
        .key("voice-save-picks")
        .role("switch")
        .checked(on)
        .label(tr!("Save my picks for training", "Seçimlerimi eğitim için kaydet"))
        .focusable(true)
        .w(44.0)
        .h(24.0)
        .padding(3.0)
        .radius(12.0)
        .fill(if on { crate::style::palette().accent } else { t.control_track })
        .hover(if on { crate::style::palette().accent.mix(rune::Color::WHITE, 0.14) } else { crate::style::hover_fill() });
    let track = if on { track.justify_end() } else { track.justify_start() };
    row()
        .center_y()
        .gap(space::S2)
        .child(track.cursor(rune::Cursor::Pointer).on_press(move |s: &mut App| s.set_burst_save_picks(!on)).child(knob))
        .child(
            text(tr!("Save my picks for training", "Seçimlerimi eğitim için kaydet"))
                .key("voice-save-picks-label")
                .font(type_::LABEL)
                .color(t.text_secondary),
        )
}

fn status_text(state: &VoiceState) -> String {
    match state {
        VoiceState::Idle => {
            tr!("Pick a preset, paste a script and press Generate.", "Bir hazır ayar seçin, metni yapıştırın ve Üret'e basın.").into()
        }
        VoiceState::Starting(_) => tr!(
            "Starting the voice engine… This takes about a minute the first time.",
            "Ses motoru başlıyor… İlk seferde yaklaşık bir dakika sürer."
        )
        .into(),
        VoiceState::Rendering { progress, .. } => progress.clone(),
        VoiceState::Autofixing { progress } => progress.clone(),
        VoiceState::Ready | VoiceState::PickingBurst => tr!("Done.", "Bitti.").into(),
        VoiceState::Failed(e) => crate::core_text::message(e),
    }
}

fn status_color(state: &VoiceState) -> Color {
    match state {
        VoiceState::Failed(_) => red(),
        VoiceState::Ready | VoiceState::PickingBurst => green(),
        _ => crate::style::theme().text,
    }
}

/// The player bar at the bottom of the tab: back 5 s, play/pause/resume, stop,
/// forward 5 s and the time read-out.
fn play_bar(s: &App) -> El {
    let t = crate::style::theme();
    let duration = s.voice.timeline.as_ref().map_or(0.0, |l| l.duration);
    let ready = s.voice.can_play();
    row()
        .w_full()
        .center_y()
        .gap(space::S2)
        .padding(space::S2)
        .child(transport_button("voice-player-back", tr!("Back 5 seconds", "5 saniye geri"), &ICON_BACK, t.text, ready, |s, _| {
            let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
            voice.nudge(-5.0, transcribe.player_mut());
        }))
        .child(play_button(s, ready))
        .child(transport_button("voice-player-stop", tr!("Stop", "Durdur"), &ICON_STOP, t.text, ready, |s, _| {
            let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
            voice.stop(transcribe.player_mut());
        }))
        .child(transport_button(
            "voice-player-forward",
            tr!("Forward 5 seconds", "5 saniye ileri"),
            &ICON_FORWARD,
            t.text,
            ready,
            |s, _| {
                let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
                voice.nudge(5.0, transcribe.player_mut());
            },
        ))
        .child(el().grow(1.0))
        .child(
            text(format!("{} / {}", clock(s.voice.view.playhead), clock(duration)))
                .key("voice-time")
                .font(type_::MONO_CAPTION)
                .color(t.text),
        )
        .child(mute_button(s))
        .child(volume_slider(s))
}

/// The speaker at the right end: a press mutes, and a second press brings the last volume back.
fn mute_button(s: &App) -> El {
    let t = crate::style::theme();
    let muted = s.volume() == 0;
    let label = if muted { tr!("Unmute", "Sesi aç") } else { tr!("Mute", "Sesi kapat") };
    el().key("voice-volume-mute")
        .role("button")
        .label(label)
        .help(label)
        .focusable(true)
        .cursor(rune::Cursor::Pointer)
        .size(28.0, 28.0)
        .center()
        .radius(999.0)
        .hover(crate::style::hover_fill())
        .on_press(|s: &mut App| s.toggle_mute())
        .child(rune::icon(if muted { &ICON_VOLUME_OFF } else { &ICON_VOLUME_ON }, 16.0).color(t.text))
}

/// The volume slider: 0 to 100 percent, drawn as a track, its filled part and a knob.
fn volume_slider(s: &App) -> El {
    const W: f32 = 110.0;
    const H: f32 = 24.0;
    const KNOB: f32 = 12.0;
    let t = crate::style::theme();
    let value = s.volume();
    let frac = f32::from(value) / 100.0;
    let filled = (frac * W).max(2.0);
    let knob = (frac * (W - KNOB)).clamp(0.0, W - KNOB);
    el().key("voice-volume")
        .role("slider")
        .label(tr!("Volume", "Ses düzeyi"))
        .a11y_value(format!("{value}%"))
        .range_value(f64::from(value), 0.0, 100.0)
        .range_step(1.0)
        .size(W, H)
        .cursor(rune::Cursor::Pointer)
        .on_drag(|s: &mut App, d: &mut Drag, _tx: &mut Tx| {
            if d.cancelled() {
                return;
            }
            let percent = ((d.x / d.w.max(1.0)).clamp(0.0, 1.0) * 100.0).round() as u8;
            s.set_volume(percent);
            if d.phase == Phase::Up {
                s.save_volume();
            }
        })
        .on_step(|s: &mut App, delta: i32, _tx: &mut Tx| {
            let next = (i32::from(s.volume()) + delta * 5).clamp(0, 100) as u8;
            s.set_volume(next);
            s.save_volume();
        })
        .on_step_limit(|s: &mut App, max: bool, _tx: &mut Tx| {
            s.set_volume(if max { 100 } else { 0 });
            s.save_volume();
        })
        .child(el().absolute(0.0, 10.0).w(W).h(4.0).radius(2.0).fill(t.control_track))
        .child(el().absolute(0.0, 10.0).w(filled).h(4.0).radius(2.0).fill(crate::style::palette().teal))
        .child(el().absolute(knob, (H - KNOB) * 0.5).w(KNOB).h(KNOB).radius(KNOB * 0.5).fill(t.text))
}

/// The one teal button of the bar: Play, Pause or Resume, with its icon first.
fn play_button(s: &App, ready: bool) -> El {
    let p = crate::style::palette();
    let (label, icon) = match s.voice.transport() {
        crate::voice::state::VoiceTransport::Playing => (tr!("Pause", "Duraklat"), &ICON_PAUSE),
        crate::voice::state::VoiceTransport::Paused => (tr!("Resume", "Devam et"), &ICON_PLAY),
        crate::voice::state::VoiceTransport::Stopped => (tr!("Play", "Çal"), &ICON_PLAY),
    };
    let b = el()
        .key("voice-play")
        .role("button")
        .label(label)
        .focusable(ready)
        .disabled(!ready)
        .cursor(if ready { rune::Cursor::Pointer } else { rune::Cursor::Default })
        .center_y()
        .gap(6.0)
        .px(space::S3)
        .py(space::S2)
        .radius(999.0)
        .fill(p.teal)
        .opacity(if ready { 1.0 } else { 0.45 });
    let b = if ready {
        b.hover(p.teal.mix(rune::Color::WHITE, 0.18)).on_press_tx(|s: &mut App, _| {
            let (transcribe, voice) = (&mut s.transcribe, &mut s.voice);
            voice.toggle_play(transcribe.player_mut());
        })
    } else {
        b
    };
    b.child(rune::icon(icon, 13.0).color(p.teal_text)).child(text(label).font(type_::LABEL).color(p.teal_text))
}

/// A gray icon button of the bar. `label` is its tooltip and its name for a screen reader.
fn transport_button(
    key: &str,
    label: &str,
    icon: &'static rune::Icon,
    ink: Color,
    enabled: bool,
    on: impl Fn(&mut App, &mut Tx) + 'static,
) -> El {
    let b = el()
        .key(key)
        .role("button")
        .label(label)
        .help(label)
        .focusable(enabled)
        .disabled(!enabled)
        .cursor(if enabled { rune::Cursor::Pointer } else { rune::Cursor::Default })
        .size(30.0, 28.0)
        .center()
        .radius(999.0)
        .fill(crate::style::white_fill(0.08))
        .border(1.0, crate::style::palette().glass_border)
        .opacity(if enabled { 1.0 } else { 0.45 });
    let b = if enabled { b.hover(crate::style::normal_hover()).on_press_tx(on) } else { b };
    b.child(rune::icon(icon, 15.0).color(ink))
}

// The bar's icons. The app ships no icon set, so these are small inline vectors in the
// same 16-point grid rune draws its own icons on.
static ICON_PLAY: rune::Icon =
    rune::Icon { name: "voice-player-play", view: 16.0, body: r#"<path d="M5 2.9L13 8L5 13.1Z" fill="currentColor"/>"# };
static ICON_PAUSE: rune::Icon = rune::Icon {
    name: "voice-player-pause",
    view: 16.0,
    body: r#"<rect x="4" y="2.75" width="3" height="10.5" rx="0.8" fill="currentColor"/><rect x="9" y="2.75" width="3" height="10.5" rx="0.8" fill="currentColor"/>"#,
};
static ICON_STOP: rune::Icon = rune::Icon {
    name: "voice-player-stop",
    view: 16.0,
    body: r#"<rect x="3.5" y="3.5" width="9" height="9" rx="1.5" fill="currentColor"/>"#,
};
static ICON_BACK: rune::Icon = rune::Icon {
    name: "voice-player-back",
    view: 16.0,
    body: r#"<path d="M7.5 3L2.5 8L7.5 13Z" fill="currentColor"/><path d="M13.5 3L8.5 8L13.5 13Z" fill="currentColor"/>"#,
};
static ICON_FORWARD: rune::Icon = rune::Icon {
    name: "voice-player-forward",
    view: 16.0,
    body: r#"<path d="M8.5 3L13.5 8L8.5 13Z" fill="currentColor"/><path d="M2.5 3L7.5 8L2.5 13Z" fill="currentColor"/>"#,
};
static ICON_VOLUME_ON: rune::Icon = rune::Icon {
    name: "voice-volume-on",
    view: 16.0,
    body: r#"<path d="M2.5 6H5L8.5 3.2V12.8L5 10H2.5Z" fill="currentColor"/><path d="M10.6 6.1C11.5 6.8 11.9 7.4 11.9 8C11.9 8.6 11.5 9.2 10.6 9.9" stroke="currentColor" stroke-width="1.3" fill="none" stroke-linecap="round"/><path d="M12.4 4.2C13.7 5.3 14.3 6.6 14.3 8C14.3 9.4 13.7 10.7 12.4 11.8" stroke="currentColor" stroke-width="1.3" fill="none" stroke-linecap="round"/>"#,
};
static ICON_VOLUME_OFF: rune::Icon = rune::Icon {
    name: "voice-volume-off",
    view: 16.0,
    body: r#"<path d="M2.5 6H5L8.5 3.2V12.8L5 10H2.5Z" fill="currentColor"/><path d="M10.8 6.2L14.2 9.8M14.2 6.2L10.8 9.8" stroke="currentColor" stroke-width="1.3" fill="none" stroke-linecap="round"/>"#,
};

/// `m:ss.d`
fn clock(t: f64) -> String {
    let tenths = (t.max(0.0) * 10.0).round() as u64;
    format!("{}:{:02}.{}", tenths / 600, tenths / 10 % 60, tenths % 10)
}
