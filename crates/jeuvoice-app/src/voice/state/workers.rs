//! The voice workers: Generate, retakes and word fixes.

use super::*;
/// The Generate worker: load, render, join, whisper, save. Reports through `say`.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_generate(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: Preset,
    store: Arc<dyn TokenStore>,
    settings: Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    mut project: Project,
    projects_dir: PathBuf,
    language: String,
    use_gpu: bool,
    say: impl Fn(VoiceEvent) + Send + 'static,
) {
    let fail = |e: String| say(VoiceEvent::Failed(e));
    let builder = TakeBuilder::new(
        api,
        transcriber,
        preset,
        ref_audio,
        ref_prompt,
        language.clone(),
        use_gpu,
        projects_dir,
    );
    let progress = |m: &str| say(VoiceEvent::Progress(m.to_string()));
    let load_s = match builder.prepare(&settings, store.as_ref(), &progress) {
        Ok(s) => s,
        Err(e) => return fail(e),
    };
    let render = project.render.clone();
    let req = match builder.render_request(&project, None, render.base_seed, render.guidance) {
        Ok(req) => req,
        Err(e) => return fail(e),
    };
    let render_started = Instant::now();
    let result = match builder.render(&req, &|_| {}, &progress) {
        Ok(r) => r,
        Err(Stop::Cancelled) => {
            // The parts finished before the stop are on disk. Keep the project as it is.
            return say(VoiceEvent::Stopped);
        }
        Err(Stop::Failed(_)) => {
            return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
        }
    };
    let render_s = render_started.elapsed().as_secs_f64();
    say(VoiceEvent::Progress(crate::i18n::tr!("Joining the takes…", "Çekimler birleştiriliyor…").into()));
    let audio_dir = match builder.make_audio_dir(&project) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    let take_id = pipeline::next_take_id(&project);
    let mut sources = Vec::new();
    for para_no in 0..project.paragraphs.len() {
        let mut parts: Vec<_> = result.parts.iter().filter(|pt| pt.paragraph == para_no).collect();
        parts.sort_by_key(|pt| pt.index);
        if parts.is_empty() {
            continue;
        }
        // The parts and the pauses between them, as the engine joins them.
        let waves: Vec<Vec<f32>> = match parts.iter().map(|pt| pipeline::part_wave(pt)).collect::<Option<Vec<_>>>() {
            Some(w) => w,
            None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
        };
        let drafts: Vec<NewPart<'_>> = parts
            .iter()
            .zip(&waves)
            .map(|(pt, wave)| NewPart {
                index: pt.index,
                text: pt.text.clone(),
                language: pt.language.clone(),
                samples: wave,
                tokens: pt.tokens_file.clone().map(PathBuf::from),
            })
            .collect();
        let built = match builder.build(&audio_dir, para_no, take_id, &drafts, render.pause) {
            Ok(built) => built,
            Err(e) => return fail(e),
        };
        let take = Take {
            id: take_id,
            seed: render.base_seed,
            guidance: render.guidance,
            parts: pipeline::take_parts_of(&parts),
            file: built.file.clone(),
            words: Vec::new(),
        };
        sources.push(Source::Take { para: para_no, take, path: built.path });
    }
    let done = match builder.transcribe_all(sources, &progress) {
        Ok(done) => done,
        Err(e) => return fail(e),
    };
    TakeBuilder::activate(&mut project, done);
    if let Err(e) = builder.finish(&project) {
        return fail(e);
    }
    // Joined timeline audio and words for the reply.
    let dir = builder.projects_dir.join(&project.name);
    let load = |f: &str| audio::decode(&dir.join(TAKE_PREFIX).join(f)).unwrap_or(Audio { samples: vec![], rate: 24_000 });
    let (joined, starts) = timeline(&project, &load, render.para_pause);
    let words = timeline_words(&project, &starts);
    say(VoiceEvent::Done(Box::new(VoiceDone { load_s, render_s, project, audio: joined, words, language, starts })));
}

/// The retake worker: one render job per seed for each covering paragraph.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_retakes(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: Preset,
    store: Arc<dyn TokenStore>,
    settings: Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    project: Project,
    projects_dir: PathBuf,
    regions: Vec<(usize, (f64, f64))>,
    language: String,
    use_gpu: bool,
    count: usize,
    stretch: Option<String>,
    say: impl Fn(VoiceEvent) + Send + 'static,
) {
    let fail = |e: String| say(VoiceEvent::Failed(e));
    let builder = TakeBuilder::new(api, transcriber, preset, ref_audio, ref_prompt, language, use_gpu, projects_dir);
    let progress = |m: &str| say(VoiceEvent::Progress(m.to_string()));
    if let Err(e) = builder.prepare(&settings, store.as_ref(), &progress) {
        return fail(e);
    }
    let audio_dir = match builder.make_audio_dir(&project) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    let mut next_id = pipeline::next_take_id(&project);
    // Render every take first, then transcribe them all. Whisper and the voice model do not fit
    // on the card together, so a transcription after each take swapped the card twice per take.
    let mut rendered: Vec<Source> = Vec::new();
    for &(para_no, _) in &regions {
        let ov = project.render.overrides.get(&para_no).cloned().unwrap_or_default();
        for _ in 0..count {
            let take_id = next_id;
            next_id += 1;
            let base = ov.seed.unwrap_or_else(|| project.render.base_seed + 1000 * take_id as u64);
            let guidance = ov.guidance.unwrap_or(project.render.guidance);
            let req = match builder.render_request(&project, Some(vec![para_no]), base, guidance) {
                Ok(req) => req,
                Err(e) => return fail(e),
            };
            say(VoiceEvent::Progress(crate::i18n::trf!("Take {take_id}…", "Çekim {take_id}…")));
            let result = match builder.render(&req, &|_| {}, &progress) {
                Ok(r) => r,
                Err(Stop::Cancelled) => {
                    if !rendered.is_empty() {
                        match builder.transcribe_all(rendered, &progress) {
                            Ok(done) => say(VoiceEvent::TakesDone { takes: done, stretch: stretch.clone(), full: false }),
                            Err(e) => return fail(e),
                        }
                    }
                    return say(VoiceEvent::Stopped);
                }
                Err(Stop::Failed(_)) => {
                    return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
                }
            };
            let mut parts: Vec<_> = result.parts.iter().filter(|pt| pt.paragraph == para_no).collect();
            parts.sort_by_key(|pt| pt.index);
            if parts.is_empty() {
                return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
            }
            let waves: Vec<Vec<f32>> = match parts.iter().map(|pt| pipeline::part_wave(pt)).collect::<Option<Vec<_>>>() {
                Some(w) => w,
                None => return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into()),
            };
            let drafts: Vec<NewPart<'_>> = parts
                .iter()
                .zip(&waves)
                .map(|(pt, wave)| NewPart {
                    index: pt.index,
                    text: pt.text.clone(),
                    language: pt.language.clone(),
                    samples: wave,
                    tokens: pt.tokens_file.clone().map(PathBuf::from),
                })
                .collect();
            let built = match builder.build(&audio_dir, para_no, take_id, &drafts, project.render.pause) {
                Ok(built) => built,
                Err(e) => return fail(e),
            };
            rendered.push(Source::Take {
                para: para_no,
                take: Take {
                    id: take_id,
                    seed: base,
                    guidance,
                    parts: pipeline::take_parts_of(&parts),
                    file: built.file.clone(),
                    words: Vec::new(),
                },
                path: built.path,
            });
        }
    }
    let done = match builder.transcribe_all(rendered, &progress) {
        Ok(done) => done,
        Err(e) => return fail(e),
    };
    if let Err(e) = builder.finish(&project) {
        return fail(e);
    }
    say(VoiceEvent::TakesDone { takes: done, stretch, full: false });
}

/// The inpaint worker: one inpaint job per seed, one rebuilt take each, scored on `word`.
///
/// The engine renders the part that holds the word again from that part's own tokens. The take
/// is then rebuilt: the other parts come back as they were, the new part goes in its place, and
/// the parts join with the pauses of the render. An old take without part tokens falls back to
/// the whole WAV (`plan.parts` is `None`).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_inpaint_takes(
    api: Arc<dyn EngineApi>,
    transcriber: Arc<dyn Transcriber>,
    preset: Preset,
    store: Arc<dyn TokenStore>,
    settings: Settings,
    ref_audio: Option<String>,
    ref_prompt: Option<String>,
    project: Project,
    projects_dir: PathBuf,
    plan: InpaintPlan,
    language: String,
    use_gpu: bool,
    count: usize,
    word: String,
    say: impl Fn(VoiceEvent) + Send + 'static,
) {
    let fail = |e: String| say(VoiceEvent::Failed(e));
    let builder = TakeBuilder::new(api, transcriber, preset, ref_audio, ref_prompt, language, use_gpu, projects_dir);
    let progress = |m: &str| say(VoiceEvent::Progress(m.to_string()));
    if let Err(e) = builder.prepare(&settings, store.as_ref(), &progress) {
        return fail(e);
    }
    let audio_dir = match builder.make_audio_dir(&project) {
        Ok(dir) => dir,
        Err(e) => return fail(e),
    };
    let ov = project.render.overrides.get(&plan.para).cloned().unwrap_or_default();
    let mut next_id = pipeline::next_take_id(&project);
    // Render every candidate first, then transcribe them all: Whisper and the voice model do not
    // fit on the card together, so a transcription after each candidate swapped the card twice.
    let mut rendered: Vec<Source> = Vec::new();
    // The take the word sits in, and its words: the rebuild keeps the parts the fix does not
    // touch, and the words after the new part move by the length change.
    let old_audio = match audio::decode(&plan.take) {
        Ok(a) => a,
        Err(e) => return fail(crate::core_text::audio_error(&e)),
    };
    let old_words = project
        .paragraphs
        .iter()
        .find(|p| p.index == plan.para)
        .map(|p| p.words.clone())
        .unwrap_or_default();
    for _ in 0..count {
        let take_id = next_id;
        next_id += 1;
        let base = ov.seed.unwrap_or_else(|| project.render.base_seed + 1000 * take_id as u64);
        let guidance = ov.guidance.unwrap_or(project.render.guidance);
        let req = match builder.render_request(&project, Some(vec![plan.para]), base, guidance) {
            Ok(req) => req,
            Err(e) => return fail(e),
        };
        let spec = InpaintSpec {
            take_wav: plan.take.clone(),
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
        say(VoiceEvent::Progress(crate::i18n::trf!("Take {take_id}…", "Çekim {take_id}…")));
        let result = match builder.inpaint(&req, &spec, &|_| {}) {
            Ok(r) => r,
            Err(Stop::Cancelled) => {
                if !rendered.is_empty() {
                    match builder.transcribe_all(rendered, &progress) {
                        Ok(done) => say(VoiceEvent::TakesDone { takes: done, stretch: Some(word.clone()), full: true }),
                        Err(e) => return fail(e),
                    }
                }
                return say(VoiceEvent::Stopped);
            }
            Err(Stop::Failed(_)) => {
                return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
            }
        };
        let Some(part) = result.parts.iter().find(|pt| pt.paragraph == plan.para) else {
            return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
        };
        let Some(new_part) = read_part(&part.file) else {
            return fail(crate::i18n::tr!("The render failed. Try again.", "Seslendirme başarısız oldu. Tekrar deneyin.").into());
        };

        // Rebuild the take: the other parts as they were, the new part in its place, the same
        // pauses as the render.
        let mut waves: Vec<Vec<f32>> = Vec::new();
        let mut drafts: Vec<(usize, String, String)> = Vec::new();
        let (at, part_start, part_end, delta) = match &plan.parts {
            Some((parts, at)) => {
                for span in &parts.parts {
                    let start = span.offset.min(old_audio.samples.len());
                    let end = (span.offset + span.samples).min(old_audio.samples.len());
                    waves.push(old_audio.samples[start..end].to_vec());
                }
                let old_samples = waves[*at].len();
                waves[*at] = new_part;
                for span in &parts.parts {
                    drafts.push((span.index, span.text.clone(), span.language.clone()));
                }
                let (start, end) = parts.span_seconds(*at).unwrap_or((0.0, 0.0));
                let delta = (waves[*at].len() as f64 - old_samples as f64) / 24_000.0;
                (*at, start, end, delta)
            }
            None => {
                let old_samples = old_audio.samples.len();
                waves.push(new_part);
                drafts.push((plan.part_index, plan.text.clone(), plan.language.clone()));
                let delta = (waves[0].len() as f64 - old_samples as f64) / 24_000.0;
                (0, 0.0, old_samples as f64 / 24_000.0, delta)
            }
        };
        // Keep the parts of the new take too: a second word fix of it needs no encode.
        let new_tokens = part.tokens_file.clone().map(PathBuf::from);
        let keep: Vec<NewPart<'_>> = drafts
            .iter()
            .enumerate()
            .map(|(i, (index, text, lang))| NewPart {
                index: *index,
                text: text.clone(),
                language: lang.clone(),
                samples: &waves[i],
                tokens: if i == at {
                    new_tokens.clone()
                } else {
                    plan.parts
                        .as_ref()
                        .and_then(|(parts, _)| parts.parts.get(i))
                        .and_then(|span| take_parts::tokens_path(&plan.take, span))
                },
            })
            .collect();
        let built = match builder.build(&audio_dir, plan.para, take_id, &keep, plan.pause) {
            Ok(built) => built,
            Err(e) => return fail(e),
        };
        rendered.push(Source::Part {
            para: plan.para,
            take: Take {
                id: take_id,
                seed: base,
                guidance,
                parts: pipeline::saved_parts_of(&built.path, &built.manifest),
                file: built.file,
                words: Vec::new(),
            },
            wave: waves[at].clone(),
            start: part_start,
            end: part_end,
            delta,
            old_words: old_words.clone(),
        });
    }
    let done = match builder.transcribe_all(rendered, &progress) {
        Ok(done) => done,
        Err(e) => return fail(e),
    };
    if let Err(e) = builder.finish(&project) {
        return fail(e);
    }
    say(VoiceEvent::TakesDone { takes: done, stretch: Some(word), full: true });
}
