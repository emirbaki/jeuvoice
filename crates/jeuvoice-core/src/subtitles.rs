//! SRT, VTT and TXT export. All three share the same cue rules.
//!
//! The video export speaks the script's spelling where it matches a heard word. The
//! plain transcript export keeps what Whisper heard.
use crate::script_diff::{DiffOp, script_diff};
use crate::transcript::Transcript;

/// The most characters a subtitle line holds.
pub const MAX_LINE_CHARS: usize = 42;
/// The most lines one cue holds.
pub const MAX_LINES: usize = 2;
/// The most seconds one cue holds.
pub const MAX_CUE_SECS: f64 = 6.0;
/// A silence at least this long ends a cue.
pub const PAUSE_SECS: f64 = 0.6;
/// A cue shorter than this grows into the next silence, except the last cue.
pub const MIN_CUE_SECS: f64 = 0.8;

struct Cue {
    start: f64,
    end: f64,
    lines: Vec<String>,
}

fn ends_sentence(text: &str) -> bool {
    text.ends_with(['.', '?', '!'])
}

/// The displayed text of each heard word: the script's word when the diff says the
/// two are the same (the script keeps capitals and the closing mark), else the heard
/// text. A changed or added word stays as Whisper heard it.
pub fn script_texts(script: &str, t: &Transcript) -> Vec<String> {
    let mut texts: Vec<String> = t.words.iter().map(|w| w.text.clone()).collect();
    if script.trim().is_empty() {
        return texts;
    }
    let script_words: Vec<&str> = script.split_whitespace().collect();
    for op in script_diff(script, t) {
        if let DiffOp::Same { script, heard } = op
            && let (Some(word), Some(slot)) = (script_words.get(script), texts.get_mut(heard))
        {
            *slot = (*word).to_string();
        }
    }
    texts
}

fn build_cues(t: &Transcript, texts: &[String]) -> Vec<Cue> {
    let mut cues: Vec<Cue> = Vec::new();
    let mut cur: Option<Cue> = None;
    let mut prev_text = "";
    let mut prev_end = 0.0;

    for (i, w) in t.words.iter().enumerate() {
        let text = texts.get(i).map_or(w.text.as_str(), String::as_str);
        let mut close = false;
        if let Some(c) = &cur {
            close = ends_sentence(prev_text) || w.start - prev_end >= PAUSE_SECS || w.end - c.start > MAX_CUE_SECS;
        }
        if close {
            cues.extend(cur.take());
        }
        if let Some(c) = &mut cur {
            let last = c.lines.last_mut().expect("cue has a line");
            if last.chars().count() + 1 + text.chars().count() <= MAX_LINE_CHARS {
                last.push(' ');
                last.push_str(text);
            } else if c.lines.len() < MAX_LINES {
                c.lines.push(text.to_string());
            } else {
                cues.extend(cur.take());
            }
        }
        match &mut cur {
            Some(c) => c.end = w.end,
            None => {
                cur = Some(Cue { start: w.start, end: w.end, lines: vec![text.to_string()] });
            }
        }
        prev_text = text;
        prev_end = w.end;
    }
    cues.extend(cur);
    // A cue needs time to read. The last cue may end with the text, so it stays short.
    for i in 0..cues.len().saturating_sub(1) {
        let wanted = cues[i].start + MIN_CUE_SECS;
        if cues[i].end < wanted {
            cues[i].end = wanted.min(cues[i + 1].start).max(cues[i].end);
        }
    }
    cues
}

fn timestamp(secs: f64, sep: char) -> String {
    let ms = (secs.max(0.0) * 1000.0).round() as u64;
    format!("{:02}:{:02}:{:02}{}{:03}", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60, sep, ms % 1000)
}

fn srt_from(cues: &[Cue]) -> String {
    let mut out = String::new();
    for (i, c) in cues.iter().enumerate() {
        out.push_str(&format!("{}\n{} --> {}\n{}\n\n", i + 1, timestamp(c.start, ','), timestamp(c.end, ','), c.lines.join("\n")));
    }
    out
}

fn vtt_from(cues: &[Cue]) -> String {
    let mut out = String::from("WEBVTT\n\n");
    for c in cues {
        out.push_str(&format!("{} --> {}\n{}\n\n", timestamp(c.start, '.'), timestamp(c.end, '.'), c.lines.join("\n")));
    }
    out
}

pub fn to_srt(t: &Transcript) -> String {
    srt_from(&build_cues(t, &[]))
}

pub fn to_vtt(t: &Transcript) -> String {
    vtt_from(&build_cues(t, &[]))
}

/// SRT with the script's spelling where the words match.
pub fn to_srt_scripted(t: &Transcript, script: &str) -> String {
    srt_from(&build_cues(t, &script_texts(script, t)))
}

/// VTT with the script's spelling where the words match.
pub fn to_vtt_scripted(t: &Transcript, script: &str) -> String {
    vtt_from(&build_cues(t, &script_texts(script, t)))
}

/// One line per cue.
pub fn to_txt(t: &Transcript) -> String {
    build_cues(t, &[]).iter().map(|c| format!("{}\n", c.lines.join(" "))).collect()
}
