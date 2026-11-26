//! The voice engine's waveform preparation for the audio tokenizer.
//!
//! The engine scales a quiet clip to an RMS of 0.1, removes the silences that pydub finds, and
//! cuts the tail to a whole 960-sample hop. The RVQ ids depend on those exact samples, so this
//! module repeats the steps, including the 16-bit quantization pydub works in.

/// Hop of the DAC encoder at 24 kHz, 40 ms.
pub const HOP: usize = 960;

/// pydub measures against the top of a 16-bit sample.
const FULL_SCALE: f64 = 32768.0;
/// pydub treats anything under -50 dBFS as silence.
const SILENCE_DB: f64 = -50.0;

/// The RMS of a clip, the level the engine scales a quiet reference to 0.1.
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let sum: f64 = samples.iter().map(|&v| v as f64 * v as f64).sum();
    (sum / samples.len() as f64).sqrt() as f32
}

/// Prepare a mono clip for the encoder: RMS to 0.1, silence removal, whole hops.
///
/// `samples` is at `rate` (24000 for the tokenizer). The length of the result is a whole
/// multiple of [`HOP`]. An empty or silent clip gives an empty result, and the caller should
/// report that the clip has no sound.
pub fn prepare_wave(samples: &[f32], rate: u32) -> Vec<f32> {
    if samples.is_empty() || rate == 0 {
        return Vec::new();
    }
    // 1. A quiet clip is scaled up to an RMS of 0.1. A loud clip is left alone.
    let level = rms(samples);
    let scaled: Vec<f32> = if level > 0.0 && level < 0.1 {
        let k = 0.1 / level;
        samples.iter().map(|&v| v * k).collect()
    } else {
        samples.to_vec()
    };

    // 2. The engine hands the clip to pydub, so work on the same 16-bit samples.
    let x = to_i16(&scaled);
    let joined = remove_silence_i16(&x, rate, 200, 100, 200);
    if joined.is_empty() {
        return Vec::new();
    }
    let trimmed = joined;

    // 3. Back to float, and keep only whole hops.
    let mut out: Vec<f32> = trimmed.iter().map(|&v| v as f32 / FULL_SCALE as f32).collect();
    out.truncate(out.len() / HOP * HOP);
    out
}

fn to_i16(x: &[f32]) -> Vec<i16> {
    x.iter().map(|&v| (v * FULL_SCALE as f32).clamp(-32768.0, 32767.0) as i16).collect()
}

/// `pydub`'s `remove_silence`: cut the middle silences over `mid_ms` and the two edges, keeping
/// `lead_ms` and `trail_ms` of silence. On the 16-bit samples the engine hands to pydub.
fn remove_silence_i16(x: &[i16], rate: u32, mid_ms: i64, lead_ms: i64, trail_ms: i64) -> Vec<i16> {
    let pieces = split_on_silence(x, rate, mid_ms, mid_ms, 10);
    let joined: Vec<i16> = pieces.concat();
    if joined.is_empty() {
        return Vec::new();
    }
    trim_edges(&joined, rate, lead_ms, trail_ms)
}

/// `pydub`'s `remove_silence` on a 24 kHz float clip: cut the middle silences over `mid_ms` and
/// the two edges, keeping `lead_ms` and `trail_ms` of silence. The engine uses it on a rendered
/// part with 500, 100 and 100 ms.
pub fn remove_silence(samples: &[f32], rate: u32, mid_ms: i64, lead_ms: i64, trail_ms: i64) -> Vec<f32> {
    if samples.is_empty() || rate == 0 {
        return Vec::new();
    }
    let trimmed = remove_silence_i16(&to_i16(samples), rate, mid_ms, lead_ms, trail_ms);
    trimmed.iter().map(|&v| v as f32 / FULL_SCALE as f32).collect()
}

/// `round(1000 * frames / rate)`, the millisecond length pydub reports.
fn ms_of(frames: usize, rate: u32) -> i64 {
    (1000.0 * frames as f64 / rate as f64).round() as i64
}

/// `int(ms * rate / 1000)`, how pydub turns a millisecond position into a frame index.
fn frames_of(ms: i64, rate: u32) -> usize {
    (ms as f64 * rate as f64 / 1000.0) as usize
}

/// `audioop.rms` for 16-bit samples: the truncated integer RMS.
fn rms_i16(x: &[i16]) -> i64 {
    if x.is_empty() {
        return 0;
    }
    let sum: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum / x.len() as f64).sqrt() as i64
}

fn slice_ms(x: &[i16], start_ms: i64, end_ms: i64, rate: u32) -> &[i16] {
    let a = frames_of(start_ms.max(0), rate).min(x.len());
    let b = frames_of(end_ms.max(0), rate).min(x.len());
    if a >= b { &x[x.len()..] } else { &x[a..b] }
}

/// The part of `x` from `start_ms` to the end.
fn tail_ms(x: &[i16], start_ms: i64, rate: u32) -> &[i16] {
    let a = frames_of(start_ms.max(0), rate).min(x.len());
    &x[a..]
}

/// `pydub.silence.detect_silence`: silent ranges in milliseconds.
fn detect_silence(x: &[i16], rate: u32, min_ms: i64, seek: i64) -> Vec<(i64, i64)> {
    let seg_len = ms_of(x.len(), rate);
    if seg_len < min_ms {
        return Vec::new();
    }
    let thresh = 10f64.powf(SILENCE_DB / 20.0) * FULL_SCALE;
    let last = seg_len - min_ms;
    let mut starts = Vec::new();
    let mut i = 0;
    while i <= last {
        starts.push(i);
        i += seek;
    }
    if last % seek != 0 {
        starts.push(last);
    }
    let mut silent = Vec::new();
    for s in starts {
        let rms = rms_i16(slice_ms(x, s, s + min_ms, rate));
        if rms as f64 <= thresh {
            silent.push(s);
        }
    }
    if silent.is_empty() {
        return Vec::new();
    }

    let mut ranges = Vec::new();
    let mut prev = silent[0];
    let mut range_start = prev;
    for &s in &silent[1..] {
        let continuous = s == prev + seek;
        let has_gap = s > prev + min_ms;
        if !continuous && has_gap {
            ranges.push((range_start, prev + min_ms));
            range_start = s;
        }
        prev = s;
    }
    ranges.push((range_start, prev + min_ms));
    ranges
}

/// `pydub.silence.detect_nonsilent`: the ranges between the silent ones, in milliseconds.
fn detect_nonsilent(x: &[i16], rate: u32, min_ms: i64, seek: i64) -> Vec<(i64, i64)> {
    let len = ms_of(x.len(), rate);
    let silent = detect_silence(x, rate, min_ms, seek);
    if silent.is_empty() {
        return vec![(0, len)];
    }
    if silent[0].0 == 0 && silent[0].1 == len {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut prev_end = 0;
    let mut last_end = 0;
    for &(start, end) in &silent {
        out.push((prev_end, start));
        prev_end = end;
        last_end = end;
    }
    if last_end != len {
        out.push((prev_end, len));
    }
    if out.first() == Some(&(0, 0)) {
        out.remove(0);
    }
    out
}

/// `pydub.silence.split_on_silence`: cut the clip at the silences and join the rest, keeping
/// `keep_ms` of silence on each side of every piece.
fn split_on_silence(x: &[i16], rate: u32, min_ms: i64, keep_ms: i64, seek: i64) -> Vec<Vec<i16>> {
    let len = ms_of(x.len(), rate);
    let mut ranges: Vec<(i64, i64)> = detect_nonsilent(x, rate, min_ms, seek)
        .into_iter()
        .map(|(start, end)| (start - keep_ms, end + keep_ms))
        .collect();

    // Two neighbours that reach into each other meet in the middle.
    for i in 0..ranges.len().saturating_sub(1) {
        let last_end = ranges[i].1;
        let next_start = ranges[i + 1].0;
        if next_start < last_end {
            let mid = (last_end + next_start).div_euclid(2);
            ranges[i].1 = mid;
            ranges[i + 1].0 = mid;
        }
    }

    ranges
        .into_iter()
        .map(|(start, end)| {
            let start = start.min(len);
            let end = end.min(len);
            slice_ms(x, start, end, rate).to_vec()
        })
        .collect()
}

/// `pydub.silence.detect_leading_silence`: the length in milliseconds of the silence at the
/// start, scanned in 10 ms steps.
fn detect_leading_silence(x: &[i16], rate: u32) -> i64 {
    let len = ms_of(x.len(), rate);
    let mut trim = 0;
    while trim < len {
        let rms = rms_i16(slice_ms(x, trim, trim + 10, rate));
        let dbfs = if rms == 0 { f64::NEG_INFINITY } else { 20.0 * (rms as f64 / FULL_SCALE).log10() };
        if dbfs >= SILENCE_DB {
            break;
        }
        trim += 10;
    }
    trim.min(len)
}

/// `remove_silence_edges`: trim the two ends, keeping `lead_ms` and `trail_ms` of the silence.
fn trim_edges(x: &[i16], rate: u32, lead_ms: i64, trail_ms: i64) -> Vec<i16> {
    let keep = (detect_leading_silence(x, rate) - lead_ms).max(0);
    let head = tail_ms(x, keep, rate).to_vec();

    let mut rev: Vec<i16> = head.iter().rev().copied().collect();
    let keep = (detect_leading_silence(&rev, rate) - trail_ms).max(0);
    rev = tail_ms(&rev, keep, rate).to_vec();
    rev.reverse();
    rev
}
