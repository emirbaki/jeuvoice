//! The engine's pitch shift: a phase vocoder time stretch, a Fourier resample and a length fix.
//!
//! Source: librosa 1.0.0. `librosa.effects.pitch_shift` (`effects.py`, lines 464 to 551) calls
//! `time_stretch(rate = 2 ** (-n_steps / 12))`, then `resample(orig_sr = sr / rate,
//! target_sr = sr)` and `fix_length(size = len(input))`. The engine runs it per part, after the
//! post-process and before the part file (`jobs.py`, line 180).
//!
//! The resampler is pinned to `res_type="scipy"`, which is `scipy.signal.resample`, the Fourier
//! method. The plan section P4 records why the engine's default `soxr_hq` is not ported and why
//! `polyphase` cannot run at 24 kHz with a fractional shift.
//!
//! 0 semitones returns the input untouched, as the engine's `shift_pitch` does.

use std::f64::consts::PI;

use realfft::RealFftPlanner;
use realfft::num_complex::Complex;

/// The STFT size of `librosa.stft` with the default arguments.
pub const N_FFT: usize = 2048;
/// The STFT hop of `librosa.stft` with the default arguments.
pub const HOP: usize = 512;

/// Shift the pitch of a wave by `semitones`, with the same length out.
///
/// `rate` is the sample rate of `wave`. 0 semitones returns a copy of the input, bit for bit.
pub fn shift(wave: &[f32], rate: u32, semitones: f32) -> Vec<f32> {
    if semitones == 0.0 || wave.is_empty() {
        return wave.to_vec();
    }
    debug_assert!(rate > 0, "the sample rate must be positive");
    let speed = 2f64.powf(-(semitones as f64) / 12.0);
    let stretched = time_stretch(wave, speed);
    // librosa: n_samples = ceil(len(stretched) * target / orig), and target / orig is `speed`.
    let n_samples = (stretched.len() as f64 * speed).ceil() as usize;
    let resampled = resample(&stretched, n_samples);
    fix_length(&resampled, wave.len())
}

/// Pad with zeros or truncate to `size`, as `librosa.util.fix_length` does.
fn fix_length(wave: &[f32], size: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(&wave[..wave.len().min(size)]);
    out.resize(size, 0.0);
    out
}

/// A periodic Hann window of `N_FFT` samples: `0.5 - 0.5 cos(2 pi i / N_FFT)`.
fn hann() -> Vec<f64> {
    (0..N_FFT).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / N_FFT as f64).cos()).collect()
}

/// `librosa.stft(y)`: centered frames of `N_FFT`, a periodic Hann window and a real FFT.
///
/// The result is frame-major: frame `f`, bin `b` sits at `f * (N_FFT / 2 + 1) + b`.
fn stft(wave: &[f32]) -> Vec<Complex<f64>> {
    let n_bins = N_FFT / 2 + 1;
    let pad = N_FFT / 2;
    let n_frames = 1 + wave.len() / HOP;
    let window = hann();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(N_FFT);
    let mut input = r2c.make_input_vec();
    let mut output = r2c.make_output_vec();
    let mut scratch = r2c.make_scratch_vec();
    let mut frames = Vec::with_capacity(n_frames * n_bins);
    for frame in 0..n_frames {
        for (i, w) in window.iter().enumerate() {
            // The frame starts at `frame * HOP - N_FFT / 2` in the unpadded wave.
            let at = (frame * HOP) as isize + i as isize - pad as isize;
            let sample = if at >= 0 && (at as usize) < wave.len() { wave[at as usize] as f64 } else { 0.0 };
            input[i] = sample * w;
        }
        r2c.process_with_scratch(&mut input, &mut output, &mut scratch).expect("the STFT buffers have the planned lengths");
        frames.extend_from_slice(&output);
    }
    frames
}

/// `librosa.phase_vocoder(D, rate)` at a constant rate: no unwrap, no hop correction.
fn phase_vocoder(spec: &[Complex<f64>], speed: f64) -> (Vec<Complex<f64>>, usize) {
    let n_bins = N_FFT / 2 + 1;
    let n_in = spec.len() / n_bins;
    // `np.arange(0.0, n_frames, rate)`: start plus a multiple of the step, stop excluded.
    let mut t_out = Vec::new();
    let mut i = 0usize;
    loop {
        let t = i as f64 * speed;
        if t >= n_in as f64 {
            break;
        }
        t_out.push(t);
        i += 1;
    }
    let n_out = t_out.len();
    let mut out = vec![Complex::new(0.0, 0.0); n_bins * n_out];
    let mut diff = vec![0.0f64; n_out];
    let mut phase = vec![0.0f64; n_out];
    for bin in 0..n_bins {
        let ph: Vec<f64> = (0..n_in).map(|f| spec[f * n_bins + bin].arg()).collect();
        let mag: Vec<f64> = (0..n_in).map(|f| spec[f * n_bins + bin].norm()).collect();
        for (j, t) in t_out.iter().enumerate() {
            let i0 = *t as usize;
            let i1 = (i0 + 1).min(n_in - 1);
            diff[j] = ph[i1] - ph[i0];
        }
        phase[0] = ph[0];
        phase[1..].copy_from_slice(&diff[..n_out - 1]);
        for j in 1..n_out {
            phase[j] += phase[j - 1];
        }
        for (j, t) in t_out.iter().enumerate() {
            let i0 = *t as usize;
            let i1 = (i0 + 1).min(n_in - 1);
            let frac = *t - i0 as f64;
            // scipy's interp1d extrapolates past the last frame: it keeps the last slope, and
            // the phase keeps the clamped `i1` of librosa.
            let m = if i0 + 1 < n_in {
                (1.0 - frac) * mag[i0] + frac * mag[i1]
            } else if n_in >= 2 {
                mag[i0] + frac * (mag[i0] - mag[i0 - 1])
            } else {
                mag[i0]
            };
            out[j * n_bins + bin] = Complex::from_polar(m, phase[j]);
        }
    }
    (out, n_out)
}

/// One inverse frame of the ISTFT: the spectrum in, the windowed samples out. The caller
/// multiplies by the window. The inverse FFT is unnormalized, so the caller divides by `N_FFT`.
fn inverse_frame(
    c2r: &std::sync::Arc<dyn realfft::ComplexToReal<f64>>,
    spec: &[Complex<f64>],
    frame: usize,
    input: &mut [Complex<f64>],
    output: &mut [f64],
    scratch: &mut [Complex<f64>],
) {
    let n_bins = N_FFT / 2 + 1;
    input.copy_from_slice(&spec[frame * n_bins..(frame + 1) * n_bins]);
    // A real inverse FFT ignores the imaginary part of the DC and the Nyquist bins.
    input[0].im = 0.0;
    input[n_bins - 1].im = 0.0;
    c2r.process_with_scratch(input, output, scratch).expect("the ISTFT buffers have the planned lengths");
}

/// `librosa.istft(D, length)`: inverse FFT, window, overlap-add and the window sum square.
fn istft(spec: &[Complex<f64>], n_frames_in: usize, length: usize) -> Vec<f32> {
    let pad = N_FFT / 2;
    let window = hann();
    // `istft` cuts the frames to the padded length when `length` is given.
    let padded = length + 2 * pad;
    let n_frames = n_frames_in.min(padded.div_ceil(HOP));

    let mut planner = RealFftPlanner::<f64>::new();
    let c2r = planner.plan_fft_inverse(N_FFT);
    let mut input = c2r.make_input_vec();
    let mut output = c2r.make_output_vec();
    let mut scratch = c2r.make_scratch_vec();

    let mut y = vec![0.0f64; length];
    // `start_frame = ceil((N_FFT / 2) / HOP)`: the first frame that does not touch the left pad.
    let start_frame = pad.div_ceil(HOP);
    let head_len = N_FFT + HOP * (start_frame - 1);
    let mut head = vec![0.0f64; head_len];
    for frame in 0..start_frame.min(n_frames) {
        inverse_frame(&c2r, spec, frame, &mut input, &mut output, &mut scratch);
        for (i, w) in window.iter().enumerate() {
            head[frame * HOP + i] += w * output[i] / N_FFT as f64;
        }
    }
    let head_body = head_len - pad;
    if length < head_body {
        y.copy_from_slice(&head[pad..pad + length]);
    } else {
        y[..head_body].copy_from_slice(&head[pad..]);
    }
    for frame in start_frame..n_frames {
        inverse_frame(&c2r, spec, frame, &mut input, &mut output, &mut scratch);
        let at = (frame - start_frame) * HOP;
        if at < length {
            let take = N_FFT.min(length - at);
            for (i, w) in window.iter().enumerate().take(take) {
                y[at + i] += w * output[i] / N_FFT as f64;
            }
        }
    }

    // `window_sumsquare`: the sum of the squared window at every sample.
    let mut sumsq = vec![0.0f64; N_FFT + HOP * n_frames.saturating_sub(1)];
    for frame in 0..n_frames {
        for (i, w) in window.iter().enumerate() {
            sumsq[frame * HOP + i] += w * w;
        }
    }
    for (j, value) in y.iter_mut().enumerate() {
        let s = 1024 + j;
        let sum = if s < sumsq.len() { sumsq[s] } else { 0.0 };
        if sum > 1e-30 {
            *value /= sum;
        }
    }
    y.into_iter().map(|v| v as f32).collect()
}

/// `librosa.time_stretch(y, rate)`: the STFT, the phase vocoder and the ISTFT.
fn time_stretch(wave: &[f32], speed: f64) -> Vec<f32> {
    let spec = stft(wave);
    let (stretched, n_frames) = phase_vocoder(&spec, speed);
    // `len_stretch = round(y.shape[-1] / rate)` with Python's round-half-to-even.
    let length = ((wave.len() as f64) / speed).round_ties_even() as usize;
    istft(&stretched, n_frames, length)
}

/// `scipy.signal.resample(wave, num)`: the Fourier method, as `res_type="scipy"` runs it.
///
/// librosa then keeps `num = ceil(len(wave) * rate)` samples and fixes the length.
fn resample(wave: &[f32], num: usize) -> Vec<f32> {
    let n_x = wave.len();
    let mut planner = RealFftPlanner::<f64>::new();
    let r2c = planner.plan_fft_forward(n_x);
    let mut time = wave.iter().map(|v| *v as f64).collect::<Vec<f64>>();
    let mut spectrum = r2c.make_output_vec();
    r2c.process(&mut time, &mut spectrum).expect("the resample input has the planned length");

    let mut out_spec = vec![Complex::new(0.0, 0.0); num / 2 + 1];
    let m = num.min(n_x);
    let m2 = m / 2 + 1;
    out_spec[..m2].copy_from_slice(&spectrum[..m2]);
    // scipy unites or splits the unpaired Nyquist bin when the lengths differ.
    if m.is_multiple_of(2) && num != n_x {
        if num < n_x {
            out_spec[m / 2] *= 2.0;
        } else {
            out_spec[m / 2] *= 0.5;
        }
    }
    // The DC and the Nyquist bins carry no imaginary part for a real input.
    out_spec[0].im = 0.0;
    if num.is_multiple_of(2) {
        out_spec[num / 2].im = 0.0;
    }
    let scale = n_x as f64 / num as f64;
    for v in out_spec.iter_mut() {
        *v /= scale;
    }

    let c2r = planner.plan_fft_inverse(num);
    let mut bins = c2r.make_input_vec();
    debug_assert_eq!(bins.len(), out_spec.len());
    bins.copy_from_slice(&out_spec);
    let mut out = c2r.make_output_vec();
    let mut scratch = c2r.make_scratch_vec();
    c2r.process_with_scratch(&mut bins, &mut out, &mut scratch).expect("the resample output has the planned length");
    out.iter().map(|v| (v / num as f64) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_semitones_returns_a_copy() {
        let wave = vec![0.25f32, -0.5, 1.0, 0.0];
        let out = shift(&wave, 24_000, 0.0);
        assert_eq!(out, wave);
    }

    #[test]
    fn an_empty_wave_stays_empty() {
        assert!(shift(&[], 24_000, 3.0).is_empty());
    }

    #[test]
    fn a_short_tone_keeps_its_length() {
        let wave: Vec<f32> = (0..4_800).map(|i| (2.0 * PI * 440.0 * i as f64 / 24_000.0).sin() as f32).collect();
        for steps in [-3.0f32, 3.0] {
            let out = shift(&wave, 24_000, steps);
            assert_eq!(out.len(), wave.len(), "{steps} semitones");
        }
    }
}
