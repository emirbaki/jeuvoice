//! The engine's high-pass filter: `scipy.signal.butter(4, 70, "hp", fs=24000)` and
//! `sosfiltfilt`, so a zero-phase 4th order Butterworth at 70 Hz.
//!
//! The coefficients are the numbers scipy prints for that call. They are constants of the
//! data preparation, not a tuning: a different set changes the clip samples.

/// `butter(4, 70, "hp", fs=24000, output="sos")`, rows of `[b0, b1, b2, a0, a1, a2]`.
const SOS: [[f64; 6]; 2] = [
    [0.9763399835162095, -1.952679967032419, 0.9763399835162095, 1.0, -1.9663734097405916, 0.9667036500685832],
    [1.0, -2.0, 1.0, 1.0, -1.985738881602966, 0.9860723742429284],
];

/// `3 * (2 * len(sos) + 1 - min(#b2 == 0, #a2 == 0))`, the engine's pad length.
const PAD: usize = 15;

/// Filter `x` forward and backward with the 70 Hz high-pass. The length does not change.
pub fn highpass_70(x: &[f64]) -> Vec<f64> {
    if x.len() <= PAD {
        // scipy raises here. A clip this short has no speech, so leave it as it is.
        return x.to_vec();
    }
    let mut y = odd_ext(x, PAD);
    let mut zi = sos_zi();
    let x0 = y[0];
    for z in zi.iter_mut() {
        z[0] *= x0;
        z[1] *= x0;
    }
    sosfilt(&mut y, &zi);
    let y0 = *y.last().unwrap();
    let mut zi = sos_zi();
    for z in zi.iter_mut() {
        z[0] *= y0;
        z[1] *= y0;
    }
    y.reverse();
    sosfilt(&mut y, &zi);
    y.reverse();
    y[PAD..y.len() - PAD].to_vec()
}

/// `scipy.signal._arraytools.odd_ext`: extend the ends by reflecting about the end point.
fn odd_ext(x: &[f64], n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len() + 2 * n);
    for k in (1..=n).rev() {
        out.push(2.0 * x[0] - x[k]);
    }
    out.extend_from_slice(x);
    let last = x.len() - 1;
    for k in 1..=n {
        out.push(2.0 * x[last] - x[last - k]);
    }
    out
}

/// The steady state of a step, as `scipy.signal.sosfilt_zi` gives it per section.
fn sos_zi() -> [[f64; 2]; 2] {
    let mut zi = [[0.0f64; 2]; 2];
    let mut scale = 1.0f64;
    for (k, s) in SOS.iter().enumerate() {
        let (b0, b1, b2, _a0, a1, a2) = (s[0], s[1], s[2], s[3], s[4], s[5]);
        // The `lfilter_zi` solve for one second-order section.
        let det = 1.0 + a1 + a2;
        let q0 = b1 - a1 * b0;
        let q1 = b2 - a2 * b0;
        zi[k][0] = scale * (q0 + q1) / det;
        zi[k][1] = scale * ((1.0 + a1) * q1 - a2 * q0) / det;
        // H(1) of this section, the steady state value the next section sees.
        scale *= (b0 + b1 + b2) / (1.0 + a1 + a2);
    }
    zi
}

/// `scipy.signal.sosfilt` in the transposed direct form II, in place.
fn sosfilt(x: &mut [f64], zi: &[[f64; 2]; 2]) {
    let mut z = *zi;
    for v in x.iter_mut() {
        let mut s = *v;
        for (k, sec) in SOS.iter().enumerate() {
            let y = sec[0] * s + z[k][0];
            z[k][0] = sec[1] * s - sec[4] * y + z[k][1];
            z[k][1] = sec[2] * s - sec[5] * y;
            s = y;
        }
        *v = s;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_constant_goes_to_zero() {
        let x = vec![0.25f64; 4800];
        let y = highpass_70(&x);
        assert_eq!(y.len(), x.len());
        let peak = y.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(peak < 1e-4, "peak {peak}");
    }

    #[test]
    fn a_high_tone_passes_and_the_length_is_kept() {
        let x: Vec<f64> = (0..24_000).map(|i| 0.3 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 24_000.0).sin()).collect();
        let y = highpass_70(&x);
        assert_eq!(y.len(), x.len());
        // The filter passes 1 kHz. Measure the middle: the odd extension of this exact tone
        // makes a short spike at the last samples, as it does in the engine.
        let rms = (y[4800..19_200].iter().map(|v| v * v).sum::<f64>() / 14_400.0).sqrt();
        assert!((rms - 0.3 / std::f64::consts::SQRT_2).abs() < 0.02, "rms {rms}");
    }

    #[test]
    fn the_edge_extension_is_odd_about_the_first_sample() {
        // scipy: odd_ext([1..8], 3) = [-2, -1, 0, 1, ..., 8, 9, 10, 11].
        let x: Vec<f64> = (1..=8).map(|v| v as f64).collect();
        assert_eq!(odd_ext(&x, 3), vec![-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    }

    #[test]
    fn a_tiny_clip_passes_through() {
        let x = vec![0.1, -0.1, 0.2];
        assert_eq!(highpass_70(&x), x);
    }
}
