//! The band report of a clip: the median 99 % spectral roll-off, in kHz.
//!
//! The engine's `band_khz`: frames of 2048 samples with a 1024 hop, a Hann window, the
//! frequency under which 99 % of the frame's magnitude sits, then the median over the frames.
//! The value is a report for the user. It never throws a clip out.

/// FFT size.
const N_FFT: usize = 2048;
/// Hop between frames.
const HOP: usize = 1024;

/// The median 99 % roll-off of `y` at `rate`, in kHz. A clip under one frame gives 0.0.
pub fn band_khz(y: &[f32], rate: u32) -> f32 {
    if y.len() < N_FFT || rate == 0 {
        return 0.0;
    }
    let window = hann(N_FFT);
    let mut rolls = Vec::new();
    let mut start = 0;
    while start + N_FFT <= y.len() {
        let mut re: Vec<f64> = (0..N_FFT).map(|i| window[i] * y[start + i] as f64).collect();
        let mut im = vec![0.0f64; N_FFT];
        fft(&mut re, &mut im);
        let total: f64 = (0..N_FFT / 2 + 1).map(|k| re[k].hypot(im[k])).sum();
        if total > 0.0 {
            // `searchsorted(cumsum(mag), 0.99 * total)`: the first bin at or over the target.
            let target = 0.99 * total;
            let mut acc = 0.0;
            let mut idx = 0;
            for k in 0..N_FFT / 2 + 1 {
                acc += re[k].hypot(im[k]);
                if acc >= target {
                    idx = k;
                    break;
                }
            }
            rolls.push(idx as f64 * rate as f64 / N_FFT as f64 / 1000.0);
        }
        start += HOP;
    }
    if rolls.is_empty() {
        return 0.0;
    }
    median(&mut rolls) as f32
}

/// `np.hanning(n)`: `0.5 - 0.5 cos(2 pi i / (n - 1))`.
fn hann(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// An in-place complex FFT (radix 2, decimation in time). `re` and `im` hold one array each.
pub(crate) fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert!(n.is_power_of_two(), "the FFT size is a power of two");
    debug_assert_eq!(n, im.len());

    // Bit reversal, so the butterflies read their partners in order.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2;
    while len <= n {
        let angle = -2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (angle.cos(), angle.sin());
        let mut i = 0;
        while i < n {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let (ur, ui) = (re[i + k], im[i + k]);
                let (br, bi) = (re[i + k + len / 2], im[i + k + len / 2]);
                let vr = br * cr - bi * ci;
                let vi = br * ci + bi * cr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let next = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = next;
            }
            i += len;
        }
        len <<= 1;
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fft_of_a_cosine_has_two_bins() {
        let n = 2048;
        let mut re: Vec<f64> = (0..n).map(|i| (2.0 * std::f64::consts::PI * 64.0 * i as f64 / n as f64).cos()).collect();
        let mut im = vec![0.0; n];
        fft(&mut re, &mut im);
        let mag: Vec<f64> = (0..n).map(|i| re[i].hypot(im[i])).collect();
        assert!((mag[64] - n as f64 / 2.0).abs() < 1e-6, "bin 64 {}", mag[64]);
        assert!((mag[n - 64] - n as f64 / 2.0).abs() < 1e-6, "bin -64 {}", mag[n - 64]);
        let rest = mag.iter().enumerate().filter(|(i, _)| *i != 64 && *i != n - 64).fold(0.0f64, |m, (_, v)| m.max(*v));
        assert!(rest < 1e-6, "every other bin is empty, {rest}");
    }

    #[test]
    fn a_short_clip_has_no_band() {
        assert_eq!(band_khz(&vec![0.1; 2047], 24_000), 0.0);
    }

    #[test]
    fn a_tone_reports_its_frequency() {
        let y: Vec<f32> = (0..24_000).map(|i| 0.3 * (2.0 * std::f32::consts::PI * 3000.0 * i as f32 / 24_000.0).sin()).collect();
        let khz = band_khz(&y, 24_000);
        assert!((khz - 3.0).abs() < 0.3, "{khz}");
    }

    #[test]
    fn silence_reports_no_band() {
        assert_eq!(band_khz(&vec![0.0; 24_000], 24_000), 0.0);
    }
}
