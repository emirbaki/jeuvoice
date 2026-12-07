//! The weight quantizer of the W8A8 path: the four linear matrices of every block become int8
//! codes with one f16 scale per output channel.
//!
//! A matrix of `n x k` takes `n·k` bytes of the card instead of `2·n·k`. The codes round to the
//! f16 scale the card stores, so `q · scale` is the weight the GEMM reads.

use half::f16;

/// The largest code a symmetric int8 quantizer writes.
pub const Q_MAX: i32 = 127;

/// Quantize the rows of a `[rows, cols]` matrix to int8 with one scale per row.
///
/// The rule is symmetric: `scale = max|w| / 127`, then `q = round(w / scale)` clamped to
/// `-127..=127`. The scale is the f16 the card stores; the rounding of the weights is the only
/// error the int8 path adds. A row of zeros gets the scale 1.0 and codes of zero, so the
/// dequantized row is zero as well.
pub fn quantize_rows(values: &[f32], rows: usize, cols: usize) -> (Vec<i8>, Vec<f16>) {
    assert_eq!(values.len(), rows * cols, "quantize_rows: the values do not fill {rows} rows of {cols}");
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &values[r * cols..(r + 1) * cols];
        let max = row.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let scale = if max > 0.0 { max / Q_MAX as f32 } else { 0.0 };
        let stored = f16::from_f32(if scale > 0.0 { scale } else { 1.0 });
        scales.push(stored);
        // The codes use the scale the card will hold, not the f32 one, so `q · scale` is the
        // weight the GEMM reads.
        let inverse = if scale > 0.0 { 1.0 / stored.to_f32() } else { 0.0 };
        for &v in row {
            let q = (v * inverse).round().clamp(-(Q_MAX as f32), Q_MAX as f32) as i32;
            codes.push(q as i8);
        }
    }
    (codes, scales)
}
