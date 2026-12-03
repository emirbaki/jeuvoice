//! The join of the render parts: the parts and the pauses between them.
//!
//! A take is the parts of a paragraph with a pause between two, and the app rebuilds a take with
//! this rule when it renders one part again (handoff 2026-12-04, follow-up J1b). The rule is
//! pure, so it lives outside the GPU module and a test can check it with no model.

/// Join the parts with the pauses: `pause` inside a paragraph and `para_pause` between two.
pub fn join_parts(rendered: &[(usize, Vec<f32>)], pause: f32, para_pause: f32, rate: u32) -> Vec<f32> {
    let gap = |seconds: f32| ((seconds.max(0.0) * rate as f32) as usize).min(rate as usize * 5);
    let mut out = Vec::new();
    for (i, (paragraph, wave)) in rendered.iter().enumerate() {
        if i > 0 {
            let previous = rendered[i - 1].0;
            let seconds = if previous == *paragraph { pause } else { para_pause };
            out.extend(std::iter::repeat_n(0.0, gap(seconds)));
        }
        out.extend_from_slice(wave);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_parts_join_with_the_engine_pauses() {
        let rate = 24_000;
        let a = vec![0.5f32; rate as usize / 2]; // 0.5 s
        let b = vec![0.25f32; rate as usize / 4]; // 0.25 s
        let out = join_parts(&[(0, a.clone()), (0, b.clone())], 0.1, 0.3, rate);
        assert_eq!(out.len(), a.len() + b.len() + 2400, "0.1 s inside a paragraph");
        assert_eq!(out[a.len()], 0.0, "the gap is silent");

        let out = join_parts(&[(0, a.clone()), (1, b.clone())], 0.1, 0.3, rate);
        assert_eq!(out.len(), a.len() + b.len() + 7200, "0.3 s between paragraphs");

        let out = join_parts(&[(0, a.clone())], 0.1, 0.3, rate);
        assert_eq!(out.len(), a.len(), "one part has no gap");
    }

    #[test]
    fn a_negative_or_huge_pause_is_kept_sane() {
        let rate = 24_000;
        let wave = vec![0.1f32; 240];
        // A 60 s pause inside a paragraph is capped at 5 s, and a negative pause is silence.
        let out = join_parts(&[(0, wave.clone()), (0, wave.clone())], 60.0, -1.0, rate);
        assert_eq!(out.len(), 240 * 2 + rate as usize * 5, "the pause is capped at 5 s");
        let out = join_parts(&[(0, wave.clone()), (1, wave.clone())], 0.0, -2.0, rate);
        assert_eq!(out.len(), 240 * 2, "a negative paragraph pause adds nothing");
    }
}
