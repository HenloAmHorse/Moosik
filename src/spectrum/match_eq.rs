//! 1.6.3 Match EQ: an EQ that makes this song's tone (its long-term
//! spectrum, loudness matched) look like another master's, from Compare's
//! per-third-octave difference.
//!
//! Peaking bands at the third-octave centres would overlap and overshoot if
//! each took its band's difference as its gain, so the gains are fitted: the
//! whole EQ's response at every centre is worked out with the same filter
//! maths the player runs, and each gain moves toward what is still missing.
use super::eq::{biquad_response_db, eq_biquad_coeffs, BandKind, EqBand};

/// The largest correction a band is asked for, dB. A tone a whole master
/// apart is a reference, not a repair job.
pub const LIMIT_DB: f32 = 6.0;
const Q: f32 = 2.0;
const RATE: u32 = 48_000;

/// What the EQ should add, per third octave: B − A smoothed over three
/// neighbours, 25 Hz to 16 kHz, within ±`LIMIT_DB`.
pub fn target(diff: &[(f32, f32)]) -> Vec<(f32, f32)> {
    let kept: Vec<(f32, f32)> = diff.iter().copied().filter(|&(f, d)| (25.0..=16_500.0).contains(&f) && d.is_finite()).collect();
    (0..kept.len())
        .map(|i| {
            let lo = i.saturating_sub(1);
            let hi = (i + 1).min(kept.len() - 1);
            let mean = kept[lo..=hi].iter().map(|x| x.1).sum::<f32>() / (hi - lo + 1) as f32;
            (kept[i].0, mean.clamp(-LIMIT_DB, LIMIT_DB))
        })
        .collect()
}

fn response(bands: &[EqBand], f: f32) -> f32 {
    bands.iter().map(|b| {
        let (num, den) = eq_biquad_coeffs(b, RATE);
        biquad_response_db(num, den, f, RATE)
    }).sum()
}

/// `m · x = y` by Gaussian elimination with partial pivoting.
fn solve(m: &[Vec<f64>], y: &[f64]) -> Option<Vec<f64>> {
    let n = y.len();
    let mut a: Vec<Vec<f64>> = m.iter().zip(y).map(|(row, &v)| row.iter().copied().chain([v]).collect()).collect();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs()))?;
        if a[p][c].abs() < 1e-9 {
            return None;
        }
        a.swap(c, p);
        for r in 0..n {
            if r != c {
                let k = a[r][c] / a[c][c];
                for j in c..=n {
                    a[r][j] -= k * a[c][j];
                }
            }
        }
    }
    Some((0..n).map(|i| a[i][n] / a[i][i]).collect())
}

/// The fitted EQ: its preamp (enough headroom for its largest boost) and
/// its bands (none where nothing is needed).
pub fn fit(diff: &[(f32, f32)]) -> (f32, Vec<EqBand>) {
    let want = target(diff);
    let mut bands: Vec<EqBand> = want.iter().map(|&(f, _)| EqBand { freq: f, gain_db: 0.0, q: Q, kind: BandKind::Peaking, enabled: true }).collect();
    // How each band, at 1 dB, moves the response at every centre: the
    // response in dB is nearly linear in the gains, so a few solves of
    // that system against what is still missing land on the target.
    let n = bands.len();
    let m: Vec<Vec<f64>> = want.iter().map(|&(f, _)| {
        (0..n).map(|k| {
            let one = EqBand { gain_db: 1.0, ..bands[k].clone() };
            f64::from(response(std::slice::from_ref(&one), f))
        }).collect()
    }).collect();
    for _ in 0..4 {
        let miss: Vec<f64> = want.iter().map(|&(f, d)| f64::from(d - response(&bands, f))).collect();
        let Some(step) = solve(&m, &miss) else { break };
        for (b, s) in bands.iter_mut().zip(step) {
            b.gain_db = (b.gain_db + s as f32).clamp(-2.0 * LIMIT_DB, 2.0 * LIMIT_DB);
        }
    }
    bands.retain(|b| b.gain_db.abs() >= 0.1);
    let peak = (0..300).map(|i| response(&bands, 20.0 * 1000f32.powf(i as f32 / 299.0))).fold(0.0f32, f32::max);
    let preamp = -((peak * 10.0).ceil() / 10.0);
    (preamp, bands)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn thirds(f: impl Fn(f32) -> f32) -> Vec<(f32, f32)> {
        crate::measure::third_octaves().into_iter().map(|c| (c, f(c))).collect()
    }

    #[test]
    fn the_same_tone_needs_no_eq() {
        let (pre, bands) = fit(&thirds(|_| 0.0));
        assert!(bands.is_empty());
        assert_eq!(pre, 0.0);
    }

    #[test]
    fn a_fitted_eq_lands_on_its_target_within_half_a_db() {
        // A brighter master: +4 dB above 4 kHz, rising from 1 kHz.
        let diff = thirds(|f| if f < 1000.0 { 0.0 } else { (4.0 * (f / 1000.0).log2() / 2.0).min(4.0) });
        let want = target(&diff);
        let (pre, bands) = fit(&diff);
        assert!(bands.len() <= 32, "fits Moosik's EQ");
        for &(f, d) in &want {
            let got = response(&bands, f);
            assert!((got - d).abs() < 0.5, "{f} Hz: wanted {d:.2}, got {got:.2}");
        }
        assert!(pre <= -3.5 && pre >= -5.0, "headroom for the boost: {pre}");
        // Between the centres too: no ripple from bands fighting each other.
        for w in want.windows(2) {
            let f = (w[0].0 * w[1].0).sqrt();
            let (lo, hi) = (w[0].1.min(w[1].1), w[0].1.max(w[1].1));
            let got = response(&bands, f);
            assert!(got > lo - 0.75 && got < hi + 0.75, "{f:.0} Hz between {lo:.2} and {hi:.2}: {got:.2}");
        }
    }

    #[test]
    fn a_wild_difference_is_held_to_the_limit() {
        let want = target(&thirds(|f| if f > 5000.0 { 20.0 } else { 0.0 }));
        assert!(want.iter().all(|&(_, d)| d <= LIMIT_DB));
        assert!(want.iter().all(|&(f, _)| (25.0..=16_500.0).contains(&f)));
    }
}
