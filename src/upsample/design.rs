//! The prototype low-pass filter at L·F (1.6.3). How it is designed is not
//! part of any guarantee: `certify` proves what the shipped coefficients do.

use super::{Keep, Rates};

/// The modified Bessel function I0 by its power series, to the last bit
/// that changes the sum.
pub fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term, q) = (1.0f64, 1.0f64, x * x / 4.0);
    for k in 1..500 {
        term *= q / (k * k) as f64;
        let next = sum + term;
        if next == sum {
            break;
        }
        sum = next;
    }
    sum
}

/// A Kaiser-windowed sinc of `n` taps (odd), gain L, exactly symmetric:
/// each tap is computed once for the left half and mirrored, so
/// h[k] and h[n−1−k] are the same bits (SPEC T3a). With `Keep::Originals`
/// the cutoff is π/L, every L-th tap from the centre is set to exactly 0
/// and the centre to exactly 1 (SPEC T4).
pub fn kaiser_sinc(r: &Rates, keep: Keep, n: usize, beta: f64) -> Vec<f64> {
    assert!(n % 2 == 1, "an odd length, so the centre is a tap");
    let l = r.l as f64;
    let (wp, ws) = r.band_edges(keep);
    let wc = match keep {
        Keep::Stopband | Keep::Apodizing => (wp + ws) / 2.0,
        Keep::Originals => std::f64::consts::PI / l,
    };
    let c = (n - 1) / 2;
    let i0b = bessel_i0(beta);
    let mut h = vec![0.0f64; n];
    for k in 0..=c {
        let d = k as f64 - c as f64; // ≤ 0
        let s = if d == 0.0 { wc / std::f64::consts::PI } else { (wc * d).sin() / (std::f64::consts::PI * d) };
        let u = 2.0 * k as f64 / (n - 1) as f64 - 1.0;
        let w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0b;
        h[k] = l * s * w;
    }
    for k in 0..c {
        h[n - 1 - k] = h[k];
    }
    if keep == Keep::Originals {
        let lz = r.l as usize;
        let mut j = lz;
        while j <= c {
            h[c - j] = 0.0;
            h[c + j] = 0.0;
            j += lz;
        }
        h[c] = 1.0;
    }
    h
}

/// Kaiser's estimate of the length for attenuation `a` dB over a
/// transition of `dw` radians, made odd.
pub fn kaiser_length(a: f64, dw: f64) -> usize {
    (((a - 7.95) / (2.285 * dw)).ceil() as usize + 1) | 1
}

/// Kaiser's β for attenuation `a` dB.
pub fn kaiser_beta(a: f64) -> f64 {
    if a > 50.0 { 0.1102 * (a - 8.7) } else { 0.5842 * (a - 21.0).powf(0.4) + 0.07886 * (a - 21.0) }
}


/// A minimum-phase filter of `n` taps with (very nearly) the magnitude of
/// the linear-phase `h`: the real cepstrum of log(|H| + floor), folded onto
/// positive quefrencies, exponentiated (the homomorphic method; Oppenheim &
/// Schafer, Discrete-Time Signal Processing, §5.6 and ch. 13). The floor,
/// far below the stopband, keeps the logarithm finite. Nothing here is
/// trusted: the certificate proves the result's bands and its phase.
pub fn minimum_phase(h: &[f64], l: u32, n: usize) -> Vec<f64> {
    use rustfft::num_complex::Complex;
    let m = (h.len().max(n) * 16).next_power_of_two().max(1 << 16);
    let mut planner = rustfft::FftPlanner::<f64>::new();
    let fwd = planner.plan_fft_forward(m);
    let inv = planner.plan_fft_inverse(m);
    let mut buf: Vec<Complex<f64>> = (0..m).map(|k| Complex::new(h.get(k).copied().unwrap_or(0.0), 0.0)).collect();
    fwd.process(&mut buf);
    // 180 dB down: 30 dB under the stopband, and enough to keep the zeros
    // far enough inside the circle for the winding to be proven.
    let floor = f64::from(l) * 1e-9;
    for z in &mut buf {
        *z = Complex::new((z.norm() + floor).ln(), 0.0);
    }
    inv.process(&mut buf); // the real cepstrum, times m
    let scale = 1.0 / m as f64;
    for (k, z) in buf.iter_mut().enumerate() {
        let c = z.re * scale;
        *z = Complex::new(
            match k {
                0 => c,
                k if k < m / 2 => 2.0 * c,
                k if k == m / 2 => c,
                _ => 0.0,
            },
            0.0,
        );
    }
    fwd.process(&mut buf);
    for z in &mut buf {
        *z = z.exp();
    }
    inv.process(&mut buf);
    buf[..n].iter().map(|z| z.re * scale).collect()
}