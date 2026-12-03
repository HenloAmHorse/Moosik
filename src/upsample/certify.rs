//! The certificate (SPEC §3): an upper and a lower bound on |H(ω)| over
//! whole bands, for the coefficients actually used, not only at the points
//! where it was computed.
//!
//! H is computed on a grid of M points by a radix-2 FFT (our own, so its
//! rounding bound is the textbook one), with its first two derivatives.
//! Between grid points, Taylor's theorem with the third derivative bounded
//! everywhere by D3 = Σ|k−c|³|h[k]| covers every ω. Every rounding on the
//! way is bounded and added. Nothing here calls libm: the only functions
//! are + − × ÷ √ and fused multiply-add, which IEEE 754 rounds correctly.
//! Anything not finite, or any comparison that cannot be made, fails.

use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};

/// Unit roundoff of f64.
const U: f64 = f64::EPSILON / 2.0;
/// The twiddle factors' error bound |ŵ − w|. Each is computed here in
/// double-double, within 2⁻⁹⁰, then rounded once to f64: at most 2⁻⁵⁴ per
/// part for a value at most 1, so |ŵ − w| ≤ √2·(2⁻⁵⁴ + 2⁻⁹⁰) < 2⁻⁵⁰.
pub const MU: f64 = 1.0 / (1u64 << 50) as f64;
/// The grid never grows past this, whatever the taps: a certificate holds
/// at most about 0.6 GB while it runs.
pub const MAX_GRID: usize = 1 << 24;
/// The most taps either proof takes (its powers stay exact below 2¹⁷).
pub const MAX_TAPS: usize = 1 << 17;
/// 2⁻⁵⁰⁰, added to every bound on a computed value. The rounding model
/// (each operation within u of the truth) does not hold below the normal
/// range: a product can lose up to 2⁻¹⁰⁷⁴ outright, a square of anything
/// under 2⁻⁵³⁷ vanishes. All such losses in one transform (≤ 2²⁴ points,
/// ≤ 2¹⁷ taps) stay far below 2⁻⁹⁰⁰, and a modulus from squares that
/// vanished is under 2⁻⁵³⁶; this covers them with room. For real filters
/// it is some 140 orders of magnitude below anything that matters.
pub const TINY: f64 = f64::from_bits(523 << 52);

/// Double-double arithmetic by error-free transformations (`mul_add` is a
/// correctly rounded fused multiply-add on every platform Rust supports).
#[derive(Clone, Copy, Debug)]
pub struct Dd(pub f64, pub f64);

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

impl Dd {
    pub fn add(self, o: Dd) -> Dd {
        let (s, e) = two_sum(self.0, o.0);
        let (h, l) = two_sum(s, e + self.1 + o.1);
        Dd(h, l)
    }
    pub fn mul(self, o: Dd) -> Dd {
        let p = self.0 * o.0;
        let e = self.0.mul_add(o.0, -p);
        let (h, l) = two_sum(p, e + self.0 * o.1 + self.1 * o.0);
        Dd(h, l)
    }
    /// Divided by a small exact integer.
    pub fn div(self, b: f64) -> Dd {
        let q1 = self.0 / b;
        let p = q1 * b;
        let e = q1.mul_add(b, -p);
        let q2 = (((self.0 - p) - e) + self.1) / b;
        let (h, l) = two_sum(q1, q2);
        Dd(h, l)
    }
    pub fn neg(self) -> Dd {
        Dd(-self.0, -self.1)
    }
    /// Rounded once to f64.
    pub fn round(self) -> f64 {
        self.0 + self.1
    }
}

/// π in double-double (within 10⁻³²).
pub const PI_DD: Dd = Dd(PI, 1.224_646_799_147_353_2e-16);

/// (cos θ, sin θ), θ = 2πk/m in [0, π/4], by their Taylor series in
/// double-double until a term no longer counts.
pub fn cos_sin_dd(k: usize, m: usize) -> (Dd, Dd) {
    let th = PI_DD.mul(Dd(2.0 * k as f64 / m as f64, 0.0));
    let (mut c, mut s) = (Dd(0.0, 0.0), Dd(0.0, 0.0));
    let mut term = Dd(1.0, 0.0);
    for i in 0..64u32 {
        let t = if (i / 2) % 2 == 0 { term } else { term.neg() };
        if i % 2 == 0 {
            c = c.add(t);
        } else {
            s = s.add(t);
        }
        term = term.mul(th).div(f64::from(i + 1));
        if term.0.abs() < 1e-40 {
            break;
        }
    }
    (c, s)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Certificate {
    /// Taps, interpolation factor, FFT size.
    pub n: usize,
    pub l: u32,
    pub fft: usize,
    /// Σ|k−c|³|h[k]|, the bound on |Ĥ‴| everywhere.
    pub d3: f64,
    /// Bounds on the rounding of each of the three transforms, per value.
    pub e: [f64; 3],
    /// Proven: | |H|/L − 1 | ≤ pass over [0, ωp].
    pub pass: f64,
    /// Proven: |H|/L ≤ stop over [ωs, π].
    pub stop: f64,
    pub ok: bool,
}

impl Certificate {
    pub fn stop_db(&self) -> f64 {
        20.0 * self.stop.log10()
    }
    fn failed(n: usize, l: u32) -> Certificate {
        let inf = f64::INFINITY;
        Certificate { n, l, fft: 0, d3: inf, e: [inf; 3], pass: inf, stop: inf, ok: false }
    }
}

/// Twiddles e^{−2πik/m}, k < m/2: computed on [0, π/4] (`cos_sin_dd`),
/// the rest by the exact symmetries (swaps and sign changes).
pub fn twiddles(m: usize) -> Vec<(f64, f64)> {
    assert!(m.is_power_of_two() && m >= 8);
    let e = m / 8;
    let base: Vec<(f64, f64)> = (0..=e)
        .map(|k| {
            let (c, s) = cos_sin_dd(k, m);
            (c.round(), s.round())
        })
        .collect();
    (0..m / 2)
        .map(|k| {
            // angle θ = 2πk/m; w = (cos θ, −sin θ)
            let (c, s) = match k / e {
                0 => base[k],
                1 => {
                    let (c, s) = base[2 * e - k];
                    (s, c)
                }
                2 => {
                    let (c, s) = base[k - 2 * e];
                    (-s, c)
                }
                _ => {
                    let (c, s) = base[4 * e - k];
                    (-c, s)
                }
            };
            (c, -s)
        })
        .collect()
}

/// In-place radix-2 decimation-in-time FFT.
pub fn fft(re: &mut [f64], im: &mut [f64], w: &[(f64, f64)]) {
    let m = re.len();
    let bits = m.trailing_zeros();
    for i in 0..m {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= m {
        let step = m / len;
        for start in (0..m).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = w[k * step];
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Higham, Accuracy and Stability of Numerical Algorithms (2nd ed.),
/// Theorem 24.2: ‖ŷ − y‖₂ ≤ ρ‖y‖₂ for radix-2 Cooley–Tukey of size 2^t.
pub fn higham_rho(m: usize) -> f64 {
    let t = m.trailing_zeros() as f64;
    let g4 = 4.0 * U / (1.0 - 4.0 * U);
    let eta = MU + g4 * (2f64.sqrt() + MU);
    t * eta / (1.0 - t * eta)
}

/// x^r for r ≤ 3 by plain products. For x a half-integer under 2¹⁷ in
/// size, x² is exact (36 bits); x³ may take one rounding (up to 54 bits),
/// which the sums using it allow for.
fn pow_small(x: f64, r: u32) -> f64 {
    match r {
        0 => 1.0,
        1 => x,
        2 => x * x,
        _ => x * x * x,
    }
}

/// |DFT of (k−c)^r h| on the grid's first half (0..=π), and the bound on
/// each value's error.
fn magnitudes(h: &[f64], c: f64, r: u32, m: usize, w: &[(f64, f64)]) -> (Vec<f64>, f64) {
    let mut re = vec![0.0f64; m];
    let mut im = vec![0.0f64; m];
    let (mut d, mut norm2) = (0.0f64, 0.0f64);
    for (k, &x) in h.iter().enumerate() {
        let v = pow_small(k as f64 - c, r) * x; // (k−c)^r exact, one rounding
        re[k] = v;
        d += v.abs();
        norm2 += v * v;
    }
    fft(&mut re, &mut im, w);
    let mags = (0..=m / 2).map(|j| (re[j] * re[j] + im[j] * im[j]).sqrt()).collect();
    // ‖y‖₂ = √m‖v‖₂ (Parseval); one rounding per input value (≤ u·Σ|v|);
    // the sums for the norm and Σ|v| themselves rounded (2× slack).
    let slack = 1.0 + 2.0 * h.len() as f64 * U;
    let e = (higham_rho(m) * (m as f64).sqrt() * norm2.sqrt() + U * d) * slack * 2.0 + TINY;
    (mags, e)
}

/// Certify `h` (gain `l`) against | |H|/L − 1 | ≤ `dp` on [0, `wp`] and
/// |H|/L ≤ `ds` on [`ws`, π].
pub fn certify(h: &[f64], l: u32, wp: f64, ws: f64, dp: f64, ds: f64) -> Certificate {
    certify_until(h, l, wp, ws, dp, ds, &super::NEVER)
}

/// As `certify`, giving up (not proven) once `cancel` is set; it is looked
/// at before each transform.
pub fn certify_until(h: &[f64], l: u32, wp: f64, ws: f64, dp: f64, ds: f64, cancel: &AtomicBool) -> Certificate {
    certify_inner(h, (h.len().max(1) - 1) as f64 / 2.0, l, wp, ws, dp, ds, cancel)
}

/// As `certify`, expanding about tap `c` (any c in 0..n gives a valid
/// bound; the filter's centre of mass gives the smallest D3). Fails on
/// anything outside what the proof covers: no taps, too many, a value or
/// band edge not finite, bands out of order. Gives up (not proven) once
/// `cancel` is set.
#[allow(clippy::too_many_arguments)]
pub fn certify_at(h: &[f64], c: f64, l: u32, wp: f64, ws: f64, dp: f64, ds: f64, cancel: &AtomicBool) -> Certificate {
    certify_inner(h, c, l, wp, ws, dp, ds, cancel)
}

#[allow(clippy::too_many_arguments)]
fn certify_inner(h: &[f64], c: f64, l: u32, wp: f64, ws: f64, dp: f64, ds: f64, cancel: &AtomicBool) -> Certificate {
    let n = h.len();
    let fine = (1..=MAX_TAPS).contains(&n)
        && l >= 1
        && h.iter().all(|x| x.is_finite())
        && c.is_finite()
        && (0.0..=(n - 1) as f64).contains(&c)
        && (c * 2.0).fract() == 0.0
        && 0.0 <= wp
        && wp < ws
        && ws <= PI
        && dp.is_finite()
        && ds.is_finite()
        // Every bound carries TINY: a target under it can never be met.
        && ds * f64::from(l) > TINY
        && dp * f64::from(l) > TINY;
    if !fine {
        return Certificate::failed(n, l);
    }
    let lf = f64::from(l);
    let d3 = h.iter().enumerate().map(|(k, &x)| pow_small((k as f64 - c).abs(), 3) * x.abs()).sum::<f64>() * (1.0 + 4.0 * n as f64 * U);
    // The grid: the Taylor remainder at most a sixteenth of the stopband's budget.
    let mut m = (4 * n).next_power_of_two().max(1 << 12);
    let cube = |t: f64| t * t * t;
    while d3 * cube(PI / m as f64) / 6.0 > ds * lf / 16.0 && m < MAX_GRID {
        m <<= 1;
    }
    // A finer grid only tightens the bounds: refine while not yet proven.
    loop {
        let Some((cert, finer_may_help)) = certify_grid(h, c, l, wp, ws, dp, ds, d3, m, cancel) else {
            return Certificate::failed(n, l);
        };
        if cert.ok || !finer_may_help || m >= MAX_GRID {
            return cert;
        }
        m <<= 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn certify_grid(h: &[f64], c: f64, l: u32, wp: f64, ws: f64, dp: f64, ds: f64, d3: f64, m: usize, cancel: &AtomicBool) -> Option<(Certificate, bool)> {
    let (n, lf) = (h.len(), f64::from(l));
    let t = PI / m as f64; // half the spacing: every ω is within t of a grid point
    let go = || !cancel.load(Ordering::Relaxed);
    let w = go().then(|| twiddles(m))?;
    let (h0, e0) = go().then(|| magnitudes(h, c, 0, m, &w))?;
    let (h1, e1) = go().then(|| magnitudes(h, c, 1, m, &w))?;
    let (h2, e2) = go().then(|| magnitudes(h, c, 2, m, &w))?;
    let tail = d3 * t * t * t / 6.0;
    // |√(a²+b²)| computed within a few u; 8u covers it.
    let (up_k, lo_k) = (1.0 + 8.0 * U, 1.0 - 8.0 * U);
    let (mut pass, mut stop) = (0.0f64, 0.0f64);
    // The grid values alone: if even they miss, no grid will do.
    let (mut pass_pt, mut stop_pt) = (0.0f64, 0.0f64);
    let mut finite = e0.is_finite() && e1.is_finite() && e2.is_finite() && tail.is_finite();
    for j in 0..=m / 2 {
        let wj = 2.0 * PI * j as f64 / m as f64;
        let spread = (h1[j] * up_k + e1) * t + (h2[j] * up_k + e2) * t * t / 2.0 + tail;
        let up_raw = h0[j] * up_k + e0 + spread;
        let lo_raw = h0[j] * lo_k - e0 - spread;
        let up = up_raw + up_raw.abs() * 1e-12;
        let lo = lo_raw - lo_raw.abs() * 1e-12;
        finite &= up.is_finite() && lo.is_finite();
        // A grid point speaks for [ωj − τ, ωj + τ]; wj and t are each within
        // 2u of ωj and τ, so the cell is taken as reaching 4u further out:
        // every cell that might meet a band is counted in it.
        let reach = 4.0 * U * (wj + t);
        if wj - t - reach <= wp {
            pass = pass.max(up / lf - 1.0).max(1.0 - lo / lf);
            pass_pt = pass_pt.max((h0[j] / lf - 1.0).abs());
        }
        if wj + t + reach >= ws {
            stop = stop.max(up / lf);
            stop_pt = stop_pt.max(h0[j] / lf);
        }
    }
    if !finite {
        (pass, stop) = (f64::INFINITY, f64::INFINITY);
    }
    let ok = finite && pass <= dp && stop <= ds;
    let cert = Certificate { n, l, fft: m, d3, e: [e0, e1, e2], pass, stop, ok };
    // Cancelled during the last transform: not proven.
    go().then_some((cert, finite && pass_pt < dp * 0.9 && stop_pt < ds * 0.9))
}

/// How a step a → b of the polygon through the computed Ĝj crosses the
/// negative real axis: +1 anticlockwise, −1 clockwise, 0 not at all. The
/// winding is the sum, counted exactly, with no arctangent. Proven cells
/// turn each step by less than π − 8.9·10⁻⁵, so the step from the upper
/// half (im ≥ 0) to the lower crosses on the side its two points share;
/// and when their real parts differ in sign they are in opposite quadrants,
/// turned by π/2 or more, so |a × b| ≥ 8.9·10⁻⁵|a||b|, far beyond its
/// rounding, and its sign is the direction. That holds for points over
/// 2⁻⁵⁰⁰ in size, so |a × b| stays in the normal range (proven cells have
/// them over `TINY`); for any other: None, nothing is claimed.
fn crossing(a: (f64, f64), b: (f64, f64)) -> Option<i64> {
    let big = |p: (f64, f64)| p.0.abs().max(p.1.abs()) * 2.0 > TINY;
    if !(big(a) && big(b)) {
        return None;
    }
    let (up_a, up_b) = (a.1 >= 0.0, b.1 >= 0.0);
    if up_a == up_b {
        return Some(0);
    }
    let negative = match (a.0 < 0.0, b.0 < 0.0) {
        (true, true) => true,
        (false, false) => false,
        // a × b > 0 is anticlockwise: from the upper half that goes through
        // the negative axis, from the lower half through the positive.
        _ => (a.0 * b.1 - a.1 * b.0 > 0.0) == up_a,
    };
    Some(match (negative, up_a) {
        (false, _) => 0,
        (true, true) => 1,
        (true, false) => -1,
    })
}

/// SPEC T3b. With s = 1/ρ and G(θ) = Σ h[k] sᵏ e^{−iθk} = H(ρe^{iθ}), the
/// polynomial P(z) = Σ h[k] z^{d−k} (d the last nonzero tap) has as many
/// zeros inside |z| < ρ as d + winding(G). So winding 0, proven, means no
/// zero at |z| ≥ ρ: every zero within radius ρ = 1/s (minimum phase up to
/// that radius; a zero between 1 and ρ is not excluded).
///
/// The weights are sᵏ by repeated products with the exact s, so each is
/// within γₖ = ku/(1 − ku) of the true one, and v[k] = h[k]·ŵₖ within
/// γₖ₊₁: the computed G̃ is within ev = γₙ·Σ|v| of G everywhere. The proof
/// runs on G̃ and covers ev in every cell, so by Rouché G has the same
/// winding.
///
/// Per grid cell [θj − t, θj + t]: G̃ stays within a disk about the
/// computed Ĝj of radius r = |Ĝ′j|t + |Ĝ″j|t²/2 + D3t³/6 plus every
/// rounding bound. When no disk holds 0, G̃ never vanishes on the circle,
/// moves less than π/2 in argument within a half cell, and the winding is
/// exactly the sum of the principal arguments of Ĝj+1/Ĝj over 2π.
///
/// Returns the winding number when every cell is proven, None otherwise;
/// the grid grows until it is or reaches 2^23 (about 400 MB at most).
pub fn winding(h: &[f64], s: f64) -> Option<i64> {
    winding_until(h, s, &super::NEVER)
}

/// As `winding`, giving up (None) once `cancel` is set.
pub fn winding_until(h: &[f64], s: f64, cancel: &AtomicBool) -> Option<i64> {
    if !(s > 0.0 && s <= 1.0) || h.len() > MAX_TAPS || !h.iter().all(|x| x.is_finite()) {
        return None;
    }
    let d = h.iter().rposition(|&x| x != 0.0)?;
    let h = &h[..=d];
    let n = h.len();
    let mut wk = 1.0f64;
    let v: Vec<f64> = h
        .iter()
        .map(|&x| {
            let y = x * wk;
            wk *= s;
            y
        })
        .collect();
    // The weights fall from 1 to sⁿ: all of them normal, or no proof (the
    // rounding model needs it).
    if !(wk >= TINY) {
        return None;
    }
    let mass: f64 = v.iter().map(|x| x.abs()).sum::<f64>() * (1.0 + 2.0 * n as f64 * U);
    // |G| is at most about the mass and every radius at least TINY: no
    // grid could prove it (refusing is always sound).
    if !(mass > 2.0 * TINY) {
        return None;
    }
    let gn = (n as f64 + 1.0) * U / (1.0 - (n as f64 + 1.0) * U);
    // Products lost to underflow are covered by TINY.
    let ev = gn * mass * (1.0 + gn) + TINY;
    let d3 = v.iter().enumerate().map(|(k, &x)| pow_small(k as f64, 3) * x.abs()).sum::<f64>() * (1.0 + 4.0 * n as f64 * U);
    if !(ev.is_finite() && d3.is_finite()) {
        return None;
    }
    let mut m = (4 * n).next_power_of_two().max(1 << 12);
    let go = || !cancel.load(Ordering::Relaxed);
    while m <= 1 << 23 {
        let t = PI / m as f64;
        let w = go().then(|| twiddles(m))?;
        let spec = |r: u32| {
            let mut re = vec![0.0f64; m];
            let mut im = vec![0.0f64; m];
            let (mut s1, mut s2) = (0.0f64, 0.0f64);
            for (k, &x) in v.iter().enumerate() {
                let y = pow_small(k as f64, r) * x;
                re[k] = y;
                s1 += y.abs();
                s2 += y * y;
            }
            fft(&mut re, &mut im, &w);
            let e = (higham_rho(m) * (m as f64).sqrt() * s2.sqrt() + U * s1) * (1.0 + 2.0 * n as f64 * U) * 2.0 + TINY;
            (re, im, e)
        };
        let (g0r, g0i, e0) = go().then(|| spec(0))?;
        let (g1r, g1i, e1) = go().then(|| spec(1))?;
        let (g2r, g2i, e2) = go().then(|| spec(2))?;
        let tail = d3 * t * t * t / 6.0;
        let up = 1.0 + 8.0 * U;
        let mut proven = true;
        let mut turns = 0i64;
        for j in 0..m {
            let a = (g0r[j] * g0r[j] + g0i[j] * g0i[j]).sqrt();
            let r = ((g1r[j] * g1r[j] + g1i[j] * g1i[j]).sqrt() * up + e1) * t
                + ((g2r[j] * g2r[j] + g2i[j] * g2i[j]).sqrt() * up + e2) * t * t / 2.0
                + tail
                + e0
                + ev;
            // Written so that anything not finite fails it.
            // Not finite: no finer grid helps either.
            if !(a.is_finite() && r.is_finite()) {
                return None;
            }
            if !(r * (1.0 + 1e-9) < a * (1.0 - 8.0 * U)) {
                proven = false;
                break;
            }
            turns += crossing((g0r[j], g0i[j]), (g0r[(j + 1) % m], g0i[(j + 1) % m]))?;
        }
        if proven {
            // Cancelled during the last transform: not proven.
            return go().then_some(turns);
        }
        m <<= 1;
    }
    None
}
