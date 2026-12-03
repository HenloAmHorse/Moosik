//! 1.6.3: two versions of a song, side by side in time — a remaster against
//! the original, a single edit against the album take. Each is reduced to a
//! sixth-octave spectrum every tenth of a second; the other version is slid
//! (up to 20 s either way) until its loudness over time lines up with this
//! one's, its overall level is matched, and what is left is the difference,
//! per band and moment, in dB.
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32};

use rustfft::{num_complex::Complex, FftPlanner};

/// Seconds per column; bands per octave and how many, from `LOW` Hz up.
pub const STEP: f32 = 0.1;
pub const PER_OCTAVE: usize = 6;
pub const ROWS: usize = 60;
pub const LOW: f32 = 20.0;
const N: usize = 8192;
/// The farthest the versions are slid against each other, in columns.
const MAX_LAG: isize = 200;
/// Below this a band is silence, and silence is not compared.
const FLOOR: f32 = -90.0;

/// A band's centre, Hz.
pub fn band_hz(row: usize) -> f32 {
    LOW * 2f32.powf((row as f32 + 0.5) / PER_OCTAVE as f32)
}

/// A song's sixth-octave levels (dB, relative to full scale) per column.
pub type Spectrum = Vec<[f32; ROWS]>;

/// The difference: per column of this version, other − this in dB (NaN
/// where either is silent or the other has no such moment), how far the
/// other was slid (seconds; positive: the other starts later) and by how
/// much its level was matched (dB taken off).
#[derive(Clone, Debug)]
pub struct Diff {
    pub cols: Vec<[f32; ROWS]>,
    pub lag_s: f32,
    pub level_db: f32,
}

/// Build the spectrum of interleaved blocks as they decode.
pub struct Builder {
    ch: usize,
    hop: usize,
    hist: Vec<f32>,
    at: usize,
    n: usize,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    window: Vec<f32>,
    edges: Vec<(usize, usize)>,
    pub out: Spectrum,
}

impl Builder {
    pub fn new(rate: u32, ch: usize) -> Self {
        let hz = rate as f32 / N as f32;
        let edges = (0..ROWS).map(|r| {
            let lo = LOW * 2f32.powf(r as f32 / PER_OCTAVE as f32);
            let hi = LOW * 2f32.powf((r + 1) as f32 / PER_OCTAVE as f32);
            let (a, b) = ((lo / hz).floor() as usize, ((hi / hz).ceil() as usize).min(N / 2));
            (a.min(N / 2), b.max(a + 1).min(N / 2 + 1))
        }).collect();
        Builder {
            ch: ch.max(1),
            hop: (rate as usize / 10).max(1),
            hist: vec![0.0; N],
            at: 0,
            n: 0,
            fft: FftPlanner::new().plan_fft_forward(N),
            window: (0..N).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos()).collect(),
            edges,
            out: Vec::new(),
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        for fr in samples.chunks_exact(self.ch) {
            self.hist[self.at] = fr.iter().sum::<f32>() / self.ch as f32;
            self.at = (self.at + 1) % N;
            self.n += 1;
            if self.n == self.hop {
                self.n = 0;
                self.column();
            }
        }
    }

    fn column(&mut self) {
        let mut buf: Vec<Complex<f32>> = (0..N).map(|i| Complex::new(self.hist[(self.at + i) % N] * self.window[i], 0.0)).collect();
        self.fft.process(&mut buf);
        // Scaled so a full-scale sine reads about 0 dB in its band.
        let k = 4.0 / (N as f32 * N as f32);
        let mut col = [FLOOR; ROWS];
        for (r, &(a, b)) in self.edges.iter().enumerate() {
            let p: f32 = buf[a..b].iter().map(|c| c.norm_sqr()).sum::<f32>() * k;
            col[r] = if p > 0.0 { (10.0 * p.log10()).max(FLOOR) } else { FLOOR };
        }
        self.out.push(col);
    }
}

/// A file's spectrum, in one decode.
pub fn spectrum(path: &Path, cancel: &AtomicBool) -> Result<Spectrum, String> {
    let mut b: Option<Builder> = None;
    crate::measure::each_block(path, cancel, &AtomicU32::new(0), |rate, ch, s| {
        b.get_or_insert_with(|| Builder::new(rate, ch)).push(s);
    })?;
    b.map(|b| b.out).filter(|o| !o.is_empty()).ok_or_else(|| "no audio in the file".into())
}

/// Each column's overall level, dB (power summed over the bands).
fn envelope(s: &Spectrum) -> Vec<f32> {
    s.iter().map(|c| 10.0 * c.iter().map(|d| 10f32.powf(d / 10.0)).sum::<f32>().max(1e-12).log10()).collect()
}

/// How far `b` must be slid to line up with `a`, in columns: the lag whose
/// loudness-over-time changes (the envelope's differences, so a level change
/// alone does not matter) correlate best.
pub fn align(a: &Spectrum, b: &Spectrum) -> isize {
    let d = |e: Vec<f32>| e.windows(2).map(|w| w[1] - w[0]).collect::<Vec<f32>>();
    let (ea, eb) = (d(envelope(a)), d(envelope(b)));
    // A correlation coefficient over the overlap, which must be at least
    // half the shorter song: a few seconds at the far ends prove nothing.
    let need = (ea.len().min(eb.len()) / 2).max(20);
    let score = |lag: isize| -> f32 {
        let (mut xy, mut xx, mut yy, mut n) = (0.0f64, 0.0f64, 0.0f64, 0usize);
        for (i, x) in ea.iter().enumerate() {
            let j = i as isize + lag;
            if j >= 0 && (j as usize) < eb.len() {
                let (x, y) = (f64::from(*x), f64::from(eb[j as usize]));
                xy += x * y;
                xx += x * x;
                yy += y * y;
                n += 1;
            }
        }
        if n < need || xx == 0.0 || yy == 0.0 { f32::NEG_INFINITY } else { (xy / (xx * yy).sqrt()) as f32 }
    };
    (-MAX_LAG..=MAX_LAG).max_by(|&x, &y| score(x).total_cmp(&score(y))).unwrap_or(0)
}

/// The difference of two versions' spectra, `b` slid by `align` and its
/// level matched by the median difference over every band and moment both
/// have.
pub fn diff(a: &Spectrum, b: &Spectrum) -> Diff {
    let lag = align(a, b);
    let raw: Vec<[f32; ROWS]> = (0..a.len()).map(|i| {
        let j = i as isize + lag;
        let mut c = [f32::NAN; ROWS];
        if j >= 0 && (j as usize) < b.len() {
            for r in 0..ROWS {
                let (x, y) = (a[i][r], b[j as usize][r]);
                if x > FLOOR + 20.0 && y > FLOOR + 20.0 {
                    c[r] = y - x;
                }
            }
        }
        c
    }).collect();
    let mut all: Vec<f32> = raw.iter().flat_map(|c| c.iter().copied()).filter(|v| !v.is_nan()).collect();
    let level = if all.is_empty() {
        0.0
    } else {
        let m = all.len() / 2;
        *all.select_nth_unstable_by(m, |x, y| x.total_cmp(y)).1
    };
    let cols = raw.into_iter().map(|mut c| {
        c.iter_mut().for_each(|v| *v -= level);
        c
    }).collect();
    Diff { cols, lag_s: lag as f32 * STEP, level_db: level }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A test song: a few tones that come and go, so its loudness changes.
    fn song(rate: u32, secs: f32, delay: f32, treble_gain: f32, level: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        (0..n).map(|i| {
            let t = i as f32 / rate as f32 - delay;
            if t < 0.0 {
                return 0.0;
            }
            let gate = |p: f32| if (t * p).fract() < 0.5 { 1.0 } else { 0.2 };
            let tau = std::f32::consts::TAU;
            level * (0.3 * gate(0.7) * (tau * 220.0 * t).sin()
                + 0.2 * gate(1.3) * (tau * 1000.0 * t).sin()
                + 0.1 * treble_gain * gate(0.45) * (tau * 6000.0 * t).sin())
        }).collect()
    }

    fn spec(s: &[f32]) -> Spectrum {
        let mut b = Builder::new(48_000, 1);
        b.push(s);
        b.out
    }

    #[test]
    fn a_later_louder_brighter_version_is_slid_matched_and_shows_its_treble() {
        let a = spec(&song(48_000, 30.0, 0.0, 1.0, 0.5));
        // Half a second later, 3 dB louder overall, and 6 dB more at 6 kHz.
        let g = 10f32.powf(3.0 / 20.0);
        let b = spec(&song(48_000, 30.0, 0.5, 2.0, 0.5 * g));
        let d = diff(&a, &b);
        assert!((d.lag_s - 0.5).abs() < 0.11, "lag {}", d.lag_s);
        assert!((d.level_db - 3.0).abs() < 1.0, "level {}", d.level_db);
        let row = |f: f32| (0..ROWS).min_by(|&x, &y| (band_hz(x) - f).abs().total_cmp(&(band_hz(y) - f).abs())).unwrap();
        let mean = |r: usize| {
            let v: Vec<f32> = d.cols[50..250].iter().map(|c| c[r]).filter(|x| !x.is_nan()).collect();
            v.iter().sum::<f32>() / v.len().max(1) as f32
        };
        assert!((mean(row(6000.0)) - 6.0).abs() < 1.5, "treble {}", mean(row(6000.0)));
        assert!(mean(row(1000.0)).abs() < 1.0, "mids {}", mean(row(1000.0)));
    }

    #[test]
    fn the_same_version_differs_by_nothing() {
        let a = spec(&song(44_100, 12.0, 0.0, 1.0, 0.4));
        let d = diff(&a, &a);
        assert_eq!(d.lag_s, 0.0);
        assert!(d.cols.iter().flat_map(|c| c.iter()).filter(|v| !v.is_nan()).all(|v| v.abs() < 1e-3));
    }
}
