//! 1.6.3: the whole-track view's lanes — what a song does over time, in
//! tenths of a second: its loudness (momentary and short-term, BS.1770
//! K-weighted, as Measure gates nothing here), its sample peak, its
//! brightness (spectral centroid) and change (spectral flux), how wide each
//! octave of it is (the L/R correlation), and its tuning (where A4 sits).
//!
//! One pass over the decoded file, kept only as these numbers.
use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::spectrum::store::SourceSnapshot;

use rustfft::{num_complex::Complex, Fft, FftPlanner};

/// The octaves the width lane splits the song into, in Hz.
pub const WIDTH_BANDS: [(f32, f32); 8] = [
    (50.0, 100.0), (100.0, 200.0), (200.0, 400.0), (400.0, 800.0),
    (800.0, 1600.0), (1600.0, 3200.0), (3200.0, 6400.0), (6400.0, 12800.0),
];
/// Seconds per value.
pub const STEP: f32 = 0.1;
const N: usize = 8192;

#[derive(Clone, Debug, Default)]
pub struct Lanes {
    /// Momentary (0.4 s) and short-term (3 s) loudness, LUFS.
    pub momentary: Vec<f32>,
    pub short: Vec<f32>,
    /// The largest sample in each step, dBFS.
    pub peak: Vec<f32>,
    /// Spectral centroid, Hz, and flux (0 steady … 1 all new).
    pub centroid: Vec<f32>,
    pub flux: Vec<f32>,
    /// Per step, per octave: L/R correlation (1 mono, 0 unrelated, −1
    /// opposite), NaN where that octave is silent. Empty for a mono file.
    pub width: Vec<[f32; 8]>,
    /// Where A4 sits, Hz, and how far the tuning wanders: per half minute,
    /// (start s, cents from 440).
    pub a4: Option<f32>,
    pub drift: Vec<(f32, f32)>,
}

/// Builds the lanes from blocks of interleaved samples as they decode.
pub struct Builder {
    rate: u32,
    ch: usize,
    seg_len: usize,
    k: Vec<[crate::measure::Biquad; 2]>,
    seg_n: usize,
    seg_e: f64,
    seg_peak: f32,
    energies: Vec<f64>,
    /// The last `N` frames, per channel (mono for a 1-channel file).
    hist: [Vec<f32>; 2],
    at: usize,
    fft: std::sync::Arc<dyn Fft<f32>>,
    window: Vec<f32>,
    prev_mag: Vec<f32>,
    tune_all: [f64; 100],
    tune_win: [f64; 100],
    win_start: f32,
    out: Lanes,
}

impl Builder {
    pub fn new(rate: u32, ch: usize) -> Self {
        let ch = ch.max(1);
        let window = (0..N).map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos()).collect();
        Builder {
            rate,
            ch,
            seg_len: (rate as usize / 10).max(1),
            k: vec![crate::measure::k_weighting(rate); ch],
            seg_n: 0,
            seg_e: 0.0,
            seg_peak: 0.0,
            energies: Vec::new(),
            hist: [vec![0.0; N], vec![0.0; N]],
            at: 0,
            fft: FftPlanner::new().plan_fft_forward(N),
            window,
            prev_mag: Vec::new(),
            tune_all: [0.0; 100],
            tune_win: [0.0; 100],
            win_start: 0.0,
            out: Lanes::default(),
        }
    }

    pub fn push(&mut self, samples: &[f32]) {
        for fr in samples.chunks_exact(self.ch) {
            for (c, &x) in fr.iter().enumerate() {
                let s1 = self.k[c][0].run(f64::from(x));
                let y = self.k[c][1].run(s1);
                // BS.1770: left, right and centre weigh 1; 1.41 for surrounds.
                self.seg_e += y * y * if c >= 3 { 1.41 } else { 1.0 };
                self.seg_peak = self.seg_peak.max(x.abs());
            }
            let (l, r) = if self.ch >= 2 { (fr[0], fr[1]) } else { (fr[0], fr[0]) };
            self.hist[0][self.at] = l;
            self.hist[1][self.at] = r;
            self.at = (self.at + 1) % N;
            self.seg_n += 1;
            if self.seg_n == self.seg_len {
                self.step();
            }
        }
    }

    fn step(&mut self) {
        let e = self.seg_e / self.seg_len as f64;
        self.energies.push(e);
        let lufs = |n: usize| {
            let k = self.energies.len();
            let w = &self.energies[k.saturating_sub(n)..];
            let m = w.iter().sum::<f64>() / w.len() as f64;
            if m > 0.0 { (-0.691 + 10.0 * m.log10()) as f32 } else { -120.0 }
        };
        let (m, s) = (lufs(4), lufs(30));
        self.out.momentary.push(m);
        self.out.short.push(s);
        self.out.peak.push(if self.seg_peak > 0.0 { 20.0 * self.seg_peak.log10() } else { -120.0 });
        self.seg_n = 0;
        self.seg_e = 0.0;
        self.seg_peak = 0.0;
        self.spectra(m);
    }

    /// The step's spectra: brightness, change, width and tuning.
    fn spectra(&mut self, momentary: f32) {
        let t = self.out.momentary.len() as f32 * STEP;
        let take = |h: &[f32], w: &[f32], at: usize| -> Vec<Complex<f32>> {
            (0..N).map(|i| Complex::new(h[(at + i) % N] * w[i], 0.0)).collect()
        };
        let mut l = take(&self.hist[0], &self.window, self.at);
        self.fft.process(&mut l);
        let r = if self.ch >= 2 {
            let mut r = take(&self.hist[1], &self.window, self.at);
            self.fft.process(&mut r);
            r
        } else {
            l.clone()
        };
        let hz = self.rate as f32 / N as f32;
        let half = N / 2;
        let mag: Vec<f32> = (0..half).map(|k| ((l[k] + r[k]) * 0.5).norm()).collect();
        let lo = (20.0 / hz).ceil() as usize;
        let total: f32 = mag[lo..].iter().sum();
        // Weighted by power: the window's far leakage, spread thin over the
        // whole band, would otherwise pull a pure tone's centroid upward.
        let power: f32 = mag[lo..].iter().map(|m| m * m).sum();
        self.out.centroid.push(if power > 0.0 {
            mag[lo..].iter().enumerate().map(|(i, m)| (i + lo) as f32 * hz * m * m).sum::<f32>() / power
        } else {
            0.0
        });
        let flux = if self.prev_mag.len() == half && total > 0.0 {
            mag.iter().zip(&self.prev_mag).map(|(a, b)| (a - b).max(0.0)).sum::<f32>() / total
        } else {
            0.0
        };
        self.out.flux.push(flux.min(1.0));
        if self.ch >= 2 {
            let mut row = [f32::NAN; 8];
            let all: f64 = (0..half).map(|k| f64::from(l[k].norm_sqr() + r[k].norm_sqr())).sum();
            for (b, &(f0, f1)) in WIDTH_BANDS.iter().enumerate() {
                let (k0, k1) = ((f0 / hz) as usize, ((f1 / hz) as usize).min(half));
                let (mut x, mut el, mut er) = (0.0f64, 0.0f64, 0.0f64);
                for k in k0..k1 {
                    x += f64::from((l[k] * r[k].conj()).re);
                    el += f64::from(l[k].norm_sqr());
                    er += f64::from(r[k].norm_sqr());
                }
                // Silent octaves (60 dB under the whole) say nothing about width.
                if el + er > all * 1e-6 && el > 0.0 && er > 0.0 {
                    row[b] = (x / (el * er).sqrt()) as f32;
                }
            }
            self.out.width.push(row);
        }
        if momentary > -50.0 {
            self.tune(&mag, hz);
        }
        if t - self.win_start >= 30.0 {
            self.close_window(t);
        }
        self.prev_mag = mag;
    }

    /// Spectral peaks from 100 Hz to 2 kHz, placed between bins, voted into
    /// a histogram of cents from the 440 Hz grid by their strength.
    fn tune(&mut self, mag: &[f32], hz: f32) {
        let (k0, k1) = ((100.0 / hz) as usize, (2000.0 / hz) as usize);
        let top = mag[k0..k1].iter().copied().fold(0.0f32, f32::max);
        if top <= 0.0 {
            return;
        }
        for k in k0.max(1)..k1 {
            let (a, b, c) = (mag[k - 1], mag[k], mag[k + 1]);
            if b < top * 0.1 || b <= a || b < c {
                continue;
            }
            let (la, lb, lc) = (a.max(1e-12).ln(), b.ln(), c.max(1e-12).ln());
            let d = 0.5 * (la - lc) / (la - 2.0 * lb + lc);
            let f = (k as f32 + d.clamp(-0.5, 0.5)) * hz;
            let cents = 1200.0 * (f / 440.0).log2();
            let dev = cents - 100.0 * (cents / 100.0).round();
            let bin = ((dev + 50.0).floor() as i32).rem_euclid(100) as usize;
            self.tune_all[bin] += f64::from(b);
            self.tune_win[bin] += f64::from(b);
        }
    }

    fn close_window(&mut self, t: f32) {
        if let Some(c) = centre(&self.tune_win) {
            self.out.drift.push((self.win_start, c));
        }
        self.tune_win = [0.0; 100];
        self.win_start = t;
    }

    pub fn finish(mut self) -> Lanes {
        if self.seg_n > self.seg_len / 2 {
            self.seg_len = self.seg_n;
            self.step();
        }
        let t = self.out.momentary.len() as f32 * STEP;
        if t - self.win_start >= 10.0 {
            self.close_window(t);
        }
        self.out.a4 = centre(&self.tune_all).map(|c| 440.0 * 2f32.powf(c / 1200.0));
        self.out
    }
}

/// The histogram's peak in cents (−50…50), refined by the weighted mean of
/// its neighbours on the circle; None without enough evidence.
fn centre(h: &[f64; 100]) -> Option<f32> {
    let total: f64 = h.iter().sum();
    if total <= 0.0 {
        return None;
    }
    let smooth = |i: usize| (0..7).map(|d| h[(i + 100 + d - 3) % 100]).sum::<f64>();
    let peak = (0..100).max_by(|&a, &b| smooth(a).total_cmp(&smooth(b)))?;
    let (mut w, mut s) = (0.0, 0.0);
    for d in -6i32..=6 {
        let v = h[((peak as i32 + d).rem_euclid(100)) as usize];
        w += v;
        s += v * f64::from(d);
    }
    Some(peak as f32 - 50.0 + 0.5 + (s / w) as f32)
}

/// The lanes of a file, in one decode.
pub fn analyze(path: &Path, cancel: &AtomicBool, progress: &AtomicU32) -> Result<Lanes, String> {
    let mut b: Option<Builder> = None;
    crate::measure::each_block(path, cancel, progress, |rate, ch, s| {
        b.get_or_insert_with(|| Builder::new(rate, ch)).push(s);
    })?;
    b.map(Builder::finish).ok_or_else(|| "no audio in the file".into())
}

impl Lanes {
    /// About what the lanes hold in memory: what their vectors have
    /// allocated (capacity, spare room included), not just their numbers.
    pub fn bytes(&self) -> usize {
        std::mem::size_of::<Lanes>()
            + 4 * (self.momentary.capacity() + self.short.capacity() + self.peak.capacity() + self.centroid.capacity() + self.flux.capacity())
            + 32 * self.width.capacity()
            + 8 * self.drift.capacity()
    }
}

// ponytail: 32 songs or 32 MiB of lanes (about 125 KB for four minutes) in
// memory; behind them, a file per song beside the chords (see `encode`).
const MEMO_ITEMS: usize = 32;
const MEMO_BYTES: usize = 32 << 20;

/// Lanes already worked out, least recently used first.
struct Memo {
    items: VecDeque<(SourceSnapshot, Arc<Lanes>)>,
    max_items: usize,
    max_bytes: usize,
}

impl Memo {
    const fn new(max_items: usize, max_bytes: usize) -> Self {
        Memo { items: VecDeque::new(), max_items, max_bytes }
    }

    fn get(&mut self, k: &SourceSnapshot) -> Option<Arc<Lanes>> {
        let pos = self.items.iter().position(|(ek, _)| ek == k)?;
        let e = self.items.remove(pos)?;
        let v = e.1.clone();
        self.items.push_back(e);
        Some(v)
    }

    fn bytes(&self) -> usize {
        self.items.iter().map(|(_, l)| l.bytes()).sum()
    }

    /// Keep `v` as the newest; one too big for the whole memo is not kept.
    fn put(&mut self, k: SourceSnapshot, v: Arc<Lanes>) {
        self.items.retain(|(ek, _)| *ek != k);
        if v.bytes() > self.max_bytes {
            return;
        }
        self.items.push_back((k, v));
        while self.items.len() > self.max_items || self.bytes() > self.max_bytes {
            self.items.pop_front();
        }
    }
}

fn memo() -> &'static Mutex<Memo> {
    static MEMO: OnceLock<Mutex<Memo>> = OnceLock::new();
    MEMO.get_or_init(|| Mutex::new(Memo::new(MEMO_ITEMS, MEMO_BYTES)))
}

/// As `analyze`, but a file seen before and unchanged since (same
/// `SourceSnapshot`) is not decoded again: from memory, else from its file
/// beside the chords' cache. Only kept when the file is the same before and
/// after the decode; errors and cancelled runs are not kept.
/// Reads the file to snapshot it, so call it off the UI thread.
pub fn analyze_cached(path: &Path, cancel: &AtomicBool) -> Result<Arc<Lanes>, String> {
    let progress = AtomicU32::new(0);
    let Ok(before) = SourceSnapshot::of_path_bytes(path) else {
        return analyze(path, cancel, &progress).map(Arc::new);
    };
    if let Some(l) = memo().lock().unwrap_or_else(|e| e.into_inner()).get(&before) {
        return Ok(l);
    }
    let cache = crate::moosik_dir().join("cache").join("chords");
    let file = cache.join(format!("{:016x}.lanes1.bin", crate::chords::file_key(&before)));
    if let Some(l) = std::fs::read(&file).ok().and_then(|b| decode(&b, &before)) {
        let l = Arc::new(l);
        memo().lock().unwrap_or_else(|e| e.into_inner()).put(before, l.clone());
        return Ok(l);
    }
    let l = Arc::new(analyze(path, cancel, &progress)?);
    if !cancel.load(Ordering::Relaxed) && SourceSnapshot::of_path_bytes(path).is_ok_and(|after| after == before) {
        let _ = std::fs::create_dir_all(&cache);
        let _ = crate::write_atomic(&file, encode(&l, &before));
        memo().lock().unwrap_or_else(|e| e.into_inner()).put(before, l.clone());
    }
    Ok(l)
}

const MAGIC: &[u8; 4] = b"MLAN";
const VERSION: u32 = 1;

/// The lanes on disk: magic, version, the source's key, size and modified
/// time, the eight lengths, then every f32 as it is (little-endian), so a
/// read gives back exactly what was worked out, NaNs and all.
fn encode(l: &Lanes, src: &SourceSnapshot) -> Vec<u8> {
    let mut b = Vec::with_capacity(l.bytes());
    b.extend(MAGIC);
    b.extend(VERSION.to_le_bytes());
    b.extend(crate::chords::file_key(src).to_le_bytes());
    b.extend(src.size.to_le_bytes());
    b.extend(src.mtime_ns.to_le_bytes());
    let plain = [&l.momentary, &l.short, &l.peak, &l.centroid, &l.flux];
    for v in plain {
        b.extend((v.len() as u32).to_le_bytes());
    }
    b.extend((l.width.len() as u32).to_le_bytes());
    b.extend((l.drift.len() as u32).to_le_bytes());
    b.extend(u32::from(l.a4.is_some()).to_le_bytes());
    let floats = plain.into_iter().flatten()
        .chain(l.width.iter().flatten())
        .chain(l.drift.iter().flat_map(|(a, c)| [a, c]))
        .chain(l.a4.as_ref());
    for x in floats {
        b.extend(x.to_le_bytes());
    }
    b
}

/// The next `n` bytes of `b` from `at`, if there are that many.
fn take<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Option<&'a [u8]> {
    let s = b.get(*at..at.checked_add(n)?)?;
    *at += n;
    Some(s)
}

/// `encode` read back; `None` for another version, another source, or a
/// file of the wrong size.
fn decode(b: &[u8], src: &SourceSnapshot) -> Option<Lanes> {
    let mut at = 0;
    let mut take = |n: usize| take(b, &mut at, n);
    if take(4)? != &MAGIC[..] || take(4)? != &VERSION.to_le_bytes()[..]
        || take(8)? != &crate::chords::file_key(src).to_le_bytes()[..]
        || take(8)? != &src.size.to_le_bytes()[..] || take(16)? != &src.mtime_ns.to_le_bytes()[..]
    {
        return None;
    }
    let mut n = [0usize; 8];
    for x in &mut n {
        *x = u32::from_le_bytes(take(4)?.try_into().ok()?) as usize;
    }
    if n[7] > 1 {
        return None;
    }
    let total = n[..5].iter().sum::<usize>() + 8 * n[5] + 2 * n[6] + n[7];
    let rest = take(total.checked_mul(4)?)?;
    if rest.len() != b.len() - (4 + 4 + 8 + 8 + 16 + 4 * 8) {
        return None;
    }
    let mut f = rest.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    let mut vec = |k: usize| f.by_ref().take(k).collect::<Vec<f32>>();
    let (momentary, short, peak, centroid, flux) = (vec(n[0]), vec(n[1]), vec(n[2]), vec(n[3]), vec(n[4]));
    let width = vec(8 * n[5]).chunks_exact(8).map(|c| <[f32; 8]>::try_from(c).unwrap()).collect();
    let drift = vec(2 * n[6]).chunks_exact(2).map(|c| (c[0], c[1])).collect();
    let a4 = vec(n[7]).first().copied();
    Some(Lanes { momentary, short, peak, centroid, flux, width, a4, drift })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(freqs: &[(f32, f32)], rate: u32, secs: f32, right_sign: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = i as f32 / rate as f32;
            let x: f32 = freqs.iter().map(|&(f, a)| a * (std::f32::consts::TAU * f * t).sin()).sum();
            out.push(x);
            out.push(x * right_sign);
        }
        out
    }

    fn lanes(s: &[f32], rate: u32) -> Lanes {
        let mut b = Builder::new(rate, 2);
        for c in s.chunks(4096) {
            b.push(c);
        }
        b.finish()
    }

    #[test]
    fn a_steady_1k_tone_reads_its_loudness_peak_and_brightness() {
        // −20 dBFS in both channels: −20 LUFS (BS.1770's 1 kHz reference).
        let a = 10f32.powf(-20.0 / 20.0);
        let l = lanes(&tone(&[(1000.0, a)], 48_000, 6.0, 1.0), 48_000);
        assert_eq!(l.momentary.len(), 60);
        let m = l.momentary[30];
        assert!((m + 20.0).abs() < 0.2, "momentary {m}");
        assert!((l.short[59] + 20.0).abs() < 0.2, "short {}", l.short[59]);
        assert!((l.peak[30] + 20.0).abs() < 0.1, "peak {}", l.peak[30]);
        assert!((l.centroid[30] - 1000.0).abs() < 30.0, "centroid {}", l.centroid[30]);
        assert!(l.flux[30] < 0.05, "a steady tone barely changes: {}", l.flux[30]);
    }

    #[test]
    fn width_tells_mono_from_opposite_and_leaves_silent_octaves_out() {
        let same = lanes(&tone(&[(1000.0, 0.3)], 48_000, 2.0, 1.0), 48_000);
        let flip = lanes(&tone(&[(1000.0, 0.3)], 48_000, 2.0, -1.0), 48_000);
        let band = WIDTH_BANDS.iter().position(|&(a, b)| (a..b).contains(&1000.0)).unwrap();
        assert!(same.width[15][band] > 0.99);
        assert!(flip.width[15][band] < -0.99);
        assert!(same.width[15][0].is_nan(), "nothing at 50–100 Hz");
    }

    #[test]
    fn lanes_on_disk_read_back_bit_for_bit_and_a_cut_file_is_refused() {
        let l = Lanes {
            momentary: vec![-20.0, -19.5], short: vec![-21.0], peak: vec![-1.0, f32::NEG_INFINITY, -3.0],
            centroid: vec![1000.0], flux: vec![], width: vec![[f32::NAN, 0.5, -1.0, 1.0, 0.0, 0.25, 0.75, -0.5]; 2],
            a4: Some(441.5), drift: vec![(0.0, 5.0), (30.0, 6.5)],
        };
        let src = SourceSnapshot { path: "x.flac".into(), size: 123, mtime_ns: 456, sample: Default::default(), decode: None };
        let b = encode(&l, &src);
        let back = decode(&b, &src).expect("read back");
        let bits = |l: &Lanes| -> Vec<u32> {
            [&l.momentary, &l.short, &l.peak, &l.centroid, &l.flux].into_iter().flatten()
                .chain(l.width.iter().flatten()).chain(l.drift.iter().flat_map(|(a, c)| [a, c])).chain(l.a4.as_ref())
                .map(|x| x.to_bits()).collect()
        };
        assert_eq!(bits(&back), bits(&l));
        assert_eq!((back.width.len(), back.drift.len(), back.a4.is_some()), (2, 2, true));
        assert!(decode(&b[..b.len() - 1], &src).is_none(), "truncated");
        assert!(decode(&b[..20], &src).is_none(), "header only");
        assert!(decode(&b, &SourceSnapshot { size: 124, ..src.clone() }).is_none(), "another source");
    }

    #[test]
    fn the_tuning_is_found_off_440() {
        // An A-major chord tuned to A4 = 443 Hz, 40 seconds.
        let a4 = 443.0f32;
        let f = |semis: f32| a4 * 2f32.powf(semis / 12.0);
        let l = lanes(&tone(&[(f(0.0), 0.2), (f(4.0), 0.15), (f(7.0), 0.15), (f(-12.0), 0.2)], 44_100, 40.0, 1.0), 44_100);
        let got = l.a4.expect("tuned");
        assert!((got - a4).abs() < 0.6, "A4 {got}");
        assert!(!l.drift.is_empty());
        assert!(l.drift.iter().all(|&(_, c)| (c - 1200.0 * (a4 / 440.0).log2()).abs() < 3.0), "{:?}", l.drift);
    }

    fn snap(name: &str) -> SourceSnapshot {
        SourceSnapshot { path: name.into(), size: 0, mtime_ns: 0, sample: [0; 32], decode: None }
    }

    fn sized(steps: usize) -> Arc<Lanes> {
        Arc::new(Lanes { momentary: vec![0.0; steps], ..Default::default() })
    }

    #[test]
    fn bytes_counts_the_numbers_held() {
        let l = Lanes {
            momentary: vec![0.0; 10], short: vec![0.0; 10], peak: vec![0.0; 10], centroid: vec![0.0; 10], flux: vec![0.0; 10],
            width: vec![[0.0; 8]; 10], a4: Some(440.0), drift: vec![(0.0, 0.0); 3],
        };
        assert_eq!(l.bytes(), std::mem::size_of::<Lanes>() + 4 * 50 + 32 * 10 + 8 * 3);
    }

    #[test]
    fn a_hit_becomes_the_newest() {
        let mut m = Memo::new(2, usize::MAX);
        m.put(snap("a"), sized(1));
        m.put(snap("b"), sized(1));
        assert!(m.get(&snap("a")).is_some());
        m.put(snap("c"), sized(1));
        assert!(m.get(&snap("b")).is_none(), "b was the oldest");
        assert!(m.get(&snap("a")).is_some() && m.get(&snap("c")).is_some());
    }

    #[test]
    fn the_33rd_song_drops_the_oldest() {
        let mut m = Memo::new(MEMO_ITEMS, MEMO_BYTES);
        for i in 0..=MEMO_ITEMS {
            m.put(snap(&i.to_string()), sized(1));
        }
        assert_eq!(m.items.len(), MEMO_ITEMS);
        assert!(m.get(&snap("0")).is_none());
        assert!(m.get(&snap("1")).is_some());
    }

    #[test]
    fn the_byte_bound_drops_the_oldest_and_refuses_one_too_big() {
        let one = sized(100).bytes();
        let mut m = Memo::new(32, one * 2);
        m.put(snap("a"), sized(100));
        m.put(snap("b"), sized(100));
        m.put(snap("c"), sized(100));
        assert!(m.get(&snap("a")).is_none());
        assert_eq!(m.items.len(), 2);
        assert!(m.bytes() <= one * 2);
        m.put(snap("big"), sized(1000));
        assert!(m.get(&snap("big")).is_none());
        assert_eq!(m.items.len(), 2, "the others stay");
    }

    #[test]
    fn a_file_that_is_not_audio_is_an_error_and_not_kept() {
        let dir = std::env::temp_dir().join(format!("moosik-lanes-memo-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("noise.flac");
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        let bytes: Vec<u8> = (0..4096).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x as u8 }).collect();
        std::fs::write(&path, bytes).unwrap();
        let r = analyze_cached(&path, &AtomicBool::new(false));
        let kept = memo().lock().unwrap_or_else(|e| e.into_inner()).items.iter().any(|(k, _)| k.path == path);
        let _ = std::fs::remove_dir_all(&dir);
        assert!(r.is_err());
        assert!(!kept);
    }

    #[test]
    fn silence_has_no_tuning() {
        let l = lanes(&vec![0.0; 48_000 * 4], 48_000);
        assert_eq!(l.a4, None);
        assert!(l.momentary.iter().all(|&m| m <= -120.0));
    }
}
