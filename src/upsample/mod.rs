//! Upsampling with proven bounds (1.6.3; see notes-163-upsampling\SPEC.md).
//!
//! A rate F becomes F·L/M through a prototype FIR h at L·F, evaluated in
//! polyphase form: output m is Σ_j h[p + jL]·x[q − j] with s = m·M + c,
//! p = s mod L, q = (s − p)/L, c the filter's centre. Every output depends
//! on a fixed, finite set of inputs, summed in a fixed order, so a stream
//! cut anywhere, or started after a seek, gives the same bits as the whole
//! file at once (SPEC T7).
//!
//! A filter is only used once its certificate, computed here on these
//! very coefficients, proves the passband and stopband (SPEC T1, T2).

pub mod certify;
pub mod design;
pub mod export;
pub mod play;
pub mod ui;
#[cfg(test)]
mod tests;

use certify::Certificate;

/// Passband flatness proven: ±1.2·10⁻⁵ (within ±0.000105 dB).
pub const PASS_DEV: f64 = 1.2e-5;
/// Stopband proven: 150 dB down.
pub const STOP_DB: f64 = 150.0;

/// 10^(−150/20), rounded down (0x3e60fa3389d6eb40 < 10^−7.5): a constant,
/// so no library function stands under the threshold.
pub fn stop_gain() -> f64 {
    f64::from_bits(0x3e60_fa33_89d6_eb40)
}

/// What happens around the input's Nyquist frequency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Keep {
    /// Stopband from F/2: no image of anything survives (SPEC mode S).
    Stopband,
    /// Every output that falls on an input's time is that input, bit for
    /// bit, as decoded (SPEC T4, mode K): every input at ×2, ×4, ×8; at
    /// L/M with M > 1, one input in every M (147 at 44.1 to 48 kHz). The
    /// transition is centred on F/2.
    Originals,
    /// Apodizing: the stopband starts where the source's own anti-alias
    /// filter may begin to roll off (0.4535·F), 150 dB down from there; the
    /// passband ends at 0.43·F. What that filter left between 0.4535·F and
    /// F/2, ringing included, goes; the source's filter itself is unknown.
    Apodizing,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Symmetric taps: every frequency delayed alike (SPEC T3a).
    Linear,
    /// Its zeros proven within 1/(1 − 2⁻¹⁴) ≈ 1 + 2⁻¹⁴ of the origin (SPEC T3b): its
    /// energy comes after a transient, very little before.
    Minimum,
}

/// Minimum phase is proven up to radius 1/s with s = 1 − 2⁻¹⁴ (exact in
/// binary, so its powers are products of one exact factor): no zero at
/// |z| ≥ 1/(1 − 2⁻¹⁴) ≈ 1 + 2⁻¹⁴. A 150 dB stopband's nulls put zeros
/// within about 10⁻⁵ of the unit circle; the radius leaves room to prove
/// it on a grid that fits. A zero between 1 and that radius is not ruled
/// out, so this is minimum phase to within 2⁻¹⁴.
pub const MIN_PHASE_S: f64 = 1.0 - 1.0 / (1u64 << 14) as f64;

/// The rates Moosik upsamples from and to. Only these: every pair's filter
/// length, and so its memory, is known and bounded, and an odd rate from
/// a damaged header simply plays as before.
pub const FROM_RATES: [u32; 12] = [8_000, 11_025, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000, 88_200, 96_000, 176_400, 192_000];
pub const TO_RATES: [u32; 7] = [48_000, 88_200, 96_000, 176_400, 192_000, 352_800, 384_000];

/// From `from` Hz to `from`·l/m Hz, l/m in lowest terms and above 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Rates {
    pub from: u32,
    pub l: u32,
    pub m: u32,
}

impl Rates {
    /// Some only for a supported pair, upwards, at most ×8.
    pub fn new(from: u32, to: u32) -> Option<Rates> {
        if !(FROM_RATES.contains(&from) && TO_RATES.contains(&to) && to > from && u64::from(to) <= 8 * u64::from(from)) {
            return None;
        }
        let g = gcd(from, to);
        let r = Rates { from, l: to / g, m: from / g };
        // And only where the two main modes' filters fit the proofs' bound
        // on taps (some odd pairs, 11.025 → 48 kHz among them, need far more).
        (r.fits(Keep::Stopband) && r.fits(Keep::Originals)).then_some(r)
    }

    /// Whether this mode's filter fits the proofs' bound on taps. Apodizing,
    /// the narrowest transition, does not at every supported pair.
    pub fn fits(&self, keep: Keep) -> bool {
        let (wp, ws) = self.band_edges(keep);
        design::kaiser_length(STOP_DB + 6.0, ws - wp) <= certify::MAX_TAPS
    }

    /// Whether the minimum-phase filter certifies here (Stopband only).
    /// Measured over every supported pair (notes-163-upsampling,
    /// min-phase-survey.txt). Elsewhere, 44.1 → 48 and → 96 kHz among them,
    /// the filter itself is close (1.4·10⁻⁷ measured at 44.1 → 48), but the
    /// certificate's bound at its largest grid stays above 1.2·10⁻⁵ at every
    /// length (min-phase-why.rs): not proven, so not offered, and finding
    /// that out costs a build up to 90 s.
    pub fn min_phase_proven(&self) -> bool {
        const PAIRS: [(u32, u32); 12] = [
            (24_000, 48_000),
            (44_100, 88_200),
            (48_000, 96_000),
            (48_000, 192_000),
            (88_200, 176_400),
            (88_200, 352_800),
            (96_000, 192_000),
            (96_000, 384_000),
            (176_400, 192_000),
            (176_400, 352_800),
            (192_000, 352_800),
            (192_000, 384_000),
        ];
        PAIRS.contains(&(self.from, self.to()))
    }

    pub fn to(&self) -> u32 {
        (u64::from(self.from) * u64::from(self.l) / u64::from(self.m)) as u32
    }

    /// The passband's top: 20 kHz, or 0.4535·F for a rate under 44.1 kHz.
    pub fn pass_hz(&self) -> f64 {
        20_000f64.min(0.4535 * f64::from(self.from))
    }

    /// The band edges (ωp, ωs) in radians at L·F.
    pub fn band_edges(&self, keep: Keep) -> (f64, f64) {
        let f = f64::from(self.from);
        let fp = if keep == Keep::Apodizing { 20_000f64.min(0.43 * f) } else { self.pass_hz() };
        let fs = match keep {
            Keep::Stopband => f / 2.0,
            Keep::Originals => f - fp,
            Keep::Apodizing => 0.4535 * f,
        };
        let r = f * f64::from(self.l);
        (2.0 * std::f64::consts::PI * fp / r, 2.0 * std::f64::consts::PI * fs / r)
    }
}

/// The cache's line format. A line only says which length certified last
/// time; the certificate is always computed again on the taps it gives.
const CERT_VERSION: &str = "uplen2";

/// One read-modify-write of the cache file at a time in this process.
static CACHE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// One filter built at a time in this process, for playback and export
/// alike: each certificate grid can hold some 0.6 GB.
static BUILDING: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// A certified filter, ready to run.
pub struct Filter {
    pub rates: Rates,
    pub keep: Keep,
    pub phase: Phase,
    pub taps: Vec<f64>,
    pub cert: Certificate,
    /// Per phase p: (j, h[p + jL]) for the taps that are not exactly zero.
    phases: Vec<Vec<(u32, f64)>>,
    centre: u64,
}

/// Never set: for callers with nothing to cancel.
pub static NEVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

impl Filter {
    /// Design, certify, lengthen until certified. None if it never is
    /// within a sane length (nothing uncertified is ever returned).
    #[cfg(test)]
    pub fn new(rates: Rates, keep: Keep) -> Option<Filter> {
        Filter::linear(rates, keep, None, &NEVER)
    }

    /// The lengths tried for a linear-phase filter: from Kaiser's estimate
    /// to three times it.
    fn linear_lengths(rates: Rates, keep: Keep) -> (usize, usize) {
        let (wp, ws) = rates.band_edges(keep);
        let start = design::kaiser_length(STOP_DB + 6.0, ws - wp);
        (start, (start * 3).min(certify::MAX_TAPS))
    }

    /// As `new`, trying `hint` first when it is a length the search could
    /// reach itself; stops early, with None, when `cancel` is set.
    fn linear(rates: Rates, keep: Keep, hint: Option<usize>, cancel: &std::sync::atomic::AtomicBool) -> Option<Filter> {
        let (wp, ws) = rates.band_edges(keep);
        let beta = design::kaiser_beta(STOP_DB + 6.0);
        let (start, most) = Filter::linear_lengths(rates, keep);
        let try_len = |n: usize| {
            let taps = design::kaiser_sinc(&rates, keep, n, beta);
            let cert = certify::certify_until(&taps, rates.l, wp, ws, PASS_DEV, stop_gain(), cancel);
            cert.ok.then(|| {
                let centre = (taps.len() as u64 - 1) / 2;
                Filter::from_taps(rates, keep, taps, cert, centre, Phase::Linear)
            })
        };
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        if let Some(n) = hint.filter(|&n| n % 2 == 1 && (start..=most).contains(&n))
            && let Some(f) = try_len(n)
        {
            return Some(f);
        }
        let mut n = start | 1;
        while n <= most {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            if let Some(f) = try_len(n) {
                return Some(f);
            }
            n = (n + n / 25 + 2) | 1;
        }
        None
    }

    /// The minimum-phase filter (stopband mode only: the originals'
    /// zeros do not survive the change of phase). From the certified
    /// linear-phase one; its bands certified again on its own taps and its
    /// zeros proven within radius 1/`MIN_PHASE_S` (SPEC T3b).
    /// Apodizing is not offered in minimum phase: its narrower transition
    /// needs a certificate grid past 2²⁴ (over 1.5 GB) to prove the
    /// passband; at 2²⁴ the bound stalls at 1.8·10⁻⁵.
    #[cfg(test)]
    pub fn minimum_phase(rates: Rates, keep: Keep) -> Option<Filter> {
        let lin = Filter::new(rates, keep)?;
        Filter::minimum_from(&lin, None, &NEVER)
    }

    fn minimum_from(lin: &Filter, hint: Option<usize>, cancel: &std::sync::atomic::AtomicBool) -> Option<Filter> {
        let (rates, keep) = (lin.rates, lin.keep);
        if keep != Keep::Stopband || lin.phase != Phase::Linear {
            return None;
        }
        let (wp, ws) = rates.band_edges(keep);
        let most = (lin.taps.len() * 2).min(certify::MAX_TAPS);
        let try_len = |n: usize| {
            let taps = design::minimum_phase(&lin.taps, rates.l, n);
            // Expanded about the low frequencies' delay, where the passband's
            // phase turns least.
            let mid = centre_of(&taps, Phase::Minimum)? as f64;
            let cert = certify::certify_at(&taps, mid, rates.l, wp, ws, PASS_DEV, stop_gain(), cancel);
            let wind = if cert.ok { certify::winding_until(&taps, MIN_PHASE_S, cancel) } else { None };
            #[cfg(test)]
            println!("minimum phase n={n}: passband ±{:.2e}, stopband {:.1} dB, winding {wind:?}", cert.pass, cert.stop_db());
            // Aligned on the low frequencies' delay, so it sits in time
            // where the linear-phase one does, give or take a fraction.
            (cert.ok && wind == Some(0)).then(|| Filter::from_taps(rates, keep, taps, cert, mid as u64, Phase::Minimum))
        };
        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        if let Some(n) = hint.filter(|&n| (lin.taps.len()..=most).contains(&n))
            && let Some(f) = try_len(n)
        {
            return Some(f);
        }
        let mut n = lin.taps.len();
        while n <= most {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            if let Some(f) = try_len(n) {
                return Some(f);
            }
            n = (n + n / 8 + 2) | 1;
        }
        None
    }

    /// The filter for these choices, certified now on its own taps. The
    /// cache only remembers which length certified before, so the search
    /// can start there: a cache line can save time, never vouch for
    /// anything. None for a combination not offered (minimum phase is
    /// proven for `Keep::Stopband` only), or when cancelled.
    pub fn build(rates: Rates, keep: Keep, phase: Phase, cache: Option<&std::path::Path>, cancel: &std::sync::atomic::AtomicBool) -> Option<Filter> {
        if phase == Phase::Minimum && (keep != Keep::Stopband || !rates.min_phase_proven()) {
            return None;
        }
        // Wait for any other build, still answering a cancel meanwhile.
        let _one = loop {
            if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                return None;
            }
            match BUILDING.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::Poisoned(p)) => break p.into_inner(),
                Err(std::sync::TryLockError::WouldBlock) => std::thread::sleep(std::time::Duration::from_millis(50)),
            }
        };
        let file = cache.map(|d| d.join("upsample-certificates.txt"));
        let key = |p: Phase| format!("{CERT_VERSION} {} {} {} {keep:?} {p:?} ", rates.from, rates.l, rates.m);
        let hint = |p: Phase| -> Option<usize> {
            let text = std::fs::read_to_string(file.as_ref()?).ok()?;
            let k = key(p);
            text.lines().find_map(|l| l.strip_prefix(k.as_str())?.trim().parse().ok())
        };
        let lin = Filter::linear(rates, keep, hint(Phase::Linear), cancel)?;
        Filter::remember(file.as_deref(), &key(Phase::Linear), lin.taps.len());
        if phase == Phase::Linear {
            return Some(lin);
        }
        let min = Filter::minimum_from(&lin, hint(Phase::Minimum), cancel)?;
        Filter::remember(file.as_deref(), &key(Phase::Minimum), min.taps.len());
        Some(min)
    }

    /// Notes the length that certified, keeping every other line. Written
    /// to a temporary file of this call's own and renamed over the cache,
    /// so a reader sees the old file or the new, never half of one.
    fn remember(file: Option<&std::path::Path>, key: &str, n: usize) {
        let Some(file) = file else { return };
        let Ok(_g) = CACHE_LOCK.lock() else { return };
        let text = std::fs::read_to_string(file).unwrap_or_default();
        let line = format!("{key}{n}");
        if text.lines().any(|l| l == line) {
            return;
        }
        let ours = format!("{CERT_VERSION} ");
        let mut body: String = text.lines().filter(|l| l.starts_with(&ours) && !l.starts_with(key)).map(|l| format!("{l}\n")).collect();
        body += &line;
        body.push('\n');
        if let Some(dir) = file.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let tmp = file.with_extension(format!("{}-{}.tmp", std::process::id(), SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        if std::fs::write(&tmp, body).is_err() || std::fs::rename(&tmp, file).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    }

    fn from_taps(rates: Rates, keep: Keep, taps: Vec<f64>, cert: Certificate, centre: u64, phase: Phase) -> Filter {
        let l = rates.l as usize;
        let phases = (0..l)
            .map(|p| taps.iter().enumerate().skip(p).step_by(l).enumerate().filter(|(_, (_, h))| **h != 0.0).map(|(j, (_, &h))| (j as u32, h)).collect())
            .collect();
        Filter { rates, keep, phase, taps, cert, phases, centre }
    }

    /// The input index q and the phase output `m` reads: it takes
    /// x[q − j] for its taps' j.
    pub fn locate(&self, m: u64) -> (i64, usize) {
        let s = m * u64::from(self.rates.m) + self.centre;
        let p = (s % u64::from(self.rates.l)) as usize;
        ((s / u64::from(self.rates.l)) as i64, p)
    }

    /// The most inputs any output reaches back over.
    pub fn reach(&self) -> i64 {
        self.phases.iter().filter_map(|t| t.last().map(|x| i64::from(x.0))).max().unwrap_or(0)
    }

    /// Output `m`, reading inputs through `x` (zero outside the signal).
    /// The sum starts from the first product itself, so a single tap of
    /// exactly 1 gives the input's own bits (SPEC T4).
    #[inline]
    pub fn output(&self, m: u64, x: impl Fn(i64) -> f64) -> f64 {
        let (q, p) = self.locate(m);
        let mut taps = self.phases[p].iter();
        let Some(&(j, h)) = taps.next() else { return 0.0 };
        let mut acc = h * x(q - i64::from(j));
        for &(j, h) in taps {
            acc += h * x(q - i64::from(j));
        }
        acc
    }

    /// As `output` at a located (q, p), reading x[i] = `live[i − base]`, zero
    /// outside it: the same products added in the same order, so the same
    /// bits. One wrapping index and one bounds check per tap (a negative
    /// offset wraps past any length, so reads as zero, as before).
    #[inline]
    fn output_from(&self, q: i64, p: usize, live: &[f64], base: i64) -> f64 {
        let qb = q - base;
        let x = |j: u32| live.get((qb - i64::from(j)) as usize).copied().unwrap_or(0.0);
        let mut taps = self.phases[p].iter();
        let Some(&(j, h)) = taps.next() else { return 0.0 };
        let mut acc = h * x(j);
        for &(j, h) in taps {
            acc += h * x(j);
        }
        acc
    }

    /// The most any output can be, for inputs within ±1: the largest sum
    /// of |taps| over one phase (plus its rounding). Between the samples a
    /// band-limited signal can rise above them; this bounds by how much.
    #[cfg(test)]
    pub fn overshoot(&self) -> f64 {
        let n = self.taps.len() as f64;
        self.phases.iter().map(|p| p.iter().map(|x| x.1.abs()).sum::<f64>()).fold(0.0, f64::max) * (1.0 + 2.0 * n * f64::EPSILON)
    }

    /// How many outputs `n` inputs give: every output time before the end.
    pub fn outputs_for(&self, n: u64) -> u64 {
        (n * u64::from(self.rates.l)).div_ceil(u64::from(self.rates.m))
    }

    /// The whole signal at once (the reference every stream must equal).
    #[cfg(test)]
    pub fn render(&self, x: &[f64]) -> Vec<f64> {
        let get = |i: i64| if i >= 0 && (i as usize) < x.len() { x[i as usize] } else { 0.0 };
        (0..self.outputs_for(x.len() as u64)).map(|m| self.output(m, get)).collect()
    }
}

/// A stream through a filter: inputs in any blocks, outputs as soon as
/// every input they read has arrived. Starts at output `first` (0, or
/// after a seek), fed from input `Stream::first_input(first)` on.
pub struct Stream<F: std::borrow::Borrow<Filter>> {
    f: F,
    /// Inputs from absolute index `base` on: `buf[start..]`, one slice, so
    /// a tap reads it by index. What lies before `start` has gone; it is
    /// moved out when it is at least as long as what lives (amortized one
    /// copy per input, no allocation once the buffer has grown).
    buf: Vec<f64>,
    start: usize,
    base: i64,
    next: u64,
    seen: i64,
    /// `f.reach()`, which scans every phase: once per stream, not per call.
    reach: i64,
}

impl<F: std::borrow::Borrow<Filter>> Stream<F> {
    /// The first input a stream starting at output `first` needs.
    pub fn first_input(f: &Filter, first: u64) -> i64 {
        (f.locate(first).0 - f.reach()).max(0)
    }

    pub fn new(f: F, first: u64) -> Stream<F> {
        let base = Stream::<F>::first_input(f.borrow(), first);
        let reach = f.borrow().reach();
        Stream { f, buf: Vec::new(), start: 0, base, next: first, seen: base, reach }
    }

    /// Playback feeds one sample per channel at a time.
    fn for_playback(f: F) -> Self {
        let mut stream = Self::new(f, 0);
        // Compact once the dead prefix is at least as long as the live suffix.
        stream.buf.reserve_exact(2 * stream.reach as usize + 1);
        stream
    }

    fn rewind(&mut self) {
        self.buf.clear();
        self.start = 0;
        self.base = 0;
        self.next = 0;
        self.seen = 0;
    }

    fn copy_history_from(&mut self, other: &Self) {
        self.buf.clear();
        self.buf.extend_from_slice(&other.buf[other.start..]);
        self.start = 0;
        self.base = other.base;
        self.next = other.next;
        self.seen = other.seen;
    }

    /// Feed the next inputs; outputs that are now complete go to `out`.
    pub fn push(&mut self, x: &[f64], out: &mut Vec<f64>) {
        if self.start > 0 && self.start >= self.buf.len() - self.start {
            self.buf.drain(..self.start);
            self.start = 0;
        }
        self.buf.extend_from_slice(x);
        self.seen += x.len() as i64;
        self.drain(out, None);
    }

    /// The input has ended at `total` samples: the rest, zero beyond it.
    pub fn finish(&mut self, total: u64, out: &mut Vec<f64>) {
        self.drain(out, Some(self.f.borrow().outputs_for(total)));
    }

    fn drain(&mut self, out: &mut Vec<f64>, end: Option<u64>) {
        let f = self.f.borrow();
        let reach = self.reach;
        let (mut next, mut base, mut start) = (self.next, self.base, self.start);
        let mut at = f.locate(next);
        loop {
            let (q, p) = at;
            match end {
                Some(e) if next >= e => break,
                None if q >= self.seen => break,
                _ => {}
            }
            out.push(f.output_from(q, p, &self.buf[start..], base));
            next += 1;
            at = f.locate(next);
            // Inputs no later output can read go (as many as there are).
            let keep_from = (at.0 - reach).max(base);
            let gone = (keep_from - base).min((self.buf.len() - start) as i64);
            start += gone as usize;
            base += gone;
        }
        (self.next, self.base, self.start) = (next, base, start);
    }
}

/// The stream as it was before it read its inputs from one slice: kept
/// only to prove the new one gives the same bits.
#[cfg(test)]
pub(crate) mod reference {
    use super::Filter;

    pub struct Stream<F: std::borrow::Borrow<Filter>> {
        f: F,
        /// Inputs from absolute index `base` on.
        buf: std::collections::VecDeque<f64>,
        base: i64,
        next: u64,
        seen: i64,
    }

    impl<F: std::borrow::Borrow<Filter>> Stream<F> {
        /// The first input a stream starting at output `first` needs.
        pub fn first_input(f: &Filter, first: u64) -> i64 {
            (f.locate(first).0 - f.reach()).max(0)
        }

        pub fn new(f: F, first: u64) -> Stream<F> {
            let base = Stream::<F>::first_input(f.borrow(), first);
            Stream { f, buf: Default::default(), base, next: first, seen: base }
        }

        fn get(&self, i: i64) -> f64 {
            if i < self.base { 0.0 } else { self.buf.get((i - self.base) as usize).copied().unwrap_or(0.0) }
        }

        /// Feed the next inputs; outputs that are now complete go to `out`.
        pub fn push(&mut self, x: &[f64], out: &mut Vec<f64>) {
            self.buf.extend(x);
            self.seen += x.len() as i64;
            self.drain(out, None);
        }

        /// The input has ended at `total` samples: the rest, zero beyond it.
        pub fn finish(&mut self, total: u64, out: &mut Vec<f64>) {
            self.drain(out, Some(self.f.borrow().outputs_for(total)));
        }

        fn drain(&mut self, out: &mut Vec<f64>, end: Option<u64>) {
            loop {
                let f = self.f.borrow();
                let (q, _) = f.locate(self.next);
                match end {
                    Some(e) if self.next >= e => break,
                    None if q >= self.seen => break,
                    _ => {}
                }
                let base = self.base;
                let v = f.output(self.next, |i| if i < base { 0.0 } else { self.get(i) });
                out.push(v);
                self.next += 1;
                // Inputs no later output can read go.
                let keep_from = (f.locate(self.next).0 - f.reach()).max(self.base);
                while self.base < keep_from && !self.buf.is_empty() {
                    self.buf.pop_front();
                    self.base += 1;
                }
            }
        }
    }
}

/// Where a filter's output time sits: the centre tap of a symmetric one,
/// the low frequencies' delay Σk·h/Σh (rounded) of a minimum-phase one.
/// None when that delay is not a tap (a sum that is not finite, or off
/// the end).
fn centre_of(taps: &[f64], phase: Phase) -> Option<u64> {
    let n = taps.len();
    match phase {
        Phase::Linear => (n % 2 == 1).then_some((n as u64 - 1) / 2),
        Phase::Minimum => {
            let dc: f64 = taps.iter().sum();
            let c = (taps.iter().enumerate().map(|(k, x)| k as f64 * x).sum::<f64>() / dc).round();
            (c.is_finite() && c >= 0.0 && c < n as f64).then_some(c as u64)
        }
    }
}
