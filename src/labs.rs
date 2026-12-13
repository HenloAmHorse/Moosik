//! Labs: audio prototypes for the shared output (never the bit-perfect path).
//!
//! `LabsSource` goes after `practice::Practice`, before the upsample wrap:
//! mono, stereo width, bass mono, balance, then loudness compensation, then a
//! lookahead limiter. Balance comes after the channel mixers so it still moves
//! the image when width is 0 or mono is on. With
//! every effect off it hands the inner samples on untouched, with the same
//! frame length, channels, rate and seek. Meters only read; they never change
//! a sample.
#![allow(dead_code)] // `LabsHandle::update` has no caller yet

use crate::spectrum::eq::{eq_biquad_coeffs, BandKind, Biquad, EqBand, KWeightFilter};
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

/// What the owner switched on. All off by default.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LabsSettings {
    pub limiter: bool,
    /// Limiter ceiling, dBFS (clamped to −24..0).
    pub limit_db: f32,
    pub mono: bool,
    /// −12..+12 dB, 0 = centre. Positive turns the left down (right louder).
    pub balance_db: f32,
    pub loudness_comp: bool,
    /// The playback volume (dB) the music is assumed mixed for; quieter than
    /// this gets bass/treble compensation.
    pub comp_ref_db: f32,
    /// Loudness and correlation meters (analysis only).
    pub meters: bool,
    pub width_on: bool,
    /// Stereo width 0..1.5: side (L−R)/2 times this. 1 = untouched, 0 = mono.
    /// Above 1 peaks can rise (at 1.5: L' = 1.25·L − 0.25·R, so up to +3.5 dB
    /// when L and R peak in opposite signs); no auto-gain, so turn the limiter
    /// on when widening.
    pub width: f32,
    /// Bass below `bass_mono_hz` summed to mono (headphones: no one-ear bass).
    pub bass_mono: bool,
    /// Bass mono crossover, 40..300 Hz.
    pub bass_mono_hz: f32,
    /// Tube colour (1.6.4): mostly second harmonic plus a little third, the
    /// third also rounding off the loudest peaks.
    pub tube: bool,
    /// 0..2. At 1 a −12 dBFS sine gets 1.5 % second harmonic; above 1 is
    /// more than a typical valve amp (still monotonic at 2).
    pub tube_warmth: f32,
    /// Early-digital colour (1.6.4): fewer bits, no dither.
    pub digital: bool,
    /// 6..16.
    pub digital_bits: f32,
}

impl Default for LabsSettings {
    fn default() -> Self {
        Self {
            limiter: false,
            limit_db: -0.3,
            mono: false,
            balance_db: 0.0,
            loudness_comp: false,
            comp_ref_db: 0.0,
            meters: false,
            width_on: false,
            width: 1.0,
            bass_mono: false,
            bass_mono_hz: 120.0,
            tube: false,
            tube_warmth: 0.5,
            digital: false,
            digital_bits: 12.0,
        }
    }
}

/// The latest meter values, for the UI.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeterReading {
    /// BS.1770 momentary loudness (400 ms), LUFS; −inf when silent/off.
    pub momentary_lufs: f32,
    /// BS.1770 short-term loudness (3 s), LUFS; −inf when silent/off.
    pub short_term_lufs: f32,
    /// Stereo correlation over ~300 ms, −1..1 (0 for mono or silence).
    pub correlation: f32,
}

/// Meter values as f32 bits, written by the audio thread, read lock-free.
struct MeterReadout {
    momentary: AtomicU32,
    short_term: AtomicU32,
    correlation: AtomicU32,
}

impl MeterReadout {
    fn new() -> Self {
        let r = Self { momentary: AtomicU32::new(0), short_term: AtomicU32::new(0), correlation: AtomicU32::new(0) };
        r.clear();
        r
    }
    fn clear(&self) {
        self.momentary.store(f32::NEG_INFINITY.to_bits(), Ordering::Relaxed);
        self.short_term.store(f32::NEG_INFINITY.to_bits(), Ordering::Relaxed);
        self.correlation.store(0f32.to_bits(), Ordering::Relaxed);
    }
}

type AmpCoefficients = [([f64; 3], [f64; 2]); 3];

struct PreparedLabs {
    settings: LabsSettings,
    colours: Vec<(u32, Weak<()>, AmpCoefficients)>,
}

impl PreparedLabs {
    fn prune(&mut self) {
        self.colours.retain(|(_, lease, _)| lease.strong_count() > 0);
    }

    fn colour(&self, rate: u32) -> AmpCoefficients {
        self.colours.iter().find(|(r, _, _)| *r == rate).expect("registered source rate").2
    }
}

struct Shared {
    settings: Mutex<PreparedLabs>,
    /// Bumped on every settings change, so the audio thread skips the lock
    /// when nothing changed.
    version: AtomicU64,
    /// Sink volume in dB (f32 bits). Fed by the app; read by loudness comp.
    volume_db: AtomicU32,
    meters: Arc<MeterReadout>,
    /// When the UI last showed the meters: `now_ms() + 1`, 0 = never.
    meters_touched: AtomicU64,
    /// The volume (dB bits) loudness comp has settled for, and the 1 ms
    /// delay line has played out since; NaN until a stream says so.
    comp_ack: AtomicU32,
    /// The limiter gain a track ended on (f64 bits) and when (`now_ms`), for
    /// the gapless track after it.
    carry_env: AtomicU64,
    carry_at: AtomicU64,
}

/// Meters keep running this long after the UI last showed them.
const METERS_LIVE_MS: u64 = 1500;

/// Milliseconds since the first call in this process.
fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// Shared between the UI and the audio thread (cheap to clone).
#[derive(Clone)]
pub struct LabsHandle(Arc<Shared>);

impl LabsHandle {
    pub fn new(settings: LabsSettings) -> Self {
        Self(Arc::new(Shared {
            settings: Mutex::new(PreparedLabs { settings, colours: Vec::new() }),
            version: AtomicU64::new(0),
            volume_db: AtomicU32::new(0f32.to_bits()),
            meters: Arc::new(MeterReadout::new()),
            meters_touched: AtomicU64::new(0),
            comp_ack: AtomicU32::new(f32::NAN.to_bits()),
            carry_env: AtomicU64::new(1f64.to_bits()),
            carry_at: AtomicU64::new(0),
        }))
    }
    pub fn settings(&self) -> LabsSettings {
        self.0.settings.lock().unwrap_or_else(|e| e.into_inner()).settings
    }
    pub fn set(&self, s: LabsSettings) {
        let mut g = self.0.settings.lock().unwrap_or_else(|e| e.into_inner());
        g.prune();
        if g.settings.tube_warmth.to_bits() != s.tube_warmth.to_bits() {
            for (rate, _, coefficients) in &mut g.colours {
                *coefficients = Colour::coefficients(warmth(s), *rate);
            }
        }
        g.settings = s;
        self.0.version.fetch_add(1, Ordering::AcqRel);
    }
    pub fn update(&self, f: impl FnOnce(&mut LabsSettings)) {
        let mut s = self.settings();
        f(&mut s);
        self.set(s);
    }
    /// The Sink volume in dB (0 = full; −inf = muted). Call on every volume change.
    pub fn set_volume_db(&self, db: f32) {
        self.0.volume_db.store(db.to_bits(), Ordering::Relaxed);
    }
    /// False while loudness comp still boosts for a lower volume than `db`:
    /// raising the Sink volume to `db` now could play the old boost above
    /// full scale. The app holds a volume rise until this is true.
    pub fn comp_ready_for(&self, db: f32) -> bool {
        if !self.settings().loudness_comp { return true; }
        let ack = f32::from_bits(self.0.comp_ack.load(Ordering::Relaxed));
        ack >= db - 0.01
    }
    /// Call on every frame the meters are drawn. The audio thread only
    /// measures while this was called within the last 1.5 s.
    pub fn touch_meters(&self) {
        self.0.meters_touched.store(now_ms() + 1, Ordering::Relaxed);
    }
    fn meters_wanted(&self) -> bool {
        let t = self.0.meters_touched.load(Ordering::Relaxed);
        t != 0 && (now_ms() + 1).saturating_sub(t) <= METERS_LIVE_MS
    }
    pub fn meters(&self) -> MeterReading {
        let m = &self.0.meters;
        MeterReading {
            momentary_lufs: f32::from_bits(m.momentary.load(Ordering::Relaxed)),
            short_term_lufs: f32::from_bits(m.short_term.load(Ordering::Relaxed)),
            correlation: f32::from_bits(m.correlation.load(Ordering::Relaxed)),
        }
    }
}

impl Default for LabsHandle {
    fn default() -> Self { Self::new(LabsSettings::default()) }
}

// ---------------------------------------------------------------------------
// Loudness compensation constants (ISO 226:2003, from its equation and table)
// ---------------------------------------------------------------------------
//
// SPL for equal loudness:     40 phon   80 phon   spacing (1 kHz: 40.0)
//   50 Hz (af .432, Lu −15.9, Tf 44.0)  77.8 dB   101.7 dB   23.9 dB
//   10 kHz (af .271, Lu −10.7, Tf 13.9) 54.3 dB    91.7 dB   37.5 dB
// Turning the level down by A dB loses (40 − spacing)/40 · A dB more there
// than at 1 kHz, so that is the boost per dB of attenuation:
/// Bass boost per dB below the reference: (40 − 23.9) / 40.
const K_LOW: f64 = 0.40;
/// Treble boost per dB below the reference: (40 − 37.5) / 40.
const K_HIGH: f64 = 0.064;
// ponytail: boosts capped at 12 / 6 dB; deeper attenuation gets no more.
const MAX_LOW_DB: f64 = 12.0;
const MAX_HIGH_DB: f64 = 6.0;
const LOW_HZ: f32 = 100.0;
const HIGH_HZ: f32 = 10_000.0;
/// RBJ shelf slope S (≤ 1: monotonic, no overshoot).
const SHELF_S: f32 = 0.7;

/// How often (samples) the audio thread looks at the settings.
const CHECK_EVERY: usize = 512;

/// A linear parameter ramp that lands exactly on its target.
#[derive(Clone, Copy, Debug)]
struct Ramp { cur: f64, target: f64, step: f64, left: u32 }

impl Ramp {
    fn at(v: f64) -> Self { Self { cur: v, target: v, step: 0.0, left: 0 } }
    fn set(&mut self, t: f64, frames: u32) {
        if t == self.target { return; }
        self.target = t;
        if frames == 0 {
            self.cur = t;
            self.left = 0;
        } else {
            self.left = frames;
            self.step = (t - self.cur) / frames as f64;
        }
    }
    fn tick(&mut self) -> f64 {
        if self.left > 0 {
            self.left -= 1;
            self.cur = if self.left == 0 { self.target } else { self.cur + self.step };
        }
        self.cur
    }
    fn settled_at(&self, v: f64) -> bool { self.left == 0 && self.cur == v }
}

// ---------------------------------------------------------------------------
// Colour: tube and early digital
// ---------------------------------------------------------------------------
//
// Tube: y = x + h2·x² − h3·x³. A polynomial makes only the 2nd and 3rd
// harmonics (no endless series to fold back past Nyquist), and with
// h2 ≤ 0.24, h3 ≤ 0.08 it stays monotonic over ±1. The x² term carries DC,
// so only it goes through a 5 Hz DC blocker; the music itself is untouched.
// Then the response a valve amp's output impedance (~2 Ω) and transformer
// leave on a typical two-way speaker: a bump at the woofer's resonance and
// the crossover's impedance peak, a little top end lost. At warmth 1:
// +1.5 dB at 60 Hz, +1 dB at 2.8 kHz, −1.2 dB shelf from 14 kHz. Generic,
// not any one amp or speaker.
// Digital: rounded to `q` steps with no dither, so the error follows the
// music (distortion) instead of being a steady hiss.
// Both mix in over 20 ms; settled off they are skipped, so off is exact.

struct Colour {
    tube: Ramp,
    h2: f64,
    h3: f64,
    /// DC blocker on the x² term, per channel: (last in, last out).
    dc: Vec<(f64, f64)>,
    dc_a: f64,
    /// The amp-on-speaker response per channel, and the warmth it is for.
    amp: Vec<[Biquad; 3]>,
    amp_w: f64,
    digital: Ramp,
    q: f64,
}

impl Colour {
    fn new(ch: usize, rate: u32) -> Self {
        Self {
            tube: Ramp::at(0.0), h2: 0.0, h3: 0.0, dc: vec![(0.0, 0.0); ch],
            dc_a: (-std::f64::consts::TAU * 5.0 / rate as f64).exp(),
            amp: (0..ch).map(|_| [identity(), identity(), identity()]).collect(),
            amp_w: 0.0,
            digital: Ramp::at(0.0), q: 2048.0,
        }
    }

    /// New warmth: harmonics and response retuned in place (filter state kept).
    fn set_warmth(&mut self, w: f64, coeffs: AmpCoefficients) {
        (self.h2, self.h3) = (0.12 * w, 0.04 * w);
        if w == self.amp_w { return; }
        self.amp_w = w;
        for ch in &mut self.amp {
            for (f, (b, a)) in ch.iter_mut().zip(coeffs) { (f.b, f.a) = (b, a); }
        }
    }

    fn coefficients(w: f64, rate: u32) -> AmpCoefficients {
        let hz = |f: f32| f.min(rate as f32 * 0.45);
        let bands = [
            EqBand { freq: hz(60.0), gain_db: (1.5 * w) as f32, q: 1.2, kind: BandKind::Peaking, enabled: true },
            EqBand { freq: hz(2800.0), gain_db: (1.0 * w) as f32, q: 1.0, kind: BandKind::Peaking, enabled: true },
            EqBand { freq: hz(14000.0), gain_db: (-1.2 * w) as f32, q: 0.7, kind: BandKind::HighShelf, enabled: true },
        ];
        bands.map(|b| eq_biquad_coeffs(&b, rate))
    }

    fn clear(&mut self) {
        self.dc.fill((0.0, 0.0));
        for ch in &mut self.amp { for f in ch { (f.z1, f.z2) = (0.0, 0.0); } }
    }

    fn process(&mut self, f: &mut [f64]) {
        if !self.tube.settled_at(0.0) {
            let m = self.tube.tick();
            for ((x, dc), amp) in f.iter_mut().zip(self.dc.iter_mut()).zip(self.amp.iter_mut()) {
                let e = self.h2 * *x * *x;
                let hp = e - dc.0 + self.dc_a * dc.1;
                *dc = (e, hp);
                let mut y = *x + hp - self.h3 * *x * *x * *x;
                for bq in amp.iter_mut() { y = bq.process(y); }
                *x += m * (y - *x);
            }
            if self.tube.settled_at(0.0) { self.clear(); }
        }
        if !self.digital.settled_at(0.0) {
            let m = self.digital.tick();
            for x in f.iter_mut() {
                let y = (*x * self.q).round() / self.q;
                *x += m * (y - *x);
            }
        }
    }
}

fn warmth(s: LabsSettings) -> f64 {
    if s.tube_warmth.is_finite() { s.tube_warmth.clamp(0.0, 2.0) as f64 } else { 0.0 }
}

// ---------------------------------------------------------------------------
// Loudness compensation: low shelf 100 Hz + high shelf 10 kHz, no preamp
// ---------------------------------------------------------------------------
//
// No preamp: Labs runs before the Sink volume, and the boost (0.40·A bass,
// 0.064·A treble, A = dB below the reference) never exceeds A. So after the
// volume no frequency comes out louder than it went in at full volume, and a
// preamp would only make the midrange quieter at low volume.

struct Loudness {
    rate: u32,
    low: Ramp,
    high: Ramp,
    applied: (f64, f64),
    f: Vec<[Biquad; 2]>,
    /// 0 = dry, 1 = filtered. Once both shelves are back at 0 dB it fades to
    /// dry over 20 ms, so the filters' leftover ringing is not cut off.
    mix: Ramp,
    fade: u32,
    running: bool,
    tick: u32,
}

fn identity() -> Biquad { Biquad::new([1.0, 0.0, 0.0], [0.0, 0.0]) }

impl Loudness {
    fn new(ch: usize, rate: u32) -> Self {
        Self {
            rate, low: Ramp::at(0.0), high: Ramp::at(0.0),
            applied: (f64::NAN, f64::NAN),
            f: (0..ch).map(|_| [identity(), identity()]).collect(),
            mix: Ramp::at(0.0), fade: ((rate as f64 * 0.020).round() as u32).max(1),
            running: false, tick: 0,
        }
    }
    fn active(&self) -> bool {
        !(self.low.settled_at(0.0) && self.high.settled_at(0.0) && self.mix.settled_at(0.0))
    }
    fn reset_state(&mut self) {
        for q in self.f.iter_mut().flatten() { q.z1 = 0.0; q.z2 = 0.0; }
    }
    fn set_coeffs(&mut self, gl: f64, gh: f64) {
        self.applied = (gl, gh);
        let band = |freq, gain_db: f64, kind| EqBand { freq, gain_db: gain_db as f32, q: SHELF_S, kind, enabled: true };
        let (bl, al) = eq_biquad_coeffs(&band(LOW_HZ, gl, BandKind::LowShelf), self.rate);
        let (bh, ah) = eq_biquad_coeffs(&band(HIGH_HZ, gh, BandKind::HighShelf), self.rate);
        for [lo, hi] in self.f.iter_mut() {
            lo.b = bl; lo.a = al;
            hi.b = bh; hi.a = ah;
        }
    }
    fn process(&mut self, fr: &mut [f64]) {
        if !self.running {
            self.reset_state();
            self.applied = (f64::NAN, f64::NAN);
            self.running = true;
            self.tick = 0;
            // Fresh state at 0 dB is exactly dry, so it can start fully wet.
            self.mix = Ramp::at(1.0);
        }
        let gl = self.low.tick();
        let gh = self.high.tick();
        let settled = self.low.left == 0 && self.high.left == 0;
        let flat = settled && gl == 0.0 && gh == 0.0;
        self.mix.set(if flat { 0.0 } else { 1.0 }, self.fade);
        let t = self.mix.tick();
        // Coefficients follow the ramp every 16 frames, and exactly at its end.
        if (gl, gh) != self.applied && (self.tick % 16 == 0 || settled) {
            self.set_coeffs(gl, gh);
        }
        self.tick = self.tick.wrapping_add(1);
        for (x, [lo, hi]) in fr.iter_mut().zip(self.f.iter_mut()) {
            let w = hi.process(lo.process(*x));
            *x = if t == 1.0 { w } else { *x + (w - *x) * t };
        }
    }
}

// ---------------------------------------------------------------------------
// Bass mono: Linkwitz–Riley 4th-order split of the side signal
// ---------------------------------------------------------------------------
//
// M = (L+R)/2, S = (L−R)/2. The side goes through the LR4 high-pass (two
// cascaded Butterworth 2nd-order high-passes), so side bass below the cutoff
// is gone and L/R share the bass. Not S − LR4_lowpass(S): the LR4 low-pass is
// 180° out at the cutoff, so that difference bumps +3.5 dB there and leaves
// fc/3 only −0.6 dB down. LR4 LP + LR4 HP is a 2nd-order all-pass
// (Butterworth Q, same fc), so the mid goes through that all-pass: then
// M and S stay phase-aligned, the split sums flat, and mono content comes out
// at exactly its level.
//
// Residual (prototype): with it on, everything gets the LR4 all-pass phase,
// 0° at DC, −180° at the cutoff, toward −360° far above (≈ −340° at 1 kHz
// for 120 Hz). Magnitude is untouched; transients in the bass smear a little.
// Turning it on or off cross-fades 20 ms between dry and filtered, which
// differ in phase near the cutoff (a brief dip there, no click).

/// RBJ biquad, Q = 1/√2: high-pass or all-pass at `hz`.
fn bw2(hz: f64, rate: u32, allpass: bool) -> ([f64; 3], [f64; 2]) {
    let w = std::f64::consts::TAU * hz / rate as f64;
    let (sin, cos) = w.sin_cos();
    let alpha = sin / std::f64::consts::SQRT_2; // sin / (2Q)
    let a0 = 1.0 + alpha;
    let a = [-2.0 * cos / a0, (1.0 - alpha) / a0];
    let b = if allpass {
        [(1.0 - alpha) / a0, -2.0 * cos / a0, 1.0]
    } else {
        let h = (1.0 + cos) / 2.0 / a0;
        [h, -2.0 * h, h]
    };
    (b, a)
}

struct BassMono {
    rate: u32,
    hz: Ramp,
    applied: f64,
    /// 0 = dry, 1 = filtered.
    mix: Ramp,
    ap: Biquad,
    hp: [Biquad; 2],
    running: bool,
    tick: u32,
}

impl BassMono {
    fn new(rate: u32) -> Self {
        Self {
            rate, hz: Ramp::at(120.0), applied: f64::NAN, mix: Ramp::at(0.0),
            ap: identity(), hp: [identity(), identity()], running: false, tick: 0,
        }
    }
    fn active(&self) -> bool { !self.mix.settled_at(0.0) }
    fn reset_state(&mut self) {
        for q in std::iter::once(&mut self.ap).chain(self.hp.iter_mut()) { q.z1 = 0.0; q.z2 = 0.0; }
    }
    fn set_coeffs(&mut self, hz: f64) {
        self.applied = hz;
        let (b, a) = bw2(hz, self.rate, true);
        self.ap.b = b; self.ap.a = a;
        let (b, a) = bw2(hz, self.rate, false);
        for q in self.hp.iter_mut() { q.b = b; q.a = a; }
    }
    fn process(&mut self, l: f64, r: f64) -> (f64, f64) {
        if !self.running {
            self.reset_state();
            self.applied = f64::NAN;
            self.running = true;
            self.tick = 0;
        }
        let t = self.mix.tick();
        let hz = self.hz.tick();
        // Coefficients follow the ramp every 16 frames, and exactly at its end.
        if hz != self.applied && (self.tick % 16 == 0 || self.hz.left == 0) {
            self.set_coeffs(hz);
        }
        self.tick = self.tick.wrapping_add(1);
        let m = self.ap.process((l + r) * 0.5);
        let s0 = self.hp[0].process((l - r) * 0.5);
        let s = self.hp[1].process(s0);
        let (wl, wr) = (m + s, m - s);
        if t == 1.0 { (wl, wr) } else { (l + (wl - l) * t, r + (wr - r) * t) }
    }
}

// ---------------------------------------------------------------------------
// Lookahead sample-peak limiter
// ---------------------------------------------------------------------------
//
// Gain needed per frame r = ceiling / max|x| (or 1). A min-hold over the
// lookahead window (D+1 frames), a 100 ms release, then a D+1 box average,
// is applied to the input delayed by D frames (1 ms). Every gain value in the
// box held the delayed frame's own r, so the output never passes the ceiling
// (a final clamp catches rounding). It limits sample peaks: inter-sample
// peaks may still pass it by up to ~0.5 dB after reconstruction (prototype).
//
// The min-hold is a monotonic queue and the box average a running sum
// (re-added from scratch once per D+1 frames, so rounding cannot drift):
// O(1) per frame on average, same result as scanning the window.
//
// On from the stream start, `LabsSource` first reads 1 ms of the stream into
// the delay line without output, so the first sample out is the stream's own
// first sample: no silence at the start, and back-to-back tracks join
// gaplessly (each track still flushes its own last 1 ms). The gain envelope
// starts fresh per track; the lookahead still holds the ceiling at the join.

/// Running minimum over the last `n` values pushed: a monotonic queue kept in
/// a fixed ring (no allocation after `new`).
struct MinWindow {
    idx: Vec<u64>,
    val: Vec<f64>,
    head: usize,
    len: usize,
    next: u64,
}

impl MinWindow {
    fn new(n: usize) -> Self {
        Self { idx: vec![0; n], val: vec![0.0; n], head: 0, len: 0, next: 0 }
    }
    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
        self.next = 0;
    }
    /// Adds `v` and returns the minimum of the last `n` values (`v` included).
    fn push(&mut self, v: f64) -> f64 {
        let n = self.idx.len();
        // Older values not below `v` can never be the minimum again.
        while self.len > 0 && self.val[(self.head + self.len - 1) % n] >= v {
            self.len -= 1;
        }
        // The oldest one may just have left the window.
        if self.len > 0 && self.idx[self.head] + n as u64 <= self.next {
            self.head = (self.head + 1) % n;
            self.len -= 1;
        }
        let b = (self.head + self.len) % n;
        self.idx[b] = self.next;
        self.val[b] = v;
        self.len += 1;
        self.next += 1;
        self.val[self.head]
    }
}

struct Limiter {
    ch: usize,
    d: usize,
    ceiling: f64,
    rel: f64,
    xfade: u32,
    ring: Vec<f64>,
    pos: usize,
    /// Min-hold of the needed gain over the last D+1 frames.
    mins: MinWindow,
    envs: Vec<f64>,
    /// Sum of `envs`.
    sum: f64,
    hpos: usize,
    env: f64,
    /// 0 = delayed dry, 1 = delayed limited. The delay line runs whether on
    /// or off, so switching never adds or drops a sample.
    mix: Ramp,
    want: bool,
}

impl Limiter {
    fn new(ch: usize, rate: u32) -> Self {
        let d = ((rate as f64 * 0.001).round() as usize).max(1);
        let mut l = Self {
            ch, d, ceiling: 1.0,
            rel: 1.0 - (-1.0 / (0.1 * rate as f64)).exp(),
            xfade: ((rate as f64 * 0.010).round() as u32).max(1),
            ring: vec![0.0; d * ch], pos: 0,
            mins: MinWindow::new(d + 1), envs: vec![1.0; d + 1], sum: (d + 1) as f64,
            hpos: 0, env: 1.0,
            mix: Ramp::at(0.0), want: false,
        };
        l.set_ceiling(-0.3);
        l
    }
    fn set_ceiling(&mut self, db: f32) {
        // ponytail: a ceiling change takes effect at once (may clip for 1 ms when lowered).
        let db = if db.is_finite() { db.clamp(-24.0, 0.0) } else { -0.3 };
        self.ceiling = 10f64.powf(db as f64 / 20.0);
    }
    fn clear(&mut self) {
        self.ring.fill(0.0);
        self.mins.clear();
        self.envs.fill(1.0);
        self.sum = self.envs.len() as f64;
        self.env = 1.0;
        self.pos = 0;
        self.hpos = 0;
    }
    /// Stream start: on or off with no fade. The caller fills the delay line
    /// with the stream's first 1 ms before any output (see `LabsSource::fill_delay`).
    fn start(&mut self, on: bool) {
        self.clear();
        self.want = on;
        self.mix = Ramp::at(if on { 1.0 } else { 0.0 });
    }
    /// Starts the gain where the track before ended (gapless), so a limited
    /// tail does not jump back to full gain on the next track's first sample.
    fn carry(&mut self, env: f64) {
        if !(env > 0.0 && env < 1.0) { return; }
        self.env = env;
        self.envs.fill(env);
        self.sum = env * self.envs.len() as f64;
    }
    fn want(&mut self, on: bool) {
        if on == self.want { return; }
        self.want = on;
        self.mix.set(if on { 1.0 } else { 0.0 }, self.xfade);
    }
    fn process(&mut self, f: &mut [f64]) {
        let t = self.mix.tick();
        let peak = f.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let r = if peak > self.ceiling { self.ceiling / peak } else { 1.0 };
        let n = self.d + 1;
        // Every r is <= 1, so the window's unfilled slots (1.0) never matter.
        let h = self.mins.push(r);
        self.env = if h <= self.env {
            h
        } else {
            let e = self.env + (h - self.env) * self.rel;
            if h - e < 1e-9 { h } else { e }
        };
        self.sum += self.env - self.envs[self.hpos];
        self.envs[self.hpos] = self.env;
        self.hpos = (self.hpos + 1) % n;
        if self.hpos == 0 {
            // Once per lap, add it up afresh so rounding never accumulates.
            self.sum = self.envs.iter().sum();
        }
        let g = (self.sum / n as f64).min(1.0);
        let base = self.pos * self.ch;
        for (c, x) in f.iter_mut().enumerate() {
            let dry = self.ring[base + c];
            self.ring[base + c] = *x;
            *x = if t == 0.0 { dry } else {
                let lim = (dry * g).clamp(-self.ceiling, self.ceiling);
                if t == 1.0 { lim } else { dry + (lim - dry) * t }
            };
        }
        self.pos = (self.pos + 1) % self.d;
    }
}

// ---------------------------------------------------------------------------
// Meters: BS.1770 momentary / short-term loudness, stereo correlation
// ---------------------------------------------------------------------------
//
// K-weighting is `spectrum::eq::KWeightFilter`: the BS.1770 pre-filter and
// RLB high-pass, made for any rate from their analog prototypes (f0, Q, gain)
// with the bilinear transform, so at 48 kHz they match the standard's table.
// Loudness = −0.691 + 10·log10(Σ G_i · mean(y_i²)) over 100 ms blocks;
// G = 1 except 5.1 (LFE 0, surrounds 1.41). Channels sum, so identical stereo
// reads 3 dB above mono. Ungated (momentary/short-term need no gate).

const SHORT_BLOCKS: usize = 30;

struct Meter {
    ch: usize,
    k: Vec<KWeightFilter>,
    w: Vec<f64>,
    block: usize,
    n: usize,
    acc: f64,
    blocks: [f64; SHORT_BLOCKS],
    bpos: usize,
    bcount: usize,
    cblock: usize,
    cn: usize,
    l: f64,
    slr: f64,
    sll: f64,
    srr: f64,
    out: Arc<MeterReadout>,
}

fn lufs(ms: f64) -> f32 {
    if ms > 0.0 { (-0.691 + 10.0 * ms.log10()) as f32 } else { f32::NEG_INFINITY }
}

impl Meter {
    fn new(ch: usize, rate: u32, out: Arc<MeterReadout>) -> Self {
        let w = if ch == 6 { vec![1.0, 1.0, 1.0, 0.0, 1.41, 1.41] } else { vec![1.0; ch] };
        Self {
            ch,
            k: (0..ch).map(|_| KWeightFilter::new(rate)).collect(),
            w,
            block: ((rate as f64 * 0.1).round() as usize).max(1),
            n: 0, acc: 0.0,
            blocks: [0.0; SHORT_BLOCKS], bpos: 0, bcount: 0,
            cblock: ((rate as f64 * 0.3).round() as usize).max(1),
            cn: 0, l: 0.0, slr: 0.0, sll: 0.0, srr: 0.0,
            out,
        }
    }
    fn reset(&mut self) {
        for k in &mut self.k {
            (k.stage1.z1, k.stage1.z2) = (0.0, 0.0);
            (k.stage2.z1, k.stage2.z2) = (0.0, 0.0);
        }
        self.blocks.fill(0.0);
        (self.n, self.acc, self.bpos, self.bcount) = (0, 0.0, 0, 0);
        (self.cn, self.l, self.slr, self.sll, self.srr) = (0, 0.0, 0.0, 0.0, 0.0);
    }
    fn mean_last(&self, k: usize) -> f64 {
        let k = k.min(self.bcount);
        if k == 0 { return 0.0; }
        (1..=k).map(|i| self.blocks[(self.bpos + SHORT_BLOCKS - i) % SHORT_BLOCKS]).sum::<f64>() / k as f64
    }
    fn push(&mut self, c: usize, x: f32) {
        if c >= self.ch { return; }
        let y = self.k[c].process(x) as f64;
        self.acc += self.w[c] * y * y;
        if self.ch >= 2 {
            let xv = x as f64;
            if c == 0 {
                self.l = xv;
            } else if c == 1 {
                self.slr += self.l * xv;
                self.sll += self.l * self.l;
                self.srr += xv * xv;
            }
        }
        if c + 1 != self.ch { return; }
        self.n += 1;
        if self.n == self.block {
            self.blocks[self.bpos] = self.acc / self.block as f64;
            self.n = 0;
            self.acc = 0.0;
            self.bpos = (self.bpos + 1) % SHORT_BLOCKS;
            self.bcount = (self.bcount + 1).min(SHORT_BLOCKS);
            // Until 400 ms / 3 s have passed, they average what there is.
            self.out.momentary.store(lufs(self.mean_last(4)).to_bits(), Ordering::Relaxed);
            self.out.short_term.store(lufs(self.mean_last(SHORT_BLOCKS)).to_bits(), Ordering::Relaxed);
        }
        if self.ch >= 2 {
            self.cn += 1;
            if self.cn == self.cblock {
                let d = (self.sll * self.srr).sqrt();
                let r = if d > 0.0 { (self.slr / d).clamp(-1.0, 1.0) } else { 0.0 };
                self.out.correlation.store((r as f32).to_bits(), Ordering::Relaxed);
                self.cn = 0;
                self.slr = 0.0;
                self.sll = 0.0;
                self.srr = 0.0;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// LabsSource
// ---------------------------------------------------------------------------

/// The Labs effects as a rodio source. Insert after `practice::Practice`.
/// Effects work on whole frames; when all are off (and done fading) each
/// sample comes out bit for bit as it went in.
///
/// ponytail: channels and rate are read once (fixed per track after Practice).
/// The source always holds 1 ms of the inner source (the limiter's look-ahead,
/// on or off, so switching it never adds or drops a sample). It reads that
/// 1 ms ahead before the first output (and after a seek), the signalled frame
/// length is shifted by that much, and the tail is flushed when the inner
/// source ends: nothing is inserted or dropped. A partial last frame (inner
/// ending mid-frame) is dropped.
/// Meters only run while the UI calls `LabsHandle::touch_meters`.
pub struct LabsSource<S: rodio::Source<Item = f32>> {
    inner: S,
    handle: LabsHandle,
    channels: u16,
    rate: u32,
    local: LabsSettings,
    local_version: u64,
    counter: usize,
    /// Settings are taken at the first read, not when queued.
    fresh: bool,
    /// Volume seen at the last settings check (for `comp_ack`).
    last_vol: f32,
    frame: Vec<f64>,
    out: Vec<f32>,
    out_pos: usize,
    ramp20: u32,
    mono: Ramp,
    width: Ramp,
    bass: BassMono,
    gain_l: Ramp,
    gain_r: Ramp,
    loud: Loudness,
    colour: Colour,
    colour_coeffs: AmpCoefficients,
    _colour_lease: Arc<()>,
    lim: Limiter,
    meter: Meter,
    meter_enabled: bool,
    /// The UI showed the meters lately (checked with the settings).
    meters_live: bool,
    /// The limiter's delay line must be filled before the next output.
    prime: bool,
    ended: bool,
    flush_left: usize,
}

impl<S: rodio::Source<Item = f32>> LabsSource<S> {
    pub fn new(inner: S, handle: LabsHandle) -> Self {
        let channels = inner.channels().max(1);
        let rate = inner.sample_rate().max(1);
        let ch = channels as usize;
        let lease = Arc::new(());
        let (local, local_version, colour_coeffs) = {
            let mut s = handle.0.settings.lock().unwrap_or_else(|e| e.into_inner());
            s.prune();
            let coeffs = Colour::coefficients(warmth(s.settings), rate);
            s.colours.push((rate, Arc::downgrade(&lease), coeffs));
            (s.settings, handle.0.version.load(Ordering::Acquire), coeffs)
        };
        let meter = Meter::new(ch, rate, handle.0.meters.clone());
        Self {
            inner, handle, channels, rate, local, local_version,
            counter: 0, fresh: true, last_vol: f32::NAN,
            frame: vec![0.0; ch], out: vec![0.0; ch], out_pos: ch,
            ramp20: ((rate as f64 * 0.020).round() as u32).max(1),
            mono: Ramp::at(0.0), width: Ramp::at(1.0), bass: BassMono::new(rate),
            gain_l: Ramp::at(1.0), gain_r: Ramp::at(1.0),
            loud: Loudness::new(ch, rate),
            colour: Colour::new(ch, rate),
            colour_coeffs, _colour_lease: lease,
            lim: Limiter::new(ch, rate),
            meter, meter_enabled: false, meters_live: false, prime: true,
            ended: false, flush_left: 0,
        }
    }

    /// First read: the settings as they are now (a queued track may have
    /// waited while they changed), jumped to without fades.
    fn begin(&mut self) {
        self.fresh = false;
        if let Ok(s) = self.handle.0.settings.try_lock() {
            self.local = s.settings;
            self.colour_coeffs = s.colour(self.rate);
            self.local_version = self.handle.0.version.load(Ordering::Acquire);
        }
        self.meters_live = self.handle.meters_wanted();
        self.apply(false);
        let sh = &self.handle.0;
        let at = sh.carry_at.load(Ordering::Relaxed);
        if at != 0 && now_ms().saturating_sub(at) <= 50 {
            self.lim.carry(f64::from_bits(sh.carry_env.load(Ordering::Relaxed)));
        }
    }

    /// Settings → targets. `ramp` false jumps (stream start), true fades.
    fn apply(&mut self, ramp: bool) {
        let s = self.local;
        let n = if ramp { self.ramp20 } else { 0 };
        let stereo = self.channels >= 2;
        self.mono.set(if s.mono && stereo { 1.0 } else { 0.0 }, n);
        let w = if s.width_on && stereo && s.width.is_finite() { s.width.clamp(0.0, 1.5) as f64 } else { 1.0 };
        self.width.set(w, n);
        let hz = if s.bass_mono_hz.is_finite() { s.bass_mono_hz.clamp(40.0, 300.0) as f64 } else { 120.0 };
        let hz = hz.min(self.rate as f64 * 0.45);
        // While off the cutoff just jumps: no glide from a stale value when it comes on.
        self.bass.hz.set(hz, if self.bass.active() { n } else { 0 });
        self.bass.mix.set(if s.bass_mono && stereo { 1.0 } else { 0.0 }, n);
        let b = if s.balance_db.is_finite() && stereo { s.balance_db.clamp(-12.0, 12.0) as f64 } else { 0.0 };
        self.gain_l.set(if b > 0.0 { 10f64.powf(-b / 20.0) } else { 1.0 }, n);
        self.gain_r.set(if b < 0.0 { 10f64.powf(b / 20.0) } else { 1.0 }, n);

        let vol = f32::from_bits(self.handle.0.volume_db.load(Ordering::Relaxed));
        let a = (s.comp_ref_db - vol) as f64;
        let a = if a.is_nan() { 0.0 } else { a.max(0.0) };
        let (gl, gh) = if s.loudness_comp { ((K_LOW * a).min(MAX_LOW_DB), (K_HIGH * a).min(MAX_HIGH_DB)) } else { (0.0, 0.0) };
        self.loud.low.set(gl, n);
        self.loud.high.set(gh, n);

        let w = if s.tube { warmth(s) } else { 0.0 };
        self.colour.tube.set(if w > 0.0 { 1.0 } else { 0.0 }, n);
        if w > 0.0 { self.colour.set_warmth(w, self.colour_coeffs); }
        self.colour.digital.set(if s.digital { 1.0 } else { 0.0 }, n);
        let bits = if s.digital_bits.is_finite() { s.digital_bits.clamp(6.0, 16.0).round() } else { 12.0 };
        self.colour.q = 2f64.powf(bits as f64 - 1.0);

        self.lim.set_ceiling(s.limit_db);
        if ramp { self.lim.want(s.limiter); } else { self.lim.start(s.limiter); }

        if s.meters != self.meter_enabled {
            self.meter_enabled = s.meters;
            if s.meters { self.meter.reset(); } else { self.handle.0.meters.clear(); }
        }
    }

    /// Picks up new settings without ever blocking the audio thread.
    fn sync(&mut self) {
        let sh = &self.handle.0;
        if sh.version.load(Ordering::Acquire) != self.local_version {
            if let Ok(s) = sh.settings.try_lock() {
                self.local = s.settings;
                self.colour_coeffs = s.colour(self.rate);
                self.local_version = sh.version.load(Ordering::Acquire);
            }
        }
        // Volume moves without a version bump, so this runs every time.
        self.apply(true);
        // Settled for the same volume as at the last check (512 frames ago,
        // longer than the 1 ms delay line): no sample with an older boost is left.
        let sh = &self.handle.0;
        let vol = f32::from_bits(sh.volume_db.load(Ordering::Relaxed));
        if self.loud.low.left == 0 && self.loud.high.left == 0 && self.loud.mix.left == 0 && vol.to_bits() == self.last_vol.to_bits() {
            sh.comp_ack.store(vol.to_bits(), Ordering::Relaxed);
        }
        self.last_vol = vol;
        let live = self.handle.meters_wanted();
        if live && !self.meters_live && self.meter_enabled {
            // Shown again: start over rather than mix in blocks from before.
            self.meter.reset();
        }
        self.meters_live = live;
    }

    fn process_frame(&mut self) {
        let f = &mut self.frame;
        if f.len() >= 2 {
            // Each stage is skipped while settled at its no-op value, so off is exact.
            let (mut l, mut r) = (f[0], f[1]);
            if !self.mono.settled_at(0.0) {
                let m = self.mono.tick();
                let mid = (l + r) * 0.5;
                (l, r) = if m == 0.0 { (l, r) } else if m == 1.0 { (mid, mid) } else { (l + (mid - l) * m, r + (mid - r) * m) };
            }
            if !self.width.settled_at(1.0) {
                let w = self.width.tick();
                if w != 1.0 {
                    let mid = (l + r) * 0.5;
                    let side = (l - r) * 0.5 * w;
                    (l, r) = (mid + side, mid - side);
                }
            }
            if self.bass.active() {
                (l, r) = self.bass.process(l, r);
                // Faded out: next time it starts from clean filter state.
                if !self.bass.active() { self.bass.running = false; }
            }
            if !(self.gain_l.settled_at(1.0) && self.gain_r.settled_at(1.0)) {
                l *= self.gain_l.tick();
                r *= self.gain_r.tick();
            }
            f[0] = l;
            f[1] = r;
        }
        if self.loud.active() {
            self.loud.process(f);
            // Faded out: next time it starts from clean filter state.
            if !self.loud.active() { self.loud.running = false; }
        }
        self.colour.process(f);
        self.lim.process(f);
    }

    fn emit(&mut self) -> Option<f32> {
        for (o, x) in self.out.iter_mut().zip(self.frame.iter()) { *o = *x as f32; }
        if self.meter_enabled && self.meters_live {
            for (c, x) in self.out.iter().enumerate() { self.meter.push(c, *x); }
        }
        self.out_pos = 1;
        Some(self.out[0])
    }

    /// Reads one whole frame from `inner`; false when it ended first.
    fn pull(&mut self) -> bool {
        let n = self.frame.len();
        let mut got = 0;
        while got < n {
            match self.inner.next() {
                Some(x) => { self.frame[got] = x as f64; got += 1; }
                None => return false,
            }
        }
        self.counter += n;
        true
    }

    /// Fills the limiter's delay line with the next 1 ms of `inner`, output
    /// discarded (it is the empty line), so the next frame out is the
    /// stream's own next frame instead of 1 ms of silence.
    fn fill_delay(&mut self) {
        self.prime = false;
        for k in 0..self.lim.d {
            if !self.pull() {
                // Shorter than 1 ms: flush just what went in, oldest first.
                self.lim.pos = 0;
                self.ended = true;
                self.flush_left = k;
                return;
            }
            self.process_frame();
        }
    }

    fn next_frame(&mut self) -> Option<f32> {
        if self.prime && !self.ended {
            self.fill_delay();
        }
        if !self.ended {
            if self.pull() {
                self.process_frame();
                return self.emit();
            }
            self.ended = true;
            self.flush_left = self.lim.d;
        }
        if self.flush_left > 0 {
            self.flush_left -= 1;
            self.frame.fill(0.0);
            self.process_frame();
            if self.flush_left == 0 {
                let sh = &self.handle.0;
                sh.carry_env.store(self.lim.env.to_bits(), Ordering::Relaxed);
                sh.carry_at.store(now_ms().max(1), Ordering::Relaxed);
            }
            return self.emit();
        }
        None
    }

    /// Samples this source holds back from what `inner` has already given.
    fn pending(&self) -> usize {
        let ch = self.channels as usize;
        let buffered = self.out.len() - self.out_pos;
        if self.ended { buffered + self.flush_left * ch }
        else if !self.prime { buffered + self.lim.d * ch }
        else { buffered }
    }
}

impl<S: rodio::Source<Item = f32>> Iterator for LabsSource<S> {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        if self.out_pos < self.out.len() {
            let s = self.out[self.out_pos];
            self.out_pos += 1;
            return Some(s);
        }
        if self.fresh {
            self.begin();
        } else if self.counter >= CHECK_EVERY {
            self.counter = 0;
            self.sync();
        }
        self.next_frame()
    }
}

impl<S: rodio::Source<Item = f32>> rodio::Source for LabsSource<S> {
    fn current_frame_len(&self) -> Option<usize> {
        let p = self.pending();
        if self.ended { return Some(p); }
        self.inner.current_frame_len().map(|n| n + p)
    }
    fn channels(&self) -> u16 { self.inner.channels() }
    fn sample_rate(&self) -> u32 { self.inner.sample_rate() }
    fn total_duration(&self) -> Option<Duration> { self.inner.total_duration() }
    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        self.inner.try_seek(pos)?;
        // A frame already handed out half-way is finished as is (keeps channel order).
        self.ended = false;
        self.flush_left = 0;
        self.lim.clear();
        // Refill the delay line from the new position instead of playing 1 ms of silence.
        self.prime = true;
        self.loud.reset_state();
        self.bass.reset_state();
        self.colour.clear();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rodio::Source;
    use rodio::buffer::SamplesBuffer;
    use std::f64::consts::TAU;

    const SR: u32 = 48_000;

    fn src(ch: u16, data: &[f32], s: LabsSettings) -> (LabsSource<SamplesBuffer<f32>>, LabsHandle) {
        let h = LabsHandle::new(s);
        (LabsSource::new(SamplesBuffer::new(ch, SR, data.to_vec()), h.clone()), h)
    }

    fn noise(n: usize, amp: f32) -> Vec<f32> {
        let mut x: u32 = 0x1234_5678;
        (0..n).map(|_| {
            x ^= x << 13; x ^= x >> 17; x ^= x << 5;
            (x as f32 / u32::MAX as f32 * 2.0 - 1.0) * amp
        }).collect()
    }

    fn sine(frames: usize, ch: usize, hz: f64, amp: f64, phase: impl Fn(usize) -> f64) -> Vec<f32> {
        let mut v = Vec::with_capacity(frames * ch);
        for i in 0..frames {
            for c in 0..ch {
                v.push((amp * (TAU * hz * i as f64 / SR as f64 + phase(c)).sin()) as f32);
            }
        }
        v
    }

    fn rms(v: &[f32]) -> f64 { (v.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / v.len() as f64).sqrt() }

    #[test]
    fn settings_default_from_empty_json() {
        let s: LabsSettings = serde_json::from_str("{}").unwrap();
        assert_eq!(s, LabsSettings::default());
        assert!(!s.limiter && !s.mono && !s.loudness_comp && !s.meters && s.balance_db == 0.0);
    }

    #[test]
    fn all_off_is_bit_identical_with_frame_len_and_seek() {
        let data = noise(SR as usize * 2, 0.9);
        // Values set but switched off, loudness at its reference, meters on: still exact.
        let s = LabsSettings {
            limit_db: -6.0, loudness_comp: true, comp_ref_db: 0.0, meters: true,
            width: 0.3, bass_mono_hz: 250.0, tube_warmth: 1.0, digital_bits: 6.0, ..Default::default()
        };
        let mut a = SamplesBuffer::new(2, SR, data.clone());
        let (mut b, h) = src(2, &data, s);
        h.set_volume_db(0.0);
        assert_eq!(a.channels(), b.channels());
        assert_eq!(a.sample_rate(), b.sample_rate());
        assert_eq!(a.total_duration(), b.total_duration());
        let mut i = 0usize;
        loop {
            // Seeks land on frame boundaries, as rodio's periodic access does.
            if i == 10_000 || i == 70_000 {
                let t = Duration::from_millis(if i == 10_000 { 250 } else { 1100 });
                a.try_seek(t).unwrap();
                b.try_seek(t).unwrap();
            }
            // The last 1 ms comes from the delay line, so b knows its exact length there.
            if !b.ended { assert_eq!(a.current_frame_len(), b.current_frame_len()); }
            let (x, y) = (a.next(), b.next());
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits), "sample {i}");
            if x.is_none() { break; }
            i += 1;
        }
    }

    /// Amplitude of `hz` in channel 0 of an interleaved stereo signal.
    fn tone_level(x: &[f32], hz: f64) -> f64 {
        let n = x.len() / 2;
        let (mut re, mut im) = (0.0, 0.0);
        for i in 0..n {
            let a = TAU * hz * i as f64 / SR as f64;
            re += x[2 * i] as f64 * a.cos();
            im += x[2 * i] as f64 * a.sin();
        }
        2.0 * (re * re + im * im).sqrt() / n as f64
    }

    #[test]
    fn tube_adds_mostly_second_harmonic() {
        // 1 kHz at −6 dBFS, warmth 1: H2 = h2·A/2 = 3 %, H3 = h3·A²/4 = 0.25 %.
        let data = sine(SR as usize, 2, 1000.0, 0.5, |_| 0.0);
        let (s, _) = src(2, &data, LabsSettings { tube: true, tube_warmth: 1.0, ..Default::default() });
        let out: Vec<f32> = s.collect();
        let tail = &out[out.len() / 2..];
        let (f1, h2, h3) = (tone_level(tail, 1000.0), tone_level(tail, 2000.0), tone_level(tail, 3000.0));
        // The response tilts them a little (+0.6 dB at 2–3 kHz over 1 kHz).
        assert!((0.029..0.036).contains(&(h2 / f1)), "H2 {}", h2 / f1);
        assert!((0.0022..0.0033).contains(&(h3 / f1)), "H3 {}", h3 / f1);
        assert!(h2 > 5.0 * h3);
    }

    #[test]
    fn tube_gives_the_speaker_bump() {
        // Quiet enough that the harmonics are nothing: only the response.
        let data = sine(SR as usize, 2, 60.0, 0.01, |_| 0.0);
        let (s, _) = src(2, &data, LabsSettings { tube: true, tube_warmth: 1.0, ..Default::default() });
        let out: Vec<f32> = s.collect();
        let db = 20.0 * (tone_level(&out[out.len() / 2..], 60.0) / 0.01).log10();
        assert!((db - 1.5).abs() < 0.15, "{db} dB at 60 Hz");
    }

    #[test]
    fn digital_rounds_to_the_bit_depth() {
        let data = noise(9600, 0.5);
        let (s, _) = src(2, &data, LabsSettings { digital: true, digital_bits: 8.0, ..Default::default() });
        let out: Vec<f32> = s.collect();
        // Past the limiter's 1 ms and the 20 ms fade every sample is a step of 1/128.
        for x in &out[2000..] {
            let k = *x as f64 * 128.0;
            assert!((k - k.round()).abs() < 1e-4, "{x}");
        }
    }

    #[test]
    fn mono_and_balance() {
        let data: Vec<f32> = (0..2000).flat_map(|_| [1.0f32, 0.0]).collect();
        let (s, _) = src(2, &data, LabsSettings { mono: true, ..Default::default() });
        assert!(s.collect::<Vec<_>>().iter().all(|x| *x == 0.5));

        let data = noise(4000, 0.5);
        let (s, _) = src(2, &data, LabsSettings { balance_db: 6.0, ..Default::default() });
        let out: Vec<f32> = s.collect();
        assert_eq!(out.len(), data.len());
        for (o, i) in out.chunks(2).zip(data.chunks(2)) {
            assert!((o[0] - i[0] * 0.501187).abs() < 1e-6);
            assert_eq!(o[1].to_bits(), i[1].to_bits());
        }
    }

    #[test]
    fn width_unity_exact_zero_is_mono_and_widens() {
        let data = noise(8000, 0.5);
        let (s, _) = src(2, &data, LabsSettings { width_on: true, width: 1.0, ..Default::default() });
        assert!(s.zip(&data).all(|(o, i)| o.to_bits() == i.to_bits()));

        let (w0, _) = src(2, &data, LabsSettings { width_on: true, width: 0.0, ..Default::default() });
        let (m, _) = src(2, &data, LabsSettings { mono: true, ..Default::default() });
        let (w0, m): (Vec<f32>, Vec<f32>) = (w0.collect(), m.collect());
        assert_eq!(w0.len(), data.len());
        assert!(w0.iter().zip(&m).all(|(a, b)| a == b));

        let data: Vec<f32> = (0..2000).flat_map(|_| [1.0f32, 0.0]).collect();
        let (s, _) = src(2, &data, LabsSettings { width_on: true, width: 1.5, ..Default::default() });
        assert!(s.collect::<Vec<_>>().chunks(2).all(|f| f[0] == 1.25 && f[1] == -0.25));
    }

    /// Per-channel gain (dB) of bass mono over the last half second of 1 s.
    fn bass_mono_db(hz: f64, anti: bool) -> [f64; 2] {
        let x = sine(SR as usize, 2, hz, 0.5, |c| if anti && c == 1 { std::f64::consts::PI } else { 0.0 });
        let (s, _) = src(2, &x, LabsSettings { bass_mono: true, bass_mono_hz: 120.0, ..Default::default() });
        let out: Vec<f32> = s.collect();
        assert_eq!(out.len(), x.len());
        let half = x.len() / 2;
        let ch = |v: &[f32], c: usize| v[half..].iter().skip(c).step_by(2).copied().collect::<Vec<f32>>();
        [0, 1].map(|c| 20.0 * (rms(&ch(&out, c)) / rms(&ch(&x, c))).log10())
    }

    #[test]
    fn bass_mono_folds_side_bass_only() {
        for g in bass_mono_db(40.0, true) { assert!(g < -20.0, "40 Hz anti-phase {g} dB"); }
        for g in bass_mono_db(1000.0, true) { assert!(g.abs() < 0.5, "1 kHz anti-phase {g} dB"); }
        for g in bass_mono_db(40.0, false) { assert!(g.abs() < 0.1, "40 Hz in phase {g} dB"); }
    }

    #[test]
    fn width_and_bass_mono_toggle_without_click() {
        let frames = SR as usize * 2;
        let x = sine(frames, 2, 440.0, 0.5, |c| c as f64);
        let (mut s, h) = src(2, &x, LabsSettings::default());
        let mut out: Vec<f32> = (&mut s).take(SR as usize).collect(); // 0.5 s
        h.set(LabsSettings { width_on: true, width: 0.5, bass_mono: true, bass_mono_hz: 300.0, ..Default::default() });
        out.extend((&mut s).take(SR as usize / 2));
        h.update(|s| s.bass_mono_hz = 40.0); // cutoff glide while on
        out.extend((&mut s).take(SR as usize / 2));
        h.set(LabsSettings::default());
        out.extend(&mut s);
        assert_eq!(out.len(), x.len());
        let max_step = (1..frames)
            .flat_map(|i| (0..2).map(move |c| (i, c)))
            .map(|(i, c)| (out[i * 2 + c] - out[(i - 1) * 2 + c]).abs())
            .fold(0f32, f32::max);
        assert!(max_step < 0.04, "step {max_step}");
        let tail = x.len() - SR as usize; // last 0.5 s
        assert!(out[tail..].iter().zip(&x[tail..]).all(|(o, i)| o.to_bits() == i.to_bits()));
    }

    #[test]
    fn limiter_holds_ceiling_and_leaves_quiet_alone() {
        let d = 48; // 1 ms at 48 kHz
        let sq: Vec<f32> = (0..SR as usize).flat_map(|i| { let v = if (i / 240) % 2 == 0 { 2.0 } else { -2.0 }; [v, -v] }).collect();
        let (s, _) = src(2, &sq, LabsSettings { limiter: true, ..Default::default() });
        let out: Vec<f32> = s.collect();
        let ceil = 10f64.powf(-0.3 / 20.0) as f32;
        assert_eq!(out.len(), sq.len());
        assert!(out.iter().all(|x| x.abs() <= ceil));
        assert!(out[SR as usize..].iter().any(|x| x.abs() > 0.9 * ceil));

        // Quiet input comes out untouched, with no silence in front.
        let q = noise(SR as usize, 0.5);
        let (mut s, _) = src(2, &q, LabsSettings { limiter: true, ..Default::default() });
        let first = s.next();
        assert_eq!(first.map(f32::to_bits), Some(q[0].to_bits()));
        assert_eq!(s.pending(), 1 + 2 * d); // rest of frame 0 + the 1 ms held
        let mut out = vec![first.unwrap()];
        out.extend(s);
        assert_eq!(out.len(), q.len());
        assert!(out.iter().zip(&q).all(|(o, i)| o.to_bits() == i.to_bits()));
    }

    #[test]
    fn limiter_joins_tracks_without_gap() {
        // Tracks played one after another, as the gapless queue does; the
        // middle one is shorter than 1 ms.
        let h = LabsHandle::new(LabsSettings { limiter: true, ..Default::default() });
        let all = noise(2 * 3010, 0.5);
        let (a, rest) = all.split_at(2 * 2000);
        let (b, c) = rest.split_at(2 * 10);
        let mut out = Vec::new();
        for part in [a, b, c] {
            out.extend(LabsSource::new(SamplesBuffer::new(2, SR, part.to_vec()), h.clone()));
        }
        assert_eq!(out.len(), all.len());
        assert!(out.iter().zip(&all).all(|(o, i)| o.to_bits() == i.to_bits()));

        // Seeking with the limiter on starts at the new spot, no silence.
        let long = noise(2 * SR as usize, 0.5);
        let (mut s, _) = src(2, &long, LabsSettings { limiter: true, ..Default::default() });
        let _ = (&mut s).take(200).count();
        s.try_seek(Duration::from_millis(50)).unwrap();
        let from = 2 * (SR as usize / 20);
        assert_eq!(s.next().map(f32::to_bits), Some(long[from].to_bits()));
    }

    #[test]
    fn limiter_running_window_matches_naive() {
        for rate in [44_100u32, 384_000] {
            let ch = 2;
            let burst = rate as usize / 50; // 20 ms loud, 40 ms quiet
            let x: Vec<f32> = noise(rate as usize, 1.0).iter().enumerate()
                .map(|(i, v)| v * if (i / ch / burst) % 3 == 0 { 2.5 } else { 0.6 })
                .collect();
            let mut lim = Limiter::new(ch, rate);
            lim.set_ceiling(-1.0);
            lim.start(true);
            // The old scan-the-window limiter, as reference.
            let (d, ceiling, rel) = (lim.d, lim.ceiling, lim.rel);
            let n = d + 1;
            let (mut ring, mut pos) = (vec![0.0f64; d * ch], 0usize);
            let (mut req, mut envs, mut hpos, mut env) = (vec![1.0f64; n], vec![1.0f64; n], 0usize, 1.0f64);
            let mut worst = 0f64;
            let mut limited = false;
            for f in x.chunks(ch) {
                let mut got: Vec<f64> = f.iter().map(|v| *v as f64).collect();
                lim.process(&mut got);
                let peak = f.iter().fold(0.0f64, |m, v| m.max((*v as f64).abs()));
                let r = if peak > ceiling { ceiling / peak } else { 1.0 };
                req[hpos] = r;
                let h = req.iter().copied().fold(1.0, f64::min);
                env = if h <= env { h } else {
                    let e = env + (h - env) * rel;
                    if h - e < 1e-9 { h } else { e }
                };
                envs[hpos] = env;
                hpos = (hpos + 1) % n;
                let g = (envs.iter().sum::<f64>() / n as f64).min(1.0);
                limited |= g < 0.99;
                for c in 0..ch {
                    let want = (ring[pos * ch + c] * g).clamp(-ceiling, ceiling);
                    ring[pos * ch + c] = f[c] as f64;
                    worst = worst.max((want - got[c]).abs());
                }
                pos = (pos + 1) % d;
            }
            assert!(limited, "{rate} Hz: input never limited");
            assert!(worst < 1e-6, "{rate} Hz: off by {worst}");
        }
    }

    fn gain_db(hz: f64, vol_db: f32) -> f64 {
        let x = sine(SR as usize, 1, hz, 0.25, |_| 0.0);
        let h = LabsHandle::new(LabsSettings { loudness_comp: true, comp_ref_db: 0.0, ..Default::default() });
        h.set_volume_db(vol_db);
        let out: Vec<f32> = LabsSource::new(SamplesBuffer::new(1, SR, x.clone()), h).collect();
        let half = x.len() / 2;
        20.0 * (rms(&out[half..]) / rms(&x[half..])).log10()
    }

    #[test]
    fn loudness_comp_rises_with_attenuation_and_never_passes_input_after_volume() {
        assert!(gain_db(100.0, 0.0).abs() < 1e-9);
        let rel = |v| gain_db(100.0, v) - gain_db(1000.0, v);
        let (r0, r20, r40) = (rel(0.0), rel(-20.0), rel(-40.0));
        assert!(r0.abs() < 1e-6, "{r0}");
        assert!(r20 > r0 + 1.0 && r40 > r20 + 1.0, "{r0} {r20} {r40}");

        // At reference the samples are untouched.
        let x = sine(SR as usize / 4, 1, 100.0, 0.5, |_| 0.0);
        let (s, _) = src(1, &x, LabsSettings { loudness_comp: true, ..Default::default() });
        assert!(s.zip(&x).all(|(o, i)| o.to_bits() == i.to_bits()));

        // The boost never exceeds the attenuation, so after the Sink volume the
        // peak stays at or below the input's (here, any boost up to the caps).
        for vol in [-10.0f32, -20.0, -40.0] {
            for hz in [40.0, 100.0, 1000.0, 15_000.0] {
                let x = sine(SR as usize, 1, hz, 1.0, |_| 0.0);
                let h = LabsHandle::new(LabsSettings { loudness_comp: true, ..Default::default() });
                h.set_volume_db(vol);
                let out: Vec<f32> = LabsSource::new(SamplesBuffer::new(1, SR, x), h).collect();
                let g = 10f32.powf(vol / 20.0);
                let peak = out[out.len() / 2..].iter().fold(0f32, |m, v| m.max(v.abs())) * g;
                assert!(peak <= 1.001, "{hz} Hz at {vol} dB: post-volume peak {peak}");
            }
        }
    }

    #[test]
    fn meters_read_bs1770_and_correlation() {
        let amp = 0.1 * 2f64.sqrt(); // −20 dBFS RMS
        let run = |ch: u16, data: Vec<f32>| {
            let h = LabsHandle::new(LabsSettings { meters: true, ..Default::default() });
            h.touch_meters();
            let s = LabsSource::new(SamplesBuffer::new(ch, SR, data.clone()), h.clone());
            let out: Vec<f32> = s.collect();
            assert!(out.iter().zip(&data).all(|(o, i)| o.to_bits() == i.to_bits()));
            h.meters()
        };
        let m = run(1, sine(SR as usize, 1, 1000.0, amp, |_| 0.0));
        assert!((m.momentary_lufs + 20.0).abs() < 0.5, "{m:?}");
        let m = run(2, sine(SR as usize, 2, 1000.0, amp, |_| 0.0));
        assert!((m.momentary_lufs + 17.0).abs() < 0.5, "{m:?}");
        assert!((m.short_term_lufs + 17.0).abs() < 0.5, "{m:?}");
        assert!(m.correlation > 0.99, "{m:?}");
        let m = run(2, sine(SR as usize, 2, 1000.0, amp, |c| c as f64 * std::f64::consts::PI));
        assert!(m.correlation < -0.99, "{m:?}");
    }

    #[test]
    fn meters_idle_until_touched() {
        let x = sine(SR as usize, 2, 1000.0, 0.1, |_| 0.0);
        let (mut s, h) = src(2, &x, LabsSettings { meters: true, ..Default::default() });
        let before = h.meters();
        let mut out: Vec<f32> = (&mut s).take(SR as usize).collect(); // 0.5 s, never shown
        assert_eq!(h.meters(), before);
        assert!(s.meter_enabled);
        let m = &s.meter;
        assert!(m.n == 0 && m.bcount == 0 && m.acc == 0.0, "meter did work while hidden");
        h.touch_meters();
        out.extend(&mut s);
        assert!(h.meters().momentary_lufs.is_finite(), "{:?}", h.meters());
        assert!(out.iter().zip(&x).all(|(o, i)| o.to_bits() == i.to_bits()));
    }

    #[test]
    fn meter_toggle_reuses_storage_and_preserves_audio() {
        let input = sine(2600, 2, 220.0, 0.4, |_| 0.0);
        let (mut s, h) = src(2, &input, LabsSettings::default());
        let filters = s.meter.k.as_ptr();
        let mut out = Vec::new();
        for enabled in [false, true, false, true] {
            h.update(|s| s.meters = enabled);
            h.touch_meters();
            out.extend((&mut s).take(1024));
            assert_eq!(s.meter.k.as_ptr(), filters);
        }
        out.extend(&mut s);
        assert_eq!(out.len(), input.len());
        assert!(out.iter().zip(input).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn prepared_warmth_is_the_in_place_audio_retune() {
        let h = LabsHandle::default();
        let x = sine(2048, 2, 49.0, 0.8, |c| c as f64);
        let mut actual = LabsSource::new(SamplesBuffer::new(2, SR, x.clone()), h.clone());
        let reference_handle = LabsHandle::default();
        let mut reference = LabsSource::new(SamplesBuffer::new(2, SR, x), reference_handle);
        for w in [0.5, 1.2, 0.12, 2.0] {
            h.update(|s| { s.tube = true; s.tube_warmth = w; });
            actual.sync();
            reference.local.tube = true;
            reference.local.tube_warmth = w;
            reference.colour_coeffs = Colour::coefficients(f64::from(w), SR);
            reference.apply(true);
            actual.fresh = false;
            reference.fresh = false;
            for _ in 0..256 {
                assert_eq!(actual.next().unwrap().to_bits(), reference.next().unwrap().to_bits());
            }
        }
    }

    #[test]
    fn loudness_comp_fades_out_without_click() {
        // Comp turned off, or the volume raised to the reference, mid-signal:
        // the shelves glide to 0 dB, then the leftover filter ringing fades out.
        let frames = SR as usize * 2;
        let x = sine(frames, 2, 100.0, 0.5, |c| c as f64 * 0.5);
        for raise_volume in [false, true] {
            let (mut s, h) = src(2, &x, LabsSettings::default());
            h.set_volume_db(-40.0);
            let mut out: Vec<f32> = (&mut s).take(SR as usize).collect(); // 0.5 s
            h.set(LabsSettings { loudness_comp: true, ..Default::default() });
            out.extend((&mut s).take(SR as usize));
            if raise_volume { h.set_volume_db(0.0); } else { h.set(LabsSettings::default()); }
            out.extend(&mut s);
            assert_eq!(out.len(), x.len());
            let max_step = (1..frames)
                .flat_map(|i| (0..2).map(move |c| (i, c)))
                .map(|(i, c)| (out[i * 2 + c] - out[(i - 1) * 2 + c]).abs())
                .fold(0f32, f32::max);
            assert!(max_step < 0.04, "raise_volume {raise_volume}: step {max_step}");
            let tail = x.len() - SR as usize; // last 0.5 s
            assert!(out[tail..].iter().zip(&x[tail..]).all(|(o, i)| o.to_bits() == i.to_bits()));
        }
    }

    #[test]
    fn switching_does_not_click_and_off_is_exact_again() {
        let frames = SR as usize * 2;
        let x = sine(frames, 2, 440.0, 0.5, |c| c as f64);
        let (mut s, h) = src(2, &x, LabsSettings::default());
        let mut out: Vec<f32> = (&mut s).take(SR as usize).collect(); // 0.5 s
        h.set_volume_db(-30.0);
        h.set(LabsSettings { mono: true, balance_db: 12.0, loudness_comp: true, limiter: true, limit_db: -6.0, ..Default::default() });
        out.extend((&mut s).take(SR as usize));
        h.set(LabsSettings::default());
        out.extend(&mut s);
        assert_eq!(out.len(), x.len());
        let max_step = (1..frames)
            .flat_map(|i| (0..2).map(move |c| (i, c)))
            .map(|(i, c)| (out[i * 2 + c] - out[(i - 1) * 2 + c]).abs())
            .fold(0f32, f32::max);
        // A 440 Hz sine at 0.5 moves at most 0.029 per sample.
        assert!(max_step < 0.04, "step {max_step}");
        let tail = x.len() - SR as usize; // last 0.5 s
        assert!(out[tail..].iter().zip(&x[tail..]).all(|(o, i)| o.to_bits() == i.to_bits()));
    }

    /// A quiet stereo ramp: every sample distinct, far below the ceiling.
    fn ramp(frames: usize) -> Vec<f32> {
        (0..frames).flat_map(|i| { let v = (i % 4000) as f32 * 1e-4; [v, -v] }).collect()
    }

    #[test]
    fn limiter_switched_mid_stream_adds_or_drops_nothing() {
        let x = ramp(5000);
        for (start, then) in [(false, true), (true, false)] {
            let (mut s, h) = src(2, &x, LabsSettings { limiter: start, ..Default::default() });
            let mut out: Vec<f32> = (&mut s).take(4000).collect();
            h.set(LabsSettings { limiter: then, ..Default::default() });
            out.extend(&mut s);
            assert_eq!(out.len(), x.len(), "{start} -> {then}");
            assert!(out.iter().zip(&x).all(|(o, i)| o.to_bits() == i.to_bits()), "{start} -> {then}: moved in time");
        }
    }

    #[test]
    fn mid_frame_seek_keeps_channel_order() {
        let data: Vec<f32> = (0..10_000).flat_map(|_| [0.5f32, -0.5]).collect();
        let (mut s, h) = src(2, &data, LabsSettings::default());
        assert_eq!(s.next(), Some(0.5));
        s.try_seek(Duration::from_millis(10)).unwrap();
        assert_eq!(s.next(), Some(-0.5), "rest of the frame handed out");
        h.set(LabsSettings { balance_db: 12.0, ..Default::default() });
        let tail: Vec<f32> = s.skip(4000).take(10).collect();
        for f in tail.chunks(2) {
            assert!((f[0] - 0.5 * 0.251189).abs() < 1e-4 && f[1] == -0.5, "{tail:?}");
        }
    }

    #[test]
    fn seek_while_limiter_fades_keeps_every_sample() {
        let x = ramp(10_000);
        for (start, then) in [(true, false), (false, true)] {
            let (mut s, h) = src(2, &x, LabsSettings { limiter: start, ..Default::default() });
            let _ = (&mut s).take(800).count();
            h.set(LabsSettings { limiter: then, ..Default::default() });
            let _ = (&mut s).take(1200).count(); // inside the 10 ms fade
            s.try_seek(Duration::from_millis(50)).unwrap(); // frame 2400
            let rest: Vec<f32> = s.collect();
            assert_eq!(rest.len(), (10_000 - 2400) * 2, "{start} -> {then}");
            assert!(rest.iter().zip(&x[2400 * 2..]).all(|(o, i)| o.to_bits() == i.to_bits()), "{start} -> {then}");
        }
    }

    #[test]
    fn queued_track_takes_settings_at_first_read() {
        let x = noise(4000, 0.5);
        let (s, h) = src(2, &x, LabsSettings { mono: true, ..Default::default() });
        h.set(LabsSettings::default()); // switched off while the track waited in the queue
        assert!(s.zip(&x).all(|(o, i)| o.to_bits() == i.to_bits()));
    }

    #[test]
    fn volume_rise_waits_for_loudness_comp() {
        // As the app does: the Sink volume only rises once Labs says the boost is down.
        let x = sine(SR as usize, 2, 60.0, 0.5, |_| 0.0);
        let (mut s, h) = src(2, &x, LabsSettings { loudness_comp: true, ..Default::default() });
        h.set_volume_db(-30.0);
        let mut sink_db = -30.0f32;
        let mut peak = 0f32;
        let mut waited = 0usize;
        for (k, v) in (&mut s).enumerate() {
            if k == SR as usize / 2 { h.set_volume_db(0.0); }
            if k >= SR as usize / 2 && sink_db < 0.0 {
                if h.comp_ready_for(0.0) { sink_db = 0.0; } else { waited += 1; }
            }
            peak = peak.max(v.abs() * 10f32.powf(sink_db / 20.0));
        }
        assert_eq!(sink_db, 0.0, "never ready");
        assert!(waited < SR as usize / 5, "waited {waited} samples"); // under 100 ms
        assert!(peak <= 0.5 + 1e-6, "post-volume peak {peak}");
    }

    #[test]
    fn limited_tail_carries_its_gain_into_the_next_track() {
        let h = LabsHandle::new(LabsSettings { limiter: true, ..Default::default() });
        // A peak 15 ms before the end of A: the gain is still coming back at the join.
        let a: Vec<f32> = (0..4800).flat_map(|i| { let v = if (4000..4100).contains(&i) { 2.0 } else { 0.25 }; [v, v] }).collect();
        let b = vec![0.25f32; 2 * 120_000];
        let mut out: Vec<f32> = LabsSource::new(SamplesBuffer::new(2, SR, a.clone()), h.clone()).collect();
        let join = out.len();
        out.extend(LabsSource::new(SamplesBuffer::new(2, SR, b), h.clone()));
        assert_eq!(out.len(), a.len() + 2 * 120_000);
        let (last, first) = (out[join - 1], out[join]);
        assert!(first < 0.25 && (first - last).abs() < 0.01, "jump {last} -> {first}");
        assert_eq!(out.last().copied(), Some(0.25), "released by the end");
    }
}
