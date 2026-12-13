//! DSD → PCM decimation — the spectrum analyzer's feed for DSD tracks
//! (phase 3 of DSD support). Playback never touches this: the DoP path sends
//! the raw bits to the DAC; this exists so analysis (spectrum, waveform,
//! LUFS, DR) can run on a faithful PCM rendering of the audible band.
//!
//! Two stages:
//!
//! 1. **Bit domain ÷8** — a 128-tap windowed-sinc FIR evaluated with byte
//!    lookup tables (each table folds 8 taps × 256 bit patterns), producing
//!    f32 PCM at `dsd_rate / 8` (DSD64 → 352.8 kHz) for ~2 table adds per
//!    input byte. Cutoff is low enough that everything folding into the final
//!    passband is already in the stopband.
//! 2. **PCM ÷2 cascade** — half-band FIRs (63 taps, even taps zero by
//!    construction ≈ 17 multiplies per output) halve the rate `k` times to
//!    land nearest the requested analysis rate: 176.4 kHz default, 352.8 kHz
//!    for a faster-reacting spectrum. 48k-family DSD lands on 192/384 kHz.
//!
//! DSD's rising ultrasonic noise shelf is exactly what these filters remove;
//! what remains is the audible band the analyzer should be showing.

use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::dop::DSD_SILENCE;
use super::DsdReader;

// Two consumers decimate DSD, and they are separate settings with separate
// owners: the PCM *playback* fallback (audio, used only when neither native
// DSD nor DoP can carry the stream) and the spectrum's *preprocessing* feed
// (analysis only). Before 1.5.3 one setting drove both. Targets are
// 44.1k-family; a 48k-family DSD source lands on the 48k-family rate nearest
// the target (`analysis_rate_for`), so the rate *produced* is what consumers
// must use, never the target.

/// Selectable PCM-fallback playback rates.
pub const FALLBACK_RATES: [u32; 2] = [176_400, 352_800];
/// The PCM-fallback playback rate when nothing was chosen.
pub const DEFAULT_FALLBACK_RATE: u32 = 176_400;
/// Selectable spectrum preprocessing feed rates. 88.2 kHz (96 kHz for a
/// 48k-family source) still leaves a transition band above the 24 kHz
/// analysis band; nothing lower is offered (44.1 kHz cannot represent it).
pub const PREPROCESS_RATES: [u32; 3] = [88_200, 176_400, 352_800];
/// The preprocessing feed rate for a profile with no settings file at all.
/// Existing profiles keep the rate they had (see `spectrum::dsd_rates_from`).
pub const DEFAULT_PREPROCESS_RATE: u32 = 88_200;
/// The one rate both consumers used before they were separated, and what a
/// settings file that names no rate meant then (and so still means).
pub const LEGACY_ANALYSIS_RATE: u32 = 176_400;

/// The output rate actually produced for a DSD source rate and requested
/// target: `dsd_rate / (8 × 2^k)` with `k` chosen nearest the target.
pub fn analysis_rate_for(dsd_rate: u32, target: u32) -> u32 {
    (0..=6u32)
        .map(|k| dsd_rate / (8 << k))
        .min_by_key(|&r| r.abs_diff(target))
        .unwrap_or(dsd_rate / 16)
}

fn halvings_for(dsd_rate: u32, target: u32) -> u32 {
    (0..=6u32)
        .min_by_key(|&k| (dsd_rate / (8 << k)).abs_diff(target))
        .unwrap_or(1)
}

// ---------------------------------------------------------------------------
// Filter design (windowed sinc)
// ---------------------------------------------------------------------------

/// Blackman window value at tap `j` of an `n`-tap filter.
fn blackman(j: usize, n: usize) -> f64 {
    let x = j as f64 / (n - 1) as f64;
    0.42 - 0.5 * (2.0 * std::f64::consts::PI * x).cos()
        + 0.08 * (4.0 * std::f64::consts::PI * x).cos()
}

/// Symmetric low-pass FIR: `n` taps, cutoff `fc` (cycles/sample of the input
/// rate), Blackman-windowed sinc, normalised to unity DC gain.
fn design_lowpass(n: usize, fc: f64) -> Vec<f32> {
    let c = (n - 1) as f64 / 2.0;
    let mut taps: Vec<f64> = (0..n)
        .map(|j| {
            let t = j as f64 - c;
            let sinc = if t.abs() < 1e-9 {
                2.0 * fc
            } else {
                (2.0 * std::f64::consts::PI * fc * t).sin() / (std::f64::consts::PI * t)
            };
            sinc * blackman(j, n)
        })
        .collect();
    let sum: f64 = taps.iter().sum();
    for t in &mut taps {
        *t /= sum;
    }
    taps.into_iter().map(|t| t as f32).collect()
}

// ---------------------------------------------------------------------------
// Stage 1: 1-bit ÷8 via byte LUTs
// ---------------------------------------------------------------------------

/// Stage-1 filter length: 16 history bytes = 128 taps.
const S1_BYTES: usize = 16;
const S1_TAPS: usize = S1_BYTES * 8;
/// Stage-1 cutoff (fraction of the DSD rate): 0.45 / 8, which is 0.9 × the ÷8
/// output Nyquist (0.5 / 8).
/// With 128 Blackman taps the stopband starts around 0.077 — everything that
/// can fold into the final analysis band (≤ ¼ of the stage-1 output rate
/// whenever at least one ÷2 stage follows) is fully attenuated.
const S1_CUTOFF: f64 = 0.45 / 8.0;

/// Per-group byte tables: `lut[g][byte]` = Σ taps[8g+i] × (±1 per bit i),
/// where bit `i` of a history byte is the sample at lag `8g + i` (the
/// reader's bytes are MSB-first, so the LSB is the newest sample of a byte).
struct Stage1 {
    luts: Box<[[f32; 256]; S1_BYTES]>,
}

impl Stage1 {
    fn new() -> Self {
        let taps = design_lowpass(S1_TAPS, S1_CUTOFF);
        let mut luts = Box::new([[0.0f32; 256]; S1_BYTES]);
        for (g, lut) in luts.iter_mut().enumerate() {
            for (byte, slot) in lut.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (i, &tap) in taps[g * 8..g * 8 + 8].iter().enumerate() {
                    let bit = (byte >> i) & 1;
                    acc += if bit == 1 { tap } else { -tap };
                }
                *slot = acc;
            }
        }
        Stage1 { luts }
    }

    /// Push one newest byte and evaluate the 128-tap filter without shifting the
    /// 16-byte ring (`pos` wraps modulo power-of-two `S1_BYTES`, mirrored across
    /// `2 * S1_BYTES` so `&hist.bytes[p..p + S1_BYTES]` is always contiguous).
    #[inline]
    fn push_eval(&self, hist: &mut Stage1Ring, byte: u8) -> f32 {
        let p = hist.pos.wrapping_sub(1) & (S1_BYTES - 1);
        hist.pos = p;
        hist.bytes[p] = byte;
        hist.bytes[p + S1_BYTES] = byte;
        let win = &hist.bytes[p..p + S1_BYTES];
        let mut acc = 0.0f32;
        for (lut, &b) in self.luts.iter().zip(win) {
            acc += lut[b as usize];
        }
        acc
    }
}

#[derive(Clone)]
struct Stage1Ring {
    bytes: [u8; 2 * S1_BYTES],
    pos: usize,
}

impl Stage1Ring {
    fn new_silenced() -> Self {
        Stage1Ring { bytes: [DSD_SILENCE; 2 * S1_BYTES], pos: 0 }
    }

    fn reset(&mut self) {
        self.bytes = [DSD_SILENCE; 2 * S1_BYTES];
        self.pos = 0;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: half-band ÷2
// ---------------------------------------------------------------------------

/// Half-band FIR length (odd). fc = 0.25 makes every even-offset tap zero
/// except the centre, so only ~N/4 multiplies survive per output.
const HB_TAPS: usize = 63;

/// The 31 fixed nonzero tap indices of the 63-tap Blackman half-band filter
/// (`fc = 0.25`): even indices `2, 4, ..., 30`, centre `31`, and even indices
/// `32, 34, ..., 60`.
const HB_NONZERO_INDICES: [usize; 31] = [
    2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    31,
    32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60,
];

/// One ÷2 half-band decimator: mirrored double-length delay line eliminates
/// modulo `% HB_TAPS` on every tap during convolution. `push` consumes one
/// input and yields an output on every second sample.
struct Halfband {
    ring: [f32; 2 * HB_TAPS],
    pos: usize,
    phase: bool,
}

/// The nonzero (offset, coefficient) pairs of the half-band filter, shared
/// by every instance.
struct HalfbandCoeffs {
    #[cfg(test)]
    pairs: Vec<(usize, f32)>,
    taps31: [f32; 31],
}

impl HalfbandCoeffs {
    fn new() -> Self {
        let taps = design_lowpass(HB_TAPS, 0.25);
        let pairs: Vec<(usize, f32)> = taps
            .iter()
            .enumerate()
            .filter(|&(_, &t)| t.abs() > 1e-9)
            .map(|(j, &t)| (j, t))
            .collect();
        // `Halfband::push` reads these 31 positions unrolled: a filter whose
        // nonzero taps sat anywhere else would be read wrong, not slowly.
        assert_eq!(pairs.iter().map(|&(j, _)| j).collect::<Vec<_>>(), HB_NONZERO_INDICES, "half-band taps moved");
        let taps31 = std::array::from_fn(|i| pairs[i].1);
        HalfbandCoeffs {
            #[cfg(test)]
            pairs,
            taps31,
        }
    }
}

impl Halfband {
    fn new() -> Self {
        Halfband { ring: [0.0; 2 * HB_TAPS], pos: 0, phase: false }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.pos = 0;
        self.phase = false;
    }

    #[inline]
    fn push(&mut self, x: f32, co: &HalfbandCoeffs) -> Option<f32> {
        self.ring[self.pos] = x;
        self.ring[self.pos + HB_TAPS] = x;
        self.pos += 1;
        if self.pos == HB_TAPS {
            self.pos = 0;
        }
        self.phase = !self.phase;
        if self.phase {
            return None;
        }
        // `ring[pos..pos + HB_TAPS]` holds oldest-to-newest contiguously via
        // the double-buffered mirror; taps are symmetric so orientation matches.
        let win = &self.ring[self.pos..self.pos + HB_TAPS];
        let c = &co.taps31;
        let mut acc = 0.0f32;
        acc += c[0] * win[2];
        acc += c[1] * win[4];
        acc += c[2] * win[6];
        acc += c[3] * win[8];
        acc += c[4] * win[10];
        acc += c[5] * win[12];
        acc += c[6] * win[14];
        acc += c[7] * win[16];
        acc += c[8] * win[18];
        acc += c[9] * win[20];
        acc += c[10] * win[22];
        acc += c[11] * win[24];
        acc += c[12] * win[26];
        acc += c[13] * win[28];
        acc += c[14] * win[30];
        acc += c[15] * win[31];
        acc += c[16] * win[32];
        acc += c[17] * win[34];
        acc += c[18] * win[36];
        acc += c[19] * win[38];
        acc += c[20] * win[40];
        acc += c[21] * win[42];
        acc += c[22] * win[44];
        acc += c[23] * win[46];
        acc += c[24] * win[48];
        acc += c[25] * win[50];
        acc += c[26] * win[52];
        acc += c[27] * win[54];
        acc += c[28] * win[56];
        acc += c[29] * win[58];
        acc += c[30] * win[60];
        Some(acc)
    }
}

// ---------------------------------------------------------------------------
// The full source
// ---------------------------------------------------------------------------

/// Streams a DSD file as interleaved f32 PCM at the analysis rate. Implements
/// `Iterator<Item = f32>` so it slots in wherever a rodio decoder's sample
/// stream would.
pub struct DsdPcmSource<R: Read + Seek> {
    reader: DsdReader<R>,
    stage1: Stage1,
    hb_coeffs: HalfbandCoeffs,
    /// Per-channel stage-1 byte history circular ring.
    hist: Vec<Stage1Ring>,
    /// `cascade[k][ch]` — the k-th ÷2 stage's state for each channel.
    cascade: Vec<Vec<Halfband>>,
    channels: usize,
    out_rate: u32,
    /// Interleaved frames read from the container, consumed in chunks.
    inbuf: Vec<u8>,
    in_pos: usize,
    in_len: usize,
    /// Finished output samples (interleaved), drained sequentially via `out_pos`.
    outbuf: Vec<f32>,
    out_pos: usize,
    eof: bool,
    /// The cascade's phase counter at this file's frame 0, mod 2^halvings:
    /// 0 for a fresh decode, the predecessor's end phase for a continued one.
    grid: u64,
    /// Set once this source's filter state stops being the one a
    /// [`Continuity`] taken from it describes (a seek, a read error, a
    /// continuation that fell back). Shared with whoever continues it.
    off_grid: Arc<AtomicBool>,
    /// The predecessor's `off_grid`, for a continued source: checked once,
    /// before the first input is decimated (see `pump`).
    prev_off_grid: Option<Arc<AtomicBool>>,
    /// Whether that check has been made (or there is nothing to check).
    link_checked: bool,
}

/// What a following track needs to continue this one's filters across a
/// gapless join (see [`DsdPcmSource::continue_from`]). Taken on the control
/// thread before the source is handed to the mixer.
#[derive(Clone)]
pub struct Continuity {
    dsd_rate: u32,
    channels: usize,
    halvings: usize,
    frames: u64,
    grid: u64,
    /// Whole bytes per channel (sample count a multiple of 8) and not
    /// truncated: only then is the file's end a byte boundary the next file
    /// can continue from.
    whole: bool,
    off_grid: Arc<AtomicBool>,
}

pub type DsdFilePcmSource = DsdPcmSource<BufReader<File>>;

/// Open a DSD file as a PCM sample stream near `target_rate`.
pub fn open_pcm_source(path: &Path, target_rate: u32) -> Result<DsdFilePcmSource, String> {
    DsdPcmSource::new(super::open_reader(path)?, target_rate)
}

/// [`open_pcm_source`] for a file that is already open (see
/// `dsd::open_reader_file`).
pub fn open_pcm_source_file(f: std::fs::File, target_rate: u32) -> Result<DsdFilePcmSource, String> {
    DsdPcmSource::new(super::open_reader_file(f)?, target_rate)
}

impl<R: Read + Seek> DsdPcmSource<R> {
    pub fn new(reader: DsdReader<R>, target_rate: u32) -> Result<Self, String> {
        let info = reader.info().clone();
        let halvings = halvings_for(info.sample_rate, target_rate);
        Self::with_halvings(reader, halvings as usize)
    }

    fn with_halvings(reader: DsdReader<R>, halvings: usize) -> Result<Self, String> {
        let info = reader.info().clone();
        let channels = info.channels as usize;
        let out_rate = info.sample_rate / (8 << halvings);
        if out_rate == 0 {
            return Err("DSD rate too low to decimate".into());
        }
        // Prime the bit history with DSD silence so the filter warm-up sits
        // at ≈0 instead of the −FS thump all-zero bits would produce.
        let hist = vec![Stage1Ring::new_silenced(); channels];
        let cascade = (0..halvings)
            .map(|_| (0..channels).map(|_| Halfband::new()).collect())
            .collect();
        Ok(DsdPcmSource {
            reader,
            stage1: Stage1::new(),
            hb_coeffs: HalfbandCoeffs::new(),
            hist,
            cascade,
            channels,
            out_rate,
            inbuf: vec![0u8; 4096 * channels],
            in_pos: 0,
            in_len: 0,
            outbuf: Vec::with_capacity(4096 * channels),
            out_pos: 0,
            eof: false,
            grid: 0,
            off_grid: Arc::new(AtomicBool::new(false)),
            prev_off_grid: None,
            link_checked: true,
        })
    }

    /// This source's state for a gapless successor. Call before the source
    /// is handed to the mixer.
    pub fn continuity(&self) -> Continuity {
        let info = self.reader.info();
        Continuity {
            dsd_rate: info.sample_rate,
            channels: self.channels,
            halvings: self.cascade.len(),
            frames: info.total_frames(),
            grid: self.grid,
            whole: info.sample_count % 8 == 0 && !info.is_truncated(),
            off_grid: Arc::clone(&self.off_grid),
        }
    }

    /// Continue the decimator of the track before (`prev`, read again through
    /// `prev_reader`) instead of starting from silence, so that the PCM of the
    /// two files played back to back is bit for bit the PCM of their
    /// concatenated DSD decoded in one go.
    ///
    /// Every filter here is FIR, so the state at the end of `prev` is a
    /// function of its last few thousand frames and of the cascade's phase
    /// counter: a fresh decoder run over a tail that starts where that
    /// counter is 0 ends in exactly the state the real one did. That replay
    /// runs here, on the caller's thread; the audio thread only does one
    /// atomic load before its first output (`pump`).
    ///
    /// Returns false, leaving this source exactly as `new` made it, unless
    /// both files have the same DSD rate, channel count and decimation, the
    /// predecessor ends on a whole byte, was decoded from its start without
    /// a seek or read error, and is long enough to replay. If the predecessor
    /// is seeked after this (before this source produces anything), this
    /// source drops the carried state on its first `pump` and plays as a
    /// fresh decode.
    pub fn continue_from<R2: Read + Seek>(&mut self, prev_reader: DsdReader<R2>, prev: &Continuity) -> bool {
        // Only a source that is still exactly as `new` made it.
        if self.off_grid.load(Ordering::Acquire)
            || self.prev_off_grid.is_some()
            || self.reader.frames_read() != 0
            || self.in_len != 0
        {
            return false;
        }
        let pi = prev_reader.info();
        if prev.dsd_rate != self.reader.info().sample_rate
            || prev.channels != self.channels
            || prev.halvings != self.cascade.len()
            || !prev.whole
            || pi.sample_rate != prev.dsd_rate
            || pi.channels as usize != prev.channels
            || pi.total_frames() != prev.frames
            || prev.off_grid.load(Ordering::Acquire)
        {
            return false;
        }
        let m = 1u64 << prev.halvings;
        // Frames of real input after which every ring holds only real data:
        // stage 1 needs 16 bytes, half-band stage k needs 63 inputs, each of
        // which costs 2^k frames (15 + 63·(2^K − 1) exactly; this is more).
        let need = S1_BYTES as u64 + HB_TAPS as u64 * m;
        // First frame at which the predecessor's phase counter is 0.
        let r0 = (m - prev.grid % m) % m;
        if prev.frames < r0 + need {
            return false;
        }
        let start = r0 + (prev.frames - need - r0) / m * m;
        let Ok(mut replay) = DsdPcmSource::with_halvings(prev_reader, prev.halvings) else { return false };
        if replay.reader.seek_to_frame(start).is_err() {
            return false;
        }
        for _ in replay.by_ref() {}
        if replay.off_grid.load(Ordering::Relaxed) || replay.reader.frames_read() != prev.frames {
            return false;
        }
        self.hist = replay.hist;
        self.cascade = replay.cascade;
        self.grid = (prev.grid + prev.frames) % m;
        self.prev_off_grid = Some(Arc::clone(&prev.off_grid));
        self.link_checked = false;
        true
    }

    /// The filters back to the state `new` primes them with.
    fn reset_filters(&mut self) {
        for h in self.hist.iter_mut() {
            h.reset();
        }
        for stage in self.cascade.iter_mut() {
            for hb in stage.iter_mut() {
                hb.reset();
            }
        }
    }

    pub fn out_rate(&self) -> u32 { self.out_rate }
    pub fn channels(&self) -> usize { self.channels }

    /// Track length (from the DSD header's sample count).
    pub fn duration(&self) -> std::time::Duration {
        self.reader.info().duration()
    }

    /// Expected total output samples (all channels) — a progress hint.
    pub fn total_out_samples(&self) -> u64 {
        let per_ch = self.reader.total_frames() / (1 << self.cascade.len());
        per_ch * self.channels as u64
    }

    /// Jump to a time position. DSD is byte-addressable, so this is instant:
    /// seek the reader and restart the filters from their primed state (the
    /// few-ms warm-up transient sits at ≈0 thanks to the silence priming).
    pub fn seek_to_time(&mut self, pos: std::time::Duration) -> std::io::Result<()> {
        let info = self.reader.info();
        // Reader frames are bytes-per-channel = 8 DSD samples.
        let frame = (pos.as_secs_f64() * info.sample_rate as f64 / 8.0) as u64;
        // Off the grid a successor may have been primed for, and no carried
        // state to check any more: the filters restart below either way.
        self.off_grid.store(true, Ordering::Release);
        self.link_checked = true;
        self.reader.seek_to_frame(frame)?;
        self.reset_filters();
        self.in_pos = 0;
        self.in_len = 0;
        self.outbuf.clear();
        self.out_pos = 0;
        self.eof = false;
        Ok(())
    }

    /// Process buffered input frames until the out queue has something or
    /// input is exhausted.
    fn pump(&mut self) {
        if !self.link_checked {
            // A continued source, before its first input: if the track before
            // was seeked after this one was primed, its end is not the state
            // the priming replayed, so play as a fresh decode (and say so to
            // any successor). One atomic load; no allocation, no lock.
            self.link_checked = true;
            if self.prev_off_grid.as_ref().is_some_and(|f| f.load(Ordering::Acquire)) {
                self.reset_filters();
                self.grid = 0;
                self.off_grid.store(true, Ordering::Release);
            }
        }
        self.outbuf.clear();
        self.out_pos = 0;
        while self.outbuf.is_empty() {
            if self.in_pos >= self.in_len {
                if self.eof {
                    return;
                }
                match self.reader.read_frames(&mut self.inbuf) {
                    Ok(0) => { self.eof = true; return; }
                    Err(_) => {
                        self.off_grid.store(true, Ordering::Release);
                        self.eof = true;
                        return;
                    }
                    Ok(n) => { self.in_len = n * self.channels; self.in_pos = 0; }
                }
            }
            let ch = self.channels;
            let fast = fast_paths();
            if fast && ch == 2 && self.cascade.len() == 1 {
                let [h0, h1] = &mut self.hist[0..2] else { unreachable!() };
                let [s0_0, s0_1] = &mut self.cascade[0][0..2] else { unreachable!() };
                while self.in_pos + 2 <= self.in_len {
                    let b0 = self.inbuf[self.in_pos];
                    let b1 = self.inbuf[self.in_pos + 1];
                    self.in_pos += 2;
                    let v0 = self.stage1.push_eval(h0, b0);
                    if let Some(y0) = s0_0.push(v0, &self.hb_coeffs) {
                        self.outbuf.push(y0);
                    }
                    let v1 = self.stage1.push_eval(h1, b1);
                    if let Some(y1) = s0_1.push(v1, &self.hb_coeffs) {
                        self.outbuf.push(y1);
                    }
                }
            } else if fast && ch == 2 && self.cascade.len() == 2 {
                let [h0, h1] = &mut self.hist[0..2] else { unreachable!() };
                let [st0, st1] = &mut self.cascade[0..2] else { unreachable!() };
                let [s0_0, s0_1] = &mut st0[0..2] else { unreachable!() };
                let [s1_0, s1_1] = &mut st1[0..2] else { unreachable!() };
                while self.in_pos + 2 <= self.in_len {
                    let b0 = self.inbuf[self.in_pos];
                    let b1 = self.inbuf[self.in_pos + 1];
                    self.in_pos += 2;
                    let v0 = self.stage1.push_eval(h0, b0);
                    if let Some(m0) = s0_0.push(v0, &self.hb_coeffs)
                        && let Some(y0) = s1_0.push(m0, &self.hb_coeffs)
                    {
                        self.outbuf.push(y0);
                    }
                    let v1 = self.stage1.push_eval(h1, b1);
                    if let Some(m1) = s0_1.push(v1, &self.hb_coeffs)
                        && let Some(y1) = s1_1.push(m1, &self.hb_coeffs)
                    {
                        self.outbuf.push(y1);
                    }
                }
            } else if fast && ch == 2 && self.cascade.len() == 3 {
                // DSD256 → 176.4k (the default fallback): the 2-stage path
                // above with one more halving, same order of operations.
                let [h0, h1] = &mut self.hist[0..2] else { unreachable!() };
                let [st0, st1, st2] = &mut self.cascade[0..3] else { unreachable!() };
                let [s0_0, s0_1] = &mut st0[0..2] else { unreachable!() };
                let [s1_0, s1_1] = &mut st1[0..2] else { unreachable!() };
                let [s2_0, s2_1] = &mut st2[0..2] else { unreachable!() };
                while self.in_pos + 2 <= self.in_len {
                    let b0 = self.inbuf[self.in_pos];
                    let b1 = self.inbuf[self.in_pos + 1];
                    self.in_pos += 2;
                    let v0 = self.stage1.push_eval(h0, b0);
                    if let Some(m0) = s0_0.push(v0, &self.hb_coeffs)
                        && let Some(n0) = s1_0.push(m0, &self.hb_coeffs)
                        && let Some(y0) = s2_0.push(n0, &self.hb_coeffs)
                    {
                        self.outbuf.push(y0);
                    }
                    let v1 = self.stage1.push_eval(h1, b1);
                    if let Some(m1) = s0_1.push(v1, &self.hb_coeffs)
                        && let Some(n1) = s1_1.push(m1, &self.hb_coeffs)
                        && let Some(y1) = s2_1.push(n1, &self.hb_coeffs)
                    {
                        self.outbuf.push(y1);
                    }
                }
            } else {
                while self.in_pos + ch <= self.in_len {
                    let frame = &self.inbuf[self.in_pos..self.in_pos + ch];
                    self.in_pos += ch;
                    for (c, &byte) in frame.iter().enumerate() {
                        let mut v = self.stage1.push_eval(&mut self.hist[c], byte);
                        let mut alive = true;
                        for stage in self.cascade.iter_mut() {
                            match stage[c].push(v, &self.hb_coeffs) {
                                Some(next) => v = next,
                                None => { alive = false; break; }
                            }
                        }
                        if alive {
                            self.outbuf.push(v);
                        }
                    }
                    if !self.outbuf.is_empty() && self.in_pos + ch > self.in_len {
                        break;
                    }
                }
            }
            if !self.outbuf.is_empty() {
                return;
            }
        }
    }
}

/// Whether `pump` may take its stereo fast paths. Always on in the product;
/// a test can turn them off on its own thread to get the generic per-channel
/// loop as the reference the fast paths must match bit for bit.
#[cfg(not(test))]
#[inline(always)]
fn fast_paths() -> bool { true }

#[cfg(test)]
thread_local! {
    static FORCE_GENERIC: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn fast_paths() -> bool { !FORCE_GENERIC.with(|f| f.get()) }

impl<R: Read + Seek> Iterator for DsdPcmSource<R> {
    type Item = f32;

    fn next(&mut self) -> Option<f32> {
        if self.out_pos >= self.outbuf.len() {
            self.pump();
            if self.out_pos >= self.outbuf.len() {
                return None;
            }
        }
        let v = self.outbuf[self.out_pos];
        self.out_pos += 1;
        Some(v)
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::super::{parse_dsf, tests::make_dsf, DSD64_RATE};
    use super::*;
    use std::io::Cursor;

    fn source_from_bytes(
        ch_bytes: &[Vec<u8>], // per-channel byte streams (MSB-first temporal)
        rate: u32,
        target: u32,
    ) -> DsdPcmSource<Cursor<Vec<u8>>> {
        // Build via a DSF container (LSB-first storage, so reverse bits here;
        // the reader reverses them back).
        let block = ch_bytes[0].len();
        let blocks = vec![ch_bytes
            .iter()
            .map(|b| b.iter().map(|x| x.reverse_bits()).collect())
            .collect()];
        let file = make_dsf(
            ch_bytes.len() as u32, rate, 1,
            (block * 8) as u64, block as u32, &blocks, None,
        );
        let info = parse_dsf(&mut Cursor::new(&file)).unwrap();
        let reader = DsdReader::new(Cursor::new(file), info).unwrap();
        DsdPcmSource::new(reader, target).unwrap()
    }

    #[test]
    fn rate_mapping() {
        assert_eq!(analysis_rate_for(2_822_400, 176_400), 176_400); // DSD64 ÷16
        assert_eq!(analysis_rate_for(2_822_400, 352_800), 352_800); // DSD64 ÷8
        assert_eq!(analysis_rate_for(5_644_800, 176_400), 176_400); // DSD128 ÷32
        assert_eq!(analysis_rate_for(5_644_800, 352_800), 352_800);
        assert_eq!(analysis_rate_for(11_289_600, 176_400), 176_400); // DSD256 ÷64
        assert_eq!(analysis_rate_for(22_579_200, 176_400), 176_400); // DSD512 ÷128
        // 48k-family lands on its own integer sub-multiples.
        assert_eq!(analysis_rate_for(3_072_000, 176_400), 192_000);
        assert_eq!(analysis_rate_for(3_072_000, 352_800), 384_000);
    }

    /// Run `f` with `pump`'s stereo fast paths off (this thread only).
    fn with_generic_pump<T>(f: impl FnOnce() -> T) -> T {
        super::FORCE_GENERIC.with(|g| g.set(true));
        let out = f();
        super::FORCE_GENERIC.with(|g| g.set(false));
        out
    }

    #[test]
    fn stereo_fast_paths_match_generic_pump_bit_for_bit() {
        use std::time::Duration;
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next_u8 = || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 56) as u8
        };
        // Every DSD rate to both targets, so every cascade length the player
        // can build (the fast paths among them) is compared.
        let mut lengths = std::collections::BTreeSet::new();
        for &(rate, target) in &[
            (DSD64_RATE, 352_800u32), (DSD64_RATE, 176_400),
            (DSD64_RATE * 2, 352_800), (DSD64_RATE * 2, 176_400),
            (DSD64_RATE * 4, 352_800), (DSD64_RATE * 4, 176_400),
            (DSD64_RATE * 8, 176_400),
        ] {
            let n_bytes = 12_288usize;
            let ch_bytes: Vec<Vec<u8>> = (0..2)
                .map(|_| (0..n_bytes).map(|_| next_u8()).collect())
                .collect();
            let fast_src = source_from_bytes(&ch_bytes, rate, target);
            lengths.insert(fast_src.cascade.len());

            // Whole stream.
            let fast: Vec<u32> = fast_src.map(f32::to_bits).collect();
            let generic: Vec<u32> = with_generic_pump(|| {
                source_from_bytes(&ch_bytes, rate, target).map(f32::to_bits).collect()
            });
            assert!(fast.len() > 100, "only {} samples (rate={rate})", fast.len());
            assert_eq!(fast, generic, "full-stream mismatch rate={rate} target={target}");

            // Partial read, seeks at 65% and 25%, then drain. Each source is
            // pulled with the switch set for it.
            let total_dur = Duration::from_secs_f64(n_bytes as f64 * 8.0 / rate as f64);
            let pull = |generic: bool| -> Vec<u32> {
                let run = || {
                    let mut src = source_from_bytes(&ch_bytes, rate, target);
                    let mut got: Vec<u32> = (0..999)
                        .map_while(|_| src.next().map(f32::to_bits))
                        .collect();
                    for &frac in &[0.65, 0.25] {
                        src.seek_to_time(total_dur.mul_f64(frac)).unwrap();
                        got.extend((0..601).map_while(|_| src.next().map(f32::to_bits)));
                    }
                    got.extend(src.map(f32::to_bits));
                    got
                };
                if generic { with_generic_pump(run) } else { run() }
            };
            assert_eq!(pull(false), pull(true), "post-seek mismatch rate={rate} target={target}");
        }
        for fast_path in [1, 2, 3] {
            assert!(lengths.contains(&fast_path), "no case reached the {fast_path}-stage path: {lengths:?}");
        }
    }

    #[test]
    fn dc_levels() {
        // 4096 bytes ≈ 2048 output samples at ÷16; skip the filter warm-up.
        let n = 4096usize;
        let full = vec![0xFFu8; n];
        let silence = vec![0x69u8; n];
        for (bytes, expect) in [(&full, 1.0f32), (&silence, 0.0f32)] {
            let src = source_from_bytes(&[bytes.clone()], DSD64_RATE, 176_400);
            let out: Vec<f32> = src.collect();
            assert!(out.len() > 200, "only {} samples", out.len());
            for &v in &out[out.len() / 2..] {
                assert!(
                    (v - expect).abs() < 0.02,
                    "expected ≈{expect}, got {v}"
                );
            }
        }
    }

    #[test]
    fn stereo_channels_stay_independent_and_interleaved() {
        let n = 4096usize;
        let src = source_from_bytes(
            &[vec![0xFFu8; n], vec![0x00u8; n]],
            DSD64_RATE,
            176_400,
        );
        assert_eq!(src.channels(), 2);
        let out: Vec<f32> = src.collect();
        let tail = &out[out.len() / 2..];
        for pair in tail.chunks(2) {
            assert!(pair[0] > 0.95, "ch0 should be ≈+1, got {}", pair[0]);
            assert!(pair[1] < -0.95, "ch1 should be ≈−1, got {}", pair[1]);
        }
    }

    /// Goertzel magnitude (normalised amplitude) of `signal` at `freq`.
    fn goertzel(signal: &[f32], freq: f32, rate: f32) -> f32 {
        let w = 2.0 * std::f32::consts::PI * freq / rate;
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f32, 0.0f32);
        for &x in signal {
            let s0 = x + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        let power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        2.0 * power.max(0.0).sqrt() / signal.len() as f32
    }

    /// Encode a sine with a 1st-order sigma-delta modulator, decimate, and
    /// verify the tone comes back at the right frequency and level with a
    /// quiet floor elsewhere.
    #[test]
    fn sigma_delta_tone_round_trip() {
        for &target in &[176_400u32, 352_800] {
            let bits_n = DSD64_RATE as usize / 2; // 0.5 s
            let amp = 0.5f64;
            let f = 1000.0f64;
            let mut acc = 0.0f64;
            let mut bytes = vec![0u8; bits_n / 8];
            for (i, byte) in bytes.iter_mut().enumerate() {
                let mut b = 0u8;
                for k in 0..8 {
                    let n = i * 8 + k;
                    let x = amp * (2.0 * std::f64::consts::PI * f * n as f64
                        / DSD64_RATE as f64).sin();
                    let y = if acc + x >= 0.0 { 1.0 } else { -1.0 };
                    acc += x - y;
                    // MSB-first: earliest sample in the MSB.
                    b = (b << 1) | ((y > 0.0) as u8);
                }
                *byte = b;
            }
            let src = source_from_bytes(&[bytes], DSD64_RATE, target);
            let rate = src.out_rate() as f32;
            assert_eq!(rate as u32, target);
            let out: Vec<f32> = src.collect();
            let steady = &out[out.len() / 4..];

            let tone = goertzel(steady, 1000.0, rate);
            assert!(
                (tone - amp as f32).abs() < 0.05,
                "1 kHz tone at {target}: expected ≈0.5, got {tone}"
            );
            // Away from the tone the floor must be far down (the modulator's
            // shaped noise lives well above the audible band).
            for &probe in &[4_000.0f32, 10_000.0, 20_000.0] {
                let leak = goertzel(steady, probe, rate);
                assert!(
                    leak < 0.01,
                    "floor at {probe} Hz ({target}): {leak} too high vs tone {tone}"
                );
            }
        }
    }

    #[test]
    fn seek_lands_in_the_right_region() {
        use std::time::Duration;
        // First half DSD silence (≈0), second half all-ones (≈+1). Seeking to
        // 75% must yield ≈+1 immediately after the filter warm-up.
        let n = 8192usize; // bytes = 65536 samples ≈ 23 ms @ DSD64
        let mut bytes = vec![0x69u8; n];
        for b in &mut bytes[n / 2..] {
            *b = 0xFF;
        }
        let total = Duration::from_secs_f64(n as f64 * 8.0 / DSD64_RATE as f64);
        let mut src = source_from_bytes(&[bytes], DSD64_RATE, 176_400);
        src.seek_to_time(total.mul_f64(0.75)).unwrap();
        let out: Vec<f32> = src.collect();
        assert!(!out.is_empty());
        // Skip the filter's warm-up (≈ one filter length) and check the level.
        for &v in &out[out.len() / 2..] {
            assert!(v > 0.9, "expected ≈+1 after seek, got {v}");
        }
        // Roughly a quarter of the track should remain.
        let expect = n / 2 / 4; // ÷16 → bytes/2 outputs total, quarter remains
        assert!(
            (out.len() as i64 - expect as i64).unsigned_abs() <= 256,
            "expected ≈{expect} samples after 75% seek, got {}",
            out.len()
        );
    }

    #[test]
    fn output_length_tracks_decimation_ratio() {
        let n = 8192usize; // one channel, 65536 bits
        let src = source_from_bytes(&[vec![0x69u8; n]], DSD64_RATE, 176_400);
        let expect = n / 2; // ÷16 = bytes/2
        let got = src.count();
        assert!(
            (got as i64 - expect as i64).unsigned_abs() <= HB_TAPS as u64,
            "expected ≈{expect} samples, got {got}"
        );
    }

    // -----------------------------------------------------------------------
    // Verbatim old implementation from de4fcb3 (oracle for bit-for-bit test
    // and same-binary A/B timing)
    // -----------------------------------------------------------------------
    struct OldStage1 {
        luts: Vec<[f32; 256]>,
    }

    impl OldStage1 {
        fn new() -> Self {
            let taps = design_lowpass(S1_TAPS, S1_CUTOFF);
            let mut luts = vec![[0.0f32; 256]; S1_BYTES];
            for (g, lut) in luts.iter_mut().enumerate() {
                for (byte, slot) in lut.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for (i, &tap) in taps[g * 8..g * 8 + 8].iter().enumerate() {
                        let bit = (byte >> i) & 1;
                        acc += if bit == 1 { tap } else { -tap };
                    }
                    *slot = acc;
                }
            }
            OldStage1 { luts }
        }

        #[inline]
        fn eval(&self, hist: &[u8; S1_BYTES]) -> f32 {
            self.luts
                .iter()
                .zip(hist.iter())
                .map(|(lut, &b)| lut[b as usize])
                .sum()
        }
    }

    struct OldHalfband {
        ring: Vec<f32>,
        pos: usize,
        phase: bool,
    }

    impl OldHalfband {
        fn new() -> Self {
            OldHalfband { ring: vec![0.0; HB_TAPS], pos: 0, phase: false }
        }

        fn reset(&mut self) {
            self.ring.fill(0.0);
            self.pos = 0;
            self.phase = false;
        }

        #[inline]
        fn push(&mut self, x: f32, co: &HalfbandCoeffs) -> Option<f32> {
            self.ring[self.pos] = x;
            self.pos = (self.pos + 1) % HB_TAPS;
            self.phase = !self.phase;
            if self.phase {
                return None;
            }
            let mut acc = 0.0f32;
            for &(j, t) in &co.pairs {
                acc += t * self.ring[(self.pos + j) % HB_TAPS];
            }
            Some(acc)
        }
    }

    struct OldDsdPcmSource<R: Read + Seek> {
        reader: DsdReader<R>,
        stage1: OldStage1,
        hb_coeffs: HalfbandCoeffs,
        hist: Vec<[u8; S1_BYTES]>,
        cascade: Vec<Vec<OldHalfband>>,
        channels: usize,
        out_rate: u32,
        inbuf: Vec<u8>,
        in_pos: usize,
        in_len: usize,
        outbuf: std::collections::VecDeque<f32>,
        eof: bool,
    }

    impl<R: Read + Seek> OldDsdPcmSource<R> {
        fn new(reader: DsdReader<R>, target_rate: u32) -> Result<Self, String> {
            let info = reader.info().clone();
            let channels = info.channels as usize;
            let halvings = halvings_for(info.sample_rate, target_rate);
            let out_rate = info.sample_rate / (8 << halvings);
            if out_rate == 0 {
                return Err("DSD rate too low to decimate".into());
            }
            let hist = vec![[DSD_SILENCE; S1_BYTES]; channels];
            let cascade = (0..halvings)
                .map(|_| (0..channels).map(|_| OldHalfband::new()).collect())
                .collect();
            Ok(OldDsdPcmSource {
                reader,
                stage1: OldStage1::new(),
                hb_coeffs: HalfbandCoeffs::new(),
                hist,
                cascade,
                channels,
                out_rate,
                inbuf: vec![0u8; 4096 * channels],
                in_pos: 0,
                in_len: 0,
                outbuf: std::collections::VecDeque::new(),
                eof: false,
            })
        }

        fn seek_to_time(&mut self, pos: std::time::Duration) -> std::io::Result<()> {
            let info = self.reader.info();
            let frame = (pos.as_secs_f64() * info.sample_rate as f64 / 8.0) as u64;
            self.reader.seek_to_frame(frame)?;
            for h in self.hist.iter_mut() {
                *h = [DSD_SILENCE; S1_BYTES];
            }
            for stage in self.cascade.iter_mut() {
                for hb in stage.iter_mut() {
                    hb.reset();
                }
            }
            self.in_pos = 0;
            self.in_len = 0;
            self.outbuf.clear();
            self.eof = false;
            Ok(())
        }

        fn pump(&mut self) {
            while self.outbuf.is_empty() {
                if self.in_pos >= self.in_len {
                    if self.eof {
                        return;
                    }
                    match self.reader.read_frames(&mut self.inbuf) {
                        Ok(0) | Err(_) => { self.eof = true; return; }
                        Ok(n) => { self.in_len = n * self.channels; self.in_pos = 0; }
                    }
                }
                let ch = self.channels;
                while self.in_pos + ch <= self.in_len {
                    let frame = &self.inbuf[self.in_pos..self.in_pos + ch];
                    self.in_pos += ch;
                    for (c, &byte) in frame.iter().enumerate() {
                        let h = &mut self.hist[c];
                        h.copy_within(0..S1_BYTES - 1, 1);
                        h[0] = byte;
                        let mut v = self.stage1.eval(&self.hist[c]);
                        let mut alive = true;
                        for stage in self.cascade.iter_mut() {
                            match stage[c].push(v, &self.hb_coeffs) {
                                Some(next) => v = next,
                                None => { alive = false; break; }
                            }
                        }
                        if alive {
                            self.outbuf.push_back(v);
                        }
                    }
                    if !self.outbuf.is_empty() && self.in_pos + ch > self.in_len {
                        break;
                    }
                }
                if !self.outbuf.is_empty() {
                    return;
                }
            }
        }
    }

    impl<R: Read + Seek> Iterator for OldDsdPcmSource<R> {
        type Item = f32;

        fn next(&mut self) -> Option<f32> {
            if self.outbuf.is_empty() {
                self.pump();
            }
            self.outbuf.pop_front()
        }
    }

    fn old_source_from_bytes(
        ch_bytes: &[Vec<u8>],
        rate: u32,
        target: u32,
    ) -> OldDsdPcmSource<Cursor<Vec<u8>>> {
        let block = ch_bytes[0].len();
        let blocks = vec![ch_bytes
            .iter()
            .map(|b| b.iter().map(|x| x.reverse_bits()).collect())
            .collect()];
        let file = make_dsf(
            ch_bytes.len() as u32, rate, 1,
            (block * 8) as u64, block as u32, &blocks, None,
        );
        let info = parse_dsf(&mut Cursor::new(&file)).unwrap();
        let reader = DsdReader::new(Cursor::new(file), info).unwrap();
        OldDsdPcmSource::new(reader, target).unwrap()
    }

    #[test]
    fn new_decimator_matches_unchanged_old_code_bit_for_bit() {
        use std::time::Duration;
        let dsd128_rate = DSD64_RATE * 2;
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 56) as u8
        };

        for &ch in &[1usize, 2, 6] {
            for &(rate, target) in &[
                (DSD64_RATE, 88_200u32),
                (DSD64_RATE, 176_400),
                (DSD64_RATE, 352_800),
                (dsd128_rate, 88_200),
                (dsd128_rate, 176_400),
                (dsd128_rate, 352_800),
            ] {
                let n_bytes = 12_288usize;
                let ch_bytes: Vec<Vec<u8>> = (0..ch)
                    .map(|_| (0..n_bytes).map(|_| next_u8()).collect())
                    .collect();

                // 1. Full stream from start to EOF.
                let new_out: Vec<f32> = source_from_bytes(&ch_bytes, rate, target).collect();
                let old_out: Vec<f32> = old_source_from_bytes(&ch_bytes, rate, target).collect();
                assert_eq!(new_out.len(), old_out.len(), "length mismatch ch={ch} rate={rate} target={target}");
                for (i, (&n_val, &o_val)) in new_out.iter().zip(old_out.iter()).enumerate() {
                    assert_eq!(
                        n_val.to_bits(),
                        o_val.to_bits(),
                        "bit mismatch at sample {i} (ch={ch}, rate={rate}, target={target}): new={n_val} old={o_val}"
                    );
                }

                // 2. Partial read, seek + reset at 25% and 65%, then drain to EOF.
                let total_dur = Duration::from_secs_f64(n_bytes as f64 * 8.0 / rate as f64);
                let mut new_src = source_from_bytes(&ch_bytes, rate, target);
                let mut old_src = old_source_from_bytes(&ch_bytes, rate, target);
                assert_eq!(new_src.out_rate(), old_src.out_rate);
                for _ in 0..500 * ch {
                    assert_eq!(
                        new_src.next().map(f32::to_bits),
                        old_src.next().map(f32::to_bits),
                    );
                }
                for &frac in &[0.65, 0.25] {
                    new_src.seek_to_time(total_dur.mul_f64(frac)).unwrap();
                    old_src.seek_to_time(total_dur.mul_f64(frac)).unwrap();
                    for _ in 0..300 * ch {
                        assert_eq!(
                            new_src.next().map(f32::to_bits),
                            old_src.next().map(f32::to_bits),
                        );
                    }
                }
                let rem_new: Vec<u32> = new_src.map(f32::to_bits).collect();
                let rem_old: Vec<u32> = old_src.map(f32::to_bits).collect();
                assert_eq!(rem_new, rem_old, "post-seek remainder mismatch ch={ch} rate={rate} target={target}");
            }
        }
    }

    #[test]
    #[ignore = "same-binary A/B benchmark on real music modulated to DSD64 and DSD128"]
    fn bench_dsd_ab_real_music() {
        use std::hint::black_box;
        use std::sync::atomic::{AtomicBool, AtomicU32};
        use std::time::Instant;

        let track_path = std::path::Path::new(r"C:\Users\PC\Documents\ASYN\Audio Archive\01 - Koi no Wana.flac");
        let cancel = AtomicBool::new(false);
        let prog = AtomicU32::new(0);
        let mut pcm_l = Vec::new();
        let mut pcm_r = Vec::new();
        let mut pcm_sr = 44_100u32;
        crate::measure::each_block(track_path, &cancel, &prog, |sr, ch, samples| {
            pcm_sr = sr;
            if pcm_l.len() < (sr as usize) * 10 {
                for frame in samples.chunks(ch.max(1)) {
                    if pcm_l.len() >= (sr as usize) * 10 {
                        break;
                    }
                    pcm_l.push(frame[0]);
                    pcm_r.push(if ch > 1 { frame[1] } else { frame[0] });
                }
            }
        }).expect("read real music track");
        assert!(!pcm_l.is_empty());
        let secs = pcm_l.len() as f64 / pcm_sr as f64;
        println!("Decoded {:.2}s real music ({} frames @ {} Hz) from {}", secs, pcm_l.len(), pcm_sr, track_path.display());

        // Modulate real stereo PCM into 1-bit DSD bytes (1st-order sigma-delta with linear upsampling)
        let modulate_stereo = |os_factor: usize| -> Vec<Vec<u8>> {
            let total_bits = pcm_l.len() * os_factor;
            let n_bytes = total_bits / 8;
            let mut out = vec![vec![0u8; n_bytes]; 2];
            for (ch_idx, src_pcm) in [&pcm_l, &pcm_r].into_iter().enumerate() {
                let mut acc = 0.0f64;
                for (bi, slot) in out[ch_idx].iter_mut().enumerate() {
                    let mut b = 0u8;
                    for k in 0..8 {
                        let bit_idx = bi * 8 + k;
                        let pcm_pos = bit_idx / os_factor;
                        let x = (src_pcm[pcm_pos.min(src_pcm.len() - 1)] as f64) * 0.5;
                        let y = if acc + x >= 0.0 { 1.0 } else { -1.0 };
                        acc += x - y;
                        b = (b << 1) | ((y > 0.0) as u8);
                    }
                    *slot = b;
                }
            }
            out
        };

        for (label, dsd_rate, os_factor, target) in [
            ("DSD64->88.2k (default preprocess)", DSD64_RATE, 64usize, 88_200u32),
            ("DSD64->176.4k (default fallback)", DSD64_RATE, 64usize, 176_400u32),
            ("DSD128->176.4k", DSD64_RATE * 2, 128usize, 176_400u32),
        ] {
            let ch_bytes = modulate_stereo(os_factor);
            let blk_sz = 4096usize;
            let n_blks = ch_bytes[0].len() / blk_sz;
            let total_bytes = n_blks * blk_sz;
            let blocks: Vec<Vec<Vec<u8>>> = (0..n_blks)
                .map(|bi| {
                    let s = bi * blk_sz;
                    ch_bytes
                        .iter()
                        .map(|b| b[s..s + blk_sz].iter().map(|x| x.reverse_bits()).collect())
                        .collect()
                })
                .collect();
            let dsf_bytes = make_dsf(
                2, dsd_rate, 1,
                (total_bytes * 8) as u64, blk_sz as u32, &blocks, None,
            );

            // Verify bit-for-bit equality on the real music DSD stream first
            {
                let info1 = parse_dsf(&mut Cursor::new(&dsf_bytes)).unwrap();
                let r1 = DsdReader::new(Cursor::new(dsf_bytes.clone()), info1).unwrap();
                let new_v: Vec<u32> = DsdPcmSource::new(r1, target).unwrap().map(f32::to_bits).collect();

                let info2 = parse_dsf(&mut Cursor::new(&dsf_bytes)).unwrap();
                let r2 = DsdReader::new(Cursor::new(dsf_bytes.clone()), info2).unwrap();
                let old_v: Vec<u32> = OldDsdPcmSource::new(r2, target).unwrap().map(f32::to_bits).collect();

                assert_eq!(new_v.len(), old_v.len());
                let diffs = new_v.iter().zip(&old_v).filter(|(a, b)| a != b).count();
                assert_eq!(diffs, 0, "{label}: {diffs} bit differences on real music!");
                println!("\n=== {label}: {} output samples ({:.2}s stereo), bit_diffs=0 ===", new_v.len(), secs);
            }

            let run_old = || -> (f64, u32) {
                let info = parse_dsf(&mut Cursor::new(&dsf_bytes)).unwrap();
                let r = DsdReader::new(Cursor::new(&dsf_bytes), info).unwrap();
                let src = OldDsdPcmSource::new(r, target).unwrap();
                let t0 = Instant::now();
                let mut xor = 0u32;
                for s in src {
                    xor ^= black_box(s).to_bits();
                }
                (t0.elapsed().as_secs_f64() * 1e3, xor)
            };

            let run_new = || -> (f64, u32) {
                let info = parse_dsf(&mut Cursor::new(&dsf_bytes)).unwrap();
                let r = DsdReader::new(Cursor::new(&dsf_bytes), info).unwrap();
                let src = DsdPcmSource::new(r, target).unwrap();
                let t0 = Instant::now();
                let mut xor = 0u32;
                for s in src {
                    xor ^= black_box(s).to_bits();
                }
                (t0.elapsed().as_secs_f64() * 1e3, xor)
            };

            // Warm-up pair
            let _ = (run_old(), run_new());

            let mut old_ms = Vec::new();
            let mut new_ms = Vec::new();
            for pair in 0..5 {
                let (o, n, xo, xn) = if pair % 2 == 0 {
                    let (o, xo) = run_old();
                    let (n, xn) = run_new();
                    (o, n, xo, xn)
                } else {
                    let (n, xn) = run_new();
                    let (o, xo) = run_old();
                    (o, n, xo, xn)
                };
                assert_eq!(xo, xn);
                println!("  pair {}: old={o:.2}ms, new={n:.2}ms (xor={xo:#010x})", pair + 1);
                old_ms.push(o);
                new_ms.push(n);
            }
            old_ms.sort_by(f64::total_cmp);
            new_ms.sort_by(f64::total_cmp);
            let med_old = old_ms[old_ms.len() / 2];
            let med_new = new_ms[new_ms.len() / 2];
            let track216_old = med_old * (216.0 / secs);
            let track216_new = med_new * (216.0 / secs);
            let cpu_pct_old = (med_old / (secs * 1000.0)) * 100.0;
            let cpu_pct_new = (med_new / (secs * 1000.0)) * 100.0;
            println!(
                "  MEDIAN ({:.1}s audio): old={med_old:.2}ms -> new={med_new:.2}ms ({:.2}x, -{:.1}%)",
                secs, med_old / med_new, (1.0 - med_new / med_old) * 100.0
            );
            println!(
                "  Per 216s track: old={track216_old:.1}ms -> new={track216_new:.1}ms (saves {:.1}ms) | Playback 1-core CPU: {cpu_pct_old:.2}% -> {cpu_pct_new:.2}%",
                track216_old - track216_new
            );
        }
    }

    // -----------------------------------------------------------------------
    // Verbatim v1.6.2 (bd6fe0e) implementation (oracle for v1.6.2 -> v1.6.3)
    // -----------------------------------------------------------------------
    #[derive(Clone)]
    struct V162Stage1Ring {
        bytes: [u8; S1_BYTES],
        pos: usize,
    }

    impl V162Stage1Ring {
        fn new_silenced() -> Self {
            V162Stage1Ring { bytes: [DSD_SILENCE; S1_BYTES], pos: 0 }
        }
    }

    impl Stage1 {
        #[inline]
        fn v162_push_eval(&self, hist: &mut V162Stage1Ring, byte: u8) -> f32 {
            hist.pos = hist.pos.wrapping_sub(1) & (S1_BYTES - 1);
            hist.bytes[hist.pos] = byte;
            let p = hist.pos;
            let b = &hist.bytes;
            let mut acc = 0.0f32;
            for g in 0..S1_BYTES {
                acc += self.luts[g][b[(p + g) & (S1_BYTES - 1)] as usize];
            }
            acc
        }
    }

    impl Halfband {
        #[inline]
        fn v162_push(&mut self, x: f32, co: &HalfbandCoeffs) -> Option<f32> {
            self.ring[self.pos] = x;
            self.ring[self.pos + HB_TAPS] = x;
            self.pos += 1;
            if self.pos == HB_TAPS {
                self.pos = 0;
            }
            self.phase = !self.phase;
            if self.phase {
                return None;
            }
            let win = &self.ring[self.pos..self.pos + HB_TAPS];
            let mut acc = 0.0f32;
            for &(j, t) in &co.pairs {
                acc += t * win[j];
            }
            Some(acc)
        }
    }

    struct V162DsdPcmSource<R: Read + Seek> {
        reader: DsdReader<R>,
        stage1: Stage1,
        hb_coeffs: HalfbandCoeffs,
        hist: Vec<V162Stage1Ring>,
        cascade: Vec<Vec<Halfband>>,
        channels: usize,
        inbuf: Vec<u8>,
        in_pos: usize,
        in_len: usize,
        outbuf: Vec<f32>,
        out_pos: usize,
        eof: bool,
    }

    impl<R: Read + Seek> V162DsdPcmSource<R> {
        fn new(reader: DsdReader<R>, target_rate: u32) -> Result<Self, String> {
            let info = reader.info().clone();
            let channels = info.channels as usize;
            let halvings = halvings_for(info.sample_rate, target_rate);
            let out_rate = info.sample_rate / (8 << halvings);
            if out_rate == 0 {
                return Err("DSD rate too low to decimate".into());
            }
            let hist = vec![V162Stage1Ring::new_silenced(); channels];
            let cascade = (0..halvings)
                .map(|_| (0..channels).map(|_| Halfband::new()).collect())
                .collect();
            Ok(V162DsdPcmSource {
                reader,
                stage1: Stage1::new(),
                hb_coeffs: HalfbandCoeffs::new(),
                hist,
                cascade,
                channels,
                inbuf: vec![0u8; 4096 * channels],
                in_pos: 0,
                in_len: 0,
                outbuf: Vec::with_capacity(4096 * channels),
                out_pos: 0,
                eof: false,
            })
        }

        fn pump(&mut self) {
            self.outbuf.clear();
            self.out_pos = 0;
            while self.outbuf.is_empty() {
                if self.in_pos >= self.in_len {
                    if self.eof {
                        return;
                    }
                    match self.reader.read_frames(&mut self.inbuf) {
                        Ok(0) | Err(_) => { self.eof = true; return; }
                        Ok(n) => { self.in_len = n * self.channels; self.in_pos = 0; }
                    }
                }
                let ch = self.channels;
                while self.in_pos + ch <= self.in_len {
                    let frame = &self.inbuf[self.in_pos..self.in_pos + ch];
                    self.in_pos += ch;
                    for (c, &byte) in frame.iter().enumerate() {
                        let mut v = self.stage1.v162_push_eval(&mut self.hist[c], byte);
                        let mut alive = true;
                        for stage in self.cascade.iter_mut() {
                            match stage[c].v162_push(v, &self.hb_coeffs) {
                                Some(next) => v = next,
                                None => { alive = false; break; }
                            }
                        }
                        if alive {
                            self.outbuf.push(v);
                        }
                    }
                    if !self.outbuf.is_empty() && self.in_pos + ch > self.in_len {
                        break;
                    }
                }
                if !self.outbuf.is_empty() {
                    return;
                }
            }
        }
    }

    impl<R: Read + Seek> Iterator for V162DsdPcmSource<R> {
        type Item = f32;

        fn next(&mut self) -> Option<f32> {
            if self.out_pos >= self.outbuf.len() {
                self.pump();
                if self.out_pos >= self.outbuf.len() {
                    return None;
                }
            }
            let v = self.outbuf[self.out_pos];
            self.out_pos += 1;
            Some(v)
        }
    }

    #[test]
    #[ignore = "same-binary 5-pair alternating A/B benchmark for v1.6.2 (bd6fe0e) vs new DSD decimator on real music"]
    fn v162_dsd_decimate_bit_identical_and_ab_bench() {
        use std::hint::black_box;
        use std::sync::atomic::{AtomicBool, AtomicU32};
        use std::time::Instant;

        let track_path = std::path::Path::new(r"C:\Users\PC\Documents\ASYN\Audio Archive\01 - Koi no Wana.flac");
        let cancel = AtomicBool::new(false);
        let prog = AtomicU32::new(0);
        let mut pcm_l = Vec::new();
        let mut pcm_r = Vec::new();
        let mut pcm_sr = 44_100u32;
        crate::measure::each_block(track_path, &cancel, &prog, |sr, ch, samples| {
            pcm_sr = sr;
            if pcm_l.len() < (sr as usize) * 10 {
                for frame in samples.chunks(ch.max(1)) {
                    if pcm_l.len() >= (sr as usize) * 10 {
                        break;
                    }
                    pcm_l.push(frame[0]);
                    pcm_r.push(if ch > 1 { frame[1] } else { frame[0] });
                }
            }
        }).expect("read real music track");
        let secs = pcm_l.len() as f64 / pcm_sr as f64;

        let modulate_stereo = |os_factor: usize| -> Vec<Vec<u8>> {
            let total_bits = pcm_l.len() * os_factor;
            let n_bytes = total_bits / 8;
            let mut out = vec![vec![0u8; n_bytes]; 2];
            for (ch_idx, src_pcm) in [&pcm_l, &pcm_r].into_iter().enumerate() {
                let mut acc = 0.0f64;
                for (bi, slot) in out[ch_idx].iter_mut().enumerate() {
                    let mut b = 0u8;
                    for k in 0..8 {
                        let bit_idx = bi * 8 + k;
                        let pcm_pos = bit_idx / os_factor;
                        let x = (src_pcm[pcm_pos.min(src_pcm.len() - 1)] as f64) * 0.5;
                        let y = if acc + x >= 0.0 { 1.0 } else { -1.0 };
                        acc += x - y;
                        b = (b << 1) | ((y > 0.0) as u8);
                    }
                    *slot = b;
                }
            }
            out
        };

        for (label, dsd_rate, os_factor, target) in [
            ("DSD64->88.2k (default preprocess)", DSD64_RATE, 64usize, 88_200u32),
            ("DSD64->176.4k (default fallback)", DSD64_RATE, 64usize, 176_400u32),
            ("DSD128->176.4k", DSD64_RATE * 2, 128usize, 176_400u32),
        ] {
            let ch_bytes = modulate_stereo(os_factor);
            let blk_sz = 4096usize;
            let n_blks = ch_bytes[0].len() / blk_sz;
            let total_bytes = n_blks * blk_sz;
            let blocks: Vec<Vec<Vec<u8>>> = (0..n_blks)
                .map(|bi| {
                    let s = bi * blk_sz;
                    ch_bytes
                        .iter()
                        .map(|b| b[s..s + blk_sz].iter().map(|x| x.reverse_bits()).collect())
                        .collect()
                })
                .collect();
            let dsf_bytes = make_dsf(
                2, dsd_rate, 1,
                (total_bytes * 8) as u64, blk_sz as u32, &blocks, None,
            );

            let run_v162 = || -> (f64, Vec<u32>) {
                let info = parse_dsf(&mut Cursor::new(&dsf_bytes)).unwrap();
                let r = DsdReader::new(Cursor::new(&dsf_bytes), info).unwrap();
                let src = V162DsdPcmSource::new(r, target).unwrap();
                let t0 = Instant::now();
                let out: Vec<u32> = src.map(|s| black_box(s).to_bits()).collect();
                (t0.elapsed().as_secs_f64() * 1e3, out)
            };

            let run_new = || -> (f64, Vec<u32>) {
                let info = parse_dsf(&mut Cursor::new(&dsf_bytes)).unwrap();
                let r = DsdReader::new(Cursor::new(&dsf_bytes), info).unwrap();
                let src = DsdPcmSource::new(r, target).unwrap();
                let t0 = Instant::now();
                let out: Vec<u32> = src.map(|s| black_box(s).to_bits()).collect();
                (t0.elapsed().as_secs_f64() * 1e3, out)
            };

            let (_, v0) = run_v162();
            let (_, n0) = run_new();
            assert_eq!(v0, n0, "{label}: warmup bit mismatch");
            println!("\n=== [v1.6.2 -> new] {label}: {} samples ({:.2}s stereo), bit_diffs=0 ===", n0.len(), secs);

            let mut old_ms = Vec::with_capacity(5);
            let mut new_ms = Vec::with_capacity(5);
            for pair in 0..5 {
                let (to, tn) = if pair % 2 == 0 {
                    let (to, vo) = run_v162();
                    let (tn, vn) = run_new();
                    assert_eq!(vo, vn, "{label}: pair {} bit mismatch", pair + 1);
                    (to, tn)
                } else {
                    let (tn, vn) = run_new();
                    let (to, vo) = run_v162();
                    assert_eq!(vo, vn, "{label}: pair {} bit mismatch", pair + 1);
                    (to, tn)
                };
                println!(
                    "  pair {} ({}): v162={to:.2}ms, new={tn:.2}ms ({:.2}x, bit_diffs=0)",
                    pair + 1,
                    if pair % 2 == 0 { "v162->new" } else { "new->v162" },
                    to / tn
                );
                old_ms.push(to);
                new_ms.push(tn);
            }
            old_ms.sort_by(f64::total_cmp);
            new_ms.sort_by(f64::total_cmp);
            println!(
                "  MEDIAN ({:.1}s audio): v162={:.2}ms -> new={:.2}ms ({:.2}x speedup, -{:.1}%)",
                secs, old_ms[2], new_ms[2], old_ms[2] / new_ms[2], (1.0 - new_ms[2] / old_ms[2]) * 100.0
            );
        }
    }

    // ── gapless continuity (r5) ─────────────────────────────────────────────

    /// The containers the tests build: DSF (LSB-first, block-padded) and DFF
    /// (MSB-first, interleaved).
    #[derive(Clone, Copy, Debug)]
    enum Box2 { Dsf, Dff }

    /// Per-channel byte streams (MSB-first temporal) as a file. `cut_bits`
    /// declares that many fewer samples than the bytes hold (a file that does
    /// not end on a whole byte; DSF only).
    fn container(kind: Box2, ch_bytes: &[Vec<u8>], rate: u32, cut_bits: u64) -> Vec<u8> {
        let frames = ch_bytes[0].len();
        match kind {
            Box2::Dsf => {
                let bs = 4096usize;
                let rows = frames.div_ceil(bs);
                let blocks: Vec<Vec<Vec<u8>>> = (0..rows)
                    .map(|k| {
                        ch_bytes
                            .iter()
                            .map(|b| {
                                let mut row: Vec<u8> = b[k * bs..((k + 1) * bs).min(frames)]
                                    .iter()
                                    .map(|x| x.reverse_bits())
                                    .collect();
                                row.resize(bs, 0);
                                row
                            })
                            .collect()
                    })
                    .collect();
                make_dsf(
                    ch_bytes.len() as u32, rate, 1,
                    frames as u64 * 8 - cut_bits, bs as u32, &blocks, None,
                )
            }
            Box2::Dff => {
                assert_eq!(cut_bits, 0);
                let audio: Vec<u8> = (0..frames)
                    .flat_map(|f| ch_bytes.iter().map(move |b| b[f]))
                    .collect();
                super::super::tests::make_dff(ch_bytes.len() as u16, rate, b"DSD ", &audio, None)
            }
        }
    }

    fn reader_of(file: &[u8]) -> DsdReader<Cursor<Vec<u8>>> {
        let info = if &file[..4] == b"DSD " {
            parse_dsf(&mut Cursor::new(file)).unwrap()
        } else {
            super::super::parse_dff(&mut Cursor::new(file)).unwrap()
        };
        DsdReader::new(Cursor::new(file.to_vec()), info).unwrap()
    }

    fn fresh(file: &[u8], target: u32) -> DsdPcmSource<Cursor<Vec<u8>>> {
        DsdPcmSource::new(reader_of(file), target).unwrap()
    }

    fn bits(v: impl IntoIterator<Item = f32>) -> Vec<u32> {
        v.into_iter().map(f32::to_bits).collect()
    }

    /// Busy, deterministic DSD bytes: a first-order sigma-delta of a tone plus
    /// xorshift dither, different per channel and per seed.
    fn payload(channels: usize, frames: usize, seed: u64) -> Vec<Vec<u8>> {
        (0..channels)
            .map(|c| {
                let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (c as u64 + 1);
                let (mut acc, mut y) = (0.0f64, 0.0f64);
                (0..frames)
                    .map(|i| {
                        let mut b = 0u8;
                        for k in 0..8 {
                            x ^= x << 13;
                            x ^= x >> 7;
                            x ^= x << 17;
                            let t = (i * 8 + k) as f64 / 2_822_400.0;
                            let d = (x >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
                            acc += 0.45 * (std::f64::consts::TAU * (997.0 + 211.0 * c as f64) * t).sin()
                                + 0.05 * d - y;
                            y = if acc >= 0.0 { 1.0 } else { -1.0 };
                            b = (b << 1) | (y > 0.0) as u8; // MSB-first temporal
                        }
                        b
                    })
                    .collect()
            })
            .collect()
    }

    fn slice(p: &[Vec<u8>], a: usize, b: usize) -> Vec<Vec<u8>> {
        p.iter().map(|c| c[a..b].to_vec()).collect()
    }

    /// Two or three files cut from one DSD stream, played back to back with
    /// each continuing the one before, are bit for bit the PCM of the whole
    /// stream decoded in one go — on every decimation depth (÷8 … ÷128), the
    /// stereo fast paths and the generic loop, both containers, odd cut
    /// points that leave the half-band cascade mid-phase, and a 48k-family
    /// rate. Today's behaviour (each file a fresh decoder) is measured too,
    /// so the test shows the difference it removes.
    #[test]
    fn a_continued_join_is_the_continuous_decode_bit_for_bit() {
        let cases: &[(u32, u32, usize, Box2, &[usize])] = &[
            (DSD64_RATE, 176_400, 2, Box2::Dsf, &[9_001, 7_777]),
            (DSD64_RATE, 352_800, 2, Box2::Dsf, &[8_193, 5_000]),
            (DSD64_RATE, 176_400, 2, Box2::Dff, &[9_003, 6_001, 7_005]),
            (2 * DSD64_RATE, 176_400, 2, Box2::Dsf, &[10_007, 4_099, 6_003]),
            (4 * DSD64_RATE, 176_400, 2, Box2::Dsf, &[12_005, 9_011]),
            (8 * DSD64_RATE, 176_400, 2, Box2::Dsf, &[14_001, 6_013, 5_003]),
            (DSD64_RATE, 176_400, 1, Box2::Dsf, &[9_001, 7_777]),
            (2 * DSD64_RATE, 176_400, 3, Box2::Dff, &[8_001, 6_007]),
            (3_072_000, 176_400, 2, Box2::Dsf, &[9_005, 7_003]),
        ];
        let mut report = Vec::new();
        for (n, &(rate, target, ch, kind, parts)) in cases.iter().enumerate() {
            let total: usize = parts.iter().sum();
            let p = payload(ch, total, n as u64 + 1);
            let whole = bits(fresh(&container(kind, &p, rate, 0), target));

            let mut files = Vec::new();
            let mut at = 0;
            for &len in parts {
                files.push(container(kind, &slice(&p, at, at + len), rate, 0));
                at += len;
            }
            let mut joined = Vec::new();
            let mut today = Vec::new();
            let mut prev: Option<(&Vec<u8>, Continuity)> = None;
            for f in &files {
                today.extend(bits(fresh(f, target)));
                let mut src = fresh(f, target);
                if let Some((pf, cont)) = &prev {
                    assert!(src.continue_from(reader_of(pf), cont), "case {n}: a matching successor continues");
                }
                prev = Some((f, src.continuity()));
                joined.extend(bits(src));
            }
            assert_eq!(joined.len(), whole.len(), "case {n}: sample count");
            let first_bad = joined.iter().zip(&whole).position(|(a, b)| a != b);
            assert_eq!(first_bad, None, "case {n}: joined differs from the continuous decode");
            let differ = today.iter().zip(&whole).filter(|(a, b)| a != b).count();
            report.push(format!(
                "case {n}: {} Hz {ch} ch {kind:?} → {} Hz, parts {parts:?}: {} samples, today {} vs {} samples, {differ} differ",
                rate, fresh(&files[0], target).out_rate(), whole.len(), today.len(), whole.len()
            ));
        }
        for r in report {
            eprintln!("{r}");
        }
    }

    /// Every case that must not continue plays exactly as today: a fresh
    /// decode of the file, bit for bit.
    #[test]
    fn every_fallback_plays_exactly_as_today() {
        let t = 176_400;
        let pa = payload(2, 9_001, 11);
        let pb = payload(2, 7_777, 12);
        let a = container(Box2::Dsf, &pa, DSD64_RATE, 0);
        let b = container(Box2::Dsf, &pb, DSD64_RATE, 0);
        let today_b = bits(fresh(&b, t));
        let check = |what: &str, src: DsdPcmSource<Cursor<Vec<u8>>>| {
            assert_eq!(bits(src), today_b, "{what}: not today's output");
        };
        let refuse = |what: &str, prev_file: &[u8], cont: &Continuity, next: &[u8], next_target: u32| {
            let mut src = fresh(next, next_target);
            assert!(!src.continue_from(reader_of(prev_file), cont), "{what}: continued");
            src
        };

        // Sanity: the matching case does continue, and changes the output.
        let mut ok = fresh(&b, t);
        assert!(ok.continue_from(reader_of(&a), &fresh(&a, t).continuity()));
        assert_ne!(bits(ok), today_b, "a continued decode differs from a fresh one");

        // 1. First track: nothing to continue from.
        check("first track", fresh(&b, t));

        // 2. A different DSD rate before (same PCM rate after decimation).
        let a128 = container(Box2::Dsf, &payload(2, 18_002, 13), 2 * DSD64_RATE, 0);
        check("different DSD rate", refuse("different DSD rate", &a128, &fresh(&a128, t).continuity(), &b, t));

        // 3. A different channel count before.
        let a1 = container(Box2::Dsf, &payload(1, 9_001, 14), DSD64_RATE, 0);
        check("different channels", refuse("different channels", &a1, &fresh(&a1, t).continuity(), &b, t));

        // 4. A different decimation (the fallback rate changed between tracks).
        let r = refuse("different PCM rate", &a, &fresh(&a, 352_800).continuity(), &b, t);
        check("different PCM rate", r);

        // 5. The track before was seeked before the successor was queued.
        let mut sa = fresh(&a, t);
        sa.seek_to_time(std::time::Duration::from_millis(5)).unwrap();
        check("seeked before queueing", refuse("seeked before queueing", &a, &sa.continuity(), &b, t));
        // …or its continuity was taken first and then it was seeked.
        let mut sa = fresh(&a, t);
        let cont = sa.continuity();
        sa.seek_to_time(std::time::Duration::from_millis(5)).unwrap();
        check("seeked after continuity", refuse("seeked after continuity", &a, &cont, &b, t));

        // 6. Seeked after the successor was primed: the successor drops the
        //    carried state at its first output and plays as today.
        let mut sa = fresh(&a, t);
        let mut sb = fresh(&b, t);
        assert!(sb.continue_from(reader_of(&a), &sa.continuity()));
        let _ = sa.next();
        sa.seek_to_time(std::time::Duration::from_millis(5)).unwrap();
        let next_cont = sb.continuity();
        check("seeked after priming", sb);
        // …and the track after it does not continue the abandoned grid.
        let c = container(Box2::Dsf, &payload(2, 6_003, 15), DSD64_RATE, 0);
        let today_c = bits(fresh(&c, t));
        let mut sc = fresh(&c, t);
        // (Its first pump ran inside `check`, which set the flag.)
        assert!(!sc.continue_from(reader_of(&b), &next_cont), "a fallen-back predecessor was continued");
        assert_eq!(bits(sc), today_c, "after a fallen-back predecessor: not today's output");

        // 7. The successor itself is seeked: same as seeking a fresh decode.
        let at = std::time::Duration::from_millis(3);
        let mut want = fresh(&b, t);
        want.seek_to_time(at).unwrap();
        let mut sb = fresh(&b, t);
        assert!(sb.continue_from(reader_of(&a), &fresh(&a, t).continuity()));
        sb.seek_to_time(at).unwrap();
        assert_eq!(bits(sb), bits(want), "a seeked successor is not a seeked fresh decode");

        // 8. A track before that is too short to replay its filter state.
        let short = container(Box2::Dsf, &payload(2, 100, 16), DSD64_RATE, 0);
        check("short predecessor", refuse("short predecessor", &short, &fresh(&short, t).continuity(), &b, t));

        // 9. A track before that does not end on a whole byte.
        let ragged = container(Box2::Dsf, &pa, DSD64_RATE, 3);
        check("ragged end", refuse("ragged end", &ragged, &fresh(&ragged, t).continuity(), &b, t));

        // 10. A successor that has already produced output is not re-primed.
        let mut started = fresh(&b, t);
        let first = started.next().unwrap();
        assert!(!started.continue_from(reader_of(&a), &fresh(&a, t).continuity()));
        let mut rest = vec![first.to_bits()];
        rest.extend(bits(started));
        assert_eq!(rest, today_b, "an already-started successor: not today's output");

        // 11. The predecessor's file is not the one its continuity describes.
        let other = container(Box2::Dsf, &payload(2, 9_002, 17), DSD64_RATE, 0);
        check("wrong file", refuse("wrong file", &other, &fresh(&a, t).continuity(), &b, t));

        // The same refusals hold on the generic loop.
        with_generic_pump(|| {
            check("generic first track", fresh(&b, t));
            let mut sa = fresh(&a, t);
            let mut sb = fresh(&b, t);
            assert!(sb.continue_from(reader_of(&a), &sa.continuity()));
            sa.seek_to_time(std::time::Duration::from_millis(5)).unwrap();
            check("generic seeked after priming", sb);
        });
    }
}
