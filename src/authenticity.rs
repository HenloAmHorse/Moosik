//! File authenticity analysis (Round 4 research & prototype):
//! "Is this file really what it claims?"
//!
//! Single-pass Symphonia decode running four independent detectors over Moosik's
//! own audio pipeline (`symphonia`, `rustfft`, and `measure::true_peak_filter`):
//! 1. **Fake hi-res**: 44.1 / 48 kHz audio upsampled to 88.2–192 kHz (brick-wall
//!    cliff near 20–24.2 kHz with dead ultrasonic band; guards against dark
//!    acoustic hi-res and SACD/DSD ultrasonic noise shaping).
//! 2. **Lossy transcodes**: MP3 / AAC / Opus re-encoded into FLAC / WAV / AIFF
//!    (fine-bin ~11 Hz 95th-percentile STFT brick-wall cutoff + frame-level MP3
//!    `sfb21` >16 kHz hole ratio; guards against gentle acoustic rolloff and
//!    genuine 44.1 kHz CD anti-aliasing filters).
//! 3. **Clipping & inter-sample peaks**: flat-top full-scale clip runs (≥ 3
//!    consecutive samples) + ITU-R BS.1770-4 oversampled true peak (`> 0 dBTP`).
//! 4. **Fake bit depth**: >16-bit integer PCM checked across three independent
//!    signals — exact/outlier zero-padded LSB planes, 24-bit-dithered 16-bit
//!    modulo-256 clustering, and gain-scaled 16-in-24 quantization-comb spacing.

#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use rustfft::num_complex::Complex;
use rustfft::FftPlanner;
use serde::{Deserialize, Serialize};
use symphonia::core::audio::{AudioBufferRef, SampleBuffer};
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

const SUBBAND_HZ: f32 = 250.0;
const CLIP_THRESH: f32 = 1.0 - 1.5 / 32768.0; // >= 0.999954 (32766.5 / 32768)
const FLOOR_DB: f32 = -140.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HiResVerdict {
    NotApplicable,
    GenuineHiRes,
    DsdSourcedHiRes,
    InconclusiveLowHf,
    FakeHiRes,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FakeHiResResult {
    pub applicable: bool,
    pub verdict: HiResVerdict,
    pub estimated_source_rate_hz: Option<u32>,
    pub cutoff_hz: Option<f32>,
    pub cliff_db: f32,
    pub hf_15_5_19_5k_db: f32,
    pub ultra_25_44k_db: f32,
    pub dsd_rise_db: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LossyVerdict {
    NotApplicable,
    CleanLossless,
    InconclusiveLowHf,
    SuspectLossy,
    LikelyLossy,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LossyTranscodeResult {
    pub applicable: bool,
    pub verdict: LossyVerdict,
    pub cutoff_hz: Option<f32>,
    pub cliff_db: f32,
    pub above_shelf_db: f32,
    pub hf_12_15k_db: f32,
    pub sfb21_hole_ratio: f32,
    pub sfb21_active_frames: usize,
    pub likely_encoder: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClippingVerdict {
    Clean,
    MinorIsp,
    HotIsp,
    Clipped,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClippingIspResult {
    pub verdict: ClippingVerdict,
    pub sample_peak_dbfs: f64,
    pub true_peak_dbtp: f64,
    pub clipped_runs: u32,
    pub clipped_samples: u64,
    pub isp_overs: u32,
    pub has_isp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BitDepthVerdict {
    NotApplicable,
    TrueBitDepth,
    PaddedZeroBits,
    OutlierPaddedBits,
    DitheredLowerBits,
    ScaledLowerBits,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FakeBitDepthResult {
    pub applicable: bool,
    pub verdict: BitDepthVerdict,
    pub declared_bits: Option<u32>,
    pub strict_used_bits: Option<u32>,
    pub effective_used_bits: Option<u32>,
    pub zero_low8_frac: f64,
    pub mod256_near0_frac: f64,
    pub gap_p5: i32,
    pub small_gap_frac: f64,
    pub dominant_step: Option<i32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AuthenticityReport {
    pub path: PathBuf,
    pub sample_rate: u32,
    pub channels: usize,
    pub seconds: f64,
    pub declared_bits: Option<u32>,
    pub lossless: bool,
    pub elapsed_ms: f64,
    pub active_stft_frames: usize,
    pub fake_hires: FakeHiResResult,
    pub lossy_transcode: LossyTranscodeResult,
    pub clipping_isp: ClippingIspResult,
    pub fake_bit_depth: FakeBitDepthResult,
}

fn is_lossless_ext(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("flac" | "wav" | "aif" | "aiff" | "alac" | "ape" | "wv" | "dsf" | "dff")
    )
}

#[inline]
fn lin_to_db(x: f64) -> f64 {
    if x <= 1e-12 {
        -140.0
    } else {
        20.0 * x.log10()
    }
}

fn percentile_f32(vals: &mut [f32], q: f32) -> f32 {
    if vals.is_empty() {
        return FLOOR_DB;
    }
    vals.sort_unstable_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f32 * q.clamp(0.0, 1.0)).round() as usize;
    vals[idx]
}

fn band_mean(arr: &[f32], lo: usize, hi: usize) -> f32 {
    let lo = lo.min(arr.len());
    let hi = hi.min(arr.len());
    if hi <= lo {
        return FLOOR_DB;
    }
    arr[lo..hi].iter().sum::<f32>() / (hi - lo) as f32
}

// ---------------------------------------------------------------------------
// True-peak & flat-top clipping tracker (reusing measure::true_peak_filter)
// ---------------------------------------------------------------------------

struct ClipTpTracker {
    channels: usize,
    os: usize,
    phases: Vec<Vec<f64>>,
    taps: usize,
    /// Per-channel sliding history for the FIR filter (`taps` samples).
    hist: Vec<Vec<f64>>,
    hist_pos: Vec<usize>,
    /// Exact O(1) skip-gate countdown: counts remaining samples while any tap
    /// in the 12-sample ring had `|x| >= thresh`. When 0, the entire ring is
    /// strictly below `thresh`, so the FIR sum cannot exceed `max(1.0, peak)`.
    hot_countdown: Vec<u8>,
    /// Skip-gate threshold divisor: `1 / (max_l1 + 1e-6)`.
    gate_div: f64,
    sample_peak: f64,
    true_peak: f64,
    /// Per-channel consecutive full-scale sample counter.
    clip_run: Vec<u32>,
    clipped_runs: u32,
    clipped_samples: u64,
    /// Per-channel currently-above-1.0-dBTP flag to count distinct ISP events.
    in_over: Vec<bool>,
    isp_overs: u32,
}

impl ClipTpTracker {
    fn new(rate: u32, channels: usize) -> Self {
        let (os, phases) = crate::measure::true_peak_filter(rate);
        let taps = phases.first().map_or(1, Vec::len);
        let max_l1 = phases
            .iter()
            .map(|p| p.iter().map(|c| c.abs()).sum::<f64>())
            .fold(1.0f64, f64::max);
        Self {
            channels,
            os,
            phases,
            taps,
            hist: vec![vec![0.0; taps]; channels],
            hist_pos: vec![0; channels],
            hot_countdown: vec![0; channels],
            gate_div: 1.0 / (max_l1 + 1e-6),
            sample_peak: 0.0,
            true_peak: 0.0,
            clip_run: vec![0; channels],
            clipped_runs: 0,
            clipped_samples: 0,
            in_over: vec![false; channels],
            isp_overs: 0,
        }
    }

    fn push_interleaved(&mut self, samples: &[f32]) {
        let chs = self.channels;
        if chs == 0 {
            return;
        }
        let taps = self.taps;
        let os = self.os;
        let gate_div = self.gate_div;

        for frame in samples.chunks_exact(chs) {
            for c in 0..chs {
                let x = frame[c];
                let ax = x.abs();
                let ax64 = ax as f64;
                if ax64 > self.sample_peak {
                    self.sample_peak = ax64;
                }
                if ax64 > self.true_peak {
                    self.true_peak = ax64;
                }
                if ax >= CLIP_THRESH {
                    self.clipped_samples += 1;
                    self.clip_run[c] += 1;
                    if self.clip_run[c] == 3 {
                        self.clipped_runs += 1;
                    }
                } else {
                    self.clip_run[c] = 0;
                }

                // Ring history push
                let pos = self.hist_pos[c];
                let h = &mut self.hist[c];
                h[pos] = x as f64;
                let next_pos = if pos + 1 == taps { 0 } else { pos + 1 };
                self.hist_pos[c] = next_pos;

                if os == 1 {
                    let over = ax64 > 1.0;
                    if over && !self.in_over[c] {
                        self.isp_overs += 1;
                    }
                    self.in_over[c] = over;
                    continue;
                }

                // Exact O(1) skip-gate: if `|x| >= thresh`, arm `hot_countdown = taps`
                // so the FIR runs for every window containing this hot sample; when
                // `hot_countdown == 0`, every sample in `h` is guaranteed `< thresh`.
                let thresh = self.true_peak.max(1.0) * gate_div;
                if ax64 >= thresh {
                    self.hot_countdown[c] = taps as u8;
                }
                if self.hot_countdown[c] == 0 {
                    self.in_over[c] = false;
                    continue;
                }
                self.hot_countdown[c] -= 1;

                // Evaluate all `os` phases on the 12-tap ring (oldest at `next_pos`).
                let mut any_over = false;
                for phase in &self.phases {
                    let mut acc = 0.0f64;
                    let mut idx = next_pos;
                    for &coeff in phase {
                        acc += h[idx] * coeff;
                        idx += 1;
                        if idx == taps {
                            idx = 0;
                        }
                    }
                    let a = acc.abs();
                    if a > self.true_peak {
                        self.true_peak = a;
                    }
                    if a > 1.0 {
                        any_over = true;
                    }
                }
                if any_over && !self.in_over[c] {
                    self.isp_overs += 1;
                }
                self.in_over[c] = any_over;
            }
        }
    }

    fn finish(self) -> ClippingIspResult {
        let sample_peak_dbfs = lin_to_db(self.sample_peak);
        let true_peak_dbtp = lin_to_db(self.true_peak);
        let has_isp = true_peak_dbtp > 0.005 || self.isp_overs > 0;
        let verdict = if self.clipped_runs >= 10 {
            ClippingVerdict::Clipped
        } else if true_peak_dbtp > 0.5 || self.isp_overs >= 20 {
            ClippingVerdict::HotIsp
        } else if has_isp || self.clipped_runs > 0 {
            ClippingVerdict::MinorIsp
        } else {
            ClippingVerdict::Clean
        };
        ClippingIspResult {
            verdict,
            sample_peak_dbfs,
            true_peak_dbtp,
            clipped_runs: self.clipped_runs,
            clipped_samples: self.clipped_samples,
            isp_overs: self.isp_overs,
            has_isp,
        }
    }
}

// ---------------------------------------------------------------------------
// Bit-depth authenticity tracker (exact, stray-outlier, dithered, gain-scaled)
// ---------------------------------------------------------------------------

struct BitDepthTracker {
    container_bits: Option<u32>,
    declared_bits: Option<u32>,
    bits_or: u32,
    nonzero_samples: u64,
    /// Per-bit non-zero counts in container bit coordinates (0 = LSB of container).
    bit_counts: [u64; 32],
    /// Count of non-zero samples whose lowest 8 declared bits are all zero.
    zero_low8: u64,
    /// Count of non-zero samples within ±4 of a multiple of 256 in declared-bit units.
    mod256_near0: u64,
    /// Stratified sample of signed declared-bit values in `[-2^20, +2^20]` for comb detection.
    comb_samples: Vec<i32>,
    comb_seen: u64,
    comb_stride: u64,
}

impl BitDepthTracker {
    fn new(declared_bits: Option<u32>, total_frames: u64, channels: usize) -> Self {
        let total_samples = total_frames.saturating_mul(channels.max(1) as u64);
        let target = 262_144u64;
        let comb_stride = if total_samples > target * 2 {
            (total_samples / target).max(1)
        } else {
            1
        };
        Self {
            container_bits: None,
            declared_bits,
            bits_or: 0,
            nonzero_samples: 0,
            bit_counts: [0; 32],
            zero_low8: 0,
            mod256_near0: 0,
            comb_samples: Vec::with_capacity(65_536),
            comb_seen: 0,
            comb_stride,
        }
    }

    fn push_decoded(&mut self, decoded: &AudioBufferRef<'_>) {
        match decoded {
            AudioBufferRef::S16(b) => {
                self.container_bits = Some(16);
                for plane in b.planes().planes() {
                    for &v in *plane {
                        let u = (v as i32 as u32) & 0xFFFF;
                        self.bits_or |= u;
                    }
                }
            }
            AudioBufferRef::S24(b) => {
                self.container_bits = Some(24);
                let decl = self.declared_bits.unwrap_or(24);
                let shift = 24u32.saturating_sub(decl);
                for plane in b.planes().planes() {
                    for v in *plane {
                        self.record_int(v.0, 24, shift);
                    }
                }
            }
            AudioBufferRef::S32(b) => {
                self.container_bits = Some(32);
                let decl = self.declared_bits.unwrap_or(32);
                let shift = 32u32.saturating_sub(decl);
                for plane in b.planes().planes() {
                    for &v in *plane {
                        self.record_int(v, 32, shift);
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn record_int(&mut self, raw: i32, _container: u32, shift: u32) {
        let u = raw as u32;
        self.bits_or |= u;
        if raw == 0 {
            return;
        }
        self.nonzero_samples += 1;
        // Shift right to declared-bit LSB alignment (e.g. 24-bit FLAC in S32 -> >> 8).
        let s = raw >> shift;
        let su = s as u32;
        if (su & 0xFF) == 0 {
            self.zero_low8 += 1;
        }
        let rem = su & 0xFF;
        let dist256 = rem.min(256 - rem);
        if dist256 <= 4 {
            self.mod256_near0 += 1;
        }
        // Sample bit-plane histogram every 8th non-zero sample (still >1M samples
        // on a 4-min track) while keeping `bits_or` and `zero_low8` 100% exact.
        if (self.nonzero_samples & 7) == 0 {
            let mut low = su & 0xFFFF;
            while low != 0 {
                let tz = low.trailing_zeros() as usize;
                self.bit_counts[tz] += 8;
                low &= low - 1;
            }
        }
        // Reservoir / strided collection inside `[-2^20, +2^20]` for comb spacing check.
        if s.abs() < (1 << 20) && self.comb_samples.len() < 262_144 {
            self.comb_seen += 1;
            if self.comb_seen % self.comb_stride == 0 {
                self.comb_samples.push(s);
            }
        }
    }

    fn finish(mut self) -> FakeBitDepthResult {
        let declared = self.declared_bits.or(self.container_bits);
        let applicable = declared.is_some_and(|d| d > 16) && self.container_bits.is_some();
        let strict_used = self.container_bits.map(|w| {
            if self.bits_or == 0 {
                0
            } else {
                w.saturating_sub(self.bits_or.trailing_zeros().min(w))
            }
        });
        if !applicable || self.nonzero_samples < 1024 {
            return FakeBitDepthResult {
                applicable,
                verdict: BitDepthVerdict::NotApplicable,
                declared_bits: declared,
                strict_used_bits: strict_used,
                effective_used_bits: strict_used,
                zero_low8_frac: 0.0,
                mod256_near0_frac: 0.0,
                gap_p5: 0,
                small_gap_frac: 0.0,
                dominant_step: None,
            };
        }
        let decl = declared.unwrap();
        let n = self.nonzero_samples as f64;
        let zero_low8_frac = self.zero_low8 as f64 / n;
        let mod256_near0_frac = self.mod256_near0 as f64 / n;

        // Effective used bits: find lowest bit plane with >= 0.1% occupancy.
        let thresh = (self.nonzero_samples / 1000).max(1);
        let mut lowest_active_bit = 0u32;
        for b in 0..16usize {
            if self.bit_counts[b] >= thresh {
                lowest_active_bit = b as u32;
                break;
            }
            lowest_active_bit = (b + 1) as u32;
        }
        let effective_used = decl.saturating_sub(lowest_active_bit);

        // Quantization-comb check for gain-scaled 16-in-24.
        let (gap_p5, small_gap_frac, dominant_step) = if self.comb_samples.len() >= 16_384 {
            self.comb_samples.sort_unstable();
            let mut gaps: Vec<i32> = Vec::with_capacity(self.comb_samples.len());
            for w in self.comb_samples.windows(2) {
                let d = w[1] - w[0];
                if d > 0 {
                    gaps.push(d);
                }
            }
            if gaps.len() >= 2048 {
                gaps.sort_unstable();
                let p5 = gaps[gaps.len() / 20];
                let small = gaps.iter().filter(|&&d| d < 32).count() as f64 / gaps.len() as f64;
                // Find mode / candidate step near p5..p25 (for scaled 16-in-24, step >= 48).
                let cand = gaps[gaps.len() / 10];
                let dom = if cand >= 48 && p5 >= 40 && small < 0.01 {
                    // Check how many gaps lie within ±2 of an integer multiple of `cand`.
                    let aligned = gaps
                        .iter()
                        .filter(|&&d| {
                            let r = d % cand;
                            r <= 2 || (cand - r) <= 2
                        })
                        .count() as f64
                        / gaps.len() as f64;
                    (aligned >= 0.72).then_some(cand)
                } else {
                    None
                };
                (p5, small, dom)
            } else {
                (0, 1.0, None)
            }
        } else {
            (0, 1.0, None)
        };

        let verdict = if strict_used.is_some_and(|u| u > 0 && u < decl) {
            BitDepthVerdict::PaddedZeroBits
        } else if effective_used < decl || zero_low8_frac >= 0.995 {
            BitDepthVerdict::OutlierPaddedBits
        } else if decl == 24 && mod256_near0_frac >= 0.70 {
            BitDepthVerdict::DitheredLowerBits
        } else if decl == 24 && dominant_step.is_some() {
            BitDepthVerdict::ScaledLowerBits
        } else {
            BitDepthVerdict::TrueBitDepth
        };

        FakeBitDepthResult {
            applicable: true,
            verdict,
            declared_bits: Some(decl),
            strict_used_bits: strict_used,
            effective_used_bits: Some(effective_used),
            zero_low8_frac,
            mod256_near0_frac,
            gap_p5,
            small_gap_frac,
            dominant_step,
        }
    }
}

// ---------------------------------------------------------------------------
// STFT spectral tracker (~11 Hz bins, 250 Hz subbands, p95 + sfb21 holes)
// ---------------------------------------------------------------------------

struct SpectralTracker {
    rate: u32,
    channels: usize,
    fft_n: usize,
    stride: usize,
    hann: Vec<f32>,
    fft: std::sync::Arc<dyn rustfft::Fft<f32>>,
    work: Vec<Complex<f32>>,
    scratch: Vec<Complex<f32>>,
    buf: Vec<f32>,
    skip_remaining: usize,
    frame_idx: usize,
    num_subbands: usize,
    /// `subbands[b]` holds per-active-frame RMS dB for band `[b*250, (b+1)*250)` Hz.
    subbands: Vec<Vec<f32>>,
    sfb21_active_frames: usize,
    sfb21_hole_frames: usize,
}

impl SpectralTracker {
    fn new(rate: u32, channels: usize, total_frames: u64) -> Self {
        // Keep ~10.8-11.7 Hz/bin across 44.1 / 48 / 88.2 / 96 / 176.4 / 192 kHz.
        let fft_n = if rate > 100_000 {
            16_384
        } else if rate > 50_000 {
            8_192
        } else {
            4_096
        };
        let target_windows = 320usize;
        let stride = if total_frames > (fft_n as u64) * 2 {
            ((total_frames as usize) / target_windows).max(fft_n)
        } else {
            (rate as usize / 2).max(fft_n)
        };
        let hann: Vec<f32> = (0..fft_n)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / fft_n as f32).cos())
            })
            .collect();
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(fft_n);
        let scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
        let nyquist = rate as f32 * 0.5;
        let num_subbands = (nyquist / SUBBAND_HZ).floor() as usize;
        Self {
            rate,
            channels: channels.max(1),
            fft_n,
            stride,
            hann,
            fft,
            work: vec![Complex::default(); fft_n],
            scratch,
            buf: Vec::with_capacity(fft_n),
            skip_remaining: 0,
            frame_idx: 0,
            num_subbands,
            subbands: vec![Vec::with_capacity(target_windows); num_subbands],
            sfb21_active_frames: 0,
            sfb21_hole_frames: 0,
        }
    }

    fn push_interleaved(&mut self, samples: &[f32]) {
        let chs = self.channels;
        let n_frames = samples.len() / chs;
        let mut f = 0usize;
        while f < n_frames {
            if self.skip_remaining > 0 {
                let take = self.skip_remaining.min(n_frames - f);
                self.skip_remaining -= take;
                f += take;
                continue;
            }
            let ch = self.frame_idx % chs;
            let need = self.fft_n - self.buf.len();
            let avail = n_frames - f;
            let take = need.min(avail);
            for k in 0..take {
                self.buf.push(samples[(f + k) * chs + ch]);
            }
            f += take;
            if self.buf.len() == self.fft_n {
                self.process_window();
                self.buf.clear();
                self.frame_idx += 1;
                self.skip_remaining = self.stride.saturating_sub(self.fft_n);
            }
        }
    }

    fn process_window(&mut self) {
        let n = self.fft_n;
        for i in 0..n {
            self.work[i] = Complex { re: self.buf[i] * self.hann[i], im: 0.0 };
        }
        self.fft.process_with_scratch(&mut self.work, &mut self.scratch);

        // Coherent Hann scaling so a full-scale sine reads ~0 dBFS.
        let scale = n as f32 * 0.25;
        let inv_scale_sq = 1.0 / (scale * scale);
        let bin_hz = self.rate as f32 / n as f32;
        let half = n / 2;

        // First check 1–4 kHz mid-band activity so silent intros/outros are ignored.
        let mid_lo = ((1000.0 / bin_hz).round() as usize).clamp(1, half - 1);
        let mid_hi = ((4000.0 / bin_hz).round() as usize).clamp(mid_lo + 1, half);
        let mut mid_pow = 0.0f32;
        for c in &self.work[mid_lo..mid_hi] {
            mid_pow += c.norm_sqr();
        }
        let mid_db = 10.0 * ((mid_pow / (mid_hi - mid_lo) as f32) * inv_scale_sq).max(1e-14).log10();
        if mid_db < -62.0 {
            return;
        }

        // Accumulate 250 Hz subband RMS dB.
        for b in 0..self.num_subbands {
            let f0 = b as f32 * SUBBAND_HZ;
            let f1 = f0 + SUBBAND_HZ;
            let k0 = ((f0 / bin_hz).ceil() as usize).clamp(1, half - 1);
            let k1 = ((f1 / bin_hz).floor() as usize).clamp(k0 + 1, half);
            let mut sum_sq = 0.0f32;
            for c in &self.work[k0..k1] {
                sum_sq += c.norm_sqr();
            }
            let db = 10.0 * ((sum_sq / (k1 - k0) as f32) * inv_scale_sq).max(1e-14).log10();
            self.subbands[b].push(db);
        }

        // MP3 sfb21 (>16 kHz) temporal hole check:
        // When 12.0–15.5 kHz is active (> -55 dBFS), check whether 16.25–18.75 kHz
        // collapses > 28 dB below it into digital silence (< -88 dBFS).
        if self.num_subbands >= 76 {
            let mut sum_lo = 0.0f32;
            let mut cnt_lo = 0usize;
            for b in 48..62 {
                if let Some(&v) = self.subbands[b].last() {
                    sum_lo += v;
                    cnt_lo += 1;
                }
            }
            let mut sum_hi = 0.0f32;
            let mut cnt_hi = 0usize;
            for b in 65..75 {
                if let Some(&v) = self.subbands[b].last() {
                    sum_hi += v;
                    cnt_hi += 1;
                }
            }
            if cnt_lo > 0 && cnt_hi > 0 {
                let lo_db = sum_lo / cnt_lo as f32;
                let hi_db = sum_hi / cnt_hi as f32;
                if lo_db > -66.0 {
                    self.sfb21_active_frames += 1;
                    if hi_db < lo_db - 26.0 && hi_db < -88.0 {
                        self.sfb21_hole_frames += 1;
                    }
                }
            }
        }
    }

    fn finish(mut self, lossless: bool) -> (usize, FakeHiResResult, LossyTranscodeResult) {
        let active = self.subbands.first().map_or(0, Vec::len);
        let p95: Vec<f32> = self
            .subbands
            .iter_mut()
            .map(|v| percentile_f32(v, 0.95))
            .collect();

        let fake_hires = evaluate_fake_hires(self.rate, lossless, active, &p95);
        let sfb21_ratio = if self.sfb21_active_frames > 0 {
            self.sfb21_hole_frames as f32 / self.sfb21_active_frames as f32
        } else {
            0.0
        };
        let lossy_transcode = evaluate_lossy_transcode(
            self.rate,
            lossless,
            active,
            &p95,
            self.sfb21_active_frames,
            sfb21_ratio,
        );
        (active, fake_hires, lossy_transcode)
    }
}

fn evaluate_fake_hires(rate: u32, lossless: bool, active: usize, p95: &[f32]) -> FakeHiResResult {
    let applicable = lossless && rate > 48_000;
    if !applicable || active < 4 || p95.len() < 120 {
        return FakeHiResResult {
            applicable,
            verdict: if applicable { HiResVerdict::InconclusiveLowHf } else { HiResVerdict::NotApplicable },
            estimated_source_rate_hz: None,
            cutoff_hz: None,
            cliff_db: 0.0,
            hf_15_5_19_5k_db: FLOOR_DB,
            ultra_25_44k_db: FLOOR_DB,
            dsd_rise_db: 0.0,
        };
    }

    let mid_db = band_mean(p95, 4, 16); // 1–4 kHz
    let hf_db = band_mean(p95, 62, 78); // 15.5–19.5 kHz
    let ultra_end = p95.len().saturating_sub(2).min(176); // up to 44 kHz
    let ultra_db = band_mean(p95, 100, ultra_end); // 25–44 kHz
    let band_20_24 = band_mean(p95, 80, 96);
    let band_28_44 = band_mean(p95, 112, ultra_end);
    let dsd_rise_db = band_28_44 - band_20_24;

    // Scan brick-wall cliff between 19.5 kHz (b=78) and 24.25 kHz (b=97).
    let mut best_cliff = 0.0f32;
    let mut best_fc = 0.0f32;
    let mut best_pre_slope = 0.0f32;
    for b in 78..=97.min(p95.len().saturating_sub(10)) {
        let pre = band_mean(p95, b - 8, b - 1);
        let post = band_mean(p95, b + 2, b + 10);
        let pre_below = band_mean(p95, b - 16, b - 8);
        let pre_slope = (pre_below - pre).max(0.0);
        let cliff = pre - post;
        if cliff > best_cliff {
            best_cliff = cliff;
            best_fc = b as f32 * SUBBAND_HZ;
            best_pre_slope = pre_slope;
        }
    }

    let verdict = if dsd_rise_db >= 4.0 && band_28_44 > -82.0 {
        HiResVerdict::DsdSourcedHiRes
    } else if hf_db < -78.0 || (mid_db - hf_db) > 58.0 {
        HiResVerdict::InconclusiveLowHf
    } else if ultra_db < hf_db - 22.0
        && ((best_cliff >= 18.0 && best_cliff >= best_pre_slope * 2.0 + 8.0)
            || (ultra_db < -96.0 && hf_db > -70.0))
    {
        HiResVerdict::FakeHiRes
    } else {
        HiResVerdict::GenuineHiRes
    };

    let (cutoff_hz, estimated_source_rate_hz) = if verdict == HiResVerdict::FakeHiRes {
        let est = if best_fc <= 22_250.0 { 44_100 } else { 48_000 };
        (Some(best_fc), Some(est))
    } else {
        (None, None)
    };

    FakeHiResResult {
        applicable: true,
        verdict,
        estimated_source_rate_hz,
        cutoff_hz,
        cliff_db: best_cliff,
        hf_15_5_19_5k_db: hf_db,
        ultra_25_44k_db: ultra_db,
        dsd_rise_db,
    }
}

fn evaluate_lossy_transcode(
    rate: u32,
    lossless: bool,
    active: usize,
    p95: &[f32],
    sfb21_active_frames: usize,
    sfb21_hole_ratio: f32,
) -> LossyTranscodeResult {
    let applicable = lossless && rate >= 44_100;
    if !applicable || active < 4 || p95.len() < 80 {
        return LossyTranscodeResult {
            applicable,
            verdict: if applicable { LossyVerdict::InconclusiveLowHf } else { LossyVerdict::NotApplicable },
            cutoff_hz: None,
            cliff_db: 0.0,
            above_shelf_db: FLOOR_DB,
            hf_12_15k_db: FLOOR_DB,
            sfb21_hole_ratio,
            sfb21_active_frames,
            likely_encoder: None,
        };
    }

    let mid_db = band_mean(p95, 4, 16); // 1–4 kHz
    let hf_12_15k_db = band_mean(p95, 48, 60); // 12–15 kHz
    if hf_12_15k_db < -84.0 || (mid_db - hf_12_15k_db) > 62.0 {
        return LossyTranscodeResult {
            applicable: true,
            verdict: LossyVerdict::InconclusiveLowHf,
            cutoff_hz: None,
            cliff_db: 0.0,
            above_shelf_db: FLOOR_DB,
            hf_12_15k_db,
            sfb21_hole_ratio,
            sfb21_active_frames,
            likely_encoder: None,
        };
    }

    // Cap the upper shelf scan at Nyquist - 500 Hz (at most 23.5 kHz for 48k+,
    // 21.75 kHz for 44.1k).
    let nyq_cap = p95.len().saturating_sub(1).min(94);
    // Candidate cutoffs:
    // * 44.1 kHz: 14.0..=20.25 kHz (b=56..=81) — catches MP3 128..320 / AAC 128..256
    // * 48 kHz:   14.0..=20.25 kHz (b=56..=81) — catches Opus 128/256 (20.0 kHz) without
    //             false-flagging 44.1->48k upsamples whose shelf sits at 20.75..22 kHz!
    // * >48 kHz:  14.0..=19.75 kHz (b=56..=79) — genuine 44.1->96/192k upsamples with a
    //             20.5-22 kHz CD filter are classified as FakeHiRes, NOT double-flagged as Lossy.
    let max_b = if rate > 48_000 { 79 } else { 81 }.min(nyq_cap.saturating_sub(3));

    let mut best_score = 0.0f32;
    let mut best_fc: Option<f32> = None;
    let mut best_cliff = 0.0f32;
    let mut best_above = FLOOR_DB;
    let mut best_strong = false;

    for b in 56..=max_b {
        let pre = band_mean(p95, b - 5, b);
        let post_end = (b + 6).min(nyq_cap);
        let post = band_mean(p95, b + 1, post_end);
        let above_all = band_mean(p95, (b + 2).min(nyq_cap - 1), nyq_cap);
        let pre_below = band_mean(p95, b - 11, b - 5);
        let pre_slope = (pre_below - pre).max(0.0);
        let cliff = pre - post;

        let is_cd_edge = rate <= 44_100 && b >= 79; // >= 19.75 kHz on 44.1 kHz
        let cliff_ok = if is_cd_edge {
            cliff >= 24.0 && above_all < -90.0 && above_all <= pre - 24.0
        } else {
            cliff >= 18.0
                && cliff >= pre_slope * 2.2 + 10.0
                && above_all <= pre - 20.0
                && above_all < -82.0
        };
        if pre > -82.0 && (mid_db - pre) < 56.0 && cliff_ok {
            let score = cliff + (pre - above_all) * 0.5;
            if score > best_score {
                best_score = score;
                best_fc = Some(b as f32 * SUBBAND_HZ);
                best_cliff = cliff;
                best_above = above_all;
                best_strong = !is_cd_edge || (above_all < -96.0 && cliff >= 28.0) || sfb21_hole_ratio >= 0.10;
            }
        }
    }

    let sfb21_flag = sfb21_active_frames >= 15 && sfb21_hole_ratio >= 0.18;
    let (verdict, likely_encoder) = match (best_fc, best_strong, sfb21_flag) {
        (Some(fc), true, _) => {
            let enc = if fc <= 16_500.0 {
                "MP3 ~128k / AAC ~128k"
            } else if fc <= 19_250.0 {
                "MP3 192k/V2 / AAC ~192k"
            } else if rate >= 48_000 && (19_500.0..=20_500.0).contains(&fc) && !sfb21_flag {
                "Opus / AAC 256k / MP3 320k (~20 kHz)"
            } else {
                "MP3 V0/256/320 / AAC 256k"
            };
            (LossyVerdict::LikelyLossy, Some(enc.to_string()))
        }
        (Some(fc), false, true) => (
            LossyVerdict::LikelyLossy,
            Some(format!("MP3 V0/320 (cutoff {:.1} kHz + sfb21 holes)", fc / 1000.0)),
        ),
        (Some(_), false, false) => (
            LossyVerdict::SuspectLossy,
            Some("Sharp ~20 kHz cutoff (MP3 320 / AAC 256 or steep CD filter)".to_string()),
        ),
        (None, _, true) => (
            LossyVerdict::LikelyLossy,
            Some("MP3 sfb21 (>16 kHz) temporal holes".to_string()),
        ),
        (None, _, false) => (LossyVerdict::CleanLossless, None),
    };

    LossyTranscodeResult {
        applicable: true,
        verdict,
        cutoff_hz: best_fc,
        cliff_db: best_cliff,
        above_shelf_db: best_above,
        hf_12_15k_db,
        sfb21_hole_ratio,
        sfb21_active_frames,
        likely_encoder,
    }
}

/// Analyze one audio file in a single Symphonia decode pass.
pub fn analyze_file(path: &Path, cancel: &AtomicBool) -> Result<AuthenticityReport, String> {
    let t0 = Instant::now();
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|s| s.to_str()) {
        hint.with_extension(ext);
    }
    let mut probed = symphonia::default::get_probe()
        .format(
            &hint,
            MediaSourceStream::new(Box::new(file), Default::default()),
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|e| format!("not a readable audio file: {e}"))?;
    let track = crate::audio_probe::audio_track(probed.format.as_ref()).ok_or("no audio track")?;
    let (track_id, params) = (track.id, track.codec_params.clone());
    let mut decoder = symphonia::default::get_codecs()
        .make(&params, &DecoderOptions::default())
        .map_err(|e| format!("cannot decode this file: {e}"))?;

    let lossless = is_lossless_ext(path);
    let total_frames = params.n_frames.unwrap_or(0);
    let mut rate = params.sample_rate.unwrap_or(0);
    let mut channels = params.channels.map(|c| c.count()).unwrap_or(0);
    let mut clip_tp: Option<ClipTpTracker> = None;
    let mut spec_tr: Option<SpectralTracker> = None;
    let mut bit_tr = BitDepthTracker::new(params.bits_per_sample, total_frames, channels.max(1));
    let mut sbuf: Option<SampleBuffer<f32>> = None;
    let mut frames_decoded = 0u64;

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let packet = match probed.format.next_packet() {
            Ok(p) => p,
            Err(symphonia::core::errors::Error::IoError(e))
                if e.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(e) => return Err(format!("reading failed: {e}")),
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(symphonia::core::errors::Error::DecodeError(_)) => continue,
            Err(e) => return Err(format!("decoding failed: {e}")),
        };

        bit_tr.push_decoded(&decoded);

        let spec = *decoded.spec();
        let n = decoded.frames();
        rate = spec.rate;
        channels = spec.channels.count();
        if sbuf.as_ref().is_none_or(|b| b.capacity() < n * channels) {
            sbuf = Some(SampleBuffer::new(n as u64, spec));
        }
        let sb = sbuf.as_mut().expect("just created");
        sb.copy_interleaved_ref(decoded);
        let interleaved = sb.samples();

        let ct = clip_tp.get_or_insert_with(|| ClipTpTracker::new(rate, channels));
        ct.push_interleaved(interleaved);

        let st = spec_tr.get_or_insert_with(|| SpectralTracker::new(rate, channels, total_frames));
        st.push_interleaved(interleaved);

        frames_decoded += n as u64;
    }

    let ct = clip_tp.ok_or("no audio frames decoded")?;
    let st = spec_tr.ok_or("no audio frames decoded")?;
    let clipping_isp = ct.finish();
    let fake_bit_depth = bit_tr.finish();
    let (active_stft_frames, fake_hires, lossy_transcode) = st.finish(lossless);
    let seconds = if rate > 0 { frames_decoded as f64 / rate as f64 } else { 0.0 };

    Ok(AuthenticityReport {
        path: path.to_path_buf(),
        sample_rate: rate,
        channels,
        seconds,
        declared_bits: fake_bit_depth.declared_bits,
        lossless,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
        active_stft_frames,
        fake_hires,
        lossy_transcode,
        clipping_isp,
        fake_bit_depth,
    })
}

/// Optional sub-millisecond fast-path screening from Moosik's already-resident
/// `PreFrames` spectrum cache (zero audio file decode!).
///
/// Scope boundary:
/// * **Can screen:** obvious lossy lowpass shelves below ~19.5 kHz when the
///   cache's upper frequency is ≥ 22 kHz.
/// * **Cannot replace full `analyze_file`:** Superlet `PreFrames` is capped at
///   `max_freq` (default 24 kHz, so blind to fake hi-res > 24 kHz), merges
///   high-frequency bins (cannot measure fine `sfb21` holes), stores dB display
///   magnitudes (blind to clipping / dBTP), and discards PCM integers (blind to
///   bit depth).
pub fn quick_cutoff_hint_from_preframes(
    plane: &crate::spectrum::cache::PreFrames,
    min_freq: f32,
    max_freq: f32,
    sample_rate: u32,
) -> Option<f32> {
    if plane.is_empty() || max_freq < 21_500.0 || sample_rate < 44_100 {
        return None;
    }
    let bars = plane.bars();
    let frames = plane.len();
    let step = (frames / 200).max(1);
    let mut row = vec![0u16; bars];
    let mut peaks = vec![0u16; bars];
    for f in (0..frames).step_by(step) {
        if plane.read_row_into(f, &mut row) {
            for (p, &c) in peaks.iter_mut().zip(&row) {
                if c > *p {
                    *p = c;
                }
            }
        }
    }
    let inv = plane.inv_max();
    let bar_db = |b: usize| -> f32 { -80.0 + 80.0 * (peaks[b] as f32 * inv) };
    // Approximate log-frequency bar index lookup
    let log_lo = min_freq.max(1.0).ln();
    let log_hi = max_freq.ln();
    let bar_of = |hz: f32| -> usize {
        let t = ((hz.ln() - log_lo) / (log_hi - log_lo)).clamp(0.0, 1.0);
        ((t * (bars - 1) as f32).round() as usize).min(bars - 1)
    };
    let mid_lo = bar_of(1000.0);
    let mid_hi = bar_of(4000.0).max(mid_lo + 1);
    let mid_db = (mid_lo..mid_hi).map(&bar_db).sum::<f32>() / (mid_hi - mid_lo) as f32;
    let nyq_edge = bar_of((sample_rate as f32 * 0.49).min(max_freq));
    for fc_khz in [15u32, 16, 17, 18, 19] {
        let fc = fc_khz as f32 * 1000.0;
        let b_pre = bar_of(fc - 1500.0);
        let b_cut = bar_of(fc);
        let b_post = bar_of(fc + 600.0);
        if b_post >= nyq_edge || b_cut <= b_pre {
            continue;
        }
        let pre = (b_pre..b_cut).map(&bar_db).sum::<f32>() / (b_cut - b_pre) as f32;
        let above = (b_post..=nyq_edge).map(&bar_db).sum::<f32>() / (nyq_edge - b_post + 1) as f32;
        if pre > mid_db - 40.0 && above < -76.0 && pre - above >= 28.0 {
            return Some(fc);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Fast unit tests (pure in-memory + temp WAV, no external tools required)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn write_wav_i16(path: &Path, rate: u32, samples: &[i16]) {
        let data_bytes = (samples.len() * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 2).to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        std::fs::write(path, out).unwrap();
    }

    fn write_wav_i24(path: &Path, rate: u32, samples_24: &[i32]) {
        let data_bytes = (samples_24.len() * 3) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&1u16.to_le_bytes()); // mono
        out.extend_from_slice(&rate.to_le_bytes());
        out.extend_from_slice(&(rate * 3).to_le_bytes());
        out.extend_from_slice(&3u16.to_le_bytes());
        out.extend_from_slice(&24u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples_24 {
            let b = s.to_le_bytes();
            out.extend_from_slice(&b[0..3]);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn authenticity_clipping_and_inter_sample_peak_unit() {
        let dir = std::env::temp_dir().join(format!("moosik_auth_clip_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let no = AtomicBool::new(false);

        // 1. Clean -6 dBFS sine
        let clean: Vec<i16> = (0..44_100)
            .map(|i| (0.5 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin() * 32767.0) as i16)
            .collect();
        let p_clean = dir.join("clean.wav");
        write_wav_i16(&p_clean, 44_100, &clean);
        let r = analyze_file(&p_clean, &no).unwrap();
        assert_eq!(r.clipping_isp.verdict, ClippingVerdict::Clean);
        assert!(r.clipping_isp.true_peak_dbtp < -5.5);

        // 2. Pure ISP: fs/4 @ 45° with continuous peak 0.92*sqrt(2) = 1.301 ->
        //    sampled points sit at ±0.92 (-0.72 dBFS, 0 sample clips), while the
        //    reconstructed waveform peaks at +2.28 dBTP!
        let isp: Vec<i16> = (0..44_100)
            .map(|i| {
                let ph = std::f64::consts::FRAC_PI_4 + i as f64 * std::f64::consts::FRAC_PI_2;
                let s = (0.92 * std::f64::consts::SQRT_2 * ph.sin()).clamp(-0.92, 0.92);
                (s * 32767.0).round() as i16
            })
            .collect();
        let p_isp = dir.join("isp.wav");
        write_wav_i16(&p_isp, 44_100, &isp);
        let r_isp = analyze_file(&p_isp, &no).unwrap();
        assert_eq!(r_isp.clipping_isp.clipped_runs, 0);
        assert!(r_isp.clipping_isp.sample_peak_dbfs < -0.5, "got sp {}", r_isp.clipping_isp.sample_peak_dbfs);
        assert!(r_isp.clipping_isp.true_peak_dbtp > 1.5, "got tp {}", r_isp.clipping_isp.true_peak_dbtp);
        assert_eq!(r_isp.clipping_isp.verdict, ClippingVerdict::HotIsp);

        // 3. Hard clipped sine (2x overdrive -> many clipped runs)
        let clipped: Vec<i16> = (0..44_100)
            .map(|i| {
                let v = (2.0 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / 44_100.0).sin()).clamp(-1.0, 1.0);
                (v * 32767.0).round() as i16
            })
            .collect();
        let p_clip = dir.join("clip.wav");
        write_wav_i16(&p_clip, 44_100, &clipped);
        let r_clip = analyze_file(&p_clip, &no).unwrap();
        assert!(r_clip.clipping_isp.clipped_runs >= 100);
        assert_eq!(r_clip.clipping_isp.verdict, ClippingVerdict::Clipped);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn authenticity_fake_bit_depth_variants_unit() {
        let dir = std::env::temp_dir().join(format!("moosik_auth_bits_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let no = AtomicBool::new(false);
        let n = 96_000usize;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u32 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        // Base music-like continuous 24-bit signal (sine + rich low-level noise in [-2^19, 2^19])
        let true24: Vec<i32> = (0..n)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                let s = 0.08 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()
                    + 0.04 * (2.0 * std::f64::consts::PI * 1320.0 * t).sin()
                    + ((next_u32() as f64 / u32::MAX as f64) - 0.5) * 0.02;
                (s * 8_388_607.0).round() as i32
            })
            .collect();
        let p_true = dir.join("true24.wav");
        write_wav_i24(&p_true, 48_000, &true24);
        let r_true = analyze_file(&p_true, &no).unwrap();
        assert_eq!(r_true.fake_bit_depth.verdict, BitDepthVerdict::TrueBitDepth, "{:?}", r_true.fake_bit_depth);

        // 16-in-24 exact zero-padded
        let pad16: Vec<i32> = true24.iter().map(|&v| (v >> 8) << 8).collect();
        let p_pad = dir.join("pad16.wav");
        write_wav_i24(&p_pad, 48_000, &pad16);
        let r_pad = analyze_file(&p_pad, &no).unwrap();
        assert_eq!(r_pad.fake_bit_depth.verdict, BitDepthVerdict::PaddedZeroBits);

        // 16-in-24 with 5 stray non-zero LSB samples (defeats naive bits_or!)
        let mut outlier16 = pad16.clone();
        for k in 0..5 {
            outlier16[k * 1000 + 17] |= 1;
        }
        let p_out = dir.join("outlier16.wav");
        write_wav_i24(&p_out, 48_000, &outlier16);
        let r_out = analyze_file(&p_out, &no).unwrap();
        assert_eq!(r_out.fake_bit_depth.verdict, BitDepthVerdict::OutlierPaddedBits);

        // 16-in-24 with ±1 LSB 24-bit dither (defeats bits_or!)
        let dither16: Vec<i32> = pad16
            .iter()
            .map(|&v| {
                let d = (next_u32() % 3) as i32 - 1;
                v.saturating_add(d)
            })
            .collect();
        let p_dith = dir.join("dither16.wav");
        write_wav_i24(&p_dith, 48_000, &dither16);
        let r_dith = analyze_file(&p_dith, &no).unwrap();
        assert_eq!(r_dith.fake_bit_depth.verdict, BitDepthVerdict::DitheredLowerBits, "{:?}", r_dith.fake_bit_depth);

        // 16-in-24 gain-scaled by -3 dB (0.707946) rounded to 24-bit (defeats bits_or!)
        let scaled16: Vec<i32> = pad16
            .iter()
            .map(|&v| ((v as f64) * 0.707945784).round() as i32)
            .collect();
        let p_scaled = dir.join("scaled16.wav");
        write_wav_i24(&p_scaled, 48_000, &scaled16);
        let r_scaled = analyze_file(&p_scaled, &no).unwrap();
        assert_eq!(r_scaled.fake_bit_depth.verdict, BitDepthVerdict::ScaledLowerBits, "{:?}", r_scaled.fake_bit_depth);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
