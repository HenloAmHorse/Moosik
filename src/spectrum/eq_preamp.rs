//! Optional headroom at the EQ output, estimated off the UI and audio threads.
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime};

use rodio::Source;

use super::eq::{Biquad, Crossfeed, EqSource, EqState, EqStateHandle, eq_biquad_coeffs};

// A 0.2 dB sample-peak margin. This is the EQ's output, before any other DSP.
const CEILING: f64 = 0.9772372209558107;
const DEBOUNCE: Duration = Duration::from_millis(350);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct TrackStamp {
    path: PathBuf,
    size: u64,
    modified: SystemTime,
}

impl TrackStamp {
    pub(super) fn read(path: &Path) -> Option<Self> {
        Self::from_metadata(path, std::fs::metadata(path).ok()?)
    }

    fn from_metadata(path: &Path, metadata: std::fs::Metadata) -> Option<Self> {
        if !metadata.is_file() { return None; }
        Some(Self { path: path.into(), size: metadata.len(), modified: metadata.modified().ok()? })
    }
}

pub(super) struct Peak {
    stamp: TrackStamp,
    channels: u16,
    gain: f64,
}

pub(crate) struct Estimate {
    pub(super) version: u64,
    pub(super) rate: u32,
    pub(super) fallback: f64,
    peak: Option<Peak>,
}

impl Estimate {
    pub(super) fn for_track(&self, stamp: Option<&TrackStamp>, channels: u16) -> f64 {
        self.peak.as_ref()
            .filter(|peak| stamp == Some(&peak.stamp) && peak.channels == channels)
            .map_or(self.fallback, |peak| peak.gain)
    }

    pub(crate) fn status(&self, path: Option<&Path>) -> (f64, bool) {
        self.peak.as_ref().filter(|peak| path == Some(peak.stamp.path.as_path()))
            .map_or((self.fallback, false), |peak| (peak.gain, true))
    }
}

fn gain(peak: f64) -> f64 {
    if !peak.is_finite() { return 0.0; }
    if peak <= 1.0 { 1.0 } else { CEILING / peak }
}

/// Applied at the final sample output, after the stateful filters. The L1 and
/// track estimates set steady gain. A linked frame's measured instantaneous
/// peak overrides both during a seek, retune, missing estimate, or bad input.
pub(super) struct Guard {
    pub(super) target: f64,
    current: f64,
    release: f64,
}

impl Guard {
    pub(super) fn new(rate: u32) -> Self {
        Self { target: 1.0, current: 1.0, release: 20.0 / f64::from(rate.max(20)) }
    }

    pub(super) fn update(&mut self, peak: f64) -> f64 {
        let cap = self.target.min(gain(peak));
        self.current = if cap <= self.current { cap } else { self.current + (cap - self.current) * self.release };
        self.current
    }
}

fn pole_radius(a: [f64; 2]) -> f64 {
    let disc = a[0] * a[0] - 4.0 * a[1];
    if disc < 0.0 { return a[1].abs().sqrt(); }
    let s = disc.sqrt();
    ((-a[0] + s) / 2.0).abs().max(((-a[0] - s) / 2.0).abs())
}

/// Estimate the L1 norm by running the impulse until the tail is small.
/// The output guard, independent of this finite sum, protects sample peaks.
fn l1(radius: f64, cancel: &AtomicBool, mut step: impl FnMut(f64) -> f64) -> Option<f64> {
    let block = (1.0 / (1.0 - radius.min(1.0 - 1e-9))).ceil().clamp(64.0, 65_536.0) as usize;
    let (mut total, mut x, mut quiet) = (0.0f64, 1.0f64, 0);
    for _ in 0..(1 << 24) / block {
        if cancel.load(Ordering::Relaxed) { return None; }
        let mut part = 0.0;
        for _ in 0..block {
            part += step(x).abs();
            x = 0.0;
        }
        total += part;
        if !total.is_finite() { return Some(f64::INFINITY); }
        quiet = if part <= 1e-13 * total { quiet + 1 } else { 0 };
        if quiet >= 2 { return Some(total); }
    }
    Some(f64::INFINITY)
}

fn chain_bound(eq: &EqState, cancel: &AtomicBool) -> Option<f64> {
    let rate = eq.sample_rate;
    let mut filters: Vec<_> = eq.bands.iter().filter(|b| eq.enabled && b.enabled).map(|b| {
        let (b, a) = eq_biquad_coeffs(b, rate);
        Biquad::new(b, a)
    }).collect();
    let radius = filters.iter().map(|b| pole_radius(b.a)).fold(0.0, f64::max);
    let bands = l1(radius, cancel, |x| filters.iter_mut().fold(x, |v, b| b.process(v)))?;
    let fir = if let Some(fir) = eq.fir.as_ref() {
        let mut bound = 0.0f64;
        for taps in &fir.taps {
            if cancel.load(Ordering::Relaxed) { return None; }
            let resampled;
            let taps = if fir.rate == rate { taps } else {
                resampled = crate::chords::resample(taps, fir.rate, rate);
                &resampled
            };
            bound = bound.max(taps.iter().map(|v| f64::from(v.abs())).sum());
        }
        bound
    } else { 1.0 };
    let cf = if let Some((fc, db)) = eq.crossfeed {
        let radius = (-std::f64::consts::TAU * f64::from(fc) / f64::from(rate)).exp().max(0.9);
        let mut own = Crossfeed::new(rate, fc, db);
        let mut other = Crossfeed::new(rate, fc, db);
        l1(radius, cancel, |x| own.frame(x, 0.0).0)?
            + l1(radius, cancel, |x| other.frame(0.0, x).0)?
    } else { 1.0 };
    let manual = if eq.enabled { 10f64.powf(f64::from(eq.preamp_db) / 20.0) } else { 1.0 };
    Some(manual * bands * fir * cf)
}

impl EqState {
    fn preamp_snapshot(&self) -> Self {
        Self {
            bands: self.bands.clone(), preamp_db: self.preamp_db, fir: self.fir.clone(),
            crossfeed: self.crossfeed, enabled: self.enabled, sample_rate: self.sample_rate,
            version: self.version, ..Self::new()
        }
    }
}

fn measure(path: &Path, eq: EqState, cancel: &AtomicBool) -> Option<(Peak, f64)> {
    if cancel.load(Ordering::Relaxed) || crate::dsd::is_dsd_path(path) { return None; }
    let f = File::open(path).ok()?;
    let stamp = TrackStamp::from_metadata(path, f.metadata().ok()?)?;
    let src = rodio::Decoder::new(BufReader::new(f)).ok()?;
    let channels = src.channels();
    if src.sample_rate() != eq.sample_rate || !(1..=2).contains(&channels) { return None; }
    let mut source = EqSource::new(src.convert_samples::<f32>(), Arc::new(Mutex::new(eq)));
    let peak = source.measure_raw_peak(cancel)?;
    if cancel.load(Ordering::Relaxed) || TrackStamp::read(path) != Some(stamp.clone()) { return None; }
    Some((Peak { stamp, channels, gain: gain(peak) }, peak))
}

#[derive(Default)]
pub(crate) struct Controller {
    key: Option<(PathBuf, u64)>,
    changed: Option<Instant>,
    job: Option<Job>,
}

struct Job {
    cancel: Arc<AtomicBool>,
    messages: mpsc::Receiver<Estimate>,
    thread: std::thread::JoinHandle<()>,
}

impl Drop for Job {
    fn drop(&mut self) { self.cancel.store(true, Ordering::Relaxed); }
}

impl Controller {
    pub(crate) fn active(&self) -> bool {
        self.key.is_some() || self.job.is_some()
    }

    /// One one-core worker, debounced against dragging. The UI holds the EQ
    /// mutex only for copying settings and publishing the scalar results.
    pub(crate) fn update(&mut self, state: &EqStateHandle, path: Option<&Path>, ctx: &egui::Context) {
        let Ok(mut eq) = state.lock() else { return };
        let path = path.filter(|_| eq.auto_preamp && eq.is_active());
        let wanted = path.map(|p| (p, eq.version));
        if self.key.as_ref().map(|(p, v)| (p.as_path(), *v)) != wanted {
            if let Some(job) = &self.job { job.cancel.store(true, Ordering::Relaxed); }
            self.key = wanted.map(|(path, version)| (path.into(), version));
            self.changed = path.map(|_| Instant::now());
        }
        if let Some(job) = &self.job {
            let finished = job.thread.is_finished();
            while let Ok(message) = job.messages.try_recv() {
                if !job.cancel.load(Ordering::Relaxed) && message.version == eq.version && path.is_some() {
                    eq.auto_estimate = Some(message);
                    eq.auto_serial = eq.auto_serial.wrapping_add(1);
                }
            }
            if finished { self.job = None; }
        }
        if self.job.is_none() && self.changed.is_some_and(|t| t.elapsed() >= DEBOUNCE) {
            let Some(path) = path.map(Path::to_path_buf) else { return };
            self.changed = None;
            let snapshot = eq.preamp_snapshot();
            let cached = eq.auto_estimate.as_ref()
                .filter(|e| e.version == eq.version && e.rate == eq.sample_rate).map(|e| e.fallback);
            drop(eq);
            let cancel = Arc::new(AtomicBool::new(false));
            let worker_cancel = cancel.clone();
            let (tx, messages) = mpsc::channel();
            let ctx = ctx.clone();
            let thread = std::thread::Builder::new().name("eq-headroom".into()).spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows_sys::Win32::System::Threading::*;
                    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                let (version, rate) = (snapshot.version, snapshot.sample_rate);
                let bound = || chain_bound(&snapshot, &worker_cancel)
                    .map(|value| if value.is_finite() { gain(value) } else { 1.0 });
                let Some(fallback) = cached.or_else(bound) else { return };
                if tx.send(Estimate { version, rate, fallback, peak: None }).is_err() { return; }
                ctx.request_repaint();
                if let Some((peak, _)) = measure(&path, snapshot, &worker_cancel) {
                    let _ = tx.send(Estimate { version, rate, fallback, peak: Some(peak) });
                }
                ctx.request_repaint();
            });
            if let Ok(thread) = thread { self.job = Some(Job { cancel, messages, thread }); }
        } else if self.changed.is_some() {
            ctx.request_repaint_after(DEBOUNCE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::eq::{BandKind, EqBand};

    fn boost(rate: u32, db: f32) -> EqState {
        let mut band = EqBand::default_peak(110.0);
        band.kind = BandKind::LowShelf;
        band.gain_db = db;
        EqState { bands: vec![band], sample_rate: rate, auto_preamp: true, ..EqState::new() }
    }

    #[test]
    fn controller_rejects_old_track_and_snapshot_then_publishes_the_current_peak() {
        let root = crate::spectrum::test_profile::root();
        let paths = [root.join("headroom-old.wav"), root.join("headroom-current.wav")];
        crate::spectrum::r13_soak_tests::write_wav(&paths[0], 48_000, 0.5, 36.0, 71.0, 1);
        crate::spectrum::r13_soak_tests::write_wav(&paths[1], 48_000, 0.5, 43.0, 83.0, 2);
        let state = Arc::new(Mutex::new(boost(48_000, 8.0)));
        let mut worker = Controller::default();
        let ctx = egui::Context::default();
        worker.update(&state, Some(&paths[0]), &ctx);
        assert!(worker.job.is_none(), "debounce must precede decoder startup");
        worker.changed = Some(Instant::now() - DEBOUNCE);
        worker.update(&state, Some(&paths[0]), &ctx);
        assert!(worker.job.is_some());
        {
            let mut eq = state.lock().unwrap();
            eq.bands[0].gain_db = 6.0;
            eq.bump();
        }
        worker.update(&state, Some(&paths[1]), &ctx);
        worker.changed = Some(Instant::now() - DEBOUNCE);
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            worker.update(&state, Some(&paths[1]), &ctx);
            if !worker.active() || (worker.job.is_none() && worker.changed.is_none()) { break; }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
        let eq = state.lock().unwrap();
        let result = eq.auto_estimate.as_ref().unwrap();
        assert_eq!(result.version, eq.version);
        assert!(result.status(Some(&paths[1])).1);
        assert!(!result.status(Some(&paths[0])).1);
        assert!(result.for_track(TrackStamp::read(&paths[1]).as_ref(), 2) > result.fallback);
        assert_eq!(result.for_track(TrackStamp::read(&paths[0]).as_ref(), 2), result.fallback);
    }

    #[test]
    #[ignore = "uses the owner's designated read-only Test Music Files"]
    fn measure_gain_recovered_on_local_tracks() {
        let root = std::env::var_os("MOOSIK_R6_MUSIC").expect("private test music folder");
        let mut files = std::fs::read_dir(root).unwrap().filter_map(Result::ok)
            .map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "wav" || e == "flac")).collect::<Vec<_>>();
        files.sort();
        assert!(files.len() >= 4);
        let cancel = AtomicBool::new(false);
        for (i, path) in files.iter().take(4).enumerate() {
            let rate = rodio::Decoder::new(BufReader::new(File::open(path).unwrap())).unwrap().sample_rate();
            for (name, eq) in [
                ("shelf8", boost(rate, 8.0)),
                ("cut-only", boost(rate, -8.0)),
                ("32-band", EqState {
                    bands: (0..32).map(|i| {
                        let mut band = EqBand::default_peak(25.0 * 1.25f32.powi(i));
                        band.gain_db = if i % 2 == 0 { 3.0 } else { -1.5 };
                        band
                    }).collect(),
                    sample_rate: rate,
                    ..EqState::new()
                }),
            ] {
                let t = Instant::now();
                let conservative = gain(chain_bound(&eq, &cancel).unwrap());
                let bound_ms = t.elapsed().as_secs_f64() * 1000.0;
                let t = Instant::now();
                let (peak, raw) = measure(path, eq, &cancel).unwrap();
                let scan_ms = t.elapsed().as_secs_f64() * 1000.0;
                let db = |v: f64| 20.0 * v.log10();
                println!("PREAMP track={} rate={rate} filter={name} raw_peak_db={:.2} l1_db={:.2} track_db={:.2} recovered_db={:.2} bound_ms={bound_ms:.1} scan_ms={scan_ms:.1}",
                    i + 1, db(raw), db(conservative), db(peak.gain), db(peak.gain / conservative));
            }
        }
    }
}
