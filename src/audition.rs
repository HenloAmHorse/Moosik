//! 1.6.3: listen to a box drawn on the whole-track view — that stretch of
//! time, only those frequencies. A monitoring aid: it never goes through
//! the bit-perfect path, and it is made from at most `MAX_SECONDS` of the
//! song, decoded from the file and dropped after.
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use rustfft::{num_complex::Complex, FftPlanner};

/// The longest stretch one box plays.
pub const MAX_SECONDS: f64 = 30.0;

/// The box: seconds and Hz.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub t0: f64,
    pub t1: f64,
    pub f0: f32,
    pub f1: f32,
}

/// A clip ready to play: rate, channels, interleaved samples.
pub struct Clip {
    pub rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
}

/// Decode the region's time from the file (stopping once past it) and keep
/// only its frequencies.
pub fn make(path: &Path, r: Region, cancel: &AtomicBool) -> Result<Clip, String> {
    let (t0, t1) = (r.t0.max(0.0), r.t1.min(r.t0.max(0.0) + MAX_SECONDS));
    if t1 <= t0 {
        return Err("the box has no length".into());
    }
    let past = AtomicBool::new(false);
    let mut out: Option<Clip> = None;
    let mut at = 0u64;
    let res = crate::measure::each_block(path, &past, &AtomicU32::new(0), |rate, ch, s| {
        if cancel.load(Ordering::Relaxed) {
            past.store(true, Ordering::Relaxed);
            return;
        }
        let c = out.get_or_insert_with(|| Clip { rate, channels: ch, samples: Vec::new() });
        let (a, b) = ((t0 * f64::from(rate)) as u64, (t1 * f64::from(rate)) as u64);
        let n = (s.len() / ch) as u64;
        let (from, to) = (a.max(at), b.min(at + n));
        if from < to {
            c.samples.extend_from_slice(&s[((from - at) as usize) * ch..((to - at) as usize) * ch]);
        }
        at += n;
        if at >= b {
            past.store(true, Ordering::Relaxed);
        }
    });
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    match res {
        Ok(()) => {}
        Err(e) if e == "cancelled" && past.load(Ordering::Relaxed) => {}
        Err(e) => return Err(e),
    }
    let mut c = out.filter(|c| !c.samples.is_empty()).ok_or("the box is past the end of the song")?;
    band(&mut c, r.f0.min(r.f1), r.f0.max(r.f1));
    fade(&mut c, 0.015);
    Ok(c)
}

/// Keep `lo..hi` Hz of each channel: zero-phase, with a sixth of an octave
/// of cosine taper at each edge so the cut does not ring.
pub fn band(c: &mut Clip, lo: f32, hi: f32) {
    let frames = c.samples.len() / c.channels.max(1);
    if frames == 0 {
        return;
    }
    let n = frames.next_power_of_two() * 2;
    let mut planner = FftPlanner::<f32>::new();
    let (fwd, inv) = (planner.plan_fft_forward(n), planner.plan_fft_inverse(n));
    let hz = c.rate as f32 / n as f32;
    let edge = 2f32.powf(1.0 / 6.0);
    let gain = |f: f32| -> f32 {
        let taper = |x: f32| 0.5 - 0.5 * (std::f32::consts::PI * x.clamp(0.0, 1.0)).cos();
        let below = if lo <= 0.0 { 1.0 } else { taper((f / (lo / edge)).log2() / edge.log2()) };
        let above = taper(((hi * edge) / f.max(1e-6)).log2() / edge.log2());
        below.min(above)
    };
    let gains: Vec<f32> = (0..=n / 2).map(|k| gain(k as f32 * hz)).collect();
    for ch in 0..c.channels {
        let mut buf: Vec<Complex<f32>> = (0..n)
            .map(|i| Complex::new(if i < frames { c.samples[i * c.channels + ch] } else { 0.0 }, 0.0))
            .collect();
        fwd.process(&mut buf);
        for k in 0..n {
            buf[k] *= gains[k.min(n - k)];
        }
        inv.process(&mut buf);
        for i in 0..frames {
            c.samples[i * c.channels + ch] = buf[i].re / n as f32;
        }
    }
}

/// Fade in and out over `secs`, so the clip starts and stops without a click.
fn fade(c: &mut Clip, secs: f32) {
    let frames = c.samples.len() / c.channels.max(1);
    let k = ((c.rate as f32 * secs) as usize).min(frames / 2).max(1);
    for i in 0..k {
        let g = i as f32 / k as f32;
        for ch in 0..c.channels {
            c.samples[i * c.channels + ch] *= g;
            c.samples[(frames - 1 - i) * c.channels + ch] *= g;
        }
    }
}

/// A box being made and then played: stoppable, and dropped when done.
pub struct Player {
    job: Option<(std::sync::Arc<AtomicBool>, std::sync::mpsc::Receiver<Result<Clip, String>>)>,
    out: Option<(Option<rodio::OutputStream>, rodio::Sink)>,
    pub error: Option<String>,
}

impl Player {
    /// A clip already made (a test signal): it plays at the next tick.
    pub fn of(c: Clip) -> Player {
        let (tx, rx) = std::sync::mpsc::channel();
        let _ = tx.send(Ok(c));
        Player { job: Some((std::sync::Arc::new(AtomicBool::new(false)), rx)), out: None, error: None }
    }

    /// Start making the box from the file, in the background.
    pub fn start(path: std::path::PathBuf, r: Region) -> Player {
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let (tx, rx) = std::sync::mpsc::channel();
        let s = stop.clone();
        let _ = std::thread::Builder::new().name("audition".into()).spawn(move || {
            let _ = tx.send(make(&path, r, &s));
        });
        Player { job: Some((stop, rx)), out: None, error: None }
    }

    /// Play the box once it is made: on the player's shared output when it
    /// has one, else on a stream of its own. An exclusive (bit-perfect)
    /// route keeps the device, and the box says so instead of taking it.
    pub fn tick(&mut self, shared: Option<&rodio::OutputStreamHandle>, volume: f32) -> bool {
        if let Some((_, rx)) = &self.job {
            match rx.try_recv() {
                Ok(Ok(c)) => {
                    self.job = None;
                    let own = if shared.is_none() { rodio::OutputStream::try_default().ok() } else { None };
                    let handle = shared.cloned().or_else(|| own.as_ref().map(|(_, h)| h.clone()));
                    match handle.map(|h| rodio::Sink::try_new(&h)) {
                        Some(Ok(sink)) => {
                            sink.set_volume(volume.clamp(0.0, 1.0));
                            sink.append(rodio::buffer::SamplesBuffer::new(c.channels as u16, c.rate, c.samples));
                            self.out = Some((own.map(|(s, _)| s), sink));
                        }
                        _ => self.error = Some("no output for the box; if bit-perfect output holds the device, switch it off first".into()),
                    }
                }
                Ok(Err(e)) => {
                    self.job = None;
                    self.error = (e != "cancelled").then_some(e);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => return true,
                Err(std::sync::mpsc::TryRecvError::Disconnected) => self.job = None,
            }
        }
        self.out.as_ref().is_some_and(|(_, s)| !s.empty())
    }

    pub fn stop(&mut self) {
        if let Some((s, _)) = &self.job {
            s.store(true, Ordering::Relaxed);
        }
        self.job = None;
        self.out = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn level(x: &[f32], rate: u32, f: f32) -> f32 {
        // The amplitude of `f` in x, by correlation over whole cycles.
        let n = x.len();
        let (mut s, mut c) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            let p = std::f64::consts::TAU * f64::from(f) * i as f64 / f64::from(rate);
            s += f64::from(v) * p.sin();
            c += f64::from(v) * p.cos();
        }
        (2.0 * (s * s + c * c).sqrt() / n as f64) as f32
    }

    #[test]
    fn a_band_keeps_its_frequencies_and_drops_the_rest() {
        let rate = 48_000;
        let samples: Vec<f32> = (0..rate as usize).map(|i| {
            let t = i as f32 / rate as f32;
            0.5 * (std::f32::consts::TAU * 300.0 * t).sin() + 0.5 * (std::f32::consts::TAU * 3000.0 * t).sin()
        }).collect();
        let mut c = Clip { rate, channels: 1, samples };
        band(&mut c, 2000.0, 5000.0);
        let mid = &c.samples[4800..43_200];
        assert!(level(mid, rate, 3000.0) > 0.49, "kept: {}", level(mid, rate, 3000.0));
        assert!(level(mid, rate, 300.0) < 0.001, "dropped: {}", level(mid, rate, 300.0));
    }

    #[test]
    fn a_full_band_changes_nothing_between_its_fades() {
        let rate = 44_100;
        let samples: Vec<f32> = (0..2 * 20_000).map(|i| ((i as f32) * 0.37).sin() * 0.1).collect();
        let mut c = Clip { rate, channels: 2, samples: samples.clone() };
        band(&mut c, 0.0, 200_000.0);
        let worst = c.samples.iter().zip(&samples).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "{worst}");
    }

    #[test]
    fn fades_start_and_end_at_silence() {
        let mut c = Clip { rate: 1000, channels: 2, samples: vec![1.0; 2000] };
        fade(&mut c, 0.015);
        assert_eq!(c.samples[0], 0.0);
        assert_eq!(c.samples[1999], 0.0);
        assert_eq!(c.samples[1000], 1.0);
    }
}
