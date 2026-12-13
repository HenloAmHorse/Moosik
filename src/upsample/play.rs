//! Playback through a certified filter (1.6.3, off by default).
//!
//! Only on the shared output, and only where the output runs faster than
//! the file: there the mixer would otherwise convert the rate itself, by
//! linear interpolation. Here the certified filter does it instead, last in
//! the chain, so the spectrum, EQ and practice tools all see the file's own
//! rate as before. Never bit-perfect, and never on the exclusive path.
//!
//! What is proven, and of what (SPEC §9.4):
//! - The output is the filter's offline render of exactly the samples the
//!   chain hands it, bit for bit, cut into blocks however the mixer pulls.
//! - A track starts with silence before it. A seek is a cut, as it is for
//!   the whole chain (the EQ and the meters start again there, and a
//!   decoder need not land on the very sample asked for): from the cut on,
//!   the render of what is played from there.
//! - Gapless: a track queued behind one through the same filter takes over
//!   its state, so the two come out as the render of one signal, joined
//!   without a seam.
//! - In float, unscaled: |y| ≤ `Filter::overshoot()`·max|x|. A band-limited
//!   signal can rise between its samples above the samples themselves;
//!   these are those values (the ones a DAC's own reconstruction meets).
//!   Whether an output over 1 clips is up to what follows: the volume, the
//!   OS mixer and the device's format.

use super::{Filter, Keep, Phase, Rates, Stream};
use rodio::Source;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

type Key = (Rates, Keep, Phase);

#[derive(Default)]
struct Store {
    ready: HashMap<Key, Arc<Filter>>,
    /// The one being built (one at a time, at below-normal priority).
    building: Option<Key>,
    /// When each one last failed: tried again a minute later.
    failed: HashMap<Key, Instant>,
}

fn store() -> &'static Mutex<Store> {
    static S: OnceLock<Mutex<Store>> = OnceLock::new();
    S.get_or_init(Default::default)
}

#[cfg(windows)]
fn lower_this_threads_priority() {
    use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL};
    // SAFETY: the pseudo-handle of the calling thread, always valid.
    unsafe {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}
#[cfg(not(windows))]
fn lower_this_threads_priority() {}

/// The certified filter, if ready; otherwise it starts being built (on a
/// thread of its own, one filter at a time) and this track plays as before.
pub fn filter_for(rates: Rates, keep: Keep, phase: Phase, cache: &std::path::Path) -> Option<Arc<Filter>> {
    let key = (rates, keep, phase);
    let mut s = store().lock().ok()?;
    if let Some(f) = s.ready.get(&key) {
        return Some(f.clone());
    }
    let recent_failure = s.failed.get(&key).is_some_and(|t| t.elapsed() < Duration::from_secs(60));
    if s.building.is_some() || recent_failure {
        return None;
    }
    s.building = Some(key);
    let cache = cache.to_path_buf();
    let spawned = std::thread::Builder::new().name("upsample-design".into()).spawn(move || {
        lower_this_threads_priority();
        let f = Filter::build(rates, keep, phase, Some(&cache), &super::NEVER);
        if let Ok(mut s) = store().lock() {
            s.building = None;
            match f {
                Some(f) => {
                    s.ready.insert(key, Arc::new(f));
                }
                None => {
                    s.failed.insert(key, Instant::now());
                }
            }
        }
    });
    if spawned.is_err() {
        s.building = None;
        s.failed.insert(key, Instant::now());
    }
    None
}

/// The certified filter playback already holds in memory for `(rates, keep, phase)`.
pub(crate) fn cached_filter(rates: Rates, keep: Keep, phase: Phase) -> Option<Arc<Filter>> {
    store().lock().ok()?.ready.get(&(rates, keep, phase)).cloned()
}

/// Share a certified filter built elsewhere (e.g. export) with playback and
/// subsequent exports.
pub(crate) fn remember_filter(filter: Arc<Filter>) {
    if let Ok(mut s) = store().lock() {
        let key = (filter.rates, filter.keep, filter.phase);
        s.failed.remove(&key);
        s.ready.entry(key).or_insert(filter);
    }
}

/// Where one track's filter state passes to the next, for gapless play.
pub struct Link {
    format: (usize, usize),
    successor: AtomicBool,
    /// Only the device's sequential source pulls access the history.
    carry: Mutex<Carry>,
}

struct Carry {
    streams: Vec<Stream<Arc<Filter>>>,
    seen: Option<u64>,
}

impl Link {
    fn new(filter: &Arc<Filter>, channels: usize) -> Self {
        Self {
            format: (Arc::as_ptr(filter) as usize, channels),
            successor: AtomicBool::new(false),
            carry: Mutex::new(Carry {
                streams: (0..channels).map(|_| Stream::for_playback(filter.clone())).collect(),
                seen: None,
            }),
        }
    }

    fn announce(&self, format: (usize, usize)) {
        self.successor.store(self.format == format, Ordering::Release);
    }
}

/// `src` through the filter to `to` Hz when one is ready and `to` is above
/// the source's rate; otherwise `src` as it is. `prev` is the link of the
/// track this one follows gaplessly, if any; the link returned is this
/// one's own, for the track after it (None when not upsampled). The
/// result goes to `append`; only once it is queued is it announced as the
/// successor, so a track ending in between finishes with its own tail.
pub fn wrap<S: Source<Item = f32> + Send + 'static>(
    src: S,
    to: Option<u32>,
    keep: Keep,
    phase: Phase,
    cache: &std::path::Path,
    prev: Option<Arc<Link>>,
    append: impl FnOnce(Box<dyn Source<Item = f32> + Send>),
) -> Option<Arc<Link>> {
    let from = src.sample_rate();
    match to.and_then(|to| Rates::new(from, to)).and_then(|r| {
        let (keep, phase) = offered(&r, keep, phase);
        filter_for(r, keep, phase, cache)
    }) {
        Some(f) => {
            let mut up = Upsampled::new(src, f);
            let me = (Arc::as_ptr(&up.f) as usize, up.ch);
            up.incoming = prev.clone();
            let link = up.outgoing.clone();
            append(Box::new(up));
            if let Some(prev) = prev { prev.announce(me); }
            Some(link)
        }
        None => {
            append(Box::new(src));
            None
        }
    }
}

/// What plays when `keep` and `phase` are asked for at `r`: a choice not
/// proven there gives way to the nearest one that is, rather than to the
/// mixer's linear interpolation: Apodizing that does not fit to Stopband
/// (the stopband from F/2, certified at every supported pair: min-phase-survey.txt), minimum phase
/// where it is not proven to linear phase (the same bands).
pub fn offered(r: &Rates, keep: Keep, phase: Phase) -> (Keep, Phase) {
    // Phase is judged on the keep asked for: Apodizing + Minimum is never a
    // pair on offer, so falling back to Stopband does not make it one.
    let phase = if phase == Phase::Minimum && !(keep == Keep::Stopband && r.min_phase_proven()) { Phase::Linear } else { phase };
    let keep = if r.fits(keep) { keep } else { Keep::Stopband };
    (keep, phase)
}

/// Upsampled output (1.6.3): what the listener asked the device to run at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OutRate {
    /// The song's rate times two (44.1 → 88.2, 48 → 96 kHz).
    Twice,
    /// The highest the device takes, its own family first (44.1 → 176.4 / 352.8).
    Highest,
    /// This rate, whatever the song.
    Fixed(u32),
}

impl OutRate {
    /// Settings value: 0 = off (the Windows mixer), 1 = ×2, 2 = highest, else Hz.
    pub fn from_setting(v: u32) -> Option<OutRate> {
        match v {
            0 => None,
            1 => Some(OutRate::Twice),
            2 => Some(OutRate::Highest),
            hz => Some(OutRate::Fixed(hz)),
        }
    }
}

/// The rate to open the device at for a song at `from`: one the device takes
/// (`dac`, empty = not known, so anything) that the certified upsampler can
/// reach from `from`, or `from` itself. When nothing asked for fits, the
/// song's own rate (played as is) if the device takes it; None = the device
/// takes neither (the Windows mixer plays it).
pub fn output_rate(from: u32, want: OutRate, dac: &[u32]) -> Option<u32> {
    let takes = |r: u32| dac.is_empty() || dac.contains(&r);
    let ok = |r: u32| r <= 384_000 && takes(r) && (r == from || Rates::new(from, r).is_some());
    let fits: Vec<u32> = if dac.is_empty() {
        [from, 48_000, 88_200, 96_000, 176_400, 192_000, 352_800, 384_000].into_iter().filter(|&r| ok(r)).collect()
    } else {
        dac.iter().copied().filter(|&r| ok(r)).collect()
    };
    let pick = match want {
        OutRate::Twice => Some(from * 2).filter(|&r| ok(r))
            .or_else(|| fits.iter().copied().filter(|&r| r > from && r < from * 2).max()),
        OutRate::Highest => fits.iter().copied().filter(|&r| r > from && r % from == 0).max()
            .or_else(|| fits.iter().copied().filter(|&r| r > from).max()),
        OutRate::Fixed(hz) => Some(hz).filter(|&r| ok(r)),
    };
    pick.or_else(|| Some(from).filter(|&r| takes(r)))
}

/// Outputs made at a time: the mixer is told each block's length, so it
/// re-reads rate and channels only between blocks, never inside one. Small,
/// so the chain upstream (the spectrum's tap) runs at most this far ahead
/// of what is heard (about 11 ms at 48 kHz).
const BLOCK: usize = 512;

pub struct Upsampled<S> {
    inner: S,
    f: Arc<Filter>,
    ch: usize,
    streams: Vec<Stream<Arc<Filter>>>,
    out: Vec<VecDeque<f32>>,
    /// Inputs taken since the start or the last seek (or the track before).
    seen: u64,
    /// No more input for the filter: it ended, or changed rate or channels.
    ended: bool,
    /// Past such a change: once `out` is empty the rest passes through.
    bypass: bool,
    /// The end is settled: the state handed on, or the tail made. Settled
    /// only when every output of this track's own is played, so a successor
    /// queued until then still joins, and a track cut short hands on nothing.
    done: bool,
    /// Where inside the frame the mixer is reading.
    next_ch: usize,
    /// Zeros still owed to finish a frame a seek cut into, and its format.
    pad: usize,
    pad_fmt: (u16, u32),
    started: bool,
    frame: Vec<f32>,
    scratch: Vec<f64>,
    incoming: Option<Arc<Link>>,
    outgoing: Arc<Link>,
}

impl<S: Source<Item = f32>> Upsampled<S> {
    pub fn new(inner: S, f: Arc<Filter>) -> Self {
        let ch = usize::from(inner.channels().max(1));
        let streams = (0..ch).map(|_| Stream::for_playback(f.clone())).collect();
        let burst = f.rates.l.div_ceil(f.rates.m) as usize;
        let tail = f.centre.div_ceil(u64::from(f.rates.m)) as usize;
        let outgoing = Arc::new(Link::new(&f, ch));
        Upsampled {
            inner,
            f,
            ch,
            streams,
            out: (0..ch).map(|_| VecDeque::with_capacity((BLOCK + burst).max(tail))).collect(),
            seen: 0,
            ended: false,
            bypass: false,
            done: false,
            next_ch: 0,
            pad: 0,
            pad_fmt: (0, 0),
            started: false,
            frame: vec![0.0; ch],
            scratch: Vec::with_capacity(burst.max(tail)),
            incoming: None,
            outgoing,
        }
    }

    fn fits(&self) -> bool {
        usize::from(self.inner.channels()) == self.ch && self.inner.sample_rate() == self.f.rates.from
    }

    /// Past a change of format, with every output made played.
    fn passing(&self) -> bool {
        self.bypass && self.done && self.buffered() == 0
    }

    /// The format of the samples the mixer reads next.
    fn format(&self) -> (u16, u32) {
        if self.pad > 0 {
            self.pad_fmt
        } else if self.passing() || (!self.started && !self.fits()) {
            (self.inner.channels(), self.inner.sample_rate())
        } else {
            (self.ch as u16, self.f.rates.to())
        }
    }

    /// Takes over the state the track before left, once, at the start.
    fn take_carry(&mut self) {
        if let Some(link) = &self.incoming
            && let Ok(mut l) = link.carry.try_lock()
            && let Some(seen) = l.seen.take()
        {
            std::mem::swap(&mut self.streams, &mut l.streams);
            self.seen = seen;
        }
    }

    /// At a frame's start with nothing made: the next block, or the end.
    fn settle(&mut self) {
        if !self.ended {
            self.fill();
        }
        if !self.ended || self.done || !self.out[0].is_empty() {
            return;
        }
        self.done = true;
        // Every output of this track's own is played: hand the state on
        // when a successor through the same filter is queued by now,
        // otherwise finish with silence.
        if !self.bypass
            && self.outgoing.successor.load(Ordering::Acquire)
            && let Ok(mut l) = self.outgoing.carry.try_lock()
        {
            for (carry, stream) in l.streams.iter_mut().zip(&self.streams) {
                carry.copy_history_from(stream);
            }
            l.seen = Some(self.seen);
            return;
        }
        for (c, s) in self.streams.iter_mut().enumerate() {
            self.scratch.clear();
            s.finish(self.seen, &mut self.scratch);
            self.out[c].extend(self.scratch.iter().map(|&y| y as f32));
        }
    }

    /// Up to a block of outputs per channel, until the input ends.
    fn fill(&mut self) {
        while !self.ended && self.out[0].len() < BLOCK {
            if !self.fits() {
                self.bypass = true;
                self.ended = true;
                break;
            }
            let mut got = 0;
            for x in self.frame.iter_mut() {
                match self.inner.next() {
                    Some(v) => {
                        *x = v;
                        got += 1;
                    }
                    None => break,
                }
            }
            if got < self.ch {
                // A partial last frame cannot be placed: it is dropped, as
                // the mixer would drop it.
                self.ended = true;
                break;
            }
            self.seen += 1;
            for (c, s) in self.streams.iter_mut().enumerate() {
                self.scratch.clear();
                s.push(&[f64::from(self.frame[c])], &mut self.scratch);
                self.out[c].extend(self.scratch.iter().map(|&y| y as f32));
            }
        }
    }

    /// Afresh from where the source now is: a track starting there.
    fn restart(&mut self) {
        self.next_ch = 0;
        self.streams.iter_mut().for_each(Stream::rewind);
        self.out.iter_mut().for_each(VecDeque::clear);
        self.seen = 0;
        self.ended = false;
        self.bypass = false;
        self.done = false;
        self.settle();
    }

    fn buffered(&self) -> usize {
        // Every channel holds the same count at a frame's start; inside one,
        // the channels before `next_ch` hold one fewer.
        self.out.iter().map(VecDeque::len).sum()
    }
}

impl<S: Source<Item = f32>> Iterator for Upsampled<S> {
    type Item = f32;
    fn next(&mut self) -> Option<f32> {
        if self.pad > 0 {
            self.pad -= 1;
            // The frame being finished advances too, so a second seek
            // inside it pads only what is left of it.
            self.next_ch = (self.next_ch + 1) % usize::from(self.pad_fmt.0.max(1));
            if self.pad == 0 {
                self.restart();
            }
            return Some(0.0);
        }
        if !self.started {
            self.started = true;
            self.take_carry();
            self.settle();
        }
        if self.passing() {
            let v = self.inner.next();
            if v.is_some() {
                self.next_ch = (self.next_ch + 1) % usize::from(self.inner.channels().max(1));
            }
            return v;
        }
        let v = self.out[self.next_ch].pop_front()?;
        self.next_ch = (self.next_ch + 1) % self.ch;
        if self.next_ch == 0 && self.out[0].is_empty() {
            self.settle();
        }
        Some(v)
    }
}

impl<S: Source<Item = f32>> Source for Upsampled<S> {
    /// The rest of the block made, so the mixer reads rate and channels
    /// again only where they may change; 0 once over.
    fn current_frame_len(&self) -> Option<usize> {
        if self.pad > 0 {
            Some(self.pad)
        } else if self.passing() || (!self.started && !self.fits()) {
            self.inner.current_frame_len()
        } else if !self.started {
            // Nothing made yet: a frame of this rate, then the first block.
            Some(self.ch)
        } else {
            Some(self.buffered())
        }
    }
    fn channels(&self) -> u16 {
        self.format().0
    }
    fn sample_rate(&self) -> u32 {
        self.format().1
    }
    fn total_duration(&self) -> Option<Duration> {
        self.inner.total_duration()
    }
    /// A cut: the source seeks, and the filter starts afresh on what it
    /// plays from there (the same as a track starting there), handing on
    /// nothing from before. A frame the mixer was part-way through is
    /// finished with zeros first, in that frame's format.
    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        let fmt = self.format();
        self.inner.try_seek(pos)?;
        let width = usize::from(fmt.0.max(1));
        self.pad = (width - self.next_ch % width) % width;
        self.pad_fmt = fmt;
        self.out.iter_mut().for_each(VecDeque::clear);
        if let Ok(mut l) = self.outgoing.carry.try_lock() {
            l.seen = None;
        }
        self.started = true;
        if self.pad == 0 {
            self.restart();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rodio::buffer::SamplesBuffer;

    fn render32(f: &Filter, x: &[f32]) -> Vec<f32> {
        f.render(&x.iter().map(|&v| f64::from(v)).collect::<Vec<_>>()).iter().map(|&y| y as f32).collect()
    }

    #[test]
    fn output_rate_picks_what_the_device_and_the_filter_both_take() {
        let dac = [44_100, 48_000, 88_200, 96_000, 176_400, 192_000, 352_800, 384_000];
        assert_eq!(output_rate(44_100, OutRate::Twice, &dac), Some(88_200));
        assert_eq!(output_rate(48_000, OutRate::Twice, &dac), Some(96_000));
        assert_eq!(output_rate(44_100, OutRate::Highest, &dac), Some(352_800));
        assert_eq!(output_rate(96_000, OutRate::Highest, &dac), Some(384_000));
        assert_eq!(output_rate(44_100, OutRate::Fixed(96_000), &dac), Some(96_000));
        // Never down: a 192k song asked for 96k plays at its own rate.
        assert_eq!(output_rate(192_000, OutRate::Fixed(96_000), &dac), Some(192_000));
        // A device that stops at 96k: x2 of 96k is not there, so 96k as is.
        let small = [44_100, 48_000, 88_200, 96_000];
        assert_eq!(output_rate(96_000, OutRate::Twice, &small), Some(96_000));
        assert_eq!(output_rate(44_100, OutRate::Highest, &small), Some(88_200));
        // Neither the asked rate nor the song's: the Windows mixer.
        assert_eq!(output_rate(22_050, OutRate::Fixed(384_000), &small), None);
        // Device rates not known: what the filter reaches.
        assert_eq!(output_rate(44_100, OutRate::Twice, &[]), Some(88_200));
        assert_eq!(OutRate::from_setting(0), None);
        assert_eq!(OutRate::from_setting(1), Some(OutRate::Twice));
        assert_eq!(OutRate::from_setting(2), Some(OutRate::Highest));
        assert_eq!(OutRate::from_setting(96_000), Some(OutRate::Fixed(96_000)));
    }

    #[test]
    fn playback_is_the_offline_render_interleaved() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let n = 3000;
        let l: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.05).sin() * 0.5).collect();
        let r: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.011).cos() * 0.25).collect();
        let inter: Vec<f32> = (0..n).flat_map(|i| [l[i], r[i]]).collect();
        let up = Upsampled::new(SamplesBuffer::new(2, 44_100, inter), f.clone());
        assert_eq!(up.sample_rate(), 88_200);
        let got: Vec<f32> = up.collect();
        let (wl, wr) = (render32(&f, &l), render32(&f, &r));
        assert_eq!(got.len(), 2 * wl.len());
        for m in 0..wl.len() {
            assert_eq!(got[2 * m].to_bits(), wl[m].to_bits(), "left {m}");
            assert_eq!(got[2 * m + 1].to_bits(), wr[m].to_bits(), "right {m}");
        }
    }

    /// Whatever the decoder lands on, from the cut on it is the render of
    /// what plays from there; rational ratios too.
    #[test]
    fn after_a_seek_the_outputs_are_the_render_from_the_cut() {
        for to in [88_200, 48_000] {
            let f = Arc::new(Filter::new(Rates::new(44_100, to).unwrap(), Keep::Originals).unwrap());
            let x: Vec<f32> = (0..20_000).map(|i| ((i as f32) * 0.031).sin() * 0.5).collect();
            for at in [0.0, 10_000.0 / 44_100.0, 10_002.0 / 44_100.0, 0.3337] {
                let pos = Duration::from_secs_f64(at);
                let mut src = SamplesBuffer::new(1, 44_100, x.clone());
                src.try_seek(pos).unwrap();
                let rest: Vec<f32> = src.collect();
                let mut up = Upsampled::new(SamplesBuffer::new(1, 44_100, x.clone()), f.clone());
                let _: Vec<f32> = up.by_ref().take(777).collect();
                let before = (up.streams.as_ptr(), up.streams[0].buf.as_ptr(), up.scratch.as_ptr(), up.out[0].capacity());
                up.try_seek(pos).unwrap();
                let got: Vec<f32> = up.by_ref().collect();
                let after = (up.streams.as_ptr(), up.streams[0].buf.as_ptr(), up.scratch.as_ptr(), up.out[0].capacity());
                assert_eq!(before, after, "{to} at {at} allocated after seek");
                assert!(got.iter().map(|v| v.to_bits()).eq(render32(&f, &rest).iter().map(|v| v.to_bits())),
                        "{to} at {at} differs from a fresh filter");
            }
        }
    }

    #[test]
    fn a_seek_mid_frame_finishes_the_frame_first() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let x: Vec<f32> = (0..8000).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut up = Upsampled::new(SamplesBuffer::new(2, 44_100, x), f);
        let _: Vec<f32> = up.by_ref().take(101).collect(); // left of frame 50 taken
        up.try_seek(Duration::from_millis(20)).unwrap();
        assert_eq!(up.next(), Some(0.0), "the right channel of the cut frame");
        assert_eq!(up.channels(), 2);
        let rest: Vec<f32> = up.collect();
        assert_eq!(rest.len() % 2, 0, "whole frames after it");
    }

    #[test]
    fn many_channels_are_fine() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let up = Upsampled::new(SamplesBuffer::new(40, 44_100, vec![0.25f32; 40 * 300]), f);
        assert_eq!(up.count(), 40 * 600);
    }

    /// Two tracks played gaplessly are the render of the two joined.
    #[test]
    fn a_gapless_join_is_the_render_of_both_as_one() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let a = vec![0.5f32; 3001];
        let b = vec![0.5f32; 2000];
        let link: Arc<Link> = {
            let up = Upsampled::new(SamplesBuffer::new(1, 44_100, a.clone()), f.clone());
            up.outgoing.clone()
        };
        let mut ua = Upsampled::new(SamplesBuffer::new(1, 44_100, a.clone()), f.clone());
        ua.outgoing = link.clone();
        let mut ub = Upsampled::new(SamplesBuffer::new(1, 44_100, b.clone()), f.clone());
        {
            let _carry = link.carry.lock().unwrap();
            link.announce((Arc::as_ptr(&f) as usize, 1));
        }
        ub.incoming = Some(link);
        let mut got: Vec<f32> = ua.collect();
        got.extend(ub);
        let joined: Vec<f32> = a.iter().chain(&b).copied().collect();
        assert_eq!(got, render32(&f, &joined));
        // The join holds the level: no dip where one track meets the next.
        assert!(got[2 * 3001 - 40..2 * 3001 + 40].iter().all(|&y| (y - 0.5).abs() < 1e-4));
    }

    #[test]
    fn without_a_successor_a_track_ends_in_silence() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let x = vec![0.5f32; 3000];
        let got: Vec<f32> = Upsampled::new(SamplesBuffer::new(1, 44_100, x.clone()), f.clone()).collect();
        assert_eq!(got, render32(&f, &x));
    }

    #[test]
    fn the_mixer_is_told_each_blocks_length() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let mut up = Upsampled::new(SamplesBuffer::new(2, 44_100, vec![0.1f32; 2 * 5000]), f);
        let mut total = 0;
        assert_eq!(up.current_frame_len(), Some(2));
        loop {
            let n = up.current_frame_len().unwrap();
            if n == 0 {
                assert!(up.next().is_none());
                break;
            }
            for _ in 0..n {
                assert!(up.next().is_some());
            }
            total += n;
        }
        assert_eq!(total, 2 * 10_000);
    }

    type Boxed = Box<dyn Source<Item = f32> + Send>;

    /// The mixer's own converter over a queue of these, as a sink plays them.
    fn through_queue(sources: Vec<Boxed>, ch: u16, rate: u32) -> Vec<f32> {
        let (tx, rx) = rodio::queue::queue(false);
        for s in sources {
            tx.append(s);
        }
        drain(rodio::source::UniformSourceIterator::<_, f32>::new(rx, ch, rate))
    }

    /// Collected without its size hint (rodio's channel converter can
    /// wrap below zero there, which `collect` would take as a capacity).
    fn drain(it: impl Iterator<Item = f32>) -> Vec<f32> {
        let mut v = Vec::new();
        for x in it {
            v.push(x);
        }
        v
    }

    fn alone(s: Boxed, ch: u16, rate: u32) -> Vec<f32> {
        drain(rodio::source::UniformSourceIterator::<_, f32>::new(s, ch, rate))
    }

    /// Codex r2: a track in one format after a track in another (filtered
    /// then not, not then filtered, other channels) is read by the mixer in
    /// its own format from its first sample: the whole is each converted on
    /// its own, one after the other.
    #[test]
    fn the_mixer_reads_each_queued_track_in_its_own_format() {
        let f1 = Arc::new(Filter::new(Rates::new(44_100, 48_000).unwrap(), Keep::Stopband).unwrap());
        let tone = |ch: u16, n: usize, k: f32| -> Vec<f32> { (0..n * ch as usize).map(|i| ((i as f32) * k).sin() * 0.4).collect() };
        let warm = |ch: u16, n: usize, k: f32| -> Boxed { Box::new(Upsampled::new(SamplesBuffer::new(ch, 44_100, tone(ch, n, k)), f1.clone())) };
        let cold = |ch: u16, n: usize, k: f32| -> Boxed { Box::new(SamplesBuffer::new(ch, 44_100, tone(ch, n, k))) };
        type Make<'a> = &'a dyn Fn(u16, usize, f32) -> Boxed;
        let cases: [(&str, Make, u16, Make, u16); 4] = [
            ("warm then cold", &warm, 1, &cold, 1),
            ("cold then warm", &cold, 1, &warm, 1),
            ("mono then stereo", &warm, 1, &warm, 2),
            ("stereo then mono, cold", &cold, 2, &cold, 1),
        ];
        for (name, a, ca, b, cb) in cases {
            let got: Vec<f32> = through_queue(vec![a(ca, 1470, 0.03), b(cb, 1470, 0.05)], 2, 48_000);
            let mut want = alone(a(ca, 1470, 0.03), 2, 48_000);
            want.extend(alone(b(cb, 1470, 0.05), 2, 48_000));
            assert_eq!(got.len(), want.len(), "{name}");
            assert!(got == want, "{name}: {} samples differ", got.iter().zip(&want).filter(|(x, y)| x != y).count());
        }
    }

    /// Codex, Gemini r3: a sound that gives nothing, queued between two
    /// others in whatever format, is passed over: the mixer neither ends
    /// the stream nor reads the next sound in another sound's format.
    #[test]
    fn a_sound_that_gives_nothing_is_passed_over() {
        let tone = |ch: u16, n: usize| -> Vec<f32> { (0..n * ch as usize).map(|i| ((i as f32) * 0.03).sin() * 0.4).collect() };
        let s = |ch: u16, rate: u32, n: usize| -> Boxed { Box::new(SamplesBuffer::new(ch, rate, tone(ch, n))) };
        // Codex r3: the first sound 511, 512, 513 frames long too (where the
        // mixer's frames end against it).
        let cases = [(1, 48_000, 2, 44_100), (2, 48_000, 1, 96_000), (1, 44_100, 2, 44_100), (2, 96_000, 2, 48_000)];
        for ((mc, mr, bc, br), na) in cases.into_iter().flat_map(|c| [511, 512, 513, 1470].map(|n| (c, n))) {
            let got = through_queue(vec![s(2, 44_100, na), s(mc, mr, 0), s(mc, mr, 0), s(bc, br, 1470)], 2, 48_000);
            // The empty sounds are a change of format: each side is
            // converted on its own.
            let mut want = alone(s(2, 44_100, na), 2, 48_000);
            want.extend(alone(s(bc, br, 1470), 2, 48_000));
            assert_eq!(got.len(), want.len(), "{mc}/{mr} then {bc}/{br}");
            assert!(got == want, "{mc}/{mr} then {bc}/{br}");
        }
    }

    /// Spans of samples, each in its own format, told one span at a time;
    /// counts its reads.
    struct Spans(Vec<(u16, u32, Vec<f32>)>, usize, Arc<std::sync::atomic::AtomicUsize>);
    impl Iterator for Spans {
        type Item = f32;
        fn next(&mut self) -> Option<f32> {
            self.2.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            while self.0.first().is_some_and(|s| self.1 == s.2.len()) {
                self.0.remove(0);
                self.1 = 0;
            }
            let v = *self.0.first()?.2.get(self.1)?;
            self.1 += 1;
            Some(v)
        }
    }
    impl Source for Spans {
        fn current_frame_len(&self) -> Option<usize> {
            Some(self.0.first().map_or(0, |s| s.2.len() - self.1))
        }
        fn channels(&self) -> u16 {
            self.0.iter().find(|s| self.1 < s.2.len() || s.2.is_empty()).map_or(1, |s| s.0)
        }
        fn sample_rate(&self) -> u32 {
            self.0.iter().find(|s| self.1 < s.2.len() || s.2.is_empty()).map_or(44_100, |s| s.1)
        }
        fn total_duration(&self) -> Option<Duration> {
            None
        }
    }
    fn spans(v: Vec<(u16, u32, Vec<f32>)>) -> (Boxed, Arc<std::sync::atomic::AtomicUsize>) {
        let n = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        (Box::new(Spans(v, 0, n.clone())), n)
    }

    /// Codex r4: the next sound is not read before the mixer has given out
    /// every output of the one before (its controls, stop and skip, are
    /// first looked at only then).
    #[test]
    fn the_next_sound_is_read_only_once_the_one_before_is_out() {
        // A's length known, and kept to itself (Codex r5: the known length
        // alone let the read-ahead of 542ff12 pass).
        for hidden in [false, true] {
            let a = || -> Box<dyn Source<Item = f32> + Send> {
                let s = SamplesBuffer::new(1, 24_000, (0..100).map(|i| i as f32 / 100.0).collect::<Vec<f32>>());
                if hidden { Box::new(Hidden(s)) } else { Box::new(s) }
            };
            let want = alone(a(), 2, 48_000).len();
            let (b, reads) = spans(vec![(2, 48_000, vec![0.25; 200])]);
            let (tx, rx) = rodio::queue::queue::<f32>(false);
            tx.append(a());
            tx.append(b);
            let mut mix = rodio::source::UniformSourceIterator::<_, f32>::new(rx, 2, 48_000);
            for _ in 0..want {
                assert!(mix.next().is_some(), "hidden {hidden}");
            }
            assert_eq!(reads.load(std::sync::atomic::Ordering::Relaxed), 0, "hidden {hidden}");
            assert_eq!(mix.next(), Some(0.25), "hidden {hidden}");
        }
    }

    /// A sound that keeps its length to itself: the queue falls back to
    /// frames of 512 samples, so the mixer meets the boundary while the
    /// sound still has outputs to give.
    struct Hidden(SamplesBuffer<f32>);
    impl Iterator for Hidden {
        type Item = f32;
        fn next(&mut self) -> Option<f32> {
            self.0.next()
        }
    }
    impl Source for Hidden {
        fn current_frame_len(&self) -> Option<usize> {
            None
        }
        fn channels(&self) -> u16 {
            self.0.channels()
        }
        fn sample_rate(&self) -> u32 {
            self.0.sample_rate()
        }
        fn total_duration(&self) -> Option<Duration> {
            None
        }
    }

    /// Codex r5: with A's length unknown, the real Sink and mixer: B is not
    /// read while A still plays, and a stop or skip given then reaches B
    /// (stop: neither B nor C plays; skip: B is skipped, C plays whole).
    /// The read-ahead of 542ff12 fails it (B played, C skipped).
    #[test]
    fn stop_and_skip_while_the_last_of_a_plays_reach_the_next_sound() {
        for skip in [false, true] {
            let (sink, out) = rodio::Sink::new_idle();
            let (ctl, mut mix) = rodio::dynamic_mixer::mixer::<f32>(2, 48_000);
            ctl.add(out);
            sink.append(Hidden(SamplesBuffer::new(1, 24_000, vec![-0.5f32; 100])));
            let (b, reads) = spans(vec![(2, 48_000, vec![0.25; 200])]);
            sink.append(b);
            sink.append(SamplesBuffer::new(2, 48_000, vec![0.75f32; 200]));
            for _ in 0..397 {
                assert!(mix.next().is_some_and(|v| v < 0.0), "A still playing");
            }
            assert_eq!(reads.load(std::sync::atomic::Ordering::Relaxed), 0, "B read ahead");
            if skip {
                sink.skip_one();
            } else {
                sink.stop();
            }
            let rest: Vec<f32> = (0..4000).filter_map(|_| mix.next()).collect();
            let n = |v: f32| rest.iter().filter(|&&x| x == v).count();
            assert_eq!((n(0.25), n(0.75)), if skip { (0, 200) } else { (0, 0) }, "skip {skip}");
        }
    }

    /// The upsampler's work against real time, optimised as the app is
    /// (`cargo test --release`; skipped in the unoptimised test build): the
    /// whole, and the worst single mixer pull of 512 frames against that
    /// pull's own duration.
    #[test]
    #[cfg_attr(debug_assertions, ignore)]
    fn upsampling_keeps_well_ahead_of_real_time() {
        for to in [48_000u32, 96_000, 192_000] {
            let Some(r) = Rates::new(44_100, to).filter(|r| r.fits(Keep::Stopband)) else { continue };
            let f = Arc::new(Filter::new(r, Keep::Stopband).unwrap());
            let x: Vec<f32> = (0..2 * 44_100 * 3).map(|i| ((i as f32) * 0.01).sin() * 0.5).collect();
            let mut u = Upsampled::new(SamplesBuffer::new(2, 44_100, x), f);
            let (start, mut pulls, mut n) = (Instant::now(), Vec::new(), 0usize);
            loop {
                let t = Instant::now();
                let k = u.by_ref().take(2 * BLOCK).count();
                pulls.push(t.elapsed());
                n += k;
                if k < 2 * BLOCK {
                    break;
                }
            }
            let whole = start.elapsed().as_secs_f64() / (n as f64 / 2.0 / f64::from(to));
            pulls.sort();
            let pull = BLOCK as f64 / f64::from(to);
            let p99 = pulls[pulls.len() * 99 / 100].as_secs_f64() / pull;
            let worst = pulls.last().unwrap().as_secs_f64() / pull;
            println!("44.1k -> {to}: whole {:.1}% of real time; a pull: p99 {:.1}%, worst {:.1}%", whole * 100.0, p99 * 100.0, worst * 100.0);
            assert!(whole < 1.0);
        }
    }

    /// Codex r4: a sound that changes format between its spans is read in
    /// each span's own format.
    #[test]
    fn a_sound_changing_format_is_read_span_by_span() {
        let (s, _) = spans(vec![(1, 32_000, vec![1.0]), (2, 48_000, vec![0.25, -0.25, 0.5, -0.5])]);
        assert_eq!(through_queue(vec![s], 2, 48_000), [1.0, 1.0, 0.25, -0.25, 0.5, -0.5]);
    }

    /// Gemini r3: read directly (no format ever asked for), the queue cuts
    /// nothing, as upstream rodio.
    #[test]
    fn a_queue_read_directly_is_never_cut() {
        let (tx, mut rx) = rodio::queue::queue::<f32>(true);
        tx.append(SamplesBuffer::new(2, 48_000, vec![0.5f32; 4]));
        assert!((0..4).all(|_| rx.next() == Some(0.5)));
        assert!((0..10_000).all(|_| rx.next() == Some(0.0)));
    }

    /// The first track into a sink idling on silence: read in its own
    /// format from its first sample on.
    #[test]
    fn a_first_track_after_silence_is_read_in_its_own_format() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 48_000).unwrap(), Keep::Stopband).unwrap());
        let x: Vec<f32> = (0..2 * 2000).map(|i| ((i as f32) * 0.02).sin() * 0.4).collect();
        let make = || -> Boxed { Box::new(Upsampled::new(SamplesBuffer::new(2, 44_100, x.clone()), f.clone())) };
        let (tx, rx) = rodio::queue::queue::<f32>(true);
        let mut mix = rodio::source::UniformSourceIterator::<_, f32>::new(rx, 2, 48_000);
        let lead = drain(mix.by_ref().take(700));
        assert!(lead.iter().all(|&v| v == 0.0));
        // Gemini r3: a stereo sound that gives nothing, first.
        tx.append(SamplesBuffer::new(2, 44_100, Vec::<f32>::new()));
        tx.append(make());
        let want = alone(make(), 2, 48_000);
        let got = drain(mix.take(4000 + want.len()));
        let at = (0..4000).find(|&k| got[k..k + want.len()] == want[..]).expect("the track, intact");
        assert!(got[..at].iter().all(|&v| v == 0.0));
    }

    /// Codex r2: the successor queued late, after this track's input has
    /// run out (but before its last own output is played), still joins.
    #[test]
    fn a_successor_queued_late_still_joins() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let (a, b) = (vec![0.5f32; 300], vec![0.5f32; 500]);
        let mut ua = Upsampled::new(SamplesBuffer::new(1, 44_100, a.clone()), f.clone());
        let mut got = vec![ua.next().unwrap()]; // its whole input is read by now
        let mut ub = Upsampled::new(SamplesBuffer::new(1, 44_100, b.clone()), f.clone());
        ua.outgoing.announce((Arc::as_ptr(&f) as usize, 1));
        ub.incoming = Some(ua.outgoing.clone());
        got.extend(ua);
        got.extend(ub);
        let joined: Vec<f32> = a.iter().chain(&b).copied().collect();
        assert_eq!(got, render32(&f, &joined));
    }

    /// Gemini r2: a track cut short (skipped near its end, or seeked and
    /// then skipped) hands nothing on: the next starts as from silence.
    #[test]
    fn a_track_cut_short_hands_nothing_on() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        for seek in [false, true] {
            let a = vec![0.5f32; 3001];
            let b = vec![0.0f32; 2000];
            let mut ua = Upsampled::new(SamplesBuffer::new(1, 44_100, a), f.clone());
            let mut ub = Upsampled::new(SamplesBuffer::new(1, 44_100, b.clone()), f.clone());
            ua.outgoing.announce((Arc::as_ptr(&f) as usize, 1));
            ub.incoming = Some(ua.outgoing.clone());
            while !ua.ended {
                ua.next();
            }
            assert!(ua.ended && Upsampled::buffered(&ua) > 0, "its input read, outputs still to play");
            if seek {
                ua.try_seek(Duration::ZERO).unwrap();
            }
            drop(ua);
            assert_eq!(ub.collect::<Vec<f32>>(), render32(&f, &b), "seek {seek}");
        }
    }

    /// A source whose rate changes part-way, at 2,000 samples in; a seek
    /// lands at the start, or past the change.
    /// Gemini, Codex r3: a second seek while the first still pads its
    /// frame pads only what is left of it (six channels stay in step).
    #[test]
    fn a_seek_inside_the_padding_keeps_the_channels_in_step() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 48_000).unwrap(), Keep::Stopband).unwrap());
        let mut u = Upsampled::new(SamplesBuffer::new(6, 44_100, vec![0.25f32; 6 * 3000]), f);
        let mut n = (0..3).filter(|_| u.next().is_some()).count();
        u.try_seek(Duration::from_millis(10)).unwrap();
        n += usize::from(u.next().is_some());
        u.try_seek(Duration::from_millis(20)).unwrap();
        while u.next().is_some() {
            n += 1;
        }
        assert_eq!(n % 6, 0);
    }

    struct RateSwitch {
        pos: usize,
    }
    impl Iterator for RateSwitch {
        type Item = f32;
        fn next(&mut self) -> Option<f32> {
            (self.pos < 4000).then(|| {
                self.pos += 1;
                0.25
            })
        }
    }
    impl Source for RateSwitch {
        fn current_frame_len(&self) -> Option<usize> {
            None
        }
        fn channels(&self) -> u16 {
            2
        }
        fn sample_rate(&self) -> u32 {
            if self.pos >= 2000 { 48_000 } else { 44_100 }
        }
        fn total_duration(&self) -> Option<Duration> {
            None
        }
        fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
            self.pos = if pos.is_zero() { 0 } else { 2000 };
            Ok(())
        }
    }

    /// Gemini r2: a seek onto another rate, the channels the same, is told
    /// at once; and a seek out of the passed-through part mid-frame
    /// finishes that frame, in its format, first.
    #[test]
    fn a_seek_onto_another_rate_passes_it_through_at_once() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 88_200).unwrap(), Keep::Stopband).unwrap());
        let mut up = Upsampled::new(RateSwitch { pos: 0 }, f.clone());
        let _: Vec<f32> = up.by_ref().take(100).collect();
        up.try_seek(Duration::from_secs(1)).unwrap();
        assert_eq!((up.sample_rate(), up.channels()), (48_000, 2));
        assert_eq!(up.next(), Some(0.25), "the source's own samples");
        // One sample into a 48 kHz frame: back to the start.
        up.try_seek(Duration::ZERO).unwrap();
        assert_eq!((up.sample_rate(), up.channels(), up.current_frame_len()), (48_000, 2, Some(1)));
        assert_eq!(up.next(), Some(0.0), "the rest of the cut frame");
        assert_eq!(up.sample_rate(), 88_200);
    }

    /// |DFT| at `hz` over `y` (a whole number of seconds at `rate`, so a
    /// tone at a whole Hz sits on its bin exactly), relative to amplitude 1.
    fn level(y: &[f64], rate: u32, hz: f64) -> f64 {
        let w = std::f64::consts::TAU * hz / f64::from(rate);
        let (re, im) = y.iter().enumerate().fold((0.0, 0.0), |(a, b), (i, &v)| (a + v * (w * i as f64).cos(), b - v * (w * i as f64).sin()));
        2.0 * re.hypot(im) / y.len() as f64
    }

    /// The dominance argument (SPEC §9.3), in band-limited accuracy: the
    /// certificate bounds this filter's passband and stopband for every
    /// input; one input is enough to show what it replaces is worse there.
    /// rodio's mixer converts rates by linear interpolation (`Sample::lerp`,
    /// vendor/rodio-0.20.1). A tone inside each mode's proven passband
    /// (19,999 Hz; 18,000 Hz for apodizing, whose passband ends lower), at
    /// 44.1 kHz, to 88.2 and to 48 kHz, through the very playback path:
    /// the mixer drops the tone by dBs and leaves its image some 10 dB
    /// down; the certified filter keeps the tone within its proven bound
    /// and the image below 140 dB (f32 output rounding sits near 150).
    #[test]
    fn the_certified_filter_beats_the_mixers_linear_interpolation() {
        for keep in [Keep::Stopband, Keep::Originals, Keep::Apodizing] {
            let hz = if keep == Keep::Apodizing { 18_000.0 } else { 19_999.0 };
            for to in [88_200u32, 48_000] {
                let image = if to == 88_200 { 44_100.0 - hz } else { 48_000.0 - (44_100.0 - hz) };
                let f = Arc::new(Filter::new(Rates::new(44_100, to).unwrap(), keep).unwrap());
                let x: Vec<f32> = (0..3 * 44_100).map(|i| (std::f64::consts::TAU * hz * i as f64 / 44_100.0).sin() as f32 * 0.5).collect();
                let ours: Vec<f64> = Upsampled::new(SamplesBuffer::new(1, 44_100, x.clone()), f.clone()).map(f64::from).collect();
                let mixer: Vec<f64> = rodio::source::UniformSourceIterator::<_, f32>::new(SamplesBuffer::new(1, 44_100, x), 1, to).map(f64::from).collect();
                let mid = |y: &[f64]| y[to as usize..2 * to as usize].to_vec(); // 1 s, clear of both ends
                let (o, m) = (mid(&ours), mid(&mixer));
                let db = |v: f64| 20.0 * (v / 0.5).log10();
                let (o_tone, o_img, m_tone, m_img) = (db(level(&o, to, hz)), db(level(&o, to, image)), db(level(&m, to, hz)), db(level(&m, to, image)));
                eprintln!("{keep:?} {hz} Hz, 44.1k -> {to}: certified tone {o_tone:+.6} dB image {o_img:.1} dB | mixer tone {m_tone:+.2} dB image {m_img:.1} dB");
                // The proven bound, plus f32 rounding of the input tone and the output.
                let pass_db = 20.0 * (1.0 + f.cert.pass).log10() + 1e-5;
                assert!(o_tone.abs() <= pass_db, "{o_tone}");
                assert!(o_img <= -140.0, "{o_img}");
                assert!(m_tone < -2.5 && m_img > -20.0, "mixer {m_tone} {m_img}");
            }
        }
    }

    #[test]
    fn no_output_exceeds_the_overshoot_bound() {
        let f = Arc::new(Filter::new(Rates::new(44_100, 48_000).unwrap(), Keep::Stopband).unwrap());
        // A full-scale square wave: the worst kind for overshoot.
        let x: Vec<f32> = (0..20_000).map(|i| if (i / 7) % 2 == 0 { 0.99 } else { -0.99 }).collect();
        let top = Upsampled::new(SamplesBuffer::new(1, 44_100, x), f.clone()).fold(0f32, |a, y| a.max(y.abs()));
        println!("square peak {top}, bound {}", f.overshoot() * 0.99);
        assert!(top > 1.0, "a square wave does go over between its samples");
        assert!(f64::from(top) <= f.overshoot() * 0.99 * (1.0 + 1e-6));
    }

    /// A stand-in linear-phase filter for `r` (a short Kaiser sinc, not
    /// certified): the tests below are about which filter is picked, not
    /// about its quality, and nothing slow runs in a debug build.
    fn stand_in_linear(r: Rates) -> Filter {
        let n = 4 * r.l as usize + 1;
        let taps = super::super::design::kaiser_sinc(&r, Keep::Stopband, n, 8.0);
        let cert = super::super::certify::Certificate { n, l: r.l, fft: 0, d3: 0.0, e: [0.0; 3], pass: 0.0, stop: 0.0, ok: false };
        Filter::from_taps(r, Keep::Stopband, taps, cert, (n as u64 - 1) / 2, Phase::Linear)
    }

    /// Minimum phase asked for where it is not proven: the track is upsampled
    /// through the linear-phase filter, and no minimum-phase build is ever
    /// started, failed or kept. Both pairs are unproven here.
    #[test]
    fn unproven_minimum_phase_plays_the_linear_filter_and_never_builds() {
        let cache = std::env::temp_dir().join(format!("moosik-minphase-fallback-{}", std::process::id()));
        // The stand-ins leave the store with the test, panicking or not.
        struct Clean(Vec<Key>);
        impl Drop for Clean {
            fn drop(&mut self) {
                let mut s = store().lock().unwrap_or_else(|p| p.into_inner());
                for k in &self.0 {
                    s.ready.remove(k);
                }
            }
        }
        let mut clean = Clean(Vec::new());
        for (from, to) in [(88_200u32, 384_000u32), (44_100, 96_000)] {
            let r = Rates::new(from, to).unwrap();
            assert!(r.fits(Keep::Stopband) && !r.min_phase_proven(), "{from} -> {to} must be an unproven pair");
            let (lin, min) = ((r, Keep::Stopband, Phase::Linear), (r, Keep::Stopband, Phase::Minimum));
            clean.0.push(lin);
            // Ready before `wrap` asks: `filter_for` returns it at once and
            // never spawns the background build.
            let f = Arc::new(stand_in_linear(r));
            {
                let mut s = store().lock().unwrap();
                assert!(!s.ready.contains_key(&min) && !s.failed.contains_key(&min));
                s.ready.insert(lin, f.clone());
            }
            let x: Vec<f32> = (0..2 * 1000).map(|i| ((i as f32) * 0.013).sin() * 0.5).collect();
            let mut out: Option<Box<dyn Source<Item = f32> + Send>> = None;
            let link = wrap(SamplesBuffer::new(2, from, x.clone()), Some(to), Keep::Stopband, Phase::Minimum, &cache, None, |s| out = Some(s));
            assert!(link.is_some(), "{from} -> {to}: upsampled, so it has a link");
            let out = out.unwrap();
            assert_eq!((out.sample_rate(), out.channels()), (to, 2), "{from} -> {to}");
            // Bit for bit the render through the linear entry: that one, no other.
            let got: Vec<f32> = out.collect();
            let (l, rr): (Vec<f32>, Vec<f32>) = (x.iter().step_by(2).copied().collect(), x.iter().skip(1).step_by(2).copied().collect());
            let (wl, wr) = (render32(&f, &l), render32(&f, &rr));
            assert_eq!(got.len(), 2 * wl.len(), "{from} -> {to}");
            for m in 0..wl.len() {
                assert_eq!((got[2 * m].to_bits(), got[2 * m + 1].to_bits()), (wl[m].to_bits(), wr[m].to_bits()), "{from} -> {to} at {m}");
            }
            // The minimum-phase key was never touched: nothing being built,
            // nothing kept, no failure noted.
            let s = store().lock().unwrap();
            assert_ne!(s.building, Some(min), "{from} -> {to}");
            assert!(!s.ready.contains_key(&min) && !s.failed.contains_key(&min), "{from} -> {to}");
            assert!(Arc::ptr_eq(&s.ready[&lin], &f), "{from} -> {to}: the linear entry is the one inserted");
        }
        // No build ran, so no certificate line was ever written.
        // Apodizing where its filter does not fit plays the same Stopband filter.
        let r = Rates::new(44_100, 96_000).unwrap();
        assert!(!r.fits(Keep::Apodizing));
        let mut out: Option<Box<dyn Source<Item = f32> + Send>> = None;
        let x: Vec<f32> = (0..2 * 500).map(|i| ((i as f32) * 0.021).cos() * 0.5).collect();
        assert!(wrap(SamplesBuffer::new(2, 44_100, x.clone()), Some(96_000), Keep::Apodizing, Phase::Linear, &cache, None, |s| out = Some(s)).is_some());
        let f = store().lock().unwrap().ready[&(r, Keep::Stopband, Phase::Linear)].clone();
        let l: Vec<f32> = x.iter().step_by(2).copied().collect();
        let got: Vec<f32> = out.unwrap().step_by(2).collect();
        assert_eq!(got, render32(&f, &l), "Apodizing at 44.1 -> 96 kHz plays Stopband");
        assert!(!store().lock().unwrap().ready.contains_key(&(r, Keep::Apodizing, Phase::Linear)));
        assert!(!cache.exists());
    }

    /// What is asked for and not proven gives way to the nearest proven
    /// choice, never to the mixer's linear interpolation.
    #[test]
    fn a_choice_not_proven_gives_way_to_the_nearest_proven_one() {
        let r = |f, t| Rates::new(f, t).unwrap();
        assert_eq!(offered(&r(44_100, 88_200), Keep::Stopband, Phase::Minimum), (Keep::Stopband, Phase::Minimum));
        assert_eq!(offered(&r(44_100, 48_000), Keep::Stopband, Phase::Minimum), (Keep::Stopband, Phase::Linear));
        assert_eq!(offered(&r(44_100, 88_200), Keep::Apodizing, Phase::Linear), (Keep::Apodizing, Phase::Linear));
        assert!(!r(44_100, 96_000).fits(Keep::Apodizing));
        assert_eq!(offered(&r(44_100, 96_000), Keep::Apodizing, Phase::Linear), (Keep::Stopband, Phase::Linear));
        assert_eq!(offered(&r(44_100, 88_200), Keep::Originals, Phase::Minimum), (Keep::Originals, Phase::Linear));
    }

}
