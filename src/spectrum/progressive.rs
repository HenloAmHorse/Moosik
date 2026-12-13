//! A YouTube song's spectrum while it is still downloading.
//!
//! High-accuracy GPU analyses time windows of the arriving audio, each with
//! enough real audio either side (the halo) that its kept rows are the whole
//! track's rows bit for bit, as long as every window plans its groups for the
//! whole track's length (`HpEngine::plan_frames`). The length comes from the
//! header, ±1 s; when a group's plan could differ inside that interval there is
//! no preview, and when the finished length falls outside it the preview is
//! withdrawn. Codex measured the design on real songs (78d8b91): 2.2e8 cells,
//! zero differences, the first 8.5 s on screen 3.8 s after Play.
//!
//! The preview keeps Mix, Left and Right in RAM, coarsened as the stored
//! analysis will be, and shows the Mix. When it has the whole song, the full
//! analysis takes its planes instead of running HP a second time
//! ([`Handoff`]); if it does not (stopped, failed, other settings, another
//! length), the full analysis runs as before. Only the audio a window still
//! needs is kept, never the whole song.

use super::{aslt, aslt::hp, cache};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Rows in the first window: about 8.5 s at 180 fps, so the first picture
/// covers the playhead with room to spare.
const FIRST_ROWS: usize = 1536;
/// Rows in each later window, at least (about 2 s): fewer engine start-ups.
const NEXT_ROWS: usize = 360;
/// Seconds of audio decoded ahead of what the windows still need, at most.
const AHEAD_S: usize = 60;

/// The Mix rows ready so far, coarse codes, frame-major; Left and Right
/// beside them; and, once the song is whole, its frame count.
#[derive(Default)]
pub struct Rows {
    pub bars: usize,
    pub rate: f64,
    pub codes: Vec<u16>,
    left: Vec<u16>,
    right: Vec<u16>,
    whole: Option<usize>,
    /// The full analysis took the planes (the Mix is a copy, still shown).
    pub handed: bool,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.codes.len().checked_div(self.bars).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn row(&self, i: usize) -> Option<&[u16]> {
        self.codes.get(i * self.bars..(i + 1) * self.bars)
    }
}

/// A running preview. Dropping it stops the worker.
pub struct Preview {
    pub rows: Arc<Mutex<Rows>>,
    stop: Arc<AtomicBool>,
    track: PathBuf,
    spec: Spec,
}

impl Preview {
    /// For the full analysis of `track`, if this is its preview.
    pub fn handoff(&self, track: &Path) -> Option<Handoff> {
        (self.track == track).then(|| Handoff { rows: Arc::clone(&self.rows), stop: Arc::clone(&self.stop), spec: self.spec.clone() })
    }
}

/// A preview of `codes` (`bars` a row, `rate` rows a second), no thread.
#[cfg(test)]
pub(crate) fn test_preview(bars: usize, rate: f64, codes: Vec<u16>) -> Preview {
    let spec = Spec { bars, min_freq: 20.0, max_freq: 20_000.0, cfg: aslt::AsltConfig::default(), fps: rate as f32, mix_shift: 0, lr_shift: 0 };
    let rows = Rows { bars, rate, codes, ..Rows::default() };
    Preview { rows: Arc::new(Mutex::new(rows)), stop: Arc::new(AtomicBool::new(true)), track: PathBuf::new(), spec }
}

/// The full analysis's claim on a preview's planes.
#[derive(Clone)]
pub struct Handoff {
    rows: Arc<Mutex<Rows>>,
    stop: Arc<AtomicBool>,
    spec: Spec,
}

impl Handoff {
    /// The whole song's Mix, Left and Right, if the preview has them for
    /// exactly these settings and `frames` frames. Waits while the preview
    /// is still running (it is ahead of this analysis, and both would take
    /// turns on the GPU anyway); `None` sends the analysis its own way.
    #[allow(clippy::too_many_arguments)]
    pub fn take(&self, frames: usize, bars: usize, min_freq: f32, max_freq: f32, cfg: &aslt::AsltConfig, fps: f32,
                abort: &AtomicBool) -> Option<[Vec<u16>; 3]> {
        let s = &self.spec;
        if (s.bars, s.min_freq, s.max_freq, s.fps) != (bars, min_freq, max_freq, fps) || s.cfg != *cfg {
            return None;
        }
        loop {
            let mut g = self.rows.lock().unwrap_or_else(|p| p.into_inner());
            if g.whole.is_some() || self.stop.load(Ordering::Relaxed) {
                if g.whole != Some(frames) || g.handed {
                    return None;
                }
                g.handed = true;
                return Some([g.codes.clone(), std::mem::take(&mut g.left), std::mem::take(&mut g.right)]);
            }
            drop(g);
            if abort.load(Ordering::Relaxed) {
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
    }
}

impl Drop for Preview {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// What the preview analyses with: the job's own settings.
#[derive(Clone)]
pub struct Spec {
    pub bars: usize,
    pub min_freq: f32,
    pub max_freq: f32,
    pub cfg: aslt::AsltConfig,
    pub fps: f32,
    pub mix_shift: u8,
    pub lr_shift: u8,
}

pub fn start(track: PathBuf, spec: Spec) -> Preview {
    let rows = Arc::new(Mutex::new(Rows { bars: spec.bars, ..Rows::default() }));
    let stop = Arc::new(AtomicBool::new(false));
    let (t, r, s, sp) = (track.clone(), Arc::clone(&rows), Arc::clone(&stop), spec.clone());
    let _ = std::thread::Builder::new().name("yt-preview".into()).spawn(move || {
        // Set when the thread ends, after `whole` (a waiting full analysis
        // reads the two together), and also if it panics, so a waiting
        // `Handoff::take` goes its own way instead of waiting for good.
        let _done = StopOnExit(Arc::clone(&s));
        let since = Instant::now();
        let name = t.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        match run(&t, &sp, &r, &s) {
            Ok(n) => {
                r.lock().unwrap_or_else(|p| p.into_inner()).whole = Some(n);
                crate::mlog!("[preview] {name}: {n} rows while downloading, {:.1}s", since.elapsed().as_secs_f64());
            }
            Err(why) => {
                let mut g = r.lock().unwrap_or_else(|p| p.into_inner());
                (g.codes, g.left, g.right) = Default::default();
                crate::mlog!("[preview] {name}: none ({why})");
            }
        }
    });
    Preview { rows, stop, track, spec }
}

/// Sets its flag when dropped, by a normal end or a panic.
struct StopOnExit(Arc<AtomicBool>);

impl Drop for StopOnExit {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn run(track: &Path, spec: &Spec, out: &Mutex<Rows>, stop: &Arc<AtomicBool>) -> Result<usize, String> {
    use rodio::Source as _;
    hp::driver_admission().map_err(|(reason, _)| reason)?;
    let quit = Arc::clone(stop);
    let src = crate::youtube::stream::open_until(track, move || quit.load(Ordering::Relaxed)).map_err(|e| e.to_string())?.quiet();
    let mut dec = rodio::Decoder::new(BufReader::new(src)).map_err(|e| e.to_string())?;
    let (sr, ch) = (dec.sample_rate(), dec.channels());
    if ch != 2 {
        return Err(format!("{ch} channels"));
    }
    let hop = aslt::hop_for_fps(sr, spec.fps);
    let secs = dec.total_duration().ok_or("no length in the header")?.as_secs_f64();
    // Windows stay far under HP's cap, so a track longer than it is fine.
    let frames = |s: f64| ((s * f64::from(sr) / hop as f64).floor() as usize).max(1);
    let (lo, hi) = (frames((secs - 1.0).max(0.0)), frames(secs + 1.0));
    let (halo, changed) = hp::plan_shape(sr, spec.bars, spec.min_freq, spec.max_freq, &spec.cfg, spec.fps, lo, hi)?;
    if changed != 0 {
        return Err(format!("{changed} groups plan differently within a second of the stated length"));
    }
    out.lock().unwrap_or_else(|p| p.into_inner()).rate = f64::from(sr) / hop as f64;

    // The decoder runs ahead on its own thread, so a window takes all the
    // audio that has arrived, never more than AHEAD_S past what the windows
    // still need. `base` is the track sample `l[0]` is.
    #[derive(Default)]
    struct Pcm { l: Vec<f32>, r: Vec<f32>, base: usize, eof: bool, broken: bool }
    let pcm = (Mutex::new(Pcm::default()), std::sync::Condvar::new());
    let ahead = AHEAD_S * sr as usize;
    fn lock(m: &Mutex<Pcm>) -> std::sync::MutexGuard<'_, Pcm> {
        m.lock().unwrap_or_else(|e| e.into_inner())
    }
    let ready = |end: usize, eof: bool| if eof { end / hop } else { (end / hop).saturating_sub(halo) };
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let (m, cv) = &pcm;
            let mut block = Vec::with_capacity(4096);
            // Converted before the lock is taken; kept for the next block.
            let (mut fl, mut fr): (Vec<f32>, Vec<f32>) = (Vec::with_capacity(4096), Vec::with_capacity(4096));
            loop {
                let (end, broken) = match (dec.next(), dec.next()) {
                    (Some(a), Some(b)) => { block.push((a, b)); (false, false) }
                    (None, _) => (true, false),
                    (Some(_), None) => (true, true),
                };
                if end || block.len() == block.capacity() || stop.load(Ordering::Relaxed) {
                    fl.clear();
                    fr.clear();
                    for (a, b) in block.drain(..) {
                        fl.push(f32::from(a) / 32_768.0);
                        fr.push(f32::from(b) / 32_768.0);
                    }
                    let mut g = lock(m);
                    g.l.extend_from_slice(&fl);
                    g.r.extend_from_slice(&fr);
                    (g.eof, g.broken) = (end, broken);
                    cv.notify_all();
                    while !end && g.l.len() > ahead && !stop.load(Ordering::Relaxed) {
                        g = cv.wait_timeout(g, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
                    }
                    if end || stop.load(Ordering::Relaxed) {
                        return;
                    }
                }
            }
        });
        let got = (|| {
            let (m, cv) = &pcm;
            let mut sealed = 0usize;
            loop {
                let need = if sealed == 0 { FIRST_ROWS } else { NEXT_ROWS };
                let mut g = lock(m);
                // Once the file is whole, a window waits for a full buffer:
                // each HP pass has a fixed cost (~1 s), so taking whatever the
                // decoder refilled since the last one doubles the passes.
                while !g.eof && (ready(g.base + g.l.len(), false) < sealed + need
                    || sealed > 0 && g.l.len() <= ahead && !crate::youtube::stream::downloading(track)) {
                    if stop.load(Ordering::Relaxed) {
                        return Err("stopped".to_string());
                    }
                    g = cv.wait_timeout(g, Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner()).0;
                }
                if g.broken {
                    return Err("a frame ended half way".into());
                }
                let (eof, base, end) = (g.eof, g.base, g.base + g.l.len());
                let avail = ready(end, eof);
                if avail <= sealed {
                    break;
                }
                let to = if sealed == 0 { avail.min(FIRST_ROWS) } else { avail };
                let from = sealed.saturating_sub(halo);
                let stop_at = if eof && to == avail { end } else { ((to + halo) * hop).min(end) };
                let (a, b) = (from * hop - base, stop_at - base);
                let (l, r) = (g.l[a..b].to_vec(), g.r[a..b].to_vec());
                drop(g);
                // The decoder also ends when the download fails or is given
                // up: only a download that finished is the end of the song.
                if eof && to == avail && !finished(track) {
                    return Err("the download did not finish".into());
                }
                let ([mix, left, right], _) = hp::analyze_planned_on_this_thread(
                    &l, &r, sr, spec.bars, spec.min_freq, spec.max_freq, &spec.cfg, spec.fps,
                    stop, &|_| {}, Some(hi),
                ).map_err(|e| format!("{e:?}"))?;
                let keep = (sealed - from) * spec.bars..(to - from) * spec.bars;
                let (Some(km), Some(kl), Some(kr)) = (mix.get(keep.clone()), left.get(keep.clone()), right.get(keep)) else {
                    return Err("a short window".into());
                };
                let mut o = out.lock().unwrap_or_else(|p| p.into_inner());
                o.codes.extend(km.iter().map(|&c| cache::coarse_code(c, spec.mix_shift)));
                o.left.extend(kl.iter().map(|&c| cache::coarse_code(c, spec.lr_shift)));
                o.right.extend(kr.iter().map(|&c| cache::coarse_code(c, spec.lr_shift)));
                drop(o);
                sealed = to;
                let keep = sealed.saturating_sub(halo) * hop;
                let mut g = lock(m);
                if keep > g.base {
                    let n = keep - g.base;
                    g.l.drain(..n);
                    g.r.drain(..n);
                    g.base = keep;
                }
                cv.notify_all();
                if eof && sealed == avail {
                    break;
                }
            }
            if !(lo..=hi).contains(&sealed) {
                return Err(format!("{sealed} frames, outside the planned {lo}..={hi}"));
            }
            Ok(sealed)
        })();
        // Whatever ended the windows ends the decoder too. (`start` sets it
        // again once `whole` is recorded; a waiting analysis checks both.)
        if got.is_err() {
            stop.store(true, Ordering::Relaxed);
        }
        got
    })
}

/// The download is over and the file is whole (the stream's end is reported
/// a moment after its last byte reaches a reader).
fn finished(track: &Path) -> bool {
    let since = Instant::now();
    while crate::youtube::stream::downloading(track) {
        if since.elapsed() > Duration::from_secs(5) {
            return false;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    track.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Seek, SeekFrom, Write};

    /// A real song (`MOOSIK_PREVIEW_SONG`, a copy of a YouTube cache
    /// `.webm`) arrives at `MOOSIK_PREVIEW_RATE` bytes/s (default 800 000)
    /// while the preview runs; its rows must be the whole-file analysis's,
    /// coarsened, every one.
    /// A handoff gives the planes once, only for the same settings and
    /// length, and nothing for a preview that stopped short.
    #[test]
    fn a_handoff_takes_only_a_whole_matching_preview() {
        let cfg = aslt::AsltConfig::default();
        let spec = Spec { bars: 2, min_freq: 20.0, max_freq: 24_000.0, cfg: cfg.clone(), fps: 180.0, mix_shift: 6, lr_shift: 7 };
        let none = AtomicBool::new(false);
        let make = |whole| {
            let rows = Rows { bars: 2, codes: vec![64, 128, 192, 256], left: vec![1, 2, 3, 4], right: vec![5, 6, 7, 8], whole, ..Rows::default() };
            Handoff { rows: Arc::new(Mutex::new(rows)), stop: Arc::new(AtomicBool::new(true)), spec: spec.clone() }
        };
        let h = make(Some(2));
        assert!(h.take(2, 3, 20.0, 24_000.0, &cfg, 180.0, &none).is_none(), "other bars");
        assert!(h.take(3, 2, 20.0, 24_000.0, &cfg, 180.0, &none).is_none(), "other length");
        let [m, l, r] = h.take(2, 2, 20.0, 24_000.0, &cfg, 180.0, &none).unwrap();
        assert_eq!((m, l, r), (vec![64, 128, 192, 256], vec![1, 2, 3, 4], vec![5, 6, 7, 8]));
        assert!(h.take(2, 2, 20.0, 24_000.0, &cfg, 180.0, &none).is_none(), "only once");
        assert_eq!(h.rows.lock().unwrap().len(), 2, "the Mix stays on screen");
        assert!(make(None).take(2, 2, 20.0, 24_000.0, &cfg, 180.0, &none).is_none(), "stopped short");
    }

    #[test]
    fn a_preview_thread_that_panics_does_not_hold_up_the_full_analysis() {
        let cfg = aslt::AsltConfig::default();
        let spec = Spec { bars: 2, min_freq: 20.0, max_freq: 24_000.0, cfg: cfg.clone(), fps: 180.0, mix_shift: 6, lr_shift: 7 };
        let h = Handoff { rows: Arc::new(Mutex::new(Rows { bars: 2, ..Rows::default() })), stop: Arc::new(AtomicBool::new(false)), spec };
        let (rows, s) = (Arc::clone(&h.rows), Arc::clone(&h.stop));
        let died = std::thread::spawn(move || {
            let _done = StopOnExit(s);
            let _g = rows.lock().unwrap();
            panic!("a preview that dies part way");
        })
        .join();
        assert!(died.is_err());
        // Without the guard this waits for good (nothing else sets `stop`).
        assert!(h.take(2, 2, 20.0, 24_000.0, &cfg, 180.0, &AtomicBool::new(false)).is_none());
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and MOOSIK_PREVIEW_SONG"]
    fn preview_rows_are_the_whole_analysis() {
        let song = PathBuf::from(std::env::var("MOOSIK_PREVIEW_SONG").unwrap());
        let rate: f64 = std::env::var("MOOSIK_PREVIEW_RATE").ok().and_then(|r| r.parse().ok()).unwrap_or(800_000.0);
        crate::spectrum::gpu_calib::set_workers(4);
        let mut cfg = hp::validated_cfg();
        cfg.n_wavelets = std::env::var("MOOSIK_PREVIEW_W").ok().and_then(|w| w.parse().ok()).unwrap_or(4);
        let spec = Spec { bars: 1024, min_freq: 20.0, max_freq: 24_000.0, cfg, fps: 180.0, mix_shift: 6, lr_shift: 7 };

        let dir = crate::spectrum::test_profile::root().join("preview");
        std::fs::create_dir_all(&dir).unwrap();
        let (file, part) = (dir.join("song.webm"), dir.join("song.webm.part"));
        let _ = (std::fs::remove_file(&file), std::fs::remove_file(&part));
        let bytes = std::fs::read(&song).unwrap();
        let size = bytes.len() as u64;
        let g = crate::youtube::stream::begin_exact(&file, part.clone(), size);
        let mut w = std::fs::File::create(&part).unwrap();
        w.set_len(size).unwrap();
        let start = Instant::now();
        let writer = {
            let (file, part) = (file.clone(), part.clone());
            std::thread::spawn(move || {
                let mut sent = 0u64;
                while let Some((a, end)) = g.gap_from(g.wanted().unwrap_or(0)) {
                    let b = (a + 65_536).min(end);
                    sent += b - a;
                    let at = start + Duration::from_secs_f64(sent as f64 / rate);
                    std::thread::sleep(at.saturating_duration_since(Instant::now()));
                    w.seek(SeekFrom::Start(a)).unwrap();
                    w.write_all(&bytes[a as usize..b as usize]).unwrap();
                    g.wrote(a, b);
                }
                drop(w);
                std::fs::rename(&part, &file).unwrap();
                crate::youtube::stream::end(&file, true);
                start.elapsed().as_secs_f64()
            })
        };
        let rows = Arc::new(Mutex::new(Rows { bars: spec.bars, ..Rows::default() }));
        let first = Arc::new(Mutex::new(None::<f64>));
        let watch = {
            let (first, rows) = (Arc::clone(&first), Arc::clone(&rows));
            std::thread::spawn(move || {
                while start.elapsed() < Duration::from_secs(120) {
                    if !rows.lock().unwrap().is_empty() {
                        *first.lock().unwrap() = Some(start.elapsed().as_secs_f64());
                        return;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
            })
        };
        let n = run(&file, &spec, &rows, &Arc::new(AtomicBool::new(false))).unwrap();
        let done = start.elapsed().as_secs_f64();
        let arrived = writer.join().unwrap();
        watch.join().unwrap();

        let t = Instant::now();
        let mut dec = rodio::Decoder::new(BufReader::new(std::fs::File::open(&file).unwrap())).unwrap();
        let (mut l, mut r) = (Vec::new(), Vec::new());
        while let (Some(a), Some(b)) = (dec.next(), dec.next()) {
            l.push(f32::from(a) / 32_768.0);
            r.push(f32::from(b) / 32_768.0);
        }
        let ([mix, left, right], frames) = hp::analyze_on_this_thread(&l, &r, 48_000, spec.bars, spec.min_freq, spec.max_freq,
            &spec.cfg, spec.fps, &AtomicBool::new(false), &|_| {}).unwrap();
        let whole = t.elapsed().as_secs_f64();
        rows.lock().unwrap().whole = Some(n);
        let handoff = Handoff { rows: Arc::clone(&rows), stop: Arc::new(AtomicBool::new(true)), spec: spec.clone() };
        let [_, hl, hr] = handoff.take(frames, spec.bars, spec.min_freq, spec.max_freq, &spec.cfg, spec.fps, &AtomicBool::new(false))
            .expect("a whole preview hands its planes over");
        assert!(handoff.take(frames, spec.bars, spec.min_freq, spec.max_freq, &spec.cfg, spec.fps, &AtomicBool::new(false)).is_none(),
                "only once");
        for (name, whole, got) in [("left", &left, &hl), ("right", &right, &hr)] {
            assert_eq!(whole.len(), got.len(), "{name}");
            let differ = whole.chunks(spec.bars).zip(got.chunks(spec.bars))
                .filter(|(w, g)| w.iter().map(|&c| cache::coarse_code(c, 7)).ne(g.iter().copied())).count();
            assert_eq!(differ, 0, "{name}: {differ} rows differ");
        }
        let rows = rows.lock().unwrap();
        println!("w={} audio in {arrived:.2}s; first rows {:.2}s; preview {n} rows done {done:.2}s; whole-file analysis {whole:.2}s ({frames} rows)",
                 spec.cfg.n_wavelets, first.lock().unwrap().unwrap_or(f64::NAN));
        assert_eq!(n, frames);
        let differ = mix.chunks(spec.bars).enumerate()
            .filter(|(i, row)| row.iter().map(|&c| cache::coarse_code(c, 6)).ne(rows.row(*i).unwrap().iter().copied()))
            .count();
        assert_eq!(differ, 0, "{differ} of {frames} rows differ");
        super::super::hp::test_dump_codes("preview", [&rows.codes, &hl, &hr]);
    }
}
