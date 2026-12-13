//! Playing a result while it downloads (1.6.1). yt-dlp writes `<file>.part`
//! and renames it to `<file>` once it is all in; until then, `open(<file>)`
//! reads the part, and waits at the end of what has arrived for more.

use rodio::Source as _;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// The longest a reader waits before it looks again unwoken (a stop asked
/// from outside, or a part file that grows on its own, wakes no one).
const POLL: Duration = Duration::from_millis(20);

const RUNNING: u8 = 0;
const DONE: u8 = 1;
const FAILED: u8 = 2;

/// Left unread at the end of a download in progress: the last write may
/// not have landed whole.
const HOLD: u64 = 64 << 10;

/// The longest a reader waits for a download that has stopped growing.
const STALL: Duration = if cfg!(test) { Duration::from_millis(600) } else { Duration::from_secs(20) };

/// The longest `open_until` waits for a download to begin writing (YouTube
/// can take seconds to answer).
const BEGIN: Duration = Duration::from_secs(60);

/// A download in progress.
pub struct Growing {
    part: PathBuf,
    /// The whole file's size, as YouTube gives it.
    total: u64,
    state: AtomicU8,
    /// The writer says which bytes are in (Moosik's own fetch, which can
    /// fetch ahead of the start: `map`); otherwise (yt-dlp's) the file
    /// grows from the start, read to its length less `HOLD`.
    exact: bool,
    /// The byte ranges in, sorted, apart.
    map: Mutex<Vec<(u64, u64)>>,
    /// Wakes readers waiting (on `map`) when bytes come in or it ends.
    cv: Condvar,
    got: AtomicU64,
    /// Where a reader waits, past what is in (u64::MAX: nowhere).
    want: AtomicU64,
}

impl Growing {
    fn map(&self) -> std::sync::MutexGuard<'_, Vec<(u64, u64)>> {
        self.map.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Bytes `a..b` are in the part, whole.
    pub fn wrote(&self, a: u64, b: u64) {
        if a >= b {
            return;
        }
        let mut m = self.map();
        if let Some(l) = m.last_mut()
            && l.1 == a
        {
            // Straight on from the last range: the merge below would give
            // the same, as every other range ends before it begins.
            l.1 = b;
        } else {
            m.push((a, b));
            m.sort_unstable();
            let mut out: Vec<(u64, u64)> = Vec::with_capacity(m.len());
            for &(x, y) in m.iter() {
                match out.last_mut() {
                    Some(l) if x <= l.1 => l.1 = l.1.max(y),
                    _ => out.push((x, y)),
                }
            }
            *m = out;
        }
        self.got.store(m.iter().map(|r| r.1 - r.0).sum(), Ordering::Release);
        self.cv.notify_all();
    }

    /// Waits on `map` up to `POLL`, or less once woken, unless `skip` (asked
    /// under the lock, so no wake between it and the wait is lost). No I/O
    /// under the lock.
    fn wait(&self, skip: impl FnOnce() -> bool) {
        let m = self.map();
        if self.state.load(Ordering::Relaxed) == RUNNING && !skip() {
            drop(self.cv.wait_timeout(m, POLL).unwrap_or_else(|p| p.into_inner()));
        }
    }

    /// Bytes in so far.
    pub fn got(&self) -> u64 {
        self.got.load(Ordering::Acquire)
    }

    /// Where a reader waits for bytes not yet in.
    pub fn wanted(&self) -> Option<u64> {
        let w = self.want.load(Ordering::Acquire);
        (w != u64::MAX && !self.has(w)).then_some(w)
    }

    pub fn has(&self, at: u64) -> bool {
        self.map().iter().any(|r| r.0 <= at && at < r.1)
    }

    /// The first bytes missing from `at` on (else from the start): where
    /// they begin, and where the next ones in begin (or the end).
    pub fn gap_from(&self, at: u64) -> Option<(u64, u64)> {
        let m = self.map();
        let gap = |from: u64| -> Option<(u64, u64)> {
            let mut a = from;
            for r in m.iter() {
                if r.1 <= a {
                    continue;
                }
                if r.0 > a {
                    return Some((a, r.0));
                }
                a = r.1;
            }
            (a < self.total).then_some((a, self.total))
        };
        gap(at.min(self.total)).or_else(|| gap(0))
    }

    /// How much can be read at `pos` now.
    fn room(&self, pos: u64) -> u64 {
        self.map().iter().find(|r| r.0 <= pos && pos < r.1).map_or(0, |r| r.1 - pos)
    }
}

/// Downloads in progress, by the file each will become.
static STREAMS: Mutex<Vec<(PathBuf, Arc<Growing>)>> = Mutex::new(Vec::new());

fn streams() -> std::sync::MutexGuard<'static, Vec<(PathBuf, Arc<Growing>)>> {
    STREAMS.lock().unwrap_or_else(|p| p.into_inner())
}

/// `file` is arriving in `part`, `total` bytes in all.
pub fn begin(file: &Path, part: PathBuf, total: u64) {
    start(file, part, total, false);
}

/// `begin`, for a writer that says which bytes are in (`Growing::wrote`)
/// and fetches first where a reader waits (`Growing::wanted`).
pub fn begin_exact(file: &Path, part: PathBuf, total: u64) -> Arc<Growing> {
    start(file, part, total, true)
}

fn start(file: &Path, part: PathBuf, total: u64, exact: bool) -> Arc<Growing> {
    let g = Arc::new(Growing { part, total, state: AtomicU8::new(RUNNING), exact, map: Mutex::new(Vec::new()),
                               cv: Condvar::new(), got: AtomicU64::new(0), want: AtomicU64::new(u64::MAX) });
    let mut s = streams();
    s.retain(|(f, _)| f != file);
    s.push((file.to_path_buf(), g.clone()));
    g
}

/// `other` reads as `file` does while it arrives (a picture fetched for a
/// song kept elsewhere, moved beside it once it is in).
pub fn alias(file: &Path, other: &Path) {
    let mut s = streams();
    if let Some(g) = s.iter().find(|(f, _)| f == file).map(|(_, g)| g.clone()) {
        s.retain(|(f, _)| f != other);
        s.push((other.to_path_buf(), g));
    }
}

/// The download of `file` is over: readers already open read on to the
/// end, or (`ok` false) stop.
pub fn end(file: &Path, ok: bool) {
    let mut s = streams();
    let Some(g) = s.iter().find(|(f, _)| f == file).map(|(_, g)| g.clone()) else { return };
    g.state.store(if ok { DONE } else { FAILED }, Ordering::Relaxed);
    s.retain(|(_, h)| !Arc::ptr_eq(h, &g));
    drop(s);
    // Under `map`, so a reader between its state check and its wait hears it.
    let _m = g.map();
    g.cv.notify_all();
}

/// `file` is still arriving.
pub fn downloading(file: &Path) -> bool {
    streams().iter().any(|(f, _)| f == file)
}

/// A file to decode: the file, or while it downloads its part, read no
/// further than what has arrived (waiting there for more).
pub struct Source {
    file: File,
    growing: Option<Arc<Growing>>,
    pos: u64,
    len: Option<u64>,
    /// Asked while waiting: true gives up.
    give_up: Option<Box<dyn Fn() -> bool + Send + Sync>>,
    /// A background reader (the spectrum preview): it waits for what arrives
    /// and never asks the download to fetch its place first.
    quiet: bool,
}

/// Open `path` to read, or the part it is arriving in.
pub fn open(path: &Path) -> io::Result<Source> {
    let g = streams().iter().find(|(f, _)| f == path).map(|(_, g)| g.clone());
    if let Some(g) = g
        && let Ok(file) = File::open(&g.part)
    {
        return Ok(Source { file, len: Some(g.total), growing: Some(g), pos: 0, give_up: None, quiet: false });
    }
    let file = File::open(path)?;
    Ok(Source { len: file.metadata().ok().map(|m| m.len()), file, growing: None, pos: 0, give_up: None, quiet: false })
}

/// `open`, but a download that has not begun writing is waited for; any
/// wait (here and in reads) gives up once `stop` says so.
pub fn open_until(path: &Path, stop: impl Fn() -> bool + Send + Sync + 'static) -> io::Result<Source> {
    let since = Instant::now();
    // While downloading and the part is not there yet.
    while let Some(g) = growing(path) {
        let got = g.got();
        if g.part.is_file() {
            break;
        }
        if stop() || since.elapsed() > BEGIN {
            return Err(io::Error::new(io::ErrorKind::TimedOut, "the download has not begun"));
        }
        // An exact writer's first bytes (or the end) wake it at once.
        g.wait(|| g.got() != got);
    }
    let mut s = open(path)?;
    s.give_up = Some(Box::new(stop));
    Ok(s)
}

pub type Decoder = rodio::Decoder<std::io::BufReader<Source>>;

/// Shared playback uses the same decoder for files and downloads. Only a
/// reader attached to an active download needs a separate thread.
pub enum Playback {
    File(Decoder),
    Download(Buffered),
}

#[derive(Default)]
pub struct PlaybackProgress {
    frames: AtomicU64,
    silent: AtomicU64,
}

impl PlaybackProgress {
    pub fn frames(&self) -> u64 {
        self.frames.load(Ordering::Relaxed)
    }

    pub fn silent_frames(&self) -> u64 {
        self.silent.load(Ordering::Relaxed)
    }
}

pub struct Buffered {
    progress: Arc<PlaybackProgress>,
    cancel: Arc<std::sync::atomic::AtomicBool>,
    done: Arc<std::sync::atomic::AtomicBool>,
    channels: u16,
    rate: u32,
    duration: Option<Duration>,
    channel: u16,
    silent: bool,
    // Keep the worker's ring owner until this consumer has been dropped.
    read: rtrb::Consumer<i16>,
}

impl Playback {
    pub fn new(decoder: Decoder, cancel: Option<Arc<std::sync::atomic::AtomicBool>>) -> io::Result<Self> {
        match cancel {
            Some(cancel) => Buffered::start(decoder, cancel).map(Self::Download),
            None => Ok(Self::File(decoder)),
        }
    }

    /// Open a shared source. If playback is restarting inside a download,
    /// position the decoder before handing it to the worker and the mixer.
    pub fn open(path: &Path, at: Duration) -> Result<Self, String> {
        let mut file = open(path).map_err(|e| format!("Open failed: {e}"))?;
        let cancel = file.is_growing().then(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        if let Some(stop) = &cancel {
            file.stop_when(stop.clone());
        }
        let mut decoder = Decoder::new(std::io::BufReader::new(file)).map_err(|e| format!("Decode failed: {e}"))?;
        if cancel.is_some() && at > Duration::ZERO {
            decoder.try_seek(at).map_err(|e| format!("this file will not seek: {e}"))?;
        }
        Self::new(decoder, cancel).map_err(|e| format!("Decode worker failed: {e}"))
    }

    pub fn progress(&self) -> Option<Arc<PlaybackProgress>> {
        match self {
            Self::Download(source) => Some(source.progress.clone()),
            Self::File(_) => None,
        }
    }
}

impl Buffered {
    fn start(
        mut decoder: impl rodio::Source<Item = i16> + Send + 'static,
        cancel: Arc<std::sync::atomic::AtomicBool>,
    ) -> io::Result<Self> {
        let channels = decoder.channels().max(1);
        let rate = decoder.sample_rate();
        let duration = decoder.total_duration();
        let ch = usize::from(channels);
        // At most 250 ms of decoded audio, capped at 64K samples.
        let frames = ((rate / 4) as usize).clamp(1, (65_536 / ch).max(1));
        let (mut write, read) = rtrb::RingBuffer::new(frames * ch);
        let progress = Arc::new(PlaybackProgress::default());
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let worker_cancel = cancel.clone();
        let worker_done = done.clone();
        let worker_progress = progress.clone();
        std::thread::Builder::new().name("youtube-decode-ahead".into()).spawn(move || {
            let finished = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut frame = vec![0; ch];
                'decode: while !worker_cancel.load(Ordering::Relaxed) {
                    if write.slots() < ch {
                        std::thread::sleep(Duration::from_millis(2));
                        continue;
                    }
                    for sample in &mut frame {
                        match decoder.next() {
                            Some(value) => *sample = value,
                            None => break 'decode,
                        }
                    }
                    // A single release publishes the entire frame.
                    write.write_chunk_uninit(ch).expect("a single writer owns the reserved slots")
                        .fill_from_iter(frame.iter().copied());
                }
                drop(decoder);
            }));
            if finished.is_err() {
                crate::mlog!("YouTube decode ahead: decoder worker panicked");
            }
            worker_done.store(true, Ordering::Release);
            while !write.is_abandoned() {
                std::thread::sleep(POLL);
            }
            drop(worker_progress);
        })?;
        Ok(Self { progress, cancel, done, channels, rate, duration, channel: 0, silent: false, read })
    }
}

impl Iterator for Buffered {
    type Item = i16;

    fn next(&mut self) -> Option<i16> {
        if self.channel == 0 {
            self.silent = self.read.is_empty();
            if self.silent && self.done.load(Ordering::Acquire) {
                // Recheck after acquiring EOF: the final frame may have
                // arrived between the first empty check and observing EOF.
                if self.read.is_empty() {
                    return None;
                }
                self.silent = false;
            }
        }
        let value = if self.silent { 0 } else { self.read.pop().expect("a whole frame was published") };
        self.channel += 1;
        if self.channel == self.channels {
            self.channel = 0;
            let counter = if self.silent { &self.progress.silent } else { &self.progress.frames };
            counter.fetch_add(1, Ordering::Relaxed);
        }
        Some(value)
    }
}

impl Drop for Buffered {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}

impl Iterator for Playback {
    type Item = i16;

    fn next(&mut self) -> Option<i16> {
        match self {
            Self::File(source) => source.next(),
            Self::Download(source) => source.next(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::File(source) => source.size_hint(),
            Self::Download(_) => (0, None),
        }
    }
}

impl rodio::Source for Playback {
    fn current_frame_len(&self) -> Option<usize> {
        match self {
            Self::File(source) => source.current_frame_len(),
            Self::Download(_) => None,
        }
    }

    fn channels(&self) -> u16 {
        match self {
            Self::File(source) => source.channels(),
            Self::Download(source) => source.channels,
        }
    }

    fn sample_rate(&self) -> u32 {
        match self {
            Self::File(source) => source.sample_rate(),
            Self::Download(source) => source.rate,
        }
    }

    fn total_duration(&self) -> Option<Duration> {
        match self {
            Self::File(source) => source.total_duration(),
            Self::Download(source) => source.duration,
        }
    }

    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        match self {
            Self::File(source) => source.try_seek(pos),
            Self::Download(_) => Err(rodio::source::SeekError::NotSupported { underlying_source: "download buffer" }),
        }
    }
}

/// The download of `path`, while it arrives (the list's lock let go).
fn growing(path: &Path) -> Option<Arc<Growing>> {
    streams().iter().find(|(f, _)| f == path).map(|(_, g)| g.clone())
}

impl Source {
    pub fn is_growing(&self) -> bool {
        self.growing.is_some()
    }

    pub fn stop_when(&mut self, cancel: Arc<std::sync::atomic::AtomicBool>) {
        self.give_up = Some(Box::new(move || cancel.load(Ordering::Relaxed)));
    }

    /// See [`Source::quiet`].
    pub fn quiet(mut self) -> Self {
        self.quiet = true;
        self
    }

    /// How much can be read from here, once there is something.
    fn ready(&mut self) -> io::Result<u64> {
        let mut seen = (0, Instant::now());
        loop {
            let Some(g) = &self.growing else { return Ok(u64::MAX) };
            match g.state.load(Ordering::Relaxed) {
                DONE => {
                    self.growing = None;
                    continue;
                }
                FAILED => return Err(io::Error::other("the download stopped")),
                _ => {}
            }
            let (room, have) = if g.exact {
                (g.room(self.pos), g.got())
            } else {
                let have = self.file.metadata()?.len().saturating_sub(HOLD);
                (have.saturating_sub(self.pos), have)
            };
            if room > 0 {
                return Ok(room);
            }
            if g.exact && !self.quiet {
                g.want.store(self.pos, Ordering::Release);
            }
            if have != seen.0 {
                seen = (have, Instant::now());
            } else if seen.1.elapsed() > STALL {
                return Err(io::Error::new(io::ErrorKind::TimedOut, "the download stalled"));
            }
            if self.give_up.as_ref().is_some_and(|stop| stop()) {
                return Err(io::Error::other("no longer wanted"));
            }
            // Bytes said to be in since `have`: look again at once.
            g.wait(|| g.exact && g.got() != have);
        }
    }
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let room = self.ready()?;
        let n = (buf.len() as u64).min(room) as usize;
        let n = self.file.read(&mut buf[..n])?;
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for Source {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        // The end is the whole file's, before it is all in too.
        let to = match (to, &self.growing) {
            (SeekFrom::End(d), Some(g)) => SeekFrom::Start(g.total.checked_add_signed(d).ok_or(io::ErrorKind::InvalidInput)?),
            (to, _) => to,
        };
        self.pos = self.file.seek(to)?;
        Ok(self.pos)
    }
}

impl symphonia::core::io::MediaSource for Source {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("moosik-stream-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// Writes `data` into `part` a slice at a time, then renames it to
    /// `file` and ends the download, as yt-dlp does.
    fn arrive(file: PathBuf, part: PathBuf, data: Vec<u8>) -> std::thread::JoinHandle<()> {
        std::thread::spawn(move || {
            let mut f = std::fs::OpenOptions::new().append(true).open(&part).unwrap();
            for c in data.chunks(50_000) {
                std::thread::sleep(Duration::from_millis(15));
                f.write_all(c).unwrap();
            }
            drop(f);
            std::fs::rename(&part, &file).unwrap();
            end(&file, true);
        })
    }

    #[test]
    fn a_file_still_arriving_reads_whole_and_in_order() {
        let d = dir("whole");
        let (file, part) = (d.join("a.webm"), d.join("a.webm.part"));
        let data: Vec<u8> = (0..1_000_000u32).map(|i| (i * 7 % 251) as u8).collect();
        std::fs::write(&part, &data[..10]).unwrap();
        begin(&file, part.clone(), data.len() as u64);
        assert!(downloading(&file));
        let mut s = open(&file).unwrap();
        assert_eq!(symphonia::core::io::MediaSource::byte_len(&s), Some(1_000_000));
        let writer = arrive(file.clone(), part, data[10..].to_vec());
        let mut got = Vec::new();
        s.read_to_end(&mut got).unwrap();
        writer.join().unwrap();
        assert!(got == data, "read {} bytes", got.len());
        assert!(!downloading(&file));
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn the_end_is_the_whole_file_and_seeking_ahead_waits_for_it() {
        let d = dir("seek");
        let (file, part) = (d.join("b.webm"), d.join("b.webm.part"));
        let data: Vec<u8> = (0..400_000u32).map(|i| (i % 256) as u8).collect();
        std::fs::write(&part, &data[..1000]).unwrap();
        begin(&file, part.clone(), data.len() as u64);
        let mut s = open(&file).unwrap();
        assert_eq!(s.seek(SeekFrom::End(-100)).unwrap(), 399_900);
        let writer = arrive(file.clone(), part, data[1000..].to_vec());
        let mut tail = Vec::new();
        s.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, &data[399_900..]);
        writer.join().unwrap();
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The decoders read YouTube's audio as it arrives: the first packet
    /// long before the end is in, and every packet in the end.
    /// MOOSIK_TEST_OPUS = a WebM/Opus file from YouTube.
    #[test]
    #[ignore]
    fn youtube_audio_decodes_while_it_arrives() {
        use symphonia::core::{formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint};
        let Ok(p) = std::env::var("MOOSIK_TEST_OPUS") else { return };
        let data = std::fs::read(&p).unwrap();
        let count = |src: Box<dyn symphonia::core::io::MediaSource>, first: &mut Option<Duration>| {
            let t = Instant::now();
            let mut hint = Hint::new();
            hint.with_extension("webm");
            let mut f = symphonia::default::get_probe()
                .format(&hint, MediaSourceStream::new(src, Default::default()), &FormatOptions::default(), &MetadataOptions::default())
                .unwrap()
                .format;
            let track = f.default_track().unwrap().clone();
            let mut dec = symphonia::default::get_codecs().make(&track.codec_params, &Default::default()).unwrap();
            let mut frames = 0;
            while let Ok(packet) = f.next_packet() {
                frames += dec.decode(&packet).unwrap().frames();
                first.get_or_insert(t.elapsed());
            }
            frames
        };
        let whole = count(Box::new(File::open(&p).unwrap()), &mut None);
        let d = dir("opus");
        let (file, part) = (d.join("a.webm"), d.join("a.webm.part"));
        std::fs::write(&part, &data[..2000]).unwrap();
        begin(&file, part.clone(), data.len() as u64);
        // About 500 KB a second.
        let (f2, rest) = (file.clone(), data[2000..].to_vec());
        let writer = std::thread::spawn(move || {
            let mut w = std::fs::OpenOptions::new().append(true).open(&part).unwrap();
            for c in rest.chunks(25_000) {
                std::thread::sleep(Duration::from_millis(50));
                w.write_all(c).unwrap();
            }
            drop(w);
            std::fs::rename(&part, &f2).unwrap();
            end(&f2, true);
        });
        let t = Instant::now();
        let mut first = None;
        let arriving = count(Box::new(open(&file).unwrap()), &mut first);
        let all_in = t.elapsed();
        writer.join().unwrap();
        eprintln!("first packet after {first:?}, all {arriving} frames after {all_in:?} ({whole} from the whole file)");
        assert_eq!(arriving, whole);
        assert!(first.unwrap() < all_in / 4, "the first packet came before most of the file");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_download_not_yet_writing_is_waited_for_or_given_up_on() {
        let d = dir("late");
        let (file, part) = (d.join("v.video.webm"), d.join("v.video.webm.part"));
        begin(&file, part.clone(), 100_000);
        // Nothing to open yet; told to stop, the wait ends at once.
        assert_eq!(open_until(&file, || true).err().map(|e| e.kind()), Some(io::ErrorKind::TimedOut));
        let late = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            std::fs::write(&part, vec![9u8; 100_000]).unwrap();
        });
        let mut s = open_until(&file, || false).unwrap();
        late.join().unwrap();
        let mut buf = [0u8; 10];
        assert_eq!(s.read(&mut buf).unwrap(), 10);
        assert_eq!(buf, [9u8; 10]);
        // Given up on: a wait at the end stops.
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = stop.clone();
        let mut s = open_until(&file, move || s2.load(Ordering::Relaxed)).unwrap();
        let mut all = vec![0u8; 100_000];
        s.read(&mut all).unwrap();
        stop.store(true, Ordering::Relaxed);
        let t = Instant::now();
        assert!(s.read(&mut all).is_err());
        assert!(t.elapsed() < STALL);
        end(&file, false);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn an_exact_writer_is_read_to_its_last_byte() {
        let d = dir("exact");
        let (file, part) = (d.join("e.webm"), d.join("e.webm.part"));
        std::fs::write(&part, vec![5u8; 1000]).unwrap();
        let g = begin_exact(&file, part.clone(), 5000);
        g.wrote(0, 1000);
        let mut s = open(&file).unwrap();
        let mut buf = vec![0u8; 5000];
        // All that is said to be in, no HOLD.
        assert_eq!(s.read(&mut buf).unwrap(), 1000);
        std::fs::OpenOptions::new().append(true).open(&part).unwrap().write_all(&[6u8; 4000]).unwrap();
        // Written but not yet said: not read.
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            g.wrote(1000, 5000);
        });
        assert_eq!(s.read(&mut buf).unwrap(), 4000);
        t.join().unwrap();
        end(&file, false);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_reader_past_what_is_in_says_where_it_waits() {
        let d = dir("ahead");
        let (file, part) = (d.join("h.webm"), d.join("h.webm.part"));
        let f = std::fs::File::create(&part).unwrap();
        f.set_len(10_000).unwrap();
        drop(f);
        let g = begin_exact(&file, part.clone(), 10_000);
        g.wrote(0, 100);
        assert_eq!(g.gap_from(0), Some((100, 10_000)));
        let mut s = open(&file).unwrap();
        s.seek(SeekFrom::Start(8_000)).unwrap();
        let g2 = g.clone();
        let t = std::thread::spawn(move || {
            while g2.wanted() != Some(8_000) {
                std::thread::sleep(Duration::from_millis(5));
            }
            // The writer goes there first.
            assert_eq!(g2.gap_from(8_000), Some((8_000, 10_000)));
            let mut w = std::fs::OpenOptions::new().write(true).open(&part).unwrap();
            w.seek(SeekFrom::Start(8_000)).unwrap();
            w.write_all(&[7u8; 2000]).unwrap();
            g2.wrote(8_000, 10_000);
        });
        let mut buf = vec![0u8; 5000];
        assert_eq!(s.read(&mut buf).unwrap(), 2000);
        assert!(buf[..2000].iter().all(|&b| b == 7));
        t.join().unwrap();
        assert_eq!(g.wanted(), None, "nothing waited for once it is in");
        // The rest: what is missing after the end wraps to the start.
        assert_eq!(g.gap_from(9_999), Some((100, 8_000)));
        g.wrote(100, 8_000);
        assert_eq!(g.gap_from(0), None);
        assert_eq!(g.got(), 10_000);
        end(&file, false);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_failed_or_stalled_download_ends_the_read() {
        let d = dir("fail");
        let (file, part) = (d.join("c.webm"), d.join("c.webm.part"));
        std::fs::write(&part, vec![1u8; 200_000]).unwrap();
        begin(&file, part.clone(), 1_000_000);
        let mut s = open(&file).unwrap();
        let mut buf = vec![0u8; 1_000_000];
        // What has arrived, less the held-back end.
        assert_eq!(s.read(&mut buf).unwrap() as u64, 200_000 - HOLD);
        let t = Instant::now();
        assert_eq!(s.read(&mut buf).unwrap_err().kind(), io::ErrorKind::TimedOut);
        assert!(t.elapsed() >= STALL);
        let other = d.join("elsewhere.video.webm");
        alias(&file, &other);
        let mut s = open(&other).unwrap();
        s.read(&mut buf).unwrap();
        end(&file, false);
        assert!(s.read(&mut buf).is_err());
        // Over, for both names: the file itself, which is not there.
        assert!(!downloading(&other));
        assert!(open(&file).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn download_underrun_keeps_stereo_frames_and_resumes_at_the_missing_byte() {
        let d = dir("decode-ahead");
        let file = d.join("result.wav");
        let part = d.join("result.wav.part");
        let samples = (0..8192).flat_map(|n| [(n % 211 + 100) as i16, -(n % 197 + 200) as i16])
            .collect::<Vec<_>>();
        let bytes = (samples.len() * 2) as u32;
        let mut wave = Vec::new();
        wave.extend(b"RIFF");
        wave.extend((36 + bytes).to_le_bytes());
        wave.extend(b"WAVEfmt ");
        wave.extend(16u32.to_le_bytes());
        wave.extend(1u16.to_le_bytes()); // PCM
        wave.extend(2u16.to_le_bytes());
        wave.extend(48_000u32.to_le_bytes());
        wave.extend(192_000u32.to_le_bytes());
        wave.extend(4u16.to_le_bytes());
        wave.extend(16u16.to_le_bytes());
        wave.extend(b"data");
        wave.extend(bytes.to_le_bytes());
        for &sample in &samples {
            wave.extend(sample.to_le_bytes());
        }
        let whole = wave.len() as u64;
        let split = whole - 16_384;
        std::fs::write(&part, &wave).unwrap();
        let writer = begin_exact(&file, part, whole);
        writer.wrote(0, split);
        let mut playback = Playback::open(&file, Duration::ZERO).unwrap();
        let progress = playback.progress().unwrap();

        // The old decoder attempted this unavailable read directly on the
        // caller. Here the worker waits and we can keep pulling from playback.
        let mut got = Vec::new();
        let deadline = Instant::now() + Duration::from_secs(4);
        loop {
            let Playback::Download(buffered) = &playback else { panic!("expected the growing decoder"); };
            // The decoder reads packets. It may need part of the suffix
            // before it can publish all samples covered by the prefix bytes.
            if writer.wanted().is_some() && buffered.read.is_empty() {
                break;
            }
            let left = playback.next().unwrap_or_else(|| panic!("starvation became EOF after {} samples", got.len()));
            let right = playback.next().expect("the other half of the frame");
            if left != 0 || right != 0 {
                got.extend([left, right]);
            }
            assert!(Instant::now() < deadline, "worker never reached the withheld suffix, samples={}", got.len());
            if left == 0 && right == 0 { std::thread::sleep(Duration::from_millis(1)); }
        }
        let prefix = got.len() / 2;
        assert!(prefix > 0 && prefix < samples.len() / 2);
        assert_eq!(got, samples[..got.len()]);
        let before = progress.silent_frames();
        assert_eq!(playback.next(), Some(0));
        writer.wrote(split, whole);
        end(&file, true);
        assert_eq!(playback.next(), Some(0), "arrival between channels must finish the silent frame");
        assert_eq!(progress.silent_frames(), before + 1);
        assert_eq!(progress.frames(), prefix as u64);
        while let Some(left) = playback.next() {
            let right = playback.next().unwrap();
            if left != 0 || right != 0 {
                got.extend([left, right]);
            }
            assert!(Instant::now() < deadline, "worker did not reach EOF");
            std::thread::yield_now();
        }
        assert_eq!(got, samples);
        assert_eq!(progress.frames(), 8192);
        eprintln!("recovered all 8192 stereo frames; {prefix} available before release, {} silent frames", progress.silent_frames());
        drop(playback);
        std::fs::remove_dir_all(d).unwrap();
    }

}
