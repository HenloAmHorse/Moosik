//! The library follows the music folders: a watcher that says when something
//! under them changed, the timing of the rescans that follow, and finding a
//! moved song again. The folders are only ever read, never written.
//!
//! The watcher is `FindFirstChangeNotificationW` on each folder (with its
//! subfolders), one thread blocked in `WaitForMultipleObjects`: no CPU while
//! nothing changes. It does not say *what* changed; the rescan finds out,
//! reading again only files whose size or modified time differ.

use crate::library::Song;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Events closer together than `quiet` make one rescan; a steady stream (a
/// big copy) still gets one every `max`.
#[derive(Clone, Debug)]
pub struct Debounce {
    quiet: Duration,
    max: Duration,
    first: Option<Instant>,
    last: Option<Instant>,
}

impl Default for Debounce {
    /// About 2 s of quiet; at most 10 s behind a steady stream.
    fn default() -> Self {
        Self::new(Duration::from_secs(2), Duration::from_secs(10))
    }
}

impl Debounce {
    pub fn new(quiet: Duration, max: Duration) -> Self {
        Self { quiet, max, first: None, last: None }
    }

    /// Something changed at `now`.
    pub fn poke(&mut self, now: Instant) {
        self.first.get_or_insert(now);
        self.last = Some(now);
    }

    pub fn pending(&self) -> bool {
        self.last.is_some()
    }

    /// How long until the rescan is due (zero if it is), or None if nothing
    /// is waiting.
    pub fn wait(&self, now: Instant) -> Option<Duration> {
        let (first, last) = (self.first?, self.last?);
        let due = (last + self.quiet).min(first + self.max);
        Some(due.saturating_duration_since(now))
    }

    /// True once, when the rescan is due and none is running. While one is
    /// running the change stays pending: it may have been missed by it.
    pub fn fire(&mut self, now: Instant, busy: bool) -> bool {
        if busy || self.wait(now).is_none_or(|w| !w.is_zero()) {
            return false;
        }
        (self.first, self.last) = (None, None);
        true
    }
}

/// Without a watcher: rescan when the window comes back into focus (at most
/// every `focus_gap`) and every `every` regardless.
#[derive(Clone, Debug)]
pub struct Periodic {
    pub focus_gap: Duration,
    pub every: Duration,
}

impl Periodic {
    pub const DEFAULT: Periodic = Periodic { focus_gap: Duration::from_secs(30), every: Duration::from_secs(600) };

    /// `last`: when the last scan (any) started. Never before the first
    /// scan of the session (which starts on its own).
    pub fn due(&self, now: Instant, last: Option<Instant>, focus_gained: bool) -> bool {
        let Some(last) = last else { return false };
        let since = now.saturating_duration_since(last);
        since >= self.every || (focus_gained && since >= self.focus_gap)
    }

    /// How long until the timed check is due.
    pub fn wait(&self, now: Instant, last: Option<Instant>) -> Duration {
        last.map_or(self.every, |l| (l + self.every).saturating_duration_since(now))
    }
}

/// What is known of a song that has gone: its size, length and tags.
#[derive(Clone, Debug)]
pub struct Print {
    pub size: u64,
    pub seconds: Option<f32>,
    pub title: String,
    pub artist: String,
    pub album: String,
}

impl Print {
    pub fn of(s: &Song) -> Self {
        Self { size: s.size, seconds: s.seconds, title: s.title.clone(), artist: s.artist.clone(), album: s.album.clone() }
    }
}

/// The one library song that is the lost one moved: same size, same length
/// (within half a second) and same title, artist and album, at another path
/// that exists. None if there is no such song, or more than one (a guess
/// between copies is not offered).
pub fn relocate<'a>(lost_path: &Path, lost: &Print, songs: impl IntoIterator<Item = &'a Song>) -> Option<&'a Path> {
    if lost.size == 0 {
        return None;
    }
    let same_len = |a: Option<f32>, b: Option<f32>| match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() <= 0.5,
        (None, None) => true,
        _ => false,
    };
    let mut hits = songs.into_iter().filter(|s| {
        s.size == lost.size
            && s.path != lost_path
            && same_len(s.seconds, lost.seconds)
            && s.title == lost.title
            && s.artist == lost.artist
            && s.album == lost.album
    });
    let one = hits.next()?;
    hits.next().is_none().then_some(one.path.as_path())
}

/// A running watch over some folders. Dropping it stops the thread.
pub struct Watcher {
    #[cfg(windows)]
    stop: usize,
    thread: Option<std::thread::JoinHandle<()>>,
    /// Every folder is watched (none failed to open, none was lost since).
    whole: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Watcher {
    /// Watch `folders` (and everything under them); `changed` is called on
    /// the watcher's thread each time something under one changes. None if
    /// no folder could be watched (or not on Windows).
    pub fn start(folders: &[PathBuf], changed: impl Fn() + Send + 'static) -> Option<Self> {
        #[cfg(windows)]
        {
            win::start(folders, changed)
        }
        #[cfg(not(windows))]
        {
            let _ = (folders, changed);
            None
        }
    }

    /// False if a folder could not be watched or stopped being watched (a
    /// drive unplugged, a folder deleted): the timed checks then step in.
    pub fn whole(&self) -> bool {
        self.whole.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl Drop for Watcher {
    fn drop(&mut self) {
        #[cfg(windows)]
        win::signal(self.stop);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        #[cfg(windows)]
        win::close(self.stop);
    }
}

#[cfg(windows)]
mod win {
    use super::Watcher;
    use std::os::windows::ffi::OsStrExt;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE, WAIT_OBJECT_0};
    use windows_sys::Win32::Storage::FileSystem::{
        FindCloseChangeNotification, FindFirstChangeNotificationW, FindNextChangeNotification, FILE_NOTIFY_CHANGE_DIR_NAME,
        FILE_NOTIFY_CHANGE_FILE_NAME, FILE_NOTIFY_CHANGE_LAST_WRITE, FILE_NOTIFY_CHANGE_SIZE,
    };
    use windows_sys::Win32::System::Threading::{CreateEventW, WaitForMultipleObjects, INFINITE};

    pub(super) fn signal(stop: usize) {
        // SAFETY: `stop` is the event made in `start`, open until `close`.
        unsafe { windows_sys::Win32::System::Threading::SetEvent(stop as HANDLE) };
    }

    pub(super) fn close(stop: usize) {
        // SAFETY: as above; the thread no longer waits on it.
        unsafe { CloseHandle(stop as HANDLE) };
    }

    /// `WaitForMultipleObjects` takes 64 handles; one is the stop event.
    const MOST: usize = 63;

    pub(super) fn start(folders: &[PathBuf], changed: impl Fn() + Send + 'static) -> Option<Watcher> {
        let filter = FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_DIR_NAME | FILE_NOTIFY_CHANGE_SIZE | FILE_NOTIFY_CHANGE_LAST_WRITE;
        let mut watches: Vec<usize> = Vec::new();
        let mut whole = folders.len() <= MOST;
        for f in folders.iter().take(MOST) {
            let wide: Vec<u16> = f.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            // SAFETY: a NUL-terminated wide path; only opens a change handle
            // (reading the folder; nothing in it is touched).
            let h = unsafe { FindFirstChangeNotificationW(wide.as_ptr(), 1, filter) };
            if h == INVALID_HANDLE_VALUE || h.is_null() {
                whole = false;
            } else {
                watches.push(h as usize);
            }
        }
        if watches.is_empty() {
            return None;
        }
        // SAFETY: an unnamed manual-reset event, initially unset.
        let stop = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        if stop.is_null() {
            for h in watches {
                // SAFETY: opened above, closed once.
                unsafe { FindCloseChangeNotification(h as HANDLE) };
            }
            return None;
        }
        let stop = stop as usize;
        let whole = Arc::new(AtomicBool::new(whole));
        let whole2 = whole.clone();
        let thread = std::thread::Builder::new().name("library-watch".into()).spawn(move || {
            crate::background_thread();
            let mut watches = watches;
            loop {
                let handles: Vec<HANDLE> = std::iter::once(stop as HANDLE).chain(watches.iter().map(|&h| h as HANDLE)).collect();
                // SAFETY: every handle is open for the whole wait.
                let r = unsafe { WaitForMultipleObjects(handles.len() as u32, handles.as_ptr(), 0, INFINITE) };
                let k = r.wrapping_sub(WAIT_OBJECT_0) as usize;
                if k == 0 || k >= handles.len() {
                    break; // stopped, or the wait failed
                }
                changed();
                let h = watches[k - 1];
                // SAFETY: a change handle from FindFirstChangeNotificationW.
                if unsafe { FindNextChangeNotification(h as HANDLE) } == 0 {
                    // The folder went away: stop watching it.
                    // SAFETY: opened in `start`, closed once.
                    unsafe { FindCloseChangeNotification(h as HANDLE) };
                    watches.remove(k - 1);
                    whole2.store(false, Ordering::Relaxed);
                    if watches.is_empty() {
                        return;
                    }
                }
            }
            if !watches.is_empty() {
                whole2.store(false, Ordering::Relaxed);
            }
            for h in watches {
                // SAFETY: still open; closed once.
                unsafe { FindCloseChangeNotification(h as HANDLE) };
            }
        });
        match thread {
            Ok(t) => Some(Watcher { stop, thread: Some(t), whole }),
            Err(_) => {
                // No thread: the event goes; the few watch handles moved
                // into the closure that never ran stay open (a rare leak).
                close(stop);
                None
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(p: &str, size: u64, secs: Option<f32>, title: &str) -> Song {
        Song {
            path: p.into(), size, mtime: 1, title: title.into(), artist: "A".into(), album: "B".into(),
            album_artist: None, year: None, genre: None, disc: None, track: None, seconds: secs, added: 0,
        }
    }

    #[test]
    fn debounce_coalesces_and_waits_for_quiet() {
        let t0 = Instant::now();
        let s = Duration::from_secs(1);
        let mut d = Debounce::new(2 * s, 10 * s);
        assert!(!d.pending());
        assert_eq!(d.wait(t0), None);
        assert!(!d.fire(t0, false));
        d.poke(t0);
        d.poke(t0 + s);
        assert_eq!(d.wait(t0 + s), Some(2 * s));
        assert!(!d.fire(t0 + 2 * s, false), "1 s after the last event is too soon");
        assert!(d.fire(t0 + 3 * s, false));
        assert!(!d.pending());
        assert!(!d.fire(t0 + 9 * s, false), "fires once");
    }

    #[test]
    fn debounce_caps_a_steady_stream() {
        let t0 = Instant::now();
        let s = Duration::from_secs(1);
        let mut d = Debounce::new(2 * s, 10 * s);
        let mut fired = None;
        for k in 0..30 {
            let now = t0 + k * s;
            d.poke(now);
            if d.fire(now, false) {
                fired = Some(k);
                break;
            }
        }
        assert_eq!(fired, Some(10));
    }

    #[test]
    fn debounce_holds_while_a_scan_runs() {
        let t0 = Instant::now();
        let s = Duration::from_secs(1);
        let mut d = Debounce::new(2 * s, 10 * s);
        d.poke(t0);
        assert!(!d.fire(t0 + 5 * s, true));
        assert!(d.pending());
        assert!(d.fire(t0 + 6 * s, false));
    }

    #[test]
    fn periodic_focus_and_timer() {
        let t0 = Instant::now();
        let p = Periodic::DEFAULT;
        let s = Duration::from_secs(1);
        assert!(!p.due(t0, Some(t0), true));
        assert!(!p.due(t0 + 29 * s, Some(t0), true));
        assert!(p.due(t0 + 30 * s, Some(t0), true));
        assert!(!p.due(t0 + 599 * s, Some(t0), false));
        assert!(p.due(t0 + 600 * s, Some(t0), false));
        assert_eq!(p.wait(t0 + 100 * s, Some(t0)), 500 * s);
        assert!(!p.due(t0, None, true));
        assert!(!p.due(t0, None, false));
    }

    #[test]
    fn relocate_finds_the_one_move() {
        let lost = song("C:/m/old/a.flac", 1000, Some(200.0), "Song");
        let songs = vec![
            song("C:/m/new/a.flac", 1000, Some(200.2), "Song"),
            song("C:/m/new/b.flac", 1000, Some(200.0), "Other"),
            song("C:/m/new/c.flac", 999, Some(200.0), "Song"),
            song("C:/m/new/d.flac", 1000, Some(203.0), "Song"),
        ];
        let p = Print::of(&lost);
        assert_eq!(relocate(&lost.path, &p, &songs), Some(Path::new("C:/m/new/a.flac")));
    }

    #[test]
    fn relocate_refuses_to_guess() {
        let lost = song("C:/m/old/a.flac", 1000, Some(200.0), "Song");
        let p = Print::of(&lost);
        // Two copies: no offer.
        let two = vec![song("C:/m/x/a.flac", 1000, Some(200.0), "Song"), song("C:/m/y/a.flac", 1000, Some(200.0), "Song")];
        assert_eq!(relocate(&lost.path, &p, &two), None);
        // Itself is not a move.
        assert_eq!(relocate(&lost.path, &p, std::slice::from_ref(&lost)), None);
        // Nothing known of its size: no offer.
        let zero = Print { size: 0, ..p.clone() };
        assert_eq!(relocate(&lost.path, &zero, &two[..1]), None);
        // A length on one side only is not a match.
        let nolen = Print { seconds: None, ..p.clone() };
        assert_eq!(relocate(&lost.path, &nolen, &two[..1]), None);
        // Different album: no match.
        let mut other = two[0].clone();
        other.album = "C".into();
        assert_eq!(relocate(&lost.path, &p, &[other]), None);
    }
}
