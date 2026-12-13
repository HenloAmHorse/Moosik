//! Library → Albums, Artists, Songs and smart lists (1.6.3), over the music
//! folders the user chose (Settings → Library). The scan runs on a thread;
//! this shows the library and turns choices into the queue.

use super::*;
use super::skeleton;
use crate::library::{self, Album, Library, Smart};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// What the Library's list area shows.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum View {
    Albums,
    Album(String, String),
    Artists,
    Artist(String),
    Genres,
    Genre(String),
    Songs,
    Smart(Smart),
    Wrapped,
}

#[derive(Default)]
pub(super) struct Lib {
    pub(super) view: Option<View>,
    lib: Option<Library>,
    albums: Vec<Album>,
    query: String,
    scan: Option<(Arc<library::Progress>, Arc<AtomicBool>, Chan<Result<Library, String>>)>,
    error: Option<String>,
    /// The session's first look at the folders has been started.
    started: bool,
    /// The smart list shown, worked out once on opening (not every frame).
    /// Shared, so drawing it each frame is not a copy of the list.
    smart: Option<(Smart, Arc<[usize]>)>,
    /// The Songs search's last query and its hits.
    found: Option<(String, Arc<[usize]>)>,
    /// Artists or Genres with their counts, and one genre's songs: worked
    /// out once per library, not every frame (2 ms at 20 000 songs).
    names: Option<(View, Vec<(String, usize)>)>,
    /// Each song's key and tempo from the chord and beat caches, read once
    /// in the background (1.6.3), and how far that reading has got.
    keys: Arc<std::sync::Mutex<std::collections::HashMap<PathBuf, (Option<(usize, bool)>, Option<f32>)>>>,
    keys_read: Option<(Arc<std::sync::atomic::AtomicUsize>, usize)>,
    /// Which reading `keys_read` is: one more for each new one, so a new
    /// job's count is never taken for the old one's.
    keys_gen: u64,
    /// Set to stop the running full reading (`read_keys`), so a rescan's new
    /// one does not run beside it over the same files.
    keys_stop: Arc<AtomicBool>,
    /// The song "Mixes with this song" was worked out for, and which reading
    /// it saw, how many songs' keys that had read, and when.
    mix_for: Option<PathBuf>,
    mix_built: Option<(u64, usize, std::time::Instant)>,
    genre: Option<(String, Arc<[usize]>)>,
    /// The watch on the music folders and the folders it was started for;
    /// the watcher's thread sets `changed` (1.6.4).
    watch: Option<crate::library_watch::Watcher>,
    watched: Option<Vec<PathBuf>>,
    changed: Arc<AtomicBool>,
    debounce: crate::library_watch::Debounce,
    /// When the last scan (any) started, and whether the window had focus
    /// last frame (for the timed checks when there is no whole watch).
    last_scan: Option<std::time::Instant>,
    was_focused: bool,
    /// Queue and saved-playlist files found missing, checked on a thread
    /// after each rescan and each change to the queue (never per row per
    /// frame); for each, the library file it seems to have moved to.
    missing: std::collections::HashSet<PathBuf>,
    moved: std::collections::HashMap<PathBuf, PathBuf>,
    /// Songs a rescan dropped this session, as they were: what finds them again.
    gone: std::collections::HashMap<PathBuf, crate::library_watch::Print>,
    presence: Option<Chan<std::collections::HashSet<PathBuf>>>,
    presence_due: bool,
    presence_sig: u64,
    /// The album wall's motion (1.6.4 r7).
    wall: WallFx,
    /// The album whose page header last drew, and in which pass: a page
    /// opened (or opened again) fades its header in (1.6.4).
    hero_seen: Option<(String, String, u64)>,
}

/// The album wall's motion: when the wall appeared (its tiles rise in one
/// after another, once), each tile's hover lift, the covers that arrived
/// after their tile was shown (they fade in), and which album is playing,
/// worked out once per track, not per frame.
#[derive(Default)]
pub(super) struct WallFx {
    /// The wall shown (its artist, its album count), the pass it was last
    /// drawn in, and when its intro started; None once the intro is over.
    key: Option<(Option<String>, usize)>,
    pass: u64,
    intro: Option<Instant>,
    lift: std::collections::HashMap<usize, Tween>,
    waiting: std::collections::HashSet<usize>,
    arrived: std::collections::HashMap<usize, Instant>,
    /// The playing file, the album count it was looked up in, and its album.
    playing: Option<(PathBuf, usize, Option<usize>)>,
}

/// The playing album's tile: an accent ring, and three little bars in a
/// dark pill at the cover's corner, dancing with `time` (still when None).
fn paint_playing_badge(p: &egui::Painter, cover: Rect, accent: Color32, energy: f32, time: Option<f32>, alpha: f32) {
    p.rect_stroke(cover.expand(1.0), 11, Stroke::new(2.0, accent.gamma_multiply(0.9 * alpha)), egui::StrokeKind::Outside);
    let c = Pos2::new(cover.right() - 17.0, cover.bottom() - 17.0);
    p.circle_filled(c, 11.0, Color32::from_black_alpha((170.0 * alpha) as u8));
    for (k, ph) in [0.0f32, 2.1, 4.2].into_iter().enumerate() {
        let wave = time.map_or([0.55, 0.9, 0.7][k], |t| (0.35 + 0.65 * energy) * (0.5 + 0.5 * (t * 9.0 + ph).sin()));
        let h = 3.0 + 7.0 * wave;
        let x = c.x - 4.0 + k as f32 * 4.0;
        p.rect_filled(Rect::from_min_max(Pos2::new(x - 1.2, c.y + 5.0 - h), Pos2::new(x + 1.2, c.y + 5.0)), 1, accent.gamma_multiply(alpha));
    }
}

/// Tiles rise in this far apart, the first sixteen on screen; the rest with the sixteenth.
const WALL_STEP_MS: f32 = 28.0;
const WALL_RISE_MS: f32 = 340.0;

/// How far (0-1) the `k`th tile on screen has risen in, `since` seconds after
/// the wall appeared; `unit` is the duration scale (0: no intro).
fn wall_intro_t(k: usize, since: f32, unit: f32) -> f32 {
    if unit <= 0.0 {
        return 1.0;
    }
    let delay = k.min(16) as f32 * WALL_STEP_MS / 1000.0 * unit;
    ((since - delay) / (WALL_RISE_MS / 1000.0 * unit)).clamp(0.0, 1.0)
}

/// The intro is over for every tile.
fn wall_intro_done(since: f32, unit: f32) -> bool {
    wall_intro_t(16, since, unit) >= 1.0
}

impl Lib {
    /// Read the keys again (a rescan changed the songs): the reading in
    /// flight stops, and the next frame starts one over the new list.
    fn restart_key_reading(&mut self) {
        self.keys_stop.store(true, Ordering::Relaxed);
        self.keys_read = None;
    }

    pub(super) fn install_preloaded(&mut self, l: Library) {
        if self.lib.is_none() && (!l.songs.is_empty() || !l.folders.is_empty()) {
            self.albums = library::albums(&l);
            self.lib = Some(l);
        }
    }

    #[cfg(test)]
    pub(super) fn memory_breakdown_for_test(&self) -> (usize, usize) {
        let Some(l) = self.lib.as_ref() else { return (0, 0) };
        let song_bytes: usize = l.songs.iter().map(|s| {
            std::mem::size_of::<library::Song>()
                + s.path.as_os_str().len()
                + s.title.capacity()
                + s.artist.capacity()
                + s.album.capacity()
                + s.album_artist.as_ref().map_or(0, String::capacity)
                + s.genre.as_ref().map_or(0, String::capacity)
        }).sum();
        let album_bytes: usize = self.albums.iter().map(|a| {
            std::mem::size_of::<library::Album>()
                + a.name.capacity()
                + a.artist.capacity()
                + a.songs.capacity() * std::mem::size_of::<usize>()
        }).sum();
        (l.songs.len(), song_bytes + album_bytes)
    }
}

type Keys = std::sync::Mutex<std::collections::HashMap<PathBuf, (Option<(usize, bool)>, Option<f32>)>>;

/// One full reading of the songs' keys and tempi into `keys` (songs already
/// there are skipped), counting each in `done`; ends early once `stop` is set.
fn read_keys_pass(paths: Vec<PathBuf>, keys: &Keys, cache: &std::path::Path, done: &std::sync::atomic::AtomicUsize, stop: &AtomicBool) {
    for p in paths {
        if stop.load(Ordering::Relaxed) {
            return;
        }
        if !keys.lock().is_ok_and(|k| k.contains_key(&p)) {
            let v = crate::chords::key_and_bpm(&p, cache);
            if let Ok(mut k) = keys.lock() {
                k.insert(p, v);
            }
        }
        done.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod r7_keys_tests {
    use super::*;

    /// r7 threads (3): a rescan stops the key reading in flight instead of
    /// starting a second one beside it.
    #[test]
    fn r7_a_rescan_stops_the_running_key_reading() {
        let mut lib = Lib::default();
        let old = Arc::new(AtomicBool::new(false));
        lib.keys_stop = old.clone();
        lib.keys_read = Some((Arc::new(std::sync::atomic::AtomicUsize::new(3)), 10));
        lib.restart_key_reading();
        assert!(old.load(Ordering::Relaxed), "the old reading was not told to stop");
        assert!(lib.keys_read.is_none(), "no new reading would start");

        let cache = std::env::temp_dir().join("moosik-r7-keys-none");
        let paths: Vec<PathBuf> = (0..5).map(|i| cache.join(format!("missing-{i}.flac"))).collect();
        // Stopped: nothing more is read.
        let (keys, done) = (Keys::default(), std::sync::atomic::AtomicUsize::new(0));
        read_keys_pass(paths.clone(), &keys, &cache, &done, &AtomicBool::new(true));
        assert_eq!((keys.lock().unwrap().len(), done.load(Ordering::Relaxed)), (0, 0));
        // Not stopped: every song is read (as nothing known here).
        read_keys_pass(paths, &keys, &cache, &done, &AtomicBool::new(false));
        assert_eq!((keys.lock().unwrap().len(), done.load(Ordering::Relaxed)), (5, 5));
    }
}

/// What a library scan reads from one file.
fn read(path: &std::path::Path) -> (String, String, String, Option<String>, Option<u32>, Option<String>, Option<u32>, Option<u32>, Option<f32>) {
    crate::read_library_song(path)
}

fn fmt(s: Option<f32>) -> String {
    s.map_or(String::new(), |s| format!("{}:{:02}", s as u32 / 60, s as u32 % 60))
}

impl MoosikApp {
    fn lib(&mut self) -> &Library {
        if self.shell.lib.lib.is_none() {
            let l = library::load(&moosik_dir());
            self.shell.lib.albums = library::albums(&l);
            self.shell.lib.lib = Some(l);
        }
        self.shell.lib.lib.as_ref().expect("just loaded")
    }

    /// Tests: this library, as if read and scanned already.
    #[cfg(test)]
    pub(crate) fn use_library(&mut self, l: Library) {
        self.shell.lib.albums = library::albums(&l);
        self.shell.lib.lib = Some(l);
        self.shell.lib.started = true;
        (self.shell.lib.names, self.shell.lib.genre, self.shell.lib.found) = (None, None, None);
    }

    #[cfg(test)]
    pub(crate) fn set_library_view_albums_for_test(&mut self) {
        self.shell.lib.view = Some(View::Albums);
    }

    #[cfg(test)]
    pub(crate) fn set_library_view_album_for_test(&mut self, name: &str, artist: &str) {
        self.shell.lib.view = Some(View::Album(name.to_string(), artist.to_string()));
    }

    #[cfg(test)]
    pub(crate) fn set_library_view_songs_for_test(&mut self) {
        self.shell.lib.view = Some(View::Songs);
    }

    /// Library → the album holding this file, or a word on why not.
    pub(crate) fn go_to_album_of(&mut self, path: &std::path::Path) {
        let _ = self.lib();
        let lib = self.shell.lib.lib.as_ref().expect("loaded");
        let hit = self.shell.lib.albums.iter()
            .find(|a| a.songs.iter().any(|&s| lib.songs.get(s).is_some_and(|x| x.path == path)))
            .map(|a| View::Album(a.name.clone(), a.artist.clone()));
        match hit {
            Some(v) => self.show_view(v),
            None => self.set_transient("This song is not in the library; add its folder in Settings → Library."),
        }
    }

    /// A radio from the library: the song, then up to thirty like it (see
    /// `library::similar`). Started from the song playing now, it plays on.
    pub(crate) fn play_similar(&mut self, path: &std::path::Path, fallback: Option<library::Song>) {
        let _ = self.lib();
        let lib = self.shell.lib.lib.as_ref().expect("loaded");
        let Some(seed) = lib.songs.iter().find(|s| s.path == path).cloned().or(fallback) else { return };
        let cache = moosik_dir().join("cache").join("chords");
        let bpm = |p: &std::path::Path| crate::chords::beats_file(p, &cache)
            .and_then(|f| std::fs::read_to_string(f).ok())
            .and_then(|t| serde_json::from_str::<(f32, serde::de::IgnoredAny, serde::de::IgnoredAny)>(&t).ok())
            .map(|x| x.0).filter(|b| *b > 0.0);
        let picks: Vec<PathBuf> = library::similar(lib, &seed, bpm, 30).into_iter().map(|i| lib.songs[i].path.clone()).collect();
        if picks.is_empty() {
            self.set_transient("Nothing like it in the library yet; add music folders in Settings → Library.");
            return;
        }
        let playing = self.current_index.filter(|_| self.play_state != PlayState::Stopped)
            .filter(|&i| self.playlist.get(i).is_some_and(|t| t.path == path));
        self.snapshot("starting songs like this");
        let first = match playing {
            Some(i) => self.playlist[i].clone(),
            None => crate::Track::load(path.to_path_buf()),
        };
        let queue: Vec<crate::Track> = std::iter::once(first).chain(crate::Track::load_many(picks)).collect();
        self.selected.clear();
        self.active_saved_playlist = None;
        if playing.is_some() {
            self.playlist = queue;
            self.current_index = Some(0);
            self.flush_gapless();
        } else {
            self.stop();
            self.playlist = queue;
            self.current_index = None;
            self.play_index(0);
        }
        self.set_transient(format!("Playing songs like {}", seed.title));
        if self.toy("radio") {
            self.found("radio");
            self.shell.radio = Some(std::time::Instant::now());
        }
    }

    pub(crate) fn go_to_artist(&mut self, artist: String) {
        self.show_view(View::Artist(artist));
    }

    fn show_view(&mut self, v: View) {
        self.shell.lib.view = Some(v);
        self.shell.yt.open = false;
        self.set_mode(UiMode::Library);
    }

    /// Start a scan of the library's folders (nothing if one is running).
    pub(super) fn library_scan(&mut self) {
        self.library_scan_at(false);
    }

    /// A scan; `background`: at background priority (CPU and disk), for the
    /// rescans that follow the folders on their own.
    fn library_scan_at(&mut self, background: bool) {
        if self.shell.lib.scan.is_some() {
            return;
        }
        let old = self.lib().clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let (p, c) = (Arc::new(library::Progress::default()), Arc::new(AtomicBool::new(false)));
        p.background.store(background, Ordering::Relaxed);
        let (p2, c2) = (p.clone(), c.clone());
        let _ = std::thread::Builder::new().name("library-scan".into()).spawn(move || {
            if background {
                crate::background_thread();
            }
            let _ = tx.send(library::scan(&old, crate::audio_formats::is_importable, read, &c2, &p2));
        });
        self.shell.lib.scan = Some((p, c, rx));
        self.shell.lib.last_scan = Some(std::time::Instant::now());
    }

    /// Follow the music folders: (re)start the watch when they change, and
    /// rescan about 2 s after things under them stop changing. Without a
    /// whole watch, rescan on coming back into focus (at most every 30 s)
    /// and every 10 minutes. Never while a scan runs. A rescan reads only
    /// new and changed files, so one that finds nothing costs a folder walk.
    fn follow_folders(&mut self, ctx: &egui::Context) {
        use crate::library_watch::{Periodic, Watcher};
        let Some(l) = self.shell.lib.lib.as_ref() else { return };
        let has_folders = !l.folders.is_empty();
        if self.shell.lib.watched.as_deref() != Some(l.folders.as_slice()) {
            let folders = l.folders.clone();
            self.shell.lib.watch = None; // the old watch stops first
            let (flag, c) = (self.shell.lib.changed.clone(), ctx.clone());
            self.shell.lib.watch = if has_folders {
                Watcher::start(&folders, move || {
                    flag.store(true, Ordering::Relaxed);
                    c.request_repaint();
                })
            } else {
                None
            };
            self.shell.lib.watched = Some(folders);
        }
        if !has_folders {
            return;
        }
        let now = std::time::Instant::now();
        if self.shell.lib.changed.swap(false, Ordering::Relaxed) {
            self.shell.lib.debounce.poke(now);
        }
        let busy = self.shell.lib.scan.is_some();
        if self.shell.lib.debounce.fire(now, busy) {
            self.library_scan_at(true);
        } else if let Some(w) = self.shell.lib.debounce.wait(now) {
            ctx.request_repaint_after(w.max(std::time::Duration::from_millis(250)));
        }
        let focused = ctx.input(|i| i.focused);
        let gained = focused && !self.shell.lib.was_focused;
        self.shell.lib.was_focused = focused;
        if self.shell.lib.watch.as_ref().is_some_and(|w| w.whole()) {
            return;
        }
        let p = Periodic::DEFAULT;
        if self.shell.lib.scan.is_none() && p.due(now, self.shell.lib.last_scan, gained) {
            self.library_scan_at(true);
        } else {
            ctx.request_repaint_after(p.wait(now, self.shell.lib.last_scan).max(std::time::Duration::from_secs(1)));
        }
    }

    /// A cheap fingerprint of which files the queue and saved playlists
    /// hold: their counts, and the queue's first and last path.
    fn presence_sig(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.playlist.len().hash(&mut h);
        self.playlist.first().map(|t| &t.path).hash(&mut h);
        self.playlist.last().map(|t| &t.path).hash(&mut h);
        self.playlist_store.iter().map(|p| p.paths.len()).sum::<usize>().hash(&mut h);
        h.finish()
    }

    /// Which queue and playlist files are missing: checked on a thread at
    /// background priority after a rescan or a change to the queue.
    fn tick_presence(&mut self, ctx: &egui::Context) {
        if let Some(rx) = &self.shell.lib.presence {
            match rx.try_recv() {
                Ok(m) => {
                    self.shell.lib.missing = m;
                    self.shell.lib.presence = None;
                    self.find_moved();
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => ctx.request_repaint_after(std::time::Duration::from_millis(250)),
                Err(_) => self.shell.lib.presence = None,
            }
        }
        let sig = self.presence_sig();
        if sig != self.shell.lib.presence_sig {
            self.shell.lib.presence_sig = sig;
            self.shell.lib.presence_due = true;
        }
        if !self.shell.lib.presence_due || self.shell.lib.presence.is_some() {
            return;
        }
        self.shell.lib.presence_due = false;
        let mut paths: Vec<PathBuf> = self.playlist.iter().map(|t| t.path.clone())
            .chain(self.playlist_store.iter().flat_map(|p| p.paths.iter().cloned()))
            .collect();
        paths.sort_unstable();
        paths.dedup();
        let (tx, rx) = std::sync::mpsc::channel();
        let c = ctx.clone();
        let spawned = std::thread::Builder::new().name("library-presence".into()).spawn(move || {
            crate::background_thread();
            let gone: std::collections::HashSet<PathBuf> = paths.into_iter().filter(|p| !p.exists()).collect();
            let _ = tx.send(gone);
            c.request_repaint();
        });
        if spawned.is_ok() {
            self.shell.lib.presence = Some(rx);
        }
    }

    /// For each missing file, the one library file that is it moved (same
    /// size, length and tags), from what the library knew of it or, failing
    /// that, from the queue's own record of it.
    fn find_moved(&mut self) {
        self.shell.lib.moved.clear();
        if self.shell.lib.missing.is_empty() {
            return;
        }
        let _ = self.lib();
        let Some(lib) = self.shell.lib.lib.as_ref() else { return };
        let mut by_size: std::collections::HashMap<u64, Vec<&library::Song>> = std::collections::HashMap::new();
        for s in &lib.songs {
            by_size.entry(s.size).or_default().push(s);
        }
        for lost in &self.shell.lib.missing {
            let print = self.shell.lib.gone.get(lost).cloned().or_else(|| {
                self.playlist.iter().find(|t| &t.path == lost).map(|t| crate::library_watch::Print {
                    size: t.file_size,
                    seconds: t.duration.map(|d| d.as_secs_f32()),
                    title: t.title.clone(),
                    artist: t.artist.clone(),
                    album: t.album.clone(),
                })
            });
            let Some(print) = print else { continue };
            let Some(cands) = by_size.get(&print.size) else { continue };
            if let Some(to) = crate::library_watch::relocate(lost, &print, cands.iter().copied()) {
                self.shell.lib.moved.insert(lost.clone(), to.to_path_buf());
            }
        }
    }

    /// The queue's file at `path` is missing (as last checked).
    pub(crate) fn file_missing(&self, path: &std::path::Path) -> bool {
        !self.shell.lib.missing.is_empty() && self.shell.lib.missing.contains(path)
    }

    /// The library file a missing one seems to have moved to.
    pub(crate) fn moved_to(&self, path: &std::path::Path) -> Option<&std::path::Path> {
        self.shell.lib.moved.get(path).map(PathBuf::as_path)
    }

    /// Point queue row `i` (and every queue row and saved playlist entry
    /// with the same missing file) at `new`.
    pub(crate) fn repoint(&mut self, i: usize, new: PathBuf) {
        let Some(old) = self.playlist.get(i).map(|t| t.path.clone()) else { return };
        if old == new {
            return;
        }
        let fresh = crate::Track::load(new.clone());
        for t in self.playlist.iter_mut().filter(|t| t.path == old) {
            *t = fresh.clone();
        }
        let mut saved = false;
        for p in self.playlist_store.iter_mut().flat_map(|pl| pl.paths.iter_mut()).filter(|p| **p == old) {
            *p = new.clone();
            saved = true;
        }
        if saved {
            crate::save_playlist_store(&self.playlist_store);
        }
        self.shell.lib.missing.remove(&old);
        self.shell.lib.moved.remove(&old);
        self.shell.lib.presence_due = true;
        let name = new.file_name().map_or_else(|| new.display().to_string(), |n| n.to_string_lossy().into_owned());
        self.set_transient(format!("Found again: {name}"));
    }

    /// "Find it again…": pick the file where it is now.
    pub(crate) fn find_again(&mut self, i: usize) {
        let Some(old) = self.playlist.get(i).map(|t| t.path.clone()) else { return };
        let mut d = rfd::FileDialog::new().set_title("Find this song again");
        if let Some(dir) = old.ancestors().skip(1).find(|a| a.is_dir()) {
            d = d.set_directory(dir);
        }
        if let Some(name) = old.file_name() {
            d = d.set_file_name(name.to_string_lossy());
        }
        if let Some(new) = d.pick_file() {
            self.repoint(i, new);
        }
    }

    /// Every song in the library, by path.
    pub(super) fn library_paths(&mut self) -> Vec<PathBuf> {
        self.lib().songs.iter().map(|s| s.path.clone()).collect()
    }

    pub(super) fn library_is_empty(&mut self) -> bool {
        self.lib().songs.is_empty()
    }

    /// Read every song's key and tempo from the caches, once per library, on
    /// a thread: a file's snapshot and two small JSON files each.
    fn read_keys(&mut self) {
        if self.shell.lib.keys_read.is_some() {
            return;
        }
        let Some(lib) = self.shell.lib.lib.as_ref() else { return };
        let paths: Vec<PathBuf> = lib.songs.iter().map(|s| s.path.clone()).collect();
        let done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let n = paths.len();
        self.shell.lib.keys_read = Some((done.clone(), n));
        self.shell.lib.keys_gen += 1;
        let keys = self.shell.lib.keys.clone();
        let cache = moosik_dir().join("cache").join("chords");
        let finished = done.clone();
        let stop = Arc::new(AtomicBool::new(false));
        self.shell.lib.keys_stop = stop.clone();
        let spawned = std::thread::Builder::new()
            .name("library-keys".into())
            .spawn(move || read_keys_pass(paths, &keys, &cache, &done, &stop));
        // No thread: the reading is over (with nothing read), not pending for ever.
        if spawned.is_err() {
            finished.store(n, Ordering::Relaxed);
        }
    }

    /// One song's key and tempo, for "Mixes with" on a song outside the
    /// library, on a thread like `read_keys` (whose progress it takes over).
    fn read_key_of(&mut self, p: PathBuf) {
        let done = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        self.shell.lib.keys_read = Some((done.clone(), 1));
        self.shell.lib.keys_gen += 1;
        let keys = self.shell.lib.keys.clone();
        let cache = moosik_dir().join("cache").join("chords");
        let (song, known, finished) = (p.clone(), keys.clone(), done.clone());
        let spawned = std::thread::Builder::new().name("library-key".into()).spawn(move || {
            let v = crate::chords::key_and_bpm(&p, &cache);
            if let Ok(mut k) = keys.lock() {
                k.insert(p, v);
            }
            done.fetch_add(1, Ordering::Relaxed);
        });
        // No thread: the song counts as read with nothing known, rather than
        // "Reading this song's key…" for ever (and asked again every frame).
        if spawned.is_err() {
            finished.fetch_add(1, Ordering::Relaxed);
            if let Ok(mut k) = known.lock() {
                k.insert(song, (None, None));
            }
        }
    }

    /// Collect a finished scan; called every frame from the shell.
    pub(super) fn tick_library(&mut self, ctx: &egui::Context) {
        // Catch up with the folders once a session, in the background.
        if !self.shell.lib.started {
            self.shell.lib.started = true;
            if !self.lib().folders.is_empty() {
                self.library_scan();
            }
        }
        self.follow_folders(ctx);
        self.tick_presence(ctx);
        let Some((_, _, rx)) = &self.shell.lib.scan else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
        match rx.try_recv() {
            Ok(Ok(l)) => {
                self.shell.lib.scan = None;
                // Folders added or removed while it ran: the result is of the
                // old list, so saving it would undo the edit. Scan again.
                if self.lib().folders != l.folders {
                    self.library_scan();
                    return;
                }
                self.shell.lib.presence_due = true;
                let old = self.shell.lib.lib.take().unwrap_or_default();
                // Nothing changed (the usual rescan): keep everything as it is.
                let same = old.folders == l.folders && old.tags == l.tags && old.songs.len() == l.songs.len()
                    && old.songs.iter().zip(&l.songs).all(|(a, b)| a.path == b.path && a.size == b.size && a.mtime == b.mtime);
                if same {
                    self.shell.lib.lib = Some(old);
                    return;
                }
                // What went: remembered, so a moved song can be found again.
                let now: std::collections::HashSet<&std::path::Path> = l.songs.iter().map(|s| s.path.as_path()).collect();
                for s in old.songs.iter().filter(|s| !now.contains(s.path.as_path())) {
                    self.shell.lib.gone.insert(s.path.clone(), crate::library_watch::Print::of(s));
                }
                drop(now);
                // A save that works clears an earlier one's error.
                self.shell.lib.error = library::save(&moosik_dir(), &l).err();
                self.shell.lib.albums = library::albums(&l);
                self.shell.lib.lib = Some(l);
                self.shell.lib.scan = None;
                self.shell.lib.smart = None;
                self.shell.lib.found = None;
                self.shell.lib.names = None;
                self.shell.lib.genre = None;
                // New songs: their keys are read too (known ones are kept).
                self.shell.lib.restart_key_reading();
            }
            Ok(Err(e)) => {
                self.shell.lib.error = (e != "cancelled").then_some(e);
                self.shell.lib.scan = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(_) => self.shell.lib.scan = None,
        }
    }

    /// Tracks for these files without opening them (a few are read at
    /// once): from the library where it knows them, else by file name. Call
    /// `hydrate_later` once they are in the queue.
    pub(crate) fn tracks_later(&self, paths: Vec<PathBuf>) -> Vec<crate::Track> {
        if paths.len() < 4 {
            return paths.into_iter().map(crate::Track::load).collect();
        }
        let by_path: std::collections::HashMap<&std::path::Path, &library::Song> = self.shell.lib.lib.as_ref()
            .map(|l| l.songs.iter().map(|s| (s.path.as_path(), s)).collect())
            .unwrap_or_default();
        paths.into_iter().map(|p| match by_path.get(p.as_path()) {
            Some(song) => crate::Track::from_library_song(p, song),
            None => crate::Track::stub(p),
        }).collect()
    }

    /// Replace the queue with these songs and play from `start`.
    fn play_songs(&mut self, idx: &[usize], start: usize) {
        let paths: Vec<PathBuf> = idx.iter().filter_map(|&i| self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(i)).map(|s| s.path.clone())).collect();
        if paths.is_empty() {
            return;
        }
        self.forget_queue_undo();
        self.stop();
        self.playlist = self.tracks_later(paths);
        self.hydrate_later();
        self.current_index = None;
        self.selected.clear();
        self.active_saved_playlist = None;
        self.play_index(start.min(self.playlist.len() - 1));
    }

    fn queue_songs(&mut self, idx: &[usize]) {
        let paths: Vec<PathBuf> = idx.iter().filter_map(|&i| self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(i)).map(|s| s.path.clone())).collect();
        let n = paths.len();
        self.forget_queue_undo();
        let tracks = self.tracks_later(paths);
        self.playlist.extend(tracks);
        self.hydrate_later();
        self.set_transient(format!("Added {n} song{} to the queue", if n == 1 { "" } else { "s" }));
    }

    /// The LIBRARY part of the sidebar.
    pub(super) fn library_sidebar(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        ui.label(RichText::new("LIBRARY").size(11.0).strong().color(tok.dim).extra_letter_spacing(0.8));
        ui.add_space(4.0);
        let rows: [(View, &str); 12] = [
            (View::Albums, "Albums"),
            (View::Artists, "Artists"),
            (View::Genres, "Genres"),
            (View::Songs, "Songs"),
            (View::Smart(Smart::MostPlayed), Smart::MostPlayed.name()),
            (View::Smart(Smart::RecentlyAdded), Smart::RecentlyAdded.name()),
            (View::Smart(Smart::NeverPlayed), Smart::NeverPlayed.name()),
            (View::Smart(Smart::RecentlyPlayed), Smart::RecentlyPlayed.name()),
            (View::Smart(Smart::Forgotten), Smart::Forgotten.name()),
            (View::Smart(Smart::OnThisDay), Smart::OnThisDay.name()),
            (View::Smart(Smart::MixesWith), Smart::MixesWith.name()),
            (View::Wrapped, "Your year"),
        ];
        for (view, name) in rows {
            let active = match (&self.shell.lib.view, &view) {
                (Some(View::Album(..)), View::Albums) | (Some(View::Artist(_)), View::Artists) | (Some(View::Genre(_)), View::Genres) => true,
                (Some(v), w) => v == w,
                _ => false,
            };
            let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 26.0), Sense::click());
            resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, active, name));
            let fill = if active { with_alpha(accent, 0.2) } else if resp.hovered() { tok.chip } else { Color32::TRANSPARENT };
            let p = ui.painter_at(r);
            p.rect_filled(r, 8, fill);
            if self.appearance.visual.vector_icons {
                let ink = if active { tok.ink } else { tok.dim };
                super::paint_icon(&p, Pos2::new(r.left() + 19.0, r.center().y), 15.0, view_icon(&view), ink, 0.0);
                p.text(Pos2::new(r.left() + 34.0, r.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(12.5), tok.ink);
            } else {
                p.text(Pos2::new(r.left() + 12.0, r.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(12.5), tok.ink);
            }
            if resp.clicked() {
                self.shell.lib.view = Some(view);
                self.shell.yt.open = false;
            }
        }
        ui.add_space(10.0);
    }

    /// The library in the Library's list area.
    pub(super) fn music_library_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        let _ = self.lib();
        let Some(view) = self.shell.lib.view.clone() else { return };
        self.read_keys();
        // Your year needs no music folders: it is what was played.
        if view == View::Wrapped {
            self.wrapped_ui(ui, tok, accent);
            return;
        }
        self.wrapped_leave();
        if !matches!(view, View::Smart(_)) {
            self.shell.lib.smart = None;
        }
        // Nothing to show yet: say where music comes from.
        if self.shell.lib.lib.as_ref().is_none_or(|l| l.folders.is_empty()) {
            if self.appearance.visual.skeletons {
                skeleton::picture(ui.painter(), ui.cursor().left_top() + Vec2::new(56.0, skeleton::PICTURE_H * 0.5 + 8.0),
                                  skeleton::Picture::Folder, tok.dim, accent);
                ui.add_space(skeleton::PICTURE_H + 20.0);
            }
            ui.label(RichText::new("No music folders yet").size(16.0).strong().color(tok.ink));
            ui.add_space(6.0);
            ui.label(RichText::new("Choose the folders your music is in; Moosik reads them in the background and keeps the library up to date as files come and go.").size(12.5).color(tok.dim));
            ui.add_space(8.0);
            if ui.button("Add a music folder…").clicked() {
                self.library_add_folder();
            }
            return;
        }
        if let Some((p, _, _)) = &self.shell.lib.scan {
            ui.label(RichText::new(format!("Reading the library… {} files, {} new or changed", p.seen.load(Ordering::Relaxed), p.read.load(Ordering::Relaxed))).size(11.5).color(tok.dim));
            // How long the scan takes is not known: a track the light runs along.
            if self.appearance.visual.skeletons {
                let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(420.0), 4.0), Sense::hover());
                let ph = skeleton::phase(ui.ctx(), self.skeleton_motion());
                skeleton::bar(ui.painter(), r, 2, tok.chip, with_alpha(accent, 0.9), ph);
                ui.add_space(4.0);
            }
        }
        match view {
            View::Albums => self.albums_grid(ui, tok, None),
            View::Artist(a) => {
                ui.horizontal(|ui| {
                    if ui.small_button("‹ Artists").clicked() {
                        self.shell.lib.view = Some(View::Artists);
                    }
                    ui.label(RichText::new(&a).size(16.0).strong().color(tok.ink));
                });
                self.albums_grid(ui, tok, Some(a));
            }
            View::Album(name, artist) => self.album_page(ui, tok, accent, &name, &artist),
            View::Artists => {
                if self.shell.lib.names.as_ref().is_none_or(|(w, _)| *w != View::Artists) {
                    let list = library::artists(self.lib());
                    self.shell.lib.names = Some((View::Artists, list));
                }
                let list = &self.shell.lib.names.as_ref().expect("just made").1;
                ui.label(RichText::new(format!("Artists ({})", list.len())).size(16.0).strong().color(tok.ink));
                let mut open = None;
                let ts = self.appearance.visual.library_text.clamp(11.0, 20.0);
                let row = ui.text_style_height(&egui::TextStyle::Button).max(ts * 1.3) + 2.0 * ui.spacing().button_padding.y;
                let out = egui::ScrollArea::vertical().id_salt("lib_artists").auto_shrink([false, false]).show_rows(ui, row, list.len(), |ui, range| {
                    for (name, n) in &list[range] {
                        if ui.add(egui::Button::new(RichText::new(format!("{name}   ({n})")).size(ts)).frame(false)).clicked() {
                            open = Some(name.clone());
                        }
                    }
                });
                if self.appearance.visual.scroll_fades {
                    super::paint_scroll_fades(ui.painter(), out.inner_rect, tok.bg, out.state.offset.y, out.content_size.y);
                }
                if let Some(name) = open {
                    self.shell.lib.view = Some(View::Artist(name));
                }
            }
            View::Genres => {
                if self.shell.lib.names.as_ref().is_none_or(|(w, _)| *w != View::Genres) {
                    let list = library::genres(self.lib());
                    self.shell.lib.names = Some((View::Genres, list));
                }
                let list = &self.shell.lib.names.as_ref().expect("just made").1;
                ui.label(RichText::new(format!("Genres ({})", list.len())).size(16.0).strong().color(tok.ink));
                let mut open = None;
                let ts = self.appearance.visual.library_text.clamp(11.0, 20.0);
                let row = ui.text_style_height(&egui::TextStyle::Button).max(ts * 1.3) + 2.0 * ui.spacing().button_padding.y;
                let out = egui::ScrollArea::vertical().id_salt("lib_genres").auto_shrink([false, false]).show_rows(ui, row, list.len(), |ui, range| {
                    for (name, n) in &list[range] {
                        if ui.add(egui::Button::new(RichText::new(format!("{name}   ({n})")).size(ts)).frame(false)).clicked() {
                            open = Some(name.clone());
                        }
                    }
                });
                if self.appearance.visual.scroll_fades {
                    super::paint_scroll_fades(ui.painter(), out.inner_rect, tok.bg, out.state.offset.y, out.content_size.y);
                }
                if let Some(name) = open {
                    self.shell.lib.view = Some(View::Genre(name));
                }
            }
            View::Genre(g) => {
                ui.horizontal(|ui| {
                    if ui.small_button("‹ Genres").clicked() {
                        self.shell.lib.view = Some(View::Genres);
                    }
                    ui.label(RichText::new(&g).size(16.0).strong().color(tok.ink));
                });
                if self.shell.lib.genre.as_ref().is_none_or(|(w, _)| *w != g) {
                    let lib = self.lib();
                    let idx: Vec<usize> = (0..lib.songs.len())
                        .filter(|&i| library::same_name(lib.songs[i].genre.as_deref().filter(|x| !x.trim().is_empty()).unwrap_or("No genre"), &g))
                        .collect();
                    self.shell.lib.genre = Some((g, idx.into()));
                }
                let idx = self.shell.lib.genre.as_ref().expect("just made").1.clone();
                self.song_rows(ui, tok, &idx, "lib_genre");
            }
            View::Songs => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Songs").size(16.0).strong().color(tok.ink));
                    ui.add(egui::TextEdit::singleline(&mut self.shell.lib.query).id(egui::Id::new("shell_lib_search")).hint_text("Search the library…").desired_width(f32::INFINITY));
                });
                ui.add_space(6.0);
                // The search over a big library costs milliseconds: once per query, not per frame.
                let q = self.shell.lib.query.clone();
                if self.shell.lib.found.as_ref().is_none_or(|(fq, _)| *fq != q) {
                    let hits = library::search(self.lib(), &q);
                    self.shell.lib.found = Some((q, hits.into()));
                }
                let idx = self.shell.lib.found.as_ref().map_or_else(|| Arc::from(Vec::new()), |(_, v)| v.clone());
                self.song_rows(ui, tok, &idx, "lib_songs");
            }
            View::Wrapped => {}
            View::Smart(which) => {
                let here = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone());
                let (done, reading) = self.shell.lib.keys_read.as_ref()
                    .map_or((0, false), |(d, n)| { let d = d.load(Ordering::Relaxed); (d, d < *n) });
                let reading_no = self.shell.lib.keys_gen;
                // While keys are being read, the list follows them as they come,
                // but no more than 4 times a second (it scans the library). A
                // list built on another reading's count is rebuilt at once.
                let built = self.shell.lib.mix_built.filter(|b| b.0 == reading_no).map(|b| (b.1, b.2));
                if which == Smart::MixesWith
                    && (self.shell.lib.mix_for != here
                        || self.shell.lib.smart.as_ref().is_some_and(|(w, _)| *w != which)
                        || crate::mix_rebuild_due(built, done, reading, std::time::Instant::now()))
                {
                    self.shell.lib.smart = None;
                    self.shell.lib.mix_for = here.clone();
                }
                if which == Smart::MixesWith && reading {
                    ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
                }
                // This song's key, from the reader's map only: a song outside
                // the library is read on its own thread, never on this one.
                if which == Smart::MixesWith && self.shell.lib.smart.is_none() {
                    let known = here.as_ref().is_none_or(|p| self.shell.lib.keys.lock().is_ok_and(|k| k.contains_key(p)));
                    if !known && !reading && let Some(p) = here.clone() {
                        self.read_key_of(p);
                    }
                    let lib = self.shell.lib.lib.as_ref().expect("loaded");
                    let guard = self.shell.lib.keys.lock();
                    let empty = std::collections::HashMap::new();
                    let keys = guard.as_deref().unwrap_or(&empty);
                    let mine = here.as_ref().and_then(|p| keys.get(p).copied());
                    let mut idx: Vec<(usize, f32)> = match mine {
                        Some((Some((r, m)), Some(bpm))) => {
                            let wheel = crate::chords::camelot(r, m);
                            (0..lib.songs.len()).filter_map(|i| {
                                let s = &lib.songs[i];
                                if Some(&s.path) == here.as_ref() {
                                    return None;
                                }
                                let (Some((r2, m2)), Some(b2)) = keys.get(&s.path).copied()? else { return None };
                                (crate::chords::mixes(wheel, crate::chords::camelot(r2, m2)) && crate::chords::tempo_near(bpm, b2))
                                    .then_some((i, (b2 - bpm).abs().min((b2 * 2.0 - bpm).abs()).min((b2 / 2.0 - bpm).abs())))
                            }).collect()
                        }
                        _ => Vec::new(),
                    };
                    idx.sort_by(|a, b| a.1.total_cmp(&b.1));
                    idx.truncate(100);
                    self.shell.lib.smart = Some((which, idx.into_iter().map(|x| x.0).collect()));
                    // The reading `done` was counted on: if this build just
                    // started a new one, the next frame sees a new `keys_gen`.
                    self.shell.lib.mix_built = Some((reading_no, done, std::time::Instant::now()));
                }
                let mine_pending = which == Smart::MixesWith
                    && self.shell.lib.keys_read.as_ref().is_some_and(|(d, n)| d.load(Ordering::Relaxed) < *n)
                    && here.as_ref().is_some_and(|p| !self.shell.lib.keys.lock().is_ok_and(|k| k.contains_key(p)));
                if self.shell.lib.smart.as_ref().is_none_or(|(w, _)| *w != which) {
                    let stats = &self.stats;
                    let lib = self.shell.lib.lib.as_ref().expect("loaded");
                    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                    // On this day: (artist, title) heard on today's date in an earlier year.
                    let heard: std::collections::HashSet<(String, String)> = if which == Smart::OnThisDay {
                        let (y, m, d, _) = crate::wrapped::local_now();
                        crate::wrapped::read(&moosik_dir()).into_iter()
                            .filter(|l| l.at.1 == m && l.at.2 == d && l.at.0 < y)
                            .map(|l| (l.artist.to_lowercase(), l.title.to_lowercase())).collect()
                    } else {
                        Default::default()
                    };
                    let idx = library::smart(lib, which, |p| stats.get(p).map_or((0, 0), |s| (s.count, s.last)), now,
                        |s| heard.contains(&(s.artist.to_lowercase(), s.title.to_lowercase())));
                    self.shell.lib.smart = Some((which, idx.into()));
                }
                let idx = self.shell.lib.smart.as_ref().map_or_else(|| Arc::from(Vec::new()), |(_, v)| v.clone());
                ui.horizontal(|ui| {
                    let title = ui.label(RichText::new(which.name()).size(16.0).strong().color(tok.ink));
                    // A page off the calendar, today's.
                    if which == Smart::OnThisDay && self.toy("calendar") {
                        if !idx.is_empty() {
                            self.found("calendar");
                        }
                        let (_, m, d, _) = crate::wrapped::local_now();
                        let page = Rect::from_min_size(title.rect.right_top() + Vec2::new(10.0, -2.0), Vec2::new(24.0, 24.0));
                        let p = ui.painter();
                        p.rect_filled(page, 4, Color32::from_gray(245));
                        p.rect_filled(Rect::from_min_size(page.min, Vec2::new(24.0, 7.0)), egui::CornerRadius { nw: 4, ne: 4, sw: 0, se: 0 }, Color32::from_rgb(0xe0, 0x6a, 0x5a));
                        p.text(page.center() + Vec2::new(0.0, 3.5), egui::Align2::CENTER_CENTER, d.to_string(), egui::FontId::proportional(11.0), Color32::from_gray(40));
                        let months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"];
                        p.text(page.center_top() + Vec2::new(0.0, 3.5), egui::Align2::CENTER_CENTER, months[(m.clamp(1, 12) - 1) as usize],
                            egui::FontId::proportional(5.5), Color32::WHITE);
                        ui.add_space(34.0);
                    }
                    if !idx.is_empty() && ui.small_button("Play all").clicked() {
                        self.play_songs(&idx, 0);
                    }
                });
                if idx.is_empty() {
                    let why = match which {
                        Smart::Forgotten => "Songs played five times or more, but not in the last three months, turn up here.",
                        Smart::OnThisDay => "Songs heard on this date in earlier years turn up here (listens are counted from 1.6.3 on).",
                        Smart::RecentlyPlayed => "Songs turn up here once they have been played.",
                        Smart::MixesWith if mine_pending => "Reading this song's key and tempo…",
                        Smart::MixesWith => "Songs whose key is next to this one's on the Camelot wheel, at a tempo within 6 % (or half or double), \
                            turn up here. Keys and tempos come from songs the Harmony panel has worked out before, this one included.",
                        _ => "Nothing here yet.",
                    };
                    ui.label(RichText::new(why).size(12.0).color(tok.dim));
                }
                self.song_rows(ui, tok, &idx, "lib_smart");
            }
        }
        if let Some(e) = &self.shell.lib.error {
            ui.label(RichText::new(e.as_str()).size(11.5).color(Color32::from_rgb(220, 110, 110)));
        }
    }

    /// Song rows: click to play from there (the rest of the list queued after).
    fn song_rows(&mut self, ui: &mut egui::Ui, tok: &Tokens, idx: &[usize], id: &str) {
        let mut play = None;
        let mut menu = None;
        let rows = idx.len();
        let ts = self.appearance.visual.library_text.clamp(11.0, 20.0);
        let row_h = (ts * 2.0).max(26.0);
        let fx = self.song_rows_fx();
        let cur = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.as_path());
        let out = egui::ScrollArea::vertical().id_salt(id).auto_shrink([false, false]).show_rows(ui, row_h, rows, |ui, range| {
            for k in range {
                let Some(s) = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(idx[k])) else { continue };
                let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), row_h), Sense::click());
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &s.title));
                let now_on = fx && cur.is_some_and(|c| c == s.path.as_path());
                let mut ink = tok.ink;
                // The title starts past a slot for the playing row's bars.
                let lead = if fx { 30.0 } else { 8.0 };
                if fx {
                    paint_row_back(self, ui, r, resp.id, resp.hovered(), now_on, k + 1 < rows, tok);
                    if now_on {
                        ink = self.row_playing_ink(tok.ink);
                        self.paint_row_glyph(ui.painter(), Pos2::new(r.left() + 16.0, r.center().y), (ts * 0.95).min(14.0));
                    }
                } else if resp.hovered() {
                    ui.painter().rect_filled(r, 6, tok.chip);
                }
                let w = r.width();
                let p = ui.painter_at(r);
                let mut job = egui::text::LayoutJob::simple_singleline(s.title.clone(), crate::name_font(&s.title, ts), ink);
                job.wrap = egui::text::TextWrapping::truncate_at_width(w * 0.42 + 8.0 - lead);
                let g = ui.fonts(|f| f.layout_job(job));
                p.galley(Pos2::new(r.left() + lead, r.center().y - g.size().y / 2.0), g, ink);
                let sub = format!("{} · {}", s.artist, s.album);
                let mut job = egui::text::LayoutJob::simple_singleline(sub.clone(), crate::name_font(&sub, ts - 1.5), tok.dim);
                job.wrap = egui::text::TextWrapping::truncate_at_width(w * 0.36);
                let g = ui.fonts(|f| f.layout_job(job));
                p.galley(Pos2::new(r.left() + w * 0.46, r.center().y - g.size().y / 2.0), g, tok.dim);
                if fx {
                    paint_tabular(&p, Pos2::new(r.right() - 8.0, r.center().y), egui::Align2::RIGHT_CENTER, &fmt(s.seconds), egui::FontId::proportional(ts - 1.5), tok.dim);
                } else {
                    p.text(Pos2::new(r.right() - 8.0, r.center().y), egui::Align2::RIGHT_CENTER, fmt(s.seconds), egui::FontId::proportional(ts - 1.5), tok.dim);
                }
                // Key (Camelot) and tempo, where the Harmony panel worked them out.
                if let Some((key, bpm)) = self.shell.lib.keys.lock().ok().and_then(|k| k.get(&s.path).copied())
                    && (key.is_some() || bpm.is_some())
                {
                    let k = key.map(|(r0, m)| { let (n, l) = crate::chords::camelot(r0, m); format!("{n}{l}") }).unwrap_or_default();
                    let b = bpm.map(|b| format!("{b:.0}")).unwrap_or_default();
                    let text = if k.is_empty() || b.is_empty() { format!("{k}{b}") } else { format!("{k} · {b}") };
                    p.text(Pos2::new(r.right() - 4.5 * ts, r.center().y), egui::Align2::RIGHT_CENTER, text, egui::FontId::monospace(ts - 2.5), tok.dim);
                }
                if resp.clicked() {
                    play = Some(k);
                }
                resp.context_menu(|ui| {
                    for (act, label) in [(crate::RowMenu::Next, "Play next"), (crate::RowMenu::Add, "Add to the queue"),
                        (crate::RowMenu::Similar, "Play songs like this"),
                        (crate::RowMenu::Album, "Go to album"), (crate::RowMenu::Artist, "Go to artist"), (crate::RowMenu::Folder, "Show in folder"),
                        (crate::RowMenu::Upsample, "Upsample to a file…")] {
                        if ui.button(label).clicked() {
                            menu = Some((k, act));
                            ui.close_menu();
                        }
                    }
                });
            }
        });
        if self.appearance.visual.scroll_fades {
            super::paint_scroll_fades(ui.painter(), out.inner_rect, tok.bg, out.state.offset.y, out.content_size.y);
        }
        if let Some((k, act)) = menu
            && let Some(s) = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(idx[k])).cloned()
        {
            match act {
                crate::RowMenu::Next => self.queue_next(vec![crate::Track::load(s.path)]),
                crate::RowMenu::Add => {
                    self.forget_queue_undo();
                    self.playlist.push(crate::Track::load(s.path));
                }
                crate::RowMenu::Album => self.go_to_album_of(&s.path),
                crate::RowMenu::Artist => self.go_to_artist(s.album_artist.unwrap_or(s.artist)),
                crate::RowMenu::Folder => crate::show_in_folder(&s.path),
                crate::RowMenu::Similar => self.play_similar(&s.path, None),
                crate::RowMenu::Upsample => self.shell.upsample = Some(crate::upsample::ui::Dialog::new(s.path.clone())),
                crate::RowMenu::Remove | crate::RowMenu::FindAgain | crate::RowMenu::UseMoved => {}
            }
        }
        if let Some(k) = play {
            // From the clicked song, at most a hundred, so a long list starts at once.
            let end = (k + 100).min(idx.len());
            self.play_songs(&idx[k..end], 0);
        }
    }

    /// Album covers in a grid (one artist's, or all).
    fn albums_grid(&mut self, ui: &mut egui::Ui, tok: &Tokens, artist: Option<String>) {
        let ctx = ui.ctx().clone();
        // Positions, not copies: only the albums on screen are cloned below.
        let albums: Vec<usize> = (0..self.shell.lib.albums.len())
            .filter(|&i| artist.as_ref().is_none_or(|x| library::same_name(&self.shell.lib.albums[i].artist, x)))
            .collect();
        if artist.is_none() {
            let title = ui.label(RichText::new(format!("Albums ({})", albums.len())).size(16.0).strong().color(tok.ink));
            // A hundred albums: a collector's record beside the title.
            if albums.len() >= 100 && self.toy("collector") {
                self.found("collector");
                let c = title.rect.right_center() + Vec2::new(14.0, 0.0);
                let t = ui.input(|i| i.time) as f32;
                let p = ui.painter();
                p.circle_filled(c, 8.0, Color32::from_rgb(20, 20, 24));
                p.circle_stroke(c, 5.5, Stroke::new(0.6, Color32::from_gray(70)));
                p.circle_filled(c, 2.6, Color32::from_rgb(0xe0, 0x6a, 0x5a));
                p.line_segment([c + Vec2::angled(t) * 3.5, c + Vec2::angled(t) * 7.0], Stroke::new(1.0, Color32::from_gray(120)));
                #[cfg(test)]
                if self.play_state == PlayState::Playing && crate::v163r2_piece3_legacy() {
                    self.shell.animating = true;
                }
            }
        }
        let tile = self.appearance.visual.album_tile.clamp(100.0, 320.0);
        let skel = self.appearance.visual.skeletons;
        if skel && albums.is_empty() && artist.is_none() {
            self.albums_empty(ui, tok, tile);
            return;
        }
        let mut open = None;
        let (motion, ring) = (self.appearance.visual.album_wall_motion, self.appearance.visual.album_wall_playing);
        let unit = if motion { self.shell_secs(1000.0) } else { 0.0 };
        let now = self.shell.now();
        // A new wall, or this one shown again after another page: the intro
        // plays once, and the old hover and cover state goes.
        let pass = ctx.cumulative_pass_nr();
        let fx = &mut self.shell.lib.wall;
        let key = (artist.clone(), albums.len());
        if fx.key.as_ref() != Some(&key) || fx.pass + 1 < pass {
            fx.key = Some(key);
            fx.intro = (unit > 0.0).then_some(now);
            fx.lift.clear();
            fx.waiting.clear();
            fx.arrived.clear();
        }
        fx.pass = pass;
        if let Some(at) = fx.intro {
            if wall_intro_done(now.saturating_duration_since(at).as_secs_f32(), unit) {
                fx.intro = None;
            } else {
                self.shell.animating = true;
            }
        }
        // The playing album, looked up once per track (and per rescan).
        let playing = if ring && matches!(self.play_state, PlayState::Playing | PlayState::Paused) {
            let path = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| &t.path);
            let n = self.shell.lib.albums.len();
            if let Some(p) = path
                && self.shell.lib.wall.playing.as_ref().is_none_or(|(q, m, _)| q != p || *m != n)
            {
                let album = self.shell.lib.lib.as_ref().and_then(|l| {
                    let s = l.songs.iter().position(|s| &s.path == p)?;
                    self.shell.lib.albums.iter().position(|a| a.songs.contains(&s))
                });
                self.shell.lib.wall.playing = Some((p.clone(), n, album));
            }
            path.and(self.shell.lib.wall.playing.as_ref().and_then(|x| x.2))
        } else {
            None
        };
        let moving = self.play_state == PlayState::Playing && self.appearance.visual.animations;
        let (accent, energy, time) = (self.track_accent, self.shell.energy, ctx.input(|i| i.time) as f32);
        // Only the rows on screen are laid out: a big library has thousands of albums.
        let per_row = ((ui.available_width() - 10.0 + 14.0) / (tile + 14.0)).floor().max(1.0) as usize;
        let rows = albums.len().div_ceil(per_row);
        ui.spacing_mut().item_spacing.y = 10.0;
        let out = egui::ScrollArea::vertical().id_salt("lib_albums").auto_shrink([false, false]).show_rows(ui, tile + 40.0, rows, |ui, range| {
            // Room for row 0's playing accent ring and hover lift so they never clip at the top edge.
            if range.start == 0 {
                ui.add_space(4.0);
            }
            // The tiles are drawn after they are laid out, a lifted one last,
            // so its shadow falls over its neighbours instead of under them.
            let mut drawn: Vec<(f32, usize, Rect, Option<(egui::TextureId, u32, u32)>, bool, f32, f32, bool)> = Vec::new();
            let first_row = range.start;
            for (r_i, row) in range.map(|r| (r, &albums[r * per_row..((r + 1) * per_row).min(albums.len())])) {
                ui.horizontal(|ui| {
                    ui.add_space(3.0);
                    for (col, &i) in row.iter().enumerate() {
                        let a = &self.shell.lib.albums[i];
                        let (r, resp) = ui.allocate_exact_size(Vec2::new(tile, tile + 40.0), Sense::click());
                        resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &a.name));
                        let cover = Rect::from_min_size(r.min, Vec2::splat(tile));
                        let visible = ui.is_rect_visible(r);
                        // Only tiles on screen ask for their cover.
                        let (art, pending) = if ui.is_rect_visible(cover) {
                            match self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(a.songs[0])).map(|s| s.path.as_path()) {
                                Some(p) => {
                                    let art = self.art_cache.get_or_load(p, &ctx);
                                    let pending = art.is_none() && skel && self.art_cache.is_pending(p);
                                    (art, pending)
                                }
                                None => (None, false),
                            }
                        } else {
                            (None, false)
                        };
                        if resp.clicked() {
                            open = Some((a.name.clone(), a.artist.clone()));
                        }
                        ui.add_space(14.0);
                        if !visible {
                            continue;
                        }
                        let fx = &mut self.shell.lib.wall;
                        // Hover: a spring, so leaving mid-lift settles back smoothly.
                        let lift = if motion {
                            let secs = unit * 0.2;
                            let to = if resp.hovered() { 1.0 } else { 0.0 };
                            let tw = fx.lift.entry(i).or_insert(Tween { from: 0.0, to: 0.0, start: now, secs, vel: 0.0 });
                            if secs <= 0.0 {
                                *tw = Tween { from: to, to, start: now, secs, vel: 0.0 };
                            } else if (tw.to - to).abs() > f32::EPSILON {
                                let (x, v) = ShellState::spring_at(tw, now);
                                *tw = Tween { from: x, to, start: now, secs, vel: v };
                            }
                            let (x, v) = ShellState::spring_at(tw, now);
                            if (x - to).abs() > 1e-3 || v.abs() > 1e-2 {
                                self.shell.animating = true;
                                x
                            } else {
                                if to == 0.0 {
                                    fx.lift.remove(&i);
                                }
                                to
                            }
                        } else {
                            0.0
                        };
                        // A cover that was not there when its tile was first drawn fades in.
                        let fade = if unit > 0.0 {
                            match art {
                                None => {
                                    fx.waiting.insert(i);
                                    1.0
                                }
                                Some(_) => {
                                    if fx.waiting.remove(&i) {
                                        fx.arrived.insert(i, now);
                                    }
                                    match fx.arrived.get(&i) {
                                        Some(&at) => {
                                            let t = now.saturating_duration_since(at).as_secs_f32() / (0.26 * unit);
                                            if t >= 1.0 {
                                                fx.arrived.remove(&i);
                                                1.0
                                            } else {
                                                self.shell.animating = true;
                                                ease_out_quart(t)
                                            }
                                        }
                                        None => 1.0,
                                    }
                                }
                            }
                        } else {
                            1.0
                        };
                        let rise = fx.intro.map_or(1.0, |at| {
                            let k = (r_i - first_row) * per_row + col;
                            ease_out_quart(wall_intro_t(k, now.saturating_duration_since(at).as_secs_f32(), unit))
                        });
                        drawn.push((lift, i, r, art, pending, fade, rise, resp.hovered()));
                    }
                });
            }
            drawn.sort_by(|a, b| a.0.total_cmp(&b.0));
            // Shimmer asks for frames only while at least one visible tile's cover is still decoding.
            let any_pending = drawn.iter().any(|d| d.4);
            let shimmer_ph = if any_pending {
                skeleton::phase(&ctx, self.skeleton_motion())
            } else {
                None
            };
            let shimmer_glow = skeleton::glow(ui.visuals().dark_mode);
            for (lift, i, r, art, pending, fade, rise, hovered) in drawn {
                let a = &self.shell.lib.albums[i];
                let p = ui.painter();
                // The intro: the tile rises 14 points into place as it fades in.
                let r = r.translate(Vec2::new(0.0, 14.0 * (1.0 - rise) - 4.0 * lift));
                let base = Rect::from_min_size(r.min, Vec2::splat(tile));
                let cover = Rect::from_center_size(base.center(), base.size() * (1.0 + 0.035 * lift));
                if lift > 0.002 {
                    let shadow = egui::epaint::Shadow { offset: [0, 10], blur: 22, spread: 0, color: Color32::from_black_alpha((90.0 * lift * rise) as u8) };
                    p.add(shadow.as_shape(cover, 10));
                }
                if art.is_none() && pending {
                    skeleton::bar(p, cover, 10, tok.chip.gamma_multiply(rise), shimmer_glow.gamma_multiply(rise), shimmer_ph);
                } else {
                    p.rect_filled(cover, 10, tok.chip.gamma_multiply(rise));
                    match art {
                        Some((tex, w, h)) => {
                            if fade < 1.0 {
                                paint_note(p, cover.center(), 12.0, tok.faint.gamma_multiply(rise * (1.0 - fade)));
                            }
                            let fit = crate::fit_rect_preserve(cover, w, h);
                            egui::Image::new((tex, fit.size()))
                                .corner_radius(10)
                                .tint(Color32::WHITE.gamma_multiply(fade * rise))
                                .paint_at(ui, fit);
                        }
                        None => paint_note(p, cover.center(), 12.0, tok.faint.gamma_multiply(rise)),
                    }
                }
                if motion {
                    if lift > 0.002 {
                        p.rect_stroke(cover, 10, Stroke::new(1.0, with_alpha(tok.ink, 0.35 * lift)), egui::StrokeKind::Inside);
                    }
                } else if hovered {
                    p.rect_stroke(cover, 10, Stroke::new(2.0, tok.ink), egui::StrokeKind::Inside);
                }
                if playing == Some(i) {
                    paint_playing_badge(p, cover, accent, energy, moving.then_some(time), rise);
                    if moving {
                        self.shell.ambient = true;
                    }
                }
                let text = |s: &str, size: f32, col: Color32, y: f32| {
                    let col = col.gamma_multiply(rise);
                    let mut job = egui::text::LayoutJob::simple_singleline(s.to_string(), crate::name_font(s, size), col);
                    job.wrap = egui::text::TextWrapping::truncate_at_width(tile);
                    p.galley(Pos2::new(r.left(), base.bottom() + 4.0 * lift + y), ui.fonts(|f| f.layout_job(job)), col);
                };
                text(&a.name, 13.0, tok.ink, 4.0);
                text(&a.artist, 11.5, tok.dim, 21.0);
            }
        });
        if self.appearance.visual.scroll_fades {
            super::paint_scroll_fades(ui.painter(), out.inner_rect, tok.bg, out.state.offset.y, out.content_size.y);
        }
        if let Some((n, a)) = open {
            self.shell.lib.view = Some(View::Album(n, a));
        }
    }

    /// No albums: while the first scan reads, tiles in waiting; after it, a
    /// sleeve with nothing in it and Rescan.
    fn albums_empty(&mut self, ui: &mut egui::Ui, tok: &Tokens, tile: f32) {
        let accent = self.track_accent;
        if self.shell.lib.scan.is_some() {
            let ph = skeleton::phase(ui.ctx(), self.skeleton_motion());
            let glow = skeleton::glow(ui.visuals().dark_mode);
            let per_row = ((ui.available_width() - 10.0 + 14.0) / (tile + 14.0)).floor().max(1.0) as usize;
            let rows = ((ui.available_height() / (tile + 50.0)).ceil() as usize).clamp(1, 3);
            let top = ui.cursor().left_top();
            for k in 0..per_row * rows {
                let at = top + Vec2::new((k % per_row) as f32 * (tile + 14.0), (k / per_row) as f32 * (tile + 50.0));
                let cover = Rect::from_min_size(at, Vec2::splat(tile));
                skeleton::bar(ui.painter(), cover, 10, tok.chip, glow, ph);
                let w = tile * [0.72, 0.55, 0.64, 0.8][k % 4];
                skeleton::bar(ui.painter(), Rect::from_min_size(cover.left_bottom() + Vec2::new(0.0, 7.0), Vec2::new(w, 10.0)), 5, tok.chip, glow, ph);
                skeleton::bar(ui.painter(), Rect::from_min_size(cover.left_bottom() + Vec2::new(0.0, 24.0), Vec2::new(w * 0.6, 8.0)), 4, tok.chip, glow, ph);
            }
            return;
        }
        ui.vertical_centered(|ui| {
            ui.add_space((ui.available_height() * 0.18).max(8.0));
            skeleton::empty_state(ui, skeleton::Picture::Songs, "No songs in your music folders", tok.dim, accent);
            ui.label(RichText::new("Add a folder with music in it, or read the folders again.").size(12.0).color(tok.faint));
            ui.add_space(8.0);
            if ui.button("Rescan").on_hover_text("Read new and changed files, drop deleted ones").clicked() {
                self.library_scan();
            }
        });
    }

    /// One album: its cover, Play and Queue, and its songs.
    fn album_page(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32, name: &str, artist: &str) {
        let ctx = ui.ctx().clone();
        let Some(a) = self.shell.lib.albums.iter().find(|a| a.name == name && a.artist == artist).cloned() else {
            self.shell.lib.view = Some(View::Albums);
            return;
        };
        ui.horizontal(|ui| {
            if ui.small_button("‹ Albums").clicked() {
                self.shell.lib.view = Some(View::Albums);
            }
        });
        if self.appearance.visual.album_hero {
            self.album_hero(ui, tok, accent, &a);
        } else {
            ui.horizontal(|ui| {
                let side = self.appearance.visual.album_cover.clamp(120.0, 420.0);
                let (cover, _) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
                let first = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(a.songs[0])).map(|s| s.path.clone());
                match first.as_ref().and_then(|p| self.art_cache.get_or_load(p, &ctx)) {
                    Some((tex, w, h)) => {
                        let fit = crate::fit_rect_preserve(cover, w, h);
                        egui::Image::new((tex, fit.size())).corner_radius(10).paint_at(ui, fit);
                    }
                    None if self.appearance.visual.skeletons && first.as_ref().is_some_and(|p| self.art_cache.is_pending(p)) => {
                        let ph = skeleton::phase(&ctx, self.skeleton_motion());
                        skeleton::bar(ui.painter(), cover, 10, tok.chip, skeleton::glow(ui.visuals().dark_mode), ph);
                    }
                    None => {
                        ui.painter().rect_filled(cover, 10, tok.chip);
                        paint_note(ui.painter(), cover.center(), 10.0, tok.faint);
                    }
                }
                ui.vertical(|ui| {
                    ui.label(RichText::new(&a.name).font(crate::name_font(&a.name, 20.0)).strong().color(tok.ink));
                    ui.label(RichText::new(&a.artist).font(crate::name_font(&a.artist, 13.5)).color(tok.dim));
                    let secs: f32 = a.songs.iter().filter_map(|&i| self.shell.lib.lib.as_ref().and_then(|l| l.songs[i].seconds)).sum();
                    ui.label(RichText::new(format!("{}{} song{} · {} min", a.year.map_or(String::new(), |y| format!("{y} · ")), a.songs.len(), if a.songs.len() == 1 { "" } else { "s" }, (secs / 60.0).round())).size(11.5).color(tok.faint));
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.add(egui::Button::new(RichText::new("Play").color(accent))).clicked() {
                            self.play_songs(&a.songs, 0);
                        }
                        if ui.button("Queue").clicked() {
                            self.queue_songs(&a.songs);
                        }
                    });
                });
            });
        }
        ui.add_space(8.0);
        let mut play = None;
        let fx = self.song_rows_fx();
        // Owned: the loop below takes `self` mutably for each row's song.
        let cur = if fx { self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone()) } else { None };
        let out = egui::ScrollArea::vertical().id_salt("lib_album").auto_shrink([false, false]).show(ui, |ui| {
            for (k, &i) in a.songs.iter().enumerate() {
                let Some(s) = self.shell.lib.lib.as_ref().map(|l| l.songs[i].clone()) else { continue };
                let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 28.0), Sense::click());
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &s.title));
                let p = ui.painter_at(r);
                if fx {
                    let now_on = cur.as_deref().is_some_and(|c| c == s.path.as_path());
                    paint_row_back(self, ui, r, resp.id, resp.hovered(), now_on, k + 1 < a.songs.len(), tok);
                    // The playing song's number gives way to its bars.
                    if !(now_on && self.paint_row_glyph(&p, Pos2::new(r.left() + 16.0, r.center().y), 12.0)) {
                        paint_tabular(&p, Pos2::new(r.left() + 22.0, r.center().y), egui::Align2::RIGHT_CENTER, &s.track.map_or(String::new(), |t| t.to_string()), egui::FontId::proportional(11.5), tok.faint);
                    }
                    let ink = if now_on { self.row_playing_ink(tok.ink) } else { tok.ink };
                    let mut job = egui::text::LayoutJob::simple_singleline(s.title.clone(), crate::name_font(&s.title, 13.0), ink);
                    job.wrap = egui::text::TextWrapping::truncate_at_width((r.width() - 34.0 - 64.0).max(0.0));
                    let g = ui.fonts(|f| f.layout_job(job));
                    p.galley(Pos2::new(r.left() + 34.0, r.center().y - g.size().y / 2.0), g, ink);
                    paint_tabular(&p, Pos2::new(r.right() - 8.0, r.center().y), egui::Align2::RIGHT_CENTER, &fmt(s.seconds), egui::FontId::proportional(11.5), tok.dim);
                } else {
                    if resp.hovered() {
                        ui.painter().rect_filled(r, 6, tok.chip);
                    }
                    p.text(Pos2::new(r.left() + 22.0, r.center().y), egui::Align2::RIGHT_CENTER, s.track.map_or(String::new(), |t| t.to_string()), egui::FontId::proportional(11.5), tok.faint);
                    p.text(Pos2::new(r.left() + 34.0, r.center().y), egui::Align2::LEFT_CENTER, &s.title, crate::name_font(&s.title, 13.0), tok.ink);
                    p.text(Pos2::new(r.right() - 8.0, r.center().y), egui::Align2::RIGHT_CENTER, fmt(s.seconds), egui::FontId::proportional(11.5), tok.dim);
                }
                if resp.clicked() {
                    play = Some(k);
                }
            }
        });
        if self.appearance.visual.scroll_fades {
            super::paint_scroll_fades(ui.painter(), out.inner_rect, tok.bg, out.state.offset.y, out.content_size.y);
        }
        if let Some(k) = play {
            self.play_songs(&a.songs, k);
        }
    }

    /// An album page's header (1.6.4): the cover large on a soft shadow, the
    /// cover's blurred colours washed behind it, the title big over the
    /// artist, year, songs and length, and Play, Shuffle and Queue as pills.
    /// It fades and rises in when the page opens, then holds still.
    fn album_hero(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32, a: &Album) {
        let ctx = ui.ctx().clone();
        let pass = ctx.cumulative_pass_nr();
        if hero_opens(self.shell.lib.hero_seen.as_ref(), &a.name, &a.artist, pass) {
            let secs = self.shell_secs(620.0);
            self.shell.restart("album_hero", 0.0, 1.0, secs);
        }
        self.shell.lib.hero_seen = Some((a.name.clone(), a.artist.clone(), pass));
        let t = self.shell.tween("album_hero", 1.0, self.shell_secs(620.0), |t| t);
        // Each part a little after the one before: wash, cover, words, buttons.
        let part = |delay: f32| ease_out_quart(((t - delay) / (1.0 - delay)).clamp(0.0, 1.0));
        let (f_wash, f_cover, f_text, f_pills) = (part(0.0), part(0.05), part(0.18), part(0.3));

        let light = tok.bg.r() > 128;
        let pad = 18.0;
        let w = ui.available_width();
        let side = self.appearance.visual.album_cover.clamp(120.0, 420.0).min((w - 240.0).max(96.0));
        let (hero, _) = ui.allocate_exact_size(Vec2::new(w, side + pad * 2.0), Sense::hover());
        let first = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(a.songs[0])).map(|s| s.path.clone());
        let art = first.as_deref().and_then(|p| self.art_cache.get_or_load(p, &ctx));
        let wash = first.as_deref().and_then(|p| self.art_cache.ambient(p));
        let p = ui.painter().clone();

        // The wash: the blurred cover, strongest in the middle and gone at
        // every edge, so it has no corners to clash with the panel's.
        let strength = if light { 0.5 } else { 0.72 } * f_wash;
        let (tex, tint) = match wash {
            Some(tex) => (tex, Color32::from_white_alpha((strength * 255.0) as u8)),
            None => (egui::TextureId::default(), with_alpha(accent, 0.22 * f_wash)),
        };
        p.add(hero_wash(hero, tex, tint));

        // The cover, settling from a touch smaller, on its shadow.
        let cover = Rect::from_min_size(hero.min + Vec2::splat(pad), Vec2::splat(side));
        let fit = art.map_or(cover, |(_, aw, ah)| crate::fit_rect_preserve(cover, aw, ah));
        let fit = Rect::from_center_size(fit.center(), fit.size() * lerp(0.94, 1.0, f_cover));
        let radius = 12u8;
        let shadow = egui::epaint::Shadow {
            offset: [0, 12],
            blur: 40,
            spread: 0,
            color: Color32::from_black_alpha(((if light { 0.28 } else { 0.55 }) * f_cover * 255.0) as u8),
        };
        p.add(shadow.as_shape(fit, radius));
        match art {
            Some((tex, ..)) => {
                let full = Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0));
                p.add(egui::epaint::RectShape::filled(fit, radius, Color32::from_white_alpha((f_cover * 255.0) as u8)).with_texture(tex, full));
            }
            None => {
                p.rect_filled(fit, radius, with_alpha(tok.chip, f_cover));
                paint_note(&p, fit.center(), 12.0, with_alpha(tok.faint, f_cover));
            }
        }

        // The words, bottom-aligned with the cover.
        let x = cover.right() + 26.0;
        let text_w = (hero.right() - pad - x).max(40.0);
        let galley = |s: String, font: egui::FontId, col: Color32, rows: usize| {
            let mut job = egui::text::LayoutJob::single_section(s, egui::TextFormat::simple(font, col));
            job.wrap = egui::text::TextWrapping { max_width: text_w, max_rows: rows, break_anywhere: false, overflow_character: Some('…') };
            ui.fonts(|f| f.layout_job(job))
        };
        let ink = |c: Color32, f: f32| with_alpha(c, f);
        let kicker = galley("ALBUM".into(), egui::FontId::proportional(11.0), ink(tok.dim, f_text), 1);
        let title_size = (side * 0.16).clamp(22.0, 38.0);
        let title = galley(a.name.clone(), crate::name_font(&a.name, title_size), ink(tok.ink, f_text), 2);
        let artist = galley(a.artist.clone(), crate::name_font(&a.artist, 15.0), ink(tok.ink, f_text * 0.85), 1);
        let secs: f32 = a.songs.iter().filter_map(|&i| self.shell.lib.lib.as_ref().and_then(|l| l.songs[i].seconds)).sum();
        let meta = galley(hero_meta(a.year, a.songs.len(), secs), egui::FontId::proportional(12.0), ink(tok.dim, f_text), 1);
        let pill_h = 34.0;
        let gaps = 4.0 + 6.0 + 4.0 + 18.0;
        let total = kicker.size().y + title.size().y + artist.size().y + meta.size().y + gaps + pill_h;
        let rise = (1.0 - f_text) * 12.0;
        let mut y = (cover.bottom() - total).max(cover.top()) + rise;
        for (g, gap) in [(kicker, 4.0), (title, 6.0), (artist, 4.0), (meta, 18.0)] {
            let h = g.size().y;
            p.galley(Pos2::new(x, y), g, tok.ink);
            y += h + gap;
        }

        // Play, Shuffle, Queue.
        let y = y - rise + (1.0 - f_pills) * 12.0;
        let on_accent = if accent.r() as f32 * 0.299 + accent.g() as f32 * 0.587 + accent.b() as f32 * 0.114 > 165.0 {
            Color32::from_rgb(0x10, 0x12, 0x16)
        } else {
            Color32::WHITE
        };
        let pills: [(&str, Option<Icon>, f32); 3] = [("Play", Some(Icon::Play), 96.0), ("Shuffle", Some(Icon::Shuffle), 112.0), ("Queue", None, 82.0)];
        let mut px = x;
        let mut hit = None;
        for (k, (label, icon, pw)) in pills.into_iter().enumerate() {
            let r = Rect::from_min_size(Pos2::new(px, y), Vec2::new(pw, pill_h));
            px += pw + 10.0;
            if r.right() > hero.right() - pad + 1.0 {
                break;
            }
            let resp = ui.interact(r, ui.id().with(("album_hero", label)), Sense::click());
            resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, format!("{label} album")));
            let hov = if resp.hovered() { 1.0 } else { 0.0 };
            let (fill, fg, stroke) = match k {
                0 => (lerp_color(accent, Color32::WHITE, 0.12 * hov), on_accent, Stroke::NONE),
                1 => (with_alpha(accent, 0.16 + 0.12 * hov), if light { tok.ink } else { accent }, Stroke::new(1.0, with_alpha(accent, 0.55))),
                _ => (if hov > 0.0 { tok.line } else { tok.chip }, tok.ink, Stroke::NONE),
            };
            let fill = with_alpha(fill, f_pills * fill.a() as f32 / 255.0);
            p.rect(r, pill_h / 2.0, fill, Stroke::new(stroke.width, with_alpha(stroke.color, f_pills * stroke.color.a() as f32 / 255.0)), egui::StrokeKind::Inside);
            let fg = with_alpha(fg, f_pills);
            let font = egui::FontId::proportional(13.5);
            let tw = p.layout_no_wrap(label.into(), font.clone(), fg).size().x;
            let icon_w = if icon.is_some() { 20.0 } else { 0.0 };
            let left = r.center().x - (tw + icon_w) / 2.0;
            if let Some(icon) = icon {
                paint_icon(&p, Pos2::new(left + 8.0, r.center().y), 16.0, icon, fg, 0.0);
            }
            p.text(Pos2::new(left + icon_w, r.center().y), egui::Align2::LEFT_CENTER, label, font, fg);
            if resp.clicked() {
                hit = Some(k);
            }
        }
        match hit {
            Some(0) => self.play_songs(&a.songs, 0),
            Some(1) => {
                let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
                let order: Vec<usize> = crate::seeded_shuffle_indices(a.songs.len(), None, seed).into_iter().map(|i| a.songs[i]).collect();
                self.play_songs(&order, 0);
            }
            Some(_) => self.queue_songs(&a.songs),
            None => {}
        }
    }

    fn library_add_folder(&mut self) {
        let Some(d) = rfd::FileDialog::new().set_title("A music folder").pick_folder() else { return };
        let mut l = self.lib().clone();
        if !l.folders.contains(&d) {
            l.folders.push(d);
        }
        let _ = library::save(&moosik_dir(), &l);
        self.shell.lib.lib = Some(l);
        self.library_scan();
    }

    /// Settings → Library: the folders, Rescan.
    pub(super) fn library_settings_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        let folders = self.lib().folders.clone();
        let n = self.lib().songs.len();
        let mut remove = None;
        for (i, f) in folders.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.label(RichText::new(f.display().to_string()).size(11.5).color(tok.ink));
                if ui.small_button("Remove").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            let mut l = self.lib().clone();
            l.folders.remove(i);
            let _ = library::save(&moosik_dir(), &l);
            self.shell.lib.lib = Some(l);
            self.library_scan();
        }
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Add a music folder…").clicked() {
                self.library_add_folder();
            }
            if !folders.is_empty() {
                if self.shell.lib.scan.is_some() {
                    ui.label(RichText::new("Reading…").size(11.0).color(tok.dim));
                } else if ui.small_button("Rescan").on_hover_text("Read new and changed files, drop deleted ones").clicked() {
                    self.library_scan();
                }
            }
        });
        ui.label(RichText::new(format!("{n} songs. Files are read again only when they change.")).size(11.0).color(tok.faint));
    }
}

/// A polished song row's background: a hairline under it (`rule`), the
/// playing song's tint, and a hover that eases in and out.
#[allow(clippy::too_many_arguments)]
fn paint_row_back(app: &MoosikApp, ui: &egui::Ui, r: Rect, id: Id, hovered: bool, playing: bool, rule: bool, tok: &Tokens) {
    let p = ui.painter();
    if rule {
        p.hline(r.x_range().shrink(10.0), r.bottom() - 0.5, Stroke::new(1.0, tok.line.gamma_multiply(0.6)));
    }
    if playing {
        p.rect_filled(r, 6, app.row_playing_tint());
    }
    let h = app.row_hover(ui.ctx(), id.with("row_hover"), hovered);
    if h > 0.0 {
        p.rect_filled(r, 6, tok.chip.gamma_multiply(h));
    }
}

/// The icon beside a view's name in the Library's left column.
fn view_icon(view: &View) -> Icon {
    match view {
        View::Albums | View::Album(..) => Icon::Album,
        View::Artists | View::Artist(_) => Icon::Artist,
        View::Genres | View::Genre(_) => Icon::Tag,
        View::Smart(Smart::MostPlayed) => Icon::Flame,
        View::Smart(Smart::RecentlyAdded) => Icon::Added,
        View::Smart(Smart::NeverPlayed) => Icon::Unplayed,
        View::Smart(Smart::RecentlyPlayed) => Icon::History,
        View::Smart(Smart::Forgotten) => Icon::Hourglass,
        View::Smart(Smart::OnThisDay) => Icon::Calendar,
        View::Smart(Smart::MixesWith) => Icon::Mix,
        View::Wrapped => Icon::Star,
        View::Songs => Icon::List,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scan started before a folder was added finishes after: its result
    /// (the old folder list) must not be saved over the edit.
    #[test]
    fn a_stale_scan_does_not_undo_a_folder_edit() {
        let mut h = egui_kittest::Harness::builder().build_eframe(|cc| MoosikApp::new(cc));
        let added = crate::spectrum::test_profile::root().join("stale-scan-folder");
        std::fs::create_dir_all(&added).unwrap();
        h.state_mut().use_library(Library { folders: vec![added.clone()], songs: vec![], ..Default::default() });
        let (tx, rx) = std::sync::mpsc::channel();
        tx.send(Ok(Library { folders: vec![], songs: vec![], ..Default::default() })).unwrap();
        h.state_mut().shell.lib.scan = Some((Arc::new(library::Progress::default()), Arc::new(AtomicBool::new(false)), rx));
        let ctx = h.ctx.clone();
        h.state_mut().tick_library(&ctx);
        let st = h.state_mut();
        assert_eq!(st.lib().folders, vec![added], "the added folder was dropped by the stale result");
        assert!(st.shell.lib.scan.is_some(), "a fresh scan of the new folder list starts");
    }

    /// A save error goes away once a later save works.
    #[test]
    fn a_library_save_error_clears_on_the_next_save() {
        let mut h = egui_kittest::Harness::builder()
            .with_size(egui::vec2(1000.0, 700.0))
            .build_eframe(|cc| MoosikApp::new(cc));
        h.run_steps(2);
        let ctx = h.ctx.clone();
        let app = h.state_mut();
        let before = app.lib().clone();
        app.shell.lib.error = Some("an old save failed".into());
        let (tx, rx) = std::sync::mpsc::channel();
        let mut l = before.clone();
        l.tags = library::TAGS + 1; // differs from what is there, so it is saved
        tx.send(Ok(l)).unwrap();
        app.shell.lib.scan = Some((Arc::default(), Arc::default(), rx));
        app.tick_library(&ctx);
        assert_eq!(app.shell.lib.error, None);
        library::save(&moosik_dir(), &before).unwrap();
    }
}

#[cfg(test)]
mod wall_tests {
    use super::*;

    #[test]
    fn wall_intro_staggers_then_ends() {
        // Off: everything in place at once.
        assert_eq!(wall_intro_t(5, 0.0, 0.0), 1.0);
        assert!(wall_intro_done(0.0, 0.0));
        // Later tiles start later; the seventeenth on waits no longer than the sixteenth.
        assert_eq!(wall_intro_t(0, 0.0, 1.0), 0.0);
        assert!(wall_intro_t(0, 0.1, 1.0) > wall_intro_t(3, 0.1, 1.0));
        assert_eq!(wall_intro_t(40, 0.5, 1.0), wall_intro_t(16, 0.5, 1.0));
        // Once, and short: all in by under a second, twice that at duration ×2.
        assert!(!wall_intro_done(0.7, 1.0));
        assert!(wall_intro_done(0.8, 1.0));
        assert!(!wall_intro_done(1.5, 2.0));
    }

    /// The wall: the intro runs once and stops asking for frames, the
    /// playing album is found (once per track), and Animations off means no intro.
    #[test]
    fn album_wall_intro_settles_and_marks_the_playing_album() {
        use egui_kittest::Harness;
        let songs = (0..24u32).map(|i| crate::library::Song {
            path: PathBuf::from(format!("Z:/none/{i}.flac")), size: 1, mtime: 1, title: format!("Song {i}"), artist: "Artist".into(),
            album: format!("Album {}", i / 12), album_artist: None, year: Some(2000), genre: None, disc: None, track: Some(i % 12), seconds: Some(200.0), added: 0,
        }).collect();
        let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
        {
            let app = h.state_mut();
            app.use_library(crate::library::Library { folders: vec![crate::moosik_dir()], songs, ..Default::default() });
            app.playlist = vec![crate::Track::load(PathBuf::from("Z:/none/13.flac"))];
            app.current_index = Some(0);
            app.play_state = PlayState::Paused;
            let v = &mut app.appearance.visual;
            v.modern = true;
            v.mode = UiMode::Library;
            v.animations = true;
            v.duration_scale = 1.0;
            v.toys = false;
            app.shell.zoomies = None;
            app.shell.found_toast = None;
            app.shell.lib.view = Some(View::Albums);
        }
        h.run_steps(2);
        assert!(h.state().shell.lib.wall.intro.is_some(), "the intro starts when the wall appears");
        assert!(h.state().shell.animating, "and asks for frames while it runs");
        let want = h.state().shell.lib.albums.iter().position(|a| a.name == "Album 1");
        assert!(want.is_some());
        assert_eq!(h.state().shell.lib.wall.playing.as_ref().and_then(|x| x.2), want, "the playing album is found");
        std::thread::sleep(std::time::Duration::from_millis(900));
        h.run_steps(2);
        assert!(h.state().shell.lib.wall.intro.is_none(), "the intro plays once");
        // The same frame with the wall's effects off: whatever else still moves
        // (the page's own transition) is not the wall's doing.
        let on = h.state().shell.animating;
        h.state_mut().appearance.visual.album_wall_motion = false;
        h.run_steps(1);
        let off = h.state().shell.animating;
        h.state_mut().appearance.visual.album_wall_motion = true;
        eprintln!("ANIMATING on={on} off={off}");
        assert!(!on && !off, "paused, a settled wall asks for no frames");
        // Another page and back: it plays again; with Animations off, never.
        h.state_mut().shell.lib.view = Some(View::Artists);
        h.run_steps(2);
        h.state_mut().appearance.visual.animations = false;
        h.state_mut().shell.lib.view = Some(View::Albums);
        h.run_steps(2);
        assert!(h.state().shell.lib.wall.intro.is_none());
    }

    /// Pending album covers on the wall shimmer (requesting `skeleton::TICK`
    /// repaints), hold still when Animations or Loading placeholders are off,
    /// and stop asking for frames as soon as decoding finishes.
    #[test]
    fn album_wall_pending_covers_shimmer_and_stop_once_loaded() {
        use crate::r5_idle_tests::Rig;
        let p0 = PathBuf::from("Z:/none/shimmer_0.flac");
        let p1 = PathBuf::from("Z:/none/shimmer_1.flac");
        let songs = vec![
            crate::library::Song {
                path: p0.clone(), size: 1, mtime: 1, title: "S0".into(), artist: "A0".into(),
                album: "Album 0".into(), album_artist: None, year: Some(2020), genre: None, disc: None, track: Some(1), seconds: Some(180.0), added: 0,
            },
            crate::library::Song {
                path: p1.clone(), size: 1, mtime: 1, title: "S1".into(), artist: "A1".into(),
                album: "Album 1".into(), album_artist: None, year: Some(2021), genre: None, disc: None, track: Some(1), seconds: Some(180.0), added: 0,
            },
        ];
        let mut h = Rig::new(egui::vec2(1200.0, 800.0), |cc| crate::MoosikApp::new(cc));
        {
            let app = h.state_mut();
            app.use_library(crate::library::Library { folders: vec![crate::moosik_dir()], songs, ..Default::default() });
            app.play_state = PlayState::Paused;
            app.root_ever_visible = true;
            app.occluded_override = Some(false);
            app.win32_flags_override = Some((true, false));
            app.appearance.lyrics_auto = false;
            let v = &mut app.appearance.visual;
            v.modern = true;
            v.mode = UiMode::Library;
            v.animations = true;
            v.album_wall_motion = false; // isolate shimmer repaints from intro/hover
            v.skeletons = true;
            v.toys = false;
            app.shell.zoomies = None;
            app.shell.found_toast = None;
            app.shell.lib.view = Some(View::Albums);
            // Hold p0 as decoding in progress, p1 as already finished with no art.
            app.art_cache.entries.insert(p0.clone(), crate::ArtEntry::Pending);
            app.art_cache.entries.insert(p1.clone(), crate::ArtEntry::NoArt);
        }
        let mut t = 10.0;
        let mut tick = |h: &mut Rig| {
            t += 0.05;
            h.input_mut().time = Some(t);
            h.step();
        };
        // Settle initial accent/frame state.
        for _ in 0..4 {
            tick(&mut h);
        }
        assert!(
            h.repaint_delay() <= skeleton::TICK,
            "pending cover shimmer should request skeleton tick repaint, got {:?}",
            h.repaint_delay()
        );

        // Animations off: shimmer holds still and requests no rapid repaint.
        h.state_mut().appearance.visual.animations = false;
        tick(&mut h);
        tick(&mut h);
        assert!(
            h.repaint_delay() >= std::time::Duration::from_millis(200),
            "animations=false must stop shimmer repaints, got {:?}",
            h.repaint_delay()
        );

        // Animations back on, skeletons off: classic placeholder, no shimmer repaint.
        h.state_mut().appearance.visual.animations = true;
        h.state_mut().appearance.visual.skeletons = false;
        tick(&mut h);
        tick(&mut h);
        assert!(
            h.repaint_delay() >= std::time::Duration::from_millis(200),
            "skeletons=false must not request shimmer repaints, got {:?}",
            h.repaint_delay()
        );

        // Skeletons back on, cover finishes decoding: shimmer stops requesting repaints.
        h.state_mut().appearance.visual.skeletons = true;
        tick(&mut h);
        assert!(h.repaint_delay() <= skeleton::TICK);
        h.state_mut().art_cache.entries.insert(p0.clone(), crate::ArtEntry::NoArt);
        tick(&mut h);
        tick(&mut h);
        assert!(
            h.repaint_delay() >= std::time::Duration::from_millis(200),
            "finished cover must stop shimmer repaints, got {:?}",
            h.repaint_delay()
        );

        // Empty album wall renders albums_empty cleanly (no panic, idle when not scanning).
        h.state_mut().use_library(crate::library::Library { folders: vec![crate::moosik_dir()], songs: Vec::new(), ..Default::default() });
        tick(&mut h);
        tick(&mut h);
        assert!(
            h.repaint_delay() >= std::time::Duration::from_millis(200),
            "empty albums state must be idle when not scanning, got {:?}",
            h.repaint_delay()
        );
    }
}

#[cfg(test)]
mod wall_bench {
    use super::*;

    /// CPU per Library frame with 400 albums on the wall, playing, the
    /// pointer on a tile: the wall's effects on and off.
    #[test]
    #[ignore = "album wall frame cost; run by exact name"]
    fn album_wall_frame_cost() {
        use egui_kittest::Harness;
        let songs: Vec<_> = (0..4000u32).map(|i| crate::library::Song {
            path: PathBuf::from(format!("Z:/none/{i}.flac")), size: 1, mtime: 1, title: format!("Song {i}"), artist: format!("Artist {}", i / 40),
            album: format!("Album {}", i / 10), album_artist: None, year: Some(2000), genre: None, disc: None, track: Some(i % 10), seconds: Some(200.0), added: 0,
        }).collect();
        let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
        {
            let app = h.state_mut();
            app.use_library(crate::library::Library { folders: vec![crate::moosik_dir()], songs, ..Default::default() });
            app.playlist = vec![crate::Track::load(PathBuf::from("Z:/none/13.flac"))];
            app.current_index = Some(0);
            app.play_state = PlayState::Playing;
            app.appearance.visual.modern = true;
            app.appearance.visual.mode = UiMode::Library;
            app.shell.lib.view = Some(View::Albums);
        }
        h.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(420.0, 200.0)));
        let run = |h: &mut Harness<'_, crate::MoosikApp>, on: bool| {
            h.state_mut().appearance.visual.album_wall_motion = on;
            h.state_mut().appearance.visual.album_wall_playing = on;
            h.run_steps(30);
            let t = Instant::now();
            let n = 200;
            for _ in 0..n {
                h.step();
            }
            t.elapsed().as_secs_f64() * 1e3 / n as f64
        };
        let (mut off, mut on) = (Vec::new(), Vec::new());
        for _ in 0..3 {
            off.push(run(&mut h, false));
            on.push(run(&mut h, true));
        }
        off.sort_by(f64::total_cmp);
        on.sort_by(f64::total_cmp);
        println!("ALBUM_WALL_FRAME_MS off={:.3} on={:.3} (median of 3 × 200 frames)", off[1], on[1]);
    }
}

/// Whether an album page's header starts its fade-in this pass: a different
/// album, or the same one not drawn the pass before (the page was left).
fn hero_opens(seen: Option<&(String, String, u64)>, name: &str, artist: &str, pass: u64) -> bool {
    seen.is_none_or(|(n, a, at)| n != name || a != artist || at.saturating_add(1) < pass)
}

/// "2004 · 12 songs · 48 min", the year left out when unknown.
fn hero_meta(year: Option<u32>, songs: usize, secs: f32) -> String {
    let min = (secs / 60.0).round() as u32;
    let len = if min >= 60 { format!("{} h {} min", min / 60, min % 60) } else { format!("{min} min") };
    let n = format!("{songs} song{}", if songs == 1 { "" } else { "s" });
    match year {
        Some(y) => format!("{y}  ·  {n}  ·  {len}"),
        None => format!("{n}  ·  {len}"),
    }
}

/// The header's wash: `tex` (the cover's blurred copy) cropped to the
/// header's shape, at `tint` in the middle and fading out to every edge.
fn hero_wash(r: Rect, tex: egui::TextureId, tint: Color32) -> egui::Shape {
    let mut m = egui::Mesh::with_texture(tex);
    let xs = [0.0, 0.14, 0.86, 1.0];
    let ys = [0.0, 0.2, 0.55, 1.0];
    // A square texture cut to the header's aspect, from its middle.
    let vh = (r.height() / r.width().max(1.0)).min(1.0);
    let white = tex == egui::TextureId::default();
    for (j, &fy) in ys.iter().enumerate() {
        for (i, &fx) in xs.iter().enumerate() {
            let inner = (1..3).contains(&i) && (1..3).contains(&j);
            let uv = if white { egui::epaint::WHITE_UV } else { Pos2::new(fx, 0.5 - vh / 2.0 + fy * vh) };
            m.vertices.push(egui::epaint::Vertex {
                pos: Pos2::new(lerp(r.left(), r.right(), fx), lerp(r.top(), r.bottom(), fy)),
                uv,
                color: if inner { tint } else { Color32::TRANSPARENT },
            });
        }
    }
    for j in 0..3u32 {
        for i in 0..3u32 {
            let k = j * 4 + i;
            // A corner's split runs through its one coloured vertex, or
            // half of it would be a clear triangle with a hard diagonal edge.
            if (i, j) == (2, 0) || (i, j) == (0, 2) {
                m.add_triangle(k, k + 1, k + 4);
                m.add_triangle(k + 1, k + 5, k + 4);
            } else {
                m.add_triangle(k, k + 1, k + 5);
                m.add_triangle(k, k + 5, k + 4);
            }
        }
    }
    egui::Shape::mesh(m)
}

#[cfg(test)]
mod hero_tests {
    use super::*;
    use egui_kittest::kittest::Queryable;


    /// A made-up album of `n` songs whose first song has a synthetic cover
    /// (a diagonal colour gradient), on the album's page.
    fn album_harness(n: u32, wgpu: bool) -> egui_kittest::Harness<'static, MoosikApp> {
        let songs = (0..n).map(|i| library::Song {
            path: PathBuf::from(format!("Z:/none/hero/{i}.flac")), size: 1, mtime: 1, title: format!("Song number {i}"),
            artist: "The Lanterns".into(), album: "Northern Glass".into(), album_artist: None, year: Some(2019),
            genre: Some("Pop".into()), disc: None, track: Some(i + 1), seconds: Some(214.0), added: 0,
        }).collect();
        let b = egui_kittest::Harness::builder().with_size(egui::vec2(1300.0, 860.0)).with_step_dt(1.0 / 60.0);
        let b = if wgpu { b.wgpu() } else { b };
        let mut h = b.build_eframe(|cc| MoosikApp::new(cc));
        {
            let app = h.state_mut();
            app.use_library(library::Library { folders: vec![crate::moosik_dir()], songs, ..Default::default() });
            let v = &mut app.appearance.visual;
            v.modern = true;
            v.mode = UiMode::Library;
            v.animations = false;
            v.ambient_drift = false;
            app.shell.lib.view = Some(View::Album("Northern Glass".into(), "The Lanterns".into()));
        }
        h.run_steps(2);
        let ctx = h.ctx.clone();
        let img = |size: usize, f: &dyn Fn(f32, f32) -> Color32| {
            let px = (0..size * size).map(|k| f((k % size) as f32 / size as f32, (k / size) as f32 / size as f32)).collect();
            egui::ColorImage { size: [size, size], pixels: px }
        };
        let paint = |x: f32, y: f32| lerp_color(lerp_color(Color32::from_rgb(232, 96, 60), Color32::from_rgb(70, 60, 200), x), Color32::from_rgb(30, 170, 150), y);
        let cover = ctx.load_texture("hero-test-cover", img(256, &|x, y| {
            let c = paint(x, y);
            if ((x - 0.5).powi(2) + (y - 0.45).powi(2)).sqrt() < 0.18 { lerp_color(c, Color32::WHITE, 0.7) } else { c }
        }), egui::TextureOptions::LINEAR);
        let ambient = ctx.load_texture("hero-test-ambient", img(40, &paint), egui::TextureOptions::LINEAR);
        h.state_mut().art_cache.entries.insert(PathBuf::from("Z:/none/hero/0.flac"), crate::ArtEntry::Loaded {
            texture: cover, width: 256, height: 256, accent: Color32::from_rgb(232, 96, 60), ambient,
        });
        h.state_mut().art_cache.last_hit = None;
        h.run_steps(3);
        h
    }

    #[test]
    fn album_hero_buttons_play_shuffle_and_queue_the_album() {
        let mut h = album_harness(6, false);
        let album: Vec<PathBuf> = (0..6).map(|i| PathBuf::from(format!("Z:/none/hero/{i}.flac"))).collect();
        h.get_by_label("Shuffle album").click();
        h.run_steps(2);
        let mut got: Vec<PathBuf> = h.state().playlist.iter().map(|t| t.path.clone()).collect();
        got.sort();
        assert_eq!(got, album, "Shuffle plays the whole album, once each");
        h.get_by_label("Play album").click();
        h.run_steps(2);
        let got: Vec<PathBuf> = h.state().playlist.iter().map(|t| t.path.clone()).collect();
        assert_eq!(got, album, "Play plays it in order");
        h.get_by_label("Queue album").click();
        h.run_steps(2);
        assert_eq!(h.state().playlist.len(), 12);
        // Off: the classic header, which has no Shuffle.
        h.state_mut().appearance.visual.album_hero = false;
        h.run_steps(2);
        assert!(h.query_by_label("Shuffle album").is_none());
        assert!(h.query_by_label("Play album").is_none());
    }

    /// Screenshots of the header, dark and light, into MOOSIK_SHOTS.
    #[test]
    #[ignore]
    fn album_hero_screens() {
        let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
        std::fs::create_dir_all(&dir).unwrap();
        for (hero, dark) in [(true, true), (false, true), (true, false)] {
            let mut h = album_harness(9, true);
            h.state_mut().appearance.visual.album_hero = hero;
            if !dark {
                h.state_mut().appearance.theme = crate::ThemeMode::Light;
            }
            h.run_steps(4);
            let name = format!("album-{}-{}.png", if hero { "hero" } else { "before" }, if dark { "dark" } else { "light" });
            h.render().expect("render").save(dir.join(name)).unwrap();
        }
    }

    #[test]
    fn album_hero_fades_in_on_open_and_on_reopen_only() {
        let seen = ("A".to_string(), "B".to_string(), 10u64);
        assert!(hero_opens(None, "A", "B", 11));
        assert!(!hero_opens(Some(&seen), "A", "B", 11), "drawn last pass: no new fade");
        assert!(!hero_opens(Some(&seen), "A", "B", 10));
        assert!(hero_opens(Some(&seen), "A", "B", 13), "the page was left and opened again");
        assert!(hero_opens(Some(&seen), "C", "B", 11), "another album");
        assert!(hero_opens(Some(&seen), "A", "D", 11));
    }

    #[test]
    fn album_hero_metadata_line() {
        assert_eq!(hero_meta(Some(2004), 12, 48.0 * 60.0), "2004  ·  12 songs  ·  48 min");
        assert_eq!(hero_meta(None, 1, 200.0), "1 song  ·  3 min");
        assert_eq!(hero_meta(Some(1999), 30, 95.0 * 60.0), "1999  ·  30 songs  ·  1 h 35 min");
    }

    #[test]
    fn album_hero_wash_is_clear_at_every_edge() {
        let r = Rect::from_min_size(Pos2::new(10.0, 20.0), Vec2::new(600.0, 240.0));
        let tint = Color32::from_white_alpha(180);
        let egui::Shape::Mesh(m) = hero_wash(r, egui::TextureId::Managed(7), tint) else { panic!("a mesh") };
        assert_eq!(m.indices.len(), 54);
        // No triangle is clear at all three corners (a hard diagonal edge).
        for t in m.indices.chunks(3) {
            assert!(t.iter().any(|&i| m.vertices[i as usize].color != Color32::TRANSPARENT), "{t:?}");
        }
        for v in &m.vertices {
            let edge = v.pos.x == r.left() || v.pos.x == r.right() || v.pos.y == r.top() || v.pos.y == r.bottom();
            assert_eq!(v.color == Color32::TRANSPARENT, edge, "{:?}", v.pos);
            assert!((0.0..=1.0).contains(&v.uv.y) && (0.0..=1.0).contains(&v.uv.x));
            assert!(r.expand(0.01).contains(v.pos));
        }
    }
}
