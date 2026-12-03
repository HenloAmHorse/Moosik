//! Library → Albums, Artists, Songs and smart lists (1.6.3), over the music
//! folders the user chose (Settings → Library). The scan runs on a thread;
//! this shows the library and turns choices into the queue.

use super::*;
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
    /// The song "Mixes with this song" was worked out for, and which reading
    /// it saw, how many songs' keys that had read, and when.
    mix_for: Option<PathBuf>,
    mix_built: Option<(u64, usize, std::time::Instant)>,
    genre: Option<(String, Arc<[usize]>)>,
}

/// What a library scan reads from one file.
fn read(path: &std::path::Path) -> (String, String, String, Option<String>, Option<u32>, Option<String>, Option<u32>, Option<f32>) {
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
        if self.shell.lib.scan.is_some() {
            return;
        }
        let old = self.lib().clone();
        let (tx, rx) = std::sync::mpsc::channel();
        let (p, c) = (Arc::new(library::Progress::default()), Arc::new(AtomicBool::new(false)));
        let (p2, c2) = (p.clone(), c.clone());
        let _ = std::thread::Builder::new().name("library-scan".into()).spawn(move || {
            let _ = tx.send(library::scan(&old, crate::audio_formats::is_importable, read, &c2, &p2));
        });
        self.shell.lib.scan = Some((p, c, rx));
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
        let spawned = std::thread::Builder::new().name("library-keys".into()).spawn(move || {
            for p in paths {
                if !keys.lock().is_ok_and(|k| k.contains_key(&p)) {
                    let v = crate::chords::key_and_bpm(&p, &cache);
                    if let Ok(mut k) = keys.lock() {
                        k.insert(p, v);
                    }
                }
                done.fetch_add(1, Ordering::Relaxed);
            }
        });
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
        let Some((_, _, rx)) = &self.shell.lib.scan else { return };
        ctx.request_repaint_after(std::time::Duration::from_millis(200));
        match rx.try_recv() {
            Ok(Ok(l)) => {
                if let Err(e) = library::save(&moosik_dir(), &l) {
                    self.shell.lib.error = Some(e);
                }
                self.shell.lib.albums = library::albums(&l);
                self.shell.lib.lib = Some(l);
                self.shell.lib.scan = None;
                self.shell.lib.smart = None;
                self.shell.lib.found = None;
                self.shell.lib.names = None;
                self.shell.lib.genre = None;
                // New songs: their keys are read too (known ones are kept).
                self.shell.lib.keys_read = None;
            }
            Ok(Err(e)) => {
                self.shell.lib.error = (e != "cancelled").then_some(e);
                self.shell.lib.scan = None;
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
            Err(_) => self.shell.lib.scan = None,
        }
    }

    /// Replace the queue with these songs and play from `start`.
    fn play_songs(&mut self, idx: &[usize], start: usize) {
        let paths: Vec<PathBuf> = idx.iter().filter_map(|&i| self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(i)).map(|s| s.path.clone())).collect();
        if paths.is_empty() {
            return;
        }
        self.stop();
        self.playlist = crate::Track::load_many(paths);
        self.current_index = None;
        self.selected.clear();
        self.active_saved_playlist = None;
        self.play_index(start.min(self.playlist.len() - 1));
    }

    fn queue_songs(&mut self, idx: &[usize]) {
        let paths: Vec<PathBuf> = idx.iter().filter_map(|&i| self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(i)).map(|s| s.path.clone())).collect();
        let n = paths.len();
        self.playlist.extend(crate::Track::load_many(paths));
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
            p.text(Pos2::new(r.left() + 12.0, r.center().y), egui::Align2::LEFT_CENTER, name, egui::FontId::proportional(12.5), tok.ink);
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
            ui.label(RichText::new("No music folders yet").size(16.0).strong().color(tok.ink));
            ui.add_space(6.0);
            ui.label(RichText::new("Choose the folders your music is in; Moosik reads them in the background and keeps the library up to date when you rescan.").size(12.5).color(tok.dim));
            ui.add_space(8.0);
            if ui.button("Add a music folder…").clicked() {
                self.library_add_folder();
            }
            return;
        }
        if let Some((p, _, _)) = &self.shell.lib.scan {
            ui.label(RichText::new(format!("Reading the library… {} files, {} new or changed", p.seen.load(Ordering::Relaxed), p.read.load(Ordering::Relaxed))).size(11.5).color(tok.dim));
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
                egui::ScrollArea::vertical().id_salt("lib_artists").auto_shrink([false, false]).show_rows(ui, row, list.len(), |ui, range| {
                    for (name, n) in &list[range] {
                        if ui.add(egui::Button::new(RichText::new(format!("{name}   ({n})")).size(ts)).frame(false)).clicked() {
                            open = Some(name.clone());
                        }
                    }
                });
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
                egui::ScrollArea::vertical().id_salt("lib_genres").auto_shrink([false, false]).show_rows(ui, row, list.len(), |ui, range| {
                    for (name, n) in &list[range] {
                        if ui.add(egui::Button::new(RichText::new(format!("{name}   ({n})")).size(ts)).frame(false)).clicked() {
                            open = Some(name.clone());
                        }
                    }
                });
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
                        .filter(|&i| lib.songs[i].genre.as_deref().filter(|x| !x.trim().is_empty()).unwrap_or("No genre").eq_ignore_ascii_case(&g))
                        .collect();
                    self.shell.lib.genre = Some((g, idx.into()));
                }
                let idx = self.shell.lib.genre.as_ref().expect("just made").1.clone();
                self.song_rows(ui, tok, &idx, "lib_genre");
            }
            View::Songs => {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Songs").size(16.0).strong().color(tok.ink));
                    ui.add(egui::TextEdit::singleline(&mut self.shell.lib.query).hint_text("Search the library…").desired_width(f32::INFINITY));
                });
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
        egui::ScrollArea::vertical().id_salt(id).auto_shrink([false, false]).show_rows(ui, row_h, rows, |ui, range| {
            for k in range {
                let Some(s) = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(idx[k])) else { continue };
                let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), row_h), Sense::click());
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &s.title));
                if resp.hovered() {
                    ui.painter().rect_filled(r, 6, tok.chip);
                }
                let w = r.width();
                let p = ui.painter_at(r);
                let mut job = egui::text::LayoutJob::simple_singleline(s.title.clone(), crate::name_font(&s.title, ts), tok.ink);
                job.wrap = egui::text::TextWrapping::truncate_at_width(w * 0.42);
                let g = ui.fonts(|f| f.layout_job(job));
                p.galley(Pos2::new(r.left() + 8.0, r.center().y - g.size().y / 2.0), g, tok.ink);
                let mut job = egui::text::LayoutJob::simple_singleline(format!("{} · {}", s.artist, s.album), egui::FontId::proportional(ts - 1.5), tok.dim);
                job.wrap = egui::text::TextWrapping::truncate_at_width(w * 0.36);
                let g = ui.fonts(|f| f.layout_job(job));
                p.galley(Pos2::new(r.left() + w * 0.46, r.center().y - g.size().y / 2.0), g, tok.dim);
                p.text(Pos2::new(r.right() - 8.0, r.center().y), egui::Align2::RIGHT_CENTER, fmt(s.seconds), egui::FontId::proportional(ts - 1.5), tok.dim);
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
        if let Some((k, act)) = menu
            && let Some(s) = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(idx[k])).cloned()
        {
            match act {
                crate::RowMenu::Next => self.queue_next(vec![crate::Track::load(s.path)]),
                crate::RowMenu::Add => self.playlist.push(crate::Track::load(s.path)),
                crate::RowMenu::Album => self.go_to_album_of(&s.path),
                crate::RowMenu::Artist => self.go_to_artist(s.album_artist.unwrap_or(s.artist)),
                crate::RowMenu::Folder => crate::show_in_folder(&s.path),
                crate::RowMenu::Similar => self.play_similar(&s.path, None),
                crate::RowMenu::Upsample => self.shell.upsample = Some(crate::upsample::ui::Dialog::new(s.path.clone())),
                crate::RowMenu::Remove => {}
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
            .filter(|&i| artist.as_ref().is_none_or(|x| self.shell.lib.albums[i].artist.eq_ignore_ascii_case(x)))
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
        let mut open = None;
        // Only the rows on screen are laid out: a big library has thousands of albums.
        let per_row = ((ui.available_width() - 10.0 + 14.0) / (tile + 14.0)).floor().max(1.0) as usize;
        let rows = albums.len().div_ceil(per_row);
        ui.spacing_mut().item_spacing.y = 10.0;
        egui::ScrollArea::vertical().id_salt("lib_albums").auto_shrink([false, false]).show_rows(ui, tile + 40.0, rows, |ui, range| {
            for row in range.map(|r| &albums[r * per_row..((r + 1) * per_row).min(albums.len())]) {
                ui.horizontal(|ui| {
                    for &i in row {
                        let a = self.shell.lib.albums[i].clone();
                        let (r, resp) = ui.allocate_exact_size(Vec2::new(tile, tile + 40.0), Sense::click());
                        resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &a.name));
                        let cover = Rect::from_min_size(r.min, Vec2::splat(tile));
                        let first = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(a.songs[0])).map(|s| s.path.clone());
                        // Only tiles on screen ask for their cover.
                        let art = first.filter(|_| ui.is_rect_visible(cover)).and_then(|p| self.art_cache.get_or_load(&p, &ctx));
                        match art {
                            Some((tex, w, h)) => {
                                ui.painter().rect_filled(cover, 10, tok.chip);
                                let fit = crate::fit_rect_preserve(cover, w, h);
                                ui.painter().image(tex, fit, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                            }
                            None => {
                                ui.painter().rect_filled(cover, 10, tok.chip);
                                paint_note(ui.painter(), cover.center(), 12.0, tok.faint);
                            }
                        }
                        if resp.hovered() {
                            ui.painter().rect_stroke(cover, 10, Stroke::new(2.0, tok.ink), egui::StrokeKind::Inside);
                        }
                        let text = |s: &str, size: f32, col: Color32, y: f32| {
                            let mut job = egui::text::LayoutJob::simple_singleline(s.to_string(), crate::name_font(s, size), col);
                            job.wrap = egui::text::TextWrapping::truncate_at_width(tile);
                            ui.painter().galley(Pos2::new(r.left(), cover.bottom() + y), ui.fonts(|f| f.layout_job(job)), col);
                        };
                        text(&a.name, 13.0, tok.ink, 4.0);
                        text(&a.artist, 11.5, tok.dim, 21.0);
                        if resp.clicked() {
                            open = Some((a.name.clone(), a.artist.clone()));
                        }
                        ui.add_space(14.0);
                    }
                });
            }
        });
        if let Some((n, a)) = open {
            self.shell.lib.view = Some(View::Album(n, a));
        }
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
        ui.horizontal(|ui| {
            let side = self.appearance.visual.album_cover.clamp(120.0, 420.0);
            let (cover, _) = ui.allocate_exact_size(Vec2::splat(side), Sense::hover());
            let first = self.shell.lib.lib.as_ref().and_then(|l| l.songs.get(a.songs[0])).map(|s| s.path.clone());
            match first.and_then(|p| self.art_cache.get_or_load(&p, &ctx)) {
                Some((tex, w, h)) => {
                    ui.painter().image(tex, crate::fit_rect_preserve(cover, w, h), Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
                }
                None => {
                    ui.painter().rect_filled(cover, 10, tok.chip);
                    paint_note(ui.painter(), cover.center(), 10.0, tok.faint);
                }
            }
            ui.vertical(|ui| {
                ui.label(RichText::new(&a.name).font(crate::name_font(&a.name, 20.0)).strong().color(tok.ink));
                ui.label(RichText::new(&a.artist).size(13.5).color(tok.dim));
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
        ui.add_space(8.0);
        let mut play = None;
        egui::ScrollArea::vertical().id_salt("lib_album").auto_shrink([false, false]).show(ui, |ui| {
            for (k, &i) in a.songs.iter().enumerate() {
                let Some(s) = self.shell.lib.lib.as_ref().map(|l| l.songs[i].clone()) else { continue };
                let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 28.0), Sense::click());
                resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, &s.title));
                if resp.hovered() {
                    ui.painter().rect_filled(r, 6, tok.chip);
                }
                let p = ui.painter_at(r);
                p.text(Pos2::new(r.left() + 22.0, r.center().y), egui::Align2::RIGHT_CENTER, s.track.map_or(String::new(), |t| t.to_string()), egui::FontId::proportional(11.5), tok.faint);
                p.text(Pos2::new(r.left() + 34.0, r.center().y), egui::Align2::LEFT_CENTER, &s.title, crate::name_font(&s.title, 13.0), tok.ink);
                p.text(Pos2::new(r.right() - 8.0, r.center().y), egui::Align2::RIGHT_CENTER, fmt(s.seconds), egui::FontId::proportional(11.5), tok.dim);
                if resp.clicked() {
                    play = Some(k);
                }
            }
        });
        if let Some(k) = play {
            self.play_songs(&a.songs, k);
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
