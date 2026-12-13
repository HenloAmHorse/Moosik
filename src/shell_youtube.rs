//! Library → Sources → YouTube (1.6.1): the setup card for the optional
//! components, search, and each result's Play / Queue / Download. All the
//! work runs on threads; this only starts it, shows it and collects it.

use super::*;
use crate::youtube::{self, Hit, Info, Progress};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// What happens when a fetched result arrives.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Then {
    Play,
    Queue,
    Download,
}

/// What a fetch's thread has to say.
enum Msg {
    Arrival(youtube::Arrival),
    Done(Result<youtube::Fetched, String>),
}

pub(super) struct Fetch {
    hit: Hit,
    then: Then,
    /// The video comes too, after the audio.
    with_video: bool,
    /// This is the video alone, for the song at this path.
    video_for: Option<PathBuf>,
    /// The audio's and the video's.
    progress: [Arc<Progress>; 2],
    /// The video's size asked for.
    height: u32,
    cancel: Arc<AtomicBool>,
    rx: Chan<Msg>,
    /// The audio, once it has begun to arrive, and what it is.
    audio: Option<(PathBuf, Info)>,
    /// It is on the playlist; it is all in.
    listed: bool,
    audio_in: bool,
    /// How fast it arrives (bytes a second, audio and video together).
    rate: youtube::direct::Rate,
    speed: Option<f64>,
}

/// How much of a song must be in before it plays while the rest arrives:
/// about 8 s of YouTube's Opus. The rest comes at over a megabyte a second
/// on a slow line (1.6.4, measured), some 60 times faster than it plays.
const START_BYTES: u64 = 128 << 10;

/// A result under the pointer this long is looked at ahead (1.6.4), so Play
/// starts without yt-dlp's few seconds.
const LOOK_AHEAD: std::time::Duration = std::time::Duration::from_millis(350);

#[derive(Default)]
pub(super) struct Yt {
    /// Library shows YouTube in place of the playlist.
    pub(super) open: bool,
    /// A song came in: prune once at the end of this frame's tick, not once
    /// per song (Queue all can bring many cached ones in one frame).
    pub(super) prune_due: bool,
    /// The result under the pointer, and since when.
    hover: Option<(String, Instant)>,
    music: bool,
    query: String,
    searching: Option<Chan<Result<Vec<Hit>, String>>>,
    /// Sign in: the window open (closed by setting the flag), and why it
    /// last failed.
    signing: Option<(Arc<AtomicBool>, Chan<Result<PathBuf, String>>)>,
    sign_failed: Option<String>,
    hits: Vec<Hit>,
    searched: Option<String>,
    error: Option<String>,
    /// Which part, bytes so far, total; cancel; outcome.
    install: Option<(Arc<Mutex<(String, u64, u64)>>, Arc<AtomicBool>, Chan<Result<(), String>>)>,
    installed: Option<bool>,
    versions: Option<Chan<Option<String>>>,
    version_line: Option<String>,
    want_versions: bool,
    fetches: Vec<Fetch>,
    /// Queue all: the songs still to add, fetched one at a time so they
    /// arrive in order.
    waiting: std::collections::VecDeque<Hit>,
    /// Result thumbnails by id (None: could not be had), and the thread
    /// bringing the current search's in.
    thumbs: HashMap<String, Option<egui::TextureHandle>>,
    thumbs_rx: Option<Chan<(String, Option<egui::ColorImage>)>>,
    /// The cache's size, and when it was measured; the thread measuring it
    /// again (a big cache's listing is not done on the UI thread).
    cache_size: Option<(u64, Instant)>,
    cache_size_job: Option<Chan<u64>>,
    /// When a lo-fi search started the rain.
    rain_at: Option<Instant>,
    /// The current song's video and its latest picture, and the song it
    /// was looked for (None: look again).
    pub(super) video: Option<(crate::video::Video, Option<egui::TextureHandle>)>,
    /// When its first picture came, for the fade in.
    pub(super) video_since: Option<Instant>,
    /// Its picture inside any black bars, and what is shown this frame.
    video_content: [f32; 4],
    pub(super) shown: Option<crate::video::Shown>,
    video_checked: Option<Option<PathBuf>>,
    /// A YouTube song's cover being fetched, and the songs already tried.
    cover_job: Option<(PathBuf, Chan<Result<(), String>>)>,
    cover_tried: std::collections::HashSet<PathBuf>,
    /// Where the current song came from, if YouTube.
    pub(super) current: Option<Info>,
    /// Cached songs kept with Save this session.
    saved: std::collections::HashSet<PathBuf>,
    /// A Save in flight: the song, where it came from, and the copy's
    /// result from its thread (the copies never run on the UI thread).
    saving: Option<(PathBuf, Info, Chan<Result<PathBuf, String>>)>,
    /// Results whose audio is cached (they play at once), as of when.
    cached: Option<(std::collections::HashSet<String>, Instant)>,
}

#[cfg(test)]
impl Yt {
    pub(super) fn clear_video_for_test(&mut self) {
        self.video = None;
        self.video_checked = Some(None);
    }
}


/// A lo-fi search, however it is spelt.
fn is_lofi(q: &str) -> bool {
    let q = q.to_lowercase();
    ["lofi", "lo-fi", "lo fi", "ローファイ"].iter().any(|w| q.contains(w))
}

/// How many recent searches are kept.
const RECENT: usize = 8;

/// The music video sizes to choose from: the tallest picture fetched, its
/// name, and what it costs (Rick Astley's 3:33 video: 17, 29, 144 and 342
/// MB from 720p up).
const QUALITIES: [(u32, &str, &str); 5] = [
    (480, "480p", "Smallest download, lightest to show"),
    (720, "720p", "The default: about 5 MB a minute"),
    (1080, "1080p", "Sharp in a window; about twice the download of 720p"),
    (1440, "1440p (2K)", "Sharp full screen on a 1440p screen; about 5 times the download of 1080p. Plays while it downloads on about 6 Mbit/s or more"),
    (2160, "2160p (4K)", "The sharpest; about 12 times the download of 1080p, shown at your screen's size. Plays while it downloads on about 15 Mbit/s or more; slower, it catches up as it arrives"),
];

/// A quality's name, or the height as it is.
fn quality_name(h: u32) -> String {
    QUALITIES.iter().find(|q| q.0 == h).map_or_else(|| format!("{h}p"), |q| q.1.to_string())
}

/// The video every internet user is legally obliged to know.
const RICK: &str = "dQw4w9WgXcQ";

fn fmt_secs(s: f32) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

impl MoosikApp {
    fn yt_tools(&self) -> PathBuf {
        youtube::install::dir(&moosik_dir())
    }

    pub(super) fn yt_downloads(&self) -> PathBuf {
        self.appearance.youtube_dir.clone().unwrap_or_else(youtube::music_dir)
    }

    /// A song or video is still arriving into the cache.
    pub(super) fn youtube_fetching(&self) -> bool {
        !self.shell.yt.fetches.is_empty()
    }

    /// The YouTube part of the settings drawer.
    pub(super) fn youtube_settings_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens) {
        let small = |t: String| RichText::new(t).size(11.5).color(tok.dim);
        ui.label(small(format!("Downloads go to {}", self.yt_downloads().display())));
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Change…").clicked()
                && let Some(d) = rfd::FileDialog::new().set_title("Folder for YouTube downloads").pick_folder()
            {
                self.appearance.youtube_dir = Some(d);
                save_appearance(&moosik_dir(), &self.appearance);
            }
            if self.appearance.youtube_dir.is_some() && ui.small_button(r"Back to Music\Moosik").clicked() {
                self.appearance.youtube_dir = None;
                save_appearance(&moosik_dir(), &self.appearance);
            }
        });
        ui.add_space(6.0);
        let cache = youtube::cache_dir(&moosik_dir());
        let yt = &mut self.shell.yt;
        if let Some(rx) = &yt.cache_size_job
            && let Ok(n) = rx.try_recv()
        {
            yt.cache_size = Some((n, Instant::now()));
            yt.cache_size_job = None;
        }
        // Measured again every 5 s while shown; the last size stays up meanwhile.
        if yt.cache_size_job.is_none() && yt.cache_size.is_none_or(|(_, at)| at.elapsed().as_secs_f32() >= 5.0) {
            let (tx, rx) = std::sync::mpsc::channel();
            let (dir, ctx) = (cache.clone(), ui.ctx().clone());
            let _ = std::thread::Builder::new().name("yt-cache-size".into()).spawn(move || {
                let n = std::fs::read_dir(&dir).map(|rd| rd.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()).unwrap_or(0);
                if tx.send(n).is_ok() {
                    ctx.request_repaint();
                }
            });
            yt.cache_size_job = Some(rx);
        }
        let size = yt.cache_size.map(|(n, _)| n);
        ui.horizontal_wrapped(|ui| {
            let mb = size.map_or_else(|| "…".to_string(), |n| format!("{:.0}", n as f64 / 1e6));
            ui.label(small(format!("Played from YouTube: {mb} MB kept (up to {} MB)", youtube::CACHE_BYTES / 1_000_000)));
            if size.is_some_and(|n| n > 0) && !self.youtube_fetching()
                && ui.small_button("Clear").on_hover_text("Delete played audio not on the playlist").clicked()
            {
                youtube::prune(&cache, &self.youtube_keep(), 0);
                // A measure begun before the clearing would bring the old size back.
                self.shell.yt.cache_size = None;
                self.shell.yt.cache_size_job = None;
            }
        });
        ui.add_space(6.0);
        // Signed in, what needs an account plays too: age-restricted and
        // members-only videos, private playlists, your likes.
        ui.label(small("Sign in (for age-restricted, members-only and private videos, and your own playlists)".into()));
        ui.horizontal_wrapped(|ui| {
            let mut pick: Option<Option<String>> = None;
            if ui.selectable_label(self.appearance.youtube_sign_in.is_none(), "Signed out").clicked() {
                pick = Some(None);
            }
            for (b, name) in youtube::BROWSERS.iter().zip(["Firefox", "Edge", "Chrome", "Brave"]) {
                let on = self.appearance.youtube_sign_in.as_deref() == Some(*b);
                if ui.selectable_label(on, name)
                    .on_hover_ui(|ui| { ui.label(format!("Use the YouTube account you are signed in to in {name}")); })
                    .clicked()
                {
                    pick = Some(Some(b.to_string()));
                }
            }
            let file = self.appearance.youtube_sign_in.as_deref().filter(|s| !youtube::BROWSERS.contains(s));
            if ui.selectable_label(file.is_some(), "cookies.txt…")
                .on_hover_text(file.map_or("A cookies.txt exported from your browser; works whichever browser you use".to_string(), str::to_string))
                .clicked()
                && let Some(f) = rfd::FileDialog::new().set_title("cookies.txt with your YouTube sign-in").add_filter("cookies.txt", &["txt"]).pick_file()
            {
                pick = Some(Some(f.display().to_string()));
            }
            if let Some(p) = pick {
                self.appearance.youtube_sign_in = p.clone();
                youtube::set_sign_in(p);
                save_appearance(&moosik_dir(), &self.appearance);
            }
        });
        if self.appearance.youtube_sign_in.is_some() {
            ui.label(small("Your sign-in stays on this computer: yt-dlp reads it from there for each request and sends it only to YouTube. Chrome and Edge may need closing first; if they still fail, a cookies.txt works. YouTube can limit accounts used this way, so a second account is safer.".into()));
        }
        ui.add_space(6.0);
        ui.label(small("Music videos (also chosen beside Audio + video on the YouTube page)".into()));
        ui.horizontal_wrapped(|ui| {
            let mut changed = false;
            for (h, name, tip) in QUALITIES {
                if ui.selectable_label(self.appearance.video_height == h, name).on_hover_text(tip).clicked() {
                    self.appearance.video_height = h;
                    changed = true;
                }
            }
            ui.end_row();
            ui.label("Keep the last");
            let k = ui.add(egui::DragValue::new(&mut self.appearance.youtube_videos_kept).range(1..=200))
                .on_hover_text("Videos played from YouTube kept on this computer, the latest first; an older one comes back with Get video. Videos you download are not counted.");
            ui.label("videos");
            if k.drag_stopped() || k.lost_focus() || (k.changed() && !k.dragged()) {
                changed = true;
                self.youtube_prune();
            }
            ui.end_row();
            changed |= crate::panels::toggle(ui, &mut self.appearance.video_listen, "Behind Listen").changed();
            changed |= crate::panels::toggle(ui, &mut self.appearance.video_spectrum, "Behind the spectrum").changed();
            ui.end_row();
            let b = ui.add(egui::Slider::new(&mut self.appearance.video_brightness, 0.1..=1.0).text("Brightness").show_value(false));
            // Saved when let go, not on every step of a drag.
            changed |= b.drag_stopped() || (b.changed() && !b.dragged());
            ui.end_row();
            if crate::panels::toggle(ui, &mut self.appearance.video_software, "Decode on the processor")
                .on_hover_text("Leave the graphics card out of it, if videos look wrong; it costs more of the processor")
                .changed()
            {
                changed = true;
                // Opened again the next frame, the other way.
                self.shell.yt.video = None;
                self.shell.yt.video_checked = None;
            }
            if changed {
                save_appearance(&moosik_dir(), &self.appearance);
            }
        });
        ui.add_space(6.0);
        let tools = self.yt_tools();
        self.shell.yt.want_versions = true;
        if youtube::install::installed(&tools) {
            ui.horizontal_wrapped(|ui| {
                ui.label(small(self.shell.yt.version_line.clone().unwrap_or_else(|| "yt-dlp and Deno installed".into())));
                if self.shell.yt.install.is_none() && ui.small_button("Remove").on_hover_text("Delete yt-dlp and Deno from your Moosik folder").clicked() {
                    let _ = std::fs::remove_dir_all(&tools);
                    self.shell.yt.installed = None;
                    self.shell.yt.version_line = None;
                }
            });
        } else {
            ui.label(small("yt-dlp and Deno are not installed; Library → YouTube offers them.".into()));
        }
    }

    /// Moves YouTube work along; called every frame from the shell.
    #[cfg(test)]
    pub(crate) fn yt_probe_state(&self) -> (Option<bool>, bool) {
        (self.shell.yt.installed, self.shell.yt.versions.is_some())
    }

    pub(super) fn tick_youtube(&mut self, ctx: &egui::Context) {
        self.tick_save(ctx);
        // Worked out only when asked for: this runs every frame.
        let tools = || youtube::install::dir(&moosik_dir());
        let yt = &mut self.shell.yt;
        // An idle window does not redraw, so work in flight asks to be looked
        // at again: a fetch can finish while another mode is on screen.
        if yt.searching.is_some() || yt.install.is_some() || yt.versions.is_some() || !yt.fetches.is_empty() {
            ctx.request_repaint_after(std::time::Duration::from_millis(150));
        }
        #[cfg(test)]
        let eager_versions = crate::v163r2_piece3_legacy();
        #[cfg(not(test))]
        let eager_versions = false;
        let check_tools = eager_versions || yt.want_versions || yt.open || yt.install.is_some();
        if check_tools && yt.installed.is_none() {
            yt.installed = Some(youtube::install::installed(&tools()));
        }
        if check_tools && yt.installed == Some(true) && yt.version_line.is_none() && yt.versions.is_none() {
            let (tx, rx) = std::sync::mpsc::channel();
            let t = tools();
            let _ = std::thread::Builder::new().name("yt-versions".into()).spawn(move || {
                let _ = tx.send(youtube::install::versions(&t));
            });
            yt.versions = Some(rx);
        }
        if let Some(rx) = &yt.versions
            && let Ok(v) = rx.try_recv()
        {
            yt.versions = None;
            yt.version_line = Some(v.unwrap_or_else(|| "versions unknown".into()));
        }
        if let Some((_, _, rx)) = &yt.install
            && let Ok(r) = rx.try_recv()
        {
            yt.install = None;
            yt.installed = None;
            yt.version_line = None;
            match r {
                Ok(()) => youtube::OUTDATED.store(false, Ordering::Relaxed),
                Err(e) => yt.error = Some(e),
            }
        }
        if let Some((_, rx)) = &yt.signing
            && let Ok(r) = rx.try_recv()
        {
            yt.signing = None;
            match r {
                Ok(f) => {
                    yt.sign_failed = None;
                    let f = f.display().to_string();
                    youtube::set_sign_in(Some(f.clone()));
                    self.appearance.youtube_sign_in = Some(f);
                    save_appearance(&moosik_dir(), &self.appearance);
                }
                Err(e) if e == "cancelled" => {}
                Err(e) => yt.sign_failed = Some(e),
            }
        }
        if self.shell.yt.signing.is_some() {
            ctx.request_repaint_after(std::time::Duration::from_millis(500));
        }
        let yt = &mut self.shell.yt;
        if let Some(rx) = &yt.searching
            && let Ok(r) = rx.try_recv()
        {
            yt.searching = None;
            match r {
                Ok(h) => {
                    // Thumbnails, one after another, for the ones not seen yet
                    // (about 230 KB each in memory, so a long session starts over).
                    if yt.thumbs.len() > 200 {
                        yt.thumbs.clear();
                    }
                    let ids: Vec<String> = h.iter().map(|h| h.id.clone()).filter(|id| !yt.thumbs.contains_key(id)).collect();
                    let (tx, rx) = std::sync::mpsc::channel();
                    let _ = std::thread::Builder::new().name("yt-thumbs".into()).spawn(move || {
                        for id in ids {
                            let img = youtube::thumbnail(&id).ok().and_then(|b| image::load_from_memory(&b).ok()).map(|i| {
                                let i = i.to_rgba8();
                                egui::ColorImage::from_rgba_unmultiplied([i.width() as usize, i.height() as usize], i.as_raw())
                            });
                            if tx.send((id, img)).is_err() {
                                break;
                            }
                        }
                    });
                    yt.thumbs_rx = Some(rx);
                    yt.hits = h;
                    yt.error = None;
                }
                Err(e) => yt.error = Some(e),
            }
        }
        // Each fetch's news, in the order it came.
        let mut i = 0;
        while i < self.shell.yt.fetches.len() {
            match self.shell.yt.fetches[i].rx.try_recv() {
                Ok(Msg::Arrival(a)) => self.youtube_arrival(i, a),
                Ok(Msg::Done(r)) => {
                    let f = self.shell.yt.fetches.remove(i);
                    self.youtube_done(ctx, f, r);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    self.youtube_list_when_ready(ctx, i);
                    i += 1;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.shell.yt.fetches.remove(i);
                }
            }
        }
        for f in &mut self.shell.yt.fetches {
            let bytes = f.progress.iter().map(|p| p.done.load(Ordering::Relaxed)).sum();
            f.speed = f.rate.note(bytes);
        }
        // The next song waiting is looked at while this one arrives.
        if let Some(next) = self.shell.yt.waiting.front().cloned() {
            self.youtube_look_ahead(&next);
        }
        // Queue all: the next song once the last one's audio is in (cached
        // ones come at once, so several may go in one frame).
        while !self.shell.yt.fetches.iter().any(|f| f.then == Then::Queue && f.video_for.is_none() && !f.audio_in) {
            let Some(hit) = self.shell.yt.waiting.pop_front() else { break };
            self.youtube_fetch(&hit, Then::Queue);
        }
        if std::mem::take(&mut self.shell.yt.prune_due) {
            self.youtube_prune();
        }
    }

    /// A video is in: put it beside its song, where playback looks for it.
    fn youtube_video_arrived(&mut self, file: &std::path::Path, song: &std::path::Path) {
        let dest = song.with_extension("video.webm");
        if file != dest {
            let moved = std::fs::rename(file, &dest).or_else(|_| std::fs::copy(file, &dest).map(|_| ()));
            if let Err(e) = moved {
                self.set_transient(format!("Could not keep the video: {e}"));
                return;
            }
        }
        self.shell.yt.video_checked = None;
    }

    /// A file of fetch `i` has begun or finished arriving.
    fn youtube_arrival(&mut self, i: usize, a: youtube::Arrival) {
        match a {
            youtube::Arrival::Started { file, video: false, info } => {
                // Named from the record while it arrives: the file has no tags.
                if let Err(e) = youtube::store::record(&youtube::store::file(&moosik_dir()), &file, &info) {
                    self.set_transient(format!("Could not remember where {} came from: {e}", info.title));
                }
                self.shell.yt.fetches[i].audio = Some((file, info));
            }
            youtube::Arrival::Started { file, video: true, .. } => {
                // The video for a song kept elsewhere reads as if beside it.
                if let Some(song) = &self.shell.yt.fetches[i].video_for {
                    let beside = song.with_extension("video.webm");
                    if beside != file {
                        youtube::stream::alias(&file, &beside);
                    }
                }
                // Looked for again: it shows while it arrives.
                self.shell.yt.video_checked = None;
            }
            youtube::Arrival::Finished { file, video: false } => {
                let f = &mut self.shell.yt.fetches[i];
                f.audio_in = true;
                if f.listed {
                    self.youtube_audio_in(&file);
                }
            }
            youtube::Arrival::Finished { file, video: true } => {
                let f = &self.shell.yt.fetches[i];
                let (video_for, asked) = (f.video_for.clone(), f.height);
                let song = video_for.clone().or_else(|| f.audio.as_ref().map(|(a, _)| a.clone()));
                if let Some(song) = video_for {
                    self.youtube_video_arrived(&file, &song);
                }
                if let Some(song) = song {
                    self.youtube_note_video(&song, asked);
                }
                self.shell.yt.video_checked = None;
                self.youtube_prune();
            }
        }
    }

    /// A song played while it arrived is all in: its details from the file,
    /// and its analysis can start.
    fn youtube_audio_in(&mut self, file: &std::path::Path) {
        for t in self.playlist.iter_mut().filter(|t| t.path == file) {
            *t = crate::Track::load(file.to_path_buf());
        }
        // Chords, beats and lanes tried before it was all in start again.
        self.shell.chord_ai.forget(file);
        self.spectrum_window.whole_track.forget_lanes(file);
        self.spectrum_window.track_ready(file);
    }

    /// Fetch `i`'s song goes on the playlist (and plays, for Play) once
    /// enough of it is in to play on while the rest arrives.
    fn youtube_list_when_ready(&mut self, ctx: &egui::Context, i: usize) {
        let f = &self.shell.yt.fetches[i];
        if f.listed || f.then == Then::Download {
            return;
        }
        let Some((file, info)) = f.audio.clone() else { return };
        let (d, t) = (f.progress[0].done.load(Ordering::Relaxed), f.progress[0].total.load(Ordering::Relaxed));
        if !f.audio_in && !(youtube::stream::downloading(&file) && t > 0 && d >= t.min(START_BYTES)) {
            return;
        }
        let then = f.then;
        self.shell.yt.fetches[i].listed = true;
        self.youtube_list(ctx, file, info, then);
    }

    /// A fetched song onto the playlist, or played.
    fn youtube_list(&mut self, ctx: &egui::Context, file: PathBuf, info: Info, then: Then) {
        if info.id == RICK && then == Then::Play && self.toy("rickroll") {
            self.found("rickroll");
            self.celebrate(ctx, self.track_accent, false);
            self.set_transient("Never gonna give you up ♪");
        }
        self.youtube_arrived(file, info, then);
    }

    /// A fetch is over.
    fn youtube_done(&mut self, ctx: &egui::Context, f: Fetch, r: Result<youtube::Fetched, String>) {
        let got = match r {
            Err(e) if e == "cancelled" => return,
            Err(e) => {
                let what = if f.video_for.is_some() { " (video)" } else { "" };
                self.set_transient(format!("{}{what}: {e}", f.hit.title));
                return;
            }
            Ok(got) => got,
        };
        if let Some(audio) = got.audio.clone() {
            if f.then == Then::Download {
                if let Some(dest) = self.youtube_arrived(audio, got.info.clone(), Then::Download)
                    && let Some(v) = &got.video
                {
                    match link_or_copy(v, &dest.with_extension("video.webm")) {
                        Ok(_) => self.youtube_note_video(&dest, f.height),
                        Err(e) => self.set_transient(format!("Could not keep the video: {e}")),
                    }
                }
            } else if !f.listed {
                // All in before it was listed (or it could not be played
                // while it arrived).
                self.youtube_list(ctx, audio, got.info.clone(), f.then);
            }
        }
        if (f.with_video || f.video_for.is_some()) && got.video.is_none() {
            self.set_transient(format!("{}: no video Windows can play", got.info.title));
        }
    }

    /// Play the current song's video along with it, if it has one, and
    /// hand over its latest picture. When `occluded` is true, decoding and
    /// frame uploads pause so covered windows spend 0% GPU VideoDecode while
    /// keeping the last uploaded texture intact for taskbar previews.
    pub(crate) fn video_frame(&mut self, ctx: &egui::Context, occluded: bool) -> Option<crate::video::Shown> {
        self.shell.yt.shown = self.video_picture(ctx, occluded);
        self.shell.yt.shown
    }

    fn video_picture(&mut self, ctx: &egui::Context, occluded: bool) -> Option<crate::video::Shown> {
        let song = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone());
        if self.shell.yt.video_checked.as_ref() != Some(&song) {
            let file = song.as_deref().and_then(crate::video::beside);
            if self.shell.yt.video.as_ref().map(|(v, _)| &v.path) != file.as_ref() {
                let software = self.appearance.video_software;
                // No picture larger than the screen is worth handing over.
                let max = ctx.input(|i| i.viewport().monitor_size).map_or([u32::MAX; 2], |m| {
                    let px = m * ctx.pixels_per_point();
                    [px.x.round() as u32, px.y.round() as u32]
                });
                self.shell.yt.video = file.map(|f| (crate::video::Video::open_with(f, software, max), None));
                self.shell.yt.video_content = [0.0, 0.0, 1.0, 1.0];
            }
            if let Some(p) = &song {
                self.youtube_cover_for(p);
            }
            self.shell.yt.current = song.as_deref().and_then(|p| youtube::store::lookup(&youtube::store::file(&moosik_dir()), p));
            self.shell.yt.video_checked = Some(song);
        }
        if let Some((p, rx)) = &self.shell.yt.cover_job
            && let Ok(r) = rx.try_recv()
        {
            let p = p.clone();
            self.shell.yt.cover_job = None;
            if r.is_ok() {
                self.art_cache.forget(&p);
            }
        }
        let pos = self.elapsed();
        let playing = self.play_state == PlayState::Playing;
        if let Some(e) = self.shell.yt.video.as_ref().and_then(|(v, _)| v.failed()) {
            // The VP9 decoder comes with Windows 11 ("VP9 Video Extensions").
            self.set_transient(format!("The music video cannot be shown: {e}"));
            self.shell.yt.video = None;
        }
        // Decoding only while the picture shows: the Library or a fully
        // occluded window hides it, and a fifth of a core + GPU decode for
        // nothing adds up.
        let v = &self.appearance.visual;
        let listen = v.modern && v.mode == UiMode::Listen && (self.shell.theater || self.appearance.video_listen);
        let seen = !occluded && (listen || (self.spectrum_window.open && self.appearance.video_spectrum));
        let (v, tex) = self.shell.yt.video.as_mut()?;
        if seen {
            v.follow(pos);
            if let Some(f) = v.take() {
                self.shell.yt.video_content = f.content;
                let img = v.hand_over(f.image);
                match tex {
                    Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                    None => {
                        *tex = Some(ctx.load_texture("music-video", img, egui::TextureOptions::LINEAR));
                        self.shell.yt.video_since = Some(Instant::now());
                    }
                }
            }
        }
        if (!playing && tex.is_some()) || !seen {
            v.trim_idle_buffers();
        }
        if playing && seen {
            ctx.request_repaint_after(std::time::Duration::from_millis(33));
        }
        let [l, t, r, b] = self.shell.yt.video_content;
        let uv = Rect::from_min_max(Pos2::new(l, t), Pos2::new(r, b));
        tex.as_ref().map(|tx| crate::video::Shown { tex: tx.id(), size: tx.size_vec2() * uv.size(), uv })
    }

    /// A song from YouTube without a picture gets the video's, once.
    fn youtube_cover_for(&mut self, song: &std::path::Path) {
        let yt = &mut self.shell.yt;
        if yt.cover_job.is_some() || yt.cover_tried.contains(song) || youtube::cover_path(song).is_file() {
            return;
        }
        let Some(info) = youtube::store::lookup(&youtube::store::file(&moosik_dir()), song) else { return };
        yt.cover_tried.insert(song.to_path_buf());
        let (tx, rx) = std::sync::mpsc::channel();
        let dest = youtube::cover_path(song);
        let _ = std::thread::Builder::new().name("yt-cover".into()).spawn(move || {
            let r = youtube::cover(&info.id).and_then(|jpg| {
                let tmp = dest.with_extension("part");
                std::fs::write(&tmp, jpg).and_then(|_| std::fs::rename(&tmp, &dest)).map_err(|e| e.to_string())
            });
            let _ = tx.send(r);
        });
        yt.cover_job = Some((song.to_path_buf(), rx));
    }

    /// The current YouTube song's video: how far its fetch has got (0–1),
    /// or None when there is none in flight.
    pub(super) fn current_video_fetch(&self) -> Option<f32> {
        let song = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| &t.path)?;
        let f = self.shell.yt.fetches.iter().find(|f| {
            f.video_for.as_ref() == Some(song) || (f.with_video && f.audio.as_ref().is_some_and(|(a, _)| a == song))
        })?;
        let (d, t) = (f.progress[1].done.load(Ordering::Relaxed), f.progress[1].total.load(Ordering::Relaxed));
        Some(if t > 0 { d as f32 / t as f32 } else { 0.0 })
    }

    /// The current song came from YouTube and is only in the cache, and is
    /// all in: not while it (or its video) still downloads, which would save
    /// a part file or leave the video out, nor while a Save runs.
    pub(super) fn can_save_current(&self) -> bool {
        let Some(song) = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| &t.path) else { return false };
        self.shell.yt.current.is_some()
            && self.shell.yt.saving.is_none()
            && !self.shell.yt.saved.contains(song)
            && song.starts_with(youtube::cache_dir(&moosik_dir()))
            && !youtube::stream::downloading(song)
            && self.current_video_fetch().is_none()
    }

    /// A Save of the current song is copying.
    pub(super) fn saving_current(&self) -> bool {
        let song = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| &t.path);
        self.shell.yt.saving.as_ref().is_some_and(|(s, _, _)| Some(s) == song)
    }

    /// Keep the current cached YouTube song in the downloads folder, with
    /// its video and cover, as Download would have. The copies (a music
    /// video can be hundreds of MB) run on a thread; `tick_save` collects.
    pub(super) fn save_current(&mut self) {
        if !self.can_save_current() {
            return;
        }
        let Some(song) = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone()) else { return };
        let Some(info) = self.shell.yt.current.clone() else { return };
        let folder = self.yt_downloads();
        let (tx, rx) = std::sync::mpsc::channel();
        let (s, i) = (song.clone(), info.clone());
        let spawned = std::thread::Builder::new().name("yt-save".into()).spawn(move || {
            crate::background_thread();
            let r = youtube::keep(&s, &i, &folder).inspect(|dest| {
                if let Some(v) = crate::video::beside(&s)
                    && let Some(ext) = v.extension().and_then(|e| e.to_str())
                {
                    let _ = std::fs::copy(&v, dest.with_extension(format!("video.{ext}")));
                }
            });
            let _ = tx.send(r);
        });
        match spawned {
            Ok(_) => self.shell.yt.saving = Some((song, info, rx)),
            Err(e) => self.set_transient(format!("Could not save {}: {e}", info.title)),
        }
    }

    /// Collect a finished Save.
    fn tick_save(&mut self, ctx: &egui::Context) {
        let Some((_, _, rx)) = &self.shell.yt.saving else { return };
        let r = match rx.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(std::time::Duration::from_millis(150));
                return;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Err("the copy stopped".into()),
        };
        let Some((song, info, _)) = self.shell.yt.saving.take() else { return };
        match r {
            Ok(dest) => {
                let _ = youtube::store::record(&youtube::store::file(&moosik_dir()), &dest, &info);
                self.shell.yt.saved.insert(song);
                let folder = dest.parent().map(|f| f.display().to_string()).unwrap_or_default();
                self.set_transient(format!("Saved {} to {folder}", info.title));
            }
            Err(e) => self.set_transient(format!("Could not save {}: {e}", info.title)),
        }
    }

    /// Fetch the music video for the current song, which came from YouTube.
    pub(super) fn get_current_video(&mut self) {
        let Some(song) = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone()) else { return };
        let Some(info) = self.shell.yt.current.clone() else { return };
        let hit = Hit { music: info.url.contains("music.youtube.com"), id: info.id, title: info.title, channel: Some(info.artist), duration: info.duration };
        if self.shell.yt.fetches.iter().any(|f| f.hit.id == hit.id) {
            return;
        }
        self.youtube_start(&hit, Then::Queue, false, Some(song));
    }

    /// The cached files to keep: the playlist's songs, their videos, covers
    /// and saved lyrics.
    /// Trim the cache: audio to its budget, videos to the latest few (the
    /// playing song's spared).
    fn youtube_prune(&mut self) {
        let dir = youtube::cache_dir(&moosik_dir());
        let gone = youtube::prune(&dir, &self.youtube_keep(), youtube::CACHE_BYTES);
        // Their records go too (downloads live outside the cache and stay).
        if let Err(e) = youtube::store::forget(&youtube::store::file(&moosik_dir()), &gone) {
            crate::mlog!("yt      records not saved: {e}");
        }
        let n = self.appearance.youtube_videos_kept as usize;
        let song = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone());
        let playing: Vec<PathBuf> = song.iter().map(|p| p.with_extension("video.webm")).collect();
        youtube::prune_videos(&dir, &playing, n);
        // Analyses keep to the same count as videos, and go with their song.
        let forget: Vec<PathBuf> = gone.into_iter().chain(youtube::songs_past(&dir, n)).filter(|p| Some(p) != song.as_ref()).collect();
        self.youtube_forget_analyses(&forget);
    }

    /// Let go every analysis of these YouTube songs. Shown or pinned ones stay.
    pub(super) fn youtube_forget_analyses(&mut self, songs: &[PathBuf]) {
        if songs.is_empty() {
            return;
        }
        let Some(st) = self.spectrum_window.analyzer.store() else { return };
        let Ok(stems) = st.stems() else { return };
        let prefixes: Vec<String> = songs.iter().map(|p| format!("{}_", crate::spectrum::store::path_prefix(p))).collect();
        for stem in stems.iter().filter(|s| prefixes.iter().any(|p| s.starts_with(p))) {
            let r = st.evict_stem(stem);
            if r.heads_removed > 0 {
                crate::mlog!("yt      analysis {stem} let go");
            }
        }
    }

    pub(super) fn youtube_keep(&self) -> Vec<PathBuf> {
        self.playlist.iter().flat_map(|t| [t.path.clone(), t.path.with_extension("video.webm"), youtube::cover_path(&t.path), t.path.with_extension("lrc")]).collect()
    }

    /// Where the audio went (to play or keep), or None if it went nowhere.
    fn youtube_arrived(&mut self, file: PathBuf, info: Info, then: Then) -> Option<PathBuf> {
        let records = youtube::store::file(&moosik_dir());
        let (path, note) = match then {
            Then::Download => match youtube::keep(&file, &info, &self.yt_downloads()) {
                Ok(p) => (p, "Downloaded"),
                Err(e) => {
                    self.set_transient(format!("Could not save {}: {e}", info.title));
                    return None;
                }
            },
            _ => (file, ""),
        };
        if let Err(e) = youtube::store::record(&records, &path, &info) {
            self.set_transient(format!("Could not remember where {} came from: {e}", info.title));
        }
        self.youtube_cover_for(&path);
        match then {
            Then::Download => self.set_transient(format!("{note} {} to {}", info.title, self.yt_downloads().display())),
            Then::Queue | Then::Play => {
                let mut t = crate::Track::load(path.clone());
                // Still arriving, it has no length of its own yet.
                if t.duration.is_none() {
                    t.duration = info.duration.map(std::time::Duration::from_secs_f32);
                }
                self.forget_queue_undo();
                self.playlist.push(t);
                if then == Then::Play {
                    self.play_index(self.playlist.len() - 1);
                }
            }
        }
        self.shell.yt.prune_due = true;
        Some(path)
    }

    /// "More like this": YouTube's mix from a result, as the new results.
    fn youtube_radio(&mut self, hit: &Hit) {
        if self.shell.yt.searching.is_some() {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (tools, h) = (self.yt_tools(), hit.clone());
        let _ = std::thread::Builder::new().name("yt-radio".into()).spawn(move || {
            let _ = tx.send(youtube::radio(&tools, &h.id, h.music));
        });
        let yt = &mut self.shell.yt;
        yt.searching = Some(rx);
        yt.searched = Some(format!("Radio: {}", hit.title));
        yt.error = None;
    }

    fn youtube_search(&mut self) {
        let yt = &mut self.shell.yt;
        let q = yt.query.trim().to_string();
        if q.is_empty() || yt.searching.is_some() {
            return;
        }
        // Remembered, newest first, links aside.
        if !q.contains("youtu") {
            let recent = &mut self.appearance.youtube_recent;
            recent.retain(|r| !r.eq_ignore_ascii_case(&q));
            recent.insert(0, q.clone());
            recent.truncate(RECENT);
            save_appearance(&moosik_dir(), &self.appearance);
        }
        let (tx, rx) = std::sync::mpsc::channel();
        let (tools, music) = (self.yt_tools(), self.shell.yt.music);
        let qq = q.clone();
        let _ = std::thread::Builder::new().name("yt-search".into()).spawn(move || {
            let _ = tx.send(youtube::search(&tools, &qq, music));
        });
        if is_lofi(&q) && self.toy("lofi_rain") {
            self.found("lofi_rain");
            self.shell.yt.rain_at = Some(Instant::now());
        }
        let yt = &mut self.shell.yt;
        yt.searching = Some(rx);
        yt.searched = Some(q);
        yt.error = None;
    }

    pub(crate) fn youtube_fetch(&mut self, hit: &Hit, then: Then) {
        if self.shell.yt.fetches.iter().any(|f| f.hit.id == hit.id) {
            return;
        }
        let with_video = self.appearance.youtube_video;
        // Played before and still cached: no need to ask YouTube again.
        let m = moosik_dir();
        if let Some(file) = youtube::cached(&youtube::cache_dir(&m), &hit.id)
            && let Some(info) = youtube::store::lookup(&youtube::store::file(&m), &file)
        {
            // A kept video smaller than now asked for makes way for a new
            // one (before the song plays and opens it).
            if with_video
                && !self.youtube_video_enough(&file)
                && let Some(v) = crate::video::beside(&file)
            {
                let _ = std::fs::remove_file(v);
            }
            if let Some(song) = self.youtube_arrived(file, info, then)
                && with_video
            {
                self.youtube_then_video(hit, then, song);
            }
            return;
        }
        self.youtube_start(hit, then, with_video, None);
    }

    /// The video for a song just in: from the cache if it is there, else
    /// fetched; nothing if the song has it already.
    fn youtube_then_video(&mut self, hit: &Hit, then: Then, song: PathBuf) {
        if self.youtube_video_enough(&song) {
            return;
        }
        // Smaller than asked for: a new one in its place.
        if let Some(v) = crate::video::beside(&song) {
            let _ = std::fs::remove_file(v);
        }
        let cached = youtube::cache_dir(&moosik_dir()).join(format!("{}.video.webm", hit.id));
        let want = self.appearance.video_height;
        if cached.is_file() && crate::video::webm_height(&cached).is_some_and(|h| h >= want) {
            // Copied: the cached song it belongs to may still want it.
            match link_or_copy(&cached, &song.with_extension("video.webm")) {
                Ok(_) => self.shell.yt.video_checked = None,
                Err(e) => self.set_transient(format!("Could not keep the video: {e}")),
            }
        } else {
            self.youtube_start(hit, then, false, Some(song));
        }
    }

    /// The song has its video, as tall as now asked for (or as YouTube had
    /// when it was asked for at least that), or one of the user's own.
    fn youtube_video_enough(&self, song: &std::path::Path) -> bool {
        let Some(v) = crate::video::beside(song) else { return false };
        let asked = youtube::store::lookup(&youtube::store::file(&moosik_dir()), song).and_then(|i| i.video_asked);
        asked.or_else(|| crate::video::webm_height(&v)).is_none_or(|h| h >= self.appearance.video_height)
    }

    /// Remember the size `song`'s video was asked for.
    fn youtube_note_video(&self, song: &std::path::Path, asked: u32) {
        let records = youtube::store::file(&moosik_dir());
        if let Some(mut i) = youtube::store::lookup(&records, song) {
            i.video_asked = Some(asked);
            let _ = youtube::store::record(&records, song, &i);
        }
    }

    /// Look at `hit` ahead, as Play would fetch it now.
    fn youtube_look_ahead(&self, hit: &Hit) {
        if self.shell.yt.installed != Some(true) {
            return;
        }
        let video = self.appearance.youtube_video.then_some(self.appearance.video_height);
        youtube::direct::prefetch(&self.yt_tools(), youtube::direct::Key { id: hit.id.clone(), music: hit.music, audio: true, video });
    }

    /// Start fetching a result's audio (and with `with_video` its video,
    /// in the same run), or with `video_for` the video alone, for the song
    /// already at that path.
    fn youtube_start(&mut self, hit: &Hit, then: Then, with_video: bool, video_for: Option<PathBuf>) {
        let audio = video_for.is_none();
        let height = self.appearance.video_height;
        let video = (with_video || !audio).then_some(height);
        let (tx, rx) = std::sync::mpsc::channel();
        let progress = [Arc::new(Progress::default()), Arc::new(Progress::default())];
        let cancel = Arc::new(AtomicBool::new(false));
        let (tools, dir) = (self.yt_tools(), youtube::cache_dir(&moosik_dir()));
        let (p, c, h) = (progress.clone(), cancel.clone(), hit.clone());
        let _ = std::thread::Builder::new().name("yt-fetch".into()).spawn(move || {
            let news = tx.clone();
            let r = youtube::fetch(&tools, &h.id, h.music, audio, video, &dir, &c, [&p[0], &p[1]], &mut |a| {
                let _ = news.send(Msg::Arrival(a));
            });
            let _ = tx.send(Msg::Done(r));
        });
        self.shell.yt.fetches.push(Fetch { hit: hit.clone(), then, with_video, video_for, progress, height, cancel, rx, audio: None, listed: false,
            audio_in: false, rate: Default::default(), speed: None });
    }

    /// How far an install or update is: which of the two downloads, its
    /// megabytes, and Cancel.
    fn youtube_install_bar(&self, ui: &mut egui::Ui, width: f32, size: f32) {
        let Some((state, cancel, _)) = &self.shell.yt.install else { return };
        let (what, d, t) = state.lock().map(|g| g.clone()).unwrap_or_default();
        let q = if t > 0 { d as f32 / t as f32 } else { 0.0 };
        let step = match what.as_str() { "yt-dlp" => " (1 of 2)", "Deno" => " (2 of 2)", _ => "" };
        let text = if what.is_empty() {
            "Starting…".to_string()
        } else if t > 0 && d >= t {
            format!("{what}{step}: unpacking…")
        } else {
            format!("{what}{step} {:.1} / {:.1} MB", d as f32 / 1e6, t as f32 / 1e6)
        };
        ui.horizontal(|ui| {
            ui.add(egui::ProgressBar::new(q).desired_width(width).text(RichText::new(text).size(size)));
            if ui.small_button("Cancel").clicked() {
                cancel.store(true, Ordering::Relaxed);
            }
        });
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
    }

    /// An orange bar across the top of the window while yt-dlp cannot read
    /// YouTube: nothing from YouTube plays until it is updated.
    pub(super) fn youtube_outdated_banner(&mut self, ctx: &egui::Context) {
        if !youtube::OUTDATED.load(Ordering::Relaxed) {
            return;
        }
        let orange = Color32::from_rgb(0xe0, 0x7a, 0x10);
        let frame = egui::Frame::NONE.fill(orange).inner_margin(Margin::symmetric(20, 10));
        egui::TopBottomPanel::top("yt_outdated").frame(frame).show_separator_line(false).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("⚠  yt-dlp needs updating").size(16.0).strong().color(Color32::WHITE));
                ui.label(RichText::new("YouTube changed, so YouTube songs and videos can't download until it is updated.").size(13.0).color(Color32::WHITE));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if self.shell.yt.install.is_some() {
                        self.youtube_install_bar(ui, 280.0, 12.0);
                    } else if ui.add(egui::Button::new(RichText::new("Update now").size(14.0).strong().color(orange)).fill(Color32::WHITE)).clicked() {
                        self.youtube_install();
                    }
                });
            });
        });
    }

    fn youtube_install(&mut self) {
        let (tx, rx) = std::sync::mpsc::channel();
        let state = Arc::new(Mutex::new((String::new(), 0u64, 0u64)));
        let cancel = Arc::new(AtomicBool::new(false));
        let (s, c, dir) = (state.clone(), cancel.clone(), self.yt_tools());
        let _ = std::thread::Builder::new().name("yt-install".into()).spawn(move || {
            let mut report = |what: &str, done: u64, total: u64| {
                if let Ok(mut g) = s.lock() {
                    *g = (what.to_string(), done, total);
                }
            };
            let _ = tx.send(youtube::install::install(&dir, &c, &mut report));
        });
        self.shell.yt.install = Some((state, cancel, rx));
        self.shell.yt.error = None;
    }

    /// The YouTube view, in the Library's list area.
    pub(super) fn youtube_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        if let Some(rx) = self.shell.yt.thumbs_rx.take() {
            loop {
                match rx.try_recv() {
                    Ok((id, img)) => {
                        let tex = img.map(|i| ui.ctx().load_texture(format!("yt:{id}"), i, egui::TextureOptions::LINEAR));
                        self.shell.yt.thumbs.insert(id, tex);
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {
                        ui.ctx().request_repaint_after(std::time::Duration::from_millis(150));
                        self.shell.yt.thumbs_rx = Some(rx);
                        break;
                    }
                    // All in: nothing more to wait for.
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                }
            }
        }
        // Lo-fi: a little rain for six seconds.
        if let Some(at) = self.shell.yt.rain_at {
            let t = at.elapsed().as_secs_f32();
            if t > 6.0 {
                self.shell.yt.rain_at = None;
            } else {
                ui.ctx().request_repaint();
                let area = ui.max_rect();
                let p = ui.ctx().layer_painter(LayerId::new(egui::Order::Foreground, Id::new("yt_rain")));
                let fade = (t.min(1.0) * (6.0 - t).min(1.0)).clamp(0.0, 1.0);
                for k in 0..48 {
                    let seed = (k as f32 * 0.6180339).fract();
                    let x = area.left() + area.width() * seed;
                    let y = area.top() + ((t * 0.9 + seed * 3.7).fract()) * area.height();
                    let c = with_alpha(accent, 0.35 * fade);
                    p.line_segment([Pos2::new(x, y), Pos2::new(x - 3.0, y + 12.0)], Stroke::new(1.2, c));
                }
            }
        }
        ui.horizontal(|ui| {
            ui.label(RichText::new("YouTube").size(16.0).strong().color(tok.ink));
            ui.add_space(10.0);
            for (music, label) in [(false, "Videos"), (true, "Music")] {
                if ui.selectable_label(self.shell.yt.music == music, label)
                    .on_hover_text(if music { "YouTube Music: songs" } else { "YouTube: everything" }).clicked()
                    && self.shell.yt.music != music
                {
                    self.shell.yt.music = music;
                    self.shell.yt.hits.clear();
                    self.shell.yt.searched = None;
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                self.youtube_sign_in_button(ui, tok, accent);
                ui.add_space(8.0);
                // The video's size, where the video is chosen.
                if self.appearance.youtube_video {
                    let mut h = self.appearance.video_height;
                    egui::ComboBox::new("yt_quality", "Video size")
                        .selected_text(quality_name(h))
                        .show_ui(ui, |ui| {
                            for (q, name, tip) in QUALITIES {
                                ui.selectable_value(&mut h, q, name).on_hover_text(tip);
                            }
                        })
                        .response
                        .on_hover_text("The music video's size, for what you fetch next");
                    if h != self.appearance.video_height {
                        self.appearance.video_height = h;
                        save_appearance(&moosik_dir(), &self.appearance);
                    }
                }
                for (video, label, tip) in [(true, "Audio + video", "Also bring the music video, to play behind Listen and the spectrum"),
                    (false, "Audio", "Only the audio")] {
                    if ui.selectable_label(self.appearance.youtube_video == video, label).on_hover_text(tip).clicked()
                        && self.appearance.youtube_video != video
                    {
                        self.appearance.youtube_video = video;
                        save_appearance(&moosik_dir(), &self.appearance);
                    }
                }
            });
        });
        ui.add_space(8.0);
        if let Some(e) = self.shell.yt.sign_failed.clone() {
            let mut close = false;
            egui::Frame::NONE.fill(tok.chip).corner_radius(10).inner_margin(Margin::same(12)).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new("Not signed in").size(13.0).strong().color(tok.ink));
                ui.label(RichText::new(e).size(11.5).color(tok.dim));
                ui.label(RichText::new("Sign in opens a window of Chrome, Brave, Edge, Vivaldi or Chromium, whichever is here; without one, a cookies.txt exported from any browser works.").size(11.0).color(tok.faint));
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Try again").clicked() {
                        self.youtube_sign_in_window();
                    }
                    if ui.small_button("Use a cookies.txt…").clicked()
                        && let Some(f) = rfd::FileDialog::new().set_title("cookies.txt with your YouTube sign-in").add_filter("cookies.txt", &["txt"]).pick_file()
                    {
                        let f = f.display().to_string();
                        youtube::set_sign_in(Some(f.clone()));
                        self.appearance.youtube_sign_in = Some(f);
                        save_appearance(&moosik_dir(), &self.appearance);
                        close = true;
                    }
                    close |= ui.small_button("Close").clicked();
                });
            });
            if close {
                self.shell.yt.sign_failed = None;
            }
            ui.add_space(8.0);
        }
        self.shell.yt.want_versions = true;
        if self.shell.yt.installed.is_none() {
            let tools = self.yt_tools();
            self.shell.yt.installed = Some(youtube::install::installed(&tools));
        }
        if self.shell.yt.installed != Some(true) {
            self.youtube_setup(ui, tok, accent);
            return;
        }
        let edit = ui.add(egui::TextEdit::singleline(&mut self.shell.yt.query).id(egui::Id::new("shell_yt_search"))
            .hint_text(if self.shell.yt.music { "Search YouTube Music songs…" } else { "Search YouTube…" })
            .desired_width(f32::INFINITY));
        if edit.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            self.youtube_search();
        }
        // An empty box offers the recent searches.
        if self.shell.yt.query.trim().is_empty() && !self.appearance.youtube_recent.is_empty() {
            ui.add_space(4.0);
            let mut pick = None;
            let mut clear = false;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Recent").size(11.0).color(tok.dim));
                for q in &self.appearance.youtube_recent {
                    let short: String = if q.chars().count() > 28 { q.chars().take(27).chain(['…']).collect() } else { q.clone() };
                    if ui.small_button(short).on_hover_text(q.as_str()).clicked() {
                        pick = Some(q.clone());
                    }
                }
                clear = ui.small_button("Clear").on_hover_text("Forget the recent searches").clicked();
            });
            if let Some(q) = pick {
                self.shell.yt.query = q;
                self.youtube_search();
            } else if clear {
                self.clear_youtube_recent();
            }
        }
        ui.add_space(6.0);
        let small = 11.5;
        let skel = self.appearance.visual.skeletons;
        let glow = super::skeleton::glow(ui.visuals().dark_mode);
        if self.shell.yt.searching.is_some() {
            ui.label(RichText::new("Searching…").size(small).color(tok.dim));
            // Rows in waiting, the shape of what is coming.
            if skel && self.shell.yt.hits.is_empty() {
                let ph = super::skeleton::phase(ui.ctx(), self.skeleton_motion());
                for k in 0..((ui.available_height() / 44.0) as usize).clamp(1, 8) {
                    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 44.0), Sense::hover());
                    super::skeleton::result_row(ui.painter(), r, Vec2::new(64.0, 36.0), tok.chip, glow, ph, k);
                }
            }
        } else if let Some(e) = &self.shell.yt.error {
            ui.label(RichText::new(e.as_str()).size(small).color(Color32::from_rgb(220, 110, 110)));
        } else if self.shell.yt.searched.is_some() && self.shell.yt.hits.is_empty() {
            if skel {
                let mut clear = false;
                ui.vertical_centered(|ui| {
                    ui.add_space(24.0);
                    super::skeleton::empty_state(ui, super::skeleton::Picture::Search, "Nothing found", tok.dim, accent);
                    ui.label(RichText::new("Try fewer or other words.").size(12.0).color(tok.faint));
                    ui.add_space(8.0);
                    clear = ui.button("Clear the search").clicked();
                });
                if clear {
                    self.shell.yt.query.clear();
                    self.shell.yt.searched = None;
                    ui.memory_mut(|m| m.request_focus(egui::Id::new("shell_yt_search")));
                }
            } else {
                ui.label(RichText::new("Nothing found.").size(small).color(tok.dim));
            }
        }
        // Signed in: your own lists, a click away.
        if youtube::signed_in() && self.shell.yt.query.trim().is_empty() {
            let mut pick = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Yours").size(11.0).color(tok.dim));
                for (label, url) in [("Liked videos", "https://www.youtube.com/playlist?list=LL"),
                    ("Liked music", "https://music.youtube.com/playlist?list=LM"),
                    ("Watch later", "https://www.youtube.com/playlist?list=WL")] {
                    if ui.small_button(label).clicked() {
                        pick = Some(url);
                    }
                }
            });
            if let Some(url) = pick {
                self.shell.yt.query = url.into();
                self.youtube_search();
            }
            ui.add_space(4.0);
        }
        // A playlist, an album or a radio: all of it at once.
        let radio = self.shell.yt.searched.as_deref().and_then(|s| s.strip_prefix("Radio: ")).map(str::to_string);
        let list = radio.is_some() || self.shell.yt.searched.as_deref().is_some_and(|q| youtube::parse_list(q).is_some());
        if list && self.shell.yt.hits.len() > 1 && self.shell.yt.searching.is_none() {
            ui.horizontal(|ui| {
                if let Some(title) = &radio {
                    ui.label(RichText::new(format!("Radio: {title}")).size(12.0).color(tok.ink));
                }
                let left = self.shell.yt.waiting.len();
                if left > 0 {
                    ui.label(RichText::new(format!("Adding the rest: {left} to go")).size(small).color(tok.dim));
                    if ui.small_button("Stop").on_hover_text("Add no more; what is in stays").clicked() {
                        self.shell.yt.waiting.clear();
                    }
                } else if ui.small_button(format!("Queue all {}", self.shell.yt.hits.len())).on_hover_text("Add every song to the end of the queue, in order").clicked() {
                    self.shell.yt.waiting = self.shell.yt.hits.iter().cloned().collect();
                }
            });
            ui.add_space(4.0);
        }
        let footer = 26.0;
        // What is cached, looked at again every few seconds (a fetch adds
        // to it, the cache trim takes away).
        if self.shell.yt.cached.as_ref().is_none_or(|(_, at)| at.elapsed().as_secs_f32() > 3.0) {
            self.shell.yt.cached = Some((youtube::cached_ids(&youtube::cache_dir(&moosik_dir())), Instant::now()));
        }
        let ready = self.shell.yt.cached.as_ref().map(|(c, _)| c);
        let mut act: Option<(Hit, Option<Then>)> = None;
        let mut radio: Option<Hit> = None;
        let mut under: Option<Hit> = None;
        let motion = self.skeleton_motion();
        let mut shimmer: Option<Option<f32>> = None;
        egui::ScrollArea::vertical().id_salt("yt_hits").auto_shrink([false, false])
            .max_height((ui.available_height() - footer).max(40.0)).show(ui, |ui| {
                for hit in &self.shell.yt.hits {
                    let fetch = self.shell.yt.fetches.iter().find(|f| f.hit.id == hit.id);
                    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 44.0), Sense::hover());
                    let hovered = ui.rect_contains_pointer(r);
                    if hovered {
                        ui.painter().rect_filled(r, 8, tok.chip);
                        if fetch.is_none() && !ready.is_some_and(|s| s.contains(&hit.id)) {
                            under = Some(hit.clone());
                        }
                    }
                    let buttons = 4.0 * 62.0;
                    let thumb = Rect::from_min_size(r.left_top() + Vec2::new(6.0, 4.0), Vec2::new(64.0, 36.0));
                    match self.shell.yt.thumbs.get(&hit.id) {
                        Some(Some(t)) => {
                            egui::Image::new(t).corner_radius(4).paint_at(ui, thumb);
                        }
                        // Not fetched yet: a shimmer in its place.
                        None if skel && self.shell.yt.thumbs_rx.is_some() && ui.is_rect_visible(thumb) => {
                            let ph = *shimmer.get_or_insert_with(|| super::skeleton::phase(ui.ctx(), motion));
                            super::skeleton::bar(ui.painter(), thumb, 4, tok.chip, glow, ph);
                        }
                        _ => {
                            ui.painter().rect_filled(thumb, 4, tok.chip);
                        }
                    }
                    let tx = 78.0;
                    let text_w = (r.width() - buttons - tx - 10.0).max(60.0);
                    let mut job = egui::text::LayoutJob::simple_singleline(hit.title.clone(), crate::name_font(&hit.title, 13.5), tok.ink);
                    job.wrap = egui::text::TextWrapping::truncate_at_width(text_w);
                    let g = ui.fonts(|f| f.layout_job(job));
                    ui.painter().galley(r.left_top() + Vec2::new(tx, 6.0), g, tok.ink);
                    let sub = match (&hit.channel, hit.duration) {
                        (Some(ch), Some(d)) => format!("{ch} · {}", fmt_secs(d)),
                        (Some(ch), None) => ch.clone(),
                        (None, Some(d)) => fmt_secs(d),
                        (None, None) => String::new(),
                    };
                    let sr = ui.painter().text(r.left_top() + Vec2::new(tx, 26.0), egui::Align2::LEFT_TOP, sub, egui::FontId::proportional(11.0), tok.dim);
                    if ready.is_some_and(|s| s.contains(&hit.id)) {
                        ui.painter().text(sr.right_top() + Vec2::new(8.0, 0.0), egui::Align2::LEFT_TOP, "ready", egui::FontId::proportional(11.0), accent);
                    }
                    let mut bui = ui.new_child(egui::UiBuilder::new().max_rect(Rect::from_min_max(Pos2::new(r.right() - buttons - 8.0, r.top()), r.max))
                        .layout(egui::Layout::right_to_left(egui::Align::Center)));
                    let waiting = self.shell.yt.waiting.iter().any(|h| h.id == hit.id);
                    if waiting && fetch.is_none() {
                        bui.label(RichText::new("waiting…").size(10.5).color(tok.dim));
                        continue;
                    }
                    match fetch {
                        Some(f) => {
                            if bui.small_button("Cancel").clicked() {
                                act = Some((hit.clone(), None));
                            }
                            // The audio first; then, while it plays, the video.
                            let video = f.video_for.is_some() || f.audio_in;
                            let p = &f.progress[video as usize];
                            let (d, t) = (p.done.load(Ordering::Relaxed), p.total.load(Ordering::Relaxed));
                            let q = if t > 0 { d as f32 / t as f32 } else { 0.0 };
                            let what = match f.then {
                                _ if video => "Video",
                                Then::Play if f.listed => "Playing",
                                Then::Play => "Loading",
                                Then::Queue => "Adding",
                                Then::Download => "Downloading",
                            };
                            let label = match f.speed {
                                Some(s) if q < 1.0 => format!("{what} · {}", speed_text(s)),
                                _ => what.to_string(),
                            };
                            bui.add(egui::ProgressBar::new(q).desired_width(140.0).text(RichText::new(label).size(10.5)));
                        }
                        None => {
                            if bui.small_button("Radio").on_hover_text("More like this: YouTube's mix from this one").clicked() {
                                radio = Some(hit.clone());
                            }
                            for (label, tip, then) in [("Download", "Save to your Music folder", Then::Download),
                                ("Queue", "Add to the end of the queue", Then::Queue), ("Play", "Play now", Then::Play)] {
                                if bui.small_button(label).on_hover_text(tip).clicked() {
                                    act = Some((hit.clone(), Some(then)));
                                }
                            }
                        }
                    }
                }
            });
        match (under, &self.shell.yt.hover) {
            (Some(h), Some((id, since))) if *id == h.id => {
                if since.elapsed() >= LOOK_AHEAD {
                    self.youtube_look_ahead(&h);
                } else {
                    ui.ctx().request_repaint_after(LOOK_AHEAD.saturating_sub(since.elapsed()));
                }
            }
            (Some(h), _) => {
                self.shell.yt.hover = Some((h.id, Instant::now()));
                ui.ctx().request_repaint_after(LOOK_AHEAD);
            }
            (None, _) => self.shell.yt.hover = None,
        }
        if let Some(h) = radio {
            self.youtube_radio(&h);
        }
        match act {
            Some((hit, Some(then))) => self.youtube_fetch(&hit, then),
            Some((hit, None)) => {
                if let Some(f) = self.shell.yt.fetches.iter().find(|f| f.hit.id == hit.id) {
                    f.cancel.store(true, Ordering::Relaxed);
                }
            }
            None => {}
        }
        // Footer: versions, update, where downloads go.
        ui.horizontal(|ui| {
            let line = self.shell.yt.version_line.clone().unwrap_or_else(|| "…".into());
            ui.label(RichText::new(line).size(10.5).color(tok.faint));
            if self.shell.yt.install.is_some() {
                self.youtube_install_bar(ui, 200.0, 10.5);
            } else if ui.small_button("Update").on_hover_text("Get the latest yt-dlp and Deno (YouTube changes often break older yt-dlp)").clicked() {
                self.youtube_install();
            }
            if ui.small_button("Downloads folder").on_hover_text(self.yt_downloads().display().to_string()).clicked() {
                let d = self.yt_downloads();
                let _ = std::fs::create_dir_all(&d);
                #[cfg(windows)]
                let _ = std::process::Command::new("explorer").arg(&d).spawn();
            }
        });
        let _ = accent;
    }

    /// Sign in / Signing in… / signed in (with Sign out on its menu), in the
    /// YouTube view's header.
    fn youtube_sign_in_button(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        if self.shell.yt.installed != Some(true) {
            return;
        }
        if let Some((cancel, _)) = &self.shell.yt.signing {
            if ui.small_button("Cancel").on_hover_text("Close the sign-in window").clicked() {
                cancel.store(true, Ordering::Relaxed);
            }
            ui.label(RichText::new("Sign in in the window that opened…").size(11.5).color(tok.dim));
            return;
        }
        match self.appearance.youtube_sign_in.clone() {
            Some(s) => {
                let own = youtube::window::cookies_file(&self.yt_tools());
                let via = match s.as_str() {
                    "firefox" => "Firefox", "edge" => "Edge", "chrome" => "Chrome", "brave" => "Brave",
                    _ if std::path::Path::new(&s) == own => "Moosik's sign-in window",
                    _ => "cookies.txt",
                };
                let r = ui.add(egui::Button::new(RichText::new("● Signed in").size(11.5).color(accent)).frame(false))
                    .on_hover_ui(|ui| { ui.label(format!("Through {via}. Click to sign out")); });
                if r.clicked() {
                    if std::path::Path::new(&s) == own {
                        youtube::window::sign_out(&self.yt_tools());
                    }
                    self.appearance.youtube_sign_in = None;
                    youtube::set_sign_in(None);
                    save_appearance(&moosik_dir(), &self.appearance);
                }
            }
            None => {
                if ui.button("Sign in").on_hover_text("Sign in to YouTube in a window of its own: age-restricted, members-only and private videos, your playlists and likes").clicked() {
                    self.youtube_sign_in_window();
                }
            }
        }
    }

    /// Open the sign-in window; its thread waits for the account.
    fn youtube_sign_in_window(&mut self) {
        let (tx, rx) = std::sync::mpsc::channel();
        let cancel = Arc::new(AtomicBool::new(false));
        let (tools, c) = (self.yt_tools(), cancel.clone());
        let _ = std::thread::Builder::new().name("yt-sign-in".into()).spawn(move || {
            let _ = tx.send(youtube::window::sign_in(&tools, &c));
        });
        self.shell.yt.signing = Some((cancel, rx));
        self.shell.yt.sign_failed = None;
    }

    /// Before the components are there: what they are, what they cost, and
    /// what using them means.
    fn youtube_setup(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        let body = |ui: &mut egui::Ui, t: &str| {
            ui.label(RichText::new(t).size(12.5).color(tok.dim));
        };
        egui::Frame::NONE.fill(tok.chip).corner_radius(12).inner_margin(Margin::same(16)).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new("Play and download from YouTube").size(15.0).strong().color(tok.ink));
            ui.add_space(6.0);
            body(ui, "Moosik uses two programs for this, which it downloads only if you ask: yt-dlp, which talks to YouTube, and Deno, the JavaScript runtime yt-dlp needs for it. Both come from their projects' GitHub releases and are checked against the checksums those releases publish.");
            ui.add_space(4.0);
            body(ui, &format!("About {} MB to download, {} MB on disk, kept in your Moosik folder. yt-dlp is in the public domain (Unlicense); Deno is MIT-licensed. Neither is part of Moosik.",
                youtube::install::ABOUT_DOWNLOAD_MB, youtube::install::ABOUT_DISK_MB));
            ui.add_space(4.0);
            body(ui, "Audio stays as YouTube delivers it (Opus or AAC) and is marked lossy. YouTube's terms limit downloading: use this for what you have the right to play or keep. Nothing behind a paywall or DRM is available.");
            ui.add_space(10.0);
            match &self.shell.yt.install {
                Some(_) => self.youtube_install_bar(ui, 260.0, 11.0),
                None => {
                    if ui.add(egui::Button::new(RichText::new(format!("Get yt-dlp and Deno ({} MB)", youtube::install::ABOUT_DOWNLOAD_MB)).color(accent))).clicked() {
                        self.youtube_install();
                    }
                }
            }
            if let Some(e) = &self.shell.yt.error {
                ui.add_space(6.0);
                ui.label(RichText::new(e.as_str()).size(11.5).color(Color32::from_rgb(220, 110, 110)));
            }
        });
    }

    /// The Sources part of the Library sidebar.
    pub(super) fn sources_sidebar(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        ui.add_space(10.0);
        ui.label(RichText::new("SOURCES").size(11.0).strong().color(tok.dim).extra_letter_spacing(0.8));
        ui.add_space(6.0);
        let active = self.shell.yt.open;
        let (r, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 34.0), Sense::click());
        resp.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, active, "YouTube"));
        let fill = if active { with_alpha(accent, 0.2) } else if resp.hovered() { tok.chip } else { Color32::TRANSPARENT };
        let p = ui.painter_at(r);
        p.rect_filled(r, 8, fill);
        // A little play-button badge.
        let b = Rect::from_center_size(Pos2::new(r.left() + 18.0, r.center().y), Vec2::new(18.0, 13.0));
        p.rect_filled(b, 4, if active { accent } else { tok.dim });
        let c = b.center();
        p.add(egui::Shape::convex_polygon(vec![c + Vec2::new(-2.5, -3.5), c + Vec2::new(4.0, 0.0), c + Vec2::new(-2.5, 3.5)], tok.bg, Stroke::NONE));
        p.text(Pos2::new(r.left() + 36.0, r.center().y), egui::Align2::LEFT_CENTER, "YouTube", egui::FontId::proportional(13.0), tok.ink);
        let n = self.shell.yt.fetches.len();
        if n > 0 {
            p.text(Pos2::new(r.right() - 10.0, r.center().y), egui::Align2::RIGHT_CENTER, format!("{n}↓"), egui::FontId::proportional(11.0), accent);
        }
        if resp.clicked() {
            self.shell.yt.open = !active;
            self.shell.lib.view = None;
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn lo_fi_is_heard_however_it_is_spelt() {
        for q in ["lofi hip hop", "Lo-Fi beats", "chill LO FI", "ローファイ"] {
            assert!(super::is_lofi(q), "{q}");
        }
        assert!(!super::is_lofi("metal"));
    }

    #[test]
    fn durations_read_like_a_clock() {
        assert_eq!(super::fmt_secs(19.0), "0:19");
        assert_eq!(super::fmt_secs(213.4), "3:33");
        assert_eq!(super::fmt_secs(3725.0), "1:02:05");
    }
}

#[cfg(test)]
impl super::ShellState {
    /// How many search results are showing.
    pub(crate) fn yt_hits(&self) -> usize {
        self.yt.hits.len()
    }

    /// A search result, by place.
    pub(crate) fn yt_hit(&self, i: usize) -> Option<Hit> {
        self.yt.hits.get(i).cloned()
    }

    /// As if Sign in had found no browser signed in.
    pub(crate) fn yt_sign_failed(&mut self, why: &str) {
        self.yt.sign_failed = Some(why.into());
    }

    /// Show these results, as if `searched` had found them.
    pub(crate) fn yt_show(&mut self, hits: Vec<Hit>, searched: &str) {
        self.yt.hits = hits;
        self.yt.searched = Some(searched.into());
    }
}

/// A download speed as people read it.
fn speed_text(bytes_per_s: f64) -> String {
    if bytes_per_s >= 1e6 { format!("{:.1} MB/s", bytes_per_s / 1e6) } else { format!("{:.0} KB/s", bytes_per_s / 1e3) }
}

/// A second name for a video on the same disk (instant, no space), else a
/// copy. Videos are never written in place, so the two names cannot diverge;
/// pruning the cache removes only its own name.
fn link_or_copy(from: &std::path::Path, to: &std::path::Path) -> std::io::Result<()> {
    std::fs::hard_link(from, to).or_else(|_| std::fs::copy(from, to).map(|_| ()))
}

#[cfg(test)]
mod r7_save_tests {
    use super::*;

    /// r7 threads (4): Save is offered only once the song is all in, copies
    /// on a thread (the UI only collects), and is not offered again while
    /// it runs.
    #[test]
    fn r7_save_waits_for_the_download_and_copies_off_the_ui_thread() {
        let mut h = egui_kittest::Harness::builder().build_eframe(|cc| MoosikApp::new(cc));
        let app = h.state_mut();
        let dir = youtube::cache_dir(&moosik_dir());
        std::fs::create_dir_all(&dir).unwrap();
        let song = dir.join("r7SaveTest1.m4a");
        std::fs::write(&song, vec![7u8; 4096]).unwrap();
        let out = crate::spectrum::test_profile::root().join("r7-save-out");
        let _ = std::fs::remove_dir_all(&out);
        app.appearance.youtube_dir = Some(out.clone());
        let info = Info { id: "r7SaveTest1".into(), title: "T".into(), artist: "A".into(), album: String::new(), duration: None, url: String::new(), video_asked: None };
        app.playlist = vec![crate::Track::stub(song.clone())];
        app.current_index = Some(0);
        app.shell.yt.current = Some(info);

        // Still downloading: no Save (it would copy a part file).
        youtube::stream::begin(&song, song.with_extension("part"), 1 << 20);
        assert!(!app.can_save_current(), "Save offered while the song downloads");
        app.save_current();
        assert!(app.shell.yt.saving.is_none());
        youtube::stream::end(&song, true);
        assert!(app.can_save_current());

        // The copy runs on its own thread; the UI only collects it.
        app.save_current();
        assert!(app.shell.yt.saving.is_some() && app.saving_current());
        assert!(!app.can_save_current(), "Save offered again while saving");
        let ctx = egui::Context::default();
        let t = Instant::now();
        while app.shell.yt.saving.is_some() && t.elapsed() < std::time::Duration::from_secs(10) {
            std::thread::sleep(std::time::Duration::from_millis(10));
            app.tick_save(&ctx);
        }
        assert!(app.shell.yt.saved.contains(&song), "the save did not finish");
        assert!(out.join("A - T [r7SaveTest1].m4a").is_file());
        assert!(!app.can_save_current(), "already saved");
        let _ = std::fs::remove_dir_all(&out);
        let _ = std::fs::remove_file(&song);
    }
}
