//! The music library (1.6.3): folders the user chooses, scanned in the
//! background, browsed by album, artist and genre, searched as a whole, and
//! smart lists drawn from it. One JSON file in the Moosik folder, saved
//! whole; a file is read again only when its size or modified time changed.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// One song in the library: what Moosik read from it, and how to tell it changed.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Song {
    pub path: PathBuf,
    pub size: u64,
    pub mtime: u64,
    pub title: String,
    pub artist: String,
    pub album: String,
    #[serde(default)]
    pub album_artist: Option<String>,
    #[serde(default)]
    pub year: Option<u32>,
    #[serde(default)]
    pub genre: Option<String>,
    #[serde(default)]
    pub track: Option<u32>,
    /// The disc of a multi-disc album.
    #[serde(default)]
    pub disc: Option<u32>,
    #[serde(default)]
    pub seconds: Option<f32>,
    /// When it first appeared in the library (Unix seconds).
    #[serde(default)]
    pub added: u64,
}

impl Song {
    /// The artist an album is filed under.
    pub fn album_artist(&self) -> &str {
        self.album_artist.as_deref().filter(|a| !a.is_empty()).unwrap_or(&self.artist)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Library {
    pub folders: Vec<PathBuf>,
    pub songs: Vec<Song>,
    /// Which tags its songs were read with (`TAGS`); a library read with
    /// fewer has every song read again once, keeping its date.
    #[serde(default)]
    pub tags: u32,
}

/// The tags a scan reads now: 1 = the album artist too, 2 = the disc too.
pub const TAGS: u32 = 2;

/// What a scan reads from a file: (title, artist, album, album artist,
/// year, genre, track number, disc number, seconds).
pub type Read = fn(&Path) -> (String, String, String, Option<String>, Option<u32>, Option<String>, Option<u32>, Option<u32>, Option<f32>);

pub fn file(moosik: &Path) -> PathBuf {
    moosik.join("library.json")
}

pub fn load(moosik: &Path) -> Library {
    crate::load_json(&file(moosik))
}

pub fn save(moosik: &Path, lib: &Library) -> Result<(), String> {
    let f = file(moosik);
    let _ = std::fs::create_dir_all(moosik);
    let text = serde_json::to_string(lib).map_err(|e| e.to_string())?;
    // Flushed before the rename: a power cut never leaves an empty library.json.
    crate::write_atomic(&f, text).map_err(|e| format!("{}: {e}", f.display()))
}

fn stamp(m: &std::fs::Metadata) -> u64 {
    m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs())
}

/// How a scan is going: files seen, files read.
#[derive(Default)]
pub struct Progress {
    pub seen: AtomicUsize,
    pub read: AtomicUsize,
    /// Set before the scan starts: its workers run at background priority
    /// (CPU and disk), for the automatic rescans that follow the folders.
    pub background: AtomicBool,
}

fn is_link_or_reparse(e: &std::fs::DirEntry, m: &std::fs::Metadata) -> bool {
    if e.file_type().map_or(true, |ft| ft.is_symlink()) {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        (m.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
    }
    #[cfg(not(windows))]
    {
        let _ = m;
        false
    }
}

/// Walk the folders and bring the songs up to date: new files read, changed
/// ones read again, gone ones dropped, the rest kept as they were.
pub fn scan(old: &Library, accept: fn(&Path) -> bool, read: Read, cancel: &AtomicBool, progress: &Progress) -> Result<Library, String> {
    use std::collections::HashSet;
    use std::sync::{Condvar, Mutex};

    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }
    if old.folders.is_empty() {
        return Ok(Library { folders: Vec::new(), songs: Vec::new(), tags: TAGS });
    }

    let known: HashMap<&Path, &Song> = old.songs.iter().map(|s| (s.path.as_path(), s)).collect();
    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    // Songs read with fewer tags than a scan reads now are read again.
    let fresh = old.tags >= TAGS;

    struct ScanQueue {
        dirs: Vec<(PathBuf, PathBuf)>,
        to_read: Vec<(PathBuf, u64, u64, u64)>,
        seen_dirs: HashSet<PathBuf>,
        active: usize,
        done: bool,
    }

    // A music folder that cannot be opened (drive unplugged, NAS offline)
    // keeps its songs as they were: they come back, with their dates, when
    // it does.
    let unreachable: Vec<&PathBuf> = old.folders.iter().filter(|d| std::fs::read_dir(d).is_err()).collect();
    let mut init_seen = HashSet::new();
    let mut init_dirs = Vec::new();
    // Root folders come in `old.folders` stack order (`pop()` walked last first).
    for dir in old.folders.iter().rev() {
        if cancel.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.clone());
        if init_seen.insert(canon.clone()) {
            init_dirs.push((dir.clone(), canon));
        }
    }

    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 6);
    let shared = (
        Mutex::new(ScanQueue {
            dirs: init_dirs,
            to_read: Vec::new(),
            seen_dirs: init_seen,
            active: 0,
            done: false,
        }),
        Condvar::new(),
    );

    enum Job {
        Dir(PathBuf, PathBuf),
        Files(Vec<(PathBuf, u64, u64, u64)>),
    }

    let per_worker: Mutex<Vec<Vec<Song>>> = Mutex::new(Vec::with_capacity(workers));
    std::thread::scope(|s| {
        for _ in 0..workers {
            let shared_ref = &shared;
            let known_ref = &known;
            let per_ref = &per_worker;
            s.spawn(move || {
                if progress.background.load(Ordering::Relaxed) {
                    crate::background_thread();
                }
                let mut local_songs: Vec<Song> = Vec::new();
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        let (mtx, cv) = shared_ref;
                        if let Ok(mut q) = mtx.lock() {
                            q.done = true;
                            cv.notify_all();
                        }
                        break;
                    }
                    let job = {
                        let (mtx, cv) = shared_ref;
                        let mut q = mtx.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if q.done || cancel.load(Ordering::Relaxed) {
                                q.done = true;
                                cv.notify_all();
                                break None;
                            }
                            if !q.to_read.is_empty() {
                                let split = q.to_read.len().saturating_sub(32);
                                let batch = q.to_read.split_off(split);
                                q.active += 1;
                                break Some(Job::Files(batch));
                            }
                            if let Some((dir, canon)) = q.dirs.pop() {
                                q.active += 1;
                                break Some(Job::Dir(dir, canon));
                            }
                            if q.active == 0 {
                                q.done = true;
                                cv.notify_all();
                                break None;
                            }
                            q = cv.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    let Some(job) = job else { break };

                    match job {
                        Job::Dir(dir, canon_dir) => {
                            let mut subdirs: Vec<(PathBuf, PathBuf)> = Vec::new();
                            let mut reads: Vec<(PathBuf, u64, u64, u64)> = Vec::new();
                            let mut seen_inc = 0usize;
                            if let Ok(rd) = std::fs::read_dir(&dir) {
                                for e in rd.flatten() {
                                    let Ok(mut m) = e.metadata() else { continue };
                                    // A junction or directory link: what it points to
                                    // (the link's own metadata is never a directory).
                                    if e.file_type().is_ok_and(|t| t.is_symlink()) {
                                        let Ok(t) = std::fs::metadata(e.path()) else { continue };
                                        m = t;
                                    }
                                    if m.is_dir() {
                                        let path = e.path();
                                        // Only links/reparse points can break out of `canon_dir` and loop.
                                        let canon = if is_link_or_reparse(&e, &m) {
                                            std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone())
                                        } else {
                                            canon_dir.join(e.file_name())
                                        };
                                        subdirs.push((path, canon));
                                        continue;
                                    }
                                    let path = e.path();
                                    if !accept(&path) {
                                        continue;
                                    }
                                    seen_inc += 1;
                                    let (size, mtime) = (m.len(), stamp(&m));
                                    match known_ref.get(path.as_path()) {
                                        Some(s) if fresh && s.size == size && s.mtime == mtime => local_songs.push((*s).clone()),
                                        old_song => {
                                            let added = old_song.map_or(now, |s| s.added);
                                            reads.push((path, size, mtime, added));
                                        }
                                    }
                                }
                            }
                            if seen_inc > 0 {
                                progress.seen.fetch_add(seen_inc, Ordering::Relaxed);
                            }
                            let (mtx, cv) = shared_ref;
                            let mut q = mtx.lock().unwrap_or_else(|e| e.into_inner());
                            for (p, c) in subdirs {
                                if q.seen_dirs.insert(c.clone()) {
                                    q.dirs.push((p, c));
                                }
                            }
                            q.to_read.extend(reads);
                            q.active -= 1;
                            if !q.dirs.is_empty() || !q.to_read.is_empty() || q.active == 0 {
                                if q.dirs.is_empty() && q.to_read.is_empty() && q.active == 0 {
                                    q.done = true;
                                }
                                cv.notify_all();
                            }
                        }
                        Job::Files(batch) => {
                            for (path, size, mtime, added) in batch {
                                if cancel.load(Ordering::Relaxed) {
                                    break;
                                }
                                progress.read.fetch_add(1, Ordering::Relaxed);
                                let (title, artist, album, album_artist, year, genre, track, disc, seconds) = read(&path);
                                local_songs.push(Song {
                                    path,
                                    size,
                                    mtime,
                                    title,
                                    artist,
                                    album,
                                    album_artist,
                                    year,
                                    genre,
                                    track,
                                    disc,
                                    seconds,
                                    added,
                                });
                            }
                            let (mtx, cv) = shared_ref;
                            let mut q = mtx.lock().unwrap_or_else(|e| e.into_inner());
                            q.active -= 1;
                            if q.dirs.is_empty() && q.to_read.is_empty() && q.active == 0 {
                                q.done = true;
                                cv.notify_all();
                            }
                        }
                    }
                }
                if !local_songs.is_empty() {
                    per_ref.lock().unwrap_or_else(|e| e.into_inner()).push(local_songs);
                }
            });
        }
    });

    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled".into());
    }

    let parts = per_worker.into_inner().unwrap_or_else(|e| e.into_inner());
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut songs = Vec::with_capacity(total);
    for p in parts {
        songs.extend(p);
    }
    if !unreachable.is_empty() {
        songs.extend(old.songs.iter().filter(|s| unreachable.iter().any(|r| s.path.starts_with(r))).cloned());
    }
    songs.sort_unstable_by(|a, b| a.path.cmp(&b.path));
    songs.dedup_by(|a, b| a.path == b.path);
    Ok(Library { folders: old.folders.clone(), songs, tags: TAGS })
}

/// An album: its name, the artist it is filed under, its year, and its songs
/// in disc/track order.
#[derive(Clone, Debug, PartialEq)]
pub struct Album {
    pub name: String,
    pub artist: String,
    pub year: Option<u32>,
    pub songs: Vec<usize>,
}

/// Albums, by artist then name.
pub fn albums(lib: &Library) -> Vec<Album> {
    if lib.songs.is_empty() {
        return Vec::new();
    }
    // Songs in a scanned library are ordered by path, so tracks of one album
    // sit next to each other: reuse the previous song's bucket on an exact
    // `(album_artist, album)` match before hashing or lowercasing.
    let mut index_by_key: HashMap<(String, String), usize> = HashMap::new();
    let mut buckets: Vec<((String, String), Vec<usize>)> = Vec::new();
    let mut last: Option<(&str, &str, usize)> = None;

    for (i, s) in lib.songs.iter().enumerate() {
        let aa = s.album_artist();
        let al = s.album.as_str();
        if let Some((pa, pl, bi)) = last
            && pa == aa
            && pl == al
        {
            buckets[bi].1.push(i);
            continue;
        }
        let key = (aa.to_lowercase(), al.to_lowercase());
        let bi = match index_by_key.get(&key) {
            Some(&bi) => bi,
            None => {
                let bi = buckets.len();
                index_by_key.insert(key.clone(), bi);
                buckets.push((key, Vec::with_capacity(8)));
                bi
            }
        };
        buckets[bi].1.push(i);
        last = Some((aa, al, bi));
    }

    buckets.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    buckets
        .into_iter()
        .map(|(_, mut idx)| {
            // Disc, then track: a song with no disc number is on disc 1.
            let order = |s: &Song| (s.disc.unwrap_or(1), s.track.unwrap_or(u32::MAX));
            idx.sort_by(|&a, &b| {
                order(&lib.songs[a])
                    .cmp(&order(&lib.songs[b]))
                    .then_with(|| lib.songs[a].path.cmp(&lib.songs[b].path))
            });
            let first = &lib.songs[idx[0]];
            Album {
                name: first.album.clone(),
                artist: first.album_artist().to_string(),
                year: idx.iter().filter_map(|&i| lib.songs[i].year).min(),
                songs: idx,
            }
        })
        .collect()
}

/// The same artist or genre name, in any letter case (as `artists` and
/// `genres` group them: "Beyoncé" and "BEYONCÉ" are one). No allocation.
pub fn same_name(a: &str, b: &str) -> bool {
    a.eq_ignore_ascii_case(b) || a.chars().flat_map(char::to_lowercase).eq(b.chars().flat_map(char::to_lowercase))
}

/// Artists (the ones albums are filed under) with their song counts, by name.
pub fn artists(lib: &Library) -> Vec<(String, usize)> {
    let mut map: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for s in &lib.songs {
        let a = s.album_artist();
        let e = map.entry(a.to_lowercase()).or_insert_with(|| (a.to_string(), 0));
        e.1 += 1;
    }
    map.into_values().collect()
}

/// Genres with their song counts, by name.
pub fn genres(lib: &Library) -> Vec<(String, usize)> {
    let mut map: BTreeMap<String, (String, usize)> = BTreeMap::new();
    for s in &lib.songs {
        let g = s.genre.as_deref().filter(|g| !g.trim().is_empty()).unwrap_or("No genre");
        let e = map.entry(g.to_lowercase()).or_insert_with(|| (g.to_string(), 0));
        e.1 += 1;
    }
    map.into_values().collect()
}

#[inline]
fn contains_ascii_case_insensitive(hay: &[u8], needle_lower: &[u8]) -> bool {
    let n = needle_lower.len();
    if n == 0 {
        return true;
    }
    if hay.len() < n {
        return false;
    }
    let first = needle_lower[0];
    let end = hay.len() - n;
    for i in 0..=end {
        if hay[i].to_ascii_lowercase() == first {
            let mut ok = true;
            for k in 1..n {
                if hay[i + k].to_ascii_lowercase() != needle_lower[k] {
                    ok = false;
                    break;
                }
            }
            if ok {
                return true;
            }
        }
    }
    false
}

/// Exact equivalent of `field.to_lowercase().contains(word_lower)` with zero
/// per-call heap allocations (`scratch` is reused only for non-ASCII fields).
#[inline]
pub(crate) fn field_contains_lower(field: &str, word_lower: &str, word_is_ascii: bool, scratch: &mut String) -> bool {
    if field.is_ascii() {
        if !word_is_ascii {
            return false;
        }
        return contains_ascii_case_insensitive(field.as_bytes(), word_lower.as_bytes());
    }
    scratch.clear();
    for ch in field.chars() {
        for lc in ch.to_lowercase() {
            scratch.push(lc);
        }
    }
    scratch.contains(word_lower)
}

/// Songs whose title, artist or album has every word of `query`, in library order.
pub fn search(lib: &Library, query: &str) -> Vec<usize> {
    let words: Vec<(String, bool)> = query
        .split_whitespace()
        .map(|w| {
            let wl = w.to_lowercase();
            let ascii = wl.is_ascii();
            (wl, ascii)
        })
        .collect();
    if words.is_empty() {
        return (0..lib.songs.len()).collect();
    }
    let mut scratch = String::new();
    let mut out = Vec::new();
    for (i, s) in lib.songs.iter().enumerate() {
        let matched = words.iter().all(|(w, w_ascii)| {
            field_contains_lower(&s.title, w, *w_ascii, &mut scratch)
                || field_contains_lower(&s.artist, w, *w_ascii, &mut scratch)
                || field_contains_lower(&s.album, w, *w_ascii, &mut scratch)
        });
        if matched {
            out.push(i);
        }
    }
    out
}

/// A list kept up to date from the library.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Smart {
    MostPlayed,
    RecentlyAdded,
    NeverPlayed,
    RecentlyPlayed,
    /// Played five times or more, but not in the last ninety days.
    Forgotten,
    /// Heard on this date in an earlier year (from the listen log).
    OnThisDay,
    /// Songs whose key and tempo mix with the one playing (1.6.3; worked
    /// out by the shell from the chord and beat caches).
    MixesWith,
}

impl Smart {
    pub fn name(self) -> &'static str {
        match self {
            Smart::MostPlayed => "Most played",
            Smart::RecentlyAdded => "Recently added",
            Smart::NeverPlayed => "Never played",
            Smart::RecentlyPlayed => "Recently played",
            Smart::Forgotten => "Forgotten favorites",
            Smart::OnThisDay => "On this day",
            Smart::MixesWith => "Mixes with this song",
        }
    }
}

fn top_100_by_key<K: Ord>(mut cands: Vec<(std::cmp::Reverse<K>, usize)>) -> Vec<usize> {
    if cands.len() > 100 {
        cands.select_nth_unstable(99);
        cands.truncate(100);
    }
    // Unique ascending `usize` tie-breaker matches `sort_by_key` stable order.
    cands.sort_unstable();
    cands.into_iter().map(|(_, i)| i).collect()
}

/// The songs of a smart list, at most 100. `stat` gives a song's play count
/// and when it was last played (Unix seconds); `now` is the time now;
/// `this_day` says whether a song was heard on today's date in an earlier year.
pub fn smart(lib: &Library, which: Smart, stat: impl Fn(&Path) -> (u32, u64), now: u64, this_day: impl Fn(&Song) -> bool) -> Vec<usize> {
    match which {
        Smart::MostPlayed => {
            let mut cands = Vec::new();
            for (i, s) in lib.songs.iter().enumerate() {
                let p = stat(&s.path).0;
                if p > 0 {
                    cands.push((std::cmp::Reverse(p), i));
                }
            }
            top_100_by_key(cands)
        }
        Smart::RecentlyAdded => {
            let cands: Vec<_> = lib
                .songs
                .iter()
                .enumerate()
                .map(|(i, s)| (std::cmp::Reverse(s.added), i))
                .collect();
            top_100_by_key(cands)
        }
        Smart::NeverPlayed => lib
            .songs
            .iter()
            .enumerate()
            .filter(|(_, s)| stat(&s.path).0 == 0)
            .map(|(i, _)| i)
            .take(100)
            .collect(),
        Smart::RecentlyPlayed => {
            let mut cands = Vec::new();
            for (i, s) in lib.songs.iter().enumerate() {
                let l = stat(&s.path).1;
                if l > 0 {
                    cands.push((std::cmp::Reverse(l), i));
                }
            }
            top_100_by_key(cands)
        }
        Smart::Forgotten => {
            let mut cands = Vec::new();
            for (i, s) in lib.songs.iter().enumerate() {
                let (p, l) = stat(&s.path);
                if p >= 5 && now.saturating_sub(l) > 90 * 86_400 {
                    cands.push((std::cmp::Reverse(p), i));
                }
            }
            top_100_by_key(cands)
        }
        Smart::OnThisDay => lib
            .songs
            .iter()
            .enumerate()
            .filter(|(_, s)| this_day(s))
            .map(|(i, _)| i)
            .take(100)
            .collect(),
        Smart::MixesWith => Vec::new(),
    }
}

/// Up to `n` library songs like `seed`, best first: the same genre, the same
/// artist, a near year, and (where the beats were worked out before) a near
/// tempo, a half or double tempo counting as near. One artist fills at most
/// a quarter of the list; the seed's own album is passed over.
// ponytail: tags and cached tempo only; add timbre (LTAS) if the picks feel off.
pub fn similar(lib: &Library, seed: &Song, bpm: impl Fn(&Path) -> Option<f32>, n: usize) -> Vec<usize> {
    fn artist(s: &Song) -> &str {
        s.album_artist.as_deref().unwrap_or(&s.artist)
    }
    let same = |a: &str, b: &str| !a.trim().is_empty() && a.trim().eq_ignore_ascii_case(b.trim());
    let seed_aa = artist(seed);
    let tags = |s: &Song| {
        let mut v = 0.0f32;
        if let (Some(a), Some(b)) = (&s.genre, &seed.genre)
            && same(a, b)
        {
            v += 3.0;
        }
        if same(&s.artist, &seed.artist) || same(artist(s), seed_aa) {
            v += 2.0;
        }
        if let (Some(a), Some(b)) = (s.year, seed.year) {
            v += 1.5 * (1.0 - (a.abs_diff(b) as f32 / 10.0)).max(0.0);
        }
        v
    };
    let mut ranked: Vec<(usize, f32)> = lib
        .songs
        .iter()
        .enumerate()
        .filter(|(_, s)| s.path != seed.path && !(same(&s.album, &seed.album) && same(artist(s), seed_aa)))
        .map(|(i, s)| (i, tags(s)))
        .collect();
    let front = n.saturating_mul(4);
    if front == 0 {
        ranked.clear();
    } else {
        let cmp = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0));
        if ranked.len() > front {
            ranked.select_nth_unstable_by(front - 1, cmp);
            ranked.truncate(front);
        }
        ranked.sort_unstable_by(cmp);
    }
    // Tempo only for the front runners: each is a small file read.
    if let Some(t0) = bpm(&seed.path) {
        for (i, v) in &mut ranked {
            if let Some(t) = bpm(&lib.songs[*i].path) {
                let off = [t, t * 2.0, t / 2.0].iter().map(|x| (x / t0 - 1.0).abs()).fold(f32::MAX, f32::min);
                *v += 2.0 * (1.0 - off / 0.15).max(0.0);
            }
        }
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    }
    let cap = (n / 4).max(2);
    let mut per: HashMap<String, usize> = HashMap::new();
    let mut out = Vec::new();
    for (i, _) in ranked {
        let c = per.entry(artist(&lib.songs[i]).to_lowercase()).or_insert(0);
        if *c < cap && out.len() < n {
            *c += 1;
            out.push(i);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_read(p: &Path) -> (String, String, String, Option<String>, Option<u32>, Option<String>, Option<u32>, Option<u32>, Option<f32>) {
        // "Artist - Album - 03 Title.flac"
        let stem = p.file_stem().unwrap().to_string_lossy().to_string();
        let parts: Vec<&str> = stem.split(" - ").collect();
        let (n, t) = parts[2].split_once(' ').unwrap();
        (t.into(), parts[0].into(), parts[1].into(), None, Some(2020), Some("Synth".into()), n.parse().ok(), None, Some(90.0))
    }

    fn accept(p: &Path) -> bool {
        p.extension().is_some_and(|e| e == "flac")
    }

    /// The library is saved through `write_atomic` (flushed, then renamed),
    /// so it round-trips, leaves no temp file and, like every profile file,
    /// is never saved over one that could not be read at start-up.
    #[cfg(windows)]
    #[test]
    fn the_library_is_saved_atomically_and_never_over_an_unread_file() {
        use std::os::windows::fs::OpenOptionsExt;
        let ok = crate::spectrum::test_profile::root().join("library-save-ok");
        let l = Library { folders: vec![PathBuf::from(r"D:\Music")], songs: vec![], ..Default::default() };
        save(&ok, &l).unwrap();
        assert_eq!(load(&ok).folders, l.folders);
        assert_eq!(std::fs::read_dir(&ok).unwrap().count(), 1, "only library.json is left");

        let held_dir = crate::spectrum::test_profile::root().join("library-save-held");
        std::fs::create_dir_all(&held_dir).unwrap();
        std::fs::write(file(&held_dir), br#"{"folders":["E:/Mine"],"songs":[]}"#).unwrap();
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(file(&held_dir)).unwrap();
        assert!(load(&held_dir).folders.is_empty());
        drop(held);
        assert!(save(&held_dir, &Library::default()).is_err());
        assert_eq!(load(&held_dir).folders, vec![PathBuf::from("E:/Mine")]);
    }

    #[test]
    fn a_scan_reads_new_files_keeps_unchanged_ones_and_drops_gone_ones() {
        let dir = std::env::temp_dir().join(format!("moosik-lib-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        for n in ["Band - First - 02 Two.flac", "Band - First - 01 One.flac", "sub/Solo - Alone - 01 Only.flac", "notes.txt"] {
            std::fs::write(dir.join(n), b"x").unwrap();
        }
        let lib = Library { folders: vec![dir.clone()], songs: Vec::new(), tags: 0 };
        let (c, p) = (AtomicBool::new(false), Progress::default());
        let lib = scan(&lib, accept, fake_read, &c, &p).unwrap();
        assert_eq!(lib.songs.len(), 3);
        assert_eq!(p.read.load(Ordering::Relaxed), 3);
        // Again: nothing to read.
        let p2 = Progress::default();
        let again = scan(&lib, accept, fake_read, &c, &p2).unwrap();
        assert_eq!(again.songs, lib.songs);
        assert_eq!(p2.read.load(Ordering::Relaxed), 0);
        // One gone, one new.
        std::fs::remove_file(dir.join("sub/Solo - Alone - 01 Only.flac")).unwrap();
        std::fs::write(dir.join("Band - Second - 01 New.flac"), b"y").unwrap();
        let p3 = Progress::default();
        let third = scan(&again, accept, fake_read, &c, &p3).unwrap();
        assert_eq!(third.songs.len(), 3);
        assert_eq!(p3.read.load(Ordering::Relaxed), 1);
        let al = albums(&third);
        assert_eq!(al.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["First", "Second"]);
        assert_eq!(al[0].songs.iter().map(|&i| third.songs[i].title.as_str()).collect::<Vec<_>>(), ["One", "Two"], "track order");
        assert_eq!(artists(&third), [("Band".to_string(), 3)]);
        assert_eq!(search(&third, "band new").len(), 1);
        assert_eq!(search(&third, "BAND").len(), 3);
        // A library read with fewer tags is read again, once, dates kept.
        let mut older = third.clone();
        older.tags = TAGS - 1;
        older.songs.iter_mut().for_each(|s| s.added = 7);
        let p4 = Progress::default();
        let fourth = scan(&older, accept, fake_read, &c, &p4).unwrap();
        assert_eq!((p4.read.load(Ordering::Relaxed), fourth.tags), (3, TAGS));
        assert!(fourth.songs.iter().all(|s| s.added == 7));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A linked subfolder (junction or directory symlink) is scanned, and a
    /// link back up to its own folder does not loop.
    #[test]
    fn linked_subfolders_are_scanned_once() {
        let dir = std::env::temp_dir().join(format!("moosik-lib-link-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("music")).unwrap();
        std::fs::create_dir_all(dir.join("elsewhere")).unwrap();
        std::fs::write(dir.join("elsewhere/Band - Far - 01 Away.flac"), b"x").unwrap();
        std::fs::write(dir.join("music/Band - Near - 01 Home.flac"), b"x").unwrap();
        // A junction needs no admin rights (a directory symlink may).
        #[cfg(windows)]
        let link = |to: &Path, at: &Path| {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            std::process::Command::new("cmd").args(["/c", "mklink", "/J"]).arg(at).arg(to)
                .stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
                .creation_flags(CREATE_NO_WINDOW).status().is_ok_and(|s| s.success())
        };
        #[cfg(unix)]
        let link = |to: &Path, at: &Path| std::os::unix::fs::symlink(to, at).is_ok();
        assert!(link(&dir.join("elsewhere"), &dir.join("music").join("linked")), "make a junction");
        assert!(link(&dir.join("music"), &dir.join("music").join("loop")), "make a loop");
        let lib = Library { folders: vec![dir.join("music")], songs: Vec::new(), tags: TAGS };
        let (c, p) = (AtomicBool::new(false), Progress::default());
        let lib = scan(&lib, accept, fake_read, &c, &p).unwrap();
        let mut titles: Vec<&str> = lib.songs.iter().map(|s| s.title.as_str()).collect();
        titles.sort();
        assert_eq!(titles, ["Away", "Home"]);
        // Junctions are removed as directories; the targets stay.
        for l in ["music/linked", "music/loop"] {
            let _ = std::fs::remove_dir(dir.join(l));
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A compilation is one album under its album artist, and that artist is
    /// the one listed (its albums are the ones the Artist page shows).
    #[test]
    fn a_compilation_is_one_album_under_its_album_artist() {
        let song = |p: &str, artist: &str| Song {
            path: p.into(), size: 1, mtime: 1, title: p.into(), artist: artist.into(), album: "Hits".into(),
            album_artist: Some("Various Artists".into()), year: None, genre: None, disc: None, track: None, seconds: None, added: 0,
        };
        let lib = Library { folders: vec![], songs: vec![song("1", "A"), song("2", "B feat. C"), song("3", "D")], tags: TAGS };
        let al = albums(&lib);
        assert_eq!((al.len(), al[0].artist.as_str(), al[0].songs.len()), (1, "Various Artists", 3));
        assert_eq!(artists(&lib), [("Various Artists".to_string(), 3)]);
    }

    #[test]
    fn names_match_in_any_case_beyond_ascii() {
        assert!(same_name("Beyoncé", "BEYONCÉ"));
        assert!(same_name("Ария", "АРИЯ"));
        assert!(same_name("abc", "ABC"));
        assert!(!same_name("Beyoncé", "Beyonce"));
    }

    /// Two discs, each tracked from 1: disc 1 plays through, then disc 2.
    #[test]
    fn a_multi_disc_album_plays_disc_by_disc() {
        let song = |p: &str, disc: Option<u32>, track: u32| Song {
            path: p.into(), size: 1, mtime: 1, title: p.into(), artist: "A".into(), album: "Double".into(),
            album_artist: None, year: None, genre: None, disc, track: Some(track), seconds: None, added: 0,
        };
        let lib = Library { folders: vec![], tags: TAGS, songs: vec![
            song("a", Some(2), 1), song("b", Some(1), 2), song("c", Some(2), 2), song("d", Some(1), 1), song("e", None, 3),
        ] };
        let al = albums(&lib);
        let order: Vec<&str> = al[0].songs.iter().map(|&i| lib.songs[i].title.as_str()).collect();
        assert_eq!(order, ["d", "b", "e", "a", "c"]);
    }

    #[test]
    fn an_unreachable_folder_keeps_its_songs() {
        let dir = std::env::temp_dir().join(format!("moosik-lib-gone-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("here")).unwrap();
        std::fs::write(dir.join("here/Band - First - 01 One.flac"), b"x").unwrap();
        let away = dir.join("unplugged");
        let kept = Song {
            path: away.join("Solo - Alone - 01 Only.flac"), size: 9, mtime: 9, title: "Only".into(), artist: "Solo".into(),
            album: "Alone".into(), album_artist: None, year: None, genre: None, disc: None, track: Some(1), seconds: None, added: 42,
        };
        let lib = Library { folders: vec![dir.join("here"), away.clone()], songs: vec![kept.clone()], tags: TAGS };
        let (c, p) = (AtomicBool::new(false), Progress::default());
        let lib = scan(&lib, accept, fake_read, &c, &p).unwrap();
        assert_eq!(lib.songs.len(), 2);
        assert_eq!(p.read.load(Ordering::Relaxed), 1, "only the new file is read");
        assert_eq!(lib.songs.iter().find(|s| s.path == kept.path), Some(&kept), "kept as it was, date and all");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn similar_songs_share_genre_era_and_tempo_and_no_artist_takes_over() {
        let song = |p: &str, artist: &str, album: &str, genre: &str, year: u32| Song {
            path: p.into(), size: 1, mtime: 1, title: p.into(), artist: artist.into(), album: album.into(),
            album_artist: None, year: Some(year), genre: Some(genre.into()), disc: None, track: None, seconds: None, added: 0,
        };
        let lib = Library { folders: vec![], tags: TAGS, songs: vec![
            song("seed", "A", "One", "Jazz", 1960),
            song("same_album", "A", "One", "Jazz", 1960),
            song("jazz_near", "B", "Two", "Jazz", 1962),
            song("jazz_far", "C", "Three", "jazz", 1999),
            song("rock_near", "D", "Four", "Rock", 1961),
            song("a2", "A", "Five", "Jazz", 1961),
            song("a3", "A", "Six", "Jazz", 1961),
            song("a4", "A", "Seven", "Jazz", 1961),
        ] };
        let seed = lib.songs[0].clone();
        let names = |v: Vec<usize>| v.into_iter().map(|i| lib.songs[i].title.clone()).collect::<Vec<_>>();
        let picks = names(similar(&lib, &seed, |_| None, 8));
        assert!(!picks.contains(&"seed".to_string()) && !picks.contains(&"same_album".to_string()));
        assert_eq!(picks.iter().filter(|p| p.starts_with('a')).count(), 2, "one artist capped: {picks:?}");
        assert_eq!(picks[..2], ["a2", "a3"], "{picks:?}");
        assert!(picks.iter().position(|p| p == "jazz_near") < picks.iter().position(|p| p == "rock_near"));
        // A tempo match (here at double time) lifts a song over a closer year.
        let bpm = |p: &Path| Some(if p == Path::new("jazz_far") || p == Path::new("seed") { if p == Path::new("seed") { 60.0 } else { 120.0 } } else { 90.0 });
        let picks = names(similar(&lib, &seed, bpm, 8));
        assert!(picks.iter().position(|p| p == "jazz_far") < picks.iter().position(|p| p == "jazz_near"), "{picks:?}");
    }

    #[test]
    fn smart_lists_follow_plays_and_arrival() {
        let song = |p: &str, added: u64| Song {
            path: p.into(), size: 1, mtime: 1, title: p.into(), artist: "A".into(), album: "B".into(),
            album_artist: None, year: None, genre: None, disc: None, track: None, seconds: None, added,
        };
        let lib = Library { folders: vec![], songs: vec![song("a", 3), song("b", 1), song("c", 2)], tags: TAGS };
        let now = 1_000 * 86_400;
        // a: 5 plays, last 100 days ago; c: 9 plays, yesterday.
        let stat = |p: &Path| match p.to_str() { Some("a") => (5, now - 100 * 86_400), Some("c") => (9, now - 86_400), _ => (0, 0) };
        let names = |v: Vec<usize>| v.into_iter().map(|i| lib.songs[i].title.clone()).collect::<Vec<_>>();
        let list = |w| names(smart(&lib, w, stat, now, |s: &Song| s.title == "b"));
        assert_eq!(list(Smart::MostPlayed), ["c", "a"]);
        assert_eq!(list(Smart::NeverPlayed), ["b"]);
        assert_eq!(list(Smart::RecentlyAdded), ["a", "c", "b"]);
        assert_eq!(list(Smart::RecentlyPlayed), ["c", "a"]);
        assert_eq!(list(Smart::Forgotten), ["a"], "five plays, three months gone");
        assert_eq!(list(Smart::OnThisDay), ["b"]);
    }

    /// Cost of opening a 20 000-song library on the UI thread (load + albums).
    #[test]
    #[ignore = "measurement; run with --ignored --nocapture"]
    fn big_library_load_cost() {
        let dir = std::env::temp_dir().join(format!("moosik-lib-cost-{}", std::process::id()));
        let songs = (0..20_000).map(|i| Song {
            path: PathBuf::from(format!("D:/Music/Artist {}/Album {}/{:02} Song {i}.flac", i / 200, i / 12, i % 12)),
            size: 30_000_000, mtime: 1_700_000_000, title: format!("Song {i}"), artist: format!("Artist {}", i / 200),
            album: format!("Album {}", i / 12), album_artist: None, year: Some(2000), genre: Some("Rock".into()),
            disc: None, track: Some(i % 12), seconds: Some(240.0), added: 1_700_000_000,
        }).collect();
        save(&dir, &Library { folders: vec![PathBuf::from("D:/Music")], songs, tags: TAGS }).unwrap();
        let t = std::time::Instant::now();
        let l = load(&dir);
        let a = albums(&l);
        println!("LIBRARY 20000 songs, {} albums: load+albums {:.1} ms", a.len(), t.elapsed().as_secs_f64() * 1e3);
        let t = std::time::Instant::now();
        let hits = search(&l, "song 1");
        println!("LIBRARY search over 20000: {:.2} ms ({} hits)", t.elapsed().as_secs_f64() * 1e3, hits.len());
        let t = std::time::Instant::now();
        let g = genres(&l);
        println!("LIBRARY genres over 20000: {:.2} ms ({})", t.elapsed().as_secs_f64() * 1e3, g.len());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // -----------------------------------------------------------------------
    // Verbatim `3a03dc0` reference implementations for exact parity & A/B timing
    // -----------------------------------------------------------------------

    fn old_3a03dc0_scan(old: &Library, accept: fn(&Path) -> bool, read: Read, cancel: &AtomicBool, progress: &Progress) -> Result<Library, String> {
        let known: HashMap<&Path, &Song> = old.songs.iter().map(|s| (s.path.as_path(), s)).collect();
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let mut songs = Vec::new();
        let mut stack: Vec<PathBuf> = old.folders.clone();
        let mut seen_dirs = std::collections::HashSet::new();
        while let Some(dir) = stack.pop() {
            if cancel.load(Ordering::Relaxed) {
                return Err("cancelled".into());
            }
            // A link loop must not walk forever.
            if !seen_dirs.insert(std::fs::canonicalize(&dir).unwrap_or(dir.clone())) {
                continue;
            }
            let Ok(rd) = std::fs::read_dir(&dir) else { continue };
            for e in rd.flatten() {
                let path = e.path();
                let Ok(m) = e.metadata() else { continue };
                if m.is_dir() {
                    stack.push(path);
                    continue;
                }
                if !accept(&path) {
                    continue;
                }
                progress.seen.fetch_add(1, Ordering::Relaxed);
                let (size, mtime) = (m.len(), stamp(&m));
                match known.get(path.as_path()) {
                    Some(s) if s.size == size && s.mtime == mtime => songs.push((*s).clone()),
                    old_song => {
                        progress.read.fetch_add(1, Ordering::Relaxed);
                        let (title, artist, album, album_artist, year, genre, track, disc, seconds) = read(&path);
                        let added = old_song.map_or(now, |s| s.added);
                        songs.push(Song { path, size, mtime, title, artist, album, album_artist, year, genre, track, disc, seconds, added });
                    }
                }
            }
        }
        songs.sort_by(|a, b| a.path.cmp(&b.path));
        // 1.6.4: marked read with today's tags, as `scan` marks it.
        Ok(Library { folders: old.folders.clone(), songs, tags: TAGS })
    }

    fn old_3a03dc0_albums(lib: &Library) -> Vec<Album> {
        let mut map: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        for (i, s) in lib.songs.iter().enumerate() {
            map.entry((s.album_artist().to_lowercase(), s.album.to_lowercase())).or_default().push(i);
        }
        map.into_values()
            .map(|mut idx| {
                idx.sort_by_key(|&i| (lib.songs[i].track.unwrap_or(u32::MAX), lib.songs[i].path.clone()));
                let first = &lib.songs[idx[0]];
                Album { name: first.album.clone(), artist: first.album_artist().to_string(), year: idx.iter().filter_map(|&i| lib.songs[i].year).min(), songs: idx }
            })
            .collect()
    }

    fn old_3a03dc0_genres(lib: &Library) -> Vec<(String, usize)> {
        let mut map: BTreeMap<String, (String, usize)> = BTreeMap::new();
        for s in &lib.songs {
            let g = s.genre.clone().filter(|g| !g.trim().is_empty()).unwrap_or_else(|| "No genre".into());
            let e = map.entry(g.to_lowercase()).or_insert_with(|| (g, 0));
            e.1 += 1;
        }
        map.into_values().collect()
    }

    fn old_3a03dc0_search(lib: &Library, query: &str) -> Vec<usize> {
        let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        lib.songs
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                let hay = format!("{} {} {}", s.title, s.artist, s.album).to_lowercase();
                words.iter().all(|w| hay.contains(w.as_str()))
            })
            .map(|(i, _)| i)
            .collect()
    }

    fn old_3a03dc0_smart(lib: &Library, which: Smart, stat: impl Fn(&Path) -> (u32, u64), now: u64, this_day: impl Fn(&Song) -> bool) -> Vec<usize> {
        let plays = |i: usize| stat(&lib.songs[i].path).0;
        let last = |i: usize| stat(&lib.songs[i].path).1;
        let mut idx: Vec<usize> = (0..lib.songs.len()).collect();
        match which {
            Smart::MostPlayed => {
                idx.retain(|&i| plays(i) > 0);
                idx.sort_by_key(|&i| std::cmp::Reverse(plays(i)));
            }
            Smart::RecentlyAdded => idx.sort_by_key(|&i| std::cmp::Reverse(lib.songs[i].added)),
            Smart::NeverPlayed => idx.retain(|&i| plays(i) == 0),
            Smart::RecentlyPlayed => {
                idx.retain(|&i| last(i) > 0);
                idx.sort_by_key(|&i| std::cmp::Reverse(last(i)));
            }
            Smart::Forgotten => {
                idx.retain(|&i| plays(i) >= 5 && now.saturating_sub(last(i)) > 90 * 86_400);
                idx.sort_by_key(|&i| std::cmp::Reverse(plays(i)));
            }
            Smart::OnThisDay => idx.retain(|&i| this_day(&lib.songs[i])),
            Smart::MixesWith => idx.clear(),
        }
        idx.truncate(100);
        idx
    }

    fn old_3a03dc0_similar(lib: &Library, seed: &Song, bpm: impl Fn(&Path) -> Option<f32>, n: usize) -> Vec<usize> {
        let same = |a: &str, b: &str| !a.trim().is_empty() && a.trim().eq_ignore_ascii_case(b.trim());
        let artist = |s: &Song| s.album_artist.clone().unwrap_or_else(|| s.artist.clone());
        let tags = |s: &Song| {
            let mut v = 0.0f32;
            if let (Some(a), Some(b)) = (&s.genre, &seed.genre)
                && same(a, b)
            {
                v += 3.0;
            }
            if same(&s.artist, &seed.artist) || same(&artist(s), &artist(seed)) {
                v += 2.0;
            }
            if let (Some(a), Some(b)) = (s.year, seed.year) {
                v += 1.5 * (1.0 - (a.abs_diff(b) as f32 / 10.0)).max(0.0);
            }
            v
        };
        let mut ranked: Vec<(usize, f32)> = lib.songs.iter().enumerate()
            .filter(|(_, s)| s.path != seed.path && !(same(&s.album, &seed.album) && same(&artist(s), &artist(seed))))
            .map(|(i, s)| (i, tags(s)))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(n * 4);
        if let Some(t0) = bpm(&seed.path) {
            for (i, v) in &mut ranked {
                if let Some(t) = bpm(&lib.songs[*i].path) {
                    let off = [t, t * 2.0, t / 2.0].iter().map(|x| (x / t0 - 1.0).abs()).fold(f32::MAX, f32::min);
                    *v += 2.0 * (1.0 - off / 0.15).max(0.0);
                }
            }
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        }
        let cap = (n / 4).max(2);
        let mut per: HashMap<String, usize> = HashMap::new();
        let mut out = Vec::new();
        for (i, _) in ranked {
            let c = per.entry(artist(&lib.songs[i]).to_lowercase()).or_insert(0);
            if *c < cap && out.len() < n {
                *c += 1;
                out.push(i);
            }
        }
        out
    }

    fn old_3a03dc0_read_metadata(path: &PathBuf) -> crate::TrackMeta {
        use std::time::Duration;
        let fallback_title = path.file_stem()
            .and_then(|s| s.to_str()).unwrap_or("Unknown").to_string();
        let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);

        let dsd_info = crate::dsd::is_dsd_path(path).then(|| crate::dsd::parse_file(path).ok()).flatten();
        let tagged = crate::probe_tagged(path);
        let probed = if dsd_info.is_none() { crate::audio_probe::probe(path) } else { None };
        let codec = if dsd_info.is_some() { "DSD" }
            else { probed.as_ref().map_or(crate::codec_name(path), |p| p.codec) };
        let lossless = if dsd_info.is_some() { Some(true) }
            else { probed.as_ref().and_then(|p| p.lossless) };

        let (title, artist, album, year, genre, track_number) = if let Some(ref t) = tagged {
            use lofty::file::TaggedFileExt;
            use lofty::tag::Accessor;
            let tag = t.primary_tag().or_else(|| t.first_tag());
            if let Some(tag) = tag {
                (
                    tag.title().map(|s| s.to_string()).unwrap_or_else(|| fallback_title.clone()),
                    tag.artist().map(|s| s.to_string()).unwrap_or_else(|| "Unknown Artist".to_string()),
                    tag.album().map(|s| s.to_string()).unwrap_or_else(|| "Unknown Album".to_string()),
                    tag.year(),
                    tag.genre().map(|s| s.to_string()),
                    tag.track(),
                )
            } else {
                (fallback_title.clone(), "Unknown Artist".to_string(), "Unknown Album".to_string(), None, None, None)
            }
        } else {
            (probed.as_ref().and_then(|p| p.title.clone()).unwrap_or(fallback_title),
             probed.as_ref().and_then(|p| p.artist.clone()).unwrap_or_else(|| "Unknown Artist".into()),
             probed.as_ref().and_then(|p| p.album.clone()).unwrap_or_else(|| "Unknown Album".into()), None, None, None)
        };
        let (title, artist, album) = match crate::youtube::store::lookup(&crate::youtube::store::file(&crate::moosik_dir()), path) {
            Some(i) if artist == "Unknown Artist" => (i.title, i.artist, i.album),
            _ => (title, artist, album),
        };

        let (duration, sample_rate, channels, bit_depth, bitrate) = if let Some(ref i) = dsd_info {
            (
                Some(i.duration()),
                Some(i.sample_rate),
                Some(i.channels as u8),
                Some(1),
                Some(i.sample_rate / 1000 * i.channels),
            )
        } else if let Some(ref t) = tagged {
            use lofty::file::AudioFile;
            let p = t.properties();
            let secs = p.duration().as_secs();
            (
                if secs > 0 { Some(Duration::from_secs(secs)) } else { None },
                p.sample_rate(), p.channels(), p.bit_depth(), p.audio_bitrate(),
            )
        } else {
            probed.as_ref().map_or((None, None, None, None, None), |p|
                (p.duration, p.sample_rate, p.channels, p.bit_depth, None))
        };

        let (rg_track_gain, rg_album_gain, rg_track_peak, rg_album_peak) = tagged
            .as_ref()
            .and_then(|t| {
                use lofty::file::TaggedFileExt;
                t.primary_tag().or_else(|| t.first_tag())
            })
            .map(|tag| {
                use lofty::tag::ItemKey;
                (
                    tag.get_string(&ItemKey::ReplayGainTrackGain).and_then(crate::parse_rg_gain),
                    tag.get_string(&ItemKey::ReplayGainAlbumGain).and_then(crate::parse_rg_gain),
                    tag.get_string(&ItemKey::ReplayGainTrackPeak).and_then(crate::parse_rg_peak),
                    tag.get_string(&ItemKey::ReplayGainAlbumPeak).and_then(crate::parse_rg_peak),
                )
            })
            .unwrap_or((None, None, None, None));

        crate::TrackMeta { title, artist, album, year, genre, track_number,
                    duration, sample_rate, channels, bit_depth, bitrate, file_size, codec, lossless,
                    rg_track_gain, rg_album_gain, rg_track_peak, rg_album_peak }
    }

    fn old_3a03dc0_shell_read(path: &Path) -> (String, String, String, Option<String>, Option<u32>, Option<String>, Option<u32>, Option<u32>, Option<f32>) {
        let m = old_3a03dc0_read_metadata(&path.to_path_buf());
        // 1.6.4: the album artist and disc are read too (3a03dc0 never read them).
        use lofty::file::TaggedFileExt;
        use lofty::tag::Accessor;
        let tag = crate::probe_tagged_no_art(path, None);
        let tag = tag.as_ref().and_then(|t| t.primary_tag().or_else(|| t.first_tag()));
        let (album_artist, disc) = (tag.and_then(crate::tag_album_artist), tag.and_then(|t| t.disk()));
        (m.title, m.artist, m.album, album_artist, m.year, m.genre, m.track_number, disc, m.duration.map(|d| d.as_secs_f32()))
    }

    fn crc8_flac(data: &[u8]) -> u8 {
        let mut crc = 0u8;
        for &b in data {
            crc ^= b;
            for _ in 0..8 {
                crc = if crc & 0x80 != 0 { (crc << 1) ^ 0x07 } else { crc << 1 };
            }
        }
        crc
    }

    fn crc16_flac(data: &[u8]) -> u16 {
        let mut crc = 0u16;
        for &b in data {
            crc ^= (b as u16) << 8;
            for _ in 0..8 {
                crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
            }
        }
        crc
    }

    fn synth_silent_flac_frames() -> Vec<u8> {
        let mut frames = Vec::with_capacity(11 * 14);
        for fno in 0u8..11u8 {
            let mut f = Vec::with_capacity(14);
            f.extend_from_slice(&[0xFF, 0xF8, 0xC9, 0x18, fno]);
            let c8 = crc8_flac(&f);
            f.push(c8);
            f.extend_from_slice(&[0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
            let c16 = crc16_flac(&f);
            f.extend_from_slice(&c16.to_be_bytes());
            frames.extend_from_slice(&f);
        }
        frames
    }

    fn synth_tagged_flac(
        title: &str,
        artist: &str,
        album: &str,
        album_artist: &str,
        year: u32,
        genre: &str,
        track_no: u32,
        extra_tags: &[&str],
        with_pic: Option<&[u8]>,
        audio_frames: &[u8],
    ) -> Vec<u8> {
        let mut vc = Vec::with_capacity(256);
        let vendor = b"moosik-test";
        vc.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        vc.extend_from_slice(vendor);
        let mut tags = vec![
            format!("TITLE={title}"),
            format!("ARTIST={artist}"),
            format!("ALBUM={album}"),
            format!("ALBUMARTIST={album_artist}"),
            format!("DATE={year}"),
            format!("GENRE={genre}"),
            format!("TRACKNUMBER={track_no}"),
        ];
        for &et in extra_tags {
            tags.push(et.to_string());
        }
        vc.extend_from_slice(&(tags.len() as u32).to_le_bytes());
        for t in &tags {
            vc.extend_from_slice(&(t.len() as u32).to_le_bytes());
            vc.extend_from_slice(t.as_bytes());
        }

        let mut out = Vec::with_capacity(42 + 4 + vc.len() + with_pic.map_or(0, |p| p.len() + 40) + audio_frames.len());
        out.extend_from_slice(b"fLaC");
        out.extend_from_slice(&[0x00, 0x00, 0x00, 34]);
        out.extend_from_slice(&4096u16.to_be_bytes());
        out.extend_from_slice(&4096u16.to_be_bytes());
        out.extend_from_slice(&[0, 0, 14]);
        out.extend_from_slice(&[0, 0, 14]);
        let packed: u64 = (44_100u64 << 44) | (1u64 << 41) | (15u64 << 36) | 45_056u64;
        out.extend_from_slice(&packed.to_be_bytes());
        out.extend_from_slice(&[0u8; 16]);

        let vc_len = vc.len() as u32;
        out.push(if with_pic.is_some() { 0x04 } else { 0x84 });
        out.push(((vc_len >> 16) & 0xFF) as u8);
        out.push(((vc_len >> 8) & 0xFF) as u8);
        out.push((vc_len & 0xFF) as u8);
        out.extend_from_slice(&vc);

        if let Some(jpg) = with_pic {
            let mime = b"image/jpeg";
            let mut pic = Vec::with_capacity(32 + mime.len() + jpg.len());
            pic.extend_from_slice(&3u32.to_be_bytes());
            pic.extend_from_slice(&(mime.len() as u32).to_be_bytes());
            pic.extend_from_slice(mime);
            pic.extend_from_slice(&0u32.to_be_bytes());
            pic.extend_from_slice(&32u32.to_be_bytes());
            pic.extend_from_slice(&32u32.to_be_bytes());
            pic.extend_from_slice(&24u32.to_be_bytes());
            pic.extend_from_slice(&0u32.to_be_bytes());
            pic.extend_from_slice(&(jpg.len() as u32).to_be_bytes());
            pic.extend_from_slice(jpg);
            let plen = pic.len() as u32;
            out.push(0x86);
            out.push(((plen >> 16) & 0xFF) as u8);
            out.push(((plen >> 8) & 0xFF) as u8);
            out.push((plen & 0xFF) as u8);
            out.extend_from_slice(&pic);
        }

        out.extend_from_slice(audio_frames);
        out
    }

    fn assert_songs_bit_exact(a: &[Song], b: &[Song]) {
        assert_eq!(a.len(), b.len(), "song count mismatch");
        for (i, (sa, sb)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(sa.path, sb.path, "song[{i}] path");
            assert_eq!(sa.size, sb.size, "song[{i}] size");
            assert_eq!(sa.mtime, sb.mtime, "song[{i}] mtime");
            assert_eq!(sa.title, sb.title, "song[{i}] title");
            assert_eq!(sa.artist, sb.artist, "song[{i}] artist");
            assert_eq!(sa.album, sb.album, "song[{i}] album");
            assert_eq!(sa.album_artist, sb.album_artist, "song[{i}] album_artist");
            assert_eq!(sa.year, sb.year, "song[{i}] year");
            assert_eq!(sa.genre, sb.genre, "song[{i}] genre");
            assert_eq!(sa.track, sb.track, "song[{i}] track");
            assert_eq!(sa.disc, sb.disc, "song[{i}] disc");
            assert_eq!(sa.seconds.map(f32::to_bits), sb.seconds.map(f32::to_bits), "song[{i}] seconds bits");
        }
    }

    #[test]
    fn v163r2_piece1_exact_parity_against_3a03dc0() {
        let dir = std::env::temp_dir().join(format!("moosik_p1_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("a/b")).unwrap();
        std::fs::create_dir_all(dir.join("unicode")).unwrap();

        let audio_tpl = synth_silent_flac_frames();
        let img = image::RgbImage::from_fn(32, 32, |x, y| image::Rgb([(x * 7) as u8, (y * 7) as u8, 128]));
        let mut jpg = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut jpg), image::ImageFormat::Jpeg).unwrap();

        let f1 = dir.join("a/b/01_cover_rg.flac");
        std::fs::write(
            &f1,
            synth_tagged_flac(
                "Étude No. 6",
                "Chopin",
                "12 Études",
                "Frédéric Chopin",
                1995,
                "Classical",
                6,
                &["REPLAYGAIN_TRACK_GAIN=-6.50 dB", "REPLAYGAIN_TRACK_PEAK=0.98125"],
                Some(&jpg),
                &audio_tpl,
            ),
        )
        .unwrap();

        let f2 = dir.join("unicode/02_tr_jp.flac");
        std::fs::write(
            &f2,
            synth_tagged_flac(
                "İstanbul Kelvin 退廃的人生讃歌",
                "YOASOBI",
                "THE BOOK",
                "YOASOBI",
                2021,
                "J-Pop",
                2,
                &[],
                None,
                &audio_tpl,
            ),
        )
        .unwrap();

        // Untagged FLAC whose artist/title comes from youtube::store::lookup
        let f3 = dir.join("a/yt_untagged.flac");
        {
            let mut raw = Vec::new();
            raw.extend_from_slice(b"fLaC");
            raw.extend_from_slice(&[0x80, 0x00, 0x00, 34]);
            raw.extend_from_slice(&4096u16.to_be_bytes());
            raw.extend_from_slice(&4096u16.to_be_bytes());
            raw.extend_from_slice(&[0, 0, 14, 0, 0, 14]);
            let packed: u64 = (44_100u64 << 44) | (1u64 << 41) | (15u64 << 36) | 45_056u64;
            raw.extend_from_slice(&packed.to_be_bytes());
            raw.extend_from_slice(&[0u8; 16]);
            raw.extend_from_slice(&audio_tpl);
            std::fs::write(&f3, raw).unwrap();
        }
        let yt_rec = crate::youtube::store::file(&crate::moosik_dir());
        crate::youtube::store::record(
            &yt_rec,
            &f3,
            &crate::youtube::Info {
                id: "dQw4w9WgXcQ".into(),
                title: "YT Track".into(),
                artist: "YT Channel".into(),
                album: "YouTube".into(),
                duration: Some(1.0),
                url: "https://www.youtube.com/watch?v=dQw4w9WgXcQ".into(),
                video_asked: None,
            },
        )
        .unwrap();

        for k in 0..40u32 {
            let sub = dir.join(format!("alb_{}", k / 5));
            std::fs::create_dir_all(&sub).unwrap();
            let p = sub.join(format!("{:02}.flac", k % 5 + 1));
            std::fs::write(
                &p,
                synth_tagged_flac(
                    &format!("Song {k} İ"),
                    &format!("Artist {}", k / 10),
                    &format!("Album {}", k / 5),
                    &format!("Artist {}", k / 10),
                    1990 + (k % 30),
                    ["Rock", "Jazz", "Classical", "   "][(k % 4) as usize],
                    k % 5 + 1,
                    &[],
                    if k % 7 == 0 { Some(&jpg) } else { None },
                    &audio_tpl,
                ),
            )
            .unwrap();
        }

        // 1. Compare `read_metadata` + `Track::load_many` + `read_library_song` bit-for-bit against `3a03dc0`
        let check_paths: Vec<PathBuf> = vec![f1.clone(), f2.clone(), f3.clone()]
            .into_iter()
            .chain((0..16u32).map(|k| dir.join(format!("alb_{}/{:02}.flac", k / 5, k % 5 + 1))))
            .collect();
        let loaded_many = crate::Track::load_many(check_paths.clone());
        assert_eq!(loaded_many.len(), check_paths.len());
        for (p, tr_new) in check_paths.iter().zip(loaded_many.iter()) {
            let m_old = old_3a03dc0_read_metadata(p);
            assert_eq!(tr_new.title, m_old.title);
            assert_eq!(tr_new.artist, m_old.artist);
            assert_eq!(tr_new.album, m_old.album);
            assert_eq!(tr_new.year, m_old.year);
            assert_eq!(tr_new.genre, m_old.genre);
            assert_eq!(tr_new.track_number, m_old.track_number);
            assert_eq!(tr_new.duration, m_old.duration);
            assert_eq!(tr_new.sample_rate, m_old.sample_rate);
            assert_eq!(tr_new.channels, m_old.channels);
            assert_eq!(tr_new.bit_depth, m_old.bit_depth);
            assert_eq!(tr_new.bitrate, m_old.bitrate);
            assert_eq!(tr_new.file_size, m_old.file_size);
            assert_eq!(tr_new.codec, m_old.codec);
            assert_eq!(tr_new.lossless, m_old.lossless);
            assert_eq!(tr_new.rg_track_gain.map(f32::to_bits), m_old.rg_track_gain.map(f32::to_bits));
            assert_eq!(tr_new.rg_album_gain.map(f32::to_bits), m_old.rg_album_gain.map(f32::to_bits));
            assert_eq!(tr_new.rg_track_peak.map(f32::to_bits), m_old.rg_track_peak.map(f32::to_bits));
            assert_eq!(tr_new.rg_album_peak.map(f32::to_bits), m_old.rg_album_peak.map(f32::to_bits));

            let r_old = old_3a03dc0_shell_read(p);
            let r_new = crate::read_library_song(p);
            assert_eq!((&r_new.0, &r_new.1, &r_new.2, &r_new.3, r_new.4, &r_new.5, r_new.6, r_new.7, r_new.8.map(f32::to_bits)),
                       (&r_old.0, &r_old.1, &r_old.2, &r_old.3, r_old.4, &r_old.5, r_old.6, r_old.7, r_old.8.map(f32::to_bits)));
        }

        // 2. Compare `scan` + rescan against `old_3a03dc0_scan` + `old_3a03dc0_shell_read`
        let empty = Library { folders: vec![dir.clone()], songs: Vec::new(), tags: TAGS };
        let cancel = AtomicBool::new(false);
        let (p_old, p_new) = (Progress::default(), Progress::default());
        let lib_old = old_3a03dc0_scan(&empty, crate::audio_formats::is_importable, old_3a03dc0_shell_read, &cancel, &p_old).unwrap();
        let lib_new = scan(&empty, crate::audio_formats::is_importable, crate::read_library_song, &cancel, &p_new).unwrap();
        assert_eq!(p_old.seen.load(Ordering::Relaxed), p_new.seen.load(Ordering::Relaxed));
        assert_eq!(p_old.read.load(Ordering::Relaxed), p_new.read.load(Ordering::Relaxed));
        assert_songs_bit_exact(&lib_old.songs, &lib_new.songs);

        // Rescan with 0 changes
        let (p_old2, p_new2) = (Progress::default(), Progress::default());
        let rescan_old = old_3a03dc0_scan(&lib_old, crate::audio_formats::is_importable, old_3a03dc0_shell_read, &cancel, &p_old2).unwrap();
        let rescan_new = scan(&lib_old, crate::audio_formats::is_importable, crate::read_library_song, &cancel, &p_new2).unwrap();
        assert_eq!(p_new2.read.load(Ordering::Relaxed), 0);
        assert_eq!(rescan_old.folders, rescan_new.folders);
        assert_eq!(rescan_old.songs, rescan_new.songs);

        // 3. Compare `albums`, `artists`, `genres`, `search`, `smart`, `similar` on a rich 1,500-song corpus
        let mut big_songs = lib_old.songs.clone();
        for i in 0..1_500usize {
            big_songs.push(Song {
                path: PathBuf::from(format!("M:/Artist_{}/Album_{}/{:02}.flac", i % 37, i % 113, i % 11)),
                size: 1000 + i as u64,
                mtime: 1_700_000_000 + i as u64,
                title: match i % 6 {
                    0 => format!("İzmir Night {i}"),
                    1 => format!("12 Études No. {i}"),
                    2 => format!("退廃的人生讃歌 {i}"),
                    3 => format!("Kelvin Scale {i}"),
                    _ => format!("Synthetic Piece {i}"),
                },
                artist: if i % 2 == 0 { format!("Artist {}", i % 37) } else { format!("ARTIST {}", i % 37) },
                album: format!("Album {}", i % 113),
                album_artist: if i % 9 == 0 { Some(String::new()) } else if i % 5 == 0 { Some(format!("Ensemble {}", i % 19)) } else { None },
                disc: None,
                year: (i % 7 != 0).then_some(1975 + (i % 50) as u32),
                genre: match i % 5 {
                    0 => None,
                    1 => Some("   ".into()),
                    2 => Some("Jazz".into()),
                    3 => Some("jazz".into()),
                    _ => Some("Electronic".into()),
                },
                track: (i % 13 != 0).then_some((i % 12) as u32 + 1),
                seconds: Some(180.0 + (i % 90) as f32),
                added: 1_700_000_000 + ((i * 7) % 400) as u64,
            });
        }
        let big = Library { folders: vec![dir.clone()], songs: big_songs, tags: TAGS };

        assert_eq!(albums(&big), old_3a03dc0_albums(&big));
        assert_eq!(genres(&big), old_3a03dc0_genres(&big));

        for q in [
            "",
            "   ",
            "synthetic piece 12",
            "ARTIST 5 album",
            "études",
            "ÉTUDES 1",
            "izmir",
            "İZMİR",
            "i\u{307}zmir",
            "kelvin",
            "Kelvin",
            "退廃的 yoasobi",
            "nonexistent_token_999",
        ] {
            assert_eq!(search(&big, q), old_3a03dc0_search(&big, q), "search mismatch for query={q:?}");
        }

        let now = 1_800_000_000u64;
        let stat = |p: &Path| -> (u32, u64) {
            let h = p.to_string_lossy().bytes().fold(0u64, |a, b| a.wrapping_mul(131).wrapping_add(b as u64));
            let plays = (h % 15) as u32;
            let last = if plays == 0 { 0 } else { now - ((h % 180) * 86_400) };
            (plays, last)
        };
        let otd = |s: &Song| s.year.is_some_and(|y| y % 4 == 0);
        for w in [Smart::MostPlayed, Smart::RecentlyAdded, Smart::NeverPlayed, Smart::RecentlyPlayed, Smart::Forgotten, Smart::OnThisDay] {
            assert_eq!(smart(&big, w, stat, now, otd), old_3a03dc0_smart(&big, w, stat, now, otd), "smart mismatch for {w:?}");
        }

        let bpm_none = |_: &Path| None;
        let bpm_some = |p: &Path| -> Option<f32> {
            let h = p.to_string_lossy().bytes().fold(0u32, |a, b| a.wrapping_mul(33).wrapping_add(b as u32));
            (h % 3 != 0).then_some(80.0 + (h % 90) as f32)
        };
        for seed_idx in [0usize, 1, 2, 50, 205] {
            let seed = &big.songs[seed_idx];
            for n in [0usize, 1, 8, 30, 50] {
                assert_eq!(similar(&big, seed, bpm_none, n), old_3a03dc0_similar(&big, seed, bpm_none, n), "similar(none) seed={seed_idx} n={n}");
                assert_eq!(similar(&big, seed, bpm_some, n), old_3a03dc0_similar(&big, seed, bpm_some, n), "similar(bpm) seed={seed_idx} n={n}");
            }
        }

        let _ = std::fs::remove_file(&yt_rec);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "Piece 1 alternating Old/New F6 end-to-end benchmark"]
    fn v163r2_piece1_f6_ab_bench() {
        use rayon::prelude::*;
        use std::io::Write as _;
        use std::time::Instant;

        let log_dir = Path::new(r"C:\Users\PC\Programming\moosik-v160-home\notes-162-analysis\gemini-v163r2\logs");
        let _ = std::fs::create_dir_all(log_dir);
        let mut log_f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(log_dir.join("piece1_library_f6_ab.log"))
            .unwrap();
        let mut emit = |s: &str| {
            eprintln!("{s}");
            let _ = writeln!(log_f, "{s}");
        };

        let med_worst = |v: &[f64]| -> (f64, f64) {
            let mut c = v.to_vec();
            c.sort_by(f64::total_cmp);
            let m = if c.len() % 2 == 1 { c[c.len() / 2] } else { 0.5 * (c[c.len() / 2 - 1] + c[c.len() / 2]) };
            (m, *c.last().unwrap())
        };

        let audio_tpl = synth_silent_flac_frames();
        let genres_list = ["Rock", "Electronic", "Classical", "Jazz", "Vocaloid", "Pop", "Ambient", "Soundtrack"];

        for &(n_albums, tracks_per_album) in &[(2_000usize, 5usize), (20_000usize, 5usize)] {
            let total_songs = n_albums * tracks_per_album;
            let dir = std::env::temp_dir().join(format!("moosik_p1_f6_{n_albums}_{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let lib_root = dir.join("music");
            std::fs::create_dir_all(&lib_root).unwrap();
            let n_artists = (n_albums / 10).max(20);

            let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap();
            pool.install(|| {
                (0..n_albums).into_par_iter().for_each(|alb_i| {
                    let art_i = alb_i % n_artists;
                    let artist = format!("Synth Artist {art_i:04}");
                    let album = format!("Synth Album {alb_i:05}");
                    let year = 1980 + (alb_i % 46) as u32;
                    let genre = genres_list[alb_i % genres_list.len()];
                    let adir = lib_root.join(format!("artist_{art_i:04}")).join(format!("album_{alb_i:05}"));
                    std::fs::create_dir_all(&adir).unwrap();
                    for tr in 1..=tracks_per_album {
                        let title = format!("Piece {alb_i:05}-{tr:02}");
                        let bytes = synth_tagged_flac(&title, &artist, &album, &artist, year, genre, tr as u32, &[], None, &audio_tpl);
                        std::fs::write(adir.join(format!("{tr:02}.flac")), bytes).unwrap();
                    }
                });
            });

            let empty = Library { folders: vec![lib_root.clone()], songs: Vec::new(), tags: TAGS };
            let cancel = AtomicBool::new(false);

            let mut old_scan_ms = Vec::new();
            let mut new_scan_ms = Vec::new();
            let mut old_rescan_ms = Vec::new();
            let mut new_rescan_ms = Vec::new();
            let mut built_lib = Library::default();

            for pair in 0..3usize {
                if pair % 2 == 0 {
                    let p = Progress::default();
                    let t = Instant::now();
                    let l_old = old_3a03dc0_scan(&empty, crate::audio_formats::is_importable, old_3a03dc0_shell_read, &cancel, &p).unwrap();
                    old_scan_ms.push(t.elapsed().as_secs_f64() * 1e3);

                    let p2 = Progress::default();
                    let t = Instant::now();
                    let l_new = scan(&empty, crate::audio_formats::is_importable, crate::read_library_song, &cancel, &p2).unwrap();
                    new_scan_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_songs_bit_exact(&l_old.songs, &l_new.songs);

                    let t = Instant::now();
                    let r_old = old_3a03dc0_scan(&l_old, crate::audio_formats::is_importable, old_3a03dc0_shell_read, &cancel, &Progress::default()).unwrap();
                    old_rescan_ms.push(t.elapsed().as_secs_f64() * 1e3);

                    let t = Instant::now();
                    let r_new = scan(&l_old, crate::audio_formats::is_importable, crate::read_library_song, &cancel, &Progress::default()).unwrap();
                    new_rescan_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(r_old.songs, r_new.songs);
                    built_lib = r_new;
                } else {
                    let p2 = Progress::default();
                    let t = Instant::now();
                    let l_new = scan(&empty, crate::audio_formats::is_importable, crate::read_library_song, &cancel, &p2).unwrap();
                    new_scan_ms.push(t.elapsed().as_secs_f64() * 1e3);

                    let p = Progress::default();
                    let t = Instant::now();
                    let l_old = old_3a03dc0_scan(&empty, crate::audio_formats::is_importable, old_3a03dc0_shell_read, &cancel, &p).unwrap();
                    old_scan_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_songs_bit_exact(&l_old.songs, &l_new.songs);

                    let t = Instant::now();
                    let r_new = scan(&l_old, crate::audio_formats::is_importable, crate::read_library_song, &cancel, &Progress::default()).unwrap();
                    new_rescan_ms.push(t.elapsed().as_secs_f64() * 1e3);

                    let t = Instant::now();
                    let r_old = old_3a03dc0_scan(&l_old, crate::audio_formats::is_importable, old_3a03dc0_shell_read, &cancel, &Progress::default()).unwrap();
                    old_rescan_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(r_old.songs, r_new.songs);
                    built_lib = r_new;
                }
            }

            let mut stats_map: HashMap<PathBuf, (u32, u64)> = HashMap::new();
            let now_s = 1_800_000_000u64;
            for (i, s) in built_lib.songs.iter().enumerate().step_by(3) {
                stats_map.insert(s.path.clone(), ((i % 12) as u32 + 1, now_s - ((i % 200) as u64) * 86_400));
            }
            let stat_fn = |p: &Path| stats_map.get(p).copied().unwrap_or((0, 0));

            let mut old_alb_ms = Vec::new();
            let mut new_alb_ms = Vec::new();
            let mut old_s_hit_ms = Vec::new();
            let mut new_s_hit_ms = Vec::new();
            let mut old_s_miss_ms = Vec::new();
            let mut new_s_miss_ms = Vec::new();
            let mut old_most_ms = Vec::new();
            let mut new_most_ms = Vec::new();
            let mut old_forg_ms = Vec::new();
            let mut new_forg_ms = Vec::new();
            let mut old_sim_ms = Vec::new();
            let mut new_sim_ms = Vec::new();
            let mut old_load31_ms = Vec::new();
            let mut new_load31_ms = Vec::new();

            let picks31: Vec<PathBuf> = built_lib.songs.iter().step_by(built_lib.songs.len() / 31).take(31).map(|s| s.path.clone()).collect();

            for pair in 0..5usize {
                let even = pair % 2 == 0;
                if even {
                    let t = Instant::now(); let ao = old_3a03dc0_albums(&built_lib); old_alb_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let an = albums(&built_lib); new_alb_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(ao, an);

                    let t = Instant::now(); let ho = old_3a03dc0_search(&built_lib, "synth artist 0015"); old_s_hit_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let hn = search(&built_lib, "synth artist 0015"); new_s_hit_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(ho, hn);

                    let t = Instant::now(); let mo = old_3a03dc0_search(&built_lib, "nonexistent_query_xyz"); old_s_miss_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let mn = search(&built_lib, "nonexistent_query_xyz"); new_s_miss_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(mo, mn);

                    let t = Instant::now(); let smo = old_3a03dc0_smart(&built_lib, Smart::MostPlayed, stat_fn, now_s, |_| false); old_most_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let smn = smart(&built_lib, Smart::MostPlayed, stat_fn, now_s, |_| false); new_most_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(smo, smn);

                    let t = Instant::now(); let sfo = old_3a03dc0_smart(&built_lib, Smart::Forgotten, stat_fn, now_s, |_| false); old_forg_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let sfn = smart(&built_lib, Smart::Forgotten, stat_fn, now_s, |_| false); new_forg_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(sfo, sfn);

                    let t = Instant::now(); let sio = old_3a03dc0_similar(&built_lib, &built_lib.songs[0], |_| None, 50); old_sim_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let sin = similar(&built_lib, &built_lib.songs[0], |_| None, 50); new_sim_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(sio, sin);

                    let t = Instant::now(); let lo: Vec<_> = picks31.iter().map(old_3a03dc0_read_metadata).collect(); old_load31_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let ln = crate::Track::load_many(picks31.clone()); new_load31_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(lo.len(), ln.len());
                } else {
                    let t = Instant::now(); let an = albums(&built_lib); new_alb_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let ao = old_3a03dc0_albums(&built_lib); old_alb_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(ao, an);

                    let t = Instant::now(); let hn = search(&built_lib, "synth artist 0015"); new_s_hit_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let ho = old_3a03dc0_search(&built_lib, "synth artist 0015"); old_s_hit_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(ho, hn);

                    let t = Instant::now(); let mn = search(&built_lib, "nonexistent_query_xyz"); new_s_miss_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let mo = old_3a03dc0_search(&built_lib, "nonexistent_query_xyz"); old_s_miss_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(mo, mn);

                    let t = Instant::now(); let smn = smart(&built_lib, Smart::MostPlayed, stat_fn, now_s, |_| false); new_most_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let smo = old_3a03dc0_smart(&built_lib, Smart::MostPlayed, stat_fn, now_s, |_| false); old_most_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(smo, smn);

                    let t = Instant::now(); let sfn = smart(&built_lib, Smart::Forgotten, stat_fn, now_s, |_| false); new_forg_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let sfo = old_3a03dc0_smart(&built_lib, Smart::Forgotten, stat_fn, now_s, |_| false); old_forg_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(sfo, sfn);

                    let t = Instant::now(); let sin = similar(&built_lib, &built_lib.songs[0], |_| None, 50); new_sim_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let sio = old_3a03dc0_similar(&built_lib, &built_lib.songs[0], |_| None, 50); old_sim_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(sio, sin);

                    let t = Instant::now(); let ln = crate::Track::load_many(picks31.clone()); new_load31_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    let t = Instant::now(); let lo: Vec<_> = picks31.iter().map(old_3a03dc0_read_metadata).collect(); old_load31_ms.push(t.elapsed().as_secs_f64() * 1e3);
                    assert_eq!(lo.len(), ln.len());
                }
            }

            let row = |name: &str, o: &[f64], n: &[f64]| -> String {
                let (om, ow) = med_worst(o);
                let (nm, nw) = med_worst(n);
                format!(
                    "  {name:<24}: OLD med={om:8.2} worst={ow:8.2} ms | NEW med={nm:8.2} worst={nw:8.2} ms | speedup={:.2}x",
                    om / nm.max(1e-6)
                )
            };

            emit(&format!(
                "=== PIECE 1 F6 A/B [{n_albums} albums / {total_songs} songs] (interleaved Old/New, 0 diffs) ===\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                row("initial_scan", &old_scan_ms, &new_scan_ms),
                row("rescan_unchanged", &old_rescan_ms, &new_rescan_ms),
                row("albums_group", &old_alb_ms, &new_alb_ms),
                row("search_hit", &old_s_hit_ms, &new_s_hit_ms),
                row("search_miss", &old_s_miss_ms, &new_s_miss_ms),
                row("smart_most_played", &old_most_ms, &new_most_ms),
                row("smart_forgotten", &old_forg_ms, &new_forg_ms),
                row("similar_top50", &old_sim_ms, &new_sim_ms),
                row("load_31_tracks_queue", &old_load31_ms, &new_load31_ms),
            ));

            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
