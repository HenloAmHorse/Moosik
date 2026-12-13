//! Lyrics an automatic lookup found, kept on disk so a later session shows
//! them without asking the sources again.
//!
//! The twin of [`super::miss`]: the same key (the file's path, size and
//! modification time, and the tags asked with), the same 30-day expiry, and
//! the same write — a temporary file renamed over. Only what
//! `LyricsWindow::apply` reads is kept, so a cached find is shown exactly as
//! the lookup's answer was.

use super::Hit;
use super::miss::{expired, key, secs, write_json};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub use super::miss::EXPIRY;

/// At most this many finds are kept; the oldest go first. Each holds a whole
/// sheet, so unlike the misses the file is capped by count, not only by age.
pub const MAX_ENTRIES: usize = 1000;

/// Where the finds live: `~/.moosik/lyrics-hit.json`, beside the misses.
pub fn default_file() -> PathBuf { super::miss::profile_file("lyrics-hit.json") }

/// One find, as written.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Stored {
    /// When it was written, in seconds since the epoch.
    at: u64,
    source: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    artist: String,
    #[serde(default)]
    album: String,
    #[serde(default)]
    synced: Option<String>,
    #[serde(default)]
    plain: Option<String>,
    #[serde(default)]
    romaji: Option<String>,
    #[serde(default)]
    translation: Option<String>,
}

impl Stored {
    fn of(h: &Hit, at: u64) -> Self {
        Stored {
            at,
            source: h.source.to_string(),
            title: h.title.clone(),
            artist: h.artist.clone(),
            album: h.album.clone(),
            synced: h.synced.clone(),
            plain: h.plain.clone(),
            romaji: h.romaji.clone(),
            translation: h.translation.clone(),
        }
    }

    fn hit(&self) -> Hit {
        Hit {
            source: source_name(&self.source),
            title: self.title.clone(),
            artist: self.artist.clone(),
            album: self.album.clone(),
            synced: self.synced.clone(),
            plain: self.plain.clone(),
            romaji: self.romaji.clone(),
            translation: self.translation.clone(),
            ..Default::default()
        }
    }
}

/// `Hit::source` is a `&'static str`: the sources' own names.
// ponytail: a name no source has (only a test's fake) is leaked, a few bytes
// per cached find shown.
fn source_name(s: &str) -> &'static str {
    [super::lrclib::NAME, super::netease::NAME, super::qq::NAME].into_iter()
        .find(|n| *n == s)
        .unwrap_or_else(|| &*Box::leak(s.to_string().into_boxed_str()))
}

/// The finds file, read on first use.
pub struct Hits {
    file: PathBuf,
    map: Option<HashMap<String, Stored>>,
}

impl Hits {
    /// No disk access until the first question.
    pub fn new(file: PathBuf) -> Self { Hits { file, map: None } }

    /// The find recorded for `track` under `query`, if it is fresh and the
    /// file is unchanged since.
    pub fn get(&mut self, track: &Path, query: &str, now: SystemTime) -> Option<Hit> {
        let k = key(track, query)?;
        self.entries(now).get(&k).filter(|s| !expired(s.at, now)).map(Stored::hit)
    }

    /// Keep what the lookup found for `track`.
    pub fn record(&mut self, track: &Path, query: &str, hit: &Hit, now: SystemTime) -> std::io::Result<()> {
        let Some(k) = key(track, query) else { return Ok(()) };
        let m = self.entries(now);
        m.insert(k, Stored::of(hit, secs(now)));
        if m.len() > MAX_ENTRIES {
            let mut ages: Vec<(u64, String)> = m.iter().map(|(k, s)| (s.at, k.clone())).collect();
            ages.sort_unstable();
            for (_, k) in ages.into_iter().take(m.len() - MAX_ENTRIES) { m.remove(&k); }
        }
        self.write()
    }

    /// Drop `track`'s find, if it has one: a later lookup found nothing.
    pub fn forget(&mut self, track: &Path, query: &str) -> std::io::Result<()> {
        let Some(k) = key(track, query) else { return Ok(()) };
        if self.entries(SystemTime::now()).remove(&k).is_none() { return Ok(()); }
        self.write()
    }

    /// The entries, read once. A missing or unreadable file is no entries;
    /// expired ones are dropped as it is read.
    fn entries(&mut self, now: SystemTime) -> &mut HashMap<String, Stored> {
        let file = &self.file;
        self.map.get_or_insert_with(|| {
            let mut m: HashMap<String, Stored> = std::fs::read(file).ok()
                .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            m.retain(|_, s| !expired(s.at, now));
            m
        })
    }

    fn write(&self) -> std::io::Result<()> {
        let Some(m) = &self.map else { return Ok(()) };
        write_json(&self.file, m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    /// A scratch folder, removed on drop.
    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!(
                "moosik_hit_{tag}_{}_{:?}", std::process::id(), std::thread::current().id()));
            let _ = std::fs::remove_dir_all(&d);
            std::fs::create_dir_all(&d).unwrap();
            Scratch(d)
        }
        fn song(&self, bytes: &[u8]) -> PathBuf {
            let p = self.0.join("song.flac");
            std::fs::write(&p, bytes).unwrap();
            p
        }
    }
    impl Drop for Scratch {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    fn found() -> Hit {
        Hit {
            source: super::super::lrclib::NAME,
            title: "Title".into(),
            artist: "Artist".into(),
            album: "Album".into(),
            synced: Some("[00:01.00]words".into()),
            plain: Some("words".into()),
            romaji: Some("[00:01.00]romaji".into()),
            translation: Some("[00:01.00]translated".into()),
            ..Default::default()
        }
    }

    /// Every field `apply` reads comes back as it went in.
    fn same(a: &Hit, b: &Hit) -> bool {
        (a.source, &a.title, &a.artist, &a.album, &a.synced, &a.plain, &a.romaji, &a.translation)
            == (b.source, &b.title, &b.artist, &b.album, &b.synced, &b.plain, &b.romaji, &b.translation)
    }

    #[test]
    fn a_hit_survives_a_restart() {
        let s = Scratch::new("round");
        let song = s.song(b"abc");
        let file = s.0.join("profile").join("lyrics-hit.json");
        let now = SystemTime::now();
        let mut h = Hits::new(file.clone());
        assert!(h.get(&song, "", now).is_none());
        h.record(&song, "", &found(), now).unwrap();
        assert!(!file.with_extension("json.saving").exists(), "the temporary file is renamed over");
        let back = Hits::new(file.clone()).get(&song, "", now).expect("kept");
        assert!(same(&back, &found()), "{back:?}");
        // Corrected tags are a new question.
        assert!(h.get(&song, "Artist|Title|", now).is_none());
        h.forget(&song, "").unwrap();
        assert!(Hits::new(file).get(&song, "", now).is_none());
    }

    #[test]
    fn a_hit_expires_after_30_days() {
        let s = Scratch::new("expiry");
        let song = s.song(b"abc");
        let file = s.0.join("lyrics-hit.json");
        let then = SystemTime::now();
        Hits::new(file.clone()).record(&song, "", &found(), then).unwrap();
        assert!(Hits::new(file.clone()).get(&song, "", then + EXPIRY - Duration::from_secs(60)).is_some());
        assert!(Hits::new(file).get(&song, "", then + EXPIRY).is_none());
    }

    #[test]
    fn a_changed_file_is_a_new_key_for_hits() {
        let s = Scratch::new("key");
        let song = s.song(b"abc");
        let now = SystemTime::now();
        let mut h = Hits::new(s.0.join("lyrics-hit.json"));
        h.record(&song, "", &found(), now).unwrap();
        assert!(h.get(&song, "", now).is_some());
        // Another size.
        s.song(b"abcd");
        assert!(h.get(&song, "", now).is_none());
        // Same size, another modification time.
        s.song(b"abc");
        let f = std::fs::File::options().write(true).open(&song).unwrap();
        f.set_modified(UNIX_EPOCH + Duration::from_secs(1_000_000)).unwrap();
        drop(f);
        assert!(h.get(&song, "", now).is_none());
    }

    #[test]
    fn hits_are_capped_oldest_first() {
        let s = Scratch::new("cap");
        let file = s.0.join("lyrics-hit.json");
        let t0 = SystemTime::now();
        let mut h = Hits::new(file.clone());
        let songs: Vec<PathBuf> = (0..=MAX_ENTRIES).map(|i| {
            let p = s.0.join(format!("{i}.flac"));
            std::fs::write(&p, b"x").unwrap();
            p
        }).collect();
        // One write per record would be slow: fill the map, then write once.
        let m = h.entries(t0);
        for (i, p) in songs.iter().enumerate().take(MAX_ENTRIES) {
            m.insert(key(p, "").unwrap(), Stored::of(&found(), secs(t0) + i as u64));
        }
        h.record(&songs[MAX_ENTRIES], "", &found(), t0 + Duration::from_secs(MAX_ENTRIES as u64)).unwrap();
        let mut back = Hits::new(file);
        let now = t0 + Duration::from_secs(MAX_ENTRIES as u64);
        assert!(back.get(&songs[0], "", now).is_none(), "the oldest was kept");
        assert!(back.get(&songs[1], "", now).is_some());
        assert!(back.get(&songs[MAX_ENTRIES], "", now).is_some());
        assert_eq!(back.entries(now).len(), MAX_ENTRIES);
    }

    #[test]
    fn a_missing_or_corrupt_file_is_no_hits() {
        let s = Scratch::new("corrupt");
        let song = s.song(b"abc");
        let now = SystemTime::now();
        assert!(Hits::new(s.0.join("absent.json")).get(&song, "", now).is_none());
        let file = s.0.join("lyrics-hit.json");
        std::fs::write(&file, b"{not json").unwrap();
        let mut h = Hits::new(file.clone());
        assert!(h.get(&song, "", now).is_none());
        h.record(&song, "", &found(), now).unwrap();
        assert!(Hits::new(file).get(&song, "", now).is_some());
    }

    /// Never the real profile, from a test.
    #[test]
    fn a_test_build_keeps_hits_out_of_the_profile() {
        let f = default_file();
        if let Some(home) = crate::spectrum::test_profile::owner_moosik_dir() {
            assert!(!f.starts_with(home), "{}", f.display());
        }
    }
}
