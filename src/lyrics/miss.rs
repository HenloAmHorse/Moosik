//! Tracks every lyrics source answered "nothing" for, kept on disk so an
//! automatic lookup is not repeated on every start.
//!
//! Only a real "nothing" is kept: a lookup that failed (a source down or
//! rate-limited) said nothing about whether the lyrics exist. An entry is
//! keyed by the file's path, size and modification time, so a retagged or
//! replaced file is looked up again, and it expires after 30 days, since the
//! databases grow.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// How long a "nothing" stands before the track is looked up again.
pub const EXPIRY: Duration = Duration::from_secs(30 * 24 * 60 * 60);

/// Where the misses live: `~/.moosik/lyrics-miss.json`. A test build never
/// touches the user's profile.
pub fn default_file() -> PathBuf { profile_file("lyrics-miss.json") }

/// `name` in `~/.moosik`, or in the test profile for a test build.
pub(super) fn profile_file(name: &str) -> PathBuf {
    #[cfg(test)]
    return crate::spectrum::test_profile::root().join(".moosik").join(name);
    #[cfg(not(test))]
    std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME")).map_or_else(|| PathBuf::from("."), PathBuf::from)
        .join(".moosik").join(name)
}

/// The misses file, read on first use.
pub struct Misses {
    file: PathBuf,
    /// Key to when it was written, in seconds since the epoch.
    map: Option<HashMap<String, u64>>,
}

impl Misses {
    /// No disk access until the first question.
    pub fn new(file: PathBuf) -> Self { Misses { file, map: None } }

    /// The track had a fresh "nothing" recorded, and is unchanged since.
    pub fn is_fresh(&mut self, track: &Path, query: &str, now: SystemTime) -> bool {
        let Some(k) = key(track, query) else { return false };
        self.entries(now).get(&k).is_some_and(|&at| !expired(at, now))
    }

    /// Note that every source answered "nothing" for `track`.
    pub fn record(&mut self, track: &Path, query: &str, now: SystemTime) -> std::io::Result<()> {
        let Some(k) = key(track, query) else { return Ok(()) };
        self.entries(now).insert(k, secs(now));
        self.write()
    }

    /// Drop `track`'s entry, if it has one: it has lyrics after all.
    pub fn forget(&mut self, track: &Path, query: &str) -> std::io::Result<()> {
        let Some(k) = key(track, query) else { return Ok(()) };
        if self.entries(SystemTime::now()).remove(&k).is_none() { return Ok(()); }
        self.write()
    }

    /// The entries, read once. A missing or unreadable file is no entries;
    /// expired ones are dropped as it is read, so the file does not only grow.
    // ponytail: an entry for a file that is later replaced stays until it
    // expires; the file holds at most 30 days of misses.
    fn entries(&mut self, now: SystemTime) -> &mut HashMap<String, u64> {
        let file = &self.file;
        self.map.get_or_insert_with(|| {
            let mut m: HashMap<String, u64> = std::fs::read(file).ok()
                .and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
            m.retain(|_, at| !expired(*at, now));
            m
        })
    }

    /// Write a temporary file beside the real one and rename it over, so the
    /// file is never seen half-written.
    fn write(&self) -> std::io::Result<()> {
        let Some(m) = &self.map else { return Ok(()) };
        write_json(&self.file, m)
    }
}

/// Write `value` to a temporary file beside `file` and rename it over.
pub(super) fn write_json(file: &Path, value: &impl serde::Serialize) -> std::io::Result<()> {
    if let Some(dir) = file.parent() { std::fs::create_dir_all(dir)?; }
    let tmp = file.with_extension("json.saving");
    let r = std::fs::write(&tmp, serde_json::to_vec(value).map_err(std::io::Error::other)?)
        .and_then(|_| std::fs::rename(&tmp, file));
    if r.is_err() { let _ = std::fs::remove_file(&tmp); }
    r
}

/// `path|size|modified`, or `None` for a file that cannot be read.
/// The file as it is, and what was asked for it: corrected tags (or tags
/// from outside the file) are a new question.
pub(super) fn key(track: &Path, query: &str) -> Option<String> {
    let m = std::fs::metadata(track).ok()?;
    Some(format!("{}|{}|{}|{}", track.display(), m.len(), secs(m.modified().ok()?), query))
}

pub(super) fn secs(t: SystemTime) -> u64 { t.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs()) }

pub(super) fn expired(at: u64, now: SystemTime) -> bool { secs(now).saturating_sub(at) >= EXPIRY.as_secs() }

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch folder, removed on drop.
    struct Scratch(PathBuf);
    impl Scratch {
        fn new(tag: &str) -> Self {
            let d = std::env::temp_dir().join(format!(
                "moosik_miss_{tag}_{}_{:?}", std::process::id(), std::thread::current().id()));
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

    #[test]
    fn a_miss_survives_a_restart() {
        let s = Scratch::new("round");
        let song = s.song(b"abc");
        let file = s.0.join("profile").join("lyrics-miss.json");
        let now = SystemTime::now();
        let mut m = Misses::new(file.clone());
        assert!(!m.is_fresh(&song, "", now));
        m.record(&song, "", now).unwrap();
        assert!(!file.with_extension("json.saving").exists(), "the temporary file is renamed over");
        assert!(Misses::new(file.clone()).is_fresh(&song, "", now));
        // Found after all: gone, on disk too.
        m.forget(&song, "").unwrap();
        // Corrected tags are a new question.
        m.record(&song, "Artist|Title|", now).unwrap();
        assert!(m.is_fresh(&song, "Artist|Title|", now));
        assert!(!m.is_fresh(&song, "Artist|Title (fixed)|", now));
        m.forget(&song, "Artist|Title|").unwrap();
        assert!(!Misses::new(file).is_fresh(&song, "", now));
    }

    #[test]
    fn a_miss_expires_after_30_days() {
        let s = Scratch::new("expiry");
        let song = s.song(b"abc");
        let file = s.0.join("lyrics-miss.json");
        let then = SystemTime::now();
        Misses::new(file.clone()).record(&song, "", then).unwrap();
        assert!(Misses::new(file.clone()).is_fresh(&song, "", then + EXPIRY - Duration::from_secs(60)));
        assert!(!Misses::new(file).is_fresh(&song, "", then + EXPIRY));
    }

    #[test]
    fn a_changed_file_is_a_new_key() {
        let s = Scratch::new("key");
        let song = s.song(b"abc");
        let file = s.0.join("lyrics-miss.json");
        let now = SystemTime::now();
        let mut m = Misses::new(file);
        m.record(&song, "", now).unwrap();
        let k = key(&song, "").unwrap();
        // Another size.
        s.song(b"abcd");
        assert_ne!(key(&song, "").unwrap(), k);
        assert!(!m.is_fresh(&song, "", now));
        // Same size, another modification time.
        s.song(b"abc");
        let f = std::fs::File::options().write(true).open(&song).unwrap();
        f.set_modified(UNIX_EPOCH + Duration::from_secs(1_000_000)).unwrap();
        drop(f);
        assert_ne!(key(&song, "").unwrap(), k);
        assert!(!m.is_fresh(&song, "", now));
    }

    #[test]
    fn a_missing_or_corrupt_file_is_no_misses() {
        let s = Scratch::new("corrupt");
        let song = s.song(b"abc");
        let now = SystemTime::now();
        assert!(!Misses::new(s.0.join("absent.json")).is_fresh(&song, "", now));
        let file = s.0.join("lyrics-miss.json");
        std::fs::write(&file, b"{not json").unwrap();
        let mut m = Misses::new(file.clone());
        assert!(!m.is_fresh(&song, "", now));
        // And a write replaces it with a good one.
        m.record(&song, "", now).unwrap();
        assert!(Misses::new(file).is_fresh(&song, "", now));
    }

    /// Never the real profile, from a test.
    #[test]
    fn a_test_build_keeps_misses_out_of_the_profile() {
        let f = default_file();
        if let Some(home) = crate::spectrum::test_profile::owner_moosik_dir() {
            assert!(!f.starts_with(home), "{}", f.display());
        }
    }
}