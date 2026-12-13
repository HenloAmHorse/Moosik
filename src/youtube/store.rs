//! What Moosik knows about audio it got from YouTube, by file: title,
//! artist, album and where it came from. yt-dlp cannot write tags into the
//! file without ffmpeg, so this stands in for them; it is consulted only for
//! a file that has no tags of its own. One JSON file, saved whole.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Info {
    pub id: String,
    pub title: String,
    pub artist: String,
    pub album: String,
    pub duration: Option<f32>,
    pub url: String,
    /// The size its music video was last asked for at, so one YouTube has
    /// no taller version of is not fetched again for nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub video_asked: Option<u32>,
}

/// The records, loaded once and kept in step with the file.
static RECORDS: Mutex<Option<(PathBuf, HashMap<String, Info>)>> = Mutex::new(None);

fn key(path: &Path) -> String {
    path.to_string_lossy().to_lowercase()
}

fn with<T>(file: &Path, f: impl FnOnce(&mut HashMap<String, Info>) -> T) -> T {
    let mut g = RECORDS.lock().unwrap_or_else(|p| p.into_inner());
    if g.as_ref().is_none_or(|(p, _)| p != file) {
        // One that cannot be read is set aside, not saved over by the next record.
        let map = crate::load_json(file);
        *g = Some((file.to_path_buf(), map));
    }
    f(&mut g.as_mut().expect("just loaded").1)
}

/// The record file in a Moosik folder.
pub fn file(moosik: &Path) -> PathBuf {
    moosik.join("youtube.json")
}

/// What is known about `path`, if it came from YouTube.
pub fn lookup(records: &Path, path: &Path) -> Option<Info> {
    with(records, |m| m.get(&key(path)).cloned())
}

/// Remember where `path` came from; written aside, flushed, then moved into place.
pub fn record(records: &Path, path: &Path, info: &Info) -> Result<(), String> {
    with(records, |m| {
        m.insert(key(path), info.clone());
        save(records, m)
    })
}

/// Forget these files (pruned from the cache), so the records do not grow
/// for ever. Saved only if one was known.
pub fn forget(records: &Path, paths: &[PathBuf]) -> Result<(), String> {
    with(records, |m| {
        let n = m.len();
        for p in paths {
            m.remove(&key(p));
        }
        if m.len() == n { Ok(()) } else { save(records, m) }
    })
}

fn save(records: &Path, m: &HashMap<String, Info>) -> Result<(), String> {
    let text = serde_json::to_string_pretty(m).map_err(|e| e.to_string())?;
    if let Some(d) = records.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    crate::write_atomic(records, text).map_err(|e| format!("{}: {e}", records.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_record_survives_a_reload_and_ignores_case() {
        let dir = std::env::temp_dir().join(format!("moosik-ytstore-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let f = file(&dir);
        let info = Info { id: "jNQXAC9IVRw".into(), title: "Me at the zoo".into(), artist: "jawed".into(), album: "YouTube".into(), duration: Some(19.0), url: "u".into(), video_asked: None };
        record(&f, Path::new(r"C:\Cache\jNQXAC9IVRw.webm"), &info).unwrap();
        *RECORDS.lock().unwrap() = None; // as if Moosik had restarted
        assert_eq!(lookup(&f, Path::new(r"c:\cache\JNQXAC9IVRW.WEBM")), Some(info));
        assert_eq!(lookup(&f, Path::new(r"C:\Cache\other.webm")), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn info(id: &str) -> Info {
        Info { id: id.into(), title: "t".into(), artist: "a".into(), album: "YouTube".into(), duration: None, url: "u".into(), video_asked: None }
    }

    /// Pruned cache files lose their records; a download's record stays.
    #[test]
    fn pruned_files_are_forgotten() {
        let dir = crate::spectrum::test_profile::root().join("ytstore-forget");
        let f = file(&dir);
        let (cached, kept) = (Path::new(r"C:\Cache\aaa.webm"), Path::new(r"C:\Music\Moosik\b [bbb].webm"));
        record(&f, cached, &info("aaa")).unwrap();
        record(&f, kept, &info("bbb")).unwrap();
        forget(&f, &[cached.to_path_buf(), PathBuf::from(r"C:\Cache\aaa.jpg")]).unwrap();
        *RECORDS.lock().unwrap() = None;
        assert_eq!(lookup(&f, cached), None);
        assert_eq!(lookup(&f, kept), Some(info("bbb")));
    }

    /// A record file that does not read is set aside, not replaced by a
    /// one-entry map on the next arrival.
    #[test]
    fn an_unreadable_record_file_is_kept() {
        let dir = crate::spectrum::test_profile::root().join("ytstore-corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        let f = file(&dir);
        std::fs::write(&f, "{ not json").unwrap();
        *RECORDS.lock().unwrap() = None;
        record(&f, Path::new(r"C:\Cache\ccc.webm"), &info("ccc")).unwrap();
        let aside = std::fs::read_dir(&dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().contains(".corrupt-")).count();
        assert_eq!(aside, 1, "the old records are kept as .corrupt-*");
    }
}
