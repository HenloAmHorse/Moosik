//! Your year in music: a log of the songs that counted (half played, or four
//! minutes, the ListenBrainz rule) and what it adds up to. The log stays in
//! Moosik's folder; nothing is sent.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Listen {
    /// Unix seconds when it started.
    pub t: u64,
    /// Local date and hour then: (year, month, day, hour).
    pub at: (u16, u16, u16, u16),
    pub artist: String,
    pub title: String,
    pub album: String,
    pub secs: f32,
}

fn file(moosik: &Path) -> PathBuf { moosik.join("listens.jsonl") }

pub fn log(moosik: &Path, l: &Listen) {
    let _ = std::fs::create_dir_all(moosik);
    if let Ok(line) = serde_json::to_string(l)
        && let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(file(moosik))
    {
        let _ = writeln!(f, "{line}");
    }
}

/// Every listen logged; a damaged line is skipped, not fatal.
pub fn read(moosik: &Path) -> Vec<Listen> {
    std::fs::read_to_string(file(moosik)).unwrap_or_default().lines()
        .filter_map(|l| serde_json::from_str(l).ok()).collect()
}

/// (year, month, day, hour) on the wall clock.
pub fn local_now() -> (u16, u16, u16, u16) {
    #[cfg(windows)]
    {
        // SAFETY: GetLocalTime only writes the struct it is given.
        unsafe {
            let mut st: windows_sys::Win32::Foundation::SYSTEMTIME = std::mem::zeroed();
            windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut st);
            (st.wYear, st.wMonth, st.wDay, st.wHour)
        }
    }
    #[cfg(not(windows))]
    {
        // ponytail: UTC hour and no date off Windows.
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        (1970, 1, 1, (secs / 3600 % 24) as u16)
    }
}

/// Days since 1970-01-01 for a civil date (Howard Hinnant's algorithm).
fn day_number(y: u16, m: u16, d: u16) -> i64 {
    let (y, m, d) = (y as i64 - (m <= 2) as i64, m as i64, d as i64);
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146_097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719_468
}

#[derive(Debug, Default, PartialEq)]
pub struct Summary {
    pub listens: usize,
    pub hours: f32,
    /// (name, listens), most first, five at most.
    pub artists: Vec<(String, usize)>,
    /// (title, artist, listens).
    pub songs: Vec<(String, String, usize)>,
    /// (album, artist, listens).
    pub albums: Vec<(String, String, usize)>,
    pub artist_count: usize,
    pub by_hour: [usize; 24],
    pub days: usize,
    /// The longest run of days in a row with a listen.
    pub streak: usize,
}

fn top<K: Clone + Ord + std::hash::Hash>(m: HashMap<K, usize>) -> Vec<(K, usize)> {
    let mut v: Vec<_> = m.into_iter().collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    v.truncate(5);
    v
}

/// The listens of `year` (or all of them).
pub fn summarize(listens: &[Listen], year: Option<u16>) -> Summary {
    let ls: Vec<&Listen> = listens.iter().filter(|l| year.is_none_or(|y| l.at.0 == y)).collect();
    let mut s = Summary { listens: ls.len(), ..Default::default() };
    let (mut artists, mut songs, mut albums) = (HashMap::new(), HashMap::new(), HashMap::new());
    let mut days = Vec::new();
    for l in &ls {
        s.hours += l.secs / 3600.0;
        *artists.entry(l.artist.clone()).or_insert(0) += 1;
        *songs.entry((l.title.clone(), l.artist.clone())).or_insert(0) += 1;
        if !l.album.is_empty() && l.album != "Unknown Album" {
            *albums.entry((l.album.clone(), l.artist.clone())).or_insert(0) += 1;
        }
        s.by_hour[l.at.3.min(23) as usize] += 1;
        days.push(day_number(l.at.0, l.at.1, l.at.2));
    }
    s.artist_count = artists.len();
    s.artists = top(artists);
    s.songs = top(songs).into_iter().map(|((t, a), n)| (t, a, n)).collect();
    s.albums = top(albums).into_iter().map(|((t, a), n)| (t, a, n)).collect();
    days.sort();
    days.dedup();
    s.days = days.len();
    let mut run = 0;
    for (i, d) in days.iter().enumerate() {
        run = if i > 0 && days[i - 1] + 1 == *d { run + 1 } else { 1 };
        s.streak = s.streak.max(run);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn l(at: (u16, u16, u16, u16), artist: &str, title: &str) -> Listen {
        Listen { t: 0, at, artist: artist.into(), title: title.into(), album: "Album".into(), secs: 1800.0 }
    }

    #[test]
    fn a_year_adds_up_its_artists_songs_hours_and_longest_streak() {
        let ls = vec![
            l((2026, 2, 27, 23), "Aimer", "残響散歌"),
            l((2026, 2, 28, 23), "Aimer", "残響散歌"),
            l((2026, 3, 1, 8), "YOASOBI", "アイドル"), // over the month end: still in a row
            l((2026, 3, 1, 9), "Aimer", "Ref:rain"),
            l((2026, 3, 5, 23), "YOASOBI", "アイドル"),
            l((2025, 12, 31, 23), "Old", "Last year"),
        ];
        let s = summarize(&ls, Some(2026));
        assert_eq!(s.listens, 5);
        assert_eq!(s.hours, 2.5);
        assert_eq!(s.artists, [("Aimer".to_string(), 3), ("YOASOBI".to_string(), 2)]);
        assert_eq!(s.songs[0], ("アイドル".to_string(), "YOASOBI".to_string(), 2));
        assert_eq!(s.by_hour[23], 3);
        assert_eq!((s.days, s.streak), (4, 3));
        assert_eq!(summarize(&ls, None).listens, 6);
        assert_eq!(day_number(1970, 1, 1), 0);
        assert_eq!(day_number(2000, 3, 1) - day_number(2000, 2, 28), 2, "leap year");
    }

    #[test]
    fn the_log_round_trips_and_skips_a_damaged_line() {
        let dir = std::env::temp_dir().join(format!("moosik-wrapped-{}", std::process::id()));
        let a = l((2026, 10, 28, 1), "a", "b");
        log(&dir, &a);
        std::fs::OpenOptions::new().append(true).open(file(&dir)).unwrap().write_all(b"{broken\n").unwrap();
        log(&dir, &a);
        assert_eq!(read(&dir), [a.clone(), a]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
