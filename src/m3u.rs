//! M3U / M3U8 playlists, so playlists move between Moosik and other players.

use std::path::{Path, PathBuf};

pub fn is_playlist(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("m3u") || e.eq_ignore_ascii_case("m3u8"))
}

/// The files a playlist names, in order. Relative entries are taken from the
/// playlist's folder; `file:` URLs are decoded; web addresses are skipped.
pub fn parse(text: &str, base: &Path) -> Vec<PathBuf> {
    text.trim_start_matches('\u{feff}').lines().map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let l = match l.get(..8) {
                Some(s) if s.eq_ignore_ascii_case("file:///") => percent_decode(&l[8..]),
                _ if l.contains("://") => return None,
                _ => l.to_string(),
            };
            let p = PathBuf::from(l);
            Some(if p.is_absolute() { p } else { base.join(p) })
        })
        .collect()
}

/// Read a playlist file. Not UTF-8 (an old `.m3u` in the system code page)
/// is read lossily rather than refused.
pub fn read(path: &Path) -> Result<Vec<PathBuf>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path.parent().unwrap_or(Path::new("."));
    Ok(parse(&String::from_utf8_lossy(&bytes), base))
}

/// An extended M3U8: `(path, seconds, "artist - title")` per entry, absolute paths.
pub fn write(entries: &[(PathBuf, Option<f32>, String)]) -> String {
    let mut s = String::from("#EXTM3U\n");
    for (p, secs, name) in entries {
        s.push_str(&format!("#EXTINF:{},{}\n{}\n", secs.map_or(-1, |x| x.round() as i64), name.replace('\n', " "), p.display()));
    }
    s
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(v) = s.get(i + 1..i + 3).and_then(|h| u8::from_str_radix(h, 16).ok())
        {
            out.push(v);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_playlist_round_trips_and_reads_what_other_players_write() {
        let entries = vec![
            (PathBuf::from("C:/Music/週末/01 夜に駆ける.flac"), Some(261.4), "YOASOBI - 夜に駆ける".to_string()),
            (PathBuf::from("C:/Music/b.mp3"), None, "b".to_string()),
        ];
        let text = write(&entries);
        assert!(text.starts_with("#EXTM3U\n#EXTINF:261,YOASOBI - 夜に駆ける\n"));
        assert_eq!(parse(&text, Path::new("D:/x")), [entries[0].0.clone(), entries[1].0.clone()]);

        let foreign = "\u{feff}#EXTM3U\r\n#EXTINF:10,x\r\nsub/a.flac\r\n\r\nfile:///C:/My%20Music/%E9%80%B1.ogg\r\nhttps://example.com/s.mp3\r\n";
        assert_eq!(parse(foreign, Path::new("C:/lists")), [
            Path::new("C:/lists").join("sub/a.flac"),
            PathBuf::from("C:/My Music/週.ogg"),
        ]);
    }
}
