//! 1.6.3: the whole library, checked — Measure and the long-term spectrum
//! of every song, in the background, kept in Moosik's folder so a stopped
//! check carries on where it stopped and a changed file is checked again.
//! What it finds: damaged FLAC, padded bit depth, a lossless file cut off
//! like a lossy encoder's, heavy clipping, a squashed DR, an inverted-looking
//! channel, and songs that are the same master twice.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Row {
    pub path: PathBuf,
    pub size: u64,
    pub mtime: u64,
    pub seconds: f64,
    pub lufs: Option<f64>,
    pub true_peak: f64,
    pub dr: Option<f64>,
    pub clips: u32,
    pub overs: u32,
    /// Bits declared, bits used.
    pub bits: Option<(u32, u32)>,
    pub md5_ok: Option<bool>,
    pub correlation: Option<f64>,
    /// Where the long-term spectrum falls off a cliff, Hz (None: it doesn't).
    pub cutoff: Option<f32>,
    pub lossless: bool,
    pub error: Option<String>,
}

fn stamp(p: &Path) -> (u64, u64) {
    std::fs::metadata(p).map_or((0, 0), |m| {
        (m.len(), m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs()))
    })
}

fn is_lossless(p: &Path) -> bool {
    matches!(p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(),
        Some("flac" | "wav" | "aif" | "aiff" | "alac" | "ape" | "wv" | "dsf" | "dff"))
}

/// Where third-octave levels fall off a cliff above 10 kHz: the first band
/// from which every band up is 50 dB or more under the 1–4 kHz level.
pub fn cutoff_of(bands: &[(f32, f32)]) -> Option<f32> {
    let mid: Vec<f32> = bands.iter().filter(|(f, _)| (1000.0..=4000.0).contains(f)).map(|b| b.1).collect();
    if mid.is_empty() {
        return None;
    }
    let refl = mid.iter().sum::<f32>() / mid.len() as f32;
    let high: Vec<&(f32, f32)> = bands.iter().filter(|(f, _)| *f >= 10_000.0).collect();
    (0..high.len()).find(|&i| high[i..].iter().all(|b| b.1 < refl - 50.0)).map(|i| high[i].0)
}

/// Check one song.
pub fn check(path: &Path, cancel: &AtomicBool) -> Row {
    let (size, mtime) = stamp(path);
    let mut row = Row { path: path.to_path_buf(), size, mtime, lossless: is_lossless(path), ..Default::default() };
    let progress = AtomicU32::new(0);
    match crate::measure::measure(path, cancel, &progress) {
        Ok(r) => {
            row.seconds = r.seconds;
            row.lufs = r.integrated;
            row.true_peak = r.true_peak;
            row.dr = r.dr;
            row.clips = r.clips;
            row.overs = r.overs;
            row.bits = r.declared_bits.zip(r.used_bits);
            row.md5_ok = r.md5_ok;
            row.correlation = r.correlation;
        }
        Err(e) => {
            row.error = Some(e);
            return row;
        }
    }
    if row.lossless {
        second_pass(&mut row, crate::measure::ltas(path, cancel, &progress), cancel.load(Ordering::Relaxed));
    }
    row
}

/// The long-term spectrum's answer into `row`. Stopped part way, the row
/// says so ("cancelled"), so it is neither kept nor taken as done; another
/// failure only leaves the cutoff unknown.
fn second_pass(row: &mut Row, r: Result<crate::measure::Ltas, String>, cancelled: bool) {
    match r {
        Ok(l) => row.cutoff = cutoff_of(&l.bands),
        Err(e) if cancelled => row.error = Some(e),
        Err(_) => {}
    }
}

/// What a row says, worst first; empty when nothing stands out.
pub fn findings(r: &Row) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(e) = &r.error {
        out.push(format!("could not be read: {e}"));
        return out;
    }
    if r.md5_ok == Some(false) {
        out.push("damaged: does not match its MD5".into());
    }
    if r.lossless && let Some(c) = r.cutoff && c < 19_000.0 {
        out.push(format!("lossless but cut off near {:.0} kHz: probably from a lossy file", c / 1000.0));
    }
    if let Some((d, u)) = r.bits && u > 0 && u < d {
        out.push(format!("{d}-bit file using {u} bits"));
    }
    if let Some(c) = r.correlation && c < -0.3 {
        out.push(format!("one channel may be inverted (correlation {c:+.2})"));
    }
    if r.clips >= 10 {
        out.push(format!("{} clipped runs", r.clips));
    }
    if let Some(dr) = r.dr && dr < 6.5 {
        out.push(format!("squashed: DR{}", dr.round()));
    }
    out
}

/// Songs that look like the same master: the same length to a tenth of a
/// second, loudness to 0.05 LU and true peak to 0.05 dB.
pub fn duplicates(rows: &[Row]) -> Vec<Vec<usize>> {
    let mut idx: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].error.is_none() && rows[i].lufs.is_some()).collect();
    idx.sort_by(|&a, &b| rows[a].seconds.total_cmp(&rows[b].seconds));
    let same = |a: &Row, b: &Row| (a.seconds - b.seconds).abs() < 0.1
        && (a.lufs.unwrap_or(0.0) - b.lufs.unwrap_or(0.0)).abs() < 0.05
        && (a.true_peak - b.true_peak).abs() < 0.05;
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (k, &i) in idx.iter().enumerate() {
        if groups.iter().any(|g| g.contains(&i)) {
            continue;
        }
        let g: Vec<usize> = std::iter::once(i)
            .chain(idx[k + 1..].iter().copied().take_while(|&j| rows[j].seconds - rows[i].seconds < 0.1).filter(|&j| same(&rows[i], &rows[j])))
            .collect();
        if g.len() > 1 {
            groups.push(g);
        }
    }
    groups
}

/// The rows as CSV, findings joined with "; ".
pub fn to_csv(rows: &[Row]) -> String {
    let q = |s: &str| format!("\"{}\"", s.replace('"', "\"\""));
    let opt = |v: Option<f64>, d: usize| v.map_or(String::new(), |x| format!("{x:.d$}"));
    let mut s = String::from("path,seconds,lufs,true_peak_dbtp,dr,clipped_runs,overs,bits_declared,bits_used,md5_ok,correlation,cutoff_hz,findings\n");
    for r in rows {
        s += &format!("{},{:.2},{},{:.2},{},{},{},{},{},{},{},{},{}\n",
            q(&r.path.to_string_lossy()), r.seconds, opt(r.lufs, 2), r.true_peak, opt(r.dr, 1), r.clips, r.overs,
            r.bits.map_or(String::new(), |b| b.0.to_string()), r.bits.map_or(String::new(), |b| b.1.to_string()),
            r.md5_ok.map_or(String::new(), |b| b.to_string()), opt(r.correlation, 3),
            r.cutoff.map_or(String::new(), |c| format!("{c:.0}")), q(&findings(r).join("; ")));
    }
    s
}

pub fn file(moosik: &Path) -> PathBuf {
    moosik.join("audit.json")
}

pub fn load(moosik: &Path) -> Vec<Row> {
    std::fs::read_to_string(file(moosik)).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

fn save(moosik: &Path, rows: &[Row]) {
    let f = file(moosik);
    let tmp = f.with_extension("json.tmp");
    if let Ok(s) = serde_json::to_string(rows)
        && std::fs::write(&tmp, s).is_ok()
    {
        let _ = std::fs::rename(&tmp, &f);
    }
}

/// This run's rows, and what was checked before and not seen this time
/// (kept at every save, so quitting part way loses nothing).
fn with_unseen(rows: &[Row], before: &[Row], seen: &std::collections::HashSet<PathBuf>) -> Vec<Row> {
    let mut all = rows.to_vec();
    all.extend(before.iter().filter(|b| !seen.contains(&b.path)).cloned());
    all
}

/// A check of many songs running on its own thread, one song at a time.
pub struct Job {
    pub rows: Arc<Mutex<Vec<Row>>>,
    pub done: Arc<AtomicUsize>,
    pub total: usize,
    pub cancel: Arc<AtomicBool>,
    pub finished: Arc<AtomicBool>,
}

impl Job {
    /// Check `songs`, reusing what an earlier check found for files that
    /// have not changed; the results are kept every few songs and at the end.
    pub fn start(moosik: PathBuf, songs: Vec<PathBuf>) -> Job {
        let before = load(&moosik);
        let rows = Arc::new(Mutex::new(Vec::new()));
        let done = Arc::new(AtomicUsize::new(0));
        let cancel = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let job = Job { rows: rows.clone(), done: done.clone(), total: songs.len(), cancel: cancel.clone(), finished: finished.clone() };
        let _ = std::thread::Builder::new().name("library-check".into()).spawn(move || {
            let mut prior_index = std::collections::HashMap::<PathBuf, usize>::with_capacity(before.len());
            for (idx, row) in before.iter().enumerate() {
                prior_index.entry(row.path.clone()).or_insert(idx);
            }
            let mut seen = std::collections::HashSet::<PathBuf>::with_capacity(songs.len());
            let mut newly_checked = 0usize;
            for p in songs {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let (size, mtime) = stamp(&p);
                let reused = prior_index
                    .get(&p)
                    .map(|&idx| &before[idx])
                    .filter(|r| {
                        r.size == size
                            && r.mtime == mtime
                            && r.error.as_deref() != Some("cancelled")
                            && (r.error.is_none() || size > 0 || mtime > 0)
                    })
                    .cloned();
                let was_reused = reused.is_some();
                let row = reused.unwrap_or_else(|| check(&p, &cancel));
                if cancel.load(Ordering::Relaxed) && row.error.as_deref() == Some("cancelled") {
                    break;
                }
                seen.insert(row.path.clone());
                if !was_reused {
                    newly_checked += 1;
                }
                let snap = rows.lock().ok().map(|mut r| {
                    r.push(row);
                    (!was_reused && newly_checked % 20 == 0).then(|| with_unseen(&r, &before, &seen))
                }).flatten();
                // Written outside the lock: the UI reads `rows` every frame.
                if let Some(snap) = snap {
                    save(&moosik, &snap);
                }
                done.fetch_add(1, Ordering::Relaxed);
            }
            if let Ok(r) = rows.lock() {
                save(&moosik, &with_unseen(&r, &before, &seen));
            }
            finished.store(true, Ordering::Relaxed);
        });
        job
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(seconds: f64, lufs: f64, tp: f64) -> Row {
        Row { seconds, lufs: Some(lufs), true_peak: tp, ..Default::default() }
    }

    #[test]
    fn a_checkpoint_keeps_the_rows_of_earlier_checks() {
        let at = |p: &str| Row { path: PathBuf::from(p), ..Default::default() };
        let before = vec![at("a"), at("b"), at("c")];
        let now = vec![at("b"), at("d")];
        let seen: std::collections::HashSet<PathBuf> = now.iter().map(|r| r.path.clone()).collect();
        let all = with_unseen(&now, &before, &seen);
        let names: Vec<_> = all.iter().map(|r| r.path.to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["b", "d", "a", "c"]);
    }

    #[test]
    fn a_stop_during_the_second_pass_is_not_kept_as_done() {
        let mut r = Row { lossless: true, ..row(200.0, -8.0, 0.5) };
        second_pass(&mut r, Err("cancelled".into()), true);
        assert_eq!(r.error.as_deref(), Some("cancelled"));
        let mut r = Row { lossless: true, ..row(200.0, -8.0, 0.5) };
        second_pass(&mut r, Err("bad packet".into()), false);
        assert_eq!((r.error, r.cutoff), (None, None), "another failure leaves only the cutoff unknown");
    }

    #[test]
    fn a_lossy_shelf_is_found_and_a_full_spectrum_is_not() {
        let full: Vec<(f32, f32)> = crate::measure::third_octaves().into_iter().map(|f| (f, -30.0 - f / 2000.0)).collect();
        assert_eq!(cutoff_of(&full), None);
        let cut: Vec<(f32, f32)> = full.iter().map(|&(f, l)| (f, if f > 15_000.0 { -120.0 } else { l })).collect();
        assert_eq!(cutoff_of(&cut).map(|c| c.round()), Some(16_000.0));
    }

    #[test]
    fn findings_name_what_stands_out() {
        let mut r = Row { lossless: true, cutoff: Some(16_000.0), md5_ok: Some(false), dr: Some(5.0), bits: Some((24, 16)), ..row(200.0, -8.0, 0.5) };
        let f = findings(&r).join(" | ");
        assert!(f.contains("MD5") && f.contains("16 kHz") && f.contains("24-bit") && f.contains("DR5"), "{f}");
        r = row(200.0, -14.0, -1.0);
        r.dr = Some(11.0);
        assert!(findings(&r).is_empty());
    }

    #[test]
    fn the_same_master_twice_is_grouped() {
        let rows = vec![row(200.0, -9.0, -0.3), row(120.0, -12.0, -1.0), row(200.04, -9.02, -0.31), row(200.05, -11.0, -0.3)];
        assert_eq!(duplicates(&rows), vec![vec![0, 2]]);
    }

    #[test]
    fn csv_quotes_paths_and_findings() {
        let mut r = row(1.0, -10.0, -1.0);
        r.path = PathBuf::from("C:/Music/a \"b\", c.flac");
        let s = to_csv(&[r]);
        assert!(s.lines().nth(1).unwrap().starts_with("\"C:/Music/a \"\"b\"\", c.flac\",1.00,-10.00"));
    }

    #[test]
    fn r2_10_library_check_reuses_unchanged_failed_file() {
        let root = std::env::temp_dir().join(format!("moosik-r2-10-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let bad = root.join("broken.flac");
        std::fs::write(&bad, vec![0xDEu8; 64 * 1024]).unwrap();
        let (size, mtime) = stamp(&bad);
        assert!(size > 0 && mtime > 0);
        let cached = Row {
            path: bad.clone(),
            size,
            mtime,
            lossless: true,
            error: Some("cached-failure-sentinel".into()),
            ..Default::default()
        };
        save(&root, &[cached]);

        let job = Job::start(root.clone(), vec![bad.clone()]);
        while !job.finished.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let rows = job.rows.lock().unwrap().clone();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].error.as_deref(),
            Some("cached-failure-sentinel"),
            "unchanged failed file was re-decoded instead of reusing cached failure: {:?}",
            rows[0].error
        );
    }

    #[test]
    fn r2_10_library_check_lookup_and_merge_is_not_quadratic() {
        let root = std::env::temp_dir().join(format!("moosik-r2-10-scale-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        // 4000 unchanged cached rows: in O(n^2), Vec::find + final merge do ~32M PathBuf compares.
        // Plus 4000 extra previously-seen rows not in this run so the merge has to filter them too.
        let n = 4000usize;
        let songs: Vec<PathBuf> = (0..n).map(|i| root.join(format!("missing_song_{i:05}.flac"))).collect();
        let mut before: Vec<Row> = songs
            .iter()
            .map(|p| Row { path: p.clone(), size: 0, mtime: 0, seconds: 180.0, ..Default::default() })
            .collect();
        for i in 0..n {
            before.push(Row {
                path: root.join(format!("earlier_only_{i:05}.flac")),
                size: 1234,
                mtime: 5678,
                seconds: 180.0,
                ..Default::default()
            });
        }
        save(&root, &before);

        let t0 = std::time::Instant::now();
        let job = Job::start(root.clone(), songs);
        while !job.finished.load(Ordering::Relaxed) {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let elapsed = t0.elapsed();
        let saved = load(&root);
        let _ = std::fs::remove_dir_all(&root);
        eprintln!("[r2_10] 4000 cached + 4000 retained finished in {:.1} ms (saved {} rows)", elapsed.as_secs_f64() * 1e3, saved.len());
        assert_eq!(saved.len(), 2 * n);
        assert!(
            elapsed < std::time::Duration::from_millis(1200),
            "O(n^2) lookup/merge/save took {:.1} ms for {n} cached rows",
            elapsed.as_secs_f64() * 1e3
        );
    }
}
