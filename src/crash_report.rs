//! "Moosik crashed last time": two marker files and a banner.
//!
//! * `logs/running.json` is written at start and removed on a clean exit. If it
//!   is still there at the next start, that run never reached `on_exit`: killed,
//!   power cut, a hang that was ended from Task Manager, or a panic (release is
//!   `panic = "abort"`, so a panic never reaches `on_exit` either).
//! * `logs/crashed.json` is written by the panic hook. It tells a panic apart
//!   from the other abnormal exits.
//!
//! Each names the session log it belongs to, so the banner can offer that log's
//! tail as a report. Nothing here ever touches the network: the report goes to
//! the clipboard, and the user decides where to paste it.

use std::io::{Read as _, Seek as _, SeekFrom};
use std::path::Path;
use std::sync::Mutex;

const RUNNING: &str = "running.json";
const CRASHED: &str = "crashed.json";
/// How much of the log goes into a report.
const TAIL_LINES: usize = 300;
/// Longer lines are cut: one runaway line should not be the whole report.
const MAX_LINE_CHARS: usize = 400;
/// Only the end of the log is read; the tail is all a report uses.
const TAIL_BYTES: u64 = 512 * 1024;

/// What a marker file holds: the session log's file name (a name, never a
/// path) and when it was written, UTC.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Default)]
pub struct Marker {
    pub log: String,
    pub time: String,
    /// When Windows last started, Unix seconds (0: unknown). A run that never
    /// closed before the computer restarted was shut down with it, or lost
    /// power: not Moosik's doing, so no banner.
    #[serde(default)]
    pub boot: u64,
}

/// When this computer last started, Unix seconds; 0 if unknown.
fn boot_secs() -> u64 {
    #[cfg(windows)]
    {
        // SAFETY: no arguments; milliseconds since the system started.
        let up = unsafe { windows_sys::Win32::System::SystemInformation::GetTickCount64() } / 1000;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        now.saturating_sub(up)
    }
    #[cfg(not(windows))]
    {
        0
    }
}

/// Whether two boot times are the same start of the computer (they are worked
/// out from the clock and the uptime, so they wobble by a second or so).
fn same_boot(a: u64, b: u64) -> bool {
    a == 0 || b == 0 || a.abs_diff(b) <= 120
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// A panic was recorded.
    Panicked,
    /// The previous run started and never closed normally, with no panic.
    Unclean,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Previous {
    pub kind: Kind,
    pub marker: Marker,
}

/// The previous run's outcome, until the banner is dismissed.
static PREVIOUS: Mutex<Option<Previous>> = Mutex::new(None);
/// Set once the banner has been drawn and the panic marker removed.
static SHOWN: Mutex<(bool, bool)> = Mutex::new((false, false)); // (marker removed, copied)

fn marker_json(m: &Marker) -> String {
    serde_json::to_string(m).unwrap_or_default()
}

/// Read a marker. A file that exists but cannot be parsed still counts — a
/// half-written marker is still evidence — with an empty log name.
fn read_marker(path: &Path) -> Option<Marker> {
    let bytes = std::fs::read(path).ok()?;
    Some(serde_json::from_slice(&bytes).unwrap_or_else(|_| Marker {
        log: String::new(),
        time: "unknown".into(),
        boot: 0,
    }))
}

fn write_marker(path: &Path, m: &Marker) -> std::io::Result<()> {
    crate::write_atomic(path, marker_json(m))
}

/// The decision, kept apart from the file system so it can be tested.
///
/// A panic marker wins: after a panic the running marker is also left behind.
/// A panic marker alone (a worker panic in a debug build that unwound, then a
/// clean exit) is still a crash worth reporting.
fn classify(crashed: Option<Marker>, running: Option<Marker>) -> Option<Previous> {
    if let Some(marker) = crashed {
        return Some(Previous { kind: Kind::Panicked, marker });
    }
    running.map(|marker| Previous { kind: Kind::Unclean, marker })
}

/// Look at what the previous run left, then mark this run as running.
fn check_at_start_in(dir: &Path, this_log: &str, now: &str, boot: u64) -> Option<Previous> {
    let running = read_marker(&dir.join(RUNNING)).filter(|m| {
        let same = same_boot(m.boot, boot);
        if !same {
            crate::mlog!("crash   previous run ended with a restart of the computer; not reported");
        }
        same
    });
    let prev = classify(read_marker(&dir.join(CRASHED)), running);
    let _ = std::fs::create_dir_all(dir);
    let _ = write_marker(&dir.join(RUNNING), &Marker { log: this_log.into(), time: now.into(), boot });
    prev
}

fn this_log_name() -> String {
    crate::log::path()
        .and_then(|p| p.file_name())
        .and_then(|n| n.to_str())
        .unwrap_or("")
        .to_string()
}

/// Called once from `main`, after the log is open.
pub fn start() {
    let prev = check_at_start_in(&crate::log::dir(), &this_log_name(), &crate::log::utc_now(), boot_secs());
    if let Some(p) = &prev {
        crate::mlog!(
            "crash   previous run {} (log {}, {} UTC)",
            match p.kind { Kind::Panicked => "panicked", Kind::Unclean => "did not close normally" },
            if p.marker.log.is_empty() { "?" } else { &p.marker.log },
            p.marker.time
        );
    }
    if let Ok(mut g) = PREVIOUS.lock() {
        *g = prev;
    }
}

/// Called from `on_exit`: this run closed normally.
pub fn clean_exit() {
    let _ = std::fs::remove_file(crate::log::dir().join(RUNNING));
}

/// Called from the panic hook. One small file, no locks of ours.
pub fn mark_panicked(log_name: &str) {
    let dir = crate::log::dir();
    let _ = std::fs::create_dir_all(&dir);
    let _ = write_marker(&dir.join(CRASHED), &Marker { log: log_name.into(), time: crate::log::utc_now(), boot: boot_secs() });
}

/// Remove the panic marker if it is still the one shown, so a newer crash
/// recorded since is not thrown away with it.
fn consume_in(dir: &Path, shown: &Marker) {
    let p = dir.join(CRASHED);
    if read_marker(&p).as_ref() == Some(shown) {
        let _ = std::fs::remove_file(p);
    }
}

/// The last `n` lines of `text`, trimmed: trailing whitespace off every line,
/// blank lines off both ends, over-long lines cut.
fn tail(text: &str, n: usize) -> Vec<String> {
    let lines: Vec<&str> = text.lines().map(str::trim_end).collect();
    let end = lines.iter().rposition(|l| !l.is_empty()).map_or(0, |i| i + 1);
    let start = end.saturating_sub(n);
    lines[start..end]
        .iter()
        .skip_while(|l| l.is_empty())
        .map(|l| {
            if l.chars().count() > MAX_LINE_CHARS {
                let cut: String = l.chars().take(MAX_LINE_CHARS).collect();
                format!("{cut}…")
            } else {
                (*l).to_string()
            }
        })
        .collect()
}

/// The text that goes on the clipboard. `log_text` is `None` when the log
/// could not be read.
fn report(prev: &Previous, log_text: Option<&str>, version: &str, os: &str) -> String {
    // The panic marker is stamped when it happened; the running marker when
    // that run started.
    let what = match prev.kind {
        Kind::Panicked => "crashed (panic) at",
        Kind::Unclean => "did not close normally; it started",
    };
    let mut s = format!(
        "Moosik crash report\nversion   {version}\nos        {os}\nlast run  {what} {} UTC\n",
        prev.marker.time
    );
    match log_text {
        Some(t) => {
            let lines = tail(t, TAIL_LINES);
            s.push_str(&format!("--- last {} line(s) of {} ---\n", lines.len(), prev.marker.log));
            for l in lines {
                s.push_str(&l);
                s.push('\n');
            }
        }
        None => s.push_str("--- the session log could not be read ---\n"),
    }
    s
}

/// The end of a session log in `dir`, by name only: a name that is not one of
/// ours (a tampered marker, say) reads nothing rather than some other file.
fn read_log_tail(dir: &Path, name: &str) -> Option<String> {
    if !crate::log::is_session_log(name) {
        return None;
    }
    let mut f = std::fs::File::open(dir.join(name)).ok()?;
    let len = f.metadata().ok()?.len();
    let from = len.saturating_sub(TAIL_BYTES);
    f.seek(SeekFrom::Start(from)).ok()?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    // Started mid-line: drop the fragment.
    Some(if from > 0 { text.split_once('\n').map_or(String::new(), |(_, r)| r.to_string()) } else { text })
}

fn version() -> String {
    let label = env!("MOOSIK_BUILD_LABEL");
    if label.is_empty() {
        env!("MOOSIK_VERSION").to_string()
    } else {
        format!("{} {label}", env!("MOOSIK_VERSION"))
    }
}

/// Open the log folder in the system file browser.
pub fn open_log_folder() {
    let dir = crate::log::dir();
    let _ = std::fs::create_dir_all(&dir);
    #[cfg(windows)]
    // Never while a local translation runtime's pipe ends are
    // inheritable, or Explorer could hold them open.
    let _ = crate::lyrics::local_ai::contain::ordinary_spawn(
        std::process::Command::new("explorer").arg(&dir));
    #[cfg(target_os = "macos")]
    let _ = std::process::Command::new("open").arg(&dir).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = std::process::Command::new("xdg-open").arg(&dir).spawn();
}

/// A bar across the top of the window, styled like the yt-dlp one, while the
/// previous run's crash has not been dismissed. Non-blocking: everything
/// else keeps working beneath it.
pub fn banner(ctx: &egui::Context) {
    use egui::{Color32, Margin, RichText};
    let Some(prev) = PREVIOUS.lock().ok().and_then(|g| g.clone()) else { return };
    let dir = crate::log::dir();
    let copied = {
        let Ok(mut s) = SHOWN.lock() else { return };
        // Shown once is enough: the marker goes now, the banner stays until
        // dismissed.
        if !s.0 {
            s.0 = true;
            if prev.kind == Kind::Panicked {
                consume_in(&dir, &prev.marker);
            }
        }
        s.1
    };
    let red = Color32::from_rgb(0xc0, 0x39, 0x2b);
    let frame = egui::Frame::NONE.fill(red).inner_margin(Margin::symmetric(20, 10));
    let mut dismiss = false;
    egui::TopBottomPanel::top("crash_report").frame(frame).show_separator_line(false).show(ctx, |ui| {
        ui.horizontal(|ui| {
            let (title, detail) = match prev.kind {
                Kind::Panicked => ("⚠  Moosik crashed last time", "A report with the end of that session's log can be copied and pasted wherever you like."),
                Kind::Unclean => ("⚠  Moosik did not close normally last time", "It may have been closed from outside, or the computer lost power. The log may say more."),
            };
            ui.label(RichText::new(title).size(16.0).strong().color(Color32::WHITE));
            ui.label(RichText::new(detail).size(13.0).color(Color32::WHITE));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.add(egui::Button::new(RichText::new("Dismiss").size(14.0).color(Color32::WHITE)).fill(Color32::TRANSPARENT)).clicked() {
                    dismiss = true;
                }
                if ui.add(egui::Button::new(RichText::new("Open log folder").size(14.0).color(Color32::WHITE)).fill(Color32::TRANSPARENT)).clicked() {
                    open_log_folder();
                }
                let copy = if copied { "Copied ✓" } else { "Copy report" };
                if ui.add(egui::Button::new(RichText::new(copy).size(14.0).strong().color(red)).fill(Color32::WHITE))
                    .on_hover_text("Version, OS and the last 300 lines of that session's log. Nothing is sent anywhere.")
                    .clicked()
                {
                    let os = format!("{} {}", std::env::consts::OS, std::env::consts::ARCH);
                    let log = read_log_tail(&dir, &prev.marker.log);
                    ui.ctx().copy_text(report(&prev, log.as_deref(), &version(), &os));
                    if let Ok(mut s) = SHOWN.lock() {
                        s.1 = true;
                    }
                }
            });
        });
    });
    if dismiss && let Ok(mut g) = PREVIOUS.lock() {
        *g = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn scratch(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("moosik-crash-test-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn m(log: &str) -> Marker {
        Marker { log: log.into(), time: "2026-12-07 10:00:00".into(), boot: 0 }
    }

    #[test]
    fn a_marker_round_trips_through_its_file() {
        let d = scratch("roundtrip");
        let p = d.join(CRASHED);
        assert_eq!(read_marker(&p), None, "no file, no marker");
        let mk = m("moosik-20261207-100000.log");
        write_marker(&p, &mk).unwrap();
        assert_eq!(read_marker(&p), Some(mk.clone()));
        // A damaged marker is still a marker.
        std::fs::write(&p, b"{\"log\": \"moos").unwrap();
        assert_eq!(read_marker(&p).map(|x| x.log), Some(String::new()));
        // Consumed only while it is the one that was shown.
        write_marker(&p, &m("moosik-20261207-110000.log")).unwrap();
        consume_in(&d, &mk);
        assert!(p.exists(), "a newer crash must survive dismissing an older one");
        consume_in(&d, &m("moosik-20261207-110000.log"));
        assert!(!p.exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn classify_tells_a_panic_from_an_unclean_exit_from_a_clean_one() {
        assert_eq!(classify(None, None), None);
        assert_eq!(classify(None, Some(m("a"))), Some(Previous { kind: Kind::Unclean, marker: m("a") }));
        assert_eq!(classify(Some(m("b")), Some(m("a"))), Some(Previous { kind: Kind::Panicked, marker: m("b") }));
        assert_eq!(classify(Some(m("b")), None), Some(Previous { kind: Kind::Panicked, marker: m("b") }));
    }

    #[test]
    fn a_restart_of_the_computer_is_not_an_unclean_exit() {
        let d = scratch("reboot");
        assert_eq!(check_at_start_in(&d, "one.log", "t1", 1_000_000), None);
        // Never closed, and the computer started again since: no banner.
        assert_eq!(check_at_start_in(&d, "two.log", "t2", 1_000_000 + 3600), None);
        // Never closed, same start of the computer: reported.
        let p = check_at_start_in(&d, "three.log", "t3", 1_000_000 + 3601).unwrap();
        assert_eq!(p.kind, Kind::Unclean);
        assert!(same_boot(5, 0) && same_boot(1000, 1100) && !same_boot(1000, 2000));
    }

    #[test]
    fn unclean_exit_detection_over_three_runs() {
        let d = scratch("runs");
        // First run ever: nothing to report, and it marks itself running.
        assert_eq!(check_at_start_in(&d, "one.log", "t1", 0), None);
        assert!(d.join(RUNNING).exists());
        // Killed: the marker stays, so the next start reports run one.
        let p = check_at_start_in(&d, "two.log", "t2", 0).unwrap();
        assert_eq!((p.kind, p.marker.log.as_str()), (Kind::Unclean, "one.log"));
        // Run two closes cleanly: the third start has nothing to say.
        std::fs::remove_file(d.join(RUNNING)).unwrap();
        assert_eq!(check_at_start_in(&d, "three.log", "t3", 0), None);
        // Run three panics: the panic marker wins over the running one.
        write_marker(&d.join(CRASHED), &m("three.log")).unwrap();
        let p = check_at_start_in(&d, "four.log", "t4", 0).unwrap();
        assert_eq!((p.kind, p.marker.log.as_str()), (Kind::Panicked, "three.log"));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn the_report_keeps_the_trimmed_tail_of_the_log() {
        let mut log = String::from("\n\n");
        for i in 0..1000 {
            log.push_str(&format!("[{i:9}] line {i}   \r\n"));
        }
        log.push_str(&"x".repeat(MAX_LINE_CHARS + 50));
        log.push_str("\n\n   \n");
        let t = tail(&log, TAIL_LINES);
        assert_eq!(t.len(), TAIL_LINES);
        assert_eq!(t[0], format!("[{:9}] line {}", 701, 701));
        assert!(t.iter().all(|l| l == l.trim_end()));
        let last = t.last().unwrap();
        assert_eq!(last.chars().count(), MAX_LINE_CHARS + 1);
        assert!(last.ends_with('…'));

        // A short log keeps every non-blank line, and none of the padding.
        assert_eq!(tail("\n\n a\nb  \n\n", 300), vec![" a".to_string(), "b".to_string()]);
        assert!(tail("", 300).is_empty());

        let prev = Previous { kind: Kind::Panicked, marker: m("moosik-20261207-100000.log") };
        let r = report(&prev, Some(&log), "1.6.4", "windows x86_64");
        assert!(r.starts_with("Moosik crash report\nversion   1.6.4\nos        windows x86_64\n"));
        assert!(r.contains("last 300 line(s) of moosik-20261207-100000.log"));
        assert!(!r.contains("line 700\n"));
        assert!(r.contains("line 999\n"));
        let r = report(&Previous { kind: Kind::Unclean, ..prev }, None, "1.6.4", "linux");
        assert!(r.contains("did not close normally"));
        assert!(r.contains("could not be read"));
    }

    #[test]
    fn only_our_own_log_names_are_read() {
        let d = scratch("names");
        std::fs::write(d.join("moosik-20261207-100000-1.log"), "a\nb\n").unwrap();
        std::fs::write(d.join("secret.txt"), "no").unwrap();
        assert_eq!(read_log_tail(&d, "moosik-20261207-100000-1.log").as_deref(), Some("a\nb\n"));
        assert_eq!(read_log_tail(&d, "secret.txt"), None);
        assert_eq!(read_log_tail(&d, "../secret.txt"), None);
        let _ = std::fs::remove_dir_all(&d);
    }
}
