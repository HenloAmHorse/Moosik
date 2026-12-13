// Release builds on Windows open no console window; the "Debug console
// window" setting opens one when wanted (see `set_console`).
// Never for the test binary: its tests start child programs (tar, cmd, itself),
// and each would get a console window of its own.
#![cfg_attr(all(windows, not(debug_assertions), not(test)), windows_subsystem = "windows")]

mod abx;
mod beats;
mod sections;
mod analysis;
mod library;
mod library_watch;
mod wrapped;
mod scrobble;
mod m3u;
mod measure;
#[cfg(test)] // prototype; app UI waits for the owner
mod authenticity;
mod audition;
mod signals;
mod audit;
mod versions;
mod lanes;
mod practice;
mod labs;
mod toast;
mod upsample;
mod unzip;
mod youtube;
mod autoeq;
mod video;
#[cfg(test)]
mod screens161_tests;
mod chords;
#[cfg(test)]
mod v163_dump;
mod audio_formats;
mod audio_probe;
#[cfg(test)]
mod screens_tests;
#[cfg(test)]
mod audio_format_tests;
mod bitperfect;

/// A counting allocator, armed on one thread at a time. Test builds only.
///
/// "The realtime callback does not allocate" is the kind of claim that is true
/// when written and false three refactors later, and no amount of reading
/// catches the `Vec` that grew a capacity. This measures it: arm the probe on
/// the thread about to run the callback, run it, and count.
///
/// Per-thread by construction, so an armed measurement is not polluted by the
/// rest of a parallel test run. The `const` initialiser matters — a lazily
/// initialised thread-local would itself allocate, from inside the allocator.
#[cfg(test)]
mod alloc_probe {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    thread_local! {
        /// `(armed, allocations since arming)`.
        static STATE: Cell<(bool, u64)> = const { Cell::new((false, 0)) };
    }

    pub struct Counting;

    thread_local! {
        /// Capture a backtrace every Nth armed allocation (0 = never). For
        /// finding allocation sites in benches; the capture itself allocates,
        /// hence the re-entrancy flag.
        static SAMPLE_EVERY: Cell<u64> = const { Cell::new(0) };
        static IN_SAMPLE: Cell<bool> = const { Cell::new(false) };
        static SAMPLES: std::cell::RefCell<Vec<std::backtrace::Backtrace>> =
            const { std::cell::RefCell::new(Vec::new()) };
        /// Armed allocations at least this large are always sampled (0 = off).
        static BIG_AT: Cell<usize> = const { Cell::new(0) };
        static BIG: std::cell::RefCell<Vec<(usize, std::backtrace::Backtrace)>> =
            const { std::cell::RefCell::new(Vec::new()) };
        /// Bytes requested while armed.
        static BYTES: Cell<u64> = const { Cell::new(0) };
    }

    #[inline]
    fn note_size(size: usize) {
        let armed = STATE.try_with(|s| s.get().0).unwrap_or(false);
        if !armed {
            return;
        }
        let _ = BYTES.try_with(|b| b.set(b.get() + size as u64));
        let big = BIG_AT.try_with(|c| c.get()).unwrap_or(0);
        if big > 0 && size >= big && !IN_SAMPLE.try_with(|c| c.get()).unwrap_or(true) {
            let _ = IN_SAMPLE.try_with(|c| c.set(true));
            let bt = std::backtrace::Backtrace::force_capture();
            let _ = BIG.try_with(|v| v.borrow_mut().push((size, bt)));
            let _ = IN_SAMPLE.try_with(|c| c.set(false));
        }
    }

    /// Always sample armed allocations of at least `bytes` (0 = off).
    #[allow(dead_code)]
    pub fn sample_big(bytes: usize) {
        BIG_AT.with(|c| c.set(bytes));
    }

    /// The large allocations sampled so far on this thread, taken.
    #[allow(dead_code)]
    pub fn take_big() -> Vec<(usize, std::backtrace::Backtrace)> {
        IN_SAMPLE.with(|c| c.set(true));
        let v = BIG.with(|v| std::mem::take(&mut *v.borrow_mut()));
        IN_SAMPLE.with(|c| c.set(false));
        v
    }

    /// Bytes requested while armed on this thread since the last call.
    #[allow(dead_code)]
    pub fn take_bytes() -> u64 {
        BYTES.with(|b| b.replace(0))
    }

    #[inline]
    fn note() {
        // `try_with` rather than `with`: during thread-local destruction the
        // slot is gone, and panicking inside the allocator is not recoverable.
        let n = STATE.try_with(|s| {
            let (armed, n) = s.get();
            if armed {
                s.set((true, n + 1));
                n + 1
            } else {
                0
            }
        });
        if let Ok(n) = n
            && n > 0
        {
            let every = SAMPLE_EVERY.try_with(|c| c.get()).unwrap_or(0);
            if every > 0 && n % every == 0 && !IN_SAMPLE.try_with(|c| c.get()).unwrap_or(true) {
                let _ = IN_SAMPLE.try_with(|c| c.set(true));
                let bt = std::backtrace::Backtrace::force_capture();
                let _ = SAMPLES.try_with(|v| v.borrow_mut().push(bt));
                let _ = IN_SAMPLE.try_with(|c| c.set(false));
            }
        }
    }

    /// Sample a backtrace every `every`th armed allocation on this thread.
    #[allow(dead_code)]
    pub fn sample_every(every: u64) {
        SAMPLE_EVERY.with(|c| c.set(every));
    }

    /// The backtraces sampled so far on this thread, taken.
    #[allow(dead_code)]
    pub fn take_samples() -> Vec<std::backtrace::Backtrace> {
        IN_SAMPLE.with(|c| c.set(true));
        let v = SAMPLES.with(|v| std::mem::take(&mut *v.borrow_mut()));
        IN_SAMPLE.with(|c| c.set(false));
        v
    }

    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: Layout) -> *mut u8 {
            note();
            note_size(l.size());
            unsafe { System.alloc(l) }
        }
        unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
            note();
            note_size(l.size());
            unsafe { System.alloc_zeroed(l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
            note();
            note_size(new);
            unsafe { System.realloc(p, l, new) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
            unsafe { System.dealloc(p, l) }
        }
    }

    /// Start counting on this thread. Pass the result to [`disarm`].
    pub fn arm() -> u64 {
        STATE.with(|s| s.set((true, 0)));
        0
    }

    /// Stop counting and return how many allocations happened while armed.
    pub fn disarm(_before: u64) -> u64 {
        STATE.with(|s| {
            let (_, n) = s.get();
            s.set((false, 0));
            n
        })
    }
}

#[cfg(test)]
#[global_allocator]
static ALLOC_PROBE: alloc_probe::Counting = alloc_probe::Counting;

mod dsd;
#[cfg(test)]
mod egui_layout_cache_tests;

#[cfg(test)]
mod appearance_tests {
    /// An appearance.json written before the translation display existed
    /// still loads, with the translation shown as stored.
    #[test]
    fn an_older_appearance_file_shows_translations_as_stored() {
        let old = r#"{"ui_scale":1.0,"art_accent":true,"theme":"Dark","show_play_count":false,"ui_font":null}"#;
        let a: super::Appearance = serde_json::from_str(old).expect("an old appearance.json");
        assert_eq!(a.lyrics_translation, super::lyrics::zh::ChineseDisplay::Original);
        let round: super::Appearance = serde_json::from_str(&serde_json::to_string(&super::Appearance {
            lyrics_translation: super::lyrics::zh::ChineseDisplay::Simplified, ..Default::default()
        }).unwrap()).unwrap();
        assert_eq!(round.lyrics_translation, super::lyrics::zh::ChineseDisplay::Simplified);
    }

    /// The lyric text size: an older file gets the default; a stored size
    /// survives a save and a load into a new window (a restart); anything
    /// unusable becomes a usable size without resetting the other fields.
    #[test]
    fn the_lyric_text_size_survives_a_restart_and_bad_values() {
        use super::lyrics::ui::{LyricsWindow, TEXT_SIZE_DEFAULT, TEXT_SIZE_MAX, TEXT_SIZE_MIN};
        let old = r#"{"ui_scale":1.0,"art_accent":true,"theme":"Dark","show_play_count":false,"ui_font":null}"#;
        let a: super::Appearance = serde_json::from_str(old).unwrap();
        assert_eq!(a.lyrics_text_size, TEXT_SIZE_DEFAULT);

        let dir = std::env::temp_dir().join(format!("moosik_appearance_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let saved = super::Appearance { lyrics_text_size: 26.5, ui_scale: 1.2, ..Default::default() };
        super::save_appearance(&dir, &saved);
        let loaded = super::load_appearance(&dir);
        let mut w = LyricsWindow::default();
        w.set_text_size(loaded.lyrics_text_size);
        assert_eq!(w.text_size(), 26.5);
        assert_eq!(loaded.ui_scale, 1.2);
        let _ = std::fs::remove_dir_all(&dir);

        for (raw, want) in [
            ("1e9", TEXT_SIZE_MAX),
            ("-4", TEXT_SIZE_MIN),
            ("\"big\"", TEXT_SIZE_DEFAULT),
            ("null", TEXT_SIZE_DEFAULT),
            ("[20]", TEXT_SIZE_DEFAULT),
        ] {
            let text = format!(r#"{{"ui_scale":1.3,"lyrics_text_size":{raw}}}"#);
            let a: super::Appearance = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{raw}: {e}"));
            assert_eq!(a.lyrics_text_size, want, "{raw}");
            assert_eq!(a.ui_scale, 1.3, "{raw}: a bad size reset another field");
        }
        let mut w = LyricsWindow::default();
        w.set_text_size(f32::NAN);
        assert_eq!(w.text_size(), TEXT_SIZE_DEFAULT);
        w.set_text_size(f32::INFINITY);
        assert_eq!(w.text_size(), TEXT_SIZE_DEFAULT);
    }

    /// A change is written once it is settled, and only if it is a change.
    #[test]
    fn the_lyric_text_size_is_saved_once_a_drag_ends() {
        assert_eq!(super::lyrics_text_size_to_save(20.0, 17.0, false), None, "saved mid-drag");
        assert_eq!(super::lyrics_text_size_to_save(20.0, 17.0, true), Some(20.0));
        assert_eq!(super::lyrics_text_size_to_save(17.0, 17.0, true), None, "saved without a change");
    }
}
mod fonts;
mod frame_log;
#[macro_use]
mod log;
mod crash_report;
mod lyrics;
mod media_controls;
mod panels;
mod settings_search;
mod shell;
mod shader_bg;
mod shortcuts;
mod spectrum;
mod tags;

use eframe::egui;
use egui::{Color32, RichText, Slider, Vec2};
use lofty::prelude::*;
use lofty::probe::Probe;
use rodio::{Decoder, OutputStream, OutputStreamHandle, Sink, Source};
use serde::{Deserialize, Serialize};
use spectrum::{SampleBuf, SpectralCeiling, StereoBuf, TrackAnalysis, SpectrumSource, SpectrumWindow};
use spectrum::eq::{EqSource, EqStateHandle};
use std::collections::HashMap;
use std::collections::{HashSet, VecDeque};
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The single source of colour truth, all derived from the app's identity:
/// the icon's Eigengrau base (#16161d) and Kugelblitz accent (#94b1ff). Every
/// widget-level surface comes from `apply_theme`; these are the handful of
/// custom-painted spots (seek bar, playlist rows, status text) that paint
/// outside egui's widget system and so need explicit colours.
mod pal {
    use egui::Color32;

    /// Kugelblitz — the brand accent (a perfectly flat spectrum's blue). This is
    /// the fixed identity colour used as the album-art blend target and the
    /// dark-theme accent; use `accent(dark)` for on-screen text/strokes so the
    /// light theme gets a deeper, higher-contrast blue.
    pub const ACCENT: Color32 = Color32::from_rgb(0x94, 0xb1, 0xff);

    /// Accent for UI text / strokes / selection, tuned per theme for contrast.
    pub fn accent(dark: bool) -> Color32 {
        if dark { ACCENT } else { Color32::from_rgb(0x3a, 0x55, 0xc2) }
    }

    // Text tiers for custom-painted labels (playlist rows, now-playing, seek
    // times). egui's own widgets pick up the right colour from the theme, but
    // these are painted by hand and so must resolve per theme — otherwise the
    // dark-theme light greys / white are near-invisible on the light background.
    /// Strongest text (titles, now-playing) — white on dark, near-black on light.
    pub fn text_strong(dark: bool) -> Color32 {
        if dark { Color32::WHITE } else { Color32::from_rgb(0x12, 0x13, 0x18) }
    }
    /// Primary body text.
    pub fn text(dark: bool) -> Color32 {
        if dark { Color32::from_gray(210) } else { Color32::from_rgb(0x25, 0x27, 0x30) }
    }
    /// Secondary / dimmer text (artist, subtitle).
    pub fn text_dim(dark: bool) -> Color32 {
        if dark { Color32::from_gray(150) } else { Color32::from_rgb(0x55, 0x58, 0x63) }
    }
    /// Faint text (track number, duration, hints).
    pub fn text_faint(dark: bool) -> Color32 {
        if dark { Color32::from_gray(120) } else { Color32::from_rgb(0x74, 0x77, 0x82) }
    }
    /// Positive / active green text (bit-perfect, ReplayGain on, LUFS) — deepened
    /// on light so it isn't a pale mint on white.
    pub fn ok(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(120, 230, 170) } else { Color32::from_rgb(0x12, 0x7a, 0x4c) }
    }

    // Playlist rows — tinted neutrals in each theme's panel ramp, plus
    // accent-tinted states so the current/selected track reads as "lit".
    pub fn row_even(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0x1b, 0x1c, 0x25) } else { Color32::from_rgb(0xf2, 0xf3, 0xf8) }
    }
    pub fn row_odd(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0x16, 0x17, 0x1f) } else { Color32::from_rgb(0xe8, 0xea, 0xf1) }
    }
    pub fn row_current(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0x27, 0x31, 0x4e) } else { Color32::from_rgb(0xcd, 0xd9, 0xf5) }
    }
    pub fn row_selected(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0x30, 0x40, 0x66) } else { Color32::from_rgb(0xb6, 0xc7, 0xef) }
    }

    // Seek bar.
    pub fn track_bg(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0x2a, 0x2d, 0x3a) } else { Color32::from_rgb(0xd4, 0xd7, 0xe2) }
    }
    pub fn wave_unplayed(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0x39, 0x3d, 0x4d) } else { Color32::from_rgb(0xbc, 0xc0, 0xce) }
    }

    // Semantic (kept distinct from the accent on purpose).
    pub fn warn(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0xe0, 0x6c, 0x5c) } else { Color32::from_rgb(0xbf, 0x39, 0x2b) }
    }
    pub fn amber(dark: bool) -> Color32 {
        if dark { Color32::from_rgb(0xd9, 0xa8, 0x5c) } else { Color32::from_rgb(0x9c, 0x6f, 0x1e) }
    }
    pub fn muted(dark: bool) -> Color32 {
        if dark { Color32::from_gray(0x78) } else { Color32::from_gray(0x80) }
    }
}

/// Darken a (typically bright, cover-derived) accent so it reads against the
/// light theme's pale chrome, preserving hue.
fn dim_for_light(c: egui::Color32) -> egui::Color32 {
    let m = |x: u8| (x as f32 * 0.60) as u8;
    egui::Color32::from_rgb(m(c.r()), m(c.g()), m(c.b()))
}

const CJK_SCRIPTS: &[(&str, &[&str])] = &[
    ("jp", &[
        r"C:\Windows\Fonts\meiryo.ttc",
        r"C:\Windows\Fonts\yugothic.ttf",
        r"C:\Windows\Fonts\msgothic.ttc",
        "/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc",
        "/usr/share/fonts/truetype/takao-gothic/TakaoGothic.ttf",
    ]),
    ("zh_tw", &[
        r"C:\Windows\Fonts\msjh.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]),
    ("zh_cn", &[
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simsun.ttc",
    ]),
    ("ko", &[
        r"C:\Windows\Fonts\malgun.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    ]),
    // Single pan-CJK font covers everything on Linux/fallback
    ("cjk", &[
        "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ]),
];

/// Read-only memory-map a system font on a local fixed drive for the lifetime
/// of the process (zero private heap bytes, shared OS page cache, byte-for-byte
/// identical to `std::fs::read`).
///
/// Safety invariants:
/// * Only maps paths on `DRIVE_FIXED` (3) — never network shares or removable
///   media where a disconnect could fault.
/// * Opens with `FILE_SHARE_READ` ONLY (no `FILE_SHARE_WRITE` / `FILE_SHARE_DELETE`)
///   and intentionally keeps the file handle open for process lifetime so the OS
///   prevents concurrent writes or truncation of the mapped view.
/// * Falls back to `None` (caller uses `std::fs::read`) on any error.
#[cfg(windows)]
fn mmap_fixed_drive_static(path: &Path) -> Option<&'static [u8]> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;

    const DRIVE_FIXED: u32 = 3;
    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const INVALID_HANDLE_VALUE: isize = -1;
    const MAX_FONT_BYTES: i64 = 128 * 1024 * 1024;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDriveTypeW(root: *const u16) -> u32;
        fn CreateFileW(
            name: *const u16,
            access: u32,
            share: u32,
            sa: *const c_void,
            disp: u32,
            flags: u32,
            template: isize,
        ) -> isize;
        fn GetFileSizeEx(file: isize, size: *mut i64) -> i32;
        fn CreateFileMappingW(
            file: isize,
            sa: *const c_void,
            protect: u32,
            max_hi: u32,
            max_lo: u32,
            name: *const u16,
        ) -> isize;
        fn MapViewOfFile(
            mapping: isize,
            access: u32,
            off_hi: u32,
            off_lo: u32,
            bytes: usize,
        ) -> *const c_void;
        fn CloseHandle(h: isize) -> i32;
    }

    // Require an explicit drive-letter root (`X:\...`) on a fixed local drive.
    let s = path.to_str()?;
    let bytes = s.as_bytes();
    if bytes.len() < 3 || !bytes[0].is_ascii_alphabetic() || bytes[1] != b':' || (bytes[2] != b'\\' && bytes[2] != b'/') {
        return None;
    }
    let root: [u16; 4] = [bytes[0] as u16, b':' as u16, b'\\' as u16, 0];
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    unsafe {
        if GetDriveTypeW(root.as_ptr()) != DRIVE_FIXED {
            return None;
        }
        let hfile = CreateFileW(
            wide.as_ptr(),
            GENERIC_READ,
            FILE_SHARE_READ,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            0,
        );
        if hfile == INVALID_HANDLE_VALUE || hfile == 0 {
            return None;
        }
        let mut size: i64 = 0;
        if GetFileSizeEx(hfile, &mut size) == 0 || size <= 0 || size > MAX_FONT_BYTES {
            CloseHandle(hfile);
            return None;
        }
        let hmap = CreateFileMappingW(hfile, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null());
        if hmap == 0 {
            CloseHandle(hfile);
            return None;
        }
        let view = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(hmap);
        if view.is_null() {
            CloseHandle(hfile);
            return None;
        }
        // `hfile` is intentionally kept open for the life of the process so the
        // `FILE_SHARE_READ` non-write/non-delete lock remains enforced for `'static`.
        Some(std::slice::from_raw_parts(view as *const u8, size as usize))
    }
}

#[cfg(not(windows))]
fn mmap_fixed_drive_static(_path: &Path) -> Option<&'static [u8]> {
    None
}

/// The CJK fallback fonts found on this machine. `leak` keeps the bytes for
/// the life of the process and lends them to egui: on Windows fixed drives
/// (`C:\Windows\Fonts\*`) they are read-only memory-mapped so they occupy zero
/// private heap pages and only fault touched tables; otherwise they fall back
/// to `std::fs::read` + `Box::leak`.
fn read_cjk_fallbacks_parallel(leak: bool) -> Vec<(&'static str, std::sync::Arc<egui::FontData>)> {
    use rayon::prelude::*;
    CJK_SCRIPTS
        .par_iter()
        .filter_map(|&(name, paths)| {
            for path in paths {
                if leak && let Some(mapped) = mmap_fixed_drive_static(Path::new(path)) {
                    return Some((name, std::sync::Arc::from(egui::FontData::from_static(mapped))));
                }
                if let Ok(data) = std::fs::read(path) {
                    let data = if leak {
                        egui::FontData::from_static(Box::leak(data.into_boxed_slice()))
                    } else {
                        egui::FontData::from_owned(data)
                    };
                    return Some((name, std::sync::Arc::from(data)));
                }
            }
            None
        })
        .collect()
}

fn read_ui_font_cached(path: &Path) -> Option<std::borrow::Cow<'static, [u8]>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<PathBuf, &'static [u8]>>> =
        std::sync::OnceLock::new();
    let cache = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    if let Ok(g) = cache.lock()
        && let Some(&bytes) = g.get(path)
    {
        return Some(std::borrow::Cow::Borrowed(bytes));
    }
    if let Some(mapped) = mmap_fixed_drive_static(path) {
        if let Ok(mut g) = cache.lock() {
            g.insert(path.to_path_buf(), mapped);
        }
        return Some(std::borrow::Cow::Borrowed(mapped));
    }
    std::fs::read(path).ok().map(std::borrow::Cow::Owned)
}

fn cjk_fallbacks_cached() -> &'static [(&'static str, std::sync::Arc<egui::FontData>)] {
    static CJK_FALLBACKS: std::sync::OnceLock<Vec<(&'static str, std::sync::Arc<egui::FontData>)>> =
        std::sync::OnceLock::new();
    // ponytail: leaked once per process (about 64 MB of fonts), which the
    // OnceLock guarantees; the uncached path below stays owned so it never leaks.
    CJK_FALLBACKS.get_or_init(|| read_cjk_fallbacks_parallel(true))
}

/// The order the CJK faces join the general fallback chain, by the system's
/// locale name ("zh-TW", "ja-JP", ...). egui takes each glyph from the first
/// face that has it, so the first one decides the forms of every shared Han
/// character in the UI: 骨 直 海 drawn in Japanese forms read wrong to a
/// Traditional Chinese reader. Traditional locales put JhengHei first,
/// Simplified ones YaHei; everything else, Japanese included, keeps Meiryo
/// first as before. Kana-bearing names still go to Meiryo either way.
fn cjk_order(locale: &str) -> [&'static str; 5] {
    let l = locale.to_ascii_lowercase().replace('_', "-");
    let traditional = ["zh-tw", "zh-hk", "zh-mo", "zh-hant"].iter().any(|p| l.starts_with(p));
    if traditional {
        ["zh_tw", "zh_cn", "jp", "ko", "cjk"]
    } else if l.starts_with("zh") {
        ["zh_cn", "zh_tw", "jp", "ko", "cjk"]
    } else {
        ["jp", "zh_tw", "zh_cn", "ko", "cjk"]
    }
}

/// The user's locale name, e.g. "zh-TW"; empty when unknown.
fn system_locale() -> String {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetUserDefaultLocaleName(name: *mut u16, len: i32) -> i32;
        }
        let mut buf = [0u16; 85]; // LOCALE_NAME_MAX_LENGTH
        // SAFETY: `buf` is writable and its length is passed.
        let n = unsafe { GetUserDefaultLocaleName(buf.as_mut_ptr(), buf.len() as i32) };
        if n > 1 {
            return String::from_utf16_lossy(&buf[..n as usize - 1]);
        }
        String::new()
    }
    #[cfg(not(windows))]
    {
        std::env::var("LC_ALL").or_else(|_| std::env::var("LANG")).unwrap_or_default()
    }
}

fn build_font_definitions(chosen: Option<&str>, fresh_parallel: bool) -> egui::FontDefinitions {
    static ORDER: std::sync::OnceLock<[&'static str; 5]> = std::sync::OnceLock::new();
    // Tests see the same chain on every machine, whatever its locale.
    let locale = if cfg!(test) { String::new() } else { system_locale() };
    build_font_definitions_ordered(chosen, fresh_parallel, ORDER.get_or_init(|| cjk_order(&locale)))
}

fn build_font_definitions_ordered(chosen: Option<&str>, fresh_parallel: bool, order: &[&str]) -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();

    // The chosen font goes in front of egui's own, so it is what the UI reads
    // as. The CJK fallbacks below are still *appended*, so picking a Latin-only
    // font does not turn Japanese tags into tofu — egui walks the family list
    // for any glyph the first face lacks.
    if let Some(name) = chosen
        && let Some(entry) = fonts::find(name)
        && let Some(font) = read_ui_font_cached(&entry.path)
    {
        let key = "ui_choice".to_string();
        fonts.font_data.insert(key.clone(), std::sync::Arc::new(egui::FontData {
            font,
            index: entry.index,
            tweak: Default::default(),
        }));
        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(fam).or_default().insert(0, key.clone());
        }
    }

    let fresh;
    let cjk: &[(&'static str, std::sync::Arc<egui::FontData>)] = if fresh_parallel {
        fresh = read_cjk_fallbacks_parallel(false);
        &fresh
    } else {
        cjk_fallbacks_cached()
    };
    for (name, data) in cjk {
        fonts.font_data.insert((*name).to_string(), std::sync::Arc::clone(data));
    }
    let rank = |n: &str| order.iter().position(|o| *o == n).unwrap_or(order.len());
    let mut chain: Vec<&str> = cjk.iter().map(|(n, _)| *n).collect();
    chain.sort_by_key(|n| rank(n));
    for name in chain {
        for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
            fonts.families.entry(fam).or_default().push(name.to_string());
        }
    }

    // Chinese text — the lyrics' translation — gets families of its own. In the
    // general chain above Japanese comes first, so a Simplified line takes
    // every character Meiryo has from Meiryo, in Japanese forms, and the rest
    // from JhengHei: one line in two typefaces (a Traditional line is all
    // Meiryo). These put one Chinese face first for all of it, the other second
    // for anything it lacks, then Japanese and Korean. The chosen UI font stays
    // in front, as everywhere. egui's own faces come last, after the Chinese
    // ones: before them they supplied the full-width ！？（） in a Latin face,
    // heavy and out of place in a Chinese line; after them they remain the
    // fallback for emoji. Nothing else uses these families, so the UI and
    // Japanese text are drawn exactly as before. Same font data, no copies.
    let base = egui::FontDefinitions::default().families
        .get(&egui::FontFamily::Proportional).cloned().unwrap_or_default();
    let has = |k: &str| fonts.font_data.contains_key(k);
    for (family, order) in [
        (lyrics::ui::ZH_HANT, ["zh_tw", "zh_cn", "jp", "ko", "cjk"]),
        (lyrics::ui::ZH_HANS, ["zh_cn", "zh_tw", "jp", "ko", "cjk"]),
    ] {
        let mut list: Vec<String> = Vec::new();
        if has("ui_choice") { list.push("ui_choice".into()); }
        list.extend(order.iter().filter(|k| has(k)).map(|k| k.to_string()));
        list.extend(base.iter().cloned());
        fonts.families.insert(egui::FontFamily::Name(family.into()), list);
    }

    // A family naming this installation, never drawn with: what lays text out
    // by heights it measured earlier reads it back from the fonts actually in
    // use (`lyrics::ui::fonts_rev`), and so knows when they were replaced —
    // the faces can change under the same names and sizes ("ui_choice" is
    // whichever font was picked). New definitions take effect at egui's next
    // pass, not at this call, which is why it is read back, not remembered.
    static REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let rev = REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    fonts.families.insert(egui::FontFamily::Name(format!("{}{rev}", lyrics::ui::FONTS_REV).into()), base);
    fonts
}

/// Install the UI font (`chosen`, by family name) plus the CJK fallbacks.
///
/// Called again whenever the choice changes, so the whole set is rebuilt from
/// scratch rather than mutated — egui owns the font atlas and a partial update
/// would leave stale faces in the family lists.
fn setup_fonts(ctx: &egui::Context, chosen: Option<&str>) {
    // Always installed, even with no CJK font found: the named families must
    // exist, and without any font of ours they are egui's own.
    ctx.set_fonts(build_font_definitions(chosen, false));
}

#[cfg(test)]
mod v163r2_piece8_tests {
    use super::*;

    /// Verbatim 3a03dc0 `setup_fonts` body returning `FontDefinitions` (without `FONTS_REV` counter diff).
    fn old_3a03dc0_font_definitions(chosen: Option<&str>) -> egui::FontDefinitions {
        let mut fonts = egui::FontDefinitions::default();
        if let Some(name) = chosen
            && let Some(entry) = fonts::find(name)
            && let Ok(data) = std::fs::read(&entry.path)
        {
            let key = "ui_choice".to_string();
            fonts.font_data.insert(key.clone(), std::sync::Arc::new(egui::FontData {
                font: std::borrow::Cow::Owned(data),
                index: entry.index,
                tweak: Default::default(),
            }));
            for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                fonts.families.entry(fam).or_default().insert(0, key.clone());
            }
        }
        for (name, paths) in CJK_SCRIPTS {
            for path in *paths {
                if let Ok(data) = std::fs::read(path) {
                    fonts.font_data.insert(name.to_string(), egui::FontData::from_owned(data).into());
                    for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
                        fonts.families.entry(fam).or_default().push(name.to_string());
                    }
                    break;
                }
            }
        }
        let base = egui::FontDefinitions::default().families
            .get(&egui::FontFamily::Proportional).cloned().unwrap_or_default();
        let has = |k: &str| fonts.font_data.contains_key(k);
        for (family, order) in [
            (lyrics::ui::ZH_HANT, ["zh_tw", "zh_cn", "jp", "ko", "cjk"]),
            (lyrics::ui::ZH_HANS, ["zh_cn", "zh_tw", "jp", "ko", "cjk"]),
        ] {
            let mut list: Vec<String> = Vec::new();
            if has("ui_choice") { list.push("ui_choice".into()); }
            list.extend(order.iter().filter(|k| has(k)).map(|k| k.to_string()));
            list.extend(base.iter().cloned());
            fonts.families.insert(egui::FontFamily::Name(family.into()), list);
        }
        fonts
    }

    fn old_3a03dc0_yt_cached_ids(dir: &Path) -> HashSet<String> {
        let Ok(rd) = std::fs::read_dir(dir) else { return Default::default() };
        rd.flatten()
            .map(|e| e.path())
            .filter(|p| audio_formats::is_importable(p))
            .filter_map(|p| p.file_stem().and_then(|s| s.to_str()).filter(|s| youtube::is_id(s)).map(str::to_string))
            .collect()
    }

    fn write_tiny_wav(path: &Path, sample_val: i16) {
        let mut data = Vec::with_capacity(44 + 400);
        let audio = [sample_val.to_le_bytes(); 200].concat();
        data.extend_from_slice(b"RIFF");
        data.extend_from_slice(&((36 + audio.len()) as u32).to_le_bytes());
        data.extend_from_slice(b"WAVEfmt ");
        data.extend_from_slice(&16u32.to_le_bytes());
        data.extend_from_slice(&1u16.to_le_bytes());
        data.extend_from_slice(&2u16.to_le_bytes());
        data.extend_from_slice(&44_100u32.to_le_bytes());
        data.extend_from_slice(&176_400u32.to_le_bytes());
        data.extend_from_slice(&4u16.to_le_bytes());
        data.extend_from_slice(&16u16.to_le_bytes());
        data.extend_from_slice(b"data");
        data.extend_from_slice(&(audio.len() as u32).to_le_bytes());
        data.extend_from_slice(&audio);
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn r7_cjk_chain_follows_the_locale() {
        assert_eq!(cjk_order("zh-TW")[0], "zh_tw");
        assert_eq!(cjk_order("zh-HK")[0], "zh_tw");
        assert_eq!(cjk_order("zh_TW.UTF-8")[0], "zh_tw");
        assert_eq!(cjk_order("zh-Hant-TW")[0], "zh_tw");
        assert_eq!(cjk_order("zh-CN")[0], "zh_cn");
        assert_eq!(cjk_order("ja-JP")[0], "jp");
        assert_eq!(cjk_order("en-US"), cjk_order(""));
        assert_eq!(cjk_order("en-US")[0], "jp");
        // Toasts draw through `name_font`: a Chinese title inside an English
        // message still gets the Chinese family.
        let style = toast::ToastStyle { font: name_font, ..toast::ToastStyle::from_theme(true, Color32::WHITE) };
        assert_eq!((style.font)("Deleted \"周杰倫 - 晴天\"", 13.0).family,
            egui::FontFamily::Name(lyrics::ui::ZH_HANT.into()));
        assert_eq!((style.font)("Deleted \"Song\"", 13.0), egui::FontId::proportional(13.0));
        // The chain itself: Traditional first, Japanese after both Chinese faces.
        let f = build_font_definitions_ordered(None, false, &cjk_order("zh-TW"));
        let chain = &f.families[&egui::FontFamily::Proportional];
        let at = |k: &str| chain.iter().position(|n| n == k);
        if let (Some(tw), Some(jp)) = (at("zh_tw"), at("jp")) {
            assert!(tw < jp, "{chain:?}");
        }
        let f = build_font_definitions_ordered(None, false, &cjk_order("ja-JP"));
        let chain = &f.families[&egui::FontFamily::Proportional];
        let at = |k: &str| chain.iter().position(|n| n == k);
        if let (Some(tw), Some(jp)) = (at("zh_tw"), at("jp")) {
            assert!(jp < tw, "{chain:?}");
        }
    }

    #[test]
    fn v163r2_piece8_startup_fonts_and_youtube_parity() {
        // 1. Font definitions byte-for-byte & family-list parity vs verbatim 3a03dc0:
        let old_f = old_3a03dc0_font_definitions(None);
        // The 3a03dc0 chain is Japanese first, the order for a non-Chinese locale.
        let jp_first = cjk_order("ja-JP");
        let par_f = build_font_definitions_ordered(None, true, &jp_first);
        let cached_f = build_font_definitions_ordered(None, false, &jp_first);
        for candidate in [&par_f, &cached_f] {
            assert_eq!(old_f.font_data.len(), candidate.font_data.len());
            for (k, v_old) in &old_f.font_data {
                let v_new = candidate.font_data.get(k).expect("missing font key");
                assert_eq!(v_old.font.as_ref(), v_new.font.as_ref(), "font bytes mismatch on {k}");
                assert_eq!(v_old.index, v_new.index, "font index mismatch on {k}");
                assert_eq!(v_old.tweak, v_new.tweak, "font tweak mismatch on {k}");
            }
            for fam in [
                egui::FontFamily::Proportional,
                egui::FontFamily::Monospace,
                egui::FontFamily::Name(lyrics::ui::ZH_HANT.into()),
                egui::FontFamily::Name(lyrics::ui::ZH_HANS.into()),
            ] {
                assert_eq!(old_f.families.get(&fam), candidate.families.get(&fam), "family {fam:?} mismatch");
            }
        }

        // 2. `youtube::cached` & `youtube::cached_ids` exact parity across diverse containers & non-audio sidecars:
        youtube::set_v163r2_piece8_yt_legacy(false);
        let dir = std::env::temp_dir().join(format!("moosik_v163r2_p8_yt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let exts = ["webm", "m4a", "opus", "mp4", "flac", "mp3", "ogg", "wav"];
        let mut query_ids = Vec::new();
        for i in 0..80usize {
            let id = format!("vid{:08}", i);
            assert!(youtube::is_id(&id));
            std::fs::write(dir.join(format!("{id}.video.webm")), b"v").unwrap();
            std::fs::write(dir.join(format!("{id}.cover.jpg")), b"c").unwrap();
            std::fs::write(dir.join(format!("{id}.lrc")), b"l").unwrap();
            if i < 60 {
                let ext = exts[i % exts.len()];
                std::fs::write(dir.join(format!("{id}.{ext}")), b"a").unwrap();
            } else {
                std::fs::write(dir.join(format!("{id}.webm.part")), b"p").unwrap();
            }
            query_ids.push(id);
        }
        query_ids.push("missing0001".to_string());
        query_ids.push("../../etc".to_string());

        for id in &query_ids {
            youtube::set_v163r2_piece8_yt_legacy(true);
            let old_ans = youtube::cached(&dir, id);
            youtube::set_v163r2_piece8_yt_legacy(false);
            let new_ans = youtube::cached(&dir, id);
            assert_eq!(old_ans, new_ans, "youtube::cached mismatch for {id}");
        }
        assert_eq!(old_3a03dc0_yt_cached_ids(&dir), youtube::cached_ids(&dir));

        // 3. Parallel startup playlist `Track::load` order & field parity:
        let wavs: Vec<PathBuf> = (0..20).map(|i| {
            let p = dir.join(format!("song_{i:02}.wav"));
            write_tiny_wav(&p, i as i16 * 10);
            p
        }).collect();
        let seq_tracks: Vec<Track> = wavs.clone().into_iter().map(Track::load).collect();
        let par_tracks: Vec<Track> = {
            use rayon::prelude::*;
            wavs.into_par_iter().map(Track::load).collect()
        };
        assert_eq!(seq_tracks.len(), par_tracks.len());
        for (a, b) in seq_tracks.iter().zip(&par_tracks) {
            assert_eq!(a.path, b.path);
            assert_eq!(a.title, b.title);
            assert_eq!(a.artist, b.artist);
            assert_eq!(a.album, b.album);
            assert_eq!(a.sample_rate, b.sample_rate);
            assert_eq!(a.channels, b.channels);
            assert_eq!(a.duration, b.duration);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_device_scan_waits_until_something_wants_it() {
        // Startup: only with bit-perfect on.
        assert!(wants_device_scan(true, false, false));
        assert!(!wants_device_scan(false, false, false));
        // The picker: not again while one runs or once devices are known.
        assert!(!wants_device_scan(true, false, true));
        assert!(!wants_device_scan(true, true, false));
    }

    #[test]
    fn the_cached_cjk_fonts_are_lent_to_egui_not_copied() {
        let fonts = build_font_definitions(None, false);
        for (name, _) in CJK_SCRIPTS {
            if let Some(data) = fonts.font_data.get(*name) {
                assert!(matches!(data.font, std::borrow::Cow::Borrowed(_)), "{name} is owned");
            }
        }
        // The uncached path builds fonts anew on every call, so it must not leak.
        let fresh = build_font_definitions(None, true);
        for (name, _) in CJK_SCRIPTS {
            if let Some(data) = fresh.font_data.get(*name) {
                assert!(matches!(data.font, std::borrow::Cow::Owned(_)), "{name} is borrowed");
            }
        }
    }

    #[test]
    #[ignore = "Piece 8 F5 startup fonts/playlist & F8 YouTube local cache/UI alternating Old/New benchmark"]
    fn v163r2_piece8_startup_youtube_ab_bench() {
        use std::hint::black_box;

        struct ResetYt;
        impl Drop for ResetYt {
            fn drop(&mut self) {
                youtube::set_v163r2_piece8_yt_legacy(false);
            }
        }
        let _guard = ResetYt;

        let dir = std::env::temp_dir().join(format!("moosik_v163r2_p8_bench_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let yt_dir = dir.join("yt_cache");
        let pl_dir = dir.join("playlist");
        std::fs::create_dir_all(&yt_dir).unwrap();
        std::fs::create_dir_all(&pl_dir).unwrap();

        // Populate 500 YouTube cache entries (2,000 files total: audio + video + cover + lrc):
        let yt_exts = ["webm", "m4a", "opus"];
        for i in 0..500usize {
            let id = format!("ytb{:08}", i);
            let ext = yt_exts[i % yt_exts.len()];
            std::fs::write(yt_dir.join(format!("{id}.{ext}")), b"audio").unwrap();
            std::fs::write(yt_dir.join(format!("{id}.video.webm")), b"video").unwrap();
            std::fs::write(yt_dir.join(format!("{id}.cover.jpg")), b"cover").unwrap();
            std::fs::write(yt_dir.join(format!("{id}.lrc")), b"lrc").unwrap();
        }
        let mut lookup_40: Vec<String> = (0..30).map(|i| format!("ytb{:08}", i * 16)).collect();
        for i in 0..10 {
            lookup_40.push(format!("mis{:08}", i));
        }

        // Populate 200 startup playlist WAV files:
        let pl_paths: Vec<PathBuf> = (0..200).map(|i| {
            let p = pl_dir.join(format!("pl_track_{i:03}.wav"));
            write_tiny_wav(&p, (i as i16).wrapping_mul(7));
            p
        }).collect();

        // Prime cached fonts once before measuring warm reapply:
        let _ = build_font_definitions(None, false);

        let mut fonts_fresh_old = Vec::new();
        let mut fonts_fresh_new = Vec::new();
        let mut fonts_warm_old = Vec::new();
        let mut fonts_warm_new = Vec::new();
        let mut pl200_old = Vec::new();
        let mut pl200_new = Vec::new();
        let mut yt_cached40_old = Vec::new();
        let mut yt_cached40_new = Vec::new();
        let mut yt_ids_old = Vec::new();
        let mut yt_ids_new = Vec::new();

        for pair in 0..5 {
            let order = if pair % 2 == 0 { "old->new" } else { "new->old" };

            // 1. Fresh 61.1 MiB CJK font read (sequential vs parallel):
            let (fo, fn_) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let do_ = black_box(old_3a03dc0_font_definitions(None));
                let mo = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let dn = black_box(build_font_definitions(None, true));
                let mn = t1.elapsed().as_secs_f64() * 1e3;
                assert_eq!(do_.font_data.len(), dn.font_data.len());
                drop((do_, dn));
                (mo, mn)
            } else {
                let t1 = Instant::now();
                let dn = black_box(build_font_definitions(None, true));
                let mn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let do_ = black_box(old_3a03dc0_font_definitions(None));
                let mo = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(do_.font_data.len(), dn.font_data.len());
                drop((do_, dn));
                (mo, mn)
            };
            fonts_fresh_old.push(fo);
            fonts_fresh_new.push(fn_);

            // 2. Reapply / subsequent `setup_fonts` (uncached 61.1 MiB read vs OnceLock Arc clone):
            let (wo, wn) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let do_ = black_box(old_3a03dc0_font_definitions(None));
                let mo = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let dn = black_box(build_font_definitions(None, false));
                let mn = t1.elapsed().as_secs_f64() * 1e3;
                assert_eq!(do_.font_data.len(), dn.font_data.len());
                drop((do_, dn));
                (mo, mn)
            } else {
                let t1 = Instant::now();
                let dn = black_box(build_font_definitions(None, false));
                let mn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let do_ = black_box(old_3a03dc0_font_definitions(None));
                let mo = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(do_.font_data.len(), dn.font_data.len());
                drop((do_, dn));
                (mo, mn)
            };
            fonts_warm_old.push(wo);
            fonts_warm_new.push(wn);

            // 3. Startup 200-track playlist load (sequential vs parallel):
            let run_pl_old = || -> (f64, usize) {
                let v = pl_paths.clone();
                let t0 = Instant::now();
                let out: Vec<Track> = v.into_iter().map(Track::load).collect();
                (t0.elapsed().as_secs_f64() * 1e3, out.len())
            };
            let run_pl_new = || -> (f64, usize) {
                use rayon::prelude::*;
                let v = pl_paths.clone();
                let t0 = Instant::now();
                let out: Vec<Track> = v.into_par_iter().map(Track::load).collect();
                (t0.elapsed().as_secs_f64() * 1e3, out.len())
            };
            let ((po, lo), (pn, ln)) = if pair % 2 == 0 {
                (run_pl_old(), run_pl_new())
            } else {
                let n = run_pl_new();
                let o = run_pl_old();
                (o, n)
            };
            assert_eq!(lo, 200);
            assert_eq!(ln, 200);
            pl200_old.push(po);
            pl200_new.push(pn);

            // 4. `youtube::cached` x 40 in 2,000-file cache directory (30 hits + 10 misses):
            let run_yt40 = |leg: bool| -> (f64, usize) {
                youtube::set_v163r2_piece8_yt_legacy(leg);
                let t0 = Instant::now();
                let hits = lookup_40.iter().filter(|id| youtube::cached(&yt_dir, id).is_some()).count();
                (t0.elapsed().as_secs_f64() * 1e3, hits)
            };
            let ((yo, ho), (yn, hn)) = if pair % 2 == 0 {
                (run_yt40(true), run_yt40(false))
            } else {
                let n = run_yt40(false);
                let o = run_yt40(true);
                (o, n)
            };
            assert_eq!(ho, 30);
            assert_eq!(hn, 30);
            yt_cached40_old.push(yo);
            yt_cached40_new.push(yn);

            // 5. `youtube::cached_ids` in 2,000-file cache directory:
            let (io, in_) = if pair % 2 == 0 {
                let t0 = Instant::now();
                let so = black_box(old_3a03dc0_yt_cached_ids(&yt_dir));
                let mo = t0.elapsed().as_secs_f64() * 1e3;
                let t1 = Instant::now();
                let sn = black_box(youtube::cached_ids(&yt_dir));
                let mn = t1.elapsed().as_secs_f64() * 1e3;
                assert_eq!(so.len(), 500);
                assert_eq!(so, sn);
                (mo, mn)
            } else {
                let t1 = Instant::now();
                let sn = black_box(youtube::cached_ids(&yt_dir));
                let mn = t1.elapsed().as_secs_f64() * 1e3;
                let t0 = Instant::now();
                let so = black_box(old_3a03dc0_yt_cached_ids(&yt_dir));
                let mo = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(so.len(), 500);
                assert_eq!(so, sn);
                (mo, mn)
            };
            yt_ids_old.push(io);
            yt_ids_new.push(in_);

            println!(
                "PIECE8_PAIR [pair#{} {order}]: fonts_fresh {fo:5.2}->{fn_:5.2}ms | fonts_warm {wo:5.2}->{wn:5.3}ms | pl200 {po:6.2}->{pn:5.2}ms | yt_cached40 {yo:6.2}->{yn:5.2}ms | yt_ids {io:5.2}->{in_:5.2}ms | diffs=0",
                pair + 1
            );
        }

        // 6. Per-frame UI allocation & time check on 50 YouTube hits + 500 cached IDs (Old clone vs New borrow):
        fn test_fmt_secs(s: f32) -> String {
            let s = s.max(0.0).round() as u32;
            format!("{}:{:02}", s / 60, s % 60)
        }
        let fake_hits: Vec<youtube::Hit> = (0..50).map(|i| youtube::Hit {
            id: format!("ytb{:08}", i),
            title: format!("Artist {i} - Song Title Number {i}"),
            channel: Some(format!("Channel {i}")),
            duration: Some(215.0),
            music: true,
        }).collect();
        let fake_ready: HashSet<String> = (0..500).map(|i| format!("ytb{:08}", i)).collect();

        let arm_ui_old = alloc_probe::arm();
        let t_ui_old = Instant::now();
        let mut old_rdy_cnt = 0usize;
        for _ in 0..200 {
            let hits = black_box(&fake_hits).clone();
            let ready = black_box(&fake_ready).clone();
            for hit in &hits {
                let sub = [hit.channel.clone(), hit.duration.map(test_fmt_secs)].into_iter().flatten().collect::<Vec<_>>().join(" · ");
                black_box(sub);
                if ready.contains(&hit.id) {
                    old_rdy_cnt += 1;
                }
            }
        }
        let ui_old_ms = t_ui_old.elapsed().as_secs_f64() * 1e3;
        let ui_old_allocs = alloc_probe::disarm(arm_ui_old);

        let arm_ui_new = alloc_probe::arm();
        let t_ui_new = Instant::now();
        let mut new_rdy_cnt = 0usize;
        for _ in 0..200 {
            let hits = black_box(&fake_hits);
            let ready = Some(black_box(&fake_ready));
            for hit in hits {
                let sub = match (&hit.channel, hit.duration) {
                    (Some(ch), Some(d)) => format!("{ch} · {}", test_fmt_secs(d)),
                    (Some(ch), None) => ch.clone(),
                    (None, Some(d)) => test_fmt_secs(d),
                    (None, None) => String::new(),
                };
                black_box(sub);
                if ready.is_some_and(|s| s.contains(&hit.id)) {
                    new_rdy_cnt += 1;
                }
            }
        }
        let ui_new_ms = t_ui_new.elapsed().as_secs_f64() * 1e3;
        let ui_new_allocs = alloc_probe::disarm(arm_ui_new);
        assert_eq!(old_rdy_cnt, new_rdy_cnt);
        println!(
            "PIECE8_YT_UI_200FRAMES: {ui_old_ms:.2} -> {ui_new_ms:.2} ms ({:.2}x) | allocs/frame {:.1} -> {:.1}",
            ui_old_ms / ui_new_ms.max(1e-6),
            ui_old_allocs as f64 / 200.0,
            ui_new_allocs as f64 / 200.0,
        );

        let summarize = |name: &str, o: &mut [f64], n: &mut [f64]| {
            o.sort_by(f64::total_cmp);
            n.sort_by(f64::total_cmp);
            let (om, ow) = (o[o.len() / 2], *o.last().unwrap());
            let (nm, nw) = (n[n.len() / 2], *n.last().unwrap());
            println!(
                "PIECE8_SUMMARY [{name:<26}]: med={om:7.3} worst={ow:7.3} -> med={nm:7.3} worst={nw:7.3} ms ({:.2}x, {:+.3} ms)",
                om / nm.max(1e-6),
                nm - om,
            );
        };
        summarize("f5_fonts_fresh_61mb", &mut fonts_fresh_old, &mut fonts_fresh_new);
        summarize("f5_fonts_warm_reapply", &mut fonts_warm_old, &mut fonts_warm_new);
        summarize("f5_playlist_200_tracks", &mut pl200_old, &mut pl200_new);
        summarize("f8_yt_cached_x40_2000files", &mut yt_cached40_old, &mut yt_cached40_new);
        summarize("f8_yt_cached_ids_2000files", &mut yt_ids_old, &mut yt_ids_new);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// The font for a title or name: a Chinese one is drawn in one Chinese face
/// (see `lyrics::zh::family_for`).
fn name_font(text: &str, size: f32) -> egui::FontId {
    match lyrics::zh::family_for(text) {
        Some(f) => egui::FontId::new(size, egui::FontFamily::Name(f.into())),
        None => egui::FontId::proportional(size),
    }
}

/// `text` on one line, cut with an ellipsis at `max_w`, left-centred at `pos`.
fn paint_one_line(ui: &egui::Ui, pos: egui::Pos2, text: &str, font: egui::FontId, color: Color32, max_w: f32) {
    let mut job = egui::text::LayoutJob::simple_singleline(text.to_owned(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(max_w.max(0.0));
    let galley = ui.fonts(|f| f.layout_job(job));
    let top = egui::Pos2::new(pos.x, pos.y - galley.size().y / 2.0);
    ui.painter().galley(top, galley, color);
}

/// A cohesive theme built from the app's own identity colors: the icon's
/// **Eigengrau** (#16161d) background and **Kugelblitz** (#94b1ff) accent. Softer
/// brand-tinted surfaces, gently rounded corners, and accent-coloured selection
/// and hover — a calmer look than egui's flat default grey. `dark` selects the
/// dark (default) or light variant; both share the accent and layout.
fn apply_theme(ctx: &egui::Context, dark: bool) {
    use egui::{Color32, CornerRadius, Stroke};

    let accent = pal::accent(dark);

    // A short ramp of tinted neutrals: dark climbs from the Eigengrau base,
    // light descends from near-white.
    let (bg0, bg1, bg2, bg3, bg4, bg5, line, faint) = if dark {
        (
            Color32::from_rgb(0x14, 0x15, 0x1c), // deepest (text fields, wells)
            Color32::from_rgb(0x18, 0x19, 0x21), // panels
            Color32::from_rgb(0x1e, 0x20, 0x2a), // windows / surfaces
            Color32::from_rgb(0x25, 0x27, 0x33), // resting widgets
            Color32::from_rgb(0x30, 0x33, 0x43), // hovered widgets
            Color32::from_rgb(0x3a, 0x3e, 0x52), // pressed widgets
            Color32::from_rgb(0x2a, 0x2c, 0x39), // hairline separators
            Color32::from_rgb(0x1c, 0x1d, 0x26), // faint
        )
    } else {
        (
            Color32::from_rgb(0xfb, 0xfb, 0xfd),
            Color32::from_rgb(0xec, 0xed, 0xf2),
            Color32::from_rgb(0xf4, 0xf5, 0xf9),
            Color32::from_rgb(0xe1, 0xe3, 0xea),
            Color32::from_rgb(0xd3, 0xd6, 0xe1),
            Color32::from_rgb(0xc2, 0xc6, 0xd5),
            Color32::from_rgb(0xd0, 0xd3, 0xdd),
            Color32::from_rgb(0xe7, 0xe8, 0xef),
        )
    };

    let mut style = (*ctx.style()).clone();
    // Start from egui's matching base so text colours / fg strokes are sensible,
    // then override the surfaces and accent.
    style.visuals = if dark { egui::Visuals::dark() } else { egui::Visuals::light() };
    let v = &mut style.visuals;
    v.dark_mode = dark;

    v.panel_fill = bg1;
    v.window_fill = bg2;
    v.extreme_bg_color = bg0;
    v.faint_bg_color = faint;
    v.window_stroke = Stroke::new(1.0, line);
    v.window_corner_radius = CornerRadius::same(9);
    v.menu_corner_radius = CornerRadius::same(7);

    // Selection + hyperlinks carry the accent.
    v.selection.bg_fill = if dark {
        accent.gamma_multiply(0.30)
    } else {
        Color32::from_rgb(0xc4, 0xd3, 0xf3)
    };
    v.selection.stroke = Stroke::new(1.0, accent);
    v.hyperlink_color = accent;

    let r = CornerRadius::same(6);
    let w = &mut v.widgets;
    w.noninteractive.corner_radius = r;
    w.noninteractive.bg_fill = bg2;
    w.noninteractive.bg_stroke = Stroke::new(1.0, line);

    w.inactive.corner_radius = r;
    w.inactive.bg_fill = bg3;
    w.inactive.weak_bg_fill = bg3;
    w.inactive.bg_stroke = Stroke::new(1.0, if dark {
        Color32::from_rgb(0x2f, 0x31, 0x3f)
    } else {
        Color32::from_rgb(0xcb, 0xce, 0xd8)
    });

    w.hovered.corner_radius = r;
    w.hovered.bg_fill = bg4;
    w.hovered.weak_bg_fill = bg4;
    w.hovered.bg_stroke = Stroke::new(1.0, accent.gamma_multiply(0.55));

    w.active.corner_radius = r;
    w.active.bg_fill = bg5;
    w.active.weak_bg_fill = bg5;
    w.active.bg_stroke = Stroke::new(1.0, accent);

    w.open.corner_radius = r;
    w.open.bg_fill = bg3;

    // A touch more breathing room, without disturbing the compact layout.
    style.spacing.item_spacing = egui::vec2(8.0, 5.0);
    style.spacing.button_padding = egui::vec2(7.0, 3.0);

    // Pin egui to the theme the user picked before installing the style.
    //
    // egui defaults `theme_preference` to `System` (`Memory::Options`), and on
    // any frame where the OS reports its theme it re-applies its *own*
    // `dark_style`/`light_style` over whatever `set_style` last put there. On a
    // machine whose Windows is set to Light that lands on the first frame: the
    // app starts in egui's stock light visuals while the settings panel still
    // reads "Dark", and toggling the switch appears to fix it only because
    // this function runs again. Declaring the preference stops egui resolving
    // a theme we did not ask for; setting both slots means that if it ever
    // does resolve one, it finds this style in both.
    let theme = if dark { egui::Theme::Dark } else { egui::Theme::Light };
    ctx.set_theme(egui::ThemePreference::from(theme));
    ctx.set_visuals_of(egui::Theme::Dark, style.visuals.clone());
    ctx.set_visuals_of(egui::Theme::Light, style.visuals.clone());
    ctx.set_style(style);
    mlog!("theme   applied {}", if dark { "dark" } else { "light" });
}

/// Dynamically holds Windows' 1 ms system timer resolution only while high-rate
/// frame pacing or active audio playback needs it, releasing it back to the OS
/// default (~15.6 ms) after 2 seconds of idle/stopped state and on Drop.
#[derive(Default)]
struct TimerResGuard {
    active: bool,
    idle_since: Option<Instant>,
}

impl TimerResGuard {
    fn set_high(&mut self, on: bool) {
        if on == self.active {
            return;
        }
        #[cfg(windows)]
        unsafe {
            if on {
                windows_sys::Win32::Media::timeBeginPeriod(1);
            } else {
                windows_sys::Win32::Media::timeEndPeriod(1);
            }
        }
        self.active = on;
    }

    fn update(&mut self, need_high: bool) {
        if need_high {
            self.idle_since = None;
            self.set_high(true);
        } else if self.active {
            let since = *self.idle_since.get_or_insert_with(Instant::now);
            if since.elapsed() >= Duration::from_secs(2) {
                self.set_high(false);
                self.idle_since = None;
            }
        }
    }

    fn release(&mut self) {
        self.idle_since = None;
        self.set_high(false);
    }

    #[cfg(test)]
    fn is_active(&self) -> bool {
        self.active
    }
}

impl Drop for TimerResGuard {
    fn drop(&mut self) {
        self.release();
    }
}

/// Axis-aligned integer screen rectangle `[l, r) × [t, b)` for window occlusion tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IRect {
    l: i32,
    t: i32,
    r: i32,
    b: i32,
}

impl IRect {
    fn is_empty(self) -> bool {
        self.r <= self.l || self.b <= self.t
    }

    fn inset(self, px: i32) -> Self {
        Self { l: self.l + px, t: self.t + px, r: self.r - px, b: self.b - px }
    }

    fn intersect(self, other: Self) -> Option<Self> {
        let ir = Self {
            l: self.l.max(other.l),
            t: self.t.max(other.t),
            r: self.r.min(other.r),
            b: self.b.min(other.b),
        };
        (!ir.is_empty()).then_some(ir)
    }
}

/// Subtract `blocker` from `a`, appending up to 4 non-overlapping remaining pieces into `out`.
fn subtract_rect(a: IRect, b: IRect, out: &mut Vec<IRect>) {
    let il = a.l.max(b.l);
    let it = a.t.max(b.t);
    let ir = a.r.min(b.r);
    let ib = a.b.min(b.b);
    if il >= ir || it >= ib {
        out.push(a);
        return;
    }
    if a.t < it {
        out.push(IRect { l: a.l, t: a.t, r: a.r, b: it });
    }
    if ib < a.b {
        out.push(IRect { l: a.l, t: ib, r: a.r, b: a.b });
    }
    if a.l < il {
        out.push(IRect { l: a.l, t: it, r: il, b: ib });
    }
    if ir < a.r {
        out.push(IRect { l: ir, t: it, r: a.r, b: ib });
    }
}

/// DPI-scaled rounded-corner inset in physical pixels: Windows 11 rounds non-maximized
/// top-level corners by 8 DIPs (8 px @ 100%, 10 px @ 125%, 12 px @ 150%, 16 px @ 200%).
#[inline]
fn rounded_corner_inset_px(dpi: u32) -> i32 {
    let d = dpi.clamp(96, 480);
    ((8 * d + 95) / 96).max(8) as i32
}

/// Intersect `target` with the union of active display monitors (handling multi-monitor
/// negative virtual desktop coordinates and partially off-screen windows).
/// If `monitors` is empty (API unavailable), falls back to `[target]`.
fn clip_target_to_monitors(target: IRect, monitors: &[IRect]) -> Vec<IRect> {
    if target.is_empty() {
        return Vec::new();
    }
    if monitors.is_empty() {
        return vec![target];
    }
    let mut pieces = Vec::new();
    for &m in monitors {
        if let Some(inter) = target.intersect(m) {
            pieces.push(inter);
        }
    }
    pieces
}

/// Extended window style flags relevant to occlusion eligibility.
const OCCL_EX_TOPMOST: u32 = 0x0000_0008;
const OCCL_EX_TRANSPARENT: u32 = 0x0000_0020;
const OCCL_EX_TOOLWINDOW: u32 = 0x0000_0080;
const OCCL_EX_LAYERED: u32 = 0x0008_0000;
const OCCL_EX_NOREDIRECTIONBITMAP: u32 = 0x0020_0000;
const OCCL_EX_NOACTIVATE: u32 = 0x0800_0000;

/// Metadata for one candidate occluder above the target in z-order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OccluderInfo {
    rect: IRect,
    dpi: u32,
    zoomed: bool,
    visible: bool,
    iconic: bool,
    cloaked: bool,
    ex_style: u32,
    /// When `WS_EX_LAYERED` is set: true ONLY if `GetLayeredWindowAttributes`
    /// succeeded with no colorkey and alpha == 255 (or no `LWA_ALPHA` flag).
    layered_opaque: bool,
    /// True if `GetWindowRgnBox` reports a non-rectangular `COMPLEXREGION` or a
    /// clip region strictly smaller than the window bounds.
    shaped_region: bool,
    /// True for a `WorkerW` / `Progman` desktop shell window that owns
    /// `SHELLDLL_DefView` (raised above normal windows by `Win+D`).
    is_desktop_shell: bool,
}

/// Effective opaque rectangle contributed by `occ` toward covering a target
/// window (whose own topmost flag is `target_topmost`). Returns `None` if `occ`
/// is invisible, translucent, DirectComposition/UWP overlay, shaped, tool
/// palette, or in a lower z-band than an always-on-top target.
fn occluder_opaque_rect(occ: &OccluderInfo, target_topmost: bool) -> Option<IRect> {
    if !occ.visible || occ.iconic || occ.cloaked || occ.shaped_region {
        return None;
    }
    let occ_topmost = occ.ex_style & OCCL_EX_TOPMOST != 0;
    if target_topmost && !occ_topmost {
        return None;
    }
    if occ.is_desktop_shell {
        // Win+D raises the desktop shell (`WorkerW`/`Progman` hosting `SHELLDLL_DefView`)
        // over normal windows; it may carry `WS_EX_TOOLWINDOW` or `WS_EX_NOACTIVATE`
        // depending on Windows build, yet covers the entire monitor opaquely.
        return (!occ.rect.is_empty()).then_some(occ.rect);
    }
    if occ.ex_style
        & (OCCL_EX_TRANSPARENT
            | OCCL_EX_NOACTIVATE
            | OCCL_EX_NOREDIRECTIONBITMAP
            | OCCL_EX_TOOLWINDOW)
        != 0
    {
        return None;
    }
    if occ.ex_style & OCCL_EX_LAYERED != 0 && !occ.layered_opaque {
        return None;
    }
    let r = if occ.zoomed {
        occ.rect
    } else {
        occ.rect.inset(rounded_corner_inset_px(occ.dpi))
    };
    (!r.is_empty()).then_some(r)
}

/// Pure multi-monitor occlusion solver shared by Win32 queries and unit tests.
/// Clips `target` to active `monitors` and subtracts each eligible occluder's
/// DPI-inset opaque rectangle. Conservatively returns `false` if `target` has
/// no on-screen portion or fragments past 64 pieces.
fn rects_fully_covered_on_monitors(
    target: IRect,
    target_topmost: bool,
    monitors: &[IRect],
    occluders: &[OccluderInfo],
) -> bool {
    let mut rem = clip_target_to_monitors(target, monitors);
    if rem.is_empty() {
        return false;
    }
    let mut next = Vec::new();
    for occ in occluders {
        let Some(br) = occluder_opaque_rect(occ, target_topmost) else {
            continue;
        };
        next.clear();
        for &r in &rem {
            subtract_rect(r, br, &mut next);
            if next.len() > 64 {
                return false;
            }
        }
        std::mem::swap(&mut rem, &mut next);
        if rem.is_empty() {
            return true;
        }
    }
    false
}

/// True when `blockers` completely cover `target`. Conservatives out (returns `false`)
/// if the uncovered region fragments beyond 64 rectangles.
#[cfg(test)]
fn rects_fully_covered(target: IRect, blockers: &[IRect]) -> bool {
    let occs: Vec<OccluderInfo> = blockers
        .iter()
        .map(|&rect| OccluderInfo {
            rect,
            dpi: 96,
            zoomed: true,
            visible: true,
            iconic: false,
            cloaked: false,
            ex_style: 0,
            layered_opaque: true,
            shaped_region: false,
            is_desktop_shell: false,
        })
        .collect();
    rects_fully_covered_on_monitors(target, false, &[], &occs)
}

/// Pure state-machine step for occlusion caching and the "never stay throttled
/// once visible again" invariant.
///
/// Key rule: when `was_occluded` is ALREADY `true`, NEVER trust a stale cached
/// `true` across any wake (`WM_PAINT`, `Win+D` restore, timer, media key) —
/// always re-query immediately so uncovering clears throttling on the very first
/// wake frame and triggers an immediate repaint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OcclusionStepResult {
    occluded: bool,
    queried: bool,
    uncovered_now: bool,
}

fn step_occlusion_state(
    was_occluded: bool,
    cache_expired: bool,
    clear_immediately: bool,
    probe: impl FnOnce() -> bool,
) -> OcclusionStepResult {
    if clear_immediately {
        return OcclusionStepResult {
            occluded: false,
            queried: false,
            uncovered_now: was_occluded,
        };
    }
    // Always re-verify when currently throttled (`was_occluded`) so an uncover
    // event (`Win+D` restore, closing the covering window) can NEVER be masked
    // by the 200 ms probe throttle while visible.
    if was_occluded || cache_expired {
        let now_occluded = probe();
        return OcclusionStepResult {
            occluded: now_occluded,
            queried: true,
            uncovered_now: was_occluded && !now_occluded,
        };
    }
    OcclusionStepResult {
        occluded: false,
        queried: false,
        uncovered_now: false,
    }
}

/// Pure tray-minimize / OS-minimize state tracker.
///
/// A window hidden to the system tray via `ShowWindow(SW_HIDE)` clears
/// `WS_VISIBLE` (`visible == false`) WITHOUT setting `IsIconic` (`iconic == false`).
/// Tracking `ever_visible` prevents false throttling before the window is first
/// shown (or in headless tests) while catching both taskbar-minimize and
/// hide-to-tray, and immediately clearing once `visible && !iconic` returns.
fn update_hidden_or_minimized(ever_visible: &mut bool, visible: bool, iconic: bool) -> bool {
    if iconic {
        return true;
    }
    if visible {
        *ever_visible = true;
        return false;
    }
    *ever_visible
}

#[cfg(windows)]
fn hwnd_dpi(hwnd: windows_sys::Win32::Foundation::HWND) -> u32 {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    type GetDpiFn = unsafe extern "system" fn(windows_sys::Win32::Foundation::HWND) -> u32;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(name: *const u16) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *const c_void;
    }
    static FN: OnceLock<Option<GetDpiFn>> = OnceLock::new();
    let f = *FN.get_or_init(|| unsafe {
        let name: Vec<u16> = "user32.dll\0".encode_utf16().collect();
        let m = GetModuleHandleW(name.as_ptr());
        if m.is_null() {
            return None;
        }
        let p = GetProcAddress(m, b"GetDpiForWindow\0".as_ptr());
        if p.is_null() {
            None
        } else {
            Some(std::mem::transmute::<*const c_void, GetDpiFn>(p))
        }
    });
    match f {
        Some(get_dpi) => {
            let d = unsafe { get_dpi(hwnd) };
            if d >= 96 { d } else { 96 }
        }
        None => 96,
    }
}

#[cfg(windows)]
fn active_monitor_rects() -> Vec<IRect> {
    use windows_sys::Win32::Foundation::{BOOL, LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        EnumDisplayMonitors, GetMonitorInfoW, HDC, HMONITOR, MONITORINFO,
    };

    unsafe extern "system" fn cb(
        hmon: HMONITOR,
        _hdc: HDC,
        _rc: *mut RECT,
        data: LPARAM,
    ) -> BOOL {
        unsafe {
            let out = &mut *(data as *mut Vec<IRect>);
            let mut mi: MONITORINFO = std::mem::zeroed();
            mi.cbSize = std::mem::size_of::<MONITORINFO>() as u32;
            if GetMonitorInfoW(hmon, &mut mi) != 0 {
                let r = mi.rcMonitor;
                let ir = IRect { l: r.left, t: r.top, r: r.right, b: r.bottom };
                if !ir.is_empty() {
                    out.push(ir);
                }
            }
            1
        }
    }

    let mut rects = Vec::new();
    unsafe {
        EnumDisplayMonitors(
            std::ptr::null_mut(),
            std::ptr::null(),
            Some(cb),
            (&mut rects as *mut Vec<IRect>) as LPARAM,
        );
    }
    rects
}

#[cfg(windows)]
fn is_desktop_shell_window(w: windows_sys::Win32::Foundation::HWND) -> bool {
    use windows_sys::Win32::UI::WindowsAndMessaging::{FindWindowExW, GetClassNameW};
    let mut cls = [0u16; 64];
    let n = unsafe { GetClassNameW(w, cls.as_mut_ptr(), cls.len() as i32) };
    if n <= 0 {
        return false;
    }
    let name = String::from_utf16_lossy(&cls[..n as usize]);
    if name != "WorkerW" && name != "Progman" {
        return false;
    }
    // Only count a WorkerW / Progman that actually hosts `SHELLDLL_DefView`
    // (the opaque Win+D desktop surface), never empty transparent WorkerW helpers.
    let child: Vec<u16> = "SHELLDLL_DefView\0".encode_utf16().collect();
    let found = unsafe {
        FindWindowExW(w, std::ptr::null_mut(), child.as_ptr(), std::ptr::null())
    };
    !found.is_null()
}

/// Direct Win32 check for taskbar-minimized (`IsIconic`) OR minimized-to-tray
/// (`SW_HIDE`, i.e. `IsWindowVisible == 0` after the window was previously visible).
#[cfg(windows)]
fn hwnd_hidden_or_minimized(hwnd_raw: isize, ever_visible: &mut bool) -> bool {
    use windows_sys::Win32::Foundation::HWND;
    use windows_sys::Win32::UI::WindowsAndMessaging::{IsIconic, IsWindowVisible};
    if hwnd_raw == 0 {
        return false;
    }
    let hwnd = hwnd_raw as HWND;
    unsafe {
        let visible = IsWindowVisible(hwnd) != 0;
        let iconic = IsIconic(hwnd) != 0;
        update_hidden_or_minimized(ever_visible, visible, iconic)
    }
}

#[cfg(not(windows))]
fn hwnd_hidden_or_minimized(_hwnd_raw: isize, _ever_visible: &mut bool) -> bool {
    false
}

/// Conservative check on Windows whether `hwnd` is completely obscured by opaque,
/// visible windows above it in z-order (or cloaked on another Virtual Desktop),
/// accounting for multi-monitor bounds, DPI-scaled rounded corners, always-on-top
/// bands, DirectComposition/layered/shaped overlays, and `Win+D`.
#[cfg(windows)]
fn is_hwnd_fully_occluded(hwnd_raw: isize) -> bool {
    use windows_sys::Win32::Foundation::{HWND, RECT};
    use windows_sys::Win32::Graphics::Dwm::{
        DwmGetWindowAttribute, DWMWA_CLOAKED, DWMWA_EXTENDED_FRAME_BOUNDS,
    };
    use windows_sys::Win32::Graphics::Gdi::{GetWindowRgnBox, COMPLEXREGION, SIMPLEREGION};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetForegroundWindow, GetLayeredWindowAttributes, GetWindow, GetWindowLongW,
        GetWindowRect, IsIconic, IsWindowVisible, IsZoomed, GWL_EXSTYLE, GW_HWNDPREV,
        LWA_ALPHA, LWA_COLORKEY, WS_EX_LAYERED, WS_EX_TOPMOST,
    };
    if hwnd_raw == 0 {
        return false;
    }
    let hwnd = hwnd_raw as HWND;
    // SAFETY: read-only Win32 queries on top-level window handles.
    unsafe {
        if IsWindowVisible(hwnd) == 0 || IsIconic(hwnd) != 0 {
            return false;
        }
        if GetForegroundWindow() == hwnd {
            return false;
        }
        let mut cloaked: u32 = 0;
        if DwmGetWindowAttribute(
            hwnd,
            DWMWA_CLOAKED as u32,
            &mut cloaked as *mut u32 as *mut _,
            std::mem::size_of::<u32>() as u32,
        ) == 0
            && cloaked != 0
        {
            return true;
        }
        let dwm_rect = |w: HWND| -> Option<IRect> {
            let mut r: RECT = std::mem::zeroed();
            if DwmGetWindowAttribute(
                w,
                DWMWA_EXTENDED_FRAME_BOUNDS as u32,
                &mut r as *mut RECT as *mut _,
                std::mem::size_of::<RECT>() as u32,
            ) != 0
            {
                return None;
            }
            let ir = IRect { l: r.left, t: r.top, r: r.right, b: r.bottom };
            (!ir.is_empty()).then_some(ir)
        };
        let target = dwm_rect(hwnd).or_else(|| {
            let mut r: RECT = std::mem::zeroed();
            (GetWindowRect(hwnd, &mut r) != 0)
                .then_some(IRect { l: r.left, t: r.top, r: r.right, b: r.bottom })
                .filter(|ir| !ir.is_empty())
        });
        let Some(target) = target else { return false };
        let target_topmost = (GetWindowLongW(hwnd, GWL_EXSTYLE) as u32) & WS_EX_TOPMOST != 0;
        let monitors = active_monitor_rects();
        let mut occluders = Vec::new();
        let mut cur = GetWindow(hwnd, GW_HWNDPREV);
        let mut steps = 0usize;
        while !cur.is_null() && steps < 256 {
            steps += 1;
            let w = cur;
            cur = GetWindow(w, GW_HWNDPREV);
            let visible = IsWindowVisible(w) != 0;
            let iconic = IsIconic(w) != 0;
            if !visible || iconic {
                continue;
            }
            let mut w_cloaked: u32 = 0;
            let cloaked = DwmGetWindowAttribute(
                w,
                DWMWA_CLOAKED as u32,
                &mut w_cloaked as *mut u32 as *mut _,
                std::mem::size_of::<u32>() as u32,
            ) == 0
                && w_cloaked != 0;
            if cloaked {
                continue;
            }
            // For blockers, NEVER fall back to `GetWindowRect` (which includes
            // invisible 7-14 px DWM drop-shadow borders that can falsely cover a
            // visible sliver of Moosik).
            let Some(rect) = dwm_rect(w) else { continue };
            let ex_style = GetWindowLongW(w, GWL_EXSTYLE) as u32;
            let layered_opaque = if ex_style & WS_EX_LAYERED != 0 {
                let (mut key, mut alpha, mut flags) = (0u32, 0u8, 0u32);
                GetLayeredWindowAttributes(w, &mut key, &mut alpha, &mut flags) != 0
                    && (flags & LWA_COLORKEY == 0)
                    && (flags & LWA_ALPHA == 0 || alpha == 255)
            } else {
                true
            };
            let mut rgn_rc: RECT = std::mem::zeroed();
            let rgn_kind = GetWindowRgnBox(w, &mut rgn_rc);
            let shaped_region = match rgn_kind {
                k if k == COMPLEXREGION as i32 => true,
                k if k == SIMPLEREGION as i32 => {
                    let rw = rgn_rc.right - rgn_rc.left;
                    let rh = rgn_rc.bottom - rgn_rc.top;
                    rw < (rect.r - rect.l) || rh < (rect.b - rect.t)
                }
                _ => false,
            };
            let is_desktop_shell = is_desktop_shell_window(w);
            let zoomed = IsZoomed(w) != 0;
            let dpi = if zoomed || is_desktop_shell { 96 } else { hwnd_dpi(w) };
            occluders.push(OccluderInfo {
                rect,
                dpi,
                zoomed,
                visible,
                iconic,
                cloaked,
                ex_style,
                layered_opaque,
                shaped_region,
                is_desktop_shell,
            });
        }
        rects_fully_covered_on_monitors(target, target_topmost, &monitors, &occluders)
    }
}

#[cfg(not(windows))]
fn is_hwnd_fully_occluded(_hwnd_raw: isize) -> bool {
    false
}

/// The primary monitor's current refresh rate in Hz, if it can be determined.
/// Used to default the spectrum window's Max FPS so the animation runs as
/// smoothly as the display allows without the user having to bump it manually.
#[cfg(windows)]
fn monitor_refresh_hz() -> Option<f32> {
    monitor_refresh_hz_at(None)
}

/// The refresh rate of the monitor holding `at` (physical pixels), or of the
/// primary monitor.
#[cfg(windows)]
fn monitor_refresh_hz_at(at: Option<(i32, i32)>) -> Option<f32> {
    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{
        EnumDisplaySettingsW, GetMonitorInfoW, MonitorFromPoint, DEVMODEW, ENUM_CURRENT_SETTINGS,
        MONITORINFOEXW, MONITOR_DEFAULTTOPRIMARY,
    };
    // SAFETY: plain Win32 queries into zeroed structs sized as the API asks;
    // the device name is NUL-terminated by GetMonitorInfoW.
    unsafe {
        let mut device = std::ptr::null();
        let mut info: MONITORINFOEXW = std::mem::zeroed();
        if let Some((x, y)) = at {
            let mon = MonitorFromPoint(POINT { x, y }, MONITOR_DEFAULTTOPRIMARY);
            info.monitorInfo.cbSize = std::mem::size_of::<MONITORINFOEXW>() as u32;
            if GetMonitorInfoW(mon, &mut info.monitorInfo) != 0 {
                device = info.szDevice.as_ptr();
            }
        }
        let mut dm: DEVMODEW = std::mem::zeroed();
        dm.dmSize = std::mem::size_of::<DEVMODEW>() as u16;
        if EnumDisplaySettingsW(device, ENUM_CURRENT_SETTINGS, &mut dm) != 0 {
            let hz = dm.dmDisplayFrequency;
            // 0 or 1 mean "hardware default / unspecified" per the Win32 docs.
            if hz > 1 {
                return Some(hz as f32);
            }
        }
    }
    None
}
#[cfg(not(windows))]
fn monitor_refresh_hz() -> Option<f32> { None }
#[cfg(not(windows))]
fn monitor_refresh_hz_at(_at: Option<(i32, i32)>) -> Option<f32> { None }

/// Wait out one frame of `target_fps` from `last`, ending on a refresh of the
/// display, so every frame stays up for a whole number of refreshes.
///
/// A plain sleep ends at an arbitrary point of the refresh: at 170 fps on a
/// 180 Hz screen, about ten frames a second were held for two refreshes, and
/// 60 fps drifted between two and four. So: sleep to half a refresh short of
/// the frame, then let DWM's next composition end the wait.
#[cfg(windows)]
fn pace_frame(last: Instant, swap_wait: Duration, target_fps: f32, refresh_hz: f32) {
    let period = 1.0 / refresh_hz;
    let k = (refresh_hz / target_fps).round().max(1.0);
    if vsync_waited(k, swap_wait, last.elapsed(), refresh_hz) {
        return;
    }
    let sleep_to = |secs: f32| {
        let (want, dt) = (Duration::from_secs_f32(secs), last.elapsed());
        if dt < want {
            std::thread::sleep(want - dt);
        }
    };
    sleep_to((k - 0.5) * period);
    // SAFETY: takes nothing; blocks until DWM's next composition. It fails
    // (and returns at once) without composition; then the sleep finishes the frame.
    if unsafe { windows_sys::Win32::Graphics::Dwm::DwmFlush() } < 0 {
        sleep_to(k * period);
    }
}
/// At one refresh a frame, whether the last frame's swap already waited for
/// the display (vsync): then the frame is paced, and a DwmFlush on top of it
/// waited out a second refresh, so every frame was held for two (half rate,
/// judder). Divided rates (k ≥ 2) keep pacing.
///
/// `swap_wait` is the time between one update() ending and the next one
/// starting (eframe's paint and swap), `interval` the whole frame. The
/// whole frame alone cannot tell: at 144–240 Hz a frame's own work can fill
/// half a refresh, and a swap that does not block (window covered, driver
/// ignoring the swap interval) then ran unpaced. So the swap must have
/// waited a quarter refresh and the frame lasted three quarters; or the
/// frame already took about a whole refresh, when there is nothing to pace.
/// Either way frames never run faster than 4/3 of the refresh.
#[cfg_attr(not(windows), allow(dead_code))]
fn vsync_waited(k: f32, swap_wait: Duration, interval: Duration, refresh_hz: f32) -> bool {
    let period = 1.0 / refresh_hz;
    let (swap, frame) = (swap_wait.as_secs_f32(), interval.as_secs_f32());
    k <= 1.0 && (frame >= 0.9 * period || (swap >= 0.25 * period && frame >= 0.75 * period))
}

/// ponytail: how far the shown position may run ahead of the device's count;
/// past the longest device buffer opened (40 ms).
const POS_CARRY: Duration = Duration::from_millis(50);

/// The playing position as drawn. Bit-perfect and native outputs count frames
/// a device buffer at a time (5–40 ms), so a seek fill or a beat pulse drawn
/// at 144–240 Hz moved in steps. Between counts this carries the last count
/// on by the time since it changed, at most `POS_CARRY`, never backwards while
/// playing; a count going back (a seek, the next track) or a pause starts it
/// over. Display only: audio logic reads the raw count.
#[derive(Clone, Copy, Debug, Default)]
struct ShownPos {
    raw: Duration,
    at: Option<Instant>,
    shown: Duration,
}

impl ShownPos {
    fn show(&mut self, raw: Duration, now: Instant, playing: bool) -> Duration {
        if !playing {
            *self = Self { raw, at: None, shown: raw };
            return raw;
        }
        let back = raw < self.raw;
        if raw != self.raw || self.at.is_none() {
            self.raw = raw;
            self.at = Some(now);
        }
        let since = self.at.map_or(Duration::ZERO, |t| now.saturating_duration_since(t));
        let carried = raw + since.min(POS_CARRY);
        self.shown = if back { carried } else { self.shown.max(carried) };
        self.shown
    }
}

#[cfg(not(windows))]
fn pace_frame(last: Instant, _swap_wait: Duration, target_fps: f32, _refresh_hz: f32) {
    let (want, dt) = (Duration::from_secs_f32(1.0 / target_fps), last.elapsed());
    if dt < want {
        std::thread::sleep(want - dt);
    }
}

/// How the frame limiter asks for the next frame.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Plan {
    /// Every frame, paced to this many a second.
    Paced(f32),
    /// One wake-up after this long; input still repaints at once.
    After(Duration),
}

/// What the frame limiter looks at, gathered at the top of a frame.
#[derive(Clone, Copy, Debug, Default)]
struct RepaintState {
    playing: bool,
    /// A seek in flight, or analysis running.
    busy: bool,
    spectrum_open: bool,
    /// A short tween in flight, started by the user.
    tween: bool,
    /// Something drawn moves with the music by itself, or may.
    ambient: bool,
    max_fps: f32,
    refresh_hz: f32,
    /// The song's position and length in seconds, and how fast it plays.
    pos: f64,
    total: Option<f64>,
    rate: f64,
    /// The seek bar's width in physical pixels; 0 before it is drawn.
    bar_px: f32,
    /// How long, in song time, until the shown lyrics change.
    lyrics_due: Option<Duration>,
}

/// The pace of the next frame, called while frames are wanted. Playing with
/// nothing moving but the seek bar and the clock, it wakes only when one of
/// them would change on screen; everything else keeps today's rates.
fn repaint_plan(s: &RepaintState) -> Plan {
    let base = match (s.spectrum_open, s.playing || s.busy) {
        (true, true) => s.max_fps.max(1.0), // live spectrum
        (true, false) => 30.0,              // open detached viewport or settling async work
        (false, _) => 60.0,                 // main-window seek bar / progress
    };
    if s.tween {
        return Plan::Paced(base.max(s.refresh_hz));
    }
    if !s.playing || s.busy || s.spectrum_open || s.ambient {
        return Plan::Paced(base);
    }
    let rate = s.rate.max(1.0);
    // The clock shows whole seconds: wake just past the next one (a frame's
    // slack, as egui wakes up to a frame early).
    let mut d = (1.0 - s.pos.fract()) / rate + 1.0 / 60.0;
    if let Some(total) = s.total.filter(|t| *t > 0.0) {
        // And when the seek bar's fill reaches the next pixel.
        if s.bar_px >= 1.0 {
            d = d.min(total / s.bar_px as f64 / rate);
        }
        // And just past the song's end, where the next one's title shows.
        d = d.min((total - s.pos).max(0.0) / rate + 1.0 / 60.0);
    }
    if let Some(due) = s.lyrics_due {
        d = d.min(due.as_secs_f64() / rate);
    }
    // ponytail: half a second at most, a 60th at least, whatever the song.
    Plan::After(Duration::from_secs_f64(d.clamp(1.0 / 60.0, 0.5)))
}

/// Leave the audio thread room to run.
///
/// The superlet pre-process is rayon-parallel and saturating: on a default
/// global pool it takes one worker per hardware thread and holds them all, at
/// normal priority, for minutes on end. The output callback is one more thread
/// wanting the same cores, and it has a hard deadline — miss it and the device
/// plays whatever is left in its buffer, which is audible.
///
/// Reserving two threads costs a little throughput (the analyser is the only
/// heavy rayon user, and it scales sub-linearly at the top end anyway) and buys
/// the scheduler somewhere to put the render thread that isn't "preempt a
/// worker mid-FFT". `build_global` can only be called once and only before the
/// pool is first used, so it happens here, before anything spawns.
fn cap_worker_threads() {
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let workers = cores.saturating_sub(2).max(1);
    // Failure means the pool was already built — nothing to do, and not worth
    // failing a launch over.
    let _ = rayon::ThreadPoolBuilder::new().num_threads(workers).build_global();
}

fn main() -> eframe::Result {
    log::init();
    log::install_panic_hook();
    // Before anything slow: what the last run left behind, then this run's
    // own "running" marker.
    crash_report::start();
    cap_worker_threads();
    let icon = eframe::icon_data::from_png_bytes(
        include_bytes!("../assets/icon.png")
    ).expect("invalid icon PNG");
    mlog!("icon    window icon decoded, {}x{}", icon.width, icon.height);
    // Adapter enumeration and the one-off GPU probe, off the UI thread. Both
    // are first-call-only and both can be slow on unfamiliar hardware; done
    // lazily they landed inside a repaint and looked like a hang.
    spectrum::gpu_calib::warm();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Moosik")
            .with_inner_size([800.0, 600.0])
            .with_min_inner_size([720.0, 540.0])
            .with_icon(icon),
        ..Default::default()
    };
    eframe::run_native(
        "Moosik",
        options,
        Box::new(|cc| Ok(Box::new(MoosikApp::new(cc)))),
    )
}

// ---------------------------------------------------------------------------
// Data types
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Track {
    path: PathBuf,
    title: String,
    artist: String,
    album: String,
    year: Option<u32>,
    genre: Option<String>,
    track_number: Option<u32>,
    duration: Option<Duration>,
    // audio stream properties (from lofty AudioProperties)
    sample_rate: Option<u32>,
    channels: Option<u8>,
    bit_depth: Option<u8>,
    bitrate: Option<u32>,   // avg kbps
    file_size: u64,
    codec: &'static str,
    lossless: Option<bool>,
    // ReplayGain tags (dB gain, linear peak), if present in the file.
    rg_track_gain: Option<f32>,
    rg_album_gain: Option<f32>,
    rg_track_peak: Option<f32>,
    rg_album_peak: Option<f32>,
}

impl Track {
    fn load(path: PathBuf) -> Self {
        let m = read_metadata(&path);
        Track {
            path,
            title: m.title, artist: m.artist, album: m.album,
            year: m.year, genre: m.genre, track_number: m.track_number,
            duration: m.duration,
            sample_rate: m.sample_rate, channels: m.channels,
            bit_depth: m.bit_depth, bitrate: m.bitrate,
            file_size: m.file_size,
            codec: m.codec, lossless: m.lossless,
            rg_track_gain: m.rg_track_gain, rg_album_gain: m.rg_album_gain,
            rg_track_peak: m.rg_track_peak, rg_album_peak: m.rg_album_peak,
        }
    }

    /// Fast startup track built from already-loaded `library.json` metadata
    /// without opening the audio file on disk. Audio properties (`sample_rate`,
    /// `bit_depth`, ReplayGain) are filled in shortly after Frame 1 by
    /// `moosik-playlist-hydrate` (or synchronously in `play_index` if played first).
    fn from_library_song(path: PathBuf, song: &library::Song) -> Self {
        let codec = if dsd::is_dsd_path(&path) { "DSD" } else { codec_name(&path) };
        let lossless = match codec {
            "FLAC" | "WAV" | "AIFF" | "ALAC" | "APE" | "WavPack" | "DSD" => Some(true),
            "MP3" | "AAC" | "M4A" | "OGG" | "Opus" | "WebM" => Some(false),
            _ => None,
        };
        Track {
            path,
            title: song.title.clone(),
            artist: song.artist.clone(),
            album: song.album.clone(),
            year: song.year,
            genre: song.genre.clone(),
            track_number: song.track,
            duration: song.seconds.filter(|s| s.is_finite() && *s > 0.0).map(Duration::from_secs_f32),
            sample_rate: None,
            channels: None,
            bit_depth: None,
            bitrate: None,
            file_size: song.size,
            codec,
            lossless,
            rg_track_gain: None,
            rg_album_gain: None,
            rg_track_peak: None,
            rg_album_peak: None,
        }
    }

    /// Minimal startup stub for a path not yet indexed in `library.json`.
    fn stub(path: PathBuf) -> Self {
        let title = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("Unknown")
            .to_string();
        let codec = if dsd::is_dsd_path(&path) { "DSD" } else { codec_name(&path) };
        let lossless = match codec {
            "FLAC" | "WAV" | "AIFF" | "ALAC" | "APE" | "WavPack" | "DSD" => Some(true),
            "MP3" | "AAC" | "M4A" | "OGG" | "Opus" | "WebM" => Some(false),
            _ => None,
        };
        Track {
            path,
            title,
            artist: "Unknown Artist".to_string(),
            album: "Unknown Album".to_string(),
            year: None,
            genre: None,
            track_number: None,
            duration: None,
            sample_rate: None,
            channels: None,
            bit_depth: None,
            bitrate: None,
            file_size: 0,
            codec,
            lossless,
            rg_track_gain: None,
            rg_album_gain: None,
            rg_track_peak: None,
            rg_album_peak: None,
        }
    }

    fn load_many(paths: Vec<PathBuf>) -> Vec<Self> {
        if paths.len() < 8 {
            return paths.into_iter().map(Self::load).collect();
        }
        let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 6).min(paths.len());
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut slots: Vec<Option<Self>> = (0..paths.len()).map(|_| None).collect();
        let slots_mtx = std::sync::Mutex::new(&mut slots[..]);
        std::thread::scope(|s| {
            for _ in 0..workers {
                let paths_ref = &paths;
                let next_ref = &next;
                let slots_ref = &slots_mtx;
                s.spawn(move || {
                    let mut done = Vec::new();
                    loop {
                        let start = next_ref.fetch_add(8, std::sync::atomic::Ordering::Relaxed);
                        if start >= paths_ref.len() {
                            break;
                        }
                        let end = (start + 8).min(paths_ref.len());
                        for (i, p) in paths_ref[start..end].iter().enumerate() {
                            done.push((start + i, Self::load(p.clone())));
                        }
                    }
                    if !done.is_empty()
                        && let Ok(mut g) = slots_ref.lock()
                    {
                        for (idx, tr) in done {
                            g[idx] = Some(tr);
                        }
                    }
                });
            }
        });
        slots.into_iter().map(|t| t.expect("every slot filled")).collect()
    }

    fn display_title(&self) -> &str { &self.title }
}

struct TrackMeta {
    title: String, artist: String, album: String,
    year: Option<u32>, genre: Option<String>, track_number: Option<u32>,
    duration: Option<Duration>,
    sample_rate: Option<u32>, channels: Option<u8>,
    bit_depth: Option<u8>, bitrate: Option<u32>,
    file_size: u64,
    codec: &'static str,
    lossless: Option<bool>,
    rg_track_gain: Option<f32>, rg_album_gain: Option<f32>,
    rg_track_peak: Option<f32>, rg_album_peak: Option<f32>,
}

/// Parse a ReplayGain gain string ("-7.30 dB", "+2.4", …) to dB.
fn parse_rg_gain(s: &str) -> Option<f32> {
    s.trim().trim_end_matches("dB").trim_end_matches("DB").trim().parse::<f32>().ok()
}

/// Parse a ReplayGain peak string (linear sample peak, e.g. "0.988553").
fn parse_rg_peak(s: &str) -> Option<f32> {
    s.trim().parse::<f32>().ok().filter(|p| *p > 0.0)
}

/// Read a file's tags with lofty. DSD containers aren't a lofty file type,
/// but both carry a standard ID3v2 blob (DSF via a header pointer, DFF via an
/// `ID3 ` chunk) — extract it and hand it to lofty's ID3v2-capable MPEG
/// reader with properties disabled, so titles, ReplayGain TXXX frames and
/// cover art all flow through the exact same pipeline as every other format.
fn probe_tagged(path: &Path) -> Option<lofty::file::TaggedFile> {
    if dsd::is_dsd_path(path) {
        let info = dsd::parse_file(path).ok()?;
        let blob = dsd::read_id3_blob(path, &info)?;
        Probe::with_file_type(std::io::Cursor::new(blob), lofty::file::FileType::Mpeg)
            .options(lofty::config::ParseOptions::new().read_properties(false))
            .read().ok()
    } else {
        Probe::open(path).ok()?.read().ok()
    }
}

/// Tags only, for a text tag such as lyrics: no audio properties and no cover
/// picture, which the default options read in full. Every reader lofty has for
/// the formats played (FLAC, MPEG, MP4, Ogg, WAV, AIFF) reads its tags the same
/// with both off. DSD is read exactly as `probe_tagged` reads it.
fn probe_tags_only(path: &Path) -> Option<lofty::file::TaggedFile> {
    if dsd::is_dsd_path(path) { return probe_tagged(path); }
    Probe::open(path).ok()?
        .options(lofty::config::ParseOptions::new().read_cover_art(false).read_properties(false))
        .read().ok()
}

/// Tag + property probe that skips decoding/allocating embedded cover art blobs.
fn probe_tagged_no_art(path: &Path, dsd_info: Option<&dsd::DsdInfo>) -> Option<lofty::file::TaggedFile> {
    if dsd::is_dsd_path(path) {
        let info = dsd_info?;
        let blob = dsd::read_id3_blob(path, info)?;
        Probe::with_file_type(std::io::Cursor::new(blob), lofty::file::FileType::Mpeg)
            .options(lofty::config::ParseOptions::new().read_properties(false).read_cover_art(false))
            .read().ok()
    } else {
        Probe::open(path)
            .ok()?
            .options(lofty::config::ParseOptions::new().read_cover_art(false))
            .read()
            .ok()
    }
}

fn read_metadata(path: &PathBuf) -> TrackMeta {
    let fallback_title = path.file_stem()
        .and_then(|s| s.to_str()).unwrap_or("Unknown").to_string();
    let file_size = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);

    let dsd_info = dsd::is_dsd_path(path).then(|| dsd::parse_file(path).ok()).flatten();
    let tagged = probe_tagged_no_art(path, dsd_info.as_ref());
    // Lofty remains the tag editor. The decoder probe supplies audio identity
    // and read-only fallback metadata for containers Lofty does not handle.
    let probed = if dsd_info.is_none() { audio_probe::probe(path) } else { None };
    let codec = if dsd_info.is_some() { "DSD" }
        else { probed.as_ref().map_or(codec_name(path), |p| p.codec) };
    let lossless = if dsd_info.is_some() { Some(true) }
        else { probed.as_ref().and_then(|p| p.lossless) };

    let (title, artist, album, year, genre, track_number) = if let Some(ref t) = tagged {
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
    // Audio from YouTube carries no tags of its own; Moosik's record of it
    // stands in, for a file whose tags gave nothing.
    let (title, artist, album) = if artist == "Unknown Artist" {
        match youtube::store::lookup(&youtube::store::file(&moosik_dir()), path) {
            Some(i) => (i.title, i.artist, i.album),
            None => (title, artist, album),
        }
    } else {
        (title, artist, album)
    };

    let (duration, sample_rate, channels, bit_depth, bitrate) = if let Some(ref i) = dsd_info {
        // Stream properties come from the DSD header, not lofty.
        (
            Some(i.duration()),
            Some(i.sample_rate),
            Some(i.channels as u8),
            Some(1),
            Some(i.sample_rate / 1000 * i.channels), // 1 bit × rate × channels
        )
    } else if let Some(ref t) = tagged {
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

    // ReplayGain tags (Vorbis comment / ID3 TXXX / iTunes atoms — lofty
    // normalises them all to these ItemKeys).
    let (rg_track_gain, rg_album_gain, rg_track_peak, rg_album_peak) = tagged
        .as_ref()
        .and_then(|t| t.primary_tag().or_else(|| t.first_tag()))
        .map(|tag| {
            use lofty::tag::ItemKey;
            (
                tag.get_string(&ItemKey::ReplayGainTrackGain).and_then(parse_rg_gain),
                tag.get_string(&ItemKey::ReplayGainAlbumGain).and_then(parse_rg_gain),
                tag.get_string(&ItemKey::ReplayGainTrackPeak).and_then(parse_rg_peak),
                tag.get_string(&ItemKey::ReplayGainAlbumPeak).and_then(parse_rg_peak),
            )
        })
        .unwrap_or((None, None, None, None));

    TrackMeta { title, artist, album, year, genre, track_number,
                duration, sample_rate, channels, bit_depth, bitrate, file_size, codec, lossless,
                rg_track_gain, rg_album_gain, rg_track_peak, rg_album_peak }
}

/// Fast single-open metadata reader for `library::scan`: skips cover art,
/// `fs::metadata`, and `audio_probe::probe` whenever `lofty` or DSD already
/// supplied tags + duration, while preserving exact `Track::load` field values.
pub(crate) fn read_library_song(
    path: &Path,
) -> (String, String, String, Option<String>, Option<u32>, Option<String>, Option<u32>, Option<u32>, Option<f32>) {
    let fallback_title = path.file_stem()
        .and_then(|s| s.to_str()).unwrap_or("Unknown").to_string();
    let dsd_info = dsd::is_dsd_path(path).then(|| dsd::parse_file(path).ok()).flatten();
    let tagged = probe_tagged_no_art(path, dsd_info.as_ref());
    let probed = if dsd_info.is_none() && tagged.is_none() {
        audio_probe::probe(path)
    } else {
        None
    };

    let (title, artist, album, year, genre, track_number) = if let Some(ref t) = tagged {
        if let Some(tag) = t.primary_tag().or_else(|| t.first_tag()) {
            (
                tag.title().map(|s| s.to_string()).unwrap_or_else(|| fallback_title.clone()),
                tag.artist().map(|s| s.to_string()).unwrap_or_else(|| "Unknown Artist".to_string()),
                tag.album().map(|s| s.to_string()).unwrap_or_else(|| "Unknown Album".to_string()),
                tag.year(),
                tag.genre().map(|s| s.to_string()),
                tag.track(),
            )
        } else {
            (fallback_title, "Unknown Artist".to_string(), "Unknown Album".to_string(), None, None, None)
        }
    } else {
        (
            probed.as_ref().and_then(|p| p.title.clone()).unwrap_or(fallback_title),
            probed.as_ref().and_then(|p| p.artist.clone()).unwrap_or_else(|| "Unknown Artist".into()),
            probed.as_ref().and_then(|p| p.album.clone()).unwrap_or_else(|| "Unknown Album".into()),
            None,
            None,
            None,
        )
    };
    let (title, artist, album) = if artist == "Unknown Artist" {
        match youtube::store::lookup(&youtube::store::file(&moosik_dir()), path) {
            Some(i) => (i.title, i.artist, i.album),
            None => (title, artist, album),
        }
    } else {
        (title, artist, album)
    };
    let duration = if let Some(ref i) = dsd_info {
        Some(i.duration())
    } else if let Some(ref t) = tagged {
        let secs = t.properties().duration().as_secs();
        if secs > 0 { Some(Duration::from_secs(secs)) } else { None }
    } else {
        probed.as_ref().and_then(|p| p.duration)
    };
    let tag = tagged.as_ref().and_then(|t| t.primary_tag().or_else(|| t.first_tag()));
    let (album_artist, disc) = (tag.and_then(tag_album_artist), tag.and_then(|t| t.disk()));
    (title, artist, album, album_artist, year, genre, track_number, disc, duration.map(|d| d.as_secs_f32()))
}

/// The album artist a tag names; the library files albums under it.
fn tag_album_artist(tag: &lofty::tag::Tag) -> Option<String> {
    tag.get_string(&lofty::tag::ItemKey::AlbumArtist).map(str::to_string)
}

// ---------------------------------------------------------------------------
// Audio info helpers
// ---------------------------------------------------------------------------

fn codec_name(path: &Path) -> &'static str {
    audio_formats::container_label(path)
}

fn channel_layout(n: u8) -> &'static str {
    match n { 1 => "Mono", 2 => "Stereo", 4 => "Quad",
              6 => "5.1 Surround", 8 => "7.1 Surround", _ => "Multi-channel" }
}

fn fmt_hz(sr: u32) -> String {
    if sr.is_multiple_of(1000) { format!("{}kHz", sr / 1000) }
    else { format!("{:.1}kHz", sr as f32 / 1000.0) }
}

fn fmt_size(bytes: u64) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.2} GB  ({} bytes)", bytes as f64 / 1_073_741_824.0, bytes)
    } else if bytes >= 1_048_576 {
        format!("{:.1} MB  ({} bytes)", bytes as f64 / 1_048_576.0, bytes)
    } else {
        format!("{:.1} KB  ({} bytes)", bytes as f64 / 1024.0, bytes)
    }
}

// ---------------------------------------------------------------------------
// Playback engine (wraps rodio Sink)
// ---------------------------------------------------------------------------

/// A rodio slow-path seek (FLAC decode-and-discard) running on a background
/// thread, so the UI never blocks while millions of samples are skipped.
/// Why a background seek did not produce a positioned decoder.
///
/// One `None` used to carry all of these. They are not the same thing to a
/// listener and they are not the same thing to the engine: a file that cannot
/// be opened is a broken playlist entry, a container that will not seek is a
/// limitation of the format, and a thread that would not start is this process
/// running out of something. Reporting all three as "this file could not be
/// seeked" was, for two of the three, simply untrue.
#[derive(Clone, Debug, PartialEq)]
enum SeekError {
    /// The file could not be opened.
    Open(String),
    /// The bytes are not something we can decode.
    Decode(String),
    /// The decoder ran out of samples before reaching the target: the seek was
    /// past the end of the audio the file actually contains.
    PastEnd { landed: Duration },
    /// The worker thread could not be started.
    Spawn(String),
    /// The worker ended without sending anything — it panicked.
    WorkerLost,
    /// Rebuilding the decimated-DSD source failed.
    Dsd(String),
    /// There is no output device to install the result on.
    Output(String),
    /// The seek was superseded before it landed.
    ///
    /// Not a failure the listener needs told about: another seek, a track
    /// change or a stop replaced this one, and the worker stopped decoding
    /// samples nobody is waiting for. It exists so the outcome is explicit
    /// rather than a receiver that quietly disconnects and is reported as a
    /// worker that "ended without a result".
    Cancelled,
}

impl SeekError {
    fn describe(&self) -> String {
        match self {
            SeekError::Open(e) => format!("this file could not be opened: {e}"),
            SeekError::Decode(e) => format!("this file could not be decoded: {e}"),
            SeekError::PastEnd { landed } => format!(
                "the file ends at {:.0}:{:02.0}, before that point",
                landed.as_secs() / 60,
                landed.as_secs() % 60
            ),
            SeekError::Spawn(e) => format!("the seek could not be started: {e}"),
            SeekError::WorkerLost => "the seek worker stopped without a result".into(),
            SeekError::Dsd(e) => format!("this DSD file could not be repositioned: {e}"),
            SeekError::Output(e) => format!("the output could not be opened: {e}"),
            SeekError::Cancelled => "the seek was replaced before it landed".into(),
        }
    }

    /// The typed failure to publish when a seek that had already begun
    /// reopening the output cannot finish.
    ///
    /// Every arm keeps the sentence `describe` would have given, so the panel
    /// says the same thing the status line does — and says it instead of
    /// staying on "Verifying output…" for the rest of the session.
    fn to_reason(&self) -> bitperfect::state::FailureReason {
        use bitperfect::state::FailureReason;
        match self {
            SeekError::Output(_) => FailureReason::DeviceUnavailable(self.describe()),
            SeekError::Spawn(_) | SeekError::WorkerLost => {
                FailureReason::SessionThreadStart(self.describe())
            }
            SeekError::Open(_) => FailureReason::SourceOpen(self.describe()),
            SeekError::Decode(_) => FailureReason::Decode(self.describe()),
            SeekError::PastEnd { .. } | SeekError::Dsd(_) | SeekError::Cancelled => {
                FailureReason::Seek(self.describe())
            }
        }
    }

    /// Whether this is something the listener needs to be told.
    ///
    /// A superseded seek is not: it was replaced by something the listener did
    /// themselves, and the thing that replaced it has its own outcome.
    fn is_worth_reporting(&self) -> bool {
        !matches!(self, SeekError::Cancelled)
    }
}

/// The time at the start of frame `frames`, at `rate`.
///
/// One place, because a position derived from a sample count rather than a
/// frame count is how the seek worker came to land between two channels.
fn frame_time(frames: u64, rate: u32) -> Duration {
    Duration::from_secs_f64(frames as f64 / rate.max(1) as f64)
}

struct DownloadClock {
    progress: Arc<youtube::stream::PlaybackProgress>,
    rate: u32,
    base: Duration,
}

impl DownloadClock {
    fn for_source(source: &youtube::stream::Playback, base: Duration) -> Option<Self> {
        Some(Self { progress: source.progress()?, rate: source.sample_rate(), base })
    }

    fn elapsed(&self) -> Duration {
        self.base + frame_time(self.progress.frames(), self.rate)
    }

    fn log_underruns(&self) {
        let frames = self.progress.silent_frames();
        if frames > 0 {
            mlog!("YouTube decode ahead: {frames} silent frames ({:.3}s) waiting for input",
                frame_time(frames, self.rate).as_secs_f64());
        }
    }
}

/// What the seek worker produces: a decoder, where it actually landed, and
/// what the source turned out to be.
///
/// The landed position is the part that was missing. The worker stops
/// discarding samples when the decoder runs out, so a seek past the end of the
/// audio returned a decoder sitting at EOF — and the caller, which had only
/// asked for a target, published the target. The slider moved to a position
/// the file does not contain and the track ended immediately, which read as a
/// track that had failed.
struct SeekLanding {
    decoder: youtube::stream::Playback,
    /// Where the decoder is, which is not always where it was asked to go.
    landed: Duration,
    /// What the file actually is — carried from the thread that opened it, so
    /// nothing downstream has to guess or fabricate it.
    source: bitperfect::format::SourceFormat,
}

struct PendingSeek {
    rx: std::sync::mpsc::Receiver<Result<SeekLanding, SeekError>>,
    was_paused: bool,
    /// The file being sought within, so a landing can be attributed and a
    /// failure can name it.
    path: PathBuf,
    /// Where playback was before the seek began, so a failure can put the
    /// engine back somewhere coherent instead of leaving it at a position
    /// nothing is playing from.
    from: Duration,
    /// The position currently being shown on the strength of the request
    /// alone, if any. `None` when the caller left the display where it was.
    provisional: Option<Duration>,
}

/// rodio adapter over the decimated-DSD stream, for the fallback path when a
/// device can't take the DoP carrier rate. Seeking is instant (DSD is
/// byte-addressable), so `Sink::try_seek` always takes the fast path.
struct DsdRodioSource(dsd::decimate::DsdFilePcmSource);

impl Iterator for DsdRodioSource {
    type Item = f32;
    fn next(&mut self) -> Option<f32> { self.0.next() }
}

impl Source for DsdRodioSource {
    fn current_frame_len(&self) -> Option<usize> { None }
    fn channels(&self) -> u16 { self.0.channels() as u16 }
    fn sample_rate(&self) -> u32 { self.0.out_rate() }
    fn total_duration(&self) -> Option<Duration> { Some(self.0.duration()) }
    fn try_seek(&mut self, pos: Duration) -> Result<(), rodio::source::SeekError> {
        self.0.seek_to_time(pos)
            .map_err(|e| rodio::source::SeekError::Other(Box::new(e)))
    }
}

/// A whole-track value-exactness scan in flight.
///
/// The result carries the identity of the file it was computed for, not just
/// the generation it was started in. The generation alone was not enough: the
/// poller built the cache key from *whatever was playing when the result
/// arrived*, so a track change between start and finish filed one file's
/// verdict under another file's key — and the wrong verdict then survived in
/// the cache for the rest of the session.
struct Q31Scan {
    rx: std::sync::mpsc::Receiver<Q31Outcome>,
    /// The session this scan belongs to.
    generation: u64,
    /// The *audio* generation it was started under.
    ///
    /// The session generation alone was not enough. It is the UI's counter and
    /// it does not move at a gapless hand-off until the UI folds one, so a
    /// verdict computed for the track that was playing when the scan began
    /// could be applied to the track that had since taken its place — a claim
    /// about one file, printed against another. Both clocks have to agree.
    audio_generation: u64,
    /// The file it was started for, identified the same way the cache is.
    key: bitperfect::q31::Q31Key,
}

/// What a scan came back with. Every arm updates visible state: a scan that
/// failed, was cancelled, or whose thread vanished used to leave the panel
/// saying "checking" for the rest of the track.
enum Q31Outcome {
    Verdict(bitperfect::q31::Q31Verdict),
    Failed(String),
}

/// A witness that something the engine held was actually let go.
///
/// A cleanup test on an engine that never opened a device asserts nothing:
/// `bp.is_none()` was already true before the failure it is meant to be about,
/// and every such assertion passes against code that cleans up nothing. The
/// real handles — a rodio `Sink`, a `BpStream`, an ASIO or ALSA session — need
/// a sound card to construct, so a test plants one of these in the slot a
/// half-open would have filled instead. They are dropped by the *same*
/// statements that drop the real handles, so a cleanup step that stops running
/// stops being witnessed.
#[cfg(test)]
#[derive(Debug)]
struct Sentinel(std::sync::Arc<std::sync::atomic::AtomicUsize>);

#[cfg(test)]
impl Drop for Sentinel {
    fn drop(&mut self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

struct Engine {
    // ── rodio path (normal mode) ───────────────────────────────────────────
    /// Opened lazily on first normal-mode playback. Keeping it closed until
    /// needed avoids the launch-time "device is no longer available" error:
    /// the background device scan probes WASAPI *exclusive* formats, which
    /// invalidates any shared-mode stream that happens to be open.
    rodio_out: Option<(OutputStream, OutputStreamHandle)>,
    /// Upsampled output (1.6.3): the rate asked for (None = the Windows
    /// mixer), the rates the device takes in exclusive mode (empty = not
    /// known), and the exclusive stream `rodio_out` renders to when open.
    up_out: Option<upsample::play::OutRate>,
    up_rates: Vec<u32>,
    #[cfg(windows)]
    up_stream: Option<bitperfect::upsampled_out::UpsampledOut>,
    /// Why the last upsampled open fell back to the Windows mixer.
    up_note: Option<String>,
    sink: Option<Sink>,
    // ── bit-perfect path (direct device stream fed by a symphonia thread) ──
    bp: Option<bitperfect::BpStream>,
    /// Cancels the seek worker currently in flight, if any.
    ///
    /// Dropping the receiver stops the *result* arriving; it does not stop the
    /// work. A deep seek into a hi-res FLAC decodes and discards tens of
    /// millions of samples, and a superseded worker went on doing that — a
    /// core, for seconds, for a position nobody was waiting for. This is how
    /// it is told.
    seek_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Witnesses for the four things an open can take, planted by tests.
    ///
    /// Not state: nothing reads them, and in a release build they do not
    /// exist. They are here so that "this was released" is a fact about a
    /// value being dropped rather than about a field that was already empty.
    #[cfg(test)]
    held_sink: Option<Sentinel>,
    #[cfg(test)]
    held_bp: Option<Sentinel>,
    #[cfg(test)]
    held_native: Option<Sentinel>,
    #[cfg(test)]
    held_scan: Option<Sentinel>,
    /// Test seams for route-dependent behaviour with no sound card: the
    /// shared route's sink is an idle `rodio` sink (nothing is opened), and
    /// `on_bp_stream` can be told that a device route (DoP, native) is the
    /// session's owner. Nothing in a release build.
    #[cfg(test)]
    idle_output: bool,
    #[cfg(test)]
    device_route: Option<bool>,
    pub bit_perfect: bool,
    /// What the output path is actually doing: the request, the open route,
    /// and whether that route is carrying the source exactly.
    ///
    /// Three separate facts. `bit_perfect` above is only the first of them,
    /// and until 1.4.3 it was the only one recorded — which is how a DSD track
    /// decimated to processed PCM kept a green diamond.
    pub bp_state: bitperfect::state::OutputSessionState,
    /// The result of a whole-track value-exactness scan, when one is running.
    ///
    /// The scan carries the generation it was started for; a result from a
    /// superseded session is dropped rather than applied to its successor.
    q31_rx: Option<Q31Scan>,
    /// Cancels the running scan. A track change should not leave a worker
    /// grinding through a file nobody is listening to.
    q31_cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Verdicts already reached, keyed on the file's identity.
    ///
    /// Durable: loaded at startup and written back atomically, so a track that
    /// has been proved once is not re-decoded in full on every launch. A
    /// whole-track scan is minutes of decode for a library of hi-res Float32
    /// masters, which is why the label so often never arrived before the track
    /// ended.
    ///
    /// Still advisory. `Q31Guard` re-checks every packet regardless, so a
    /// stale entry can cost a label and can never put an unrepresentable
    /// sample on the wire.
    q31_cache: bitperfect::q31::Q31Cache,
    /// Scans that failed during this run (not persisted to disk), keyed on
    /// the file's identity so seeking or replaying an unreadable/corrupt file
    /// does not repeatedly spawn failing scans.
    q31_failed: std::collections::HashMap<bitperfect::q31::Q31Key, String>,
    /// True while the loaded track is DSD, played via DoP on `bp` — always
    /// bit-perfect regardless of the `bit_perfect` (PCM) toggle, since DoP is
    /// the only path that can carry it at all. Volume/EQ are hard-bypassed.
    pub dsd_mode: bool,
    /// Whether the DoP track now playing ends on a half-full carrier frame.
    ///
    /// A carrier frame holds two DSD bytes per channel, so an odd frame count
    /// leaves the last one padded with DSD silence. Such a boundary is not
    /// gapless — see `bp_queue_next_dop`.
    dsd_odd_tail: Option<bool>,
    /// True while a DSD track plays as *native* DSD — raw bits, no DoP
    /// carrier, the only bit-perfect route to DSD512. ASIO on Windows
    /// (asio-dsd builds), ALSA on Linux (alsa-dsd builds). Volume/EQ are
    /// hard-bypassed, like DoP.
    pub dsd_native: bool,
    /// What the native-DSD feeder is doing, when one is running.
    ///
    /// The feeder is the only producer on that path and it used to report
    /// nothing at all: a read error, a truncated file, a torn frame and a
    /// panic all arrived at the UI either as a clean end of track or as
    /// silence with the claim intact. Faults here are stamped with the
    /// generation they were raised in, so a feeder still unwinding after its
    /// session was replaced cannot fault the track that replaced it.
    #[cfg(any(
        all(windows, feature = "asio-dsd"),
        all(target_os = "linux", feature = "alsa-dsd"),
    ))]
    feed_status: std::sync::Arc<bitperfect::native_dsd::FeedStatus>,
    /// Selected ASIO driver for native DSD; None = DSD goes over DoP.
    /// Persisted in bitperfect.json even on builds without the feature.
    pub asio_driver: Option<String>,
    /// Selected ALSA hw: device for native DSD on Linux; None = DoP.
    /// Persisted like asio_driver.
    pub alsa_dsd_device: Option<String>,
    /// The open native-DSD stream (kept across same-rate tracks, like `bp`).
    #[cfg(all(windows, feature = "asio-dsd"))]
    asio: Option<bitperfect::asio_dsd::AsioDsdStream>,
    #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
    alsa: Option<bitperfect::alsa_dsd::AlsaDsdStream>,
    /// True while a DSD track plays through the *fallback* path: DoP was
    /// unavailable (device can't take the carrier rate), so the bitstream is
    /// decimated to PCM and played through the normal rodio path — volume,
    /// EQ and ReplayGain all apply, exactly like any PCM track.
    pub dsd_fallback: bool,
    /// Why DoP was unavailable, for the status line (set with dsd_fallback).
    pub dsd_fallback_note: Option<String>,
    /// Target PCM rate for the playback fallback decimation. A playback
    /// setting (`SpectrumWindow::dsd_fallback_rate`), separate from the
    /// spectrum's preprocessing rate; the live tap on this route runs at what
    /// it produces, and the spectrum is told so (`spectrum_live_rate`).
    pub dsd_fallback_target: u32,
    /// "DSD64" / "DSD128" / … label for the currently loaded DSD track.
    pub dsd_label: Option<String>,
    /// The last DSD file put on the shared sink through the decimator (started
    /// or gaplessly appended), with what a gapless DSD successor needs to
    /// continue its filters, and whether it itself continued the one before.
    /// Cleared whenever the sink is made or dropped, or a PCM track is queued.
    dsd_tail: Option<(PathBuf, dsd::decimate::Continuity, bool)>,
    /// Selected bit-perfect output device name; None = system default.
    pub bp_device: Option<String>,
    /// The source format most recently established by decoding, and the file
    /// it belongs to.
    ///
    /// Kept so that a track which fails its exact open and is retried through
    /// the shared mixer is still described by what it *is*. The shared path
    /// has only `rodio`'s rate and channel count to go on and used to publish
    /// every fallback as Float32, so a 24-bit FLAC that the DAC refused was
    /// reported to the user as a float source.
    last_prepared: Option<(PathBuf, bitperfect::format::SourceFormat)>,
    /// The track that is playing, and what it is — whatever route carries it.
    ///
    /// `last_prepared` is not this and was being used as though it were. It is
    /// set on the exact route and on a completed seek, and nowhere else, so
    /// after ordinary shared playback or a DSD fallback it holds *a different
    /// file*: whichever one last went through `prepare`. Anything that reached
    /// for "the current track" through it got the previous exact track, or
    /// nothing at all — and `resume` after a failed seek reopened that.
    ///
    /// The `MediaSource` is optional because it genuinely is: a file the
    /// shared mixer will play but `prepare` cannot describe has a path and no
    /// identity, and saying so is better than inventing one.
    current: Option<CurrentTrack>,
    /// Position within the current track corresponding to `bp_played_at_track_start`
    /// frames played — i.e. the seek offset the current track started at (0 after
    /// a gapless roll-over, or the seek target on the first track of a session).
    bp_base: Duration,
    /// Value of `bp.played()` at which the current track began, so per-track
    /// position can be derived from the session-cumulative frame counter across
    /// gapless hand-offs.
    bp_played_at_track_start: Duration,
    // ── shared ─────────────────────────────────────────────────────────────
    // We track position manually because rodio Sink doesn't expose elapsed time
    started_at: Option<Instant>,
    paused_elapsed: Duration,
    current_duration: Option<Duration>,
    volume: f32,
    sample_buf: SampleBuf,
    stereo_buf: StereoBuf,
    pub last_sample_rate: u32,
    eq: Option<EqStateHandle>,
    /// Upsample on the shared route through a certified filter (1.6.3,
    /// Settings → Output), when the device runs faster than the file.
    upsample: Option<(upsample::Keep, upsample::Phase)>,
    /// The last upsampled track's hand-off, for a gapless successor.
    up_link: std::sync::Mutex<Option<std::sync::Arc<upsample::play::Link>>>,
    /// Practice tempo and key (1.6.2): the last stage of the shared route.
    practice: crate::practice::Handle,
    /// Labs prototypes (limiter, mono, balance, loudness comp, meters): after
    /// Practice on the shared route only, never bit-perfect.
    labs: labs::LabsHandle,
    /// A volume rise waiting for Labs loudness comp (see `push_sink_volume`).
    sink_volume_held: bool,
    /// ReplayGain factor (linear) applied on the rodio path only; 1.0 = off.
    /// Never applied on the bit-perfect path (a gain multiply breaks bit-perfect).
    replay_gain: f32,
    shared_gain: Option<Arc<std::sync::atomic::AtomicU32>>,
    shared_next_gain: Option<Arc<std::sync::atomic::AtomicU32>>,
    download_clock: Option<DownloadClock>,
    next_download_clock: Option<DownloadClock>,
    /// In-flight background seek (rodio slow path); None when idle.
    pending_seek: Option<PendingSeek>,
    /// The shared-route track appended behind the one playing, and what it is.
    ///
    /// `None` inside the pair means `prepare` could not say — an unknown
    /// identity, which is left as one rather than filled in with a guess.
    queued_next: Option<QueuedShared>,
    /// The audio generation the UI has folded up to.
    ///
    /// The render thread crosses a gapless boundary at the sample and the UI
    /// finds out a frame later, so between those two moments the stream's
    /// evidence is about a track `bp_state` has not rolled over to yet.
    /// Comparing this against `BpStream::audio_generation` is what stops that
    /// evidence being charged to the track that just finished — a second lock
    /// on the same door as folding boundaries before polling, and the one that
    /// does not depend on a caller keeping two statements in order.
    bp_audio_gen: u64,
    /// The same, for the native ASIO/ALSA session.
    ///
    /// Native routes have no gapless hand-off inside one stream today, so this
    /// only moves when a session starts — but the evidence is read by it, so
    /// that a callback still unwinding from a track that has been replaced
    /// cannot have its dropout charged to the replacement.
    native_audio_gen: u64,
    /// A seek that failed without waiting for a worker, parked for the tick.
    ///
    /// The synchronous paths cannot return a result — their callers are UI
    /// handlers that have already committed to the seek — so the failure goes
    /// here and is collected by the same tick that collects the asynchronous
    /// ones. Typed, so the tick has the same thing to report either way.
    seek_failure: Option<SeekError>,
    /// Set once a bit-perfect stream has grabbed the output device. On Windows,
    /// WASAPI exclusive mode suspends the long-lived rodio (shared-mode)
    /// OutputStream and cpal doesn't recover it when exclusive mode is released
    /// — so the stream is recreated before the next normal-mode sink, else the
    /// rodio path is silent forever after bit-perfect has run once.
    rodio_stream_dirty: bool,
    /// The tap's claim count as last seen, and where the hand-off just read
    /// off the tap put the next track (shared route).
    tap_claims: u64,
    handoff_at: Option<Duration>,
}

impl Engine {
    /// The rate the shared stream was opened at, if it is open.
    fn shared_rate(&self) -> Option<u32> {
        self.rodio_out.as_ref().and_then(|(_, h)| h.sample_rate())
    }

    /// A shared-route source into its sink, through the certified
    /// upsampler when that is on and has a filter ready, to the rate the
    /// stream really runs at. `gapless`: queued behind the track playing,
    /// which then hands its filter state on.
    fn shared_append<S: Source<Item = f32> + Send + 'static>(
        &self, sink: &Sink, src: S, gapless: bool, gain: &Arc<std::sync::atomic::AtomicU32>,
    ) {
        match self.upsample {
            Some((keep, phase)) => {
                let Ok(mut link) = self.up_link.lock() else { return sink.append_with_replay_gain(src, gain.clone()) };
                let prev = if gapless { link.take() } else { None };
                *link = upsample::play::wrap(src, self.shared_rate(), keep, phase, &moosik_dir().join("cache"), prev, |s| sink.append_with_replay_gain(s, gain.clone()));
            }
            None => {
                self.drop_up_link();
                sink.append_with_replay_gain(src, gain.clone())
            }
        }
    }

    fn prepare_shared_gain(&mut self, sink: &Sink) -> Arc<std::sync::atomic::AtomicU32> {
        let gain = Arc::new(std::sync::atomic::AtomicU32::new(self.replay_gain.to_bits()));
        self.shared_gain = Some(gain.clone());
        self.shared_next_gain = None;
        sink.set_volume(self.volume);
        gain
    }

    /// The processing tail of every shared-route source: EQ, Practice, then
    /// Labs. One place, so the play/seek/gapless/DSD sites stay in step.
    /// Labs with everything off hands the samples on bit for bit.
    fn processed<S: Source<Item = f32>>(&self, src: S, eq: &EqStateHandle, path: &Path) -> labs::LabsSource<crate::practice::Practice<EqSource<S>>> {
        labs::LabsSource::new(
            crate::practice::Practice::new(EqSource::new(src, eq.clone()).with_track(path), self.practice.clone()),
            self.labs.clone(),
        )
    }

    /// Tells Labs the Sink volume (user volume × ReplayGain) in dB, for
    /// loudness compensation. Call wherever the Sink volume changes.
    fn feed_labs_volume(&self) {
        self.labs.set_volume_db(20.0 * self.rodio_volume().log10());
    }

    /// A track queued or a sink dropped without the upsampler: the track
    /// after it must not take over the state of one before.
    fn drop_up_link(&self) {
        if let Ok(mut link) = self.up_link.lock() {
            *link = None;
        }
    }

    fn new(sample_buf: SampleBuf, stereo_buf: StereoBuf) -> Option<Self> {
        Some(Engine {
            rodio_out: None,
            up_out: None,
            up_rates: Vec::new(),
            #[cfg(windows)]
            up_stream: None,
            up_note: None,
            sink: None,
            bp: None,
            seek_cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            #[cfg(test)]
            held_sink: None,
            #[cfg(test)]
            held_bp: None,
            #[cfg(test)]
            held_native: None,
            #[cfg(test)]
            held_scan: None,
            #[cfg(test)]
            idle_output: false,
            #[cfg(test)]
            device_route: None,
            bp_state: bitperfect::state::OutputSessionState::default(),
            q31_rx: None,
            q31_cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
            q31_cache: {
                let c = bitperfect::q31::Q31Cache::load(&moosik_dir());
                if c.is_empty() {
                    crate::mlog!("q31     no cached verdicts — each track is proved from scratch");
                } else {
                    crate::mlog!("q31     {} cached verdict(s) recovered", c.len());
                }
                c
            },
            q31_failed: std::collections::HashMap::new(),
            bit_perfect: false,
            dsd_mode: false,
            dsd_native: false,
            #[cfg(any(
                all(windows, feature = "asio-dsd"),
                all(target_os = "linux", feature = "alsa-dsd"),
            ))]
            feed_status: std::sync::Arc::new(bitperfect::native_dsd::FeedStatus::new()),
            asio_driver: None,
            alsa_dsd_device: None,
            #[cfg(all(windows, feature = "asio-dsd"))]
            asio: None,
            #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
            alsa: None,
            dsd_odd_tail: None,
            dsd_fallback: false,
            dsd_fallback_note: None,
            dsd_fallback_target: dsd::decimate::DEFAULT_FALLBACK_RATE,
            dsd_label: None,
            dsd_tail: None,
            bp_device: None,
            last_prepared: None,
            current: None,
            bp_base: Duration::ZERO,
            bp_played_at_track_start: Duration::ZERO,
            started_at: None,
            practice: Default::default(),
            labs: Default::default(),
            sink_volume_held: false,
            paused_elapsed: Duration::ZERO,
            current_duration: None,
            volume: 1.0,
            sample_buf,
            stereo_buf,
            last_sample_rate: 44_100,
            eq: None,
            upsample: None,
            up_link: Default::default(),
            replay_gain: 1.0,
            shared_gain: None,
            shared_next_gain: None,
            download_clock: None,
            next_download_clock: None,
            pending_seek: None,
            queued_next: None,
            bp_audio_gen: 0,
            native_audio_gen: 0,
            seek_failure: None,
            rodio_stream_dirty: false,
            tap_claims: 0,
            handoff_at: None,
        })
    }

    /// The rodio output handle, opening the stream on first use and
    /// recreating it after an exclusive-mode session may have invalidated it
    /// (`rodio_stream_dirty`). Lazy so nothing holds the device at launch
    /// while the capability scan probes exclusive formats.
    /// Open (or reuse) the shared-mode output stream.
    ///
    /// Every exclusive/native handle is released first. `rodio` cannot open a
    /// device this process is still holding exclusively, and the error it
    /// produces then looks like a missing device rather than a self-inflicted
    /// one. 1.4.2 reached this function straight from the DSD-exact path with
    /// the WASAPI-exclusive stream still open and its Exact state still
    /// published.
    /// The shared-route output for a song at `from` Hz (None: keep whatever
    /// is open, as a seek does). With upsampled output on, that is Moosik's
    /// own exclusive stream at the rate `upsample::play::output_rate` picks,
    /// reopened when the song needs another rate; when the device refuses,
    /// the Windows mixer, with the reason kept in `up_note`.
    fn rodio_handle_for(&mut self, from: Option<u32>) -> Result<OutputStreamHandle, String> {
        self.release_exclusive_handles();
        if self.rodio_stream_dirty {
            self.rodio_out = None;
            self.release_upsampled();
            self.rodio_stream_dirty = false;
        }
        self.drop_dead_shared_output();
        let open = self.upsampled_rate();
        let want = match (self.up_out_wanted(), from) {
            (None, _) => None,
            (Some(o), Some(f)) => upsample::play::output_rate(f, o, &self.up_rates),
            (Some(_), None) => open,
        };
        if want != open {
            self.rodio_out = None;
            self.release_upsampled();
            #[cfg(windows)]
            if let Some(rate) = want {
                let (stream, handle, mixer) = OutputStream::detached(2, rate);
                match bitperfect::upsampled_out::open(self.bp_device.as_deref(), rate, mixer) {
                    Ok(up) => {
                        self.up_stream = Some(up);
                        self.rodio_out = Some((stream, handle));
                        self.up_note = None;
                    }
                    Err(e) => {
                        crate::mlog!("upout   {rate} Hz refused, Windows mixer instead: {e}");
                        self.up_note = Some(e);
                    }
                }
            }
        }
        if self.rodio_out.is_none() {
            let (stream, handle) = OutputStream::try_default()
                .map_err(|e| format!("audio output: {e}"))?;
            self.rodio_out = Some((stream, handle));
        }
        Ok(self.rodio_out.as_ref().unwrap().1.clone())
    }

    /// Whether the shared output can carry nothing more: the device stream
    /// reported an error and stopped pulling the mixer (a DAC unplugged,
    /// headphones switched off), or the upsampled render loop exited. A sink
    /// on it never empties and a seek on it is never performed.
    fn shared_output_dead(&self) -> bool {
        let mixer = self.rodio_out.as_ref().is_some_and(|(_, h)| h.is_dead());
        #[cfg(windows)]
        let up = self.up_stream.as_ref().is_some_and(|u| !u.alive());
        #[cfg(not(windows))]
        let up = false;
        mixer || up
    }

    /// Let go of a dead shared output so the next open makes a new one,
    /// rather than handing every later track to a stream nothing plays.
    fn drop_dead_shared_output(&mut self) {
        if self.shared_output_dead() {
            crate::mlog!("output  the shared output stream died; reopening");
            self.rodio_out = None;
            self.release_upsampled();
        }
    }

    /// Upsampled output as asked for, unless bit-perfect is (which owns the device).
    fn up_out_wanted(&self) -> Option<upsample::play::OutRate> {
        self.up_out.filter(|_| !self.bit_perfect)
    }

    /// The rate Moosik's own exclusive stream runs at, while one is open and alive.
    fn upsampled_rate(&self) -> Option<u32> {
        #[cfg(windows)]
        return self.up_stream.as_ref().filter(|u| u.alive()).map(|u| u.rate);
        #[cfg(not(windows))]
        None
    }

    /// Frees the device from the upsampled output (before an exclusive route
    /// of the bit-perfect kind opens it, or a rate change).
    fn release_upsampled(&mut self) {
        #[cfg(windows)]
        if self.up_stream.is_some() {
            self.rodio_out = None;
            self.up_stream = None;
        }
    }

    /// Effective rodio sink volume: user volume × ReplayGain.
    fn rodio_volume(&self) -> f32 { self.volume * self.replay_gain }

    /// True when the active session lives on one of our own device streams
    /// rather than the `rodio` sink.
    ///
    /// This decides which object owns pause, resume, seek, position,
    /// end-of-track, ReplayGain, EQ, the spectrum tap, auto-advance and the
    /// gapless hand-off. Getting it wrong does not mis-label anything — it
    /// sends every one of those operations to the wrong object.
    ///
    /// It is derived from two facts that are both about what is *open*: the
    /// transport the session published, and the handle that transport implies.
    /// Neither is a preference. The predicate it replaces was
    /// `dsd_native || dsd_mode || (bit_perfect && !dsd_fallback)` — three
    /// request flags, so a saved "bit-perfect on" made the engine route
    /// through a `bp` stream that had never opened, or had died, and every
    /// one of those operations went to a stream with nobody behind it.
    ///
    /// Both halves are required. The transport alone would trust a state
    /// nobody had cleared; the handle alone cannot distinguish an open stream
    /// that is carrying this session from one left over from the last.
    /// **Ownership**, not liveness. A backend that has died still owns the
    /// session it was carrying, and is the only object that can say how it
    /// ended.
    ///
    /// This asked whether the stream was still *working*, and every caller
    /// that routes a question to the object holding the session asked it. The
    /// consequence was the worst kind of quiet: the moment a WASAPI backend
    /// died or an ASIO driver requested a reset, this went false, `completion`
    /// stopped asking the object that knew, fell through to the shared-sink
    /// branch, found no sink, and answered `Running`. The track never ended,
    /// the playlist never advanced, `halt_on_failure` never ran, and the
    /// exclusive handle stayed open — for as long as the process lived. The
    /// failure was recorded, correctly, in a place nobody was reading.
    ///
    /// Liveness is a separate question with one job: whether an open stream
    /// may be *reused* for the next track. `backend_dead` and
    /// `reset_requested` are read at those decisions, and only there.
    fn on_bp_stream(&self) -> bool {
        #[cfg(test)]
        if let Some(v) = self.device_route {
            return v;
        }
        session_owner(
            &self.bp_state.transport,
            self.bp.is_some(),
            self.native_handle_open(),
        )
    }

    /// Whether a native handle exists at all, alive or not.
    #[allow(unreachable_code)]
    fn native_handle_open(&self) -> bool {
        #[cfg(all(windows, feature = "asio-dsd"))]
        return self.asio.is_some();
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        return self.alsa.is_some();
        false
    }

    /// True when the active session lives on a native-DSD stream.
    ///
    /// Same rule as `on_bp_stream`, for the branch that has to come first:
    /// pause, resume, position and end-of-track all reach the ASIO/ALSA
    /// handle rather than the ring. `dsd_native` alone is a request flag and
    /// stayed true after the handle had gone.
    fn on_native_stream(&self) -> bool {
        use bitperfect::Transport;
        matches!(
            self.bp_state.transport,
            Transport::AsioNativeDsd { .. }
                | Transport::AsioPcm { .. }
                | Transport::AlsaNativeDsd { .. }
        ) && self.native_handle_open()
    }

    /// Whether a native-DSD stream is open **and its backend has not died**.
    ///
    /// The reuse predicate, and nothing else. Deciding whether to hand the
    /// next track to an already-open driver is the one question where a
    /// requested reset or a dead writer is the right answer; deciding who owns
    /// the session that is ending is not.
    ///
    /// Compiled to `false` without the matching feature, where `dsd_native`
    /// can never be true anyway.
    #[allow(unreachable_code)]
    fn native_handle_live(&self) -> bool {
        #[cfg(all(windows, feature = "asio-dsd"))]
        return self.asio.as_ref().is_some_and(|a| !a.reset_requested());
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        return self.alsa.as_ref().is_some_and(|a| !a.failed());
        false
    }

    // ── Native-DSD session accessors ─────────────────────────────────────────
    // One backend per platform: ASIO (Windows, asio-dsd) or ALSA (Linux,
    // alsa-dsd). Compiled to no-ops without the matching feature; `dsd_native`
    // can then never be true, so the no-op returns are unreachable in practice.

    /// True when a native-DSD output is configured for this platform —
    /// the gate for trying the native transport first.
    #[allow(unreachable_code)]
    fn native_dsd_selected(&self) -> bool {
        #[cfg(windows)]
        return self.asio_driver.is_some();
        #[cfg(target_os = "linux")]
        return self.alsa_dsd_device.is_some();
        false
    }

    /// Pause the native stream if it was playing; true if state changed.
    fn native_pause(&self) -> bool {
        #[cfg(all(windows, feature = "asio-dsd"))]
        if let Some(a) = &self.asio && !a.is_paused() { a.pause(); return true; }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        if let Some(a) = &self.alsa && !a.is_paused() { a.pause(); return true; }
        false
    }

    /// Resume the native stream if it was paused; true if state changed.
    fn native_resume(&self) -> bool {
        #[cfg(all(windows, feature = "asio-dsd"))]
        if let Some(a) = &self.asio && a.is_paused() { a.resume(); return true; }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        if let Some(a) = &self.alsa && a.is_paused() { a.resume(); return true; }
        false
    }

    fn native_is_paused(&self) -> bool {
        #[cfg(all(windows, feature = "asio-dsd"))]
        if let Some(a) = &self.asio { return a.is_paused(); }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        if let Some(a) = &self.alsa { return a.is_paused(); }
        false
    }

    fn native_played(&self) -> Duration {
        #[cfg(all(windows, feature = "asio-dsd"))]
        if let Some(a) = &self.asio { return a.played(); }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        if let Some(a) = &self.alsa { return a.played(); }
        Duration::ZERO
    }

    /// Release the native-DSD output (ASIO drivers and ALSA hw: devices both
    /// hold the hardware exclusively, so this must happen before a
    /// WASAPI/cpal/rodio path can open the same DAC).
    fn native_close(&mut self) {
        #[cfg(all(windows, feature = "asio-dsd"))]
        { self.asio = None; }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        { self.alsa = None; }
        #[cfg(test)]
        { self.held_native = None; }
    }

    /// Release the exact-output stream, and with it the endpoint it holds.
    ///
    /// A function rather than an assignment because there are eight places
    /// that let this go and every one of them has to let go of the same
    /// things. In a test build that includes the witness, which is what makes
    /// "this was released" provable on an engine that never had a device.
    fn release_bp(&mut self) {
        self.bp = None;
        #[cfg(test)]
        { self.held_bp = None; }
    }

    /// Stop and release the shared-mixer sink.
    ///
    /// Stopping matters as much as dropping: a sink that is dropped while
    /// still playing goes on until its queue empties.
    /// Release the shared sink — and with it, the shared analysis route.
    ///
    /// The one authoritative place a shared session ends, because there are
    /// several paths that end one and every one of them comes through here: a
    /// stop, a halt, a failed open, a rebuild, and the slow background seek,
    /// which releases the sink and then spends seconds decoding on a worker
    /// thread before anything replaces it.
    ///
    /// The invalidation cannot be left to the source's own `Drop`. `Sink::stop`
    /// sets an atomic that the mixer notices asynchronously, so the source may
    /// outlive this call by a callback or two; its `Drop` then runs on the audio
    /// thread and takes the buffer lock with `try_lock`, which is allowed to
    /// miss. Doing it here, synchronously and unconditionally, is what makes a
    /// seek report "no live PCM" the moment it starts rather than whenever the
    /// mixer gets round to it.
    fn release_sink(&mut self) -> bool {
        let mut released = false;
        if let Some(sink) = self.sink.take() {
            sink.stop();
            released = true;
        }
        self.drop_up_link();
        self.dsd_tail = None;
        self.shared_gain = None;
        self.shared_next_gain = None;
        if let Some(clock) = self.download_clock.take() {
            clock.log_underruns();
        }
        self.next_download_clock = None;
        #[cfg(test)]
        {
            released |= self.held_sink.take().is_some();
        }
        // Once, and only when a sink actually existed: an exact or native route
        // that happens to pass through here is not the shared route, and its
        // display claim is not this function's to revoke. Written as one call
        // rather than one per branch so a test that reaches it through the
        // witness is exercising the same line production reaches.
        //
        // Returned so the wider teardowns below can advance the route exactly
        // once. They used to release the sink — which advanced it — and then
        // advance it again unconditionally, which is harmless but meant the
        // count was not the thing it claimed to be.
        if released {
            spectrum::invalidate_live_pcm_route(&self.stereo_buf, &self.sample_buf);
        }
        released
    }

    /// Start `path` on this platform's native-DSD backend.
    #[allow(unreachable_code, unused_variables)]
    fn start_native(&mut self, path: &Path, opening: Opening) -> Result<(), String> {
        #[cfg(all(windows, feature = "asio-dsd"))]
        return self.start_asio_native(path, opening);
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        return self.start_alsa_native(path, opening);
        Err("native DSD is not compiled into this build".into())
    }

    /// Which family of route `path` would be started on right now.
    ///
    /// The one place the question is answered, so that `play_file` and
    /// `restart_current_track` cannot disagree about it — and they did.
    ///
    /// It is a question about the *track*. A bit-perfect preference is a
    /// preference about PCM: it says nothing about a DSD file, which runs its
    /// own ladder — native, then DoP, then decimation — whether the toggle is
    /// on or off. And a configured native-DSD driver says nothing about a PCM
    /// file, which does not go near it.
    fn route_for(&self, path: &Path) -> Route {
        if dsd::is_dsd_path(path) {
            // Native, DoP and the decimating fallback are all tried by
            // `play_file`, in that order. Even the fallback has to be reached
            // through it: `play_seeked_async` opens the file with `rodio`,
            // which cannot read a DSD container at all.
            return Route::Device;
        }
        if self.bit_perfect { Route::Device } else { Route::Shared }
    }

    /// Open `path` and be at `target`, in that order and as one step.
    ///
    /// The position is part of opening, not something done to a route that is
    /// already running. It was the latter: `play_file` opened every route at
    /// zero and the caller seeked afterwards, so a restart to thirty seconds —
    /// a bit-perfect toggle, an output-device change, anything that rebuilds
    /// the stream mid-track — emitted the opening of the track first. Audibly,
    /// on every one of them. And if the seek then failed, that opening was all
    /// the listener got, from a device the player was still holding.
    ///
    /// Every route reaches its position before it can sound: the PCM and DoP
    /// paths hand `target` to `prepare`, which seeks the container before a
    /// device is touched; the native path hands it to its own opener; the
    /// decimated fallback is byte-addressable and starts at the offset; and
    /// the shared mixer holds the sink silent until `try_seek` has moved it.
    ///
    /// Returns where the route actually landed, which is not always what was
    /// asked for — a FLAC without a seek table lands on the nearest frame it
    /// can reach — and it is the landing the seek bar and the spectrum follow.
    /// Release everything the outgoing track holds before a manual change:
    /// the shared sink, the upsampler, the q31 scan, and the exclusive and
    /// native streams (kept streams let the old track's last device buffer
    /// play after the click, and ignored a policy changed since they opened).
    fn prepare_for_switch(&mut self) {
        self.cancel_seek_worker();
        self.pending_seek = None;
        let ended_shared_route = self.release_sink();
        self.release_upsampled();
        self.retire_q31_scan();

        self.release_bp();
        self.native_close();
        if !ended_shared_route {
            spectrum::invalidate_live_pcm_route(&self.stereo_buf, &self.sample_buf);
        }
        self.dsd_mode = false;
        self.dsd_native = false;
        self.dsd_fallback = false;
        self.dsd_fallback_note = None;
        self.bp_base = Duration::ZERO;
        self.started_at = None;
        self.paused_elapsed = Duration::ZERO;
        self.current_duration = None;
    }

    fn play_file_at(
        &mut self,
        path: &PathBuf,
        duration: Option<Duration>,
        opening: Opening,
    ) -> Result<Duration, bitperfect::OpenError> {
        self.prepare_for_switch();
        if dsd::is_dsd_path(path) {
            // Best transport first: native DSD (ASIO on Windows, ALSA on
            // Linux, with an output selected — the only route to DSD512),
            // then bit-perfect DoP, then decimated PCM through the normal
            // path so the track is never simply unplayable.
            let native_err = if self.native_dsd_selected() {
                match self.start_native(path, opening) {
                    Ok(()) => {
                        self.dsd_native = true;
                        // Native DSD attaches no tap of any kind: the bits go
                        // to the driver as DSD and never become PCM anywhere in
                        // this process. Published rather than inferred, so the
                        // spectrum says "no live PCM" instead of drawing
                        // whatever the previous track happened to leave behind.
                        spectrum::invalidate_live_pcm_route(
                            &self.stereo_buf,
                            &self.sample_buf,
                        );
                        None
                    }
                    Err(e) => {
                        let e = e.to_string();
                        // Always audible in the console — a silent fall-through
                        // to DoP looks like "native just doesn't work".
                        crate::mlog!("[native-dsd] native DSD failed, trying DoP: {e}");
                        Some(e)
                    }
                }
            } else {
                None
            };
            if !self.dsd_native {
                match self.start_dop(path, opening) {
                    Ok(()) => self.dsd_mode = true,
                    // Decimation is a processed route, and it happens only
                    // when the *endpoint refused the carrier format* and the
                    // policy permits processing. An unreadable file, a refused
                    // seek, a self-contradictory `MOOSIK_BP_FORMAT` or a COM
                    // failure all stop here with their own reason: decimating
                    // in answer to any of them obeys a request nobody made and
                    // hides the real problem behind a working-looking
                    // fallback.
                    Err(e) if !e.is_device_limitation() => return Err(e),
                    // Strict was asked never to transform. A DSD file the
                    // device cannot carry is exactly the case it exists for.
                    Err(e) if !self.bp_state.policy.allows_processed() => {
                        return Err(bitperfect::OpenError::config(format!(
                            "{}; decimating to PCM would process the audio, which this \
                             output policy does not permit",
                            e.message()
                        )));
                    }
                    Err(dop_err) => {
                        // Ensure no exclusive stream remains open before falling
                        // back to the shared decimated-PCM mixer.
                        self.release_bp();
                        self.native_close();
                        let reason = match native_err {
                            Some(n) => format!("{n}; DoP: {}", dop_err.message()),
                            None => dop_err.message().to_string(),
                        };
                        self.start_dsd_fallback(path, opening).map_err(|e| {
                            bitperfect::OpenError::source(format!(
                                "{reason}; PCM fallback also failed: {e}"
                            ))
                        })?;
                        self.dsd_fallback = true;
                        // Decimated to PCM and played through the ordinary
                        // path: volume, EQ and ReplayGain all apply. 1.4.2 kept
                        // a green diamond here purely because the global
                        // preference was still on.
                        // The source stays the DSD file. Describing it as the
                        // decimated PCM carrier is what made a DSD64 track
                        // report itself as ordinary PCM.
                        let media = dsd::parse_file(path).ok().map(|i| {
                            bitperfect::state::MediaSource::dsd(
                                bitperfect::format::SourceFormat {
                                    kind: bitperfect::format::PcmKind::Integer { valid_bits: 1 },
                                    sample_rate: i.sample_rate,
                                    channels: i.channels as u16,
                                    layout: bitperfect::format::ChannelLayout::UNSPECIFIED,
                                },
                                i.rate_label(),
                            )
                        });
                        self.bp_note_processed(
                            media,
                            bitperfect::state::TransformDescription::DsdDecimated {
                                pcm_rate: self.last_sample_rate,
                            },
                            reason.clone());
                        self.dsd_fallback_note = Some(reason);
                    }
                }
            }
        } else if self.bit_perfect {
            self.start_bp(path, opening)?;
        } else {
            let landed = self
                .play_file_shared_at(path, duration, opening)
                .map_err(|e| shared_open_error(&e))?;
            return Ok(landed);
        }
        // Where the route actually is. `start_bp` takes the container's own
        // answer, which can be seconds from the request on a file with no seek
        // table; the DSD routes are byte-addressable and land exactly.
        let landed = self.bp_base;
        // A route opened paused has no clock running: `pause()` only takes
        // `started_at` from an unpaused route, so starting it here left the
        // seek bar moving under a paused transport.
        self.started_at = if opening.paused { None } else { Some(Instant::now()) };
        self.paused_elapsed = landed;
        self.current_duration = duration;
        Ok(landed)
    }

    /// The ordinary shared-mode `rodio` route, opened at `start`.
    ///
    /// Reached both when bit-perfect is off and when an exact route refused
    /// this particular track. It never changes `bit_perfect`: the preference
    /// belongs to the user, and a track that cannot take the exact route says
    /// nothing about the next one.
    ///
    /// A `rodio` sink plays the moment a source is appended to it, so the
    /// only way to open at a position without emitting the beginning of the
    /// track is to hold the sink paused across the append and the seek and
    /// release it afterwards. Appending and then seeking is what the restart
    /// used to do, and what the listener heard was the first fraction of a
    /// second of the track every time they changed output device mid-song.
    fn play_file_shared_at(
        &mut self,
        path: &PathBuf,
        duration: Option<Duration>,
        opening: Opening,
    ) -> Result<Duration, String> {
        let start = opening.at;
        let decoder = youtube::stream::Playback::open(path, start)?;
        let clock = DownloadClock::for_source(&decoder, start);
        // The test seam's idle sink under test; the device otherwise.
        #[cfg(test)]
        let idle = self.idle_output.then(|| Sink::new_idle().0);
        #[cfg(not(test))]
        let idle: Option<Sink> = None;
        let sink = match idle {
            Some(s) => s,
            None => {
                let handle = self.rodio_handle_for(Some(decoder.sample_rate()))?;
                Sink::try_new(&handle)
                    .map_err(|e| format!("Sink failed: {e}"))?
            }
        };
        // Silent until it is where it is meant to be, and — if the listener
        // was paused — silent afterwards too. A `rodio` sink plays the moment
        // a source is appended, so this is the only place the decision can be
        // made: after the append it is already too late by a buffer.
        if opening.paused || start > Duration::ZERO {
            sink.pause();
        }
        let gain = self.prepare_shared_gain(&sink);
        self.last_sample_rate = decoder.sample_rate();
        let sink_channels = decoder.channels();
        let tapped = SpectrumSource::new(decoder, self.sample_buf.clone(), self.stereo_buf.clone());
        if let Some(ref eq) = self.eq {
            self.shared_append(&sink, self.processed(tapped.convert_samples::<f32>(), eq, path.as_ref()), false, &gain);
        } else if self.upsample.is_some() {
            self.shared_append(&sink, tapped.convert_samples::<f32>(), false, &gain);
        } else {
            self.drop_up_link();
            sink.append_with_replay_gain(tapped, gain.clone());
        }
        // And now, with the source in place and nothing audible yet, move it.
        let landed = if clock.is_some() {
            if !opening.paused {
                sink.play();
            }
            start
        } else if start > Duration::ZERO {
            match sink.try_seek(start) {
                Ok(()) => {
                    // Released only if it was never asked to stay paused.
                    if !opening.paused {
                        sink.play();
                    }
                    start
                }
                Err(e) => {
                    // Nothing was heard and nothing is kept. The caller's
                    // transaction releases the rest.
                    sink.stop();
                    return Err(format!("this file will not seek: {e}"));
                }
            }
        } else {
            Duration::ZERO
        };
        self.download_clock = clock;
        self.sink = Some(sink);
        // Ordinary shared playback: EQ, ReplayGain and the volume slider
        // are all in the path, and the badge says so. With the preference
        // still on, 1.4.2 rendered this green.
        // What the file is, where that can be established — never what
        // `rodio` happens to hand the mixer.
        //
        // The fallback arm did exactly what the comment above it said not to:
        // any track the exact route had not already prepared was published as
        // `Float32` at the sink's channel count, because that is what the
        // mixer converts everything to. A 24-bit FLAC the DAC had refused was
        // then described to the listener as a float source — a specific claim
        // about the recording, derived from the playback path, and wrong.
        //
        // `prepare` is asked instead, and if it will not read the container
        // the answer is that nothing is known. Unknown is a real answer and
        // the panel has a word for it; an invented format does not.
        let media = self.shared_source_for(path);
        let _ = sink_channels; // the mixer's shape, not the file's
        // Recorded before it is published, on the one route that had no record
        // of what it was playing at all.
        self.note_current(path, media.clone(), landed);
        self.bp_note_processed(
            media,
            bitperfect::state::TransformDescription::Identity,
            if self.bit_perfect {
                "playing through the shared mixer for this track"
            } else {
                "bit-perfect output is off"
            });
        // The sink was held paused above; so is the clock.
        self.started_at = if opening.paused { None } else { Some(Instant::now()) };
        self.paused_elapsed = landed;
        self.current_duration = duration;
        Ok(landed)
    }

/// Open the best route this source and this policy allow.
///
/// The ladder, in order, and it stops at the first rung that holds:
///
/// 1. the source's own representation, exactly;
/// 2. for a Float32 source whose samples all land on the Q1.31 lattice, a
///    value-exact integer conversion;
/// 3. for a Float32 source the user has permitted processing on, a
///    deterministic rounded conversion.
///
/// Only a *device* rejection advances the ladder. A configuration error, an
/// unreadable file or a self-contradictory request stops here with its own
/// reason — trying a lossier route in answer to a typo obeys a request
/// nobody made.
///
/// Rung 2 is never entered on a claim: the stream opens as processed and is
/// upgraded only when a complete track scan says every sample was exactly
/// representable. Value-exactness proved from a priming packet would be the
/// same class of error this release exists to remove.
fn open_pcm_route(
    &mut self,
    source: bitperfect::format::SourceFormat,
) -> Result<bitperfect::BpStream, bitperfect::OpenError> {
    let policy = self.bp_state.policy;
    let device = self.bp_device.clone();
    // Moosik's own upsampled output holds the device exclusively too.
    self.release_upsampled();
    let (sample_buf, stereo_buf) = (self.sample_buf.clone(), self.stereo_buf.clone());
    // The ladder rule lives in `walk_ladder`, which knows nothing about
    // devices — so the routing that decides what an integer-only DAC is
    // offered for a Float32 file can be exercised without one.
    let stream = bitperfect::walk_ladder_with_last(source.kind, policy, |plan, is_last| {
        let r = bitperfect::BpStream::open_with_probe_hint(
            device.as_deref(),
            source,
            plan,
            false,
            sample_buf.clone(),
            stereo_buf.clone(),
            is_last,
        );
        if let Err(ref e) = r
            && e.is_device_limitation()
        {
            crate::mlog!(
                "bp      {plan:?} refused by the device: {e}; trying the next                               route this policy allows"
            );
        }
        r
    })?;
    stream.set_policy(policy);
    Ok(stream)
}
    /// Decode `path` from `start` and play it on the bit-perfect stream,
    /// (re)opening the cpal stream if the device or stream format changed.
    fn start_bp(&mut self, path: &Path, opening: Opening) -> Result<(), bitperfect::OpenError> {
        let start = opening.at;
        self.native_close(); // a native-DSD output may hold the device exclusively
        // Timed because this decodes: `prepare` opens the file and seeks it,
        // and a FLAC without a seek table is scanned from the beginning. On the
        // UI thread that is a stall the length of the scan.
        let t_prep = std::time::Instant::now();
        // Typed all the way up. Flattening this to a string is what let an
        // unreadable file and a refused seek arrive at the caller looking
        // exactly like a DAC that could not take the format.
        let prep = bitperfect::prepare(path, start).map_err(bitperfect::OpenError::from)?;
        // Recorded before the device is touched, so a route that the endpoint
        // then refuses still leaves the engine knowing what the file actually
        // is.
        self.last_prepared = Some((path.to_path_buf(), prep.source));
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;
        if prep_ms > 100.0 {
            mlog!("bp      SLOW prepare: {prep_ms:.0} ms to seek to {:.2}s", start.as_secs_f64());
        }
        mlog!(
            "bp      source {} (declared {:?} bits) — {}",
            prep.source.describe(), prep.bits_per_sample,
            path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        );
        self.last_sample_rate = prep.sample_rate;

        // The whole negotiated format has to still prove the claim for this
        // source, not merely share a rate and a channel count with it. A
        // 16-bit stream carried a following 24-bit track and truncated it,
        // silently, with the diamond lit; a DoP stream could never carry PCM
        // at all. `StreamKey::can_carry` is the single predicate for both, and
        // the gapless queue below asks the same question.
        // The endpoint the *next* open would attach to, resolved independently
        // of whatever is currently running. Deriving it from the open stream
        // made a changed Windows default endpoint invisible: the key was built
        // from the stream and then compared back to it, so the comparison
        // could only ever succeed.
        // Only resolve the Windows default endpoint when we actually hold an
        // open stream that might be reused (avoids a 1.3–4.0 ms COM query on
        // every cold open, since `open_pcm_route` resolves the device itself).
        let reuse = match &self.bp {
            Some(s)
                if !s.dop
                    && !s.backend_dead()
                    && self.bp_state.backend_alive
                    && s.requested_device == self.bp_device =>
            {
                bitperfect::resolve_endpoint(self.bp_device.as_deref())
                    .is_some_and(|t| s.can_carry(&s.key_for(&t, &prep.source)))
            }
            _ => false,
        };
        if !reuse {
            // The claim goes before the stream does: for the whole negotiation
            // window the honest answer is "verifying", not the answer from the
            // track that just ended.
            self.bp_state.begin_open();
            self.release_bp(); // release the old stream/device first
            self.bp = Some(self.open_pcm_route(prep.source)?);
        }
        let source = bitperfect::state::MediaSource::pcm(prep.source);
        // The position the container actually reached, not the one that was
        // asked for. Moving the time base and the spectrum to the requested
        // position while the decoder sat somewhere else made the display and
        // the audio disagree with nothing anywhere reporting it.
        let landed = if start > Duration::ZERO { prep.seeked_to } else { Duration::ZERO };
        let needs_proof = self.bp.as_ref().map(|s| s.plan) == Some(bitperfect::PayloadPlan::Q31);
        let bp = self.bp.as_ref().unwrap();
        // The pause flag is taken before `start`, not after it. `start` opens
        // the generation the render thread begins pulling from, so a route
        // paused a statement later has already put a buffer on the wire.
        bring_up(
            &mut StreamBringUp {
                route: bp,
                start: Some(|| bp.start(prep).map_err(bitperfect::OpenError::from)),
            },
            opening.paused,
        )?;
        // `start` opens a generation, on a fresh stream and on a reused one
        // alike; the UI is folded up to it from here.
        self.bp_audio_gen = bp.audio_generation();
        // And only now is this what is playing.
        //
        // It was recorded before `start`, so a route that failed to start left
        // the engine naming a track it had never played — which is the record
        // `resume` reopens after a failed seek, and the one every surface asks
        // "what is this?" of.
        self.note_current(path, Some(source.clone()), landed);
        self.bp_note_opened(source);
        // Playing already, as processed. The scan decides whether it earns the
        // stronger label; it never gates the audio.
        if needs_proof {
            self.begin_q31_scan(path);
        }
        self.bp_base = landed;
        self.bp_played_at_track_start = Duration::ZERO; // fresh session: frames_played reset to 0
        // The shared stream is *preempted*, not released.
        //
        // WASAPI exclusive mode takes the endpoint from whatever had it, and
        // that is the intended behaviour of this route: the listener asked for
        // the DAC's own words, and shared mixing is what they asked to be rid
        // of. This flag records that our own `rodio` stream may have been
        // killed as a result and must be rebuilt before it is used again — it
        // is not a claim that anything here released it. `rodio_handle`
        // rebuilds it on the next shared track.
        self.rodio_stream_dirty = true;
        Ok(())
    }

    /// Everything about a DSD file that must be settled before a device is
    /// touched.
    ///
    /// A container that declares more audio than the file holds runs off its
    /// own end mid-track. The feeder catches it — but by then an ASIO engine
    /// is running, the DAC is locked to a DSD stream, and the failure arrives
    /// as a fault on a route that was already claiming to be exact. Refusing
    /// here means the fallback happens with the device untouched.
    ///
    /// A function rather than an inline check because "no device was opened"
    /// is the property worth testing, and it cannot be tested against a
    /// hardware call.
    fn native_preflight(info: &dsd::DsdInfo) -> Result<(), String> {
        if info.is_truncated() {
            return Err(format!(
                "DSD: this file is truncated — it declares {} bytes of audio and contains {}",
                info.declared_data_len, info.data_len
            ));
        }
        Ok(())
    }

    /// Run the pre-open gate, and open only if it passes.
    ///
    /// Both native routes go through this, so the ordering is a property of
    /// one function rather than a habit repeated at two call sites — and a
    /// test can pass an opener that counts.
    fn open_native_checked<T>(
        info: &dsd::DsdInfo,
        open: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        Self::native_preflight(info)?;
        open()
    }

    /// Decode `path` (a `.dsf`/`.dff` file) and play it as DoP on the
    /// bit-perfect stream, (re)opening it at the DoP carrier rate if the
    /// device, rate, or channel count changed. `start` seeks within the
    /// track (each DoP PCM frame is 16 DSD samples, so the seek target is
    /// converted to a PCM-frame offset and applied before the device format or
    /// any engine state is touched — a failed seek changes nothing).
    fn start_dop(&mut self, path: &Path, opening: Opening) -> Result<(), bitperfect::OpenError> {
        let start = opening.at;
        // The source is prepared in full — opened, parsed, and seeked — before
        // anything with side effects is touched. Doing the seek after the
        // device was (re)opened meant a failure could leave an idle exclusive
        // stream holding the DAC and `dsd_label`/`last_sample_rate` describing
        // an attempt that never started.
        //
        // A file that will not open, parse or seek is not a device problem: the
        // decimated-PCM route reads the same bytes and fails the same way.
        // Scope here is synchronous only — open, parse, reader construction and
        // the seek. Decode failures arrive later, on the decode thread.
        let mut stream = dsd::dop::open_dop_stream(path)
            .map_err(|e| bitperfect::OpenError::source(format!("DSD: {e}")))?;
        // A container that declares more audio than the file holds will run
        // off its own end mid-track. That is a source problem, and it is
        // refused *before* a device is opened rather than discovered halfway
        // through — at which point it is a fault on a route that was already
        // claiming to be exact.
        if stream.info().is_truncated() {
            let i = stream.info();
            return Err(bitperfect::OpenError::source(format!(
                "DSD: this file is truncated — it declares {} bytes of audio and contains {}",
                i.declared_data_len, i.data_len
            )));
        }
        let carrier = stream.carrier_rate();
        let channels = stream.info().channels as u16;
        let dsd_rate = stream.info().sample_rate;
        let dsd_layout = stream.info().layout;
        let dsd_truncated = stream.info().is_truncated();
        let label = stream.info().rate_label();
        if start > Duration::ZERO {
            let pcm_frame = (start.as_secs_f64() * carrier as f64) as u64;
            stream.seek_to_pcm_frame(pcm_frame)
                .map_err(|e| bitperfect::OpenError::seek(format!("DSD seek: {e}")))?;
        }

        // Only now does anything change.
        // What is playing is recorded *after* the route is open, and with the
        // source parsed from the file. Recording it here published two
        // untruths at once: a current track with an unknown source on a route
        // that had succeeded, and — worse — a current track at all on a route
        // that was about to fail, so `resume` after a failed seek reopened a
        // file this session never managed to play.
        self.native_close(); // a native-DSD output may hold the device exclusively
        self.dsd_odd_tail = Some(stream.info().total_frames() % 2 == 1);
        self.dsd_label = Some(label);
        self.last_sample_rate = carrier;

        // The *carrier* the device negotiates against: a DoP frame is a 24-bit
        // integer word whatever the DSD rate. This is deliberately not the
        // source — the file is 1-bit DSD, and describing it to the panel as a
        // 24-bit integer source is how 1.4.2 reported a DSD64 file as PCM.
        // The layout, though, is the *source's*. A speaker mask says which
        // speaker each channel reaches, and that is a property of the
        // recording, not of the word width it travels in — so the DSD file's
        // parsed mask is what the device must be negotiated for and validated
        // against. Sending `UNSPECIFIED` meant a multichannel DSD was
        // negotiated against whatever default the channel count implies, and
        // the default for three channels is FL/FR/FC: a FL/FR/LFE recording
        // put its LFE content in the centre speaker, validated, with the
        // claim intact.
        //
        // `dsd_layout` is `None` when the container did not say or said
        // something self-contradictory, and `UNSPECIFIED` is then the honest
        // request — above stereo, `source_blocks_exact_claim` already
        // withholds the claim for an unknown layout.
        let dop_carrier_format = bitperfect::format::SourceFormat {
            kind: bitperfect::format::PcmKind::Integer { valid_bits: 24 },
            sample_rate: carrier,
            channels,
            layout: bitperfect::format::ChannelLayout(dsd_layout.unwrap_or(0)),
        };
        // The real source, kept separate and shown to the user.
        let media = bitperfect::state::MediaSource::dsd(
            bitperfect::format::SourceFormat {
                kind: bitperfect::format::PcmKind::Integer { valid_bits: 1 },
                sample_rate: dsd_rate,
                channels,
                layout: bitperfect::format::ChannelLayout(dsd_layout.unwrap_or(0)),
            },
            self.dsd_label.clone().unwrap_or_else(|| "DSD".into()),
        );
        let media = if dsd_truncated { media.truncated() } else { media };

        let reuse = match &self.bp {
            Some(s)
                if s.dop
                    && !s.backend_dead()
                    && self.bp_state.backend_alive
                    && s.requested_device == self.bp_device =>
            {
                bitperfect::resolve_endpoint(self.bp_device.as_deref())
                    .is_some_and(|t| s.can_carry(&s.key_for(&t, &dop_carrier_format)))
            }
            _ => false,
        };
        if !reuse {
            self.bp_state.begin_open();
            self.release_bp(); // release the old stream/device first
            self.release_upsampled();
            self.bp = Some(bitperfect::BpStream::open(
                self.bp_device.as_deref(),
                dop_carrier_format,
                bitperfect::PayloadPlan::Identity,
                true, // dop
                self.sample_buf.clone(),
                self.stereo_buf.clone(),
            )?);
        }
        let bp = self.bp.as_ref().unwrap();
        // The pause flag is taken before `start_dop`, not after it. This route
        // ignored the intent entirely and resumed unconditionally: a paused
        // restart onto a DoP DAC opened the generation playing, and the pause
        // that `apply_restart` applied afterwards arrived a statement later —
        // milliseconds of the DAC's own sound after a silent gap.
        bring_up(
            &mut StreamBringUp {
                route: bp,
                start: Some(|| bp.start_dop(stream).map_err(bitperfect::OpenError::from)),
            },
            opening.paused,
        )?;
        // `start_dop` opens a generation; the UI is folded up to it.
        self.bp_audio_gen = bp.audio_generation();
        // Open, playing, and the source is the DSD file rather than the 24-bit
        // carrier it rides on.
        self.note_current(path, Some(media.clone()), start);
        self.bp_note_opened(media);
        self.bp_base = start;
        self.bp_played_at_track_start = Duration::ZERO;
        // The shared stream is *preempted*, not released.
        //
        // WASAPI exclusive mode takes the endpoint from whatever had it, and
        // that is the intended behaviour of this route: the listener asked for
        // the DAC's own words, and shared mixing is what they asked to be rid
        // of. This flag records that our own `rodio` stream may have been
        // killed as a result and must be rebuilt before it is used again — it
        // is not a claim that anything here released it. `rodio_handle`
        // rebuilds it on the next shared track.
        self.rodio_stream_dirty = true;
        Ok(())
    }

    /// Queue `path` for gapless continuation on the open bit-perfect stream.
    /// Returns false (no gapless) if there is no stream, the file can't be
    /// prepared, or its rate/channels differ from the stream (a format change
    /// forces a device re-open, so the track boundary can't be gapless).
    /// Play a DSD file as raw native DSD through the selected ASIO driver —
    /// no DoP carrier, so DSD512 works wherever the driver does. Reuses the
    /// open ASIO stream across same-rate tracks; a rate/driver change
    /// re-negotiates from scratch.
    #[cfg(all(windows, feature = "asio-dsd"))]
    fn start_asio_native(&mut self, path: &Path, opening: Opening) -> Result<(), String> {
        let start = opening.at;
        use bitperfect::asio_dsd::AsioDsdStream;
        use bitperfect::native_dsd::feed_loop;
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let driver = self.asio_driver.clone().ok_or("no ASIO driver selected")?;
        // Release any WASAPI-exclusive stream first — it holds the DAC, and
        // the DAC's own ASIO driver can't open hardware someone else owns.
        // (The mirror of asio_close() in start_bp/start_dop.)
        self.release_bp();
        self.release_upsampled();
        self.rodio_stream_dirty = true; // the ASIO driver may invalidate shared streams too
        let info = dsd::parse_file(path).map_err(|e| format!("DSD: {e}"))?;
        // Before the driver is touched. A container that declares more audio
        // than the file holds runs off its own end mid-track; the feeder
        // catches it, but by then an ASIO engine is open, the DAC is locked to
        // a DSD stream, and the failure arrives as a fault on a route that was
        // already claiming to be exact.
        Self::native_preflight(&info)?;
        let channels = info.channels as u16;
        self.dsd_label = Some(info.rate_label());

        // Liveness belongs here and only here: this is the one decision a
        // requested reset is an answer to.
        let live = self.native_handle_live();
        let reuse = live
            && self.asio.as_ref().is_some_and(|a| {
                a.dsd_rate == info.sample_rate
                    && a.channels == channels
                    && a.driver_name == driver
            });
        if !reuse {
            self.asio = None; // release the driver before re-opening
            // The gate and the open, in that order, as one call — see
            // `open_native_checked`.
            self.asio = Some(Self::open_native_checked(&info, || {
                AsioDsdStream::open(&driver, info.sample_rate, channels)
                    .map_err(|e| format!("native DSD: {e}"))
            })?);
        }
        // Everything from here to `start_session` can fail with the device
        // already open and exclusive.
        //
        // `?` on any of it used to return with the handle still held, while
        // the caller fell back to DoP or to the shared mixer — both of which
        // then could not open the device that this process was itself
        // holding. The failure was reported as the device being busy, which
        // was true, and unhelpful.
        macro_rules! release_on_err {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => {
                        self.asio = None;
                        return Err(e);
                    }
                }
            };
        }

        let mut reader = release_on_err!(dsd::open_reader(path));
        if start > Duration::ZERO {
            let frame = (start.as_secs_f64() * info.sample_rate as f64 / 8.0) as u64;
            release_on_err!(
                reader
                    .seek_to_frame(frame)
                    .map_err(|e| format!("DSD seek: {e}"))
            );
        }
        let stream = self.asio.as_ref().unwrap();

        // ~1 s of interleaved DSD byte-frames, whole frames only.
        let ring_frames = (info.sample_rate as usize / 8).max(32_768);
        let (prod, cons) =
            bitperfect::frame_ring::channel_ring::<u8>(channels as usize, ring_frames);
        let done = Arc::new(AtomicBool::new(false));
        let decode_eof = Arc::new(AtomicBool::new(false));
        let session_stop = Arc::new(AtomicBool::new(false));
        {
            let done = Arc::clone(&done);
            let decode_eof = Arc::clone(&decode_eof);
            let stop = Arc::clone(&session_stop);
            let lsb = stream.lsb_first;
            let (paused, pause_wake) = stream.pause_gate();
            let status = std::sync::Arc::clone(&self.feed_status);
            let generation = status.begin_generation();
            // The session is installed only once its feeder exists; a thread
            // that could not start used to leave the session priming forever.
            let spawned = std::thread::Builder::new()
                .name("asio-dsd-decode".into())
                .spawn(move || {
                    // The outcome is not discarded. A feeder that stops for
                    // any reason other than reaching the end of the track
                    // faults its own generation on the way out, including on
                    // unwind, and never sets `decode_eof` — so the drain
                    // reports a failure and the playlist does not advance
                    // into the same file again.
                    if let Err(e) = feed_loop(
                        reader, lsb, prod, done, decode_eof, stop, status, generation, paused, pause_wake,
                    ) {
                        crate::mlog!("[native-dsd] feed ended early: {e:?}");
                    }
                })
                .map_err(|e| format!("DSD feed thread could not start: {e}"));
            // The device is open and exclusive by this point; a feeder that
            // could not start must not leave it that way.
            if let Err(e) = spawned {
                self.asio = None;
                return Err(e);
            }
        }
        let stream = self.asio.as_ref().unwrap();
        // Before `start_session`, for the reason the DoP route has: the
        // session is what the callback pulls from, and this route resumed
        // unconditionally. `start_session` cannot fail, so the mapping below
        // is a type conversion and not a path.
        bring_up(
            &mut StreamBringUp {
                route: stream,
                start: Some(|| {
                    stream.start_session(cons, done, decode_eof, session_stop);
                    Ok(())
                }),
            },
            opening.paused,
        )
        .map_err(|e| e.to_string())?;
        // The session opened a generation; the UI reads evidence by it.
        let started_at = stream.audio_generation();
        self.native_audio_gen = started_at;

        self.last_sample_rate = info.sample_rate / 8; // byte rate; display uses dsd_label
        self.bp_base = start;
        self.bp_played_at_track_start = Duration::ZERO;
        // Payload-exactness on this route rests on the driver actually being
        // in DSD mode. `kAsioSetIoFormat` succeeding says the call succeeded,
        // not that the mode stuck — a driver that implements the getter can be
        // asked, and one that does not cannot. Playback is the same either
        // way; the claim is not. An unverifiable readback is amber
        // Unverified, never a green diamond, and a *mismatched* readback never
        // gets this far because `host_setup` refuses to open at all.
        //
        // The rate is the second half of the same question, and it was not
        // being asked. The driver is offered the rate in the form the DSD
        // specification defines and, if that is refused, in two divided forms
        // that some drivers want and that no specification describes. A driver
        // that accepts `rate/8` has accepted a number; what it understood by
        // it is written down nowhere. Playback on that route is the same, and
        // the claim is not.
        let (verified_mode, spec_rate) = self
            .asio
            .as_ref()
            .map(|a| (a.io_format_verified, a.rate_spec_form))
            .unwrap_or((false, false));
        let unverified = match (verified_mode, spec_rate) {
            (true, true) => None,
            (false, true) => Some(
                "this ASIO driver does not implement kAsioGetIoFormat, so the DSD output \
                 mode was set but could not be read back and confirmed"
                    .to_string(),
            ),
            (true, false) => Some(
                "this ASIO driver would not take the DSD rate in the form the specification \
                 defines and accepted an undocumented divided form instead, so what it \
                 understood by the rate cannot be confirmed"
                    .to_string(),
            ),
            (false, false) => Some(
                "this ASIO driver neither implements kAsioGetIoFormat nor takes the DSD rate \
                 in the form the specification defines, so neither the output mode nor the \
                 rate could be confirmed"
                    .to_string(),
            ),
        };
        self.publish_native_dsd(
            path,
            start,
            bitperfect::Transport::AsioNativeDsd {
                driver: bitperfect::state::EndpointIdentity::from_name(driver.clone()),
            },
            &info,
            channels,
            unverified.as_deref(),
        );
        Ok(())
    }

    /// Play a DSD file as raw native DSD through the selected ALSA hw:
    /// device — the Linux mirror of `start_asio_native`, over the kernel's
    /// DSD_U32_BE/U16/U8 formats. Reuses the open stream across same-rate
    /// tracks; a rate/device change re-negotiates from scratch.
    #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
    fn start_alsa_native(&mut self, path: &Path, opening: Opening) -> Result<(), String> {
        let start = opening.at;
        use bitperfect::alsa_dsd::AlsaDsdStream;
        use bitperfect::native_dsd::feed_loop;
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        let device = self.alsa_dsd_device.clone().ok_or("no ALSA device selected")?;
        // Release anything of ours that may hold the DAC: the cpal
        // bit-perfect stream, and the rodio (shared) stream — on the same
        // card even a shared handle can block direct hw: access. (Other
        // apps' handles we can't drop; the open error says so honestly.)
        self.release_bp();
        self.release_upsampled();
        self.rodio_out = None;
        self.rodio_stream_dirty = false; // already gone; reopen lazily later
        let info = dsd::parse_file(path).map_err(|e| format!("DSD: {e}"))?;
        // Before the device is touched — see `start_asio_native`.
        Self::native_preflight(&info)?;
        let channels = info.channels as u16;
        self.dsd_label = Some(info.rate_label());

        // See the ASIO counterpart: reuse is the liveness question.
        let live = self.native_handle_live();
        let reuse = live
            && self.alsa.as_ref().is_some_and(|a| {
                a.dsd_rate == info.sample_rate
                    && a.channels == channels
                    && a.device_name == device
            });
        if !reuse {
            self.alsa = None; // release the device before re-opening
            // The gate and the open, in that order, as one call — see
            // `open_native_checked`.
            self.alsa = Some(Self::open_native_checked(&info, || {
                AlsaDsdStream::open(&device, info.sample_rate, channels)
                    .map_err(|e| format!("native DSD: {e}"))
            })?);
        }
        // Everything from here to `start_session` can fail with the device
        // already open and exclusive.
        //
        // `?` on any of it used to return with the handle still held, while
        // the caller fell back to DoP or to the shared mixer — both of which
        // then could not open the device that this process was itself
        // holding. The failure was reported as the device being busy, which
        // was true, and unhelpful.
        macro_rules! release_on_err {
            ($e:expr) => {
                match $e {
                    Ok(v) => v,
                    Err(e) => {
                        self.alsa = None;
                        return Err(e);
                    }
                }
            };
        }

        let mut reader = release_on_err!(dsd::open_reader(path));
        if start > Duration::ZERO {
            let frame = (start.as_secs_f64() * info.sample_rate as f64 / 8.0) as u64;
            release_on_err!(
                reader
                    .seek_to_frame(frame)
                    .map_err(|e| format!("DSD seek: {e}"))
            );
        }
        let stream = self.alsa.as_ref().unwrap();

        // ~1 s of interleaved DSD byte-frames, whole frames only.
        let ring_frames = (info.sample_rate as usize / 8).max(32_768);
        let (prod, cons) =
            bitperfect::frame_ring::channel_ring::<u8>(channels as usize, ring_frames);
        let done = Arc::new(AtomicBool::new(false));
        let decode_eof = Arc::new(AtomicBool::new(false));
        let session_stop = Arc::new(AtomicBool::new(false));
        {
            let done = Arc::clone(&done);
            let decode_eof = Arc::clone(&decode_eof);
            let stop = Arc::clone(&session_stop);
            let lsb = stream.lsb_first;
            let (paused, pause_wake) = stream.pause_gate();
            let status = std::sync::Arc::clone(&self.feed_status);
            let generation = status.begin_generation();
            // The session is installed only once its feeder exists; a thread
            // that could not start used to leave the session priming forever.
            let spawned = std::thread::Builder::new()
                .name("alsa-dsd-decode".into())
                .spawn(move || {
                    // The outcome is not discarded. A feeder that stops for
                    // any reason other than reaching the end of the track
                    // faults its own generation on the way out, including on
                    // unwind, and never sets `decode_eof` — so the drain
                    // reports a failure and the playlist does not advance
                    // into the same file again.
                    if let Err(e) = feed_loop(
                        reader, lsb, prod, done, decode_eof, stop, status, generation, paused, pause_wake,
                    ) {
                        crate::mlog!("[native-dsd] feed ended early: {e:?}");
                    }
                })
                .map_err(|e| format!("DSD feed thread could not start: {e}"));
            // The device is open and exclusive by this point; a feeder that
            // could not start must not leave it that way.
            if let Err(e) = spawned {
                self.alsa = None;
                return Err(e);
            }
        }
        let stream = self.alsa.as_ref().unwrap();
        // Before `start_session`, for the reason the DoP route has: the
        // session is what the writer pulls from, and this route resumed
        // unconditionally. `start_session` cannot fail, so the mapping below
        // is a type conversion and not a path.
        bring_up(
            &mut StreamBringUp {
                route: stream,
                start: Some(|| {
                    stream.start_session(cons, done, decode_eof, session_stop);
                    Ok(())
                }),
            },
            opening.paused,
        )
        .map_err(|e| e.to_string())?;
        // The session opened a generation; the UI reads evidence by it.
        let started_at = stream.audio_generation();
        self.native_audio_gen = started_at;

        self.last_sample_rate = info.sample_rate / 8; // byte rate; display uses dsd_label
        self.bp_base = start;
        self.bp_played_at_track_start = Duration::ZERO;
        self.publish_native_dsd(
            path,
            start,
            bitperfect::Transport::AlsaNativeDsd {
                endpoint: bitperfect::state::EndpointIdentity::from_name(device.clone()),
            },
            &info,
            channels,
            Some("native ALSA DSD end-to-end exactness is not verified in this release"),
        );
        Ok(())
    }

    /// Decimate a DSD file to PCM and play it through the rodio path — the
    /// fallback when the device can't take the DoP carrier rate. This is a
    /// normal-mode session: volume, EQ and ReplayGain apply, the spectrum tap
    /// feeds the realtime display, and seeks are instant (`try_seek` on the
    /// source, DSD being byte-addressable).
    /// The decimated-PCM route, used when neither native DSD nor DoP is
    /// available. Records the track like every other route.
    fn start_dsd_fallback(&mut self, path: &Path, opening: Opening) -> Result<(), String> {
        let start = opening.at;
        let out = self.start_dsd_fallback_inner(path, opening);
        if out.is_ok() {
            // The source is DSD whatever carrier it ends up on; the transform
            // is published by the caller, which knows which route this is.
            let source = dsd::parse_file(path)
                .ok()
                .map(|i| {
                    bitperfect::state::MediaSource::dsd(
                        bitperfect::format::SourceFormat {
                            kind: bitperfect::format::PcmKind::Integer { valid_bits: 1 },
                            sample_rate: i.sample_rate,
                            channels: i.channels as u16,
                            layout: bitperfect::format::ChannelLayout(
                                i.layout.unwrap_or(0),
                            ),
                        },
                        i.rate_label(),
                    )
                });
            self.note_current(path, source, start);
        }
        out
    }

    /// The decimated PCM a DSD file plays as on the fallback route, at the
    /// *playback* fallback rate — the one source for a start, a restart, a
    /// seek and a gapless append, so none of them can follow another setting.
    fn open_fallback_pcm(&self, path: &Path) -> Result<dsd::decimate::DsdFilePcmSource, String> {
        dsd::decimate::open_pcm_source(path, self.dsd_fallback_target)
            .map_err(|e| format!("DSD decimate: {e}"))
    }

    /// A sink on the shared mixer (the test seam's idle sink under test).
    fn new_shared_sink(&mut self, from: Option<u32>) -> Result<Sink, String> {
        self.dsd_tail = None;
        #[cfg(test)]
        if self.idle_output {
            return Ok(Sink::new_idle().0);
        }
        let handle = self.rodio_handle_for(from)?;
        Sink::try_new(&handle).map_err(|e| format!("Sink failed: {e}"))
    }

    /// What the route that is open *now* feeds the live tap for `path`: its
    /// PCM rate, or `None` when nothing is open (a stopped or abandoned
    /// session, a seek still decoding off-thread) or the route attaches no
    /// tap (DoP, native DSD). Read after a route has been installed, so it
    /// describes what became active, not what was asked for.
    fn live_tap_now(&self, path: &Path) -> Option<u32> {
        if self.sink.is_none() && !self.on_bp_stream() {
            return None;
        }
        self.spectrum_live_rate(path, self.last_sample_rate)
    }

    /// The rate of the PCM the spectrum's live tap carries while `path` plays
    /// on the current route, or `None` where the route feeds no live PCM.
    ///
    /// `reported` is the rate the route reports for a PCM file. A DSD file on
    /// a device stream (DoP, native) feeds no PCM to the tap; on the shared
    /// mixer it plays as the fallback decimation, at the rate that produces.
    /// Frames of the current track the shared mixer has actually pulled
    /// since its tap claimed the display.
    fn tap_played_frames(&self) -> u64 {
        match self.stereo_buf.lock() {
            Ok(g) => g.played.load(std::sync::atomic::Ordering::Relaxed),
            Err(p) => p.into_inner().played.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    fn tap_played_secs(&self) -> f64 {
        self.tap_played_frames() as f64 / self.last_sample_rate.max(1) as f64
    }

    /// Whether a tap has claimed since the last time this was asked. On the
    /// shared route that is the moment a queued track's first samples are
    /// pulled — the hand-off itself, which `rodio` reports no other way.
    fn tap_claimed_since(&mut self) -> bool {
        let Ok(v) = self.stereo_buf.try_lock() else { return false };
        let c = v.claims;
        drop(v);
        std::mem::replace(&mut self.tap_claims, c) != c
    }

    fn spectrum_live_rate(&self, path: &Path, reported: u32) -> Option<u32> {
        if !dsd::is_dsd_path(path) {
            return Some(reported);
        }
        if self.on_bp_stream() {
            return None;
        }
        dsd::parse_file(path)
            .ok()
            .map(|i| dsd::decimate::analysis_rate_for(i.sample_rate, self.dsd_fallback_target))
    }

    fn start_dsd_fallback_inner(
        &mut self,
        path: &Path,
        opening: Opening,
    ) -> Result<(), String> {
        let start = opening.at;
        let mut src = self.open_fallback_pcm(path)?;
        if start > Duration::ZERO {
            src.seek_to_time(start).map_err(|e| format!("DSD seek: {e}"))?;
        }
        self.dsd_label = dsd::parse_file(path).ok().map(|i| i.rate_label());
        self.last_sample_rate = src.out_rate();
        let tail = src.continuity();
        let sink = self.new_shared_sink(Some(src.out_rate()))?;
        self.dsd_tail = Some((path.to_path_buf(), tail, false));
        // Before the append, because that is when a `rodio` sink starts.
        if opening.paused {
            sink.pause();
        }
        let gain = self.prepare_shared_gain(&sink);
        let tapped = SpectrumSource::new(
            DsdRodioSource(src), self.sample_buf.clone(), self.stereo_buf.clone());
        if let Some(ref eq) = self.eq {
            self.shared_append(&sink, self.processed(tapped.convert_samples::<f32>(), eq, path.as_ref()), false, &gain);
        } else if self.upsample.is_some() {
            self.shared_append(&sink, tapped.convert_samples::<f32>(), false, &gain);
        } else {
            self.drop_up_link();
            sink.append_with_replay_gain(tapped, gain.clone());
        }
        self.sink = Some(sink);
        Ok(())
    }

    /// PCM gapless only — a DSD `path` is refused here (it can't ride a PCM
    /// stream); `bp_queue_next_dop` handles DSD→DSD gapless instead.
    fn bp_queue_next(&self, path: &Path) -> bool {
        if self.dsd_mode { return false; }
        let Some(bp) = self.bp.as_ref() else { return false };
        let Ok(prep) = bitperfect::prepare(path, Duration::ZERO) else { return false };
        // Exactly the predicate the reopen path uses. Before 1.4.3 this one was
        // looser — rate and channel count only — so the depth change that
        // forced a reopen mid-playlist was allowed to slide through the
        // gapless boundary instead, which is the worst place for it.
        if bp.backend_dead() { return false; }
        let Some(target) = bitperfect::resolve_endpoint(self.bp_device.as_deref())
            else { return false };
        if !bp.can_carry(&bp.key_for(&target, &prep.source)) { return false; }
        bp.queue_next(prep);
        true
    }

    /// Queue the next DSD track for gapless DoP continuation on the open
    /// stream. Returns false (no gapless — advance re-opens the device) unless
    /// there's an open DoP stream and the next file's carrier rate and channel
    /// count match it exactly.
    fn bp_queue_next_dop(&self, path: &Path) -> bool {
        if !self.dsd_mode { return false; }
        let Some(bp) = self.bp.as_ref() else { return false };
        if !bp.dop { return false; }
        let Ok(stream) = dsd::dop::open_dop_stream(path) else { return false };
        // A file that declares more audio than it contains runs off its own
        // end. Mid-playlist that is indistinguishable from a track finishing,
        // which is the one place it must not be allowed to look like — so it
        // is refused here, and the boundary refuses it again against the
        // stream that is actually open.
        if stream.info().is_truncated() { return false; }
        // A DoP carrier frame holds *two* DSD bytes per channel. A file whose
        // frame count is odd therefore ends on a half-full carrier frame,
        // which `read_payload` completes with DSD silence — a real, if
        // inaudible, insertion.
        //
        // Carrying that half-frame across the boundary would mean holding the
        // outgoing file's last byte until the incoming file's first arrived,
        // and pairing bytes from two different recordings inside one carrier
        // frame. This build does not do that: the boundary is declared
        // non-gapless instead, the stream ends normally, and the next track
        // opens its own session. The cost is one track boundary's worth of
        // gap on odd-length DSD files; the alternative is a carrier frame that
        // belongs to neither track.
        if self.dsd_odd_tail == Some(true) {
            crate::mlog!(
                "bp      DoP: the current track ends on a half-full carrier frame, so \
                 this boundary is not gapless"
            );
            return false;
        }
        let next = bitperfect::format::SourceFormat {
            kind: bitperfect::format::PcmKind::Integer { valid_bits: 24 },
            sample_rate: stream.carrier_rate(),
            channels: stream.info().channels as u16,
            // The next track's own speaker mask, so a layout change across a
            // gapless boundary forces a reopen instead of silently reassigning
            // every channel.
            layout: bitperfect::format::ChannelLayout(stream.info().layout.unwrap_or(0)),
        };
        let Some(target) = bitperfect::resolve_endpoint(self.bp_device.as_deref())
            else { return false };
        if !bp.can_carry(&bp.key_for(&target, &next)) { return false; }
        bp.queue_next_dop(stream);
        true
    }

    /// Drop a queued gapless track that hasn't started yet.
    fn bp_clear_next(&self) {
        if let Some(bp) = self.bp.as_ref() { bp.clear_next(); }
    }

    /// If the bit-perfect device has crossed a gapless track boundary, roll
    /// the whole session over to the new track and report it (true). Call in
    /// a loop.
    ///
    /// Everything the boundary carries is applied in one step: position base,
    /// source, transform, policy and generation. The boundary used to carry a
    /// frame count and nothing else, so the *title* changed at the hand-off
    /// while the source, the transform and the fidelity went on describing the
    /// track that had just ended — a 24-bit track following a 16-bit one, or a
    /// processed rung following an exact one, kept the previous track's badge
    /// for its whole life.
    fn bp_poll_boundary(&mut self) -> bool {
        let Some((at, boundary)) = self.bp.as_ref().and_then(|bp| bp.take_reached_boundary())
        else {
            return false;
        };
        self.bp_played_at_track_start = at;
        self.bp_base = Duration::ZERO; // the new track starts from its beginning
        // Folded up to here: evidence stamped with this generation is now
        // about the track `bp_state` is about to describe.
        self.bp_audio_gen = boundary.generation;
        // The next hand-off is judged on *this* track's frame count. Recording
        // it only when a DoP session opened meant that after one gapless
        // rollover it still described whichever file had opened the stream.
        if self.dsd_mode {
            self.dsd_odd_tail = Some(boundary.odd_tail);
        }

        // The transport does not change at a gapless boundary — it is the
        // same open stream — so it is read, not rebuilt.
        let transport = self.bp_state.transport.clone();
        let fidelity = Self::fidelity_for(&boundary.source, boundary.plan, &transport);
        let mut processing = bitperfect::state::ProcessingState::transparent_locked();
        processing.transform = boundary.transform.clone();
        self.bp_state.set_source(boundary.source.clone());
        // The track being played has changed, so the answer to "what is
        // playing" has to change with it — this is the audible boundary.
        if !boundary.path.as_os_str().is_empty() {
            let p = boundary.path.clone();
            self.note_current(&p, Some(boundary.source.clone()), Duration::ZERO);
        }
        // One operation. A new generation begins with it, so a scan or a fault
        // still in flight from the track that just ended cannot land on this
        // one.
        self.bp_state.roll_over(fidelity, processing);

        // The successor is a different file, so its value-exactness is a
        // different question. The outgoing track's scan is retired and, if
        // this route is the conversion, a new one begins under the new
        // track's own identity — without which the incoming track simply
        // inherited whatever the outgoing one had proved.
        self.retire_q31_scan();
        if boundary.plan == bitperfect::PayloadPlan::Q31 && !boundary.path.as_os_str().is_empty() {
            let path = boundary.path.clone();
            self.begin_q31_scan(&path);
        }
        crate::mlog!(
            "bp      gapless boundary at {:.3}s: {} under {:?} (decode generation {}, \
             policy {:?} as opened)",
            at.as_secs_f64(),
            boundary.source.describe(),
            boundary.plan,
            boundary.generation,
            boundary.policy,
        );
        true
    }

    /// One-line description of the active bit-perfect stream for the UI.
    fn bp_describe(&self) -> Option<String> {
        #[cfg(all(windows, feature = "asio-dsd"))]
        if self.dsd_native && let Some(a) = &self.asio {
            let label = self.dsd_label.as_deref().unwrap_or("DSD");
            let mut line = format!(
                "{label} native ({}) · {}ch → ASIO: {}",
                dsd::fmt_mhz(a.dsd_rate), a.channels, a.driver_name,
            );
            let dropped = a.underruns();
            if dropped > 0 {
                line.push_str(&format!(" · ⚠ {dropped} dropout(s)"));
            }
            return Some(line);
        }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        if self.dsd_native && let Some(a) = &self.alsa {
            let label = self.dsd_label.as_deref().unwrap_or("DSD");
            return Some(format!(
                "{label} native ({}) · {}ch · {} → ALSA: {}",
                dsd::fmt_mhz(a.dsd_rate), a.channels, a.format_label, a.device_name,
            ));
        }
        self.bp.as_ref().map(|s| {
            let mut line = if s.dop {
                let label = self.dsd_label.as_deref().unwrap_or("DSD");
                format!("{label} via DoP · {} → {}", s.describe(), s.device_name())
            } else {
                format!("{} → {}", s.describe(), s.device_name())
            };
            // Only ever shown once something has actually gone wrong: a dropout
            // is otherwise invisible after the fact, and "did that pop come
            // from Moosik or from the DAC?" is not a question guesswork should
            // answer.
            let dropped = s.underruns();
            if dropped > 0 {
                line.push_str(&format!(" · ⚠ {dropped} dropout(s)"));
            }
            let missed = s.lock_misses();
            if missed > 0 {
                line.push_str(&format!(" · ⚠ {missed} late callback(s)"));
            }
            line
        })
    }

/// Drop every direct/exclusive output handle and publish the idle state.
///
/// Both halves matter. Releasing the handle without clearing the state
/// leaves a green diamond describing a device nothing is connected to;
/// clearing the state without releasing the handle leaves an exclusive
/// stream holding the endpoint so nothing else can open it.
fn close_bp(&mut self) {
    self.release_bp();
    self.native_close();
    self.retire_q31_scan();
    self.bp_state.stopped();
}

/// Release every handle that could hold the endpoint, without touching the
/// session state.
///
/// Used on the way into shared/processed playback: `rodio` cannot open a
/// device this process is still holding exclusively, and the failure it
/// produces looks like a missing device rather than a self-inflicted one.
fn release_exclusive_handles(&mut self) {
    self.release_bp();
    self.native_close();
}

/// Publish the route that was just opened, with the fidelity it can
/// actually prove.
///
/// The claim comes from the transport and the format the backend reported,
/// never from the user's preference. `can_carry_exact` is a precondition
/// list — WASAPI exclusive PCM/DoP and ASIO — and everything else plays
/// while saying why it is not claiming.
/// Why a source's own description prevents an exact claim, if it does.
///
/// A container that declares "six channels" without saying which speakers
/// they are gives no way to check that the samples reach the right ones.
/// Above stereo that is not a detail: the difference between L/R/LFE and
/// L/R/C is silent in a spectrum and obvious in a room.
fn source_blocks_exact_claim(source: &bitperfect::state::MediaSource) -> Option<String> {
    if source.truncated {
        return Some(
            "the file ends before the audio its header declares, so it cannot deliver \
                 the whole track"
                .into(),
        );
    }
    if source.format.channels > 2 && !source.format.layout.is_specified() {
        return Some(format!(
            "the source declares {} channels but does not say which speakers they are, \
                 so the channel mapping cannot be verified",
            source.format.channels
        ));
    }
    None
}

/// What a route carrying `source` under `plan` on `transport` may claim.
///
/// The only place this is decided. The open path and the gapless rollover both
/// call it, so a track that arrives at a boundary is judged by exactly the
/// same rule as one that arrives at an open — which is what stops a hand-off
/// inheriting a claim.
///
/// Nothing here reads a preference, and nothing here reads a scan. A
/// conversion is Processed at the moment it opens, whatever it may later turn
/// out to have been; the value-exact upgrade is applied afterwards, by
/// `apply_q31_verdict`, and only when a complete scan and the running
/// conversion agree.
fn fidelity_for(
    source: &bitperfect::state::MediaSource,
    plan: bitperfect::PayloadPlan,
    transport: &bitperfect::Transport,
) -> bitperfect::state::Fidelity {
    use bitperfect::state::Fidelity;
    // A known transform comes first, and this order is the point.
    //
    // The unverifiable-source check ran ahead of it, so a six-channel 64-bit
    // float file with no speaker layout came out **Unverified** — "nothing
    // Moosik did altered it, but the path downstream cannot be proved" — of a
    // route that had just narrowed it to `f32` and rounded it into Q1.31.
    // Being unsure about the channel mapping does not make the conversion stop
    // having happened. Processed is the stronger and more specific statement,
    // and the layout doubt is carried alongside it rather than instead of it.
    if plan != bitperfect::PayloadPlan::Identity {
        // Why, and it is not always the same why.
        //
        // A Float32 source takes this route because the device would not give
        // us a Float32 exclusive format — a fact about the DAC, and a
        // different DAC could avoid it. A Float64 source takes it because no
        // device format anywhere carries a `double`: it is narrowed to `f32`
        // in the decoder before any of this, and would be on hardware that
        // does not exist yet. Telling the listener their DAC was the problem
        // was wrong in the second case, and invited them to go looking for one
        // that would fix it.
        let mut reason = if matches!(
            source.format.kind,
            bitperfect::format::PcmKind::Float64
        ) {
            "a 64-bit float source has no exact representation in any device format, so it \
             is narrowed to 32-bit float and converted to 32-bit integer"
                .to_string()
        } else {
            "the device has no Float32 exclusive format, so samples are converted to \
             32-bit integer"
                .to_string()
        };
        // Both facts, when both are true. The transform is what happened to
        // the samples; this is what cannot be established about where they go.
        if let Some(doubt) = Self::source_blocks_exact_claim(source) {
            reason.push_str("; and ");
            reason.push_str(&doubt);
        }
        Fidelity::Processed {
            transform: plan.describe(source.format.kind),
            reason,
        }
    } else if let Some(why) = Self::source_blocks_exact_claim(source) {
        // No transform of ours, and something about the source that cannot be
        // checked: this is the case `Unverified` is for.
        Fidelity::Unverified { reason: why }
    } else if transport.can_carry_exact() {
        Fidelity::PayloadExact
    } else {
        Fidelity::Unverified {
            reason: match transport {
                bitperfect::Transport::CpalDirect { .. } => {
                    "cpal requested this format, but ALSA, PipeWire, Pulse, dmix or \
                     CoreAudio may still resample or mix on the way to the hardware, and \
                     this process cannot see which route it got"
                        .into()
                }
                _ => "this route does not report enough to prove exactness".into(),
            },
        }
    }
}

fn bp_note_opened(&mut self, source: bitperfect::state::MediaSource) {
    use bitperfect::state::{CarrierFormat, CarrierKind, ProcessingState};
    let Some(bp) = self.bp.as_ref() else { return };
    let (transport, output, dop) = (bp.transport.clone(), bp.output.clone(), bp.dop);
    let plan = bp.plan;
    let carrier = dop.then_some(CarrierFormat {
        kind: CarrierKind::Dop,
        rate: output.sample_rate,
        channels: output.channels,
        bits: output.valid_bits,
    });

    let fidelity = Self::fidelity_for(&source, plan, &transport);

    let mut processing = ProcessingState::transparent_locked();
    processing.transform = plan.describe(source.format.kind);
    self.bp_state.set_source(source);
    self.bp_state
        .opened(transport, fidelity, Some(output), carrier, processing);
}

/// Start proving — or look up — whether every sample of `path` is exactly
/// representable in Q1.31.
///
/// Nothing is claimed here. The route is already playing as processed; a
/// positive verdict upgrades it to value-exact, and a negative one leaves
/// it exactly where it is with an accurate reason.
fn begin_q31_scan(&mut self, path: &Path) {
    use bitperfect::q31::Q31Key;

    let generation = self.bp_state.generation;
    let audio_generation = self.bp_audio_gen;
    let Some(key) = Q31Key::of(path, 0) else {
        // Retire any earlier scan before reporting that this file has no
        // readable identity.
        self.retire_q31_scan();
        // No identity, so no cache entry could ever be validated and no
        // verdict could ever be trusted. Say so rather than leaving the panel
        // waiting.
        self.note_q31_unresolved("this file's identity could not be read, so exactness \
                                  cannot be proved for it");
        return;
    };

    // A seek within the same unchanged file does not change its whole-track
    // value-exactness; keep the scan already in flight and rebind it to this
    // session generation instead of cancelling and starting over.
    if let Some(existing) = self.q31_rx.as_mut()
        && existing.key == key
    {
        existing.generation = generation;
        existing.audio_generation = audio_generation;
        return;
    }

    // Retire every earlier scan before starting this one. Cancelling the old
    // worker *and* dropping its receiver, on every track transition, is what
    // stops a result computed for a previous file arriving here at all.
    self.retire_q31_scan();

    if let Some(verdict) = self.q31_cache.get(&key) {
        // A cached verdict still does not put a sample on the wire: the
        // conversion re-checks every packet regardless.
        self.apply_q31_verdict(generation, audio_generation, verdict);
        return;
    }

    if let Some(why) = self.q31_failed.get(&key).cloned() {
        self.note_q31_unresolved(why);
        return;
    }

    let (tx, rx) = std::sync::mpsc::channel();
    let cancel = std::sync::Arc::clone(&self.q31_cancel);
    let p = path.to_path_buf();
    match std::thread::Builder::new()
        .name("q31-scan".into())
        .spawn(move || {
            // Both arms are sent. Dropping the error arm left the receiver
            // silent and the session labelled "checking" forever.
            let msg = match bitperfect::scan_track_q31(&p, &cancel) {
                Ok(v) => Q31Outcome::Verdict(v),
                Err(e) => Q31Outcome::Failed(e.message().to_string()),
            };
            let _ = tx.send(msg);
        }) {
        Ok(_) => {
            self.q31_rx = Some(Q31Scan {
                rx,
                generation,
                audio_generation,
                key,
            });
        }
        Err(e) => {
            self.note_q31_unresolved(format!("the exactness scan could not start: {e}"));
        }
    }
}

/// Cancel and drop any scan in flight.
///
/// Called on every track transition — a new track, a seek, a stop, a route
/// Cancel whatever seek worker is running and hand out a fresh flag.
///
/// Called at the start of every spawn and by every path that abandons a seek,
/// so a superseded worker learns it has been superseded rather than decoding
/// to the end of a discard loop nobody will read.
fn new_seek_cancel(&mut self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    use std::sync::atomic::Ordering;
    self.seek_cancel.store(true, Ordering::Relaxed);
    self.seek_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    std::sync::Arc::clone(&self.seek_cancel)
}

/// Tell any seek worker in flight to stop, without starting another.
fn cancel_seek_worker(&mut self) {
    self.seek_cancel.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// change — so no worker outlives the session that asked for it and no
/// receiver can deliver a result that belongs to a file nobody is playing.
fn retire_q31_scan(&mut self) {
    self.q31_cancel
        .store(true, std::sync::atomic::Ordering::Relaxed);
    self.q31_rx = None;
    #[cfg(test)]
    { self.held_scan = None; }
    self.q31_cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
}

/// Record that value-exactness will not be decided for this track.
///
/// The route keeps playing and keeps its honest Processed label; what changes
/// is that the reason stops saying a check is under way when none is.
fn note_q31_unresolved(&mut self, why: impl Into<String>) {
    use bitperfect::state::Fidelity;
    let why = why.into();
    crate::mlog!("bp      value-exactness undecided: {why}");
    if let Fidelity::Processed { transform, .. } = &self.bp_state.fidelity {
        let transform = transform.clone();
        self.bp_state.fidelity = Fidelity::Processed {
            transform,
            reason: format!(
                "samples are converted to 32-bit integer; {why}"
            ),
        };
    }
}

/// Fold a completed scan into the session, if it is still the session that
/// asked for it.
fn poll_q31_scan(&mut self, path: Option<&Path>) {
    use std::sync::mpsc::TryRecvError;
    let Some(scan) = self.q31_rx.as_ref() else {
        return;
    };
    let (generation, audio_generation, key) =
        (scan.generation, scan.audio_generation, scan.key.clone());
    let outcome = match scan.rx.try_recv() {
        Ok(o) => o,
        Err(TryRecvError::Empty) => return,
        // The worker thread is gone without having sent anything — it
        // panicked, or the process is tearing down. Either way nothing else
        // is coming, and the session must stop saying a check is under way.
        Err(TryRecvError::Disconnected) => {
            self.q31_rx = None;
            let why = "the exactness scan ended without a result".to_string();
            self.q31_failed.insert(key, why.clone());
            self.note_q31_unresolved(why);
            return;
        }
    };
    self.q31_rx = None;

    match outcome {
        Q31Outcome::Failed(why) => {
            let msg = format!("the exactness scan could not finish: {why}");
            if why != "scan cancelled" {
                self.q31_failed.insert(key, msg.clone());
            }
            self.note_q31_unresolved(msg);
        }
        Q31Outcome::Verdict(verdict) => {
            self.q31_failed.remove(&key);
            // Cached under the key the scan was *started* with. Rebuilding the
            // key from whatever is playing now is how one file's verdict got
            // filed under another file's identity.
            self.q31_cache.insert(key.clone(), verdict.clone());
            // Written through rather than at exit: a player is as likely to be
            // killed as closed, and a verdict that only exists in memory is
            // one that has to be re-earned by decoding the whole file again.
            self.q31_cache.save(&moosik_dir());

            // And applied only if that identity is still what is playing. The
            // generation check below covers the ordinary case; this covers the
            // one where a track is replaced by a different file within the
            // same generation.
            let still_current = path
                .and_then(|p| bitperfect::q31::Q31Key::of(p, 0))
                .map(|now| now == key)
                .unwrap_or(false);
            if !still_current {
                crate::mlog!(
                    "bp      value-exactness verdict discarded: it was computed for a \
                     file that is no longer playing"
                );
                return;
            }
            self.apply_q31_verdict(generation, audio_generation, verdict);
        }
    }
}

fn apply_q31_verdict(
    &mut self,
    generation: u64,
    audio_generation: u64,
    verdict: bitperfect::q31::Q31Verdict,
) {
    use bitperfect::state::{Fidelity, TransformDescription};
    if !self.bp_state.accepts(generation) {
        crate::mlog!(
            "bp      value-exactness verdict ignored: it belongs to a session \
                          that has already been replaced"
        );
        return;
    }
    // And the audio clock, which is a different clock — read from the stream,
    // not from the copy this side has folded.
    //
    // The session generation is the UI's, and it does not move at a gapless
    // hand-off until the UI folds one; `bp_audio_gen` is that folded copy and
    // lags by up to a frame. The device crosses the boundary at the sample. In
    // that window the folded clock still names the outgoing track while the
    // incoming one is what is audible, so a verdict computed for the outgoing
    // track would be printed against the incoming one — and it would *stay*
    // printed, because a verdict is a label on the session, not a transient.
    //
    // Read from the live stream, and read again after the evidence below, so
    // that a crossing during the check is caught rather than straddled.
    let live_before = self.bp.as_ref().map(|s| s.audio_generation());
    if live_before != Some(audio_generation) {
        crate::mlog!(
            "bp      value-exactness verdict ignored: the device has moved on to \
             another track since the scan began"
        );
        return;
    }
    if self.bp_state.fidelity.is_faulted() {
        return;
    }
    // Two independent conditions, and the label needs both.
    //
    // The scan read the whole file and says every sample lands on the Q1.31
    // lattice. The running conversion has been checking each sample as it
    // publishes it and has not had to round one. A scan can be stale — the
    // file may have been rewritten under it — and the conversion has only seen
    // what has played so far, so neither is sufficient alone.
    // Read against the generation the verdict was computed for, not against
    // whatever the stream would answer now — and only believed when the read
    // caught a quiet instant.
    //
    // A rounding count that is being published *right now* has had its window
    // opened and its store not yet made: it reads as zero, and zero is exactly
    // the condition this label is granted on. An unsettled read is therefore
    // not evidence of cleanliness; it is evidence that the question cannot be
    // answered at this instant, and the answer to that is to leave the track
    // labelled Processed and ask again on the next tick.
    let observed_clean = self
        .bp
        .as_ref()
        .map(|s| {
            let ev = s.evidence_at(audio_generation);
            ev.settled && ev.off_grid == 0
        })
        .unwrap_or(false);
    let on_the_route = self.bp.as_ref().map(|s| s.plan) == Some(bitperfect::PayloadPlan::Q31);

    // The other half of the before/after. Everything above was read while the
    // device was on `audio_generation`; if it has moved since, the reads were
    // straddling a hand-off and none of them is about one track.
    let live_after = self.bp.as_ref().map(|s| s.audio_generation());
    if live_after != Some(audio_generation) {
        crate::mlog!(
            "bp      value-exactness verdict ignored: the device crossed into \
             another track while it was being checked"
        );
        return;
    }

    // A third, and it is not about the conversion at all.
    //
    // Value-exact means the representation changed and no number did. A 64-bit
    // float source has already had its numbers changed before anything here
    // sees them: the decoder narrows it to `f32` on the way into the canonical
    // buffer, and both the scan and the running conversion look at what came
    // out of that. Every sample can land perfectly on the Q1.31 lattice and
    // the claim still be false — so this route was handing a green-adjacent
    // "value-exact" label to a source that had been rounded twice.
    let already_narrowed = self.bp_state.source.as_ref().is_some_and(|s| {
        matches!(s.format.kind, bitperfect::format::PcmKind::Float64)
    });

    if value_exact_allowed(
        verdict.value_exact,
        observed_clean,
        on_the_route,
        already_narrowed,
    ) {
        crate::mlog!("bp      value-exact: {}", verdict.describe());
        self.bp_state.fidelity = Fidelity::ValueExact {
            transform: TransformDescription::FloatToQ31ValueExact,
        };
        let mut processing = self.bp_state.processing.clone();
        processing.transform = TransformDescription::FloatToQ31ValueExact;
        self.bp_state.set_processing(processing);
        return;
    }

    // Not value-exact, and the reason stops saying a check is under way.
    let why = if already_narrowed {
        "a 64-bit float source is narrowed to 32-bit float before this conversion sees it, \
         so the numbers have already changed"
            .to_string()
    } else if !on_the_route {
        "this route is not the integer conversion".to_string()
    } else if !verdict.value_exact {
        format!("a complete scan found samples that are not exactly representable: {}",
                verdict.describe())
    } else {
        "the running conversion has already had to round a sample".to_string()
    };
    crate::mlog!("bp      not value-exact: {why}");
    self.note_q31_unresolved(why);
}

/// Fold any realtime integrity fault into the session claim.
///
/// The audio threads publish a `u8` and never a string; this is where it
/// becomes a typed reason. Called from the UI tick, so a dropout revokes
/// the claim within a frame of happening rather than at the end of the
/// track. Faults are generation-scoped: one raised by a session that has
/// since been replaced is ignored rather than applied to its successor.
fn bp_poll_integrity(&mut self) {
    let generation = self.bp_state.generation;
    // One stamped read, for every consumer in this tick.
    //
    // It used to be a generation comparison followed by three separate
    // getters, which is three chances for the device to cross a gapless
    // boundary in between — and the fields that came back could then describe
    // two different tracks. A check placed before the reads cannot be about
    // what happens after them.
    let evidence = self
        .bp
        .as_ref()
        .map(|bp| bp.evidence_at(self.bp_audio_gen));
    self.bp_check_value_exact_still_holds(evidence);
    // Two records, into two fields.
    //
    // Both used to be pushed at `SessionState::fault`, recoverable one first
    // so that it kept its place in that method's first-wins ordering. It kept
    // more than its place: `fault` holds one reason and refuses the second, so
    // the fatal one — the account of why the audio stopped — was silently
    // dropped every time a dropout had preceded it. `revoked` is its own field
    // now, so the loss keeps its place in the detail and the badge says what
    // ended the track.
    let mut codes: Vec<u8> = Vec::new();
    let mut losses: Vec<u8> = Vec::new();
    if let Some(ev) = evidence {
        // Both fields came out of the same stamped read, so they are about the
        // same track or they are about nothing. A boundary crossing between
        // them is no longer a thing that can happen, rather than a thing a
        // check tries to get ahead of.
        losses.push(ev.revoked);
        codes.push(ev.fatal);
    }
    #[cfg(all(windows, feature = "asio-dsd"))]
    if let Some(a) = self.asio.as_ref() {
        let ev = a.evidence_at(self.native_audio_gen);
        losses.push(ev.revoked);
        codes.push(ev.fatal);
    }
    #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
    if let Some(a) = self.alsa.as_ref() {
        let ev = a.evidence_at(self.native_audio_gen);
        losses.push(ev.revoked);
        codes.push(ev.fatal);
    }
    // The native-DSD feeder is a producer with no backend of its own, so its
    // faults arrive here or nowhere.
    #[cfg(any(
        all(windows, feature = "asio-dsd"),
        all(target_os = "linux", feature = "alsa-dsd"),
    ))]
    if self.dsd_native {
        codes.push(self.feed_status.fault());
    }
    apply_integrity(&mut self.bp_state, generation, &losses, &codes);
}

/// Withdraw a value-exact claim the moment the running conversion contradicts
/// it.
///
/// The claim has two conditions and both have to keep holding. A cached
/// verdict is checked once, when it arrives; the conversion goes on producing
/// evidence for the rest of the track. A verdict that was true of the file
/// when it was scanned — and stale by the time it was used, because the file
/// was rewritten underneath it — would otherwise leave a green-adjacent
/// value-exact label on a track that is being rounded, which is precisely the
/// claim-without-evidence this release exists to remove.
///
/// Same generation only: a scan and a stream that belong to different sessions
/// have nothing to say about each other.
fn bp_check_value_exact_still_holds(&mut self, evidence: Option<bitperfect::Evidence>) {
    use bitperfect::state::{Fidelity, TransformDescription};
    if !matches!(self.bp_state.fidelity, Fidelity::ValueExact { .. }) {
        return;
    }
    // From the same stamped read the rest of this tick uses, rather than a
    // fresh getter that could answer about a different track.
    let on_the_route = self.bp.as_ref().map(|s| s.plan) == Some(bitperfect::PayloadPlan::Q31);
    let off_grid = match evidence {
        // The route is not the conversion any more, so the claim is not this
        // session's to keep either.
        Some(ev) if on_the_route => ev.off_grid,
        _ => 0,
    };
    if off_grid == 0 {
        return;
    }
    crate::mlog!(
        "bp      value-exact withdrawn: the conversion has had to round {off_grid} \
         sample(s), whatever the scan concluded"
    );
    self.bp_state.fidelity = Fidelity::Processed {
        transform: TransformDescription::FloatToQ31Processed,
        reason: format!(
            "a cached verdict said every sample was exactly representable, but {off_grid} \
             sample(s) have needed rounding"
        ),
    };
    let mut processing = self.bp_state.processing.clone();
    processing.transform = TransformDescription::FloatToQ31Processed;
    self.bp_state.set_processing(processing);
}

/// Whether an EQ stage is actually in the rodio path right now.
///
/// Conservative on contention: if the audio thread holds the EQ lock the
/// answer is "active", because over-reporting processing is the safe
/// direction and under-reporting it is the defect this release exists to
/// fix.
fn eq_is_active(&self) -> bool {
    match self.eq.as_ref() {
        None => false,
        Some(h) => match h.try_lock() {
            // Bands, preamp, crossfeed, room correction or practice tempo
            // and key: anything that changes samples.
            Ok(eq) => eq.is_active() || !self.practice.lock().map(|p| p.is_normal()).unwrap_or(true) || {
                // Labs: anything switched on that can change samples (meters only read).
                let l = self.labs.settings();
                l.limiter || l.mono || l.balance_db != 0.0 || l.loudness_comp || (l.width_on && l.width != 1.0) || l.bass_mono
            },
            Err(_) => true,
        },
    }
}

/// The processing state of the ordinary shared/rodio path, as it is right
/// now.
///
/// Read from the live engine rather than assumed: 1.4.2 hard-coded "EQ
/// active" here, so a processed fallback claimed an EQ stage whether or not
/// one was configured.
fn shared_processing(&self) -> bitperfect::state::ProcessingState {
    bitperfect::state::ProcessingState {
        gain: self.volume,
        gain_locked: false,
        eq_active: self.eq_is_active(),
        replaygain_active: self.replay_gain != 1.0,
        transform: bitperfect::state::TransformDescription::Identity,
    }
}

/// Publish the ordinary shared/processed route, with the endpoint `rodio`
/// actually resolved rather than the bit-perfect device that was selected.
fn bp_note_processed(
    &mut self,
    source: Option<bitperfect::state::MediaSource>,
    transform: bitperfect::state::TransformDescription,
    reason: impl Into<String>,
) {
    use bitperfect::state::{EndpointIdentity, Fidelity, Transport};
    // `rodio` does not report which endpoint it opened, so the honest
    // answer is that it did not report one — not the device the user
    // picked for the bit-perfect path, which is a different question.
    let endpoint = EndpointIdentity::new("", "system default (not reported by the backend)");
    let mut processing = self.shared_processing();
    processing.transform = transform.clone();
    if let Some(s) = source {
        self.bp_state.set_source(s);
    }
    self.bp_state.opened(
        Transport::Shared { endpoint },
        Fidelity::Processed {
            transform,
            reason: reason.into(),
        },
        None,
        None,
        processing,
    );
}

/// Publish a native-DSD route: the source is the DSD file, the carrier is
/// the raw DSD byte stream, and they are shown separately.
///
/// `unverified` carries the reason a transport that could otherwise claim
/// exactness is not doing so; `None` means it claims.
/// Publish an open native-DSD session — and record the track it is
/// playing.
///
/// Both native routes end here, which is why the record is taken here:
/// `ASIO` and `ALSA` were the two routes that opened a device, played a
/// file and never wrote down which file it was. `Engine::current` is what
/// `resume` reopens after a failed seek, so on a native route it reopened
/// whatever the last *other* route had left behind.
fn publish_native_dsd(
    &mut self,
    path: &Path,
    start: Duration,
    transport: bitperfect::Transport,
    info: &dsd::DsdInfo,
    channels: u16,
    unverified: Option<&str>,
) {
    use bitperfect::state::{
        CarrierFormat, CarrierKind, Fidelity, MediaSource, OutputFormat, ProcessingState,
    };
    let endpoint = transport.endpoint().cloned().unwrap_or_default();
    let source = MediaSource::dsd(
        bitperfect::format::SourceFormat {
            kind: bitperfect::format::PcmKind::Integer { valid_bits: 1 },
            sample_rate: info.sample_rate,
            channels,
            layout: bitperfect::format::ChannelLayout(info.layout.unwrap_or(0)),
        },
        info.rate_label(),
    );
    let source = if info.is_truncated() {
        source.truncated()
    } else {
        source
    };
    let fidelity = match unverified
        .map(str::to_string)
        .or_else(|| Self::source_blocks_exact_claim(&source))
    {
        None => Fidelity::PayloadExact,
        Some(why) => Fidelity::Unverified { reason: why },
    };
    // The file, the parsed source and where playback actually starts from.
    self.note_current(path, Some(source.clone()), start);
    self.bp_state.set_source(source);
    self.bp_state.opened(
        transport,
        fidelity,
        Some(OutputFormat {
            endpoint,
            sample_rate: info.sample_rate,
            channels,
            layout: bitperfect::format::ChannelLayout::UNSPECIFIED,
            container_bits: 1,
            valid_bits: 1,
            integer: true,
            // Native DSD runs its own drain inside the backend callback.
            buffer_frames: 0,
            label: "native DSD".into(),
        }),
        Some(CarrierFormat {
            kind: CarrierKind::NativeDsd,
            rate: info.sample_rate,
            channels,
            bits: 1,
        }),
        ProcessingState::transparent_locked(),
    );
}

/// Refresh the live processing description without changing the route.
///
/// Called whenever volume, EQ or ReplayGain changes, in the same operation
/// that changes the audio, so the panel can never describe a processing
/// chain the engine is no longer running.
fn bp_refresh_processing(&mut self) {
    if self.bp_state.transport.has_gain_stage() && self.bp_state.playback.is_active() {
        let mut p = self.shared_processing();
        p.transform = self.bp_state.processing.transform.clone();
        self.bp_state.set_processing(p);
    }
}
    fn pause(&mut self) {
        // A seek may still be decoding on the worker; remember the intent so it
        // resumes paused.
        if let Some(ps) = self.pending_seek.as_mut() { ps.was_paused = true; }
        // Pause keeps the transport and the fidelity claim: nothing has been
        // altered, the device is simply being fed protocol silence.
        if self.bp_state.playback.is_active() {
            self.bp_state.set_playback(bitperfect::state::PlaybackState::Paused);
        }
        if self.on_native_stream() {
            if self.native_pause()
                && let Some(started) = self.started_at.take() {
                self.paused_elapsed += started.elapsed();
            }
        } else if self.on_bp_stream() {
            if let Some(ref bp) = self.bp
                && !bp.is_paused() {
                bp.pause();
                if let Some(started) = self.started_at.take() {
                    self.paused_elapsed += started.elapsed();
                }
            }
        } else if let Some(ref sink) = self.sink
            && !sink.is_paused() {
            sink.pause();
            if let Some(started) = self.started_at.take() {
                self.paused_elapsed += started.elapsed().mul_f32(self.shared_tempo());
            }
        }
    }

    /// How fast the shared route moves through the music (practice tempo).
    fn shared_tempo(&self) -> f32 {
        self.practice.lock().map(|s| s.tempo).unwrap_or(1.0)
    }

    /// A new practice tempo or key. The clock is re-based first so the
    /// position stays where it was.
    fn set_practice(&mut self, setting: crate::practice::Setting) {
        if !self.on_native_stream() && !self.on_bp_stream()
            && let Some(started) = self.started_at
        {
            self.paused_elapsed += started.elapsed().mul_f32(self.shared_tempo());
            self.started_at = Some(Instant::now());
        }
        if let Ok(mut s) = self.practice.lock() {
            *s = setting;
        }
    }

    fn resume(&mut self) {
        if let Some(ps) = self.pending_seek.as_mut() { ps.was_paused = false; }
        if self.bp_state.playback.is_active() {
            self.bp_state.set_playback(bitperfect::state::PlaybackState::Playing);
        }
        if self.on_native_stream() {
            if self.native_resume() {
                self.started_at = Some(Instant::now());
            }
        } else if self.on_bp_stream() {
            if let Some(ref bp) = self.bp
                && bp.is_paused() {
                bp.resume();
                self.started_at = Some(Instant::now());
            }
        } else if let Some(ref sink) = self.sink {
            if sink.is_paused() {
                sink.play();
                self.started_at = Some(Instant::now());
            }
        } else if let Some((path, at)) = self.resume_target() {
            // There is nothing to resume, and doing nothing is the wrong
            // answer.
            //
            // A failed seek releases the sink — it has to, the old decoder is
            // already gone — so afterwards this method had no sink, no
            // bit-perfect stream and no native handle, fell off the end, and
            // returned. Pressing play did nothing at all, forever, with the
            // position sitting on screen and no way back to the audio short of
            // reselecting the track.
            //
            // Reopened from `current`, not from `last_prepared`. The latter is
            // written by the exact route and by a completed seek and by
            // nothing else, so on a shared track it names whichever file last
            // took the exact route — a different track, quite possibly from
            // earlier in the playlist, which is what would have started
            // playing.
            let duration = self.current_duration;
            crate::mlog!(
                "seek    resuming a released sink: reopening {} at {:.2}s",
                path.display(),
                at.as_secs_f64()
            );
            self.play_seeked_async(&path, at, duration, false);
        }
    }

    /// Stop playback and drop every active claim.
    ///
    /// Both halves are required. 1.4.2 stopped the *session* but left the
    /// exclusive/native handles open and the session state saying `streaming`,
    /// so a stopped player kept showing a green diamond describing a device it
    /// was no longer sending anything to — and kept holding that device open
    /// against every other application on the machine.
    ///
    /// The user's request and policy are untouched: stopping is not a
    /// preference change.
    fn stop(&mut self) {
        self.cancel_seek_worker(); // and tell it to stop, not merely stop listening
        self.pending_seek = None; // abandon any in-flight background seek
        let ended_shared_route = self.release_sink();
        // Release, not merely idle: an exclusive stream that stays open holds
        // the endpoint.
        self.release_bp();
        self.native_close();
        self.release_upsampled();
        // A scan outliving the track it was started for is how a verdict for
        // one file reached another.
        self.retire_q31_scan();
        // Exactly once for the whole teardown. `release_sink` above already
        // advanced the route if there was a shared sink to release; a
        // bit-perfect or native route has no sink, so this is where those end.
        // Said out loud rather than left to a tap's own drop: a drop takes the
        // buffer lock without blocking and may simply miss it, and a stopped
        // player showing a live spectrum is exactly the kind of stale truth
        // this engine spends most of its teardown avoiding.
        if !ended_shared_route {
            spectrum::invalidate_live_pcm_route(&self.stereo_buf, &self.sample_buf);
        }
        self.dsd_mode = false;
        self.dsd_native = false;
        self.dsd_fallback = false;
        self.dsd_fallback_note = None;
        self.bp_base = Duration::ZERO;
        self.started_at = None;
        self.paused_elapsed = Duration::ZERO;
        self.current_duration = None;
        self.bp_state.stopped();
    }

    /// Whether playback is over, for any reason — what "stop waiting" means.
    fn is_finished(&self) -> bool {
        self.completion().is_over()
    }

/// *How* the current session ended, from whichever object owns it.
///
/// The distinction this carries is the one that was missing. Every fatal
/// path — a read error, a decode error, a dead backend, a panicked thread,
/// a driver reset — used to arrive at the UI as the same `finished` flag
/// the end of a track arrives on, because that flag's real job was "stop
/// waiting for audio". The auto-advance then treated it as "the track
/// ended" and started the next one, which under Repeat One is the *same*
/// file: a file that fails deterministically reopened forever.
fn completion(&self) -> bitperfect::Completion {
    if self.on_native_stream() {
        return self.native_completion();
    }
    if self.on_bp_stream() {
        return self
            .bp
            .as_ref()
            .map(|bp| bp.completion())
            .unwrap_or(bitperfect::Completion::Running);
    }
    // The shared decoder has no failure channel: `rodio`'s `Decoder` yields
    // `None` for a corrupt frame exactly as it does for the end of the file,
    // so an empty sink alone cannot tell "played out" from "gave up". Taken
    // as a clean end — which is what it was — a file that failed to decode
    // advanced the playlist, and under Repeat One advanced into itself.
    //
    // What is observable is how much of the track was played, and the rule
    // that draws a conclusion from it is `shared_completion`, on its own so
    // that the conclusion can be tested without an audio device.
    let Some(sink) = self.sink.as_ref() else {
        return bitperfect::Completion::Running;
    };
    // A dead output never drains the sink, so without this the track ran
    // forever: the clock past the end, the playlist stuck, and every seek
    // waiting on an audio thread that was gone.
    if self.shared_output_dead() {
        return bitperfect::Completion::Failed {
            reason: bitperfect::fault::BACKEND_DEAD,
            generation: self.bp_state.generation,
        };
    }
    shared_completion(
        sink.empty(),
        !(self.started_at.is_none() && self.paused_elapsed == Duration::ZERO),
        self.elapsed(),
        self.current_duration,
        self.bp_state.generation,
    )
}
    /// The native-DSD backend's terminal state, or `Running` without one.
    #[allow(unreachable_code)]
    fn native_completion(&self) -> bitperfect::Completion {
        #[cfg(all(windows, feature = "asio-dsd"))]
        if let Some(a) = &self.asio {
            return a.completion();
        }
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        if let Some(a) = &self.alsa {
            return a.completion();
        }
        bitperfect::Completion::Running
    }

    fn elapsed(&self) -> Duration {
        if self.on_native_stream() {
            return self.bp_base + self.native_played().saturating_sub(self.bp_played_at_track_start);
        }
        if self.on_bp_stream() && let Some(ref bp) = self.bp {
            // Sample-accurate: frames delivered to the device, less the frames
            // that belonged to earlier gapless tracks in this session.
            return self.bp_base + bp.played().saturating_sub(self.bp_played_at_track_start);
        }
        if let Some(clock) = &self.download_clock {
            return clock.elapsed();
        }
        let running = self.started_at.map(|t| t.elapsed()).unwrap_or(Duration::ZERO);
        self.paused_elapsed + running.mul_f32(self.shared_tempo())
    }

    /// End playback because the session failed.
    ///
    /// Every handle is released — a failed session holds nothing useful, and
    /// an exclusive handle left open is one no other application can take
    /// either — but the *reason* is kept. `stop()` would clear it, and an idle
    /// player with no account of why it is idle is the state this whole
    /// distinction exists to avoid.
    fn halt(&mut self, reason: u8) {
        self.cancel_seek_worker();
        self.pending_seek = None;
        let ended_shared_route = self.release_sink();
        if let Some(r) = bitperfect::fault::to_reason(reason) {
            self.bp_state.halted(r);
        }
        self.release_bp();
        self.native_close();
        self.retire_q31_scan();
        // Exactly once for the whole teardown. `release_sink` above already
        // advanced the route if there was a shared sink to release; a
        // bit-perfect or native route has no sink, so this is where those end.
        // Said out loud rather than left to a tap's own drop: a drop takes the
        // buffer lock without blocking and may simply miss it, and a stopped
        // player showing a live spectrum is exactly the kind of stale truth
        // this engine spends most of its teardown avoiding.
        if !ended_shared_route {
            spectrum::invalidate_live_pcm_route(&self.stereo_buf, &self.sample_buf);
        }
        self.dsd_mode = false;
        self.dsd_native = false;
        self.dsd_fallback = false;
        self.started_at = None;
        self.current_duration = None;
    }

    /// One attempt at taking a route, as a transaction.
    ///
    /// `body` may acquire anything an open acquires — a sink, an exact stream,
    /// a native session, a scan thread — and it may fail at any of the dozen
    /// places inside it that end in a `?`. What this guarantees is that if it
    /// returns an error, nothing it took survives: the transaction either
    /// commits or it undoes itself, and no caller has to remember which of the
    /// half-dozen things a particular failure might have left behind.
    ///
    /// That memory is exactly what the callers did not have. `play_index`
    /// published the typed reason and released nothing, so a DSD open that
    /// failed after the ASIO driver was loaded left the driver loaded and the
    /// endpoint held. A seek that got as far as reopening the output and then
    /// failed left the stream half-installed and the transport stuck on
    /// "verifying". Each of them was a different subset of the same six
    /// steps.
    ///
    /// `reason` maps the failure to the typed one the panel shows, so the
    /// account the listener gets is the failure's own and not
    /// `DeviceUnavailable` for everything.
    fn open_attempt<T, E>(
        &mut self,
        body: impl FnOnce(&mut Self) -> Result<T, E>,
        reason: impl FnOnce(&E) -> bitperfect::state::FailureReason,
    ) -> Result<T, E> {
        match body(self) {
            Ok(v) => Ok(v),
            Err(e) => {
                self.abort_open(reason(&e));
                Err(e)
            }
        }
    }

    /// Undo an open that got far enough to hold something.
    ///
    /// Every error path after a device or direct handle exists has to leave
    /// the same state: no audible stream, no held DAC, no scan in flight, no
    /// current track, and the typed reason on screen. Doing that in each
    /// caller is how one of them came to `?` out with audio playing at
    /// position zero and an exclusive handle still open, which is a device no
    /// other application can take and a track the listener never asked to hear
    /// from the beginning.
    ///
    /// Distinct from `halt`, which is for a session that really played and
    /// then failed: that one keeps the current track and reports an integrity
    /// reason. This is for a route that never started, so it also drops
    /// `current` — a route that never played is not what is playing.
    fn abort_open(&mut self, reason: bitperfect::state::FailureReason) {
        self.cancel_seek_worker();
        self.pending_seek = None;
        let ended_shared_route = self.release_sink();
        self.release_bp();
        self.native_close();
        self.retire_q31_scan();
        // Exactly once for the whole teardown. `release_sink` above already
        // advanced the route if there was a shared sink to release; a
        // bit-perfect or native route has no sink, so this is where those end.
        // Said out loud rather than left to a tap's own drop: a drop takes the
        // buffer lock without blocking and may simply miss it, and a stopped
        // player showing a live spectrum is exactly the kind of stale truth
        // this engine spends most of its teardown avoiding.
        if !ended_shared_route {
            spectrum::invalidate_live_pcm_route(&self.stereo_buf, &self.sample_buf);
        }
        self.dsd_mode = false;
        self.dsd_native = false;
        self.dsd_fallback = false;
        self.started_at = None;
        self.current_duration = None;
        self.current = None;
        self.bp_state.failed(reason);
    }

    /// Apply a new user volume.
    ///
    /// Refuses while the active route has no gain stage, and says so by
    /// returning `false`, so no caller can move the saved value on a route
    /// where it would have no effect.
    fn set_volume(&mut self, vol: f32) -> bool {
        if self.volume_is_locked() {
            return false;
        }
        self.volume = vol;
        self.feed_labs_volume();
        self.push_sink_volume();
        self.bp_refresh_processing();
        true
    }

    /// Sends the volume to the Sink, Labs first. With loudness compensation
    /// on, a rise is held until Labs has taken the bass boost down for it
    /// (about 30 ms; `MoosikApp::update` retries each frame): raised at once,
    /// the boost meant for the lower volume would play up to +6 dB over full
    /// scale for that long.
    fn push_sink_volume(&mut self) {
        let want = self.rodio_volume();
        self.sink_volume_held = false;
        let Some(ref sink) = self.sink else { return };
        let prior = self.shared_gain.as_ref().map_or(1.0, |g| f32::from_bits(g.load(std::sync::atomic::Ordering::Relaxed)));
        if want > sink.volume() * prior && !sink.empty() && !self.labs.comp_ready_for(20.0 * want.log10()) {
            self.sink_volume_held = true;
            return;
        }
        sink.set_volume(self.volume);
        if let Some(gain) = &self.shared_gain {
            gain.store(self.replay_gain.to_bits(), std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether the volume control has anything to act on right now.
    ///
    /// One predicate, derived from the session state, shared by the slider,
    /// the keyboard, the media keys and anything added later. 1.4.2 disabled
    /// only the slider, so ArrowUp/ArrowDown still overwrote the saved volume
    /// while an exact route was open — the value was gone by the time normal
    /// playback resumed.
    fn volume_is_locked(&self) -> bool {
        self.bp_state.volume_locked()
    }

    /// Set the ReplayGain factor (linear) and apply it live to the rodio sink.
    fn set_replay_gain(&mut self, gain: f32) {
        self.replay_gain = gain;
        self.feed_labs_volume();
        self.push_sink_volume();
        // The panel describes the processing chain that is running now, so it
        // changes in the same operation the audio does.
        self.bp_refresh_processing();
    }

    /// Upsampled output: a song that needs the device at another rate cannot
    /// follow gaplessly; it starts on its own once this one ends.
    fn same_output_rate(&self, from: u32) -> Result<(), String> {
        match self.up_out_wanted() {
            Some(o) if upsample::play::output_rate(from, o, &self.up_rates) != self.upsampled_rate() =>
                Err("the next song needs the device at another rate".into()),
            _ => Ok(()),
        }
    }

    /// Append `path` to the current rodio sink for gapless continuation — rodio
    /// plays queued sources back-to-back with no gap. Decoding is lazy, but the
    /// decoder is opened here so the hand-off never underruns. A DSD `path`
    /// is appended as its decimated-PCM fallback source (used when the current
    /// session is already on the rodio path — e.g. DSD fallback → DSD).
    fn append_next(&mut self, path: &Path, replay_gain: f32) -> Result<(), String> {
        let gain = Arc::new(std::sync::atomic::AtomicU32::new(replay_gain.to_bits()));
        use bitperfect::state::TransformDescription;
        let source = self.queued_source_for(path);
        let sink = self.sink.as_ref().ok_or("no sink")?;
        // The one sentence that is true of every track on this route,
        // whatever else is or is not known about it.
        const MIXER: &str = "the shared mixer: the volume control, the equaliser and \
                             ReplayGain are all in the path, and the samples are \
                             converted to float before the OS mixes them";
        if dsd::is_dsd_path(path) {
            let mut src = self.open_fallback_pcm(path)?;
            // The rate the decimator actually produced, not the one that was
            // asked for.
            let pcm_rate = src.out_rate();
            self.same_output_rate(pcm_rate)?;
            // Continue the previous DSD file's decimator, so the join is the
            // PCM of the two files' DSD decoded as one stream. Anything that
            // does not match (rate, channels, decimation, a seek, a file too
            // short to replay) leaves `src` exactly as opened.
            let carried = self.dsd_tail.as_ref().is_some_and(|(prev, cont, _)| {
                dsd::open_reader(prev).is_ok_and(|r| src.continue_from(r, cont))
            });
            let tail = src.continuity();
            let tapped = SpectrumSource::new(
                DsdRodioSource(src), self.sample_buf.clone(), self.stereo_buf.clone());
            if let Some(ref eq) = self.eq {
                self.shared_append(&sink, self.processed(tapped.convert_samples::<f32>(), eq, path.as_ref()), true, &gain);
            } else if self.upsample.is_some() {
                self.shared_append(&sink, tapped.convert_samples::<f32>(), true, &gain);
            } else {
                    self.drop_up_link();
                sink.append_with_replay_gain(tapped, gain.clone());
            }
            self.queued_next = Some(QueuedShared {
                path: path.to_path_buf(),
                source,
                transform: TransformDescription::DsdDecimated { pcm_rate },
                reason: format!("decimated to {pcm_rate} Hz PCM, then {MIXER}"),
            });
            self.next_download_clock = None;
            self.shared_next_gain = Some(gain);
            self.dsd_tail = Some((path.to_path_buf(), tail, carried));
            return Ok(());
        }
        let decoder = youtube::stream::Playback::open(path, Duration::ZERO)?;
        let clock = DownloadClock::for_source(&decoder, Duration::ZERO);
        self.same_output_rate(decoder.sample_rate())?;
        let tapped = SpectrumSource::new(decoder, self.sample_buf.clone(), self.stereo_buf.clone());
        if let Some(ref eq) = self.eq {
            self.shared_append(&sink, self.processed(tapped.convert_samples::<f32>(), eq, path.as_ref()), true, &gain);
        } else if self.upsample.is_some() {
            self.shared_append(&sink, tapped.convert_samples::<f32>(), true, &gain);
        } else {
            self.drop_up_link();
            sink.append_with_replay_gain(tapped, gain.clone());
        }
        // Held until the device crosses into it. The shared route has no
        // frame-exact boundary to report, so the queue is where the
        // successor's identity has to live: without it the panel went on
        // describing the previous file — its format, its transform, its
        // fidelity — for the whole of the next track.
        let reason = match &source {
            Some(_) => MIXER.to_string(),
            // Unknown is said out loud rather than left to be inferred from a
            // missing source.
            None => format!("{MIXER}; and this build cannot read the container, so what \
                             the file is could not be established"),
        };
        // A PCM successor ends the DSD chain.
        self.dsd_tail = None;
        self.queued_next = Some(QueuedShared {
            path: path.to_path_buf(),
            source,
            transform: TransformDescription::Identity,
            reason,
        });
        self.next_download_clock = clock;
        self.shared_next_gain = Some(gain);
        Ok(())
    }

    /// What a file played through the shared mixer actually is.
    ///
    /// The exact route's answer if it has one for this file, otherwise the
    /// container's — and `None` if neither can say. `None` is a real answer:
    /// the panel has a word for an unknown source, and it is the truth.
    ///
    /// What it must never be is the *mixer's* format. `rodio` converts
    /// everything to 32-bit float, and the fallback arm here published
    /// exactly that, at the sink's channel count, for any track the exact
    /// route had not already prepared. A 24-bit FLAC the DAC had refused was
    /// then described to the listener as a float source: a specific claim
    /// about the recording, read off the playback path, and wrong.
    fn shared_source_for(&self, path: &Path) -> Option<bitperfect::state::MediaSource> {
        match self.last_prepared.as_ref() {
            Some((p, src)) if p == path => Some(bitperfect::state::MediaSource::pcm(*src)),
            _ => self.queued_source_for(path),
        }
    }

    /// What the next shared-route track actually is, as far as can be told
    /// without opening a second decoder for it.
    ///
    /// `prepare` reads the container's own header, which is the answer worth
    /// having. If it will not — a format symphonia declines, a file that has
    /// moved — the identity is left unknown rather than guessed, and the
    /// rollover below leaves the previous one alone rather than replacing a
    /// true description with a fabricated one.
    /// What the next shared-route track actually is, as far as can be told
    /// without opening a second decoder for it.
    ///
    /// A `MediaSource`, not a `SourceFormat`. The distinction is the whole
    /// point on this route: a DSD file played through the decimating fallback
    /// *is* a DSD source, and describing it by the PCM format the fallback
    /// produces would report the carrier as the recording. `prepare` cannot
    /// read a DSD container at all, so the previous version returned `None`
    /// for every one of them.
    fn queued_source_for(&self, path: &Path) -> Option<bitperfect::state::MediaSource> {
        if dsd::is_dsd_path(path) {
            return dsd::parse_file(path).ok().map(|i| {
                bitperfect::state::MediaSource::dsd(
                    bitperfect::format::SourceFormat {
                        kind: bitperfect::format::PcmKind::Integer { valid_bits: 1 },
                        sample_rate: i.sample_rate,
                        channels: i.channels as u16,
                        layout: bitperfect::format::ChannelLayout(i.layout.unwrap_or(0)),
                    },
                    i.rate_label(),
                )
            });
        }
        bitperfect::prepare(path, Duration::ZERO)
            .ok()
            .map(|p| bitperfect::state::MediaSource::pcm(p.source))
    }

    /// Promote the queued shared-route track to being the one playing.
    ///
    /// Called at the audible boundary, by the same rollover that moves the
    /// title and the spectrum.
    fn roll_shared_source(&mut self) {
        let Some(QueuedShared { path, source, transform, reason }) =
            self.queued_next.take()
        else {
            return;
        };
        if let Some(gain) = self.shared_next_gain.take() {
            self.replay_gain = f32::from_bits(gain.load(std::sync::atomic::Ordering::Relaxed));
            self.shared_gain = Some(gain);
            self.feed_labs_volume();
        }
        if let Some(clock) = self.download_clock.take() {
            clock.log_underruns();
        }
        self.download_clock = self.next_download_clock.take();
        // The track has changed whether or not its identity is known.
        self.note_current(&path, source.clone(), Duration::ZERO);

        match source {
            Some(media) => {
                // `last_prepared` is only ever consulted as a PCM identity,
                // so a DSD file on the fallback does not belong in it: the
                // carrier it is decimated to is not the recording.
                if media.dsd_label.is_none() {
                    self.last_prepared = Some((path, media.format));
                } else {
                    self.last_prepared = None;
                }
                self.bp_state.set_source(media);
            }
            // Unknown replaces the old truth rather than leaving it standing.
            //
            // Returning early here left the *previous* track's source, format
            // and transform on the panel for the whole of a track nothing
            // could describe — which is worse than saying nothing, because it
            // is a specific claim about the wrong file.
            None => {
                self.last_prepared = None;
                self.bp_state.clear_source();
            }
        }

        // The route did not change — it is the same sink — so playback stays
        // Processed across the rollover, in every case and without asking.
        //
        // It asked `fidelity_for`, which decides whether a *device* route
        // preserved the samples, and on this route the answer is known in
        // advance: it did not. A track whose channel layout could not be
        // checked came back `Unverified` — the badge that means nothing
        // Moosik did altered the audio — of a path that converts to float and
        // applies the volume slider, the equaliser and ReplayGain. A DSD file
        // on the decimating fallback came back `Identity`, of a path that had
        // just resampled it.
        //
        // The transform and the reason were decided in `append_next`, by the
        // code that knew which of the two it had appended, and they are
        // applied here unchanged.
        let fidelity = bitperfect::state::Fidelity::Processed {
            transform: transform.clone(),
            reason,
        };
        let mut processing = self.shared_processing();
        // Both records, not one. `Fidelity` carries the transform for the
        // badge and `ProcessingState` carries it for the panel's own account
        // of what is in the path — and the rollover set only the first, so a
        // DSD file that had just been decimated onto the mixer described its
        // processing as an identity transform on the surface that exists to
        // list what is being done to the audio.
        processing.transform = transform;
        self.bp_state.roll_over(fidelity, processing);
    }

    /// Roll the normal-mode (wall-clock) position onto the next gapless track:
    /// carry any overflow past the old duration into the new track's elapsed.
    fn roll_normal_position(&mut self, next_duration: Option<Duration>) {
        // Read off the tap where it could be; otherwise the clock past the
        // declared length, which drifts by whatever the tag is out by.
        let over = self.handoff_at.take()
            .unwrap_or_else(|| self.elapsed().saturating_sub(self.current_duration.unwrap_or(Duration::ZERO)));
        self.paused_elapsed = over;
        self.started_at = Some(Instant::now());
        self.current_duration = next_duration;
    }

    /// Seek to `target`.
    ///
    /// Bit-perfect path: symphonia container-level seek on a fresh decode
    /// session — no decode-and-discard, fast even at 192 kHz.
    ///
    /// Normal mode, preferred path: `Sink::try_seek` — works for WAV and any
    /// format whose symphonia reader can seek without the byte-length hint (e.g. MP3).
    ///
    /// Normal mode, fallback path: stop sink, reopen file, consume N samples to
    /// reach `target`.  Handles FLAC, where symphonia 0.5.5 returns `Unseekable`
    /// because rodio's `ReadSeekSource::byte_len()` always returns `None`.
    /// Seek, and report where playback actually ended up.
    ///
    /// It returned `Ok(())` and the caller then moved the spectrum and the
    /// seek bar to the position it had *asked* for. On the bit-perfect path
    /// that is already known to be wrong — `Prepared::seeked_to` is the frame
    /// the container actually reached, and a FLAC without a seek table can
    /// land seconds away — so the display and the audio disagreed with nothing
    /// anywhere reporting it.
    fn seek_to(&mut self, path: &Path, target: Duration) -> Result<Duration, String> {
        if self.on_bp_stream() {
            // The pause intent is read *before* the reopen and handed to it,
            // rather than read before and re-applied after. Re-applying it
            // afterwards is a pause that arrives one statement — one buffer —
            // late, which on an exclusive device is audible: a listener who
            // paused and then dragged the seek bar heard the new position
            // start playing before it stopped again.
            let opening = Opening {
                at: target,
                paused: if self.dsd_native {
                    self.native_is_paused()
                } else {
                    self.bp.as_ref().map(|bp| bp.is_paused()).unwrap_or(false)
                },
            };
            // All three device routes reopen the output, so all three can
            // fail with a handle already taken — and all three used to return
            // the error and leave it taken, with `bp_state` still on the
            // "verifying" transport the reopen had set.
            //
            // Each keeps its own kind of failure. A native backend that will
            // not open is a backend failure; DoP and PCM already carry typed
            // reasons of their own and are not rewritten here.
            let result = self.open_attempt(
                |e| {
                    if e.dsd_native {
                        e.start_native(path, opening)
                            .map_err(bitperfect::OpenError::backend)
                    } else if e.dsd_mode {
                        e.start_dop(path, opening)
                    } else {
                        e.start_bp(path, opening)
                    }
                },
                |e| e.to_reason(),
            );
            // Returned rather than logged and swallowed: the callers update
            // the spectrum and the seek bar, and used to do so even when the
            // decoder never moved.
            if let Err(e) = result {
                let why = e.to_string();
                crate::mlog!("seek: {why}");
                return Err(why);
            }
            if opening.paused {
                self.started_at = None;
            } else {
                self.started_at = Some(Instant::now());
            }
            // `start_bp`/`start_dop` set `bp_base` from the container's own
            // answer. Overwriting it with the request here is what put the
            // requested position on the seek bar while the decoder sat
            // somewhere else.
            let landed = self.bp_base;
            self.paused_elapsed = landed;
            return Ok(landed);
        }

        // While a slow seek (or an async restart) is in flight there is no
        // sink, and the pause intent lives only in `pending_seek` — `pause()`
        // and `resume()` write it there. Reading only the sink lost it: a
        // second seek before the first landed started the music under a
        // Paused transport. With neither, nothing is playing (a released
        // sink after a failed seek), and a seek does not start playback.
        let was_paused = match (&self.pending_seek, &self.sink) {
            (Some(ps), _) => ps.was_paused,
            (None, Some(s)) => s.is_paused(),
            (None, None) => true,
        };

        // --- Fast path: in-place seek via Sink::try_seek ---
        // Not on a stream still downloading: the container seek runs on the
        // audio thread and its read waits there for the bytes to arrive —
        // seconds on a slow connection, with the UI waiting on it too. The
        // worker below waits instead, and gives up when superseded.
        let fast_ok = self.download_clock.is_none() && !crate::youtube::stream::downloading(path)
            && self.sink.as_ref().is_some_and(|sink| sink.try_seek(target).is_ok());

        if fast_ok {
            if let Some(ref _sink) = self.sink {
                self.paused_elapsed = target;
                if was_paused { self.started_at = None; }
                else { self.started_at = Some(Instant::now()); }
            }
            // `Sink::try_seek` reports success and nothing else — there is no
            // actual position to be had from it. The request is the only
            // answer available on this path, and saying so here is the point:
            // it is not evidence of where the decoder is, it is the absence of
            // any.
            return Ok(target);
        }

        // --- DSD fallback: rebuild in place (byte-addressable, instant) ---
        // Normally unreachable — try_seek forwards to the DSD source and the
        // fast path succeeds — but if it ever fails, the rodio-Decoder slow
        // path below can't open a DSD file, so rebuild the sink directly.
        if self.dsd_fallback {
            let from = self.elapsed();
            self.release_sink();
            match self.open_attempt(
                |e| {
                    e.start_dsd_fallback(
                        path,
                        Opening {
                            at: target,
                            paused: was_paused,
                        },
                    )
                },
                // A rebuild can fail for reasons that are not the seek's: the
                // file has gone, the decimator will not open it, the mixer has
                // no output. Mapping all of them to `Seek` told the listener
                // the container refused a position when the file was missing.
                |e| dsd_rebuild_reason(e),
            ) {
                Ok(()) => {
                    self.paused_elapsed = target;
                    if was_paused {
                        if let Some(ref s) = self.sink { s.pause(); }
                        self.started_at = None;
                    } else {
                        self.started_at = Some(Instant::now());
                    }
                }
                // Reported as a failure, because it is one.
                //
                // This returned `Ok(self.elapsed())` — a rebuild that could
                // not happen, described to the caller as a seek that landed
                // wherever playback had stopped. The seek bar moved there, the
                // spectrum followed, and the only sign that nothing was
                // playing was that nothing was playing. `open_attempt` above
                // has already released everything; what is left is to say so.
                Err(e) => {
                    let _ = from;
                    return Err(e);
                }
            }
            return Ok(target);
        }

        // --- Slow path: reopen + skip samples, ON A BACKGROUND THREAD ---
        // FLAC seeks decode-and-discard every sample up to `target`; deep into a
        // hi-res file that is tens of millions of samples. Doing it here would
        // freeze the UI for seconds ("not responding"), so we hand it to a
        // worker and install the resulting decoder when it's ready (poll_pending_seek).
        let from = self.elapsed();
        self.release_sink();
        // drops any prior receiver
        let cancel = self.new_seek_cancel();
        let rx = match Self::spawn_seek_worker(path, target, cancel) {
            Ok(rx) => rx,
            Err(e) => {
                // Same correction as the rebuild above: a seek that never
                // started is not a seek that landed. `abandon_seek` puts the
                // engine back where playback actually was — nothing was taken
                // here, so there is nothing to release — and the caller is
                // told.
                let why = e.describe();
                self.abandon_seek(from, e);
                return Err(why);
            }
        };

        // Reflect the target position immediately; time is frozen until the
        // seek lands (started_at = None), and is_finished() returns false while
        // a seek is pending, so no spurious auto-advance. `from` is kept so
        // that a seek which does not land can put the engine back.
        self.pending_seek = Some(PendingSeek {
            rx,
            was_paused,
            path: path.to_path_buf(),
            from,
            // The display below is moved to the request, so the request is
            // what is provisional until something lands.
            provisional: Some(target),
        });
        self.paused_elapsed = target;
        self.started_at = None;
        // Nothing has landed yet — the worker is still decoding. The caller
        // gets the target as a provisional position and `SeekOutcome::Landed`
        // corrects it, which is the one path that knows.
        Ok(target)
    }

    /// Put the engine back somewhere coherent after a seek that will not land,
    /// and park the reason for the tick to collect.
    ///
    /// Every failing seek path used to stop here in a different half-state: no
    /// sink, the clock frozen, and the position showing wherever the slider
    /// had been dragged to — a place nothing was playing from and nothing ever
    /// would. The listener saw silence and a moved slider, which is what a
    /// successful seek into a quiet passage looks like.
    fn abandon_seek(&mut self, from: Duration, why: SeekError) {
        self.cancel_seek_worker();
        self.pending_seek = None;
        // The track is still the track. Only the position moves back — to
        // where playback actually was, which is what `resume` will reopen at.
        if let Some(c) = self.current.as_mut() {
            c.at = from;
        }
        self.release_sink();
        // Back where playback actually was, stopped, with the clock consistent
        // with that position.
        self.paused_elapsed = from;
        self.started_at = None;
        // And the shared route is no longer running anything. Leaving
        // `bp_state` describing an open shared session was the last piece of
        // the half-state: the panel went on naming a transport, a fidelity and
        // a source for audio that had been stopped, so every surface agreed
        // that a track was playing except the speakers.
        if !self.on_bp_stream() && !self.on_native_stream() {
            // Stopped, not faulted: nothing is playing, and the reason travels
            // separately to the tick that reports it. Saying so retires the
            // generation too, so a scan or a fault still in flight from the
            // session this seek destroyed cannot land on whatever comes next.
            self.bp_state.stopped();
        } else if matches!(self.bp_state.transport, bitperfect::Transport::Opening) {
            // A reopen that got as far as `begin_open` and then failed.
            //
            // It stayed `Opening` — "Verifying output…" — for the rest of the
            // session, because the handle it had been about to replace was
            // still there and the branch above only fires when nothing is
            // held. Nothing was ever going to arrive to replace it. The typed
            // reason from the seek is published instead, so the panel says
            // what happened rather than that it is still thinking about it.
            self.bp_state.failed(why.to_reason());
        }
        self.seek_failure = Some(why);
    }

    /// Spawn the background decode-and-skip worker for a normal-mode seek to
    /// `target`: open the file, build a rodio decoder, discard samples up to
    /// `target`, and hand the positioned decoder back over the channel. Every
    /// bit of decode cost lives on this thread, never the UI thread.
    fn spawn_seek_worker(
        path: &Path,
        target: Duration,
        cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<std::sync::mpsc::Receiver<Result<SeekLanding, SeekError>>, SeekError> {
        let (tx, rx) = std::sync::mpsc::channel();
        let path_c = path.to_path_buf();
        std::thread::Builder::new()
            .name("rodio-seek".into())
            .spawn(move || {
                let seeked = (|| -> Result<SeekLanding, SeekError> {
                    // A download still arriving is waited for here, off every
                    // thread that matters, and the wait ends when this seek is
                    // superseded. A local file reads exactly as `open` does.
                    let stop = std::sync::Arc::clone(&cancel);
                    let file = crate::youtube::stream::open_until(&path_c, move || {
                        stop.load(std::sync::atomic::Ordering::Relaxed)
                    })
                        .map_err(|e| SeekError::Open(e.to_string()))?;
                    let growing = file.is_growing();
                    let mut decoder = Decoder::new(BufReader::new(file))
                        .map_err(|e| SeekError::Decode(e.to_string()))?;
                    let rate = decoder.sample_rate();
                    let channels = decoder.channels();
                    let ch = channels.max(1) as u64;
                    // Whole frames, and the frame count first.
                    //
                    // The skip was computed straight in samples —
                    // `target * rate * channels`, truncated — so on stereo it
                    // was as likely as not to be odd. An odd number of samples
                    // discarded leaves the decoder standing on a right-channel
                    // sample, and every frame after the seek is assembled from
                    // the right of one frame and the left of the next: the
                    // channels swap, for the rest of the track, silently.
                    let frames = (target.as_secs_f64() * rate.max(1) as f64).floor() as u64;
                    let samples = frames * ch;
                    let mut n = 0u64;
                    while n < samples {
                        // Checked inside the discard loop, because that loop is
                        // the whole cost: a deep seek into a hi-res FLAC decodes
                        // and throws away tens of millions of samples, and a
                        // worker whose seek has already been superseded went on
                        // doing it — a core, for seconds, for a position nobody
                        // is waiting for. Every 4096 samples, so the atomic is
                        // not in the inner cost.
                        if n.is_multiple_of(4096)
                            && cancel.load(std::sync::atomic::Ordering::Relaxed)
                        {
                            return Err(SeekError::Cancelled);
                        }
                        if decoder.next().is_none() {
                            // The file ended before the target did. Returning
                            // the decoder anyway handed back something sitting
                            // at EOF while the caller published the position it
                            // had asked for.
                            //
                            // Reported at the last *whole* frame: a file that
                            // ends mid-frame has no position at the fragment.
                            let landed = frame_time(n / ch, rate);
                            return Err(SeekError::PastEnd { landed });
                        }
                        n += 1;
                    }
                    let decoder = youtube::stream::Playback::new(decoder, growing.then(|| cancel.clone()))
                        .map_err(|e| SeekError::Spawn(e.to_string()))?;
                    Ok(SeekLanding {
                        // Every sample the worker discarded is a sample the
                        // decoder is now past, so this is where it is — not
                        // where it was asked to be.
                        landed: frame_time(frames, rate),
                        source: bitperfect::format::SourceFormat {
                            // `rodio` hands back `f32` whatever the container
                            // held; that is what this decoder produces, and
                            // claiming the container's own format for it would
                            // describe a route that does not exist.
                            kind: bitperfect::format::PcmKind::Float32,
                            sample_rate: rate,
                            channels,
                            layout: bitperfect::format::ChannelLayout::UNSPECIFIED,
                        },
                        decoder,
                    })
                })();
                let _ = tx.send(seeked);
            })
            // `.ok()` discarded this, and a thread that never started left a
            // receiver that disconnects — reported, eventually, as a worker
            // that "ended without a result", which is not what happened.
            .map_err(|e| SeekError::Spawn(e.to_string()))?;
        Ok(rx)
    }

    /// Begin normal-mode playback of `path` positioned at `target`, doing the
    /// open + decode-skip entirely on the worker thread (poll_pending_seek
    /// installs the sink when it lands). No audio is emitted from position 0 and
    /// the UI never blocks — used by the bit-perfect toggle-off restart, where
    /// `target` can be deep into a hi-res file.
    fn play_seeked_async(
        &mut self,
        path: &Path,
        target: Duration,
        duration: Option<Duration>,
        was_paused: bool,
    ) {
        self.stop(); // release any bp stream/session and supersede a pending seek
        self.current_duration = duration;
        // DSD can't go through the rodio-Decoder seek worker; its fallback
        // source seeks instantly, so build it synchronously at the position.
        if dsd::is_dsd_path(path) {
            // Typed like every other seek. The failure used to be discarded by
            // an `if ... .is_ok()` with no `else`: the player went silent at
            // the old position with nothing said and nothing published, which
            // is indistinguishable from a seek that worked into silence.
            // The pause intent goes *into* the rebuild: a sink is paused
            // before its source is appended or not at all, because appending
            // is when it starts.
            match self.start_dsd_fallback(
                path,
                Opening {
                    at: target,
                    paused: was_paused,
                },
            ) {
                Ok(()) => {
                    self.dsd_fallback = true;
                    self.paused_elapsed = target;
                    if was_paused {
                        self.started_at = None;
                    } else {
                        self.started_at = Some(Instant::now());
                    }
                    // Published only now, on the path that actually installed
                    // a sink.
                    self.bp_note_processed(
                        None,
                        bitperfect::state::TransformDescription::DsdDecimated {
                            pcm_rate: self.last_sample_rate,
                        },
                        "the DSD route was unavailable for this seek");
                }
                Err(e) => self.abandon_seek(Duration::ZERO, SeekError::Dsd(e)),
            }
            return;
        }
        let cancel = self.new_seek_cancel();
        let rx = match Self::spawn_seek_worker(path, target, cancel) {
            Ok(rx) => rx,
            Err(e) => {
                self.abandon_seek(Duration::ZERO, e);
                return;
            }
        };
        self.pending_seek = Some(PendingSeek {
            rx,
            was_paused,
            path: path.to_path_buf(),
            // `stop()` above already released the previous track, so there is
            // no earlier position to return to: a failure here leaves the
            // engine stopped at the beginning, which is coherent.
            from: Duration::ZERO,
            provisional: Some(target),
        });
        self.paused_elapsed = target;
        self.started_at = None;
    }

    /// True while a background seek is decoding — the UI must keep ticking so
    /// poll_pending_seek() runs and installs the result.
    fn is_seeking(&self) -> bool { self.pending_seek.is_some() }

    /// Record what is playing, on whatever route.
    ///
    /// Called by every start. There is one of these rather than a flag per
    /// route because "which file is playing" is one question, and answering it
    /// from `last_prepared` — which only some routes write — is how `resume`
    /// came to reopen a track the listener had moved on from.
    fn note_current(
        &mut self,
        path: &Path,
        source: Option<bitperfect::state::MediaSource>,
        at: Duration,
    ) {
        self.current = Some(CurrentTrack {
            path: path.to_path_buf(),
            source,
            at,
        });
    }

    /// The track that is playing, if any.
    fn current_track(&self) -> Option<&CurrentTrack> {
        self.current.as_ref()
    }

    /// What `resume` would reopen, when there is nothing left to un-pause.
    ///
    /// A function rather than an expression inside `resume` because it is the
    /// decision worth testing and `resume` itself ends in
    /// `play_seeked_async`, which needs an output device. This is the part
    /// that was wrong: it read `last_prepared`, which the exact route and a
    /// completed seek write and nothing else does, so on a shared track it
    /// named whichever file last took the exact route.
    fn resume_target(&self) -> Option<(PathBuf, Duration)> {
        self.current
            .as_ref()
            .map(|c| (c.path.clone(), c.at))
    }

    /// Poll the background rodio seek; when the seeked decoder arrives, wire it
    /// into a fresh sink. Cheap — call every frame.
    ///
    /// Returns what happened, so the caller can say so. Every failure used to
    /// be a bare `return` or a silent `self.pending_seek = None`: a device
    /// that would not open left the pending seek in place and the poll retried
    /// it every frame forever, and a container that refused the seek cleared
    /// it with no message and no state — the player simply stopped, mid-track,
    /// with the old position still on the slider.
    ///
    /// Session state is published **only** on the path that actually installed
    /// a sink. Publishing it earlier described a shared, processed route that
    /// did not exist yet.
    fn poll_pending_seek(&mut self) -> SeekOutcome {
        // A synchronous failure parked by `play_seeked_async` is reported
        // through the same channel as an asynchronous one, so the caller has
        // one thing to handle rather than two.
        if let Some(why) = self.seek_failure.take() {
            return SeekOutcome::Failed(why);
        }
        let Some(ps) = self.pending_seek.as_ref() else {
            return SeekOutcome::Idle;
        };
        let provisional = ps.provisional;
        let received = match ps.rx.try_recv() {
            Ok(r) => r,
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                return match provisional {
                    Some(at) => SeekOutcome::Provisional(at),
                    None => SeekOutcome::Working,
                };
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Err(SeekError::WorkerLost),
        };
        let PendingSeek { was_paused, path, from, .. } = self.pending_seek.take().unwrap();
        let landing = match received {
            Ok(l) => l,
            Err(e) => {
                self.abandon_seek(from, e.clone());
                // Taken straight back out: the tick is asking now, and parking
                // it would report the same failure a frame later as well.
                self.seek_failure = None;
                return SeekOutcome::Failed(e);
            }
        };

        // Nothing below is committed to the engine until the sink exists. The
        // device is the last thing that can refuse, so it is the last thing
        // asked — and if it refuses, the engine goes back rather than sitting
        // at a position with no audio behind it.
        #[cfg(test)]
        let idle = self.idle_output.then(|| Sink::new_idle().0);
        #[cfg(not(test))]
        let idle: Option<Sink> = None;
        let sink = match idle {
            Some(s) => s,
            None => {
                // The song's rate: upsampled output may need the device at another
                // rate than is open (a restart after the output was switched).
                let handle = match self.rodio_handle_for(Some(landing.decoder.sample_rate())) {
                    Ok(h) => h,
                    Err(e) => {
                        self.abandon_seek(from, SeekError::Output(e.clone()));
                        self.seek_failure = None;
                        return SeekOutcome::Failed(SeekError::Output(e));
                    }
                };
                match Sink::try_new(&handle) {
                    Ok(s) => s,
                    Err(e) => {
                        let e = SeekError::Output(e.to_string());
                        self.abandon_seek(from, e.clone());
                        self.seek_failure = None;
                        return SeekOutcome::Failed(e);
                    }
                }
            }
        };
        let SeekLanding { decoder, landed, source } = landing;
        self.download_clock = DownloadClock::for_source(&decoder, landed);
        // What the *file* is, not what `rodio` hands back.
        //
        // The worker reports `Float32` because that is what its decoder
        // produces, whatever the container held — so publishing it described
        // every seeked track as a 32-bit float source. A 16-bit FLAC became a
        // float file by being seeked within.
        //
        // `current` is asked first because it is the authoritative record of
        // what is playing and is written by every route; `last_prepared` only
        // by the exact one. The worker's own answer is the last resort, for a
        // file nothing has been able to describe.
        let known_media = self
            .current_track()
            .filter(|c| c.path == path)
            .and_then(|c| c.source.clone());
        let source = match (&known_media, self.last_prepared.as_ref()) {
            (Some(m), _) => m.format,
            (None, Some((known, prepared))) if *known == path => *prepared,
            _ => source,
        };
        let media = known_media
            .unwrap_or_else(|| bitperfect::state::MediaSource::pcm(source));
        // Before the append, because appending is when a `rodio` sink starts.
        //
        // This paused *after* it, which is a buffer of the new position played
        // to a listener who had paused before dragging the bar — and on this
        // path the buffer is whatever `rodio` had already pulled, so the
        // amount is not even bounded by anything the player chooses.
        if was_paused {
            sink.pause();
        }
        let gain = self.prepare_shared_gain(&sink);
        let tapped = SpectrumSource::new(
            decoder,
            self.sample_buf.clone(),
            self.stereo_buf.clone(),
        );
        if let Some(ref eq) = self.eq {
            self.shared_append(&sink, self.processed(tapped.convert_samples::<f32>(), eq, path.as_ref()), false, &gain);
        } else if self.upsample.is_some() {
            self.shared_append(&sink, tapped.convert_samples::<f32>(), false, &gain);
        } else {
            self.drop_up_link();
            sink.append_with_replay_gain(tapped, gain.clone());
        }
        if was_paused {
            self.started_at = None;
        } else {
            self.started_at = Some(Instant::now());
        }
        // Where the decoder is, not where the slider was dragged to.
        self.paused_elapsed = landed;
        self.last_sample_rate = source.sample_rate;
        self.sink = Some(sink);
        self.last_prepared = Some((path.clone(), source));
        self.note_current(&path, Some(media.clone()), landed);

        // Now, and not before: there is a shared route, and it is processed.
        self.bp_note_processed(
            Some(media),
            bitperfect::state::TransformDescription::Identity,
            "seeked through the shared mixer",
        );
        SeekOutcome::Landed(landed)
    }
}

// ---------------------------------------------------------------------------
// App state
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum PlayState { Stopped, Playing, Paused }

#[derive(PartialEq, Clone, Copy, Serialize, Deserialize)]
enum LoopMode { Sequential, RepeatAll, RepeatOne }

/// How far short of its declared length a shared track may end before the
/// shortfall is treated as a decode failure rather than as the end of the
/// track.
///
/// Generous on purpose. Durations come from tags and container headers and are
/// routinely a little wrong; what this is for is a decode that stopped in the
/// middle, not the last fraction of a second.
const SHARED_SHORTFALL_TOLERANCE: Duration = Duration::from_secs(3);

/// Whether the value-exact label may be applied.
///
/// Four conditions, and the fourth is not about the conversion at all. Pulled
/// out because it is the rule that matters and it was welded to an open
/// `BpStream`, which needs a device: the interesting cases could not be
/// written down.
///
/// * `scan_says` — a complete decode of the track found every sample on the
///   Q1.31 lattice. Can be stale: the file may have been rewritten under it.
/// * `observed_clean` — the running conversion has not had to round one. Can
///   only speak for what has played.
/// * `on_the_route` — this is the integer conversion. On any other route the
///   question does not arise.
/// * `already_narrowed` — the source is 64-bit float, so its numbers were
///   changed before either of the first two saw them. Value-exact means "the
///   representation changed and no number did"; of a source narrowed to `f32`
///   in the decoder that is false however clean the lattice looks afterwards.
fn value_exact_allowed(
    scan_says: bool,
    observed_clean: bool,
    on_the_route: bool,
    already_narrowed: bool,
) -> bool {
    scan_says && observed_clean && on_the_route && !already_narrowed
}

/// How a shared-mixer track ended, from the only three things anyone can see:
/// whether the sink has run dry, whether it ever started, and how much played.
///
/// Separated from `Engine::completion` because the interesting part is the
/// rule, and the rule is untestable while it is welded to a `rodio::Sink` —
/// which needs an output device that a test machine may not have. Everything
/// here is a value.
///
/// The failure this returns is `SHARED_ENDED_EARLY`, which is what was
/// observed. It was `SOURCE_READ` — a claim that a read error occurred, which
/// nothing had seen and which may well be false: a truncated file, a decoder
/// that gave up on a bad frame and a container whose declared duration is
/// simply wrong all look identical from here. Only the last of those is not a
/// failure, and the tolerance is what covers it.
/// What happened to an attempt to open a track.
#[derive(Debug, PartialEq)]
enum OpenOutcome {
    /// The requested route worked, and landed here.
    Exact(Duration),
    /// This track — and only this track — fell back to the shared mixer, and
    /// landed here.
    Shared(Duration),
    /// The fallback was permitted and itself failed.
    SharedFailed(String),
    /// Nothing is playing, and this is why.
    Stopped(bitperfect::state::FailureReason),
}

/// What a restart actually achieved.
///
/// Every caller — the bit-perfect toggle, the output-device picker, the
/// ASIO/ALSA picker, and the rollback one of them performs — gets one of these
/// and applies it the same way. They used to each interpret a
/// `Result<(), String>`: some set the play state, some did not; one discarded
/// the error entirely; none of them agreed about the position, the pause
/// state, or who owned the status line.
#[derive(Debug, PartialEq)]
enum RestartOutcome {
    /// The route the track asked for, at the position it reached.
    Exact { landed: Duration },
    /// This track alone fell back to the shared mixer, at the position it
    /// reached. The preference is untouched.
    Shared { landed: Duration },
    /// Nothing is playing, nothing is held, and this is why.
    Stopped(bitperfect::state::FailureReason),
}

/// Take a track as one transaction: open, then reach the position, or undo
/// both.
///
/// Every route into playback goes through here — starting a track from the
/// playlist, restarting one after a toggle or a device change — because the
/// two differ only in the position they are aiming at, and everything they
/// used to differ in was a divergence rather than a decision. `play_index` had
/// the policy ladder written out inline and released nothing when it failed;
/// the restart had the ladder in a reducer and released everything. They now
/// have one of each.
///
/// The two halves were separate. `play_file` starts audible at position zero
/// and `seek_to` moves it; a seek that failed left the `?` operator to return
/// an error with the track playing from the beginning and an exclusive handle
/// still held — a device no other application can take, and a track the
/// listener never asked to hear from the start. Either the restart reaches the
/// position it is restarting to, or it leaves nothing behind.
///
/// There is no second half. The position is an argument to the open, not an
/// operation performed on a route that is already sounding — which is what it
/// was, and what made a restart to thirty seconds emit the first fraction of a
/// second of the track before it got there.
///
/// `open` and `open_shared` are injected and both take the target. Production
/// passes the engine's own `play_file_at` and `play_file_shared_at`; a test
/// passes closures, which is the only way to drive an orchestration whose
/// every real step needs a sound card — and the closures see the position they
/// were asked to open at, so "it opened there" is something a test can hold.
fn open_track(
    engine: &mut Engine,
    opening: Opening,
    is_dsd: bool,
    open: impl FnOnce(&mut Engine, Opening) -> Result<Duration, bitperfect::OpenError>,
    open_shared: impl FnOnce(&mut Engine, Opening) -> Result<Duration, String>,
) -> RestartOutcome {
    let policy = engine.bp_state.policy;
    // The exact attempt, as a transaction: if it fails it has already given
    // back the endpoint, so the shared retry below opens a mixer on a device
    // nothing is holding rather than on one this same call still owns.
    let opened = engine.open_attempt(|e| open(e, opening), |e| e.to_reason());
    let outcome = resolve_open(opened, policy, is_dsd, || open_shared(engine, opening));
    match outcome {
        OpenOutcome::Exact(landed) => RestartOutcome::Exact { landed },
        OpenOutcome::Shared(landed) => RestartOutcome::Shared { landed },
        OpenOutcome::SharedFailed(why) => {
            // The mixer's own kind of failure, not `DeviceUnavailable` for all
            // of them: a missing file and a missing DAC are different things to
            // be told.
            let reason = shared_failure_reason(&why);
            engine.abort_open(reason.clone());
            RestartOutcome::Stopped(reason)
        }
        // Already released by the transaction above; what is left is to say
        // what happened.
        OpenOutcome::Stopped(reason) => RestartOutcome::Stopped(reason),
    }
}

/// How a route is asked to come up.
///
/// Two facts, carried together from the moment a restart is captured to the
/// moment a device is opened, because they are decided together and applying
/// one without the other is what went wrong. A listener who paused, changed
/// output device, and heard the track start again did not ask for that.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Opening {
    /// Where the route must be before it can sound.
    at: Duration,
    /// Whether it must come up *already* paused.
    ///
    /// Not "pause it afterwards". A route that is started and paused a
    /// statement later has already emitted, and a statement is milliseconds of
    /// audio; on an exclusive device those milliseconds are the DAC's first
    /// sound after a silent gap. Nothing about the final state records the
    /// difference, which is why it survived: an engine that played for a
    /// moment and then paused looks exactly like one that never played.
    paused: bool,
}

impl Opening {
    fn at(at: Duration) -> Self {
        Opening { at, paused: false }
    }
}

/// The steps of bringing a route up, in the order that matters.
///
/// A trait rather than three inline calls because the ordering is the whole
/// property and the ordering is invisible afterwards. Production implements it
/// over a `BpStream`, a `rodio` sink, or a native session; a test implements it
/// over a recorder, and asserts that nothing which can produce sound happens
/// before the pause.
trait RouteBringUp {
    /// Take the route's pause flag before anything can emit.
    fn pause(&mut self);
    /// Release it.
    fn resume(&mut self);
    /// The step after which the route can produce sound.
    fn begin_output(&mut self) -> Result<(), bitperfect::OpenError>;
}

/// Bring `route` up, paused if it was asked to be.
///
/// Every production opener goes through here, so "paused means no sample is
/// emitted" is a property of one decision rather than of six call sites that
/// each had to remember it — and five of them did not.
fn bring_up<R: RouteBringUp>(route: &mut R, paused: bool) -> Result<(), bitperfect::OpenError> {
    if paused {
        route.pause();
    } else {
        route.resume();
    }
    route.begin_output()
}

/// The pause flag of an open route, wherever that route's stream keeps it.
///
/// Three unrelated stream types own the same flag and read it in the same
/// place — the callback, before it decides whether to emit the payload or
/// silence — so the flag is the thing worth abstracting over, and the call
/// that starts the output is not: it takes different arguments on every route
/// and returns different things.
trait RoutePause {
    fn pause(&self);
    fn resume(&self);
}

impl RoutePause for bitperfect::BpStream {
    fn pause(&self) {
        bitperfect::BpStream::pause(self);
    }
    fn resume(&self) {
        bitperfect::BpStream::resume(self);
    }
}

#[cfg(all(windows, feature = "asio-dsd"))]
impl RoutePause for bitperfect::asio_dsd::AsioDsdStream {
    fn pause(&self) {
        bitperfect::asio_dsd::AsioDsdStream::pause(self);
    }
    fn resume(&self) {
        bitperfect::asio_dsd::AsioDsdStream::resume(self);
    }
}

#[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
impl RoutePause for bitperfect::alsa_dsd::AlsaDsdStream {
    fn pause(&self) {
        bitperfect::alsa_dsd::AlsaDsdStream::pause(self);
    }
    fn resume(&self) {
        bitperfect::alsa_dsd::AlsaDsdStream::resume(self);
    }
}

/// An open route, plus the single call after which it can put a payload on
/// the wire.
///
/// One adapter for every device route rather than one per route: the ordering
/// is the property, the ordering is the same everywhere, and a second copy of
/// it is exactly how the exact-output route ended up being the only one that
/// had it right. `start` is a `FnOnce` because the starting call is all these
/// routes do not share — `start`, `start_dop` and `start_session` take
/// different payloads and return different types — and because it must
/// consume the payload it hands over.
struct StreamBringUp<'a, T: RoutePause, F> {
    route: &'a T,
    /// Taken by `begin_output`, which is the step that can emit.
    start: Option<F>,
}

impl<T, F> RouteBringUp for StreamBringUp<'_, T, F>
where
    T: RoutePause,
    F: FnOnce() -> Result<(), bitperfect::OpenError>,
{
    fn pause(&mut self) {
        self.route.pause();
    }
    fn resume(&mut self) {
        self.route.resume();
    }
    fn begin_output(&mut self) -> Result<(), bitperfect::OpenError> {
        (self.start.take().expect("begin_output runs once"))()
    }
}

/// What kind of failure the shared mixer just had.
///
/// The shared route reports strings, and every one of them used to arrive at
/// the caller as a backend error or as `DeviceUnavailable` — so a file that had
/// been deleted, a container `rodio` cannot decode, and a missing output device
/// were all shown to the listener as the DAC being gone. The class is what the
/// panel names and what decides whether anything may be retried, so it is worth
/// keeping.
fn shared_open_error(why: &str) -> bitperfect::OpenError {
    let w = why.to_ascii_lowercase();
    if w.contains("open failed") || w.contains("decode failed") {
        // The file, not the output: it is missing, unreadable, or in a
        // container `rodio` has no decoder for.
        bitperfect::OpenError::source(why.to_string())
    } else if w.contains("will not seek") {
        bitperfect::OpenError::seek(why.to_string())
    } else {
        // A sink that will not build, or no output device at all.
        bitperfect::OpenError::backend(why.to_string())
    }
}

/// The same distinction, for the rung that has already fallen back.
fn shared_failure_reason(why: &str) -> bitperfect::state::FailureReason {
    shared_open_error(why).to_reason()
}

/// What the status line says after the bit-perfect toggle.
///
/// A reducer because the caller got the condition wrong and the condition is
/// the whole of it: it asked whether a track was *selected*, not whether one
/// was *playing*. A stopped player still has a current index — that is how
/// Play knows what to start — so turning bit-perfect on while stopped printed
/// "Playing: …", owned as the now-playing line, for a player that was not
/// playing. The next tick then refused to refresh it, correctly, because a
/// stopped player's line is not the app's to regenerate; so the false sentence
/// stayed until something else replaced it.
#[derive(Clone, PartialEq, Debug)]
enum ToggleStatus {
    /// The now-playing line for this track, owned so the route may still
    /// change it as the session settles.
    NowPlaying(usize),
    /// Something the listener has just been told.
    Transient(String),
}

fn toggle_status(on: bool, play_state: PlayState, current: Option<usize>) -> ToggleStatus {
    // A selected index is not an active session.
    let playing = match play_state {
        PlayState::Stopped => None,
        PlayState::Playing | PlayState::Paused => current,
    };
    match (on, playing) {
        (true, Some(i)) => ToggleStatus::NowPlaying(i),
        (true, None) => {
            ToggleStatus::Transient("◇ Bit-perfect requested — no active output".into())
        }
        (false, _) => ToggleStatus::Transient("Bit-perfect off".into()),
    }
}

/// What a completion means to a session that is paused.
///
/// The paused branch of the tick exists to notice failures, not endings: a
/// paused session still holds an exclusive device, and a driver reset while
/// paused left the player sitting on it until the listener pressed play. A
/// paused track that reached the end of its source has not ended as far as the
/// listener is concerned, and advancing the playlist while they are away from
/// the keyboard would be the same defect pointing the other way.
#[derive(Clone, Copy, PartialEq, Debug)]
enum PausedTick {
    /// Stay where we are.
    Nothing,
    /// The session failed. Halt once, release the device, say why.
    Halt(u8),
}

fn paused_completion(c: bitperfect::Completion) -> PausedTick {
    match c.failure() {
        Some(reason) => PausedTick::Halt(reason),
        // Running, or a clean end. Neither advances anything from here.
        None => PausedTick::Nothing,
    }
}

/// Where an asynchronous seek that cannot land leaves the player.
///
/// One answer, written down once, because there were two and they disagreed.
/// **Paused, at the position playback actually reached.** The engine's
/// `abandon_seek` keeps the current track and puts the position back to
/// `from`, so the track can be resumed from where it was; nothing is running,
/// so nothing claims to be playing; and the status line says the seek failed.
///
/// Fully stopping would also have been coherent — it is what the synchronous
/// device seek does, because that one tears the device down and clears the
/// current track — but it is not what this path's engine state supports, and
/// having the two paths differ silently is what this constant exists to stop.
fn async_seek_failure_state() -> PlayState {
    PlayState::Paused
}

/// Why a decimated-DSD rebuild failed, kept as the kind of failure it was.
///
/// Every one of them used to arrive as `Seek`, so a file that had been deleted
/// under the player was reported as a container refusing a position. The
/// message is the rebuild's own either way; what changes is the class the
/// panel and the fallback ladder read.
fn dsd_rebuild_reason(why: &str) -> bitperfect::state::FailureReason {
    use bitperfect::state::FailureReason;
    let w = why.to_ascii_lowercase();
    if w.contains("dsd seek") {
        FailureReason::Seek(why.to_string())
    } else if w.contains("decimate") || w.contains("open failed") || w.contains("dsd:") {
        FailureReason::SourceOpen(why.to_string())
    } else if w.contains("sink failed") || w.contains("no output") || w.contains("output device") {
        FailureReason::DeviceUnavailable(why.to_string())
    } else {
        FailureReason::Decode(why.to_string())
    }
}

/// Everything a restart needs to know, taken before anything is torn down.
///
/// A restart reads live state — which track, where in it, whether it was
/// paused — and a rollback is a restart that runs *after* an attempt has
/// already changed all three. Reading it again at that point reads the
/// wreckage of the attempt rather than the state being restored.
#[derive(Clone, Debug, PartialEq)]
struct RestartRequest {
    index: usize,
    path: PathBuf,
    duration: Option<Duration>,
    /// Where playback was. A rollback that restores the track and not the
    /// position has put the listener back at the beginning of it.
    target: Duration,
    was_paused: bool,
}

/// What happened when playback was moved to another output.
#[derive(Debug, PartialEq)]
enum SwitchOutcome {
    /// The new device took the track.
    Moved,
    /// It did not, and the previous one took it back — at the position and
    /// pause state captured before the attempt.
    RolledBack { why: String },
    /// Neither will play it. Both reasons: the first says why the move
    /// failed, the second says why the listener is now looking at a stopped
    /// player, and either alone is an incomplete account of what happened.
    Stranded { why: String, back: String },
}

/// Move playback to another output, and put it back if it will not go.
///
/// The sequence, with both restarts injected, because both of them reach a
/// sound card and neither of them is the part that was wrong. What was wrong
/// was the shape: the rollback's error was discarded with `let _ =`, and the
/// rollback itself re-read state the failed attempt had already changed.
fn switch_output<C>(
    ctx: &mut C,
    snapshot: Option<&RestartRequest>,
    restart_new: impl FnOnce(&mut C) -> Result<(), String>,
    roll_back: impl FnOnce(&mut C, &RestartRequest) -> Result<(), String>,
) -> SwitchOutcome {
    let Err(why) = restart_new(ctx) else {
        return SwitchOutcome::Moved;
    };
    // Nothing was playing, so there is nothing to put back — but the move
    // still failed, and saying so is the whole of what is left to do.
    let Some(req) = snapshot else {
        return SwitchOutcome::RolledBack { why };
    };
    match roll_back(ctx, req) {
        Ok(()) => SwitchOutcome::RolledBack { why },
        Err(back) => SwitchOutcome::Stranded { why, back },
    }
}

/// Everything the app itself has to do about a restart outcome.
///
/// Separated from doing it so that "what every caller gets" is one value that
/// can be looked at, rather than a sequence of assignments each caller was
/// free to perform differently — which is what they did.
#[derive(Debug, PartialEq)]
struct RestartEffect {
    play_state: PlayState,
    /// Where to move the spectrum and the seek bar, if anywhere.
    seek_to: Option<Duration>,
    /// A line for the status bar, owned as a transient message.
    status: Option<String>,
    /// The error to hand back to the caller, if the restart did not happen.
    error: Option<String>,
}

/// What a restart outcome means for the app's own state.
///
/// Paused stays paused: a restart is not a request to start playing, and a
/// listener who paused, changed output device, and found the music playing
/// again did not ask for that.
fn restart_effect(
    outcome: &RestartOutcome,
    was_paused: bool,
    title: Option<&str>,
) -> RestartEffect {
    match outcome {
        RestartOutcome::Stopped(reason) => RestartEffect {
            play_state: PlayState::Stopped,
            seek_to: None,
            status: None,
            error: Some(reason.message().to_string()),
        },
        RestartOutcome::Exact { landed } | RestartOutcome::Shared { landed } => {
            let fell_back = matches!(outcome, RestartOutcome::Shared { .. });
            RestartEffect {
                play_state: if was_paused {
                    PlayState::Paused
                } else {
                    PlayState::Playing
                },
                seek_to: (*landed > Duration::ZERO).then_some(*landed),
                status: fell_back.then(|| match title {
                    Some(t) => format!("⚠ This track played through the shared mixer — {t}"),
                    None => "⚠ This track played through the shared mixer".to_string(),
                }),
                error: None,
            }
        }
    }
}

/// Decide what a failed open means, and carry the decision out.
///
/// One reducer, so that starting a track and restarting one cannot disagree
/// about policy — and they did. `play_index` had the three-way rule inline;
/// `restart_current_track` had none, so it simply propagated the error, and
/// the toggle that had caused the restart was then reverted by its caller. A
/// listener who turned bit-perfect on during a track the DAC could not carry
/// exactly had the switch flipped back for them, and the preference they had
/// expressed was gone.
///
/// The three answers, none of which is "bit-perfect is switched on":
///
/// * **The failure has to be the endpoint's answer to a format question.** A
///   file that will not open, a container that refused a seek, a
///   self-contradictory `MOOSIK_BP_FORMAT`, a COM error or a thread that would
///   not start are not format rejections. The mixer would hit the same wall or
///   paper over a bug, and either way the listener is shown a downgrade
///   instead of the problem.
/// * **The policy has to permit processing.** Shared output has a volume
///   stage, an EQ, ReplayGain and a resampler in it. Under Strict that is
///   exactly what was forbidden, so it stops and says so.
/// * **DSD never reaches here.** It runs its own ladder inside `play_file` —
///   native, then DoP, then decimated PCM — and a raw DSD bitstream cannot go
///   through rodio's decoders anyway, so a DSD failure arriving here means
///   every permitted route already failed.
///
/// Nothing in this function can touch the requested preference, because it is
/// not given it. A track that cannot take the exact route says nothing about
/// the next one, and the next one starts again from the top of the ladder.
///
/// `open_shared` is the retry, injected rather than called through `self`, so
/// the decision can be driven without an audio device.
fn resolve_open(
    result: Result<Duration, bitperfect::OpenError>,
    policy: bitperfect::state::OutputPolicy,
    is_dsd: bool,
    open_shared: impl FnOnce() -> Result<Duration, String>,
) -> OpenOutcome {
    let e = match result {
        Ok(landed) => return OpenOutcome::Exact(landed),
        Err(e) => e,
    };
    if is_dsd || !e.is_device_limitation() || !policy.allows_processed() {
        crate::mlog!(
            "bp      open failed ({}): {e} — not retried through the shared mixer",
            e.kind()
        );
        return OpenOutcome::Stopped(e.to_reason());
    }
    match open_shared() {
        Ok(landed) => OpenOutcome::Shared(landed),
        Err(why) => OpenOutcome::SharedFailed(why),
    }
}

/// Fold one poll's worth of realtime evidence into a session state.
///
/// Two records, two destinations, and the order between them does not matter
/// because they no longer share a slot. `losses` are recoverable — the route
/// stopped being what it claimed and the music continues — and `codes` are
/// terminal. Both are first-wins within a session and both are scoped to
/// `generation`, so evidence from a track that has already rolled over cannot
/// land on the one playing.
///
/// Extracted so the sequence a listener actually experiences — a dropout on
/// one frame, the write failure that ends the track on the next — can be
/// driven without a device.
fn apply_integrity(
    state: &mut bitperfect::state::OutputSessionState,
    generation: u64,
    losses: &[u8],
    codes: &[u8],
) {
    for &code in losses {
        if let Some(reason) = bitperfect::fault::to_reason(code) {
            state.revoke(generation, reason);
        }
    }
    for &code in codes {
        if let Some(reason) = bitperfect::fault::to_reason(code) {
            state.fault(generation, reason);
        }
    }
}

/// The now-playing line and the headline it was rendered from.
///
/// One function returns both, because storing one without the other is what
/// let a line outlive the claim it named. The line carries the track title;
/// the headline does not, and it is the headline that is compared against the
/// session on every tick — a title does not change when a route does.
fn now_playing_status(
    presentation: Option<&bitperfect::state::Presentation>,
    title: &str,
) -> (String, String) {
    match presentation {
        Some(p) if p.badge != bitperfect::state::Badge::Off => {
            (format!("{} — {title}", p.headline), p.headline.clone())
        }
        // Bit-perfect is off: the line names no route, because there is no
        // claim to name. The fingerprint is still the session's own headline —
        // storing the rendered line here would make the comparison against the
        // live headline fail on every tick, which is the same defect this
        // function exists to remove, only quieter.
        Some(p) => (format!("Playing: {title}"), p.headline.clone()),
        // No session at all: nothing to go stale, and the line is its own
        // fingerprint.
        None => {
            let line = format!("Playing: {title}");
            (line.clone(), line)
        }
    }
}

/// The status line, and who owns it.
///
/// The text and the owner were two fields, written independently by a dozen
/// places, and their pairing was maintained by remembering to. It was not
/// remembered: the ASIO PCM probe wrote the text and left whatever owner was
/// there, so a probe result inherited the now-playing line's claim to be
/// regenerated and was wiped by the next tick; and a seek landing took
/// ownership whether or not it had put anything up, so an unrelated message
/// the listener had just been given became the app's to overwrite.
///
/// They are one value now, in a module of their own, with three ways in and
/// private fields — so a caller that has no headline to offer cannot become
/// the now-playing line by accident, which is what "inherited the claim"
/// means.
mod status {
    /// Who put the current line on the status bar.
    ///
    /// The only owner whose line may be regenerated behind the listener's back
    /// is the now-playing line, because that line embeds the fidelity headline
    /// and goes stale when the route changes under it. Everything else is
    /// something the app or the listener has just been told, and overwriting it
    /// loses the message.
    ///
    /// This was a bare `Option<Badge>`, which got both halves wrong. It compared
    /// badges, so a headline that changed *within* one badge — a dropout replaced
    /// by the backend write failure that ended the track, both `Faulted` — was
    /// never refreshed. And it stayed set through a stop, so the refresh went on
    /// regenerating "Playing: …" for a player that had stopped.
    #[derive(Clone, PartialEq, Debug, Default)]
    pub enum StatusOwner {
        /// Nobody: the line is empty or belongs to something that has
        /// finished.
        #[default]
        None,
        /// The now-playing line, and the exact headline it was rendered from.
        ///
        /// The whole headline, not the badge it belongs to: the badge is a
        /// category and the headline is the sentence, and it is the sentence
        /// that is on screen.
        NowPlaying { headline: String },
        /// A message the app or the listener has just been given — a seek
        /// failure, a device error, a toggle that could not be honoured. Not
        /// ours to overwrite.
        Transient,
    }

    /// The status line: what it says, and who it belongs to.
    #[derive(Default, Debug)]
    pub struct StatusLine {
        text: String,
        owner: StatusOwner,
    }

    impl StatusLine {
        /// What is on screen.
        pub fn text(&self) -> &str {
            &self.text
        }

        /// Who owns it. For assertions; nothing in the app branches on this.
        #[cfg(test)]
        pub fn owner(&self) -> &StatusOwner {
            &self.owner
        }

        /// Put the now-playing line up and take ownership of it.
        ///
        /// The line and the headline it was rendered from are set together,
        /// because a headline stored without its line — or a line stored under
        /// somebody else's headline — is a line that outlives the claim it
        /// names. `headline` is the fidelity sentence, not the rendered line:
        /// the rendered line also carries the track title, which does not
        /// change when the route does, so comparing whole lines would refresh
        /// on the first tick of every track and never afterwards.
        pub fn now_playing(&mut self, line: String, headline: String) {
            self.text = line;
            self.owner = StatusOwner::NowPlaying { headline };
        }

        /// Put up a message that is nobody's to regenerate.
        ///
        /// A seek failure, a device error, a probe result, a toggle that could
        /// not be honoured: something the listener has just been told, and
        /// overwriting it loses the only account of what happened.
        pub fn transient(&mut self, msg: impl Into<String>) {
            self.text = msg.into();
            self.owner = StatusOwner::Transient;
        }

        /// Give the line back. Stopping is not a claim about anything.
        pub fn clear(&mut self) {
            self.text.clear();
            self.owner = StatusOwner::None;
        }

        /// Regenerate the now-playing line if the claim it names has changed.
        ///
        /// Returns whether it did. `line` is only called when it will be used,
        /// because rendering it reaches into the session state.
        ///
        /// Two conditions, and the old code had neither. It fired on badge
        /// changes, so a dropout replaced by the backend write failure that
        /// ended the track — two sentences under one `Faulted` badge — left the
        /// first one on screen. And it fired regardless of whether anything was
        /// playing, so a stopped player got "Playing: …" put back by the next
        /// tick.
        pub fn refresh(
            &mut self,
            live_headline: &str,
            playing: bool,
            line: impl FnOnce() -> String,
        ) -> bool {
            let StatusOwner::NowPlaying { headline } = &self.owner else {
                return false;
            };
            if !playing || headline == live_headline {
                return false;
            }
            self.text = line();
            self.owner = StatusOwner::NowPlaying {
                headline: live_headline.to_string(),
            };
            true
        }

        /// A seek has landed.
        ///
        /// Ownership moves only if this landing actually replaced a notice it
        /// had put up. It used to move unconditionally, so a fast seek — one
        /// that lands before a "Seeking to …" notice is ever shown — took over
        /// whatever message happened to be on the bar and made it the app's to
        /// regenerate. The next tick then replaced the listener's message with
        /// a now-playing line.
        pub fn landed(&mut self, replaced_notice: bool, line: String, headline: String) {
            if replaced_notice {
                self.now_playing(line, headline);
            }
        }
    }
}

use status::StatusLine;
#[cfg(test)]
use status::StatusOwner;

/// Whether a device object owns the session `transport` describes.
///
/// Two inputs, and neither of them is liveness — which is the whole repair.
/// A function that cannot see whether a backend is still working cannot make
/// ownership depend on it, and ownership is what decides who gets asked how
/// the session ended. A dead backend is the *only* object that knows, and the
/// moment it stopped counting as the owner its answer stopped being read.
fn session_owner(transport: &bitperfect::Transport, bp_open: bool, native_open: bool) -> bool {
    use bitperfect::Transport;
    match transport {
        Transport::WasapiExclusivePcm { .. }
        | Transport::WasapiExclusiveDop { .. }
        | Transport::CpalDirect { .. } => bp_open,
        Transport::AsioPcm { .. }
        | Transport::AsioNativeDsd { .. }
        | Transport::AlsaNativeDsd { .. } => native_open,
        // The shared mixer is not a device object: the sink answers for it.
        Transport::Shared { .. }
        | Transport::Inactive
        | Transport::Opening
        | Transport::Dead { .. } => false,
    }
}

/// What a reopened route means for the spectrum, for the track that was
/// already playing: the position, and what the route now feeds the live tap.
///
/// Live-side only: the pre-process (its rate, identity, job and cache) is not
/// asked, so a same-track output change, restart, rollback or seek never
/// cancels or relaunches an analysis. Called after the route is installed —
/// by `apply_restart` (every restart, including a rollback) and when an
/// off-thread seek lands or fails — so it describes the source that actually
/// became active.
fn restart_spectrum(
    engine: Option<&Engine>,
    window: &mut SpectrumWindow,
    path: Option<&Path>,
    seek_to: Option<Duration>,
) {
    let tap = engine.zip(path).and_then(|(e, p)| e.live_tap_now(p));
    window.on_route_restart(seek_to.map(|at| at.as_secs_f64()), tap);
}

/// Resume the paused track, then describe the route that resume installed.
///
/// A resume can reopen: after a failed seek the sink is released, and
/// `Engine::resume` reopens it — synchronously for a DSD fallback, which
/// publishes no `Landed` for anything to answer, or off-thread for PCM, whose
/// landing refreshes again. So the tap is read back afterwards, from what is
/// installed, never assumed. Live-side only, like `restart_spectrum`: no
/// position change, no track start, no pre-process request. An ordinary
/// pause/resume finds the same tap and changes nothing.
fn resume_playback(engine: &mut Engine, window: &mut SpectrumWindow, path: Option<&Path>) {
    engine.resume();
    window.set_live_route(path.and_then(|p| engine.live_tap_now(p)));
}

/// The rate a DSD track falls back to for playback: the window's playback
/// setting, never its preprocessing one, which is analysis only.
fn playback_fallback_rate(w: &SpectrumWindow) -> u32 {
    w.dsd_fallback_rate
}

/// Arm the engine's playback fallback decimation for the next track start.
fn arm_dsd_fallback(engine: &mut Engine, rate: u32) {
    engine.dsd_fallback_target = rate;
}

/// What the status line should say when a seek reports in, or `None` to leave
/// it alone.
///
/// `notice_up` tracks whether the line is currently the provisional "Seeking
/// to …" notice, so the resolution knows whether the line is its to take
/// down. Nothing took it down: `Provisional` put it up to say that the
/// position on screen was a request rather than a landing, and it stayed
/// there after the landing — the one moment at which it is false — until
/// something unrelated happened to overwrite it.
fn seek_status_line(
    outcome: &SeekOutcome,
    notice_up: &mut bool,
    now_playing: impl FnOnce() -> String,
) -> Option<String> {
    match outcome {
        SeekOutcome::Provisional(at) => {
            *notice_up = true;
            Some(format!(
                "Seeking to {}:{:02}…",
                at.as_secs() / 60,
                at.as_secs() % 60
            ))
        }
        SeekOutcome::Landed(_) => {
            if std::mem::take(notice_up) {
                Some(now_playing())
            } else {
                None
            }
        }
        SeekOutcome::Failed(why) if why.is_worth_reporting() => {
            // Replaces the notice rather than queueing behind it.
            *notice_up = false;
            Some(format!("⚠ Seek failed: {}", why.describe()))
        }
        // A seek the listener replaced themselves. The thing that replaced it
        // has its own outcome and its own line; saying this one failed would
        // be reporting the player's own bookkeeping back at them.
        SeekOutcome::Failed(_) => {
            *notice_up = false;
            None
        }
        SeekOutcome::Idle | SeekOutcome::Working => None,
    }
}

fn shared_completion(
    sink_empty: bool,
    started: bool,
    elapsed: Duration,
    duration: Option<Duration>,
    generation: u64,
) -> bitperfect::Completion {
    if !sink_empty {
        return bitperfect::Completion::Running;
    }
    // Never before playback started: an appended sink reports empty for an
    // instant, and there is no elapsed time to compare against yet.
    if !started {
        return bitperfect::Completion::Running;
    }
    match duration {
        // Tag durations are approximate and some containers do not declare one
        // at all, so the margin is generous: this is meant to catch a decode
        // that stopped in the middle, not to police the last fraction of a
        // second. A track with no declared duration cannot be judged this way
        // at all, and gets the benefit of the doubt.
        Some(d) if elapsed + SHARED_SHORTFALL_TOLERANCE < d => {
            bitperfect::Completion::Failed {
                reason: bitperfect::fault::SHARED_ENDED_EARLY,
                generation,
            }
        }
        _ => bitperfect::Completion::CleanEof,
    }
}

/// Where a track is headed: a device session, or the shared mixer.
///
/// `Device` is the whole exact/native family — WASAPI or CPAL exclusive PCM,
/// DoP, ASIO and ALSA native DSD — because what every caller of this actually
/// wants to know is whether `play_file` has to run its ladder or whether the
/// destination is the sink that is already open. Which rung of the ladder is
/// reached is `play_file`'s business and depends on what the device says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Route {
    /// The shared `rodio` mixer.
    Shared,
    /// A device session, opened for this track.
    Device,
}

/// A track appended to the shared sink and not yet audible.
///
/// It carried a path and an optional source, and the rollover then asked
/// `fidelity_for` what to say about it — a function whose job is to decide
/// whether a *device* route preserved the samples. On the shared mixer it can
/// only ever get that wrong: the mixer converts to float, applies the volume
/// slider, the equaliser and ReplayGain, and hands the result to the OS to
/// mix with every other application on the machine. A track whose channel
/// layout could not be checked came out `Unverified` — the badge for "nothing
/// we did altered it" — of exactly that path.
///
/// So the route travels with the track. It is decided in `append_next`, which
/// is the code that knows whether it appended a decoder or a decimated DSD
/// stream, and it is applied unchanged at the boundary.
#[derive(Clone, Debug)]
struct QueuedShared {
    path: PathBuf,
    /// What the file is, where that could be established. `None` is a real
    /// answer and replaces the previous track's identity rather than leaving
    /// it standing.
    source: Option<bitperfect::state::MediaSource>,
    /// What the shared route is doing to it.
    transform: bitperfect::state::TransformDescription,
    /// Why the route is Processed, in the words for this track.
    reason: String,
}

/// The track the engine is playing, independent of how it is being played.
#[derive(Clone, Debug)]
struct CurrentTrack {
    path: PathBuf,
    /// What the file is, when that could be established. `None` is a real
    /// answer — a container `prepare` will not read, played through the shared
    /// mixer — and is published as an unknown source rather than a guess.
    source: Option<bitperfect::state::MediaSource>,
    /// Where playback of this track actually reached, updated as it moves.
    /// A failed seek restores this rather than the position the pointer was
    /// dropped on.
    at: Duration,
}

/// What a poll of a background seek found.
///
/// Typed because every one of these used to be indistinguishable from the
/// others at the call site: "still working", "the file cannot be seeked" and
/// "the output device would not open" were all either a bare `return` or a
/// silent clear.
#[derive(Clone, PartialEq, Debug)]
enum SeekOutcome {
    /// No seek is in flight.
    Idle,
    /// Still decoding, and the position on screen is the *request* rather than
    /// anything anyone has reached.
    ///
    /// This distinction was being papered over. The slow path sets the clock,
    /// the slider and the spectrum to the target the moment the worker is
    /// spawned — it has to show something, and it cannot show the landing,
    /// because nothing has landed — while the comment above `poll_pending_seek`
    /// claimed nothing was committed until the sink existed. Both cannot be
    /// true. What is true is that the position is provisional until
    /// `Landed` replaces it or `Failed` withdraws it, and that is now a state
    /// the UI can see and say.
    Provisional(Duration),
    /// Still decoding, with nothing provisional on screen.
    Working,
    /// A sink is installed and playing from this position.
    Landed(Duration),
    /// The seek did not happen, and will not.
    Failed(SeekError),
}

/// What plays after `current`, under `mode`, in a playlist of `len`.
///
/// One function, used both to prebuffer the next track and to choose it when
/// the current one ends, so the two can never disagree about what "next" is.
///
/// It is reached only from `TickAction::Advance`. A failed session never gets
/// here at all, which is the property that stops Repeat One reopening a file
/// that fails deterministically.
fn next_in_playlist(mode: LoopMode, current: Option<usize>, len: usize) -> Option<usize> {
    if len == 0 {
        return None;
    }
    match (mode, current) {
        (LoopMode::RepeatOne, Some(i)) => Some(i),
        (LoopMode::RepeatAll, Some(i)) => Some((i + 1) % len),
        (LoopMode::RepeatAll, None) => Some(0),
        (LoopMode::Sequential, Some(i)) => (i + 1 < len).then_some(i + 1),
        (LoopMode::RepeatOne, None) | (LoopMode::Sequential, None) => None,
    }
}

/// Column the playlist can be sorted by. `Plays` / `Recent` sort by the
/// persisted play statistics (most-played / most-recently-played first).
#[derive(PartialEq, Clone, Copy)]
enum SortKey { Title, Artist, Album, Duration, Plays, Recent }

impl SortKey {
    const ALL: [SortKey; 6] = [
        SortKey::Title, SortKey::Artist, SortKey::Album,
        SortKey::Duration, SortKey::Plays, SortKey::Recent,
    ];
    fn label(self) -> &'static str {
        match self {
            SortKey::Title => "Title", SortKey::Artist => "Artist",
            SortKey::Album => "Album", SortKey::Duration => "Time",
            SortKey::Plays => "Plays", SortKey::Recent => "Recent",
        }
    }
    /// These default to descending (highest / most-recent first).
    fn default_desc(self) -> bool {
        matches!(self, SortKey::Plays | SortKey::Recent)
    }
}

impl Default for LoopMode {
    fn default() -> Self { LoopMode::RepeatAll }
}

/// Persisted player preferences (`~/.moosik/player.json`).
#[derive(Serialize, Deserialize, Clone, PartialEq)]
struct PlayerPrefs {
    #[serde(default = "default_volume")] volume: f32,
    #[serde(default)] loop_mode: LoopMode,
}

fn default_volume() -> f32 { 0.8 }

impl Default for PlayerPrefs {
    fn default() -> Self { Self { volume: 0.8, loop_mode: LoopMode::RepeatAll } }
}

fn load_player_prefs(dir: &Path) -> PlayerPrefs {
    load_settings::<PlayerPrefs>(&dir.join("player.json"))
        .map(|mut p| { p.volume = if p.volume.is_finite() { p.volume.clamp(0.0, 1.0) } else { default_volume() }; p })
        .unwrap_or_default()
}

fn save_player_prefs(dir: &Path, p: &PlayerPrefs) {
    let _ = std::fs::create_dir_all(dir);
    if let Ok(json) = serde_json::to_string_pretty(p) {
        let _ = write_atomic(&dir.join("player.json"), json);
    }
}

/// Seconds since the Unix epoch (0 if the clock is before it, which never
/// happens in practice).
fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// A coarse "… ago" string for a Unix timestamp (no calendar library needed).
fn fmt_ago(unix: u64) -> String {
    let now = now_unix();
    if unix == 0 || unix > now { return "just now".to_string(); }
    let s = now - unix;
    match s {
        0..=59            => "just now".to_string(),
        60..=3599         => format!("{} min ago", s / 60),
        3600..=86_399     => format!("{} h ago", s / 3600),
        86_400..=2_591_999 => format!("{} days ago", s / 86_400),
        _                 => format!("{} months ago", s / 2_592_000),
    }
}

// ── Play statistics (~/.moosik/stats.json) ─────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Default)]
struct PlayStat {
    #[serde(default)] count: u32,
    /// Unix seconds of the most recent play.
    #[serde(default)] last: u64,
}

#[derive(Serialize, Deserialize, Clone, Default)]
struct PlayStats {
    /// Key: absolute track path as a string.
    #[serde(default)] plays: HashMap<String, PlayStat>,
}

impl PlayStats {
    fn load(dir: &Path) -> Self {
        load_json(&dir.join("stats.json"))
    }
    fn save(&self, dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        if let Ok(json) = serde_json::to_string(self) {
            let _ = write_atomic(&dir.join("stats.json"), json);
        }
    }
    fn record(&mut self, path: &Path) {
        let e = self.plays.entry(path.to_string_lossy().into_owned()).or_default();
        e.count += 1;
        e.last = now_unix();
    }
    fn get(&self, path: &Path) -> Option<&PlayStat> {
        self.plays.get(&*path.to_string_lossy())
    }
}

// ── Bookmarks (~/.moosik/bookmarks.json) ───────────────────────────────────

#[derive(Serialize, Deserialize, Clone, Default)]
struct Bookmarks {
    /// Key: absolute track path → sorted list of positions (seconds).
    #[serde(default)] marks: HashMap<String, Vec<f32>>,
}

impl Bookmarks {
    fn load(dir: &Path) -> Self {
        load_json(&dir.join("bookmarks.json"))
    }
    fn save(&self, dir: &Path) {
        let _ = std::fs::create_dir_all(dir);
        if let Ok(json) = serde_json::to_string(self) {
            let _ = write_atomic(&dir.join("bookmarks.json"), json);
        }
    }
    fn for_track(&self, path: &Path) -> Option<&Vec<f32>> {
        self.marks.get(&*path.to_string_lossy())
    }
    fn add(&mut self, path: &Path, secs: f32) {
        let v = self.marks.entry(path.to_string_lossy().into_owned()).or_default();
        // Ignore a near-duplicate within 1 s.
        if v.iter().any(|&x| (x - secs).abs() < 1.0) { return; }
        v.push(secs);
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    }
    fn remove(&mut self, path: &Path, secs: f32) {
        if let Some(v) = self.marks.get_mut(&*path.to_string_lossy()) {
            v.retain(|&x| (x - secs).abs() >= 0.01);
            if v.is_empty() { self.marks.remove(&*path.to_string_lossy()); }
        }
    }
}

// ---------------------------------------------------------------------------
// ReplayGain (loudness normalization) — rodio path only; bypassed in
// bit-perfect mode, since any gain multiply breaks bit-perfectness.
// ---------------------------------------------------------------------------

/// ReplayGain 2.0 reference loudness. Used as the target when normalising
/// from Moosik's own measured LUFS (for files without ReplayGain tags).
const RG_TARGET_LUFS: f32 = -18.0;

#[derive(PartialEq, Clone, Copy, Serialize, Deserialize, Default)]
enum RgMode {
    #[default]
    Off,
    Track,
    Album,
}

impl RgMode {
    fn label(self) -> &'static str {
        match self { RgMode::Off => "Off", RgMode::Track => "Track", RgMode::Album => "Album" }
    }
}

#[derive(Serialize, Deserialize, Clone)]
struct RgSettings {
    mode: RgMode,
    /// Cap gain by the track's peak so a boost can't clip.
    prevent_clip: bool,
}

impl Default for RgSettings {
    fn default() -> Self { Self { mode: RgMode::Off, prevent_clip: true } }
}

impl RgSettings {
    fn gain_for(&self, t: &Track, analysis: Option<&spectrum::TrackAnalysis>) -> f32 {
        if self.mode == RgMode::Off {
            return 1.0;
        }
        // Prefer the requested tag (other as fallback); else Moosik's measured LUFS.
        let (tag_gain, tag_peak) = match self.mode {
            RgMode::Album => (t.rg_album_gain.or(t.rg_track_gain), t.rg_album_peak.or(t.rg_track_peak)),
            _ => (t.rg_track_gain.or(t.rg_album_gain), t.rg_track_peak.or(t.rg_album_peak)),
        };

        let (mut gain_db, peak_db) = if let Some(g) = tag_gain {
            (g, tag_peak.map(|p| 20.0 * p.log10()))
        } else if let Some(a) = analysis.filter(|a| a.integrated_lufs.is_finite()) {
            (RG_TARGET_LUFS - a.integrated_lufs, Some(a.peak_dbfs))
        } else {
            return 1.0; // measurement not ready yet — unity until it lands
        };

        if self.prevent_clip
            && let Some(pk) = peak_db {
            gain_db = gain_db.min(-pk); // keep peak ≤ 0 dBFS
        }
        gain_db = gain_db.clamp(-24.0, 12.0);
        10f32.powf(gain_db / 20.0)
    }
}

fn load_rg_settings(dir: &Path) -> RgSettings {
    load_settings(&dir.join("replaygain.json")).unwrap_or_default()
}

fn save_rg_settings(dir: &Path, s: &RgSettings) {
    let _ = std::fs::create_dir_all(dir);
    if let Ok(json) = serde_json::to_string(s) {
        let _ = write_atomic(&dir.join("replaygain.json"), json);
    }
}

// ---------------------------------------------------------------------------
// Appearance — optional, persisted visual preferences
// ---------------------------------------------------------------------------

fn default_ui_scale() -> f32 { 1.0 }
fn default_true() -> bool { true }

/// Light / dark theme choice.
#[derive(Serialize, Deserialize, Clone, Copy, PartialEq, Default)]
enum ThemeMode {
    #[default]
    Dark,
    Light,
}

impl ThemeMode {
    fn is_dark(self) -> bool { self == ThemeMode::Dark }
    fn label(self) -> &'static str {
        match self { ThemeMode::Dark => "Dark", ThemeMode::Light => "Light" }
    }
}

/// User-configurable look-and-feel. Every field is optional to change and has a
/// default matching the app's original appearance, so an absent or partial
/// settings file (or a fresh install) reproduces the shipped defaults exactly.
#[derive(Serialize, Deserialize, Clone)]
struct Appearance {
    /// Colour ramp for the spectrum visualisers.
    #[serde(default)] spectrum_palette: spectrum::SpectrumPalette,
    /// Global UI / text scale (egui zoom factor). 1.0 = 100%.
    #[serde(default = "default_ui_scale")] ui_scale: f32,
    /// Tint the chrome (now-playing, seek fill, current row) with the accent
    /// pulled from the current track's cover art. When off, the fixed brand
    /// accent is used everywhere.
    #[serde(default = "default_true")] art_accent: bool,
    /// Light or dark theme.
    #[serde(default)] theme: ThemeMode,
    /// Show each track's play count in the playlist rows.
    #[serde(default)] show_play_count: bool,
    /// Family name of the chosen UI font, or `None` for egui's own.
    ///
    /// Stored by family name rather than by path so the setting survives a font
    /// being reinstalled or the app moving between machines; a name that no
    /// longer resolves falls back to the default instead of failing.
    #[serde(default)] ui_font: Option<String>,
    /// How the lyrics window shows a translation: as stored, or converted to
    /// Traditional or Simplified Chinese for display (never for saving).
    #[serde(default)] lyrics_translation: lyrics::zh::ChineseDisplay,
    /// Lyric text size, in points. A file from before it existed, or one
    /// holding something unusable, gets the default without losing the
    /// rest of the appearance.
    #[serde(default = "default_lyrics_text_size", deserialize_with = "lenient_lyrics_text_size")]
    lyrics_text_size: f32,
    /// The 1.6.0 shell: layout, mode, and how much it moves.
    #[serde(default)] visual: shell::VisualSettings,
    /// Open a console window showing Moosik's output, for debugging.
    #[serde(default)] console: bool,
    /// Where YouTube downloads go; None is Music\Moosik.
    #[serde(default)] youtube_dir: Option<PathBuf>,
    /// Headphone crossfeed: an index into `eq::CROSSFEED`, or off.
    #[serde(default)] crossfeed: Option<usize>,
    /// Room correction: the impulse response file, or none.
    #[serde(default)] room_fir: Option<PathBuf>,
    #[serde(default)] eq_auto_preamp: bool,
    /// Upsampling on the shared route (1.6.3): off, or 1 stopband,
    /// 2 keep the originals, 3 apodizing; and minimum phase.
    #[serde(default)] upsample_mode: u8,
    #[serde(default)] upsample_min_phase: bool,
    /// Upsampled output (1.6.3): 0 = the Windows mixer, 1 = ×2, 2 = highest, else Hz.
    #[serde(default)] upsample_out: u32,
    /// YouTube Play, Queue and Download bring the music video too.
    #[serde(default)] youtube_video: bool,
    /// Music videos: the tallest picture fetched, how bright they show
    /// behind Listen and the spectrum (0–1), and where.
    #[serde(default = "default_video_height")] video_height: u32,
    /// Music videos kept in the YouTube cache, the latest first (1.6.4).
    #[serde(default = "default_videos_kept")] youtube_videos_kept: u32,
    #[serde(default = "default_video_brightness")] video_brightness: f32,
    #[serde(default = "default_true")] video_listen: bool,
    #[serde(default = "default_true")] video_spectrum: bool,
    /// Decode videos on the processor, not the graphics card.
    #[serde(default)] video_software: bool,
    /// Recent YouTube searches, newest first.
    #[serde(default)] youtube_recent: Vec<String>,
    /// The YouTube sign-in yt-dlp uses: a browser's name or a cookies.txt.
    #[serde(default)] youtube_sign_in: Option<String>,
    /// A song without lyrics is looked up online as it starts.
    #[serde(default = "default_true")] lyrics_auto: bool,
    /// AutoEq's headphone list is checked for changes when Moosik starts.
    #[serde(default = "default_true")] autoeq_check: bool,
    /// The "EQ is bypassed by bit-perfect output" note was folded away.
    #[serde(default)] eq_bypass_note_hidden: bool,
    /// Labs prototypes on the shared route (all off by default).
    #[serde(default)] labs: labs::LabsSettings,
}

fn default_video_height() -> u32 { 720 }
fn default_videos_kept() -> u32 { 10 }
fn default_video_brightness() -> f32 { 0.6 }

impl Default for Appearance {
    fn default() -> Self {
        Self {
            spectrum_palette: spectrum::SpectrumPalette::default(),
            ui_scale: 1.0,
            art_accent: true,
            theme: ThemeMode::Dark,
            show_play_count: false,
            ui_font: None,
            lyrics_translation: lyrics::zh::ChineseDisplay::Original,
            lyrics_text_size: lyrics::ui::TEXT_SIZE_DEFAULT,
            visual: shell::VisualSettings::default(),
            console: false,
            youtube_dir: None,
            crossfeed: None,
            room_fir: None,
            eq_auto_preamp: false,
            upsample_mode: 0,
            upsample_min_phase: false,
            upsample_out: 0,
            youtube_video: false,
            video_height: default_video_height(),
            youtube_videos_kept: default_videos_kept(),
            video_brightness: default_video_brightness(),
            video_listen: true,
            video_spectrum: true,
            video_software: false,
            youtube_recent: Vec::new(),
            youtube_sign_in: None,
            lyrics_auto: true,
            autoeq_check: true,
            eq_bypass_note_hidden: false,
            labs: labs::LabsSettings::default(),
        }
    }
}

/// Opens or closes the debug console. Moosik's prints reach it from the
/// next write: the terminal it was started from if there is one, otherwise a
/// window of its own, whose close button is removed because closing a
/// console window ends the process attached to it.
#[cfg(windows)]
fn set_console(on: bool) {
    use windows_sys::Win32::System::Console::{ATTACH_PARENT_PROCESS, AllocConsole, AttachConsole, FreeConsole, GetConsoleWindow};
    use windows_sys::Win32::UI::WindowsAndMessaging::{DeleteMenu, GetSystemMenu, MF_BYCOMMAND, SC_CLOSE};
    // SAFETY: plain Win32 calls on this process's own console.
    unsafe {
        if !on {
            FreeConsole();
            return;
        }
        if !GetConsoleWindow().is_null() || AttachConsole(ATTACH_PARENT_PROCESS) != 0 {
            return;
        }
        if AllocConsole() != 0 {
            let menu = GetSystemMenu(GetConsoleWindow(), 0);
            if !menu.is_null() {
                DeleteMenu(menu, SC_CLOSE, MF_BYCOMMAND);
            }
        }
    }
}

#[cfg(not(windows))]
fn set_console(_on: bool) {}

/// A saved crossfeed choice as (cut-off, feed).
fn crossfeed_of(i: Option<usize>) -> Option<(f32, f32)> {
    i.and_then(|i| spectrum::eq::CROSSFEED.get(i)).map(|&(_, f, d)| (f, d))
}

fn default_lyrics_text_size() -> f32 { lyrics::ui::TEXT_SIZE_DEFAULT }

/// Any JSON value: a finite number is kept within range, anything else is
/// the default. Never an error, so one bad field cannot reset the others.
fn lenient_lyrics_text_size<'de, D: serde::Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
    let v = <serde_json::Value as serde::Deserialize>::deserialize(d)?;
    Ok(v.as_f64().map_or(lyrics::ui::TEXT_SIZE_DEFAULT, |x| lyrics::ui::sane_text_size(x as f32)))
}

/// What to write for the lyric text size, if anything: a settled change.
fn lyrics_text_size_to_save(window: f32, saved: f32, settled: bool) -> Option<f32> {
    (settled && window.to_bits() != saved.to_bits()).then_some(window)
}

/// UI-scale bounds — matches egui's own zoom range and keeps text legible.
const UI_SCALE_MIN: f32 = 0.7;
const UI_SCALE_MAX: f32 = 1.6;

fn load_appearance(dir: &Path) -> Appearance {
    load_settings::<Appearance>(&dir.join("appearance.json"))
        .map(|mut a| { a.ui_scale = if a.ui_scale.is_finite() { a.ui_scale.clamp(UI_SCALE_MIN, UI_SCALE_MAX) } else { 1.0 }; a })
        .unwrap_or_default()
}

fn save_appearance(dir: &Path, a: &Appearance) {
    let _ = std::fs::create_dir_all(dir);
    if let Ok(json) = serde_json::to_string_pretty(a) {
        let _ = write_atomic(&dir.join("appearance.json"), json);
    }
}

// ---------------------------------------------------------------------------
// Album art helpers
// ---------------------------------------------------------------------------

/// Fit `(art_w × art_h)` into `container` while preserving aspect ratio
/// (letterboxed / pillarboxed, centred).
fn fit_rect_preserve(container: egui::Rect, art_w: u32, art_h: u32) -> egui::Rect {
    if art_w == 0 || art_h == 0 { return container; }
    let art_aspect   = art_w as f32 / art_h as f32;
    let cont_aspect  = container.width() / container.height().max(1.0);
    if art_aspect > cont_aspect {
        let new_h = container.width() / art_aspect;
        let pad   = (container.height() - new_h) / 2.0;
        egui::Rect::from_min_max(
            egui::Pos2::new(container.left(),  container.top()    + pad),
            egui::Pos2::new(container.right(), container.bottom() - pad),
        )
    } else {
        let new_w = container.height() * art_aspect;
        let pad   = (container.width() - new_w) / 2.0;
        egui::Rect::from_min_max(
            egui::Pos2::new(container.left()  + pad, container.top()),
            egui::Pos2::new(container.right() - pad, container.bottom()),
        )
    }
}

// ---------------------------------------------------------------------------
// Album art loading and caching
// ---------------------------------------------------------------------------

enum ArtEntry {
    /// Asked for; the decoder thread has it.
    Pending,
    /// No embedded art found in this file.
    NoArt,
    /// Art decoded and uploaded to the GPU, plus a per-track UI accent derived
    /// from the cover (already blended toward the brand accent).
    Loaded { texture: egui::TextureHandle, width: u32, height: u32, accent: Color32,
             /// A tiny blurred copy for the shell's backdrop, stretched on the GPU.
             ambient: egui::TextureHandle },
}

/// A cover decoded off the UI thread, ready to upload.
struct DecodedArt {
    image: egui::ColorImage,
    accent: Color32,
    ambient: egui::ColorImage,
}

#[cfg(test)]
static V163R2_PIECE6_LEGACY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(test)]
fn v163r2_piece6_legacy() -> bool {
    V163R2_PIECE6_LEGACY.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(test)]
fn set_v163r2_piece6_legacy(v: bool) {
    V163R2_PIECE6_LEGACY.store(v, std::sync::atomic::Ordering::Relaxed);
}

enum ArtDone {
    Decoded(PathBuf, Option<DecodedArt>),
    Skipped(PathBuf),
}

struct ArtWorkState {
    queue: std::collections::VecDeque<PathBuf>,
    seen_pass: HashMap<PathBuf, u64>,
    current_pass: u64,
    closed: bool,
}

struct ArtWorkerPool {
    state: std::sync::Arc<(std::sync::Mutex<ArtWorkState>, std::sync::Condvar)>,
    queued_len: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    in_flight: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    rx: std::sync::mpsc::Receiver<ArtDone>,
    #[cfg(test)]
    decoded_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    skipped_count: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

struct ArtCache {
    entries: HashMap<PathBuf, ArtEntry>,
    /// Background cover decoder pool, started on first use. Decoding on the UI
    /// thread stalled the first frame of any list full of covers; a 2-worker
    /// LIFO queue with stale-pass skipping keeps visible tiles responsive after
    /// fast scrolling without burning CPU on scrolled-past covers.
    worker: Option<ArtWorkerPool>,
    /// When each cover was last asked for, so a long browse of the album
    /// wall does not keep every cover it ever showed (up to 4 MB each).
    used: HashMap<PathBuf, Instant>,
    /// Covers uploaded in this pass (`cumulative_pass_nr`, count).
    uploads: (u64, usize),
    /// 1-entry fast path for the active track (queried 3-4x/frame across
    /// `get_or_load`, `accent`, and `ambient`), avoiding repeated `PathBuf`
    /// hashing and `HashMap` lookups.
    last_hit: Option<ArtLastHit>,
}

struct ArtLastHit {
    path: PathBuf,
    art: Option<(egui::TextureId, u32, u32)>,
    accent: Option<Color32>,
    ambient: Option<egui::TextureId>,
    used_stamped: Instant,
}

/// ponytail: covers uploaded per frame; each is two textures of up to
/// 1024² RGBA, and a list scrolled into view used to upload them all at once.
const ART_UPLOADS_PER_FRAME: usize = 2;

/// Whether another cover may still be uploaded in `pass` (the count starts
/// over with each new pass).
fn art_upload_room(slot: &mut (u64, usize), pass: u64) -> bool {
    if slot.0 != pass {
        *slot = (pass, 0);
    }
    slot.1 < ART_UPLOADS_PER_FRAME
}

impl Drop for ArtCache {
    fn drop(&mut self) {
        if let Some(pool) = self.worker.take() {
            let (lock, cvar) = &*pool.state;
            if let Ok(mut st) = lock.lock() {
                st.closed = true;
                st.queue.clear();
                st.seen_pass.clear();
            }
            pool.queued_len.store(0, std::sync::atomic::Ordering::Relaxed);
            cvar.notify_all();
        }
    }
}

/// ponytail: at most one appearance.json write per half second while a
/// Labs slider is held.
const APPEARANCE_SAVE_EVERY: Duration = Duration::from_millis(500);

/// Whether a pending appearance change is written now: as soon as the pointer
/// is up, and while it is down no more than every `APPEARANCE_SAVE_EVERY`.
fn appearance_save_due(dirty: bool, settled: bool, last: Option<Instant>, now: Instant) -> bool {
    dirty && (settled || last.is_none_or(|t| now.saturating_duration_since(t) >= APPEARANCE_SAVE_EVERY))
}

/// Library → "Mixes with this song": whether the list built when `built.0`
/// songs' keys had been read (at `built.1`) is rebuilt now that `done` have.
/// More keys while reading: at most every 250 ms; reading over: once more.
pub(crate) fn mix_rebuild_due(built: Option<(usize, Instant)>, done: usize, reading: bool, now: Instant) -> bool {
    built.is_none_or(|(n, at)| n != done && (!reading || now.saturating_duration_since(at) >= Duration::from_millis(250)))
}

/// Covers kept before the ones not drawn lately are dropped.
const ART_CAP: usize = 256;

impl ArtCache {
    fn new() -> Self {
        Self { entries: HashMap::new(), worker: None, used: HashMap::new(), uploads: (0, 0), last_hit: None }
    }

    #[cfg(test)]
    fn memory_breakdown_for_test(&self) -> (usize, usize) {
        let mut count = 0usize;
        let mut tex_bytes = 0usize;
        for e in self.entries.values() {
            if let ArtEntry::Loaded { texture, ambient, .. } = e {
                count += 1;
                let [w1, h1] = texture.size();
                let [w2, h2] = ambient.size();
                tex_bytes += (w1 * h1 + w2 * h2) * 4;
            }
        }
        (count, tex_bytes)
    }

    /// Over `ART_CAP`, forget covers not asked for in the last 5 s; a cover
    /// still on screen is asked for every frame and stays. Pending decodes
    /// stay so their result has somewhere to land.
    fn evict(&mut self, now: Instant) {
        if self.entries.len() <= ART_CAP {
            return;
        }
        let used = &self.used;
        self.entries.retain(|p, e| matches!(e, ArtEntry::Pending)
            || used.get(p).is_some_and(|t| now.saturating_duration_since(*t) < Duration::from_secs(5)));
        let entries = &self.entries;
        self.used.retain(|p, _| entries.contains_key(p));
        self.last_hit = None;
    }

    /// Asked for and still being decoded: what a loading placeholder stands for.
    fn is_pending(&self, path: &Path) -> bool {
        matches!(self.entries.get(path), Some(ArtEntry::Pending))
    }

    /// Returns `(TextureId, width, height)` if art is available. The first
    /// call queues the file for decoding and returns `None`; a frame after it
    /// lands has it. `None` also for a file with no embedded art.
    fn get_or_load(
        &mut self,
        path: &Path,
        ctx: &egui::Context,
    ) -> Option<(egui::TextureId, u32, u32)> {
        self.poll(ctx);
        let now = Instant::now();
        if let Some(hit) = &mut self.last_hit && hit.path == path {
            if now.saturating_duration_since(hit.used_stamped) >= Duration::from_secs(1) {
                hit.used_stamped = now;
                if let Some(t) = self.used.get_mut(path) {
                    *t = now;
                }
            }
            return hit.art;
        }
        match self.used.get_mut(path) {
            Some(t) => *t = now,
            None => { self.used.insert(path.to_path_buf(), now); }
        }
        let pass = ctx.cumulative_pass_nr();
        #[cfg(test)]
        let legacy = v163r2_piece6_legacy();
        #[cfg(not(test))]
        let legacy = false;

        match self.entries.get(path) {
            Some(ArtEntry::Loaded { texture, width, height, accent, ambient }) => {
                let res = Some((texture.id(), *width, *height));
                self.last_hit = Some(ArtLastHit {
                    path: path.to_path_buf(),
                    art: res,
                    accent: Some(*accent),
                    ambient: Some(ambient.id()),
                    used_stamped: now,
                });
                return res;
            }
            Some(ArtEntry::NoArt) => {
                self.last_hit = Some(ArtLastHit {
                    path: path.to_path_buf(),
                    art: None,
                    accent: None,
                    ambient: None,
                    used_stamped: now,
                });
                return None;
            }
            Some(ArtEntry::Pending) => {
                if !legacy && let Some(pool) = &self.worker {
                    let (lock, _) = &*pool.state;
                    if let Ok(mut st) = lock.lock() {
                        st.current_pass = st.current_pass.max(pass);
                        if let Some(prev_pass) = st.seen_pass.get_mut(path)
                            && *prev_pass != pass
                        {
                            *prev_pass = pass;
                            if st.queue.back().is_some_and(|b| b != path)
                                && let Some(pos) = st.queue.iter().position(|p| p == path)
                                && let Some(p) = st.queue.remove(pos)
                            {
                                st.queue.push_back(p);
                            }
                        }
                    }
                }
                return None;
            }
            None => {}
        }

        let pool = self.worker.get_or_insert_with(|| Self::spawn_worker(ctx.clone()));
        let queued = {
            let (lock, cvar) = &*pool.state;
            if let Ok(mut st) = lock.lock() {
                if st.closed {
                    false
                } else {
                    st.current_pass = st.current_pass.max(pass);
                    if !st.seen_pass.contains_key(path) {
                        st.queue.push_back(path.to_path_buf());
                        pool.queued_len.store(st.queue.len(), std::sync::atomic::Ordering::Relaxed);
                    }
                    st.seen_pass.insert(path.to_path_buf(), pass);
                    cvar.notify_one();
                    true
                }
            } else {
                false
            }
        };
        let entry = if queued { ArtEntry::Pending } else { ArtEntry::NoArt };
        self.entries.insert(path.to_path_buf(), entry);
        None
    }

    fn spawn_worker(ctx: egui::Context) -> ArtWorkerPool {
        #[cfg(test)]
        let legacy = v163r2_piece6_legacy();
        #[cfg(not(test))]
        let legacy = false;
        let n_workers = if legacy { 1 } else { 2 };

        let state = std::sync::Arc::new((
            std::sync::Mutex::new(ArtWorkState {
                queue: std::collections::VecDeque::new(),
                seen_pass: HashMap::new(),
                current_pass: 0,
                closed: false,
            }),
            std::sync::Condvar::new(),
        ));
        let queued_len = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let in_flight = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        #[cfg(test)]
        let decoded_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        #[cfg(test)]
        let skipped_count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let (done_tx, done_rx) = std::sync::mpsc::channel::<ArtDone>();

        for idx in 0..n_workers {
            let st_arc = std::sync::Arc::clone(&state);
            let qlen = std::sync::Arc::clone(&queued_len);
            let inflight = std::sync::Arc::clone(&in_flight);
            #[cfg(test)]
            let dec_cnt = std::sync::Arc::clone(&decoded_count);
            #[cfg(test)]
            let skp_cnt = std::sync::Arc::clone(&skipped_count);
            let tx = done_tx.clone();
            let ctx_w = ctx.clone();
            let name = if n_workers == 1 { "art-decode".to_string() } else { format!("art-decode-{idx}") };
            let spawned = std::thread::Builder::new().name(name).spawn(move || {
                loop {
                    let (path, stale) = {
                        let (lock, cvar) = &*st_arc;
                        let mut st = match lock.lock() {
                            Ok(g) => g,
                            Err(e) => e.into_inner(),
                        };
                        while st.queue.is_empty() && !st.closed {
                            st = match cvar.wait(st) {
                                Ok(g) => g,
                                Err(e) => e.into_inner(),
                            };
                        }
                        if st.closed {
                            break;
                        }
                        let popped = if legacy {
                            st.queue.pop_front()
                        } else {
                            st.queue.pop_back()
                        };
                        let Some(path) = popped else { continue };
                        qlen.store(st.queue.len(), std::sync::atomic::Ordering::Relaxed);
                        let seen = st.seen_pass.remove(&path).unwrap_or(st.current_pass);
                        let stale = !legacy && st.current_pass.saturating_sub(seen) >= 2;
                        inflight.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                        (path, stale)
                    };
                    if stale {
                        #[cfg(test)]
                        skp_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let stop = tx.send(ArtDone::Skipped(path)).is_err();
                        inflight.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                        if stop {
                            break;
                        }
                        continue;
                    }
                    let art = Self::decode(&path);
                    #[cfg(test)]
                    dec_cnt.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let stop = tx.send(ArtDone::Decoded(path, art)).is_err();
                    inflight.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
                    if stop {
                        break;
                    }
                    ctx_w.request_repaint();
                }
            });
            if let Err(e) = spawned {
                mlog!("art decoder thread failed to start: {e}");
            }
        }

        ArtWorkerPool {
            state,
            queued_len,
            in_flight,
            rx: done_rx,
            #[cfg(test)]
            decoded_count,
            #[cfg(test)]
            skipped_count,
        }
    }

    /// Upload whatever the decoder has finished.
    fn poll(&mut self, ctx: &egui::Context) {
        let Some(pool) = &self.worker else { return };
        #[cfg(test)]
        let legacy = v163r2_piece6_legacy();
        #[cfg(not(test))]
        let legacy = false;
        if !legacy && pool.queued_len.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            let pass = ctx.cumulative_pass_nr();
            let (lock, _) = &*pool.state;
            if let Ok(mut st) = lock.lock() {
                st.current_pass = st.current_pass.max(pass);
            }
        }
        let pass = ctx.cumulative_pass_nr();
        loop {
            // The rest wait in the channel for the next frames.
            if !art_upload_room(&mut self.uploads, pass) {
                ctx.request_repaint();
                break;
            }
            let Ok(msg) = pool.rx.try_recv() else { break };
            match msg {
                ArtDone::Decoded(path, art) => {
                    let entry = match art {
                        Some(d) => {
                            self.uploads.1 += 1;
                            let [w, h] = d.image.size;
                            let name = path.to_string_lossy().into_owned();
                            ArtEntry::Loaded {
                                texture: ctx.load_texture(format!("art:{name}"), d.image, egui::TextureOptions::LINEAR),
                                width: w as u32,
                                height: h as u32,
                                accent: d.accent,
                                ambient: ctx.load_texture(format!("ambient:{name}"), d.ambient, egui::TextureOptions::LINEAR),
                            }
                        }
                        None => ArtEntry::NoArt,
                    };
                    self.entries.insert(path, entry);
                    self.last_hit = None;
                }
                ArtDone::Skipped(path) => {
                    if matches!(self.entries.get(&path), Some(ArtEntry::Pending)) {
                        self.entries.remove(&path);
                        self.last_hit = None;
                        if self.used.get(&path).is_some_and(|t| t.elapsed() < Duration::from_millis(100)) {
                            ctx.request_repaint();
                        }
                    }
                }
            }
        }
        self.evict(Instant::now());
    }

    /// The per-track UI accent derived from the cover art (a tint of the brand
    /// accent), or `None` if the track has no art or isn't loaded yet.
    fn accent(&self, path: &Path) -> Option<Color32> {
        if let Some(hit) = &self.last_hit && hit.path == path {
            return hit.accent;
        }
        match self.entries.get(path)? {
            ArtEntry::Loaded { accent, .. } => Some(*accent),
            ArtEntry::NoArt | ArtEntry::Pending => None,
        }
    }

    /// The blurred backdrop for a loaded cover.
    fn ambient(&self, path: &Path) -> Option<egui::TextureId> {
        if let Some(hit) = &self.last_hit && hit.path == path {
            return hit.ambient;
        }
        match self.entries.get(path)? {
            ArtEntry::Loaded { ambient, .. } => Some(ambient.id()),
            ArtEntry::NoArt | ArtEntry::Pending => None,
        }
    }

    /// True when we already know the answer (loaded or confirmed no-art).
    #[allow(dead_code)]
    fn is_known(&self, path: &Path) -> bool { self.entries.contains_key(path) }

    /// True when the file has art that has been successfully loaded.
    #[allow(dead_code)]
    fn has_art(&self, path: &Path) -> bool {
        matches!(self.entries.get(path), Some(ArtEntry::Loaded { .. }))
    }

    fn decode(path: &Path) -> Option<DecodedArt> {
        let bytes = Self::extract_bytes(path)?;
        let mut img = image::load_from_memory(&bytes).ok()?.to_rgba8();
        let accent = Self::vibrant_accent(&img);
        // Nothing draws a cover much over 1000 px; a 3000 px scan costs nine
        // times the upload for nothing.
        let (w, h) = img.dimensions();
        if w.max(h) > 1024 {
            let k = 1024.0 / w.max(h) as f32;
            img = image::imageops::resize(&img, ((w as f32 * k) as u32).max(1), ((h as f32 * k) as u32).max(1),
                image::imageops::FilterType::Triangle);
        }
        let (w, h) = img.dimensions();
        let pixels: Vec<egui::Color32> = img.pixels()
            .map(|p| egui::Color32::from_rgba_unmultiplied(p.0[0], p.0[1], p.0[2], p.0[3]))
            .collect();
        let image = egui::ColorImage { size: [w as usize, h as usize], pixels };
        // Blurred once here, at 40×40; the GPU's linear filter does the rest.
        let small = image::imageops::resize(&img, 40, 40, image::imageops::FilterType::Triangle);
        let soft = image::imageops::blur(&small, 4.0);
        let pixels: Vec<egui::Color32> = soft.pixels()
            .map(|p| egui::Color32::from_rgb(p.0[0], p.0[1], p.0[2]))
            .collect();
        let ambient = egui::ColorImage { size: [40, 40], pixels };
        Some(DecodedArt { image, accent, ambient })
    }

    /// Derive a UI accent from cover art: sample the image, weight each pixel by
    /// saturation × brightness so vivid colours win over muddy/dark ones,
    /// average, lift if too dark for a dark UI, then blend 55% toward the art
    /// colour and 45% toward Kugelblitz — so the result is always a *tint of the
    /// brand accent*, never an arbitrary clashing colour. Falls back to the pure
    /// brand accent for grayscale / low-colour art.
    fn vibrant_accent(img: &image::RgbaImage) -> Color32 {
        let (w, h) = img.dimensions();
        let step = ((w.max(h) / 64).max(1)) as usize; // cap at ~64 samples/axis
        let (mut r, mut g, mut b, mut wsum) = (0f32, 0f32, 0f32, 0f32);
        for y in (0..h as usize).step_by(step) {
            for x in (0..w as usize).step_by(step) {
                let p = img.get_pixel(x as u32, y as u32).0;
                if p[3] < 128 { continue; } // skip transparent
                let (rf, gf, bf) = (p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0);
                let max = rf.max(gf).max(bf);
                let min = rf.min(gf).min(bf);
                let sat = if max <= 0.0 { 0.0 } else { (max - min) / max };
                let weight = sat * max; // vivid AND not too dark
                r += rf * weight; g += gf * weight; b += bf * weight; wsum += weight;
            }
        }
        if wsum < 1e-3 {
            return pal::ACCENT; // grayscale / no vivid colour
        }
        let (mut rr, mut gg, mut bb) = (r / wsum, g / wsum, b / wsum);
        // Keep the accent bright enough to read on the dark chrome.
        let lum = 0.299 * rr + 0.587 * gg + 0.114 * bb;
        if lum < 0.35 {
            let boost = 0.35 / lum.max(1e-3);
            rr = (rr * boost).min(1.0); gg = (gg * boost).min(1.0); bb = (bb * boost).min(1.0);
        }
        let k = pal::ACCENT;
        let mix = |art: f32, brand: u8| -> u8 {
            ((art * 0.55 + (brand as f32 / 255.0) * 0.45).clamp(0.0, 1.0) * 255.0) as u8
        };
        Color32::from_rgb(mix(rr, k.r()), mix(gg, k.g()), mix(bb, k.b()))
    }

    fn probe_tags_only(path: &Path) -> Option<lofty::file::TaggedFile> {
        if dsd::is_dsd_path(path) {
            probe_tagged(path)
        } else {
            Probe::open(path)
                .ok()?
                .options(lofty::config::ParseOptions::new().read_properties(false))
                .read()
                .ok()
        }
    }

    fn extract_bytes(path: &Path) -> Option<Vec<u8>> {
        #[cfg(test)]
        let tagged = if v163r2_piece6_legacy() {
            probe_tagged(path)
        } else {
            Self::probe_tags_only(path)
        };
        #[cfg(not(test))]
        let tagged = Self::probe_tags_only(path);
        let embedded = tagged.and_then(|tagged| {
            let tag = tagged.primary_tag().or_else(|| tagged.first_tag())?;
            let pic = tag.pictures().iter()
                .find(|p| p.pic_type() == lofty::picture::PictureType::CoverFront)
                .or_else(|| tag.pictures().first())?;
            Some(pic.data().to_vec())
        });
        // A file without a picture of its own: the cover kept beside it
        // (a YouTube song's thumbnail; see youtube::cover).
        embedded.or_else(|| std::fs::read(youtube::cover_path(path)).ok())
    }

    /// Load `path`'s art again (its cover has just arrived).
    fn forget(&mut self, path: &Path) {
        self.entries.remove(path);
        if let Some(pool) = &self.worker {
            let (lock, _) = &*pool.state;
            if let Ok(mut st) = lock.lock() {
                if let Some(pos) = st.queue.iter().position(|p| p == path) {
                    st.queue.remove(pos);
                }
                st.seen_pass.remove(path);
                pool.queued_len.store(st.queue.len(), std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod v163r2_piece6_tests {
    use super::*;

    /// Verbatim 3a03dc0 `ArtCache::decode` + `extract_bytes`.
    fn old_3a03dc0_decode(path: &Path) -> Option<DecodedArt> {
        let embedded = probe_tagged(path).and_then(|tagged| {
            let tag = tagged.primary_tag().or_else(|| tagged.first_tag())?;
            let pic = tag.pictures().iter()
                .find(|p| p.pic_type() == lofty::picture::PictureType::CoverFront)
                .or_else(|| tag.pictures().first())?;
            Some(pic.data().to_vec())
        });
        let bytes = embedded.or_else(|| std::fs::read(youtube::cover_path(path)).ok())?;
        let mut img = image::load_from_memory(&bytes).ok()?.to_rgba8();
        let accent = ArtCache::vibrant_accent(&img);
        let (w, h) = img.dimensions();
        if w.max(h) > 1024 {
            let k = 1024.0 / w.max(h) as f32;
            img = image::imageops::resize(&img, ((w as f32 * k) as u32).max(1), ((h as f32 * k) as u32).max(1),
                image::imageops::FilterType::Triangle);
        }
        let (w, h) = img.dimensions();
        let pixels: Vec<egui::Color32> = img.pixels()
            .map(|p| egui::Color32::from_rgba_unmultiplied(p.0[0], p.0[1], p.0[2], p.0[3]))
            .collect();
        let image = egui::ColorImage { size: [w as usize, h as usize], pixels };
        let small = image::imageops::resize(&img, 40, 40, image::imageops::FilterType::Triangle);
        let soft = image::imageops::blur(&small, 4.0);
        let pixels: Vec<egui::Color32> = soft.pixels()
            .map(|p| egui::Color32::from_rgb(p.0[0], p.0[1], p.0[2]))
            .collect();
        let ambient = egui::ColorImage { size: [40, 40], pixels };
        Some(DecodedArt { image, accent, ambient })
    }

    fn write_mp3_with_cover(path: &Path, mpeg_frames: usize, side: u32, seed: u32, as_jpeg: bool) {
        use lofty::tag::TagExt as _;
        let mut mp3 = Vec::with_capacity(mpeg_frames * 417);
        for _ in 0..mpeg_frames {
            mp3.extend_from_slice(&[0xFF, 0xFB, 0x90, 0x64]);
            mp3.resize(mp3.len() + 413, 0u8);
        }
        std::fs::write(path, &mp3).unwrap();

        let img = image::RgbaImage::from_fn(side, side, |x, y| {
            let r = ((x.wrapping_mul(17).wrapping_add(seed * 31)) & 0xFF) as u8;
            let g = ((y.wrapping_mul(29).wrapping_add(seed * 53)) & 0xFF) as u8;
            let b = (((x ^ y).wrapping_mul(13).wrapping_add(seed * 71)) & 0xFF) as u8;
            image::Rgba([r, g, b, 255])
        });
        let mut pic_bytes = Vec::new();
        let (fmt, mime) = if as_jpeg {
            let rgb = image::DynamicImage::ImageRgba8(img).to_rgb8();
            rgb.write_to(&mut std::io::Cursor::new(&mut pic_bytes), image::ImageFormat::Jpeg).unwrap();
            (image::ImageFormat::Jpeg, lofty::picture::MimeType::Jpeg)
        } else {
            img.write_to(&mut std::io::Cursor::new(&mut pic_bytes), image::ImageFormat::Png).unwrap();
            (image::ImageFormat::Png, lofty::picture::MimeType::Png)
        };
        let _ = fmt;
        let mut tag = lofty::tag::Tag::new(lofty::tag::TagType::Id3v2);
        tag.insert_text(lofty::tag::ItemKey::TrackTitle, format!("Track {seed}"));
        tag.insert_text(lofty::tag::ItemKey::AlbumTitle, format!("Album {seed}"));
        tag.push_picture(lofty::picture::Picture::new_unchecked(
            lofty::picture::PictureType::CoverFront,
            Some(mime),
            None,
            pic_bytes,
        ));
        tag.save_to_path(path, lofty::config::WriteOptions::default()).unwrap();
    }

    #[test]
    fn v163r2_piece6_art_parity_and_stale_requeue() {
        set_v163r2_piece6_legacy(false);
        let dir = std::env::temp_dir().join(format!("moosik_v163r2_p6_parity_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Exact pixel-by-pixel (`Color32`), `accent`, and `ambient` parity vs verbatim 3a03dc0:
        let p_png_big = dir.join("big_png.mp3");
        write_mp3_with_cover(&p_png_big, 64, 1400, 7, false);
        let p_jpg = dir.join("med_jpg.mp3");
        write_mp3_with_cover(&p_jpg, 64, 512, 19, true);
        let p_sidecar = dir.join("yt_song.mp3");
        std::fs::write(&p_sidecar, [0xFF, 0xFB, 0x90, 0x64]).unwrap();
        let sidecar_img = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([(x & 255) as u8, (y & 255) as u8, 180]));
        let mut sidecar_bytes = Vec::new();
        sidecar_img.write_to(&mut std::io::Cursor::new(&mut sidecar_bytes), image::ImageFormat::Jpeg).unwrap();
        std::fs::write(youtube::cover_path(&p_sidecar), &sidecar_bytes).unwrap();

        for p in [&p_png_big, &p_jpg, &p_sidecar] {
            let old = old_3a03dc0_decode(p).expect("old decode");
            let new = ArtCache::decode(p).expect("new decode");
            assert_eq!(old.image.size, new.image.size);
            assert_eq!(old.image.pixels, new.image.pixels);
            assert_eq!(old.accent, new.accent);
            assert_eq!(old.ambient.size, new.ambient.size);
            assert_eq!(old.ambient.pixels, new.ambient.pixels);
        }

        // 2. Scroll past 32 tiles across passes 0..8, stop on tiles 32..40, then scroll back to tile 0:
        let files: Vec<PathBuf> = (0..40).map(|i| {
            let p = dir.join(format!("scroll_{i:03}.mp3"));
            write_mp3_with_cover(&p, 32, 300, i as u32 + 1, false);
            p
        }).collect();

        let ctx = egui::Context::default();
        let mut cache = ArtCache::new();
        for pass_idx in 0..8 {
            let slice = &files[pass_idx * 4..(pass_idx + 1) * 4];
            let _ = ctx.run(egui::RawInput::default(), |_ctx| {
                for p in slice {
                    let _ = cache.get_or_load(p, _ctx);
                }
            });
        }
        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            let mut all_visible_loaded = true;
            let _ = ctx.run(egui::RawInput::default(), |_ctx| {
                for p in &files[32..40] {
                    if cache.get_or_load(p, _ctx).is_none() {
                        all_visible_loaded = false;
                    }
                }
            });
            if all_visible_loaded {
                break;
            }
            assert!(Instant::now() < deadline, "visible covers timed out");
            std::thread::sleep(Duration::from_millis(5));
        }

        // Drain workers until idle so any skipped `Pending` entries are reaped:
        loop {
            let idle = cache.worker.as_ref().is_none_or(|w| {
                w.queued_len.load(std::sync::atomic::Ordering::Acquire) == 0
                    && w.in_flight.load(std::sync::atomic::Ordering::Acquire) == 0
            });
            let _ = ctx.run(egui::RawInput::default(), |_ctx| cache.poll(_ctx));
            if idle {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }

        // Now scroll back to tile 0 (which was skipped earlier if not already decoded) and verify it loads cleanly!
        let deadline2 = Instant::now() + Duration::from_secs(10);
        loop {
            let mut got = None;
            let _ = ctx.run(egui::RawInput::default(), |_ctx| {
                got = cache.get_or_load(&files[0], _ctx);
            });
            if let Some((_, w, h)) = got {
                assert_eq!((w, h), (300, 300));
                let ref0 = old_3a03dc0_decode(&files[0]).unwrap();
                assert_eq!(cache.accent(&files[0]), Some(ref0.accent));
                break;
            }
            assert!(Instant::now() < deadline2, "re-queued tile[0] timed out");
            std::thread::sleep(Duration::from_millis(5));
        }

        drop(cache);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "Piece 6 F6 album-wall cover scroll-stop latency alternating Old/New benchmark"]
    fn v163r2_piece6_art_scroll_ab_bench() {
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                set_v163r2_piece6_legacy(false);
            }
        }
        let _g = ResetGuard;

        let dir = std::env::temp_dir().join(format!("moosik_v163r2_p6_bench_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // 160 synthetic albums: 400 MPEG frames (~10.4 s MP3 stream) + 600x600 RGB PNG cover art each.
        let n_albums = 160usize;
        let files: Vec<PathBuf> = {
            use rayon::prelude::*;
            (0..n_albums).into_par_iter().map(|i| {
                let p = dir.join(format!("album_{i:03}.mp3"));
                write_mp3_with_cover(&p, 400, 600, i as u32 + 100, false);
                p
            }).collect()
        };
        let expected_accents: Vec<Color32> = files[140..160]
            .iter()
            .map(|p| old_3a03dc0_decode(p).unwrap().accent)
            .collect();

        let run_trial = |legacy: bool| -> (f64, f64, usize, usize) {
            set_v163r2_piece6_legacy(legacy);
            let ctx = egui::Context::default();
            let mut cache = ArtCache::new();

            // Simulate rapid scrollbar drag across 140 covers (14 passes x 10 covers, 12 ms/pass):
            for step in 0..14 {
                let slice = &files[step * 10..(step + 1) * 10];
                let _ = ctx.run(egui::RawInput::default(), |_ctx| {
                    for p in slice {
                        let _ = cache.get_or_load(p, _ctx);
                    }
                });
                std::thread::sleep(Duration::from_millis(12));
            }

            // User stops scrolling on the final 20 visible album tiles (`140..160`):
            let stop_at = Instant::now();
            loop {
                let mut loaded = 0usize;
                let _ = ctx.run(egui::RawInput::default(), |_ctx| {
                    for p in &files[140..160] {
                        if cache.get_or_load(p, _ctx).is_some() {
                            loaded += 1;
                        }
                    }
                });
                if loaded == 20 {
                    break;
                }
                std::thread::sleep(Duration::from_millis(4));
            }
            let visible_ms = stop_at.elapsed().as_secs_f64() * 1e3;

            for (p, &want_acc) in files[140..160].iter().zip(&expected_accents) {
                assert_eq!(cache.accent(p), Some(want_acc));
            }

            // Wait until background workers settle completely to measure total wasted CPU work too:
            loop {
                let idle = cache.worker.as_ref().is_none_or(|w| {
                    w.queued_len.load(std::sync::atomic::Ordering::Acquire) == 0
                        && w.in_flight.load(std::sync::atomic::Ordering::Acquire) == 0
                });
                let _ = ctx.run(egui::RawInput::default(), |_ctx| cache.poll(_ctx));
                if idle {
                    break;
                }
                std::thread::sleep(Duration::from_millis(4));
            }
            let settle_ms = stop_at.elapsed().as_secs_f64() * 1e3;
            let (dec, skp) = cache.worker.as_ref().map(|w| {
                (
                    w.decoded_count.load(std::sync::atomic::Ordering::Relaxed),
                    w.skipped_count.load(std::sync::atomic::Ordering::Relaxed),
                )
            }).unwrap_or((0, 0));
            drop(cache);
            (visible_ms, settle_ms, dec, skp)
        };

        let mut vis_old = Vec::new();
        let mut vis_new = Vec::new();
        let mut set_old = Vec::new();
        let mut set_new = Vec::new();

        for pair in 0..5 {
            let order = if pair % 2 == 0 { "old->new" } else { "new->old" };
            let ((vo, so, do_, ko), (vn, sn, dn, kn)) = if pair % 2 == 0 {
                (run_trial(true), run_trial(false))
            } else {
                let n = run_trial(false);
                let o = run_trial(true);
                (o, n)
            };
            vis_old.push(vo);
            vis_new.push(vn);
            set_old.push(so);
            set_new.push(sn);
            println!(
                "PIECE6_PAIR [pair#{} {order}]: visible20 {vo:7.2}->{vn:6.2}ms | settle {so:7.2}->{sn:6.2}ms | decoded {do_:3}->{dn:3} (skipped {ko}->{kn}) | diffs=0",
                pair + 1
            );
        }

        let summarize = |name: &str, o: &mut [f64], n: &mut [f64]| {
            o.sort_by(f64::total_cmp);
            n.sort_by(f64::total_cmp);
            let (om, ow) = (o[o.len() / 2], *o.last().unwrap());
            let (nm, nw) = (n[n.len() / 2], *n.last().unwrap());
            println!(
                "PIECE6_SUMMARY [{name:<24}]: med={om:7.2} worst={ow:7.2} -> med={nm:7.2} worst={nw:7.2} ms ({:.2}x, {:+.2} ms)",
                om / nm.max(1e-6),
                nm - om,
            );
        };
        summarize("f6_scroll_stop_visible20", &mut vis_old, &mut vis_new);
        summarize("f6_scroll_worker_settle", &mut set_old, &mut set_new);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

// ---------------------------------------------------------------------------

/// Whether to start a bit-perfect device scan: only the device picker reads
/// the result, so scan when it is wanted (bit-perfect on at startup, or the
/// picker open) and neither a result nor a scan is already there.
fn wants_device_scan(wanted: bool, have_devices: bool, scanning: bool) -> bool {
    wanted && !have_devices && !scanning
}

/// A toolbar menu's width: at least `min`, at most 420 points, so a long
/// label wraps instead of clipping at large text sizes.
fn menu_width(ui: &mut egui::Ui, min: f32) {
    ui.set_min_width(min);
    // ponytail: 420 pt cap; wider text wraps (labels in a vertical layout do by default).
    ui.set_max_width(min.max(420.0));
}

/// The toast for a status message: Success when it starts "Saved",
/// "Exported", "Added"; Warning when it says anywhere (any case) "error",
/// "could not", "couldn't", "failed", "can't", "cannot", "unavailable" or
/// carries a ⚠; Info otherwise.
fn toast_for(msg: &str) -> toast::Toast {
    let low = msg.trim_start().to_lowercase().replace('\u{2019}', "'");
    let starts = |p: &[&str]| p.iter().any(|p| low.starts_with(p));
    let says = |p: &[&str]| p.iter().any(|p| low.contains(p));
    if starts(&["saved", "exported", "added"]) {
        toast::Toast::success(msg)
    } else if says(&["error", "could not", "couldn't", "failed", "can't", "cannot", "unavailable", "\u{26a0}"]) {
        toast::Toast::warning(msg)
    } else {
        toast::Toast::info(msg)
    }
}

/// Everything besides the waveform's values that shapes the seek bar's bars.
#[derive(Clone, Copy, PartialEq)]
struct WaveMeshKey {
    row_rect: egui::Rect,
    clip_rect: egui::Rect,
    ppp: f32,
    options: egui::epaint::TessellationOptions,
    /// Bars drawn in the played colour.
    played: usize,
    played_col: Color32,
    unplayed_col: Color32,
}

impl WaveMeshKey {
    fn same_geometry_and_colors(&self, other: &Self) -> bool {
        self.row_rect == other.row_rect
            && self.clip_rect == other.clip_rect
            && self.ppp == other.ppp
            && self.options == other.options
            && self.played_col == other.played_col
            && self.unplayed_col == other.unplayed_col
    }
}

struct WaveMeshCache {
    key: WaveMeshKey,
    wf: Vec<f32>,
    bar_vtx_ranges: Vec<(usize, usize)>,
    tess: egui::epaint::Tessellator,
    scratch: egui::Mesh,
    mesh: std::sync::Arc<egui::Mesh>,
}

struct MoosikApp {
    playlist: Vec<Track>,
    current_index: Option<usize>,
    play_state: PlayState,
    engine: Option<Engine>,
    volume: f32,
    seek_pos: f32,
    seeking: bool,
    status: StatusLine,
    /// Whether `status_msg` is currently the provisional "Seeking to …"
    /// notice, so `Landed` and `Failed` know the line is theirs to withdraw
    /// and do not overwrite something the app has since said.
    seek_notice: bool,
    /// Reserved: the seek notice below is the only remaining flag.
    /// rendered from.
    spectrum_window: SpectrumWindow,
    preamp_analysis: spectrum::eq_preamp::Controller,
    lyrics_window: lyrics::ui::LyricsWindow,
    tag_window: tags::ui::TagWindow,
    info_open: bool,
    /// The Info window's whole-file measurement (1.6.2).
    measure: measure::State,
    loop_mode: LoopMode,
    /// Last (volume, loop_mode) written to player.json, for change detection.
    saved_player: PlayerPrefs,
    player_save_at: Option<Instant>,
    /// The queue and resume point are also saved every 30 s when they changed,
    /// so a crash, a kill or a power cut does not lose the session's queue:
    /// when last checked, and (queue hash, pickup) as last written.
    session_save_at: Option<Instant>,
    saved_session: Option<(u64, Option<(usize, PathBuf, f32)>)>,
    /// Sleep timer: stop playback at this instant, or at the end of the current
    /// track (when `sleep_end_of_track`).
    sleep_deadline: Option<Instant>,
    sleep_end_of_track: bool,
    /// A-B repeat within the current track (loops between two positions).
    ab_a: Option<Duration>,
    ab_b: Option<Duration>,
    /// Persisted play counts and per-track bookmarks.
    stats: PlayStats,
    bookmarks: Bookmarks,
    // multi-select
    selected: HashSet<usize>,
    /// The song the last session stopped in and where: the first Play of it
    /// goes on from there.
    pickup: Option<(usize, Duration)>,
    /// What the last Clear All, removal, move or delete took away, for
    /// Undo (one step only).
    undo: Option<Undo>,
    last_clicked: Option<usize>,
    /// Playlist filter query (title / artist / album substring). Empty = no filter.
    filter_query: String,
    /// Active playlist sort column + direction (None = manual / file order).
    sort_key: Option<SortKey>,
    sort_asc: bool,
    // drag-to-reorder
    drag_src: Option<usize>,
    drag_over_row: Option<usize>,
    /// The rows a drag carries (sorted), and the grabbed row's rect with how
    /// far below its top the pointer took hold.
    drag_rows: Vec<usize>,
    drag_grab: Option<(egui::Rect, f32)>,
    // named playlist store
    playlist_store: Vec<SavedPlaylist>,
    active_saved_playlist: Option<usize>,
    show_save_playlist_input: bool,
    playlist_name_buf: String,
    // album art
    art_cache: ArtCache,
    scrobble: scrobble::Scrobbler,
    art_hover: Option<(usize, Instant)>, // (track index, time hover started)
    // bit-perfect mode
    bit_perfect: bool,
    bp_device: Option<String>,
    bp_devices: Option<Vec<bitperfect::DeviceCaps>>,
    bp_scan_rx: Option<std::sync::mpsc::Receiver<Vec<bitperfect::DeviceCaps>>>,
    // Frame limiter: wall-clock time the previous update() frame began.
    last_frame: Option<Instant>,
    /// When the previous update() returned: from then to the next one is
    /// eframe painting and the swap, so a long gap means the swap waited.
    update_end: Option<Instant>,
    /// The monitor's refresh rate: the pace of the 1.6.0 shell's transitions.
    refresh_hz: f32,
    refresh_checked: Option<Instant>,
    /// The position as last drawn (see `ShownPos`).
    shown_pos: std::cell::Cell<ShownPos>,
    /// A slider dragged in Labs: appearance.json is written when the drag
    /// ends or every half second, not every frame; and when it last was.
    appearance_dirty: bool,
    appearance_saved_at: Option<Instant>,
    /// The seek bar's track as last drawn, in physical pixels: how far the
    /// fill must move before a frame shows it moving.
    seek_px: f32,
    /// The waveform seek bar's ~1000 bars, tessellated once and reused while
    /// nothing that shapes them changes (see `WaveMeshKey`).
    wave_mesh: Option<WaveMeshCache>,
    // OS media controls (media keys + now-playing) and change-tracking so we
    // only push updates to the OS when something actually changes.
    media: media_controls::MediaOs,
    media_last_index: Option<usize>,
    media_last_state: Option<media_controls::PlaybackState>,
    media_last_push: Option<Instant>,
    media_last_progress_sec: Option<u64>,
    /// Native root window handle (`HWND` on Windows) for z-order occlusion checks.
    root_hwnd: isize,
    root_occluded: bool,
    root_ever_visible: bool,
    was_hidden_or_min: bool,
    occluded_checked: Option<Instant>,
    occluded_last_track: Option<usize>,
    occluded_dirty: bool,
    #[cfg(test)]
    occluded_override: Option<bool>,
    /// Test-only stand-in for the Win32 `(IsWindowVisible, IsIconic)` pair, so a
    /// headless harness can drive the hide-to-tray path without an HWND.
    #[cfg(test)]
    win32_flags_override: Option<(bool, bool)>,
    /// Dynamic 1 ms timer-resolution guard (`timeBeginPeriod(1)` / `timeEndPeriod(1)`).
    timer_res: TimerResGuard,
    // Appearance (palette, UI scale, accent source) — optional/persisted.
    appearance: Appearance,
    /// Labs prototypes, shared with the engine's shared-route sources.
    labs: labs::LabsHandle,
    /// Status notes as toasts above the player bar, and the UI clock
    /// (`InputState::time`) as of this frame, for pushing them.
    toasts: toast::Toasts,
    last_time: f64,
    /// Pending text-size value edited by the slider; applied to
    /// `appearance.ui_scale` only when the user clicks Apply, so dragging the
    /// slider doesn't live-resize the UI (which fights the cursor).
    ui_scale_draft: f32,
    // ReplayGain
    rg: RgSettings,
    /// Last linear gain pushed to the engine — so update_replay_gain() is a
    /// cheap no-op until something actually changes.
    rg_last_applied: f32,
    /// Per-track UI accent (a tint of the brand accent pulled from the current
    /// cover art), refreshed each frame. Drives the now-playing bar, current-row
    /// marker, and seek fill so the chrome picks up the mood of what's playing.
    track_accent: Color32,
    // Gapless playback
    /// Playlist index appended/queued ahead for a seamless hand-off, once the
    /// current track nears its end. None when nothing is queued.
    gapless_next: Option<usize>,
    /// The `current_index` we've already made a prebuffer decision for, so the
    /// decision runs once per track rather than every frame.
    gapless_tried: Option<usize>,
    /// System fonts for the picker, filled the first time the Look menu opens.
    font_list: Vec<fonts::FontEntry>,
    /// Substring filter for the font list — a machine can easily have a couple
    /// of hundred families, which is not a thing to scroll through.
    font_filter: String,
    /// The 1.6.0 shell's animation state.
    shell: shell::ShellState,
    /// A box of the whole-track view being heard (1.6.3).
    audition: Option<audition::Player>,
    /// Background hydration stream for startup `last_playlist` tracks whose
    /// tags came from `library.json` before Frame 1.
    playlist_hydrate_rx: Option<std::sync::mpsc::Receiver<(PathBuf, Track)>>,
    /// Deferred AutoEq background check fired after Frame 1 so stale network
    /// setup never races the initial frame.
    autoeq_deferred: bool,
    startup_frames: u32,
}

/// Hydrate `saved_paths` rapidly for cold start: synchronously `Track::load`
/// the active/pickup track (or all tracks when fewer than 4), populate the rest
/// from `init_lib` (zero audio-file disk opens), and return any paths needing
/// background full metadata hydration.
fn hydrate_startup_playlist(
    saved_paths: Vec<PathBuf>,
    init_lib: &library::Library,
    active_idx: Option<usize>,
) -> (Vec<Track>, Vec<PathBuf>) {
    if saved_paths.len() < 4 {
        let playlist = saved_paths.into_iter().map(Track::load).collect();
        return (playlist, Vec::new());
    }
    let by_path: HashMap<&Path, &library::Song> =
        init_lib.songs.iter().map(|s| (s.path.as_path(), s)).collect();
    let sync_idx = active_idx.filter(|&i| i < saved_paths.len()).unwrap_or(0);
    let mut playlist = Vec::with_capacity(saved_paths.len());
    let mut to_hydrate = Vec::with_capacity(saved_paths.len().saturating_sub(1));
    for (i, p) in saved_paths.into_iter().enumerate() {
        if i == sync_idx {
            playlist.push(Track::load(p));
        } else {
            to_hydrate.push(p.clone());
            match by_path.get(p.as_path()) {
                Some(song) => playlist.push(Track::from_library_song(p, song)),
                None => playlist.push(Track::stub(p)),
            }
        }
    }
    (playlist, to_hydrate)
}

fn spawn_playlist_hydrator(paths: Vec<PathBuf>) -> Option<std::sync::mpsc::Receiver<(PathBuf, Track)>> {
    if paths.is_empty() {
        return None;
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let _ = std::thread::Builder::new()
        .name("moosik-playlist-hydrate".into())
        .spawn(move || {
            for p in paths {
                let t = Track::load(p.clone());
                if tx.send((p, t)).is_err() {
                    break;
                }
            }
        });
    Some(rx)
}

impl MoosikApp {
    fn new(cc: &eframe::CreationContext) -> Self {
        let dir = moosik_dir();
        let appearance = load_appearance(&dir);
        // Install the chosen UI font before anything draws, so the window never
        // flashes the default face on the way to the chosen one.
        setup_fonts(&cc.egui_ctx, appearance.ui_font.as_deref());
        // Capture the root native window handle (used for ASIO init and occlusion checks).
        #[cfg(windows)]
        let root_hwnd = {
            use raw_window_handle::{HasWindowHandle, RawWindowHandle};
            let mut raw = 0isize;
            if let Ok(h) = cc.window_handle()
                && let RawWindowHandle::Win32(w) = h.as_raw()
            {
                raw = w.hwnd.get();
                #[cfg(feature = "asio-dsd")]
                bitperfect::asio_dsd::set_app_hwnd(raw as *mut std::ffi::c_void);
            }
            raw
        };
        #[cfg(not(windows))]
        let root_hwnd = 0isize;
        // Defer AutoEq's background check until after Frame 1 so stale network
        // setup never competes with initial launch rendering.
        let autoeq_deferred = appearance.autoeq_check && !cfg!(test);
        youtube::set_sign_in(appearance.youtube_sign_in.clone());
        if appearance.console {
            set_console(true);
        }
        apply_theme(&cc.egui_ctx, appearance.theme.is_dark());
        let mut spectrum_window = SpectrumWindow::new();
        spectrum_window.analyzer.async_cache_load = true;
        spectrum_window.analyzer.warm_store_in_background();
        if let Some(gl) = &cc.gl {
            spectrum_window.paint_eq_curves_with_gl(gl);
        }
        {
            let mut eq = spectrum_window.eq_state.lock().unwrap();
            eq.crossfeed = crossfeed_of(appearance.crossfeed);
            eq.auto_preamp = appearance.eq_auto_preamp;
            // A room correction that no longer loads is left off, not an error at start.
            eq.fir = appearance.room_fir.as_deref().and_then(|p| spectrum::fir::load(p).ok()).map(std::sync::Arc::new);
        }
        let mut engine = Engine::new(spectrum_window.sample_buf.clone(), spectrum_window.stereo_buf.clone());
        let labs = labs::LabsHandle::new(appearance.labs);
        if let Some(ref mut e) = engine {
            e.eq = Some(spectrum_window.eq_state.clone());
            e.labs = labs.clone();
            e.upsample = upsample_choice(&appearance);
            e.up_out = upsample::play::OutRate::from_setting(appearance.upsample_out);
        }
        let saved_paths = load_last_playlist();
        let raw_pickup = load_pickup();
        let pickup = raw_pickup
            .as_ref()
            .filter(|(i, p, _)| saved_paths.get(*i).is_some_and(|sp| sp == p))
            .map(|(i, _, s)| (*i, Duration::from_secs_f32(*s)));
        // Load library.json once and reuse it both to hydrate `last_playlist`
        // without opening 100+ audio files before Frame 1 and to make the
        // Library view usable immediately.
        let init_lib = library::load(&dir);
        let (playlist, hydrate_paths) =
            hydrate_startup_playlist(saved_paths, &init_lib, pickup.map(|p| p.0));
        let playlist_hydrate_rx = spawn_playlist_hydrator(hydrate_paths);
        let mut shell = shell::ShellState::default();
        shell.install_preloaded_library(init_lib);
        shell.shader_bg = cc.gl.as_deref().and_then(shader_bg::ShaderBg::new);
        let playlist_store = load_playlist_store();
        let bp_settings = bitperfect::load_settings(&dir);
        if let Some(ref mut e) = engine {
            e.bit_perfect = bp_settings.enabled;
            e.bp_device = bp_settings.device.clone();
            e.asio_driver = bp_settings.asio_driver.clone();
            e.alsa_dsd_device = bp_settings.alsa_dsd_device.clone();
            // The persisted request is a request, and nothing more. Loading it
            // must leave the session Idle with the volume unlocked and no
            // diamond — 1.4.2 set `bit_perfect` here and left the session state
            // untouched, so the two disagreed from the first frame.
            e.bp_state.requested = bp_settings.enabled;
            e.bp_state.policy = bp_settings.policy;
        }
        spectrum_window.bit_perfect = bp_settings.enabled;
        // Default the spectrum animation cap to the monitor's refresh rate
        // (clamped to the slider's range), falling back to 60 if unknown.
        let detected_hz = monitor_refresh_hz();
        if let Some(hz) = detected_hz {
            spectrum_window.max_fps = hz.clamp(1.0, 240.0);
        }
        let ui_scale_draft = appearance.ui_scale;
        let player_prefs = load_player_prefs(&dir);
        if let Some(ref mut e) = engine { e.set_volume(player_prefs.volume); e.feed_labs_volume(); }
        if let Some(ref mut e) = engine { arm_dsd_fallback(e, playback_fallback_rate(&spectrum_window)); }
        MoosikApp {
            playlist,
            current_index: pickup.map(|p| p.0),
            pickup,
            play_state: PlayState::Stopped,
            engine,
            volume: player_prefs.volume,
            seek_pos: 0.0,
            seeking: false,
            status: StatusLine::default(),
            seek_notice: false,
            spectrum_window,
            preamp_analysis: spectrum::eq_preamp::Controller::default(),
            lyrics_window: {
                let mut w = lyrics::ui::LyricsWindow::default();
                w.translation_display = appearance.lyrics_translation;
                w.set_text_size(appearance.lyrics_text_size);
                w
            },
            tag_window: tags::ui::TagWindow::default(),
            info_open: false,
            measure: Default::default(),
            loop_mode: player_prefs.loop_mode,
            saved_player: player_prefs,
            player_save_at: None,
            session_save_at: None,
            saved_session: None,
            sleep_deadline: None,
            sleep_end_of_track: false,
            ab_a: None,
            ab_b: None,
            stats: PlayStats::load(&dir),
            bookmarks: Bookmarks::load(&dir),
            selected: HashSet::new(),
            undo: None,
            last_clicked: None,
            filter_query: String::new(),
            sort_key: None,
            sort_asc: true,
            drag_src: None,
            drag_over_row: None,
            drag_rows: Vec::new(),
            drag_grab: None,
            playlist_store,
            active_saved_playlist: None,
            show_save_playlist_input: false,
            playlist_name_buf: String::new(),
            art_cache: ArtCache::new(),
            scrobble: scrobble::Scrobbler::new(&dir),
            art_hover: None,
            bit_perfect: bp_settings.enabled,
            bp_device: bp_settings.device,
            bp_devices: None,
            // With bit-perfect on, scan at startup so the picker is ready;
            // otherwise the picker starts one when it is first opened.
            bp_scan_rx: wants_device_scan(bp_settings.enabled || appearance.upsample_out != 0, false, false)
                .then(bitperfect::spawn_device_scan),
            last_frame: None,
            update_end: None,
            refresh_hz: detected_hz.unwrap_or(60.0).clamp(30.0, 240.0),
            refresh_checked: None,
            shown_pos: Default::default(),
            appearance_dirty: false,
            appearance_saved_at: None,
            seek_px: 0.0,
            wave_mesh: None,
            media: media_controls::MediaOs::new(cc),
            media_last_index: None,
            media_last_state: None,
            media_last_push: None,
            media_last_progress_sec: None,
            root_hwnd,
            root_occluded: false,
            root_ever_visible: false,
            was_hidden_or_min: false,
            occluded_checked: None,
            occluded_last_track: None,
            occluded_dirty: false,
            #[cfg(test)]
            occluded_override: None,
            #[cfg(test)]
            win32_flags_override: None,
            timer_res: TimerResGuard::default(),
            appearance,
            labs,
            toasts: toast::Toasts::new(),
            last_time: 0.0,
            ui_scale_draft,
            rg: load_rg_settings(&dir),
            rg_last_applied: 1.0,
            track_accent: pal::ACCENT,
            gapless_next: None,
            gapless_tried: None,
            font_list: Vec::new(),
            font_filter: String::new(),
            shell,
            audition: None,
            playlist_hydrate_rx,
            autoeq_deferred,
            startup_frames: 0,
        }
    }

    /// The accent for the current track: its cover-derived tint, or the brand
    /// accent when the track has no art (or it hasn't decoded yet). On the light
    /// theme the cover tint is darkened so it reads against light chrome.
    fn current_accent(&self) -> Color32 {
        let dark = self.appearance.theme.is_dark();
        if !self.appearance.art_accent {
            return pal::accent(dark);
        }
        let base = self.current_index
            .and_then(|i| self.playlist.get(i))
            .and_then(|t| self.art_cache.accent(&t.path))
            .unwrap_or(pal::accent(dark));
        if dark { base } else { dim_for_light(base) }
    }

    /// Sort the playlist by a column. Re-selecting the same column flips
    /// direction. The currently-playing track is followed to its new position;
    /// selection and any queued gapless track are cleared since indices change.
    fn sort_playlist(&mut self, key: SortKey) {
        self.forget_queue_undo();
        let asc = if self.sort_key == Some(key) { !self.sort_asc } else { !key.default_desc() };
        // Keys computed once per track (stable sort, so ties keep their
        // order exactly as the old comparator's `o.reverse()` did). Rows are
        // sorted, not tracks, so the playing row is followed exactly (a file
        // queued twice keeps its own copy).
        fn by<K: Ord>(list: &[Track], asc: bool, key: impl Fn(&Track) -> K) -> Vec<usize> {
            let mut rows: Vec<usize> = (0..list.len()).collect();
            if asc { rows.sort_by_cached_key(|&i| key(&list[i])) } else { rows.sort_by_cached_key(|&i| std::cmp::Reverse(key(&list[i]))) }
            rows
        }
        let stats = &self.stats;
        let stat = |p: &Path| stats.get(p).cloned().unwrap_or_default();
        let list = &self.playlist;
        let rows = match key {
            SortKey::Title    => by(list, asc, |t| t.title.to_lowercase()),
            SortKey::Artist   => by(list, asc, |t| t.artist.to_lowercase()),
            SortKey::Album    => by(list, asc, |t| t.album.to_lowercase()),
            SortKey::Duration => by(list, asc, |t| t.duration),
            SortKey::Plays    => by(list, asc, |t| stat(&t.path).count),
            SortKey::Recent   => by(list, asc, |t| stat(&t.path).last),
        };
        let mut old: Vec<Option<Track>> = std::mem::take(&mut self.playlist).into_iter().map(Some).collect();
        self.playlist = rows.iter().filter_map(|&i| old[i].take()).collect();
        self.current_index = self.current_index.and_then(|c| rows.iter().position(|&i| i == c));
        self.selected.clear();
        self.last_clicked = None;
        self.flush_gapless();
        self.sort_key = Some(key);
        self.sort_asc = asc;
    }

    /// Shuffle the queue: the playing song first, the rest at random, with
    /// one artist's songs kept apart where the queue allows.
    fn shuffle_playlist(&mut self) {
        self.forget_queue_undo();
        let artists: Vec<String> = self.playlist.iter().map(|t| t.artist.to_lowercase()).collect();
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64) | 1;
        let order = spread_shuffle(&artists, self.current_index, seed);
        let mut old: Vec<Option<Track>> = std::mem::take(&mut self.playlist).into_iter().map(Some).collect();
        self.playlist = order.iter().filter_map(|&i| old[i].take()).collect();
        // The playing row itself, not the first copy of its file.
        self.current_index = self.current_index.and_then(|c| order.iter().position(|&i| i == c));
        self.selected.clear();
        self.last_clicked = None;
        self.flush_gapless();
        self.sort_key = None;
    }

    /// Save volume + loop mode when they change, throttled so a volume-slider
    /// drag doesn't hammer the disk.
    fn persist_player_prefs_if_changed(&mut self) {
        let cur = PlayerPrefs { volume: self.volume, loop_mode: self.loop_mode };
        if cur == self.saved_player { return; }
        let ready = self.player_save_at
            .map(|t| t.elapsed().as_secs_f32() > 0.6)
            .unwrap_or(true);
        if ready {
            save_player_prefs(&moosik_dir(), &cur);
            self.saved_player = cur;
            self.player_save_at = Some(Instant::now());
        }
    }

    /// Mid-song, past the first seconds and short of the last: picked up next time.
    /// A pick-up from last time not played yet is kept as it is.
    fn pickup_now(&self) -> Option<(usize, PathBuf, f32)> {
        if let Some((i, at)) = self.pickup.filter(|p| self.current_index == Some(p.0)) {
            return self.playlist.get(i).map(|t| (i, t.path.clone(), at.as_secs_f32()));
        }
        self.current_index.filter(|_| self.play_state != PlayState::Stopped).and_then(|i| {
            let at = self.elapsed().as_secs_f32();
            let t = self.playlist.get(i)?;
            (at >= 5.0 && t.duration.is_none_or(|d| at < d.as_secs_f32() - 10.0)).then(|| (i, t.path.clone(), at))
        })
    }

    /// Every 30 s: write the queue and the resume point if they changed
    /// (`on_exit` alone misses a crash or a kill). One `Instant` compare per
    /// frame otherwise; the first check is 30 s after start.
    fn persist_session_if_due(&mut self) {
        let due = self.session_save_at.is_some_and(|t| t.elapsed() >= Duration::from_secs(30));
        if self.session_save_at.is_none() || due {
            self.session_save_at = Some(Instant::now());
        }
        if due {
            self.persist_session(&moosik_dir());
        }
    }

    fn persist_session(&mut self, dir: &Path) {
        let queue = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            self.playlist.iter().for_each(|t| t.path.hash(&mut h));
            h.finish()
        };
        let pickup = self.pickup_now();
        let (old_queue, old_pickup) = self.saved_session.take().map_or((None, None), |(q, p)| (Some(q), Some(p)));
        if old_queue != Some(queue) {
            save_last_playlist(dir, &self.playlist);
        }
        if old_pickup.as_ref() != Some(&pickup) {
            save_pickup(dir, &pickup);
        }
        self.saved_session = Some((queue, pickup));
    }

    /// Write appearance.json for a Labs change once the pointer is let go,
    /// or every half second while a slider is still being dragged.
    fn persist_appearance_if_dirty(&mut self, ctx: &egui::Context) {
        let settled = !ctx.input(|i| i.pointer.any_down());
        let now = Instant::now();
        if appearance_save_due(self.appearance_dirty, settled, self.appearance_saved_at, now) {
            save_appearance(&moosik_dir(), &self.appearance);
            self.appearance_dirty = false;
            self.appearance_saved_at = Some(now);
        }
    }

    /// A form of the per-track accent for playheads / hovered handles that need
    /// to pop against the accent-filled progress — brightened on dark, deepened
    /// on light.
    fn track_accent_bright(&self) -> Color32 {
        let a = self.track_accent;
        if self.appearance.theme.is_dark() {
            let m = |c: u8| (c as f32 * 0.55 + 255.0 * 0.45) as u8;
            Color32::from_rgb(m(a.r()), m(a.g()), m(a.b()))
        } else {
            let m = |c: u8| (c as f32 * 0.72) as u8;
            Color32::from_rgb(m(a.r()), m(a.g()), m(a.b()))
        }
    }

    fn add_files(&mut self) {
        let paths = rfd::FileDialog::new()
            .add_filter("Audio (containers: audio track only)", &audio_formats::import_extensions())
            .add_filter("Playlists (M3U)", &["m3u", "m3u8"])
            .set_title("Add audio files")
            .pick_files();
        if let Some(paths) = paths {
            for p in paths { self.enqueue(p); }
        }
    }

    /// Read the full details of the queue's tracks that do not have them
    /// yet, in the background, as at startup (playing one reads it at once).
    pub(crate) fn hydrate_later(&mut self) {
        let mut seen = HashSet::new();
        let waiting: Vec<PathBuf> = self.playlist.iter()
            .filter(|t| t.sample_rate.is_none() && seen.insert(t.path.as_path()))
            .map(|t| t.path.clone()).collect();
        self.playlist_hydrate_rx = spawn_playlist_hydrator(waiting);
    }

    /// A file for the queue; a playlist file adds the songs it names, a
    /// folder the audio under it.
    fn enqueue(&mut self, p: PathBuf) {
        self.forget_queue_undo();
        if p.is_dir() {
            let tracks = self.tracks_later(audio_files_under(p));
            self.playlist.extend(tracks);
            self.hydrate_later();
        } else if m3u::is_playlist(&p) {
            match m3u::read(&p) {
                Ok(list) => {
                    let n = list.len();
                    let found: Vec<PathBuf> = list.into_iter().filter(|x| x.is_file()).collect();
                    let missing = n - found.len();
                    let tracks = self.tracks_later(found);
                    self.playlist.extend(tracks);
                    self.hydrate_later();
                    if missing > 0 {
                        self.set_transient(format!("{missing} of {n} songs in the playlist were not found"));
                    }
                }
                Err(e) => self.set_transient(format!("Error: {e}")),
            }
        } else if audio_formats::is_importable(&p) {
            self.playlist.push(Track::load(p));
        }
    }

    fn add_folder(&mut self) {
        let Some(root) = rfd::FileDialog::new().set_title("Load folder").pick_folder() else { return };
        self.enqueue(root);
    }

    /// Save the queue as an M3U8 file other players can open.
    fn export_m3u(&mut self) {
        let Some(path) = rfd::FileDialog::new().add_filter("Playlist (M3U8)", &["m3u8"])
            .set_file_name("Moosik queue.m3u8").set_title("Export the queue").save_file() else { return };
        let entries: Vec<_> = self.playlist.iter()
            .map(|t| (t.path.clone(), t.duration.map(|d| d.as_secs_f32()), format!("{} - {}", t.artist, t.title)))
            .collect();
        match std::fs::write(&path, m3u::write(&entries)) {
            Ok(()) => self.set_transient(format!("Exported {} songs", entries.len())),
            Err(e) => self.set_transient(format!("Error: {}: {e}", path.display())),
        }
    }

    fn play_index(&mut self, idx: usize) {
        if idx >= self.playlist.len() {
            return;
        }
        // Never carry a stale occluded flag into a newly started track.
        self.root_occluded = false;
        self.occluded_checked = None;
        // If this track was hydrated from library.json at startup and hasn't
        // finished background probing yet, load its exact audio properties /
        // ReplayGain synchronously now (single file, < 1 ms).
        if self.playlist[idx].sample_rate.is_none() {
            let p = self.playlist[idx].path.clone();
            self.playlist[idx] = Track::load(p);
        }
        // Explicit track change rebuilds the stream — drop any gapless queue.
        self.gapless_next = None;
        self.gapless_tried = None;
        self.current_index = Some(idx);
        let track = &self.playlist[idx];
        let path = track.path.clone();
        let duration = track.duration;
        let gain = self.rg.gain_for(track, self.spectrum_window.track_analysis_for(&path));
        let is_dsd = dsd::is_dsd_path(&path);
        let title = self.playlist[idx].title.clone();
        let rate = playback_fallback_rate(&self.spectrum_window);
        let Some(engine) = self.engine.as_mut() else {
            self.play_state = PlayState::Stopped;
            self.set_transient("Error: no audio engine");
            return;
        };
        // The spectrum learns the tap's actual rate from the engine below.
        engine.replay_gain = gain;
        engine.feed_labs_volume();
        arm_dsd_fallback(engine, rate);
        // The orchestration the restart uses, at position zero. Starting a
        // track was the one open outside it: the policy ladder was written out
        // here a second time, and a failure published the typed reason and
        // released nothing — so a DSD open that failed after the ASIO driver
        // was loaded left the driver loaded and the endpoint held by a player
        // that had stopped.
        let (p1, p2) = (path.clone(), path.clone());
        let outcome = open_track(
            engine,
            // A track chosen from the playlist starts playing: nothing about
            // that request is paused.
            Opening::at(Duration::ZERO),
            is_dsd,
            move |e, o| e.play_file_at(&p1, duration, o),
            move |e, o| e.play_file_shared_at(&p2, duration, o),
        );
        // And one description of what the outcome does to the app, shared with
        // every other caller — `play_state` is set here and nowhere else in
        // this function.
        let effect = restart_effect(&outcome, false, Some(&title));
        self.play_state = effect.play_state;
        match outcome {
            RestartOutcome::Exact { .. } => {
                self.set_now_playing(idx);
                if let Some(e) = self.engine.as_ref().filter(|e| e.dsd_fallback) {
                    let label = e.dsd_label.as_deref().unwrap_or("DSD");
                    let note = e.dsd_fallback_note.as_deref().unwrap_or("DoP unavailable");
                    let line = format!(
                        "⚠ {note} — playing {label} as {} PCM — {}",
                        fmt_hz(e.last_sample_rate), self.playlist[idx].title,
                    );
                    self.set_transient(line);
                }
                self.on_track_started(&path);
            }
            // This track could not take the exact route. That is a fact about
            // this track, not a decision about the next one: the preference
            // survives untouched and the next track starts again from the top
            // of the ladder.
            RestartOutcome::Shared { .. } => {
                if let Some(line) = effect.status {
                    self.set_transient(line);
                }
                self.on_track_started(&path);
            }
            // Released by the transaction, with the reason the failure
            // actually was — not `DeviceUnavailable` for everything, which is
            // how a configuration typo was reported as a missing DAC.
            RestartOutcome::Stopped(reason) => {
                self.set_transient(format!("Error: {}", reason.message()));
                return;
            }
        }
        self.seek_pos = 0.0;
        self.seeking = false;
        let sr = self.engine.as_ref().map(|e| e.last_sample_rate).unwrap_or(44_100);
        let live = self.engine.as_ref().map_or(Some(sr), |e| e.spectrum_live_rate(&path, sr));
        self.spectrum_window.on_play_live(&self.playlist[idx].path, sr, live);
    }

    // ── Bit-perfect helpers ─────────────────────────────────────────────────

    /// The status line for a track that has just started.
    ///
    /// Derived from the session's own `Presentation`, like every other visible
    /// surface. There is no diamond in this function: `Presentation` decides
    /// whether one is warranted, and it grants one only for `PayloadExact`.
    /// Four separate call sites used to format `"💎 {desc}"` from a `bp_describe()`
    /// that answers "what is the stream", never "is it exact" — so a
    /// decimated, resampled or rounded route printed a green diamond as long
    /// as it was a device stream.
    /// Fold every boundary the device has already crossed into the UI.
    ///
    /// Called immediately before anything reads integrity state, and again in
    /// the gapless section for anything crossed since. Draining twice is free:
    /// the second call finds nothing unless the device crossed in between, and
    /// then folding it is exactly right.
    fn fold_reached_boundaries(&mut self) {
        if self.play_state != PlayState::Playing {
            return;
        }
        // A-B repeat keeps playback inside one track; there is no hand-off to
        // fold and the section below skips it for the same reason.
        if self.ab_a.is_some() && self.ab_b.is_some() {
            return;
        }
        while self.engine.as_mut().map(|e| e.bp_poll_boundary()).unwrap_or(false) {
            self.gapless_rollover();
        }
    }

    /// Put the now-playing line up and take ownership of it.
    ///
    /// The line and the headline it was rendered from come from one function
    /// and are stored together, so no caller can set one without the other.
    /// The headline stored is the fidelity sentence — `set_now_playing` used
    /// to store the whole rendered line, title and all, against which the live
    /// headline never compares equal.
    fn set_now_playing(&mut self, idx: usize) {
        let (line, headline) = self.now_playing_pair(idx);
        self.status.now_playing(line, headline);
    }

    /// Put a message up that is nobody's to regenerate.
    fn set_transient(&mut self, msg: impl Into<String>) {
        let msg = msg.into();
        self.toasts.push(toast_for(&msg), self.last_time);
        self.status.transient(msg);
    }

    /// The now-playing line, and the headline it was rendered from.
    fn now_playing_pair(&self, idx: usize) -> (String, String) {
        let title = self
            .playlist
            .get(idx)
            .map(|t| t.title.clone())
            .unwrap_or_default();
        let presentation = self.engine.as_ref().map(|e| e.bp_state.presentation());
        now_playing_status(presentation.as_ref(), &title)
    }

    #[cfg(test)]
    fn now_playing_line(&self, idx: usize) -> String {
        self.now_playing_pair(idx).0
    }

    fn save_bp_settings(&self) {
        bitperfect::save_settings(&moosik_dir(), &bitperfect::BpSettings {
            enabled: self.bit_perfect,
            device: self.bp_device.clone(),
            asio_driver: self.engine.as_ref().and_then(|e| e.asio_driver.clone()),
            alsa_dsd_device: self.engine.as_ref().and_then(|e| e.alsa_dsd_device.clone()),
            policy: self.engine.as_ref().map(|e| e.bp_state.policy).unwrap_or_default(),
        });
    }

    /// Propagate the bit-perfect flag to every component without persisting —
    /// used by the automatic fallback so a transient device failure doesn't
    /// overwrite the user's saved preference. Does not restart playback.
    fn apply_bit_perfect_runtime(&mut self, on: bool) {
        self.bit_perfect = on;
        self.spectrum_window.bit_perfect = on;
        if let Some(ref mut engine) = self.engine {
            engine.bit_perfect = on;
            // The preference and the claim are separate facts. Recording the
            // request here never colours anything green on its own; only an
            // open route with proven integrity does that.
            engine.bp_state.requested = on;
            if !on { engine.close_bp(); } // release the device
        }
    }

    /// Push the EQ state into the engine's published processing chain.
    ///
    /// The panel describes what is in the path *now*. Enabling a band, or
    /// switching the EQ off entirely, changes that — and nothing recomputed
    /// it, so the panel went on reporting whatever the chain looked like when
    /// the track started.
    fn on_eq_changed(&mut self) {
        if let Some(e) = self.engine.as_mut() {
            e.bp_refresh_processing();
        }
    }

    /// Propagate the bit-perfect flag and persist it (explicit user action).
    fn apply_bit_perfect(&mut self, on: bool) {
        self.apply_bit_perfect_runtime(on);
        self.save_bp_settings();
    }

    /// Restart the current track in the engine's current mode, preserving
    /// position and pause state. Used when toggling bit-perfect or switching
    /// output device mid-track.
    fn restart_current_track(&mut self) -> Result<(), String> {
        match self.capture_restart() {
            Some(req) => self.restart_to(&req),
            None => Ok(()),
        }
    }

    /// Everything a restart needs, read from live state.
    ///
    /// Taken as one value and before anything is torn down, because a rollback
    /// happens *after* an attempt that has already changed the state it would
    /// otherwise read. `None` means there is nothing to restart.
    fn capture_restart(&self) -> Option<RestartRequest> {
        let idx = self.current_index?;
        if self.play_state == PlayState::Stopped {
            return None;
        }
        let track = self.playlist.get(idx)?;
        Some(RestartRequest {
            index: idx,
            path: track.path.clone(),
            duration: track.duration,
            target: self.elapsed(),
            was_paused: self.play_state == PlayState::Paused,
        })
    }

    /// Restart to a captured request.
    ///
    /// Deliberately does not consult `play_state`: that check belongs to
    /// `capture_restart`, at the moment the request is taken, and having it
    /// here as well is what made the rollback in `select_bp_device` do
    /// nothing. The failed attempt had just set the app to `Stopped`, so the
    /// rollback's first statement was `return Ok(())` — the listener was told
    /// the previous output had taken the track back, and it had never been
    /// asked.
    fn restart_to(&mut self, req: &RestartRequest) -> Result<(), String> {
        let pos = req.target;
        let was_paused = req.was_paused;
        let path = req.path.clone();
        let dur = req.duration;
        let engine = self.engine.as_mut().ok_or("No audio engine")?;

        // Rodio-session restart with a real position (e.g. toggling
        // bit-perfect OFF mid-track): open + seek entirely off the UI thread.
        // Skips the play-from-0 blip and keeps every decode off the UI thread
        // — a deep hi-res FLAC seek on the UI thread here is what froze the
        // app. Device sessions (bp/DoP/native DSD) take the play_file+seek
        // path below instead.
        //
        // Where the track is going, from the planner `play_file` uses, asked
        // about this track.
        //
        // The predicate here was `bit_perfect || native_dsd_selected()`, which
        // is a question about two global preferences and is wrong in both
        // directions. A PCM file with the toggle off and an ASIO driver
        // configured for DSD was sent down the blocking `play_file` + seek
        // path, because a setting about DSD had been read as a setting about
        // this track — a deep FLAC seek on the UI thread, which is the freeze
        // the shortcut exists to avoid. And a DSD file with the toggle off and
        // no native driver was sent to `play_seeked_async`, which opens the
        // file with `rodio`: it cannot read a DSD container, so the restart
        // failed on a track that was playing perfectly well a moment earlier.
        //
        // Neither branch touches the preference. A track the device refuses
        // falls back for itself, in `play_file`, and what the listener asked
        // for stays what they asked for.
        let route = engine.route_for(&path);
        if route == Route::Shared && !engine.on_bp_stream() && pos > Duration::ZERO {
            engine.play_seeked_async(&path, pos, dur, was_paused);
            // The seek is asynchronous, so the landing is provisional and
            // `SeekOutcome::Landed` corrects it. Everything else the app owns
            // is applied through the same function as every other restart.
            return self.apply_restart(RestartOutcome::Exact { landed: pos }, was_paused);
        }

        // Open and reach the position, or leave nothing behind. The two used
        // to be separate, and a seek that failed returned an error with the
        // track playing from zero and an exclusive handle still held.
        let is_dsd = dsd::is_dsd_path(&path);
        let p1 = path.clone();
        let p2 = path.clone();
        // The pause intent travels with the position, all the way to the
        // device. It used to be applied by the caller afterwards, so every
        // paused restart played a buffer first.
        let outcome = open_track(
            engine,
            Opening {
                at: pos,
                paused: was_paused,
            },
            is_dsd,
            move |e, o| e.play_file_at(&p1, dur, o),
            move |e, o| e.play_file_shared_at(&p2, dur, o),
        );
        self.apply_restart(outcome, was_paused)
    }

    /// Move a playing DSD track onto a newly chosen native driver, and put it
    /// back if it will not go.
    ///
    /// The same shape as the output-device picker, because it is the same
    /// operation: a setting changes, playback has to follow it, and if it
    /// cannot then the setting and the playback both have to go back. These
    /// two did neither. They changed the driver, reported a failure, and left
    /// the listener stopped on a configuration that had just been shown not to
    /// work — with the previous driver, which had been working a moment
    /// earlier, discarded.
    ///
    /// `restore` puts the configured driver back; it is a closure because ASIO
    /// and ALSA keep theirs in different fields and nothing else about this
    /// differs.
    fn switch_native_output(&mut self, label: &str, restore: impl FnOnce(&mut Engine)) {
        let playing = self
            .engine
            .as_ref()
            .is_some_and(|e| e.dsd_native || e.dsd_mode || e.dsd_fallback);
        if !playing {
            return;
        }
        // Before the attempt, for the same reason as the output picker: the
        // attempt is what destroys the state a rollback would have to read.
        let snapshot = self.capture_restart();
        let outcome = switch_output(
            self,
            snapshot.as_ref(),
            |app| app.restart_current_track(),
            |app, req| {
                if let Some(e) = app.engine.as_mut() {
                    restore(e);
                }
                app.save_bp_settings();
                app.restart_to(req)
            },
        );
        match outcome {
            SwitchOutcome::Moved => {}
            SwitchOutcome::RolledBack { why } => {
                self.set_transient(format!("{label} unavailable: {why}"));
            }
            SwitchOutcome::Stranded { why, back } => {
                self.set_transient(format!(
                    "{label} unavailable: {why} — and the previous output would \
                     not take the track back either: {back}"
                ));
            }
        }
    }

    /// Apply a restart outcome — all of it, in one place.
    ///
    /// Route and handles are the transaction's business; this is everything
    /// the app owns: the play state, the pause state, the position on the
    /// spectrum, and who owns the status line. Every caller of
    /// `restart_current_track` goes through here, so none of them can apply
    /// half of it.
    /// The current track's path, if any.
    fn current_track_path(&self) -> Option<PathBuf> {
        self.current_index
            .and_then(|i| self.playlist.get(i))
            .map(|t| t.path.clone())
    }

    fn apply_restart(
        &mut self,
        outcome: RestartOutcome,
        was_paused: bool,
    ) -> Result<(), String> {
        let title = self
            .current_index
            .and_then(|i| self.playlist.get(i))
            .map(|t| t.title.clone());
        let effect = restart_effect(&outcome, was_paused, title.as_deref());

        let state = effect.play_state;
        self.play_state = state;
        if state == PlayState::Stopped {
            // The transaction has already released everything; the app follows
            // it there rather than being left describing a session that no
            // longer exists.
            self.gapless_next = None;
            self.gapless_tried = None;
        }
        // Bookkeeping, not the pause.
        //
        // The route already came up paused: the intent travelled with the
        // position into every opener, which is the only place it can be
        // applied without a buffer going out first. What is left here is the
        // session's own record — the playback state the panel reads and the
        // elapsed-time accounting — and `Engine::pause` is where that lives.
        // This call used to *be* the pause, one statement after the route
        // started, and a statement is audible.
        if state == PlayState::Paused
            && let Some(e) = self.engine.as_mut()
        {
            e.pause();
        }
        let path = self.current_track_path();
        restart_spectrum(
            self.engine.as_ref(),
            &mut self.spectrum_window,
            path.as_deref(),
            effect.seek_to,
        );
        if let Some(line) = effect.status {
            self.set_transient(line);
        }
        match effect.error {
            Some(why) => Err(why),
            None => Ok(()),
        }
    }

    /// Toggle bit-perfect mode, restarting the current track in the new mode.
    ///
    /// It does **not** revert the toggle if the device refuses. It used to,
    /// and that is the one thing a listener who has just asked for exact
    /// output did not ask for: their setting overwritten because one file
    /// could not take it. Under Automatic or HQ the track falls back for
    /// itself and the toggle stands; under Strict it stops and the toggle
    /// still stands.
    /// The rates the picked device takes in exclusive mode (empty = not scanned yet).
    fn device_rates(&self) -> Vec<u32> {
        self.bp_devices.as_ref()
            .and_then(|ds| ds.iter().find(|d| match &self.bp_device { Some(n) => &d.name == n, None => d.is_default }))
            .map(|d| d.rates.iter().copied().filter(|&r| (44_100..=384_000).contains(&r)).collect())
            .unwrap_or_default()
    }

    fn sync_up_rates(&mut self) {
        let rates = self.device_rates();
        if let Some(e) = self.engine.as_mut() {
            e.up_rates = rates;
        }
    }

    /// Upsampled output switched (settings value, see `Appearance::upsample_out`):
    /// saved, the upsampler turned on if it was off (the device would
    /// otherwise get the mixer's linear interpolation), and the song playing
    /// moved onto the new output where it is.
    fn set_upsampled_output(&mut self, v: u32) {
        self.appearance.upsample_out = v;
        if v != 0 && self.appearance.upsample_mode == 0 {
            self.appearance.upsample_mode = 1;
        }
        save_appearance(&moosik_dir(), &self.appearance);
        self.sync_up_rates();
        let shared = self.engine.as_ref().is_some_and(|e| e.sink.is_some() && !e.on_bp_stream());
        if let Some(e) = self.engine.as_mut() {
            e.upsample = upsample_choice(&self.appearance);
            e.up_out = upsample::play::OutRate::from_setting(v);
        }
        if shared && !self.bit_perfect {
            if let Err(e) = self.restart_current_track() {
                self.set_transient(format!("Output unavailable: {e}"));
            }
        }
    }

    /// Off / ×2 / Highest / a fixed rate the device takes: one click.
    pub(crate) fn upsampled_output_ui(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let rates = self.device_rates();
        let cur = self.appearance.upsample_out;
        let mut v = cur;
        ui.label(RichText::new("Upsampled output").strong().size(12.0))
            .on_hover_text("Moosik opens the device itself, in exclusive mode, at the rate picked here, and converts each song to it with its certified filter. No change to Windows' Sound settings needed. Other apps cannot play while it holds the device, as with bit-perfect.");
        ui.add_enabled_ui(!self.bit_perfect, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut v, 0, "Off").on_hover_text("The Windows mixer, at the rate in Windows' Sound settings.");
                ui.selectable_value(&mut v, 1, "×2").on_hover_text("Twice the song's rate: 44.1 → 88.2 kHz, 48 → 96 kHz. Short filters; minimum phase proven at ×2.");
                ui.selectable_value(&mut v, 2, "Highest").on_hover_text("The highest rate the device takes and the filter reaches, the song's own family first (44.1 → 176.4 or 352.8 kHz).");
            });
            if !rates.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Fixed:").size(11.0).color(pal::text_dim(dark)));
                    for r in rates.iter().copied().filter(|&r| r > 44_100) {
                        ui.selectable_value(&mut v, r, fmt_hz(r)).on_hover_text("Every song converted to this rate (never down: a song above it plays at its own rate).");
                    }
                });
            }
        }).response.on_disabled_hover_text("Bit-perfect is on: the device plays each file at its own rate. Turn bit-perfect off to upsample.");
        let note = self.engine.as_ref().and_then(|e| match (e.upsampled_rate(), &e.up_note) {
            #[cfg(windows)]
            (Some(r), _) => e.up_stream.as_ref().map(|u| format!("Now {} exclusive on {} ({})", fmt_hz(r), u.device, u.format)),
            (None, Some(n)) if e.up_out.is_some() && !self.bit_perfect => Some(format!("On the Windows mixer instead: {n}")),
            _ => None,
        });
        if let Some(n) = note {
            ui.label(RichText::new(n).size(10.5).color(pal::text_faint(dark)));
        }
        if v != cur {
            self.set_upsampled_output(v);
        }
    }

    fn toggle_bit_perfect(&mut self) {
        let new_bp = !self.bit_perfect;
        self.apply_bit_perfect(new_bp);
        match self.restart_current_track() {
            Ok(()) => {
                // What the route turned out to be, not what was asked for.
                // Printing a diamond because the toggle went on is the whole
                // defect: the request is not the achievement.
                // A toggle that landed on a live track leaves the now-playing
                // line up — and it is the now-playing line, so it is owned as
                // one and stays true as the route settles. It used to be
                // written as a transient, which froze the sentence at the
                // moment of the toggle.
                //
                // The decision is `toggle_status`, and the condition it gets
                // right is the one this call site had wrong: a *selected*
                // track is not a *playing* one.
                match toggle_status(new_bp, self.play_state, self.current_index) {
                    ToggleStatus::NowPlaying(i) => self.set_now_playing(i),
                    ToggleStatus::Transient(msg) => self.set_transient(msg),
                }
            }
            Err(e) => {
                // The preference stands.
                //
                // This used to flip the toggle back and restart again, which
                // is the one thing a listener who has just asked for exact
                // output did not ask for: their setting was overwritten
                // because one track could not take it. A track that the device
                // refuses says nothing about the next one, and under Automatic
                // or HQ it does not even stop — `restart_current_track` has
                // already put it on the mixer for this track alone.
                self.play_state = PlayState::Stopped;
                self.set_transient(format!("Bit-perfect unavailable for this track: {e}"));
            }
        }
    }

    /// Select the bit-perfect output device (None = system default) and, if
    /// playing in bit-perfect mode, move playback onto it.
    fn select_bp_device(&mut self, device: Option<String>) {
        let old = self.bp_device.clone();
        self.bp_device = device.clone();
        if let Some(ref mut engine) = self.engine {
            engine.bp_device = device.clone();
        }
        self.sync_up_rates();
        // Upsampled output plays on the picked device too: move it there now.
        if !self.bit_perfect && self.engine.as_ref().is_some_and(|e| e.upsampled_rate().is_some()) {
            if let Some(e) = self.engine.as_mut() {
                e.rodio_stream_dirty = true;
            }
            if let Err(e) = self.restart_current_track() {
                self.set_transient(format!("Device unavailable: {e}"));
            }
        }
        self.save_bp_settings();
        // DSD plays on the picked device regardless of the bit-perfect toggle,
        // so a device change must move a running DoP session too.
        let device_in_use = self.bit_perfect
            || self.engine.as_ref().is_some_and(|e| e.dsd_mode);
        if device_in_use {
            // Taken before the attempt, because the attempt is what destroys
            // the state a rollback would otherwise have to read back.
            let snapshot = self.capture_restart();
            let old_for_rollback = old.clone();
            let outcome = switch_output(
                self,
                snapshot.as_ref(),
                |app| app.restart_current_track(),
                |app, req| {
                    // The device setting goes back first, so the restart below
                    // opens on the output being restored rather than on the
                    // one that just refused the track.
                    app.bp_device = old_for_rollback.clone();
                    if let Some(ref mut engine) = app.engine {
                        engine.bp_device = old_for_rollback;
                    }
                    app.save_bp_settings();
                    app.restart_to(req)
                },
            );
            match outcome {
                SwitchOutcome::Moved => {}
                SwitchOutcome::RolledBack { why } => {
                    self.set_transient(format!("Device unavailable: {why}"));
                    return;
                }
                SwitchOutcome::Stranded { why, back } => {
                    self.set_transient(format!(
                        "Device unavailable: {why} — and the previous output \
                         would not take the track back either: {back}"
                    ));
                    return;
                }
            }
        }
        self.set_transient(match (&self.bp_device, self.bit_perfect) {
            (Some(n), _) => format!("Output device: {n}"),
            (None, _) => "Output device: system default".to_string(),
        });
    }

    fn toggle_play_pause(&mut self) {
        self.root_occluded = false;
        self.occluded_checked = None;
        match self.play_state {
            PlayState::Playing => {
                if let Some(ref mut engine) = self.engine {
                    engine.pause();
                }
                self.play_state = PlayState::Paused;
            }
            PlayState::Paused => {
                let path = self.current_track_path();
                if let Some(ref mut engine) = self.engine {
                    resume_playback(engine, &mut self.spectrum_window, path.as_deref());
                }
                self.play_state = PlayState::Playing;
            }
            PlayState::Stopped => {
                // Play current selection or first track
                let idx = self.current_index.unwrap_or(0);
                if !self.playlist.is_empty() {
                    self.play_index(idx);
                }
            }
        }
    }

    fn stop(&mut self) {
        self.gapless_next = None;
        self.gapless_tried = None;
        if let Some(ref mut engine) = self.engine {
            engine.stop();
        }
        self.play_state = PlayState::Stopped;
        self.seek_pos = 0.0;
        // Stopping gives the line back. It used to keep it, so the refresh
        // below went on regenerating "Playing: …" for a player that had
        // stopped.
        self.status.clear();
        self.spectrum_window.on_stop();
    }

    // ── Gapless playback ────────────────────────────────────────────────────

    /// The index that will play after the current one, per the loop mode — the
    /// track to prebuffer for a seamless hand-off. None = nothing follows.
    fn upcoming_index(&self) -> Option<usize> {
        let cur = self.current_index?;
        next_in_playlist(self.loop_mode, Some(cur), self.playlist.len())
    }

    /// Once per track, when it nears its end, prebuffer the next one onto the
    /// same stream so playback continues with no gap. Requires a known duration
    /// (for the lead timing); bit-perfect additionally requires the next track
    /// to share the current rate/channels, else it's left to end normally.
    fn try_arm_gapless(&mut self) {
        let Some(cur) = self.current_index else { return };
        if self.gapless_tried == Some(cur) { return; }
        let Some(dur) = self.playlist.get(cur).and_then(|t| t.duration) else { return };
        let bp = self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(false);
        let lead = Duration::from_secs(if bp { 5 } else { 2 });
        if dur.saturating_sub(self.elapsed()) > lead { return; }

        // Decide exactly once for this track, whatever the outcome.
        self.gapless_tried = Some(cur);
        let Some(next) = self.upcoming_index() else { return };
        // Same guard as play_index: a gapless successor still waiting on the
        // startup hydrator would otherwise roll over without its ReplayGain tags.
        if self.playlist[next].sample_rate.is_none() {
            let p = self.playlist[next].path.clone();
            self.playlist[next] = Track::load(p);
        }
        let path = self.playlist[next].path.clone();
        let next_is_dsd = dsd::is_dsd_path(&path);
        let gain = self.rg.gain_for(&self.playlist[next], self.spectrum_window.track_analysis_for(&path));
        let armed = self.engine.as_mut().map(|e| {
            if e.dsd_native {
                // Native DSD (ASIO/ALSA): no gapless queue yet (first
                // hardware-validated cut keeps one session per file) — the
                // advance re-opens, reusing the output when the rate matches.
                false
            } else if e.dsd_mode {
                // DoP session: only another DSD file at the same carrier can
                // continue it (bp_queue_next_dop checks the rate) — a PCM
                // successor needs a device re-open, so no gapless.
                next_is_dsd && e.bp_queue_next_dop(&path)
            } else if e.dsd_fallback {
                // Fallback sink: another DSD track appends as decimated PCM.
                // A PCM successor restarts cleanly instead (play_index resets
                // the DSD flags and, with 💎 on, reclaims the device).
                next_is_dsd && e.append_next(&path, gain).is_ok()
            } else if bp {
                // PCM bit-perfect stream: DSD can't ride it.
                !next_is_dsd && e.bp_queue_next(&path)
            } else {
                // Plain rodio: PCM only — a DSD successor restarts through
                // play_index so it gets its DoP-first treatment and the
                // right status/flags rather than silently degrading.
                !next_is_dsd && e.append_next(&path, gain).is_ok()
            }
        }).unwrap_or(false);
        if armed { self.gapless_next = Some(next); }
    }

    /// Roll the UI/metadata over to the gapless-queued track once the device has
    /// crossed the boundary. The audio is already flowing seamlessly; this only
    /// updates the displayed track, spectrum, ReplayGain source, and position.
    fn gapless_rollover(&mut self) {
        let Some(next) = self.gapless_next.take() else { return };
        if next >= self.playlist.len() {
            // Playlist shrank under a queued hand-off — advance cleanly instead.
            self.gapless_tried = None;
            self.next_track();
            return;
        }
        let next_dur = self.playlist[next].duration;
        // What the clock and the mixer each say at the hand-off. On this route
        // the clock and a duration from the tag are all the UI goes by, so if
        // the display drifts from the music across repeats, this is the line
        // that shows by how much.
        if let Some(e) = self.engine.as_ref() {
            let route = if e.on_bp_stream() { "bit-perfect" } else { "shared" };
            let declared = self.current_index.and_then(|i| self.playlist.get(i)).and_then(|t| t.duration);
            mlog!("handoff {route}: clock {:.3}s (declared length {:?}), mixer {:.3}s into the next",
                e.elapsed().as_secs_f64(), declared, e.tap_played_secs());
        }
        // DoP (DSD) uses the same frame-boundary machinery as PCM bit-perfect;
        // DSD fallback does not, even with the global toggle on — it's really
        // on the rodio path (on_bp_stream(), not the raw flags, is the truth).
        let bp = self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(false);
        if let Some(e) = self.engine.as_mut() {
            if bp {
                e.current_duration = next_dur; // position base advanced in bp_poll_boundary
            } else {
                e.roll_normal_position(next_dur);
                // The shared route has no frame-exact boundary to report, so
                // this is where its successor stops being queued and starts
                // being the track: source, fidelity, processing chain and the
                // prepared identity all move together, at the moment the
                // listener hears the change. They did not move at all, and the
                // panel described the previous file for the whole of the next
                // one.
                e.roll_shared_source();
            }
        }
        self.current_index = Some(next);
        self.gapless_tried = None; // let the new current arm its own successor
        self.seek_pos = 0.0;
        self.on_track_started(&self.playlist[next].path.clone());
        let sr = self.playlist[next].sample_rate
            .or_else(|| self.engine.as_ref().map(|e| e.last_sample_rate))
            .unwrap_or(44_100);
        let path = self.playlist[next].path.clone();
        let title = self.playlist[next].title.clone();
        let live = self.engine.as_ref().map_or(Some(sr), |e| e.spectrum_live_rate(&path, sr));
        self.spectrum_window.on_play_live(&path, sr, live);
        let _ = (bp, &title);
        self.set_now_playing(next);
    }

    /// Discard a queued gapless hand-off (the user changed what plays next).
    /// Bit-perfect just drops the queued decode; normal mode must rebuild the
    /// current track without its appended successor (a brief gap, but only on an
    /// explicit action near a track boundary).
    fn flush_gapless(&mut self) {
        if let Some(e) = self.engine.as_mut() {
            e.queued_next = None;
            e.shared_next_gain = None;
            e.next_download_clock = None;
        }
        if self.gapless_next.take().is_none() { return; }
        self.gapless_tried = None;
        // bp_clear_next drops both the PCM and DoP gapless queues; DSD fallback
        // queued via append_next onto self.sink instead, so it must take the
        // rodio branch below even with the global toggle on (on_bp_stream()
        // reflects the actual session, not just the flags).
        let bp = self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(false);
        if bp {
            if let Some(e) = self.engine.as_ref() { e.bp_clear_next(); }
        } else if self.play_state != PlayState::Stopped
            && let Some(idx) = self.current_index {
            let path = self.playlist[idx].path.clone();
            let dur = self.playlist[idx].duration;
            let pos = self.elapsed();
            let was_paused = self.play_state == PlayState::Paused;
            if let Some(e) = self.engine.as_mut() {
                e.play_seeked_async(&path, pos, dur, was_paused);
            }
        }
    }

    /// Called whenever a track begins playing (explicit, auto-advance, or
    /// gapless roll-over): bump its play count and reset the per-track A-B loop.
    fn on_track_started(&mut self, path: &Path) {
        if let Some(t) = self.playlist.iter().find(|t| t.path == path) {
            self.scrobble.start(scrobble::Song { artist: t.artist.clone(), title: t.title.clone(), album: t.album.clone(),
                seconds: t.duration.map(|d| d.as_secs_f32()) });
        }
        self.stats.record(path);
        self.stats.save(&moosik_dir());
        self.ab_a = None;
        self.ab_b = None;
    }

    /// Cycle the A-B repeat state: unset → set A (now) → set B (now) → clear.
    fn cycle_ab_repeat(&mut self) {
        let pos = self.elapsed();
        match (self.ab_a, self.ab_b) {
            (None, _) => { self.ab_a = Some(pos); self.ab_b = None; }
            (Some(a), None) => {
                if pos > a {
                    self.ab_b = Some(pos);
                    self.flush_gapless(); // stay on this track while looping
                } else {
                    self.ab_a = Some(pos); // B must be after A — move A instead
                }
            }
            (Some(_), Some(_)) => { self.ab_a = None; self.ab_b = None; }
        }
    }

    /// Stop on a failed session, once, and stay stopped.
    ///
    /// The reason is latched into the status line and playback ends. Nothing
    /// here reopens anything: the whole point of separating a failure from an
    /// ending is that only the user restarts a track that failed. Under
    /// Repeat One the alternative is an unbounded reopen loop on the same
    /// file, which is what a user's log showed.
    fn halt_on_failure(&mut self, reason: u8) {
        if self.play_state == PlayState::Stopped {
            return; // already halted; say it once
        }
        let why = bitperfect::fault::describe(reason);
        crate::mlog!("bp      playback stopped: {why}");
        self.play_state = PlayState::Stopped;
        self.gapless_next = None;
        self.gapless_tried = None;
        if let Some(e) = self.engine.as_mut() {
            e.halt(reason);
        }
        self.set_transient(format!("⚠ Playback stopped: {why}"));
    }

    fn next_track(&mut self) {
        match next_in_playlist(self.loop_mode, self.current_index, self.playlist.len()) {
            Some(idx) => self.play_index(idx),
            // Sequential, at the end of the list.
            None if self.loop_mode == LoopMode::Sequential && self.current_index.is_some() => {
                self.stop()
            }
            None => {}
        }
    }

    /// Next, asked for: under Repeat One it still moves on. Only the end of a
    /// track repeats it.
    fn skip_next(&mut self) {
        if self.loop_mode != LoopMode::RepeatOne {
            return self.next_track();
        }
        if let Some(i) = next_in_playlist(LoopMode::RepeatAll, self.current_index, self.playlist.len()) {
            self.play_index(i);
        }
    }

    fn prev_track(&mut self) {
        if self.playlist.is_empty() {
            return;
        }
        let idx = match self.current_index {
            Some(i) if i > 0 => i - 1,
            _ => self.playlist.len() - 1,
        };
        self.play_index(idx);
    }

    /// Seek the current track to `target` (clamped to its duration), keeping
    /// the spectrum and seek-bar position in sync. Shared by the seek bar and
    /// OS media-key seeking.
    fn seek_to(&mut self, target: Duration) {
        let Some(idx) = self.current_index else { return };
        // Logged *before* each stage rather than after, so that if one of them
        // never returns the last line in the log names it. A hang leaves no
        // completion record by definition, and this path runs on the UI thread
        // — `engine.seek_to` opens and seeks a decoder here, which is the same
        // shape as the deep-FLAC stall already noted in `restart_stream`.
        let t0 = std::time::Instant::now();
        mlog!("seek    → {:.2}s: flushing gapless", target.as_secs_f64());
        // A seek reshapes the current stream — discard any gapless queue so the
        // engine and our roll-over bookkeeping can't diverge.
        self.flush_gapless();
        let dur = self.playlist[idx].duration;
        let target = dur.map_or(target, |d| target.min(d));
        let path = self.playlist[idx].path.clone();
        // The request until the engine says otherwise. On the asynchronous
        // path it stays the request — nothing has landed yet — and
        // `SeekOutcome::Landed` corrects it a frame or two later.
        let mut landed = target;
        if let Some(ref mut engine) = self.engine {
            mlog!("seek    engine.seek_to ({:.0} ms in)", t0.elapsed().as_secs_f64() * 1e3);
            // Nothing below runs on failure. Moving the spectrum and the seek
            // bar regardless is how the UI came to claim a position the decoder
            // never reached.
            match engine.seek_to(&path, target) {
                // Where the decoder is. On the bit-perfect path that is
                // `Prepared::seeked_to` — the frame the container actually
                // reached — and on a FLAC without a seek table it can be
                // seconds from the request. Publishing the request moved the
                // spectrum and the bar to a position nothing was playing from.
                Ok(at) => landed = at,
                Err(e) => {
                    mlog!("seek    failed after {:.0} ms: {e}", t0.elapsed().as_secs_f64() * 1e3);
                    // Every failing seek path now releases what it took and
                    // leaves the engine stopped, so the app stops with it. It
                    // used to stay `Playing` over an engine with no sink and
                    // no stream, which is the state where the clock keeps
                    // running and the playlist advances off the end of a track
                    // nobody is hearing.
                    self.play_state = PlayState::Stopped;
                    self.set_transient(format!("Seek failed: {e}"));
                    // The engine has put itself back; the bar and the spectrum
                    // follow it rather than staying where the pointer was.
                    let at = self.elapsed();
                    self.spectrum_window.on_seek(at.as_secs_f64());
                    self.seek_pos = dur
                        .map(|d| (at.as_secs_f32() / d.as_secs_f32().max(0.001)).clamp(0.0, 1.0))
                        .unwrap_or(0.0);
                    return;
                }
            }
        }
        mlog!("seek    spectrum on_seek ({:.0} ms in)", t0.elapsed().as_secs_f64() * 1e3);
        self.spectrum_window.on_seek(landed.as_secs_f64());
        mlog!("seek    done in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        self.seek_pos = dur
            .map(|d| (landed.as_secs_f32() / d.as_secs_f32().max(0.001)).clamp(0.0, 1.0))
            .unwrap_or(0.0);
    }

    /// Handle media-key / OS transport events drained from `self.media`.
    fn handle_media_events(&mut self) {
        use media_controls::{MediaControlEvent as E, SeekDirection};
        let events: Vec<E> = self.media.events().collect();
        for ev in events {
            match ev {
                E::Play => if self.play_state != PlayState::Playing { self.toggle_play_pause(); },
                E::Pause => if self.play_state == PlayState::Playing { self.toggle_play_pause(); },
                E::Toggle => self.toggle_play_pause(),
                E::Next => self.skip_next(),
                E::Previous => self.prev_track(),
                E::Stop => self.stop(),
                E::Seek(dir) | E::SeekBy(dir, _) => {
                    let step = match ev {
                        E::SeekBy(_, d) => d,
                        _ => Duration::from_secs(5),
                    };
                    let cur = self.elapsed();
                    let target = match dir {
                        SeekDirection::Forward => cur + step,
                        SeekDirection::Backward => cur.saturating_sub(step),
                    };
                    self.seek_to(target);
                }
                E::SetPosition(pos) => self.seek_to(pos.0),
                _ => {} // SetVolume / OpenUri / Raise / Quit — not handled
            }
        }
    }

    /// Push now-playing metadata (on track change) and playback state /
    /// progress (on state change or ~once a second) to the OS controls.
    fn sync_media_os(&mut self) {
        use media_controls::PlaybackState;
        let state = match self.play_state {
            PlayState::Playing => PlaybackState::Playing,
            PlayState::Paused => PlaybackState::Paused,
            PlayState::Stopped => PlaybackState::Stopped,
        };

        if self.current_index != self.media_last_index {
            self.media_last_index = self.current_index;
            if let Some(t) = self.current_index.and_then(|i| self.playlist.get(i)) {
                let (title, artist, album, dur) =
                    (t.display_title().to_string(), t.artist.clone(), t.album.clone(), t.duration);
                self.media.set_metadata(&title, &artist, &album, dur);
            }
            self.media_last_state = None; // force a playback push to follow
        }

        let progress = (state != PlaybackState::Stopped).then(|| self.elapsed());
        let progress_sec = progress.map(|d| d.as_secs());
        // Only push periodic 1 Hz updates while actually playing; while paused
        // push on state transition or when a seek moved the position, and while
        // stopped push only on the transition (0 WinRT SMTC calls while idle).
        let due = match state {
            PlaybackState::Playing => self.media_last_push.is_none_or(|t| t.elapsed().as_millis() >= 1000),
            PlaybackState::Paused => progress_sec != self.media_last_progress_sec,
            PlaybackState::Stopped => false,
        };
        if self.media_last_state != Some(state) || due {
            self.media_last_state = Some(state);
            self.media_last_push = Some(Instant::now());
            self.media_last_progress_sec = progress_sec;
            self.media.set_playback(state, progress);
        }
    }

    // ── ReplayGain ───────────────────────────────────────────────────────────

    /// Linear ReplayGain factor for the current track under the current mode.
    /// 1.0 (no change) when Off, when the *active* session is on the
    /// bit-perfect device stream (PCM bit-perfect, or DSD via DoP — never a
    /// gain multiply), or when no gain source is available yet (untagged
    /// track whose loudness scan hasn't finished). Deliberately checks the
    /// session's actual routing, not just the global bit-perfect toggle: a
    /// DSD track that fell back to decimated PCM plays on the ordinary rodio
    /// sink and should get RG like any other PCM track, even with 💎 on.
    fn compute_replay_gain(&self) -> f32 {
        let on_bp = self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(self.bit_perfect);
        if self.rg.mode == RgMode::Off || on_bp {
            return 1.0;
        }
        let Some(t) = self.current_index.and_then(|i| self.playlist.get(i)) else { return 1.0 };

        self.rg.gain_for(t, self.spectrum_window.track_analysis_for(&t.path))
    }

    /// Recompute and, if changed, apply the ReplayGain factor. Cheap enough to
    /// call every frame — catches track change, mode change, bit-perfect
    /// toggle, and the measured LUFS arriving mid-track.
    fn update_replay_gain(&mut self) {
        let g = self.compute_replay_gain();
        self.rg_last_applied = g;
        if let Some(e) = &mut self.engine {
            if (g - e.replay_gain).abs() > 1e-4 {
                e.set_replay_gain(g);
            }
            if let Some(gain) = &e.shared_next_gain
                && let Some(t) = self.gapless_next.and_then(|i| self.playlist.get(i))
            {
                let queued = self.rg.gain_for(t, self.spectrum_window.track_analysis_for(&t.path));
                gain.store(queued.to_bits(), std::sync::atomic::Ordering::Relaxed);
            }
        }
    }

    /// Currently-applied gain in dB (for the UI). 0.0 = unity.
    fn rg_applied_db(&self) -> f32 {
        20.0 * self.rg_last_applied.max(1e-6).log10()
    }

    fn elapsed(&self) -> Duration {
        self.engine.as_ref().map(|e| e.elapsed()).unwrap_or(Duration::ZERO)
    }

    /// The position to draw with (seek fill, clock, karaoke, beat pulse):
    /// smooth between device-buffer steps. Never for audio logic.
    pub(crate) fn elapsed_display(&self) -> Duration {
        let mut s = self.shown_pos.get();
        let d = s.show(self.elapsed(), Instant::now(), self.play_state == PlayState::Playing);
        self.shown_pos.set(s);
        d
    }

    fn current_duration(&self) -> Option<Duration> {
        self.current_index.and_then(|i| self.playlist[i].duration)
    }

    fn format_duration(d: Duration) -> String {
        let total = d.as_secs();
        format!("{:02}:{:02}", total / 60, total % 60)
    }

    // ---------------------------------------------------------------
    // Main-window sections, shared by the classic layout and the 1.6.0 shell
    // ---------------------------------------------------------------

    /// The seek row: waveform or plain track, time labels, A–B markers.
    fn seek_bar_ui(&mut self, ui: &mut egui::Ui) {
        // --- Seek bar (custom painter — full panel width, reliable click/drag) ---
        let elapsed = self.elapsed_display();
        let total = self.current_duration();
        struct DurBuf { buf: [u8; 24], len: usize }
        impl DurBuf {
            fn format(d: Duration) -> Self {
                use std::fmt::Write as _;
                let mut s = Self { buf: [0u8; 24], len: 0 };
                let secs = d.as_secs();
                let _ = write!(s, "{:02}:{:02}", secs / 60, secs % 60);
                s
            }
            fn as_str(&self) -> &str {
                std::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
            }
        }
        impl std::fmt::Write for DurBuf {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                let b = s.as_bytes();
                if self.len + b.len() > self.buf.len() {
                    return Err(std::fmt::Error);
                }
                self.buf[self.len..self.len + b.len()].copy_from_slice(b);
                self.len += b.len();
                Ok(())
            }
        }
        let elapsed_buf = DurBuf::format(elapsed);
        let elapsed_str = elapsed_buf.as_str();
        let total_buf = total.map(DurBuf::format);
        let total_str = total_buf.as_ref().map_or("--:--", DurBuf::as_str);

        // Allocate the full available width for the seek row.
        let seek_bar_h = if self.spectrum_window.waveform.is_some() { 48.0_f32 } else { 22.0_f32 };
        let (row_rect, seek_resp) = ui.allocate_exact_size(
            Vec2::new(ui.available_width(), seek_bar_h),
            egui::Sense::click_and_drag(),
        );

        // Track geometry: leave room for time labels on each side.
        let h_pad    = 10.0_f32;
        let lbl_w    = 42.0_f32; // enough for "MM:SS" in monospace 11
        let track_x0 = row_rect.left()  + h_pad + lbl_w + 6.0;
        let track_x1 = row_rect.right() - h_pad - lbl_w - 6.0;
        let track_y  = row_rect.center().y;
        self.seek_px = (track_x1 - track_x0).max(0.0) * ui.ctx().pixels_per_point();

        // 1. Sync seek_pos from engine when the user is not interacting.
        if !self.seeking
            && let Some(dur) = total
            && dur.as_secs_f32() > 0.0 {
            self.seek_pos =
                (elapsed.as_secs_f32() / dur.as_secs_f32()).clamp(0.0, 1.0);
        }

        // 2. Override with pointer position while the user is dragging or clicking.
        if (seek_resp.dragged() || seek_resp.clicked())
            && let Some(ptr) = seek_resp.interact_pointer_pos() {
            let span = (track_x1 - track_x0).max(1.0);
            self.seek_pos = ((ptr.x - track_x0) / span).clamp(0.0, 1.0);
        }
        if seek_resp.dragged() {
            self.seeking = true;
        }

        // 3. Draw the track.
        let painter = ui.painter_at(row_rect);
        let dark = ui.visuals().dark_mode;
        let fill_x = (track_x0 + self.seek_pos * (track_x1 - track_x0))
            .clamp(track_x0, track_x1);

        if let Some(wf) = self.spectrum_window.waveform.as_deref() {
            // Waveform seek bar
            let n = wf.len();
            let track_w = track_x1 - track_x0;
            let cy = track_y;
            let max_half_h = (row_rect.height() / 2.0 - 4.0).max(1.0);
            let seek_pos = self.seek_pos;
            let played_col = self.track_accent;
            let unplayed_col = pal::wave_unplayed(dark);
            let bar = |i: usize, rms: f32| {
                let x0 = track_x0 + (i as f32 / n as f32) * track_w;
                let x1 = (track_x0 + ((i + 1) as f32 / n as f32) * track_w).max(x0 + 1.0);
                let half_h = (rms * max_half_h).max(1.0);
                let col_frac = (i as f32 + 0.5) / n as f32;
                let color = if col_frac <= seek_pos { played_col } else { unplayed_col };
                egui::epaint::RectShape::filled(
                    egui::Rect::from_min_max(
                        egui::Pos2::new(x0, cy - half_h),
                        egui::Pos2::new(x1, cy + half_h),
                    ),
                    0.0, color,
                )
            };
            // Painter fade (disabled ui) and opacity recolour each shape as it
            // is added, before tessellation; a pre-tessellated mesh would not
            // match exactly, so those cases keep one shape per bar.
            if !ui.is_enabled() || painter.opacity() < 1.0 {
                for (i, &rms) in wf.iter().enumerate() {
                    painter.add(bar(i, rms));
                }
            } else {
                let ctx = ui.ctx();
                let key = WaveMeshKey {
                    row_rect,
                    clip_rect: painter.clip_rect(),
                    ppp: ctx.pixels_per_point(),
                    options: ctx.tessellation_options(|o| *o),
                    // Exactly the played/unplayed test above; it only grows with i.
                    played: (0..n).take_while(|&i| (i as f32 + 0.5) / n as f32 <= seek_pos).count(),
                    played_col,
                    unplayed_col,
                };
                let same_wf = |c: &[f32]| c.len() == wf.len() && c.iter().zip(wf).all(|(a, b)| a.to_bits() == b.to_bits());
                let mut need_full = true;
                if let Some(cache) = &mut self.wave_mesh {
                    if cache.key == key && same_wf(&cache.wf) {
                        need_full = false;
                    } else if cache.key.same_geometry_and_colors(&key)
                        && same_wf(&cache.wf)
                        && cache.bar_vtx_ranges.len() == n
                    {
                        // Only `played` moved: re-tessellate just the changed bars into
                        // `scratch` and overwrite their exact vertex ranges in-place.
                        let lo = cache.key.played.min(key.played);
                        let hi = cache.key.played.max(key.played).min(n);
                        let mesh = std::sync::Arc::make_mut(&mut cache.mesh);
                        cache.tess.set_clip_rect(key.clip_rect);
                        let mut ok = true;
                        for (i, &rms) in wf.iter().enumerate().take(hi).skip(lo) {
                            cache.scratch.clear();
                            cache.tess.tessellate_shape(egui::Shape::Rect(bar(i, rms)), &mut cache.scratch);
                            let (v0, v1) = cache.bar_vtx_ranges[i];
                            if cache.scratch.vertices.len() == v1 - v0 {
                                mesh.vertices[v0..v1].copy_from_slice(&cache.scratch.vertices);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            cache.key.played = key.played;
                            need_full = false;
                        }
                    }
                }
                if need_full {
                    // The same shapes, in the same order, through the same
                    // tessellator settings (and culling against the same clip)
                    // the frame's own tessellation would use for them.
                    let font_tex_size = ctx.fonts(|f| f.font_image_size());
                    let mut tess = egui::epaint::Tessellator::new(
                        key.ppp, key.options, font_tex_size, Vec::new(),
                    );
                    tess.set_clip_rect(key.clip_rect);
                    let mut ranges = Vec::with_capacity(n);
                    let mut mesh = self.wave_mesh.take().map(|mut c| {
                        let mut m = std::sync::Arc::try_unwrap(c.mesh).unwrap_or_default();
                        m.clear();
                        c.bar_vtx_ranges.clear();
                        ranges = c.bar_vtx_ranges;
                        m
                    }).unwrap_or_default();
                    for (i, &rms) in wf.iter().enumerate() {
                        let v0 = mesh.vertices.len();
                        tess.tessellate_shape(egui::Shape::Rect(bar(i, rms)), &mut mesh);
                        ranges.push((v0, mesh.vertices.len()));
                    }
                    self.wave_mesh = Some(WaveMeshCache {
                        key,
                        wf: wf.to_vec(),
                        bar_vtx_ranges: ranges,
                        tess,
                        scratch: egui::Mesh::default(),
                        mesh: std::sync::Arc::new(mesh),
                    });
                }
                if let Some(cache) = &self.wave_mesh
                    && !cache.mesh.is_empty() {
                    painter.add(egui::Shape::Mesh(cache.mesh.clone()));
                }
            }
            // Clip markers
            if let Some(ref analysis) = self.spectrum_window.track_analysis {
                let track_w = track_x1 - track_x0;
                for &pos in &analysis.clip_positions {
                    let x = track_x0 + pos * track_w;
                    painter.line_segment(
                        [egui::Pos2::new(x, row_rect.top() + 1.0),
                         egui::Pos2::new(x, row_rect.bottom() - 1.0)],
                        egui::Stroke::new(1.5, pal::warn(dark)),
                    );
                }
            }
            // The song's parts (from Harmony's beats): a strip along the
            // bottom, a colour and a letter a part.
            if let (Some(parts), Some(dur)) = (self.current_sections(), self.current_duration().map(|d| d.as_secs_f32()).filter(|d| *d > 0.0)) {
                let track_w = track_x1 - track_x0;
                let hue = |l: char| [Color32::from_rgb(110, 150, 255), Color32::from_rgb(255, 160, 90), Color32::from_rgb(120, 210, 150), Color32::from_rgb(220, 120, 200), Color32::from_rgb(240, 210, 100)][(l as usize - 'A' as usize) % 5];
                for s in parts {
                    let (x0, x1) = (track_x0 + s.start / dur * track_w, track_x0 + (s.end / dur).min(1.0) * track_w);
                    let strip = egui::Rect::from_min_max(egui::Pos2::new(x0 + 1.0, row_rect.bottom() - 3.0), egui::Pos2::new(x1 - 1.0, row_rect.bottom()));
                    painter.rect_filled(strip, 1.0, hue(s.label).gamma_multiply(0.8));
                    if x1 - x0 > 14.0 {
                        painter.text(egui::Pos2::new(x0 + 3.0, row_rect.bottom() - 4.0), egui::Align2::LEFT_BOTTOM, s.label.to_string(),
                            egui::FontId::proportional(9.0), hue(s.label));
                    }
                }
            }
            // A reminder that practice tempo or key is on.
            let pr = self.practice_setting();
            if !pr.is_normal() {
                let mut what = Vec::new();
                if pr.tempo != 1.0 {
                    what.push(format!("{:.0}%", pr.tempo * 100.0));
                }
                if pr.semitones != 0.0 {
                    what.push(format!("{:+.0}", pr.semitones));
                }
                painter.text(egui::Pos2::new(track_x1 - 2.0, row_rect.top() + 2.0), egui::Align2::RIGHT_TOP, what.join(" "),
                    egui::FontId::proportional(10.0), self.track_accent_bright());
            }
            // A measurement of this track (Info → Measure): clipped runs full
            // height, inter-sample overs as short ticks along the top.
            if let (Some((p, Ok(r))), Some(i)) = (&self.measure.done, self.current_index)
                && self.playlist.get(i).is_some_and(|t| t.path == *p)
                && r.seconds > 0.0
            {
                let track_w = track_x1 - track_x0;
                let at = |t: f32| track_x0 + (t as f64 / r.seconds) as f32 * track_w;
                for &t in &r.clip_at {
                    painter.line_segment([egui::Pos2::new(at(t), row_rect.top() + 1.0), egui::Pos2::new(at(t), row_rect.bottom() - 1.0)],
                        egui::Stroke::new(1.5, pal::warn(dark)));
                }
                for &t in &r.over_at {
                    painter.line_segment([egui::Pos2::new(at(t), row_rect.top() + 1.0), egui::Pos2::new(at(t), row_rect.top() + row_rect.height() * 0.35)],
                        egui::Stroke::new(1.5, pal::amber(dark)));
                }
            }
            // Playhead line (the shell's lively thumb draws its own)
            if !self.shell.own_playhead {
            painter.line_segment(
                [egui::Pos2::new(fill_x, row_rect.top() + 2.0),
                 egui::Pos2::new(fill_x, row_rect.bottom() - 2.0)],
                egui::Stroke::new(2.0, self.track_accent_bright()),
            );
            }
        } else {
            // Fallback: thin bar
            painter.rect_filled(
                egui::Rect::from_min_max(
                    egui::Pos2::new(track_x0, track_y - 2.0),
                    egui::Pos2::new(track_x1, track_y + 2.0),
                ),
                2.0,
                pal::track_bg(dark),
            );
            if fill_x > track_x0 {
                painter.rect_filled(
                    egui::Rect::from_min_max(
                        egui::Pos2::new(track_x0, track_y - 2.0),
                        egui::Pos2::new(fill_x,   track_y + 2.0),
                    ),
                    2.0,
                    self.track_accent,
                );
            }
            let hot = seek_resp.hovered() || seek_resp.dragged();
            let handle_r = if hot { 8.0_f32 } else { 6.0_f32 };
            if !self.shell.own_playhead {
                painter.circle_filled(egui::Pos2::new(fill_x, track_y), handle_r,
                    if hot { self.track_accent_bright() } else { pal::text_strong(dark) });
            }
        }
        // Time labels
        painter.text_str(
            egui::Pos2::new(row_rect.left() + h_pad, track_y),
            egui::Align2::LEFT_CENTER,
            elapsed_str,
            egui::FontId::monospace(11.0),
            pal::text(dark),
        );
        painter.text_str(
            egui::Pos2::new(row_rect.right() - h_pad, track_y),
            egui::Align2::RIGHT_CENTER,
            total_str,
            egui::FontId::monospace(11.0),
            pal::text(dark),
        );

        // A-B repeat markers on the track.
        if let Some(dur) = total {
            let ds = dur.as_secs_f32().max(0.001);
            let mark = |pos: Duration, label: &str, col: Color32| {
                let t = (pos.as_secs_f32() / ds).clamp(0.0, 1.0);
                let x = track_x0 + t * (track_x1 - track_x0);
                painter.line_segment(
                    [egui::Pos2::new(x, row_rect.top() + 3.0),
                     egui::Pos2::new(x, row_rect.bottom() - 3.0)],
                    egui::Stroke::new(2.0, col),
                );
                painter.text_str(egui::Pos2::new(x, row_rect.top() + 1.0),
                    egui::Align2::CENTER_TOP, label, egui::FontId::monospace(9.0), col);
            };
            let ab_col = pal::amber(dark);
            if let Some(a) = self.ab_a { mark(a, "A", ab_col); }
            if let Some(b) = self.ab_b { mark(b, "B", ab_col); }
        }

        // 4. Commit seek on drag-release or click.
        if seek_resp.drag_stopped() || seek_resp.clicked() {
            if let (Some(dur), Some(_idx)) = (total, self.current_index) {
                let target_secs = self.seek_pos * dur.as_secs_f32();
                self.seek_to(Duration::from_secs_f32(target_secs));
            }
            self.seeking = false;
        }
    }

    /// Transport buttons, volume and the classic toolbar with its popups.
    fn transport_toolbar_ui(&mut self, ui: &mut egui::Ui) {
        // --- Playback buttons + volume ---
        ui.horizontal(|ui| {
            ui.add_space(10.0);
            self.tb_transport(ui, true);
            ui.add_space(8.0);
            self.tb_ab(ui);
            self.tb_bookmarks(ui);
            self.tb_sleep(ui);
            ui.add_space(20.0);
            self.tb_volume(ui);
            self.tb_format(ui);

            // Open files button pushed right
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(10.0);
                self.tb_files(ui);
                ui.add_space(8.0);
                self.tb_spectrum(ui);
                ui.add_space(8.0);
                self.tb_windows(ui);
                ui.add_space(8.0);
                self.tb_bit_perfect(ui);
                ui.add_space(8.0);
                self.tb_rg(ui);
                ui.add_space(8.0);
                self.tb_log(ui);
                self.tb_look(ui);
            });
        });
    }

    fn dsd_active(&self) -> bool {
        self.engine.as_ref().is_some_and(|e| e.dsd_mode || e.dsd_native)
    }

    /// Previous, play, stop, next and the loop mode. The shell's player bar
    /// has its own previous, play, next and stop, so it asks for loop only.
    fn tb_transport(&mut self, ui: &mut egui::Ui, with_play: bool) {
        let btn = |label: &str| egui::Button::new(RichText::new(label).size(18.0)).min_size(Vec2::new(40.0, 36.0));

        if with_play && ui.add(btn("⏮")).clicked() {
            self.prev_track();
        }

        let play_label = if self.play_state == PlayState::Playing { "⏸" } else { "▶" };
        if with_play && ui.add(btn(play_label)).clicked() {
            self.toggle_play_pause();
        }

        if with_play && ui.add(btn("⏹")).on_hover_text("Stop").clicked() {
            self.stop();
        }

        if with_play && ui.add(btn("⏭")).clicked() {
            self.skip_next();
        }

        ui.add_space(8.0);
        let loop_icon = match self.loop_mode {
            LoopMode::Sequential => "➡",
            LoopMode::RepeatAll  => "🔁",
            LoopMode::RepeatOne  => "🔂",
        };
        let loop_tip = match self.loop_mode {
            LoopMode::Sequential => "Sequential (click for Repeat All)",
            LoopMode::RepeatAll  => "Repeat All (click for Repeat One)",
            LoopMode::RepeatOne  => "Repeat One (click for Sequential)",
        };
        if ui.add(btn(loop_icon)).on_hover_text(loop_tip).clicked() {
            self.cycle_loop_mode();
        }
    }

    /// Sequential, then Repeat All, then Repeat One.
    fn cycle_loop_mode(&mut self) {
        self.loop_mode = match self.loop_mode {
            LoopMode::Sequential => LoopMode::RepeatAll,
            LoopMode::RepeatAll  => LoopMode::RepeatOne,
            LoopMode::RepeatOne  => LoopMode::Sequential,
        };
        // The queued gapless track may no longer be the right next.
        self.flush_gapless();
    }

    /// A-B repeat.
    fn tb_ab(&mut self, ui: &mut egui::Ui) {
        // ── A-B repeat ───────────────────────────────────────────
        let (ab_label, ab_on) = match (self.ab_a, self.ab_b) {
            (None, _)          => ("A–B", false),
            (Some(_), None)    => ("A‥",  true),
            (Some(_), Some(_)) => ("A↔B", true),
        };
        let ab_txt = if ab_on {
            RichText::new(ab_label).size(15.0).color(pal::accent(ui.visuals().dark_mode))
        } else {
            RichText::new(ab_label).size(15.0)
        };
        let ab_tip = match (self.ab_a, self.ab_b) {
            (None, _) => "A-B repeat — click to set point A".to_string(),
            (Some(a), None) => format!("A = {} — click to set B (or clear)",
                Self::format_duration(a)),
            (Some(a), Some(b)) => format!("Looping {}–{} — click to clear",
                Self::format_duration(a), Self::format_duration(b)),
        };
        if ui.add_enabled(self.current_index.is_some(),
            egui::Button::new(ab_txt).min_size(Vec2::new(46.0, 36.0)))
            .on_hover_text(ab_tip).clicked() {
            self.cycle_ab_repeat();
        }
    }

    /// Bookmarks for the current track.
    fn tb_bookmarks(&mut self, ui: &mut egui::Ui) {
        // ── Bookmarks ────────────────────────────────────────────
        ui.menu_button(RichText::new("🔖").size(16.0), |ui| self.bookmarks_ui(ui))
            .response.on_hover_text("Bookmarks for the current track");
    }

    /// Add, jump to and remove the current track's bookmarks.
    pub(crate) fn bookmarks_ui(&mut self, ui: &mut egui::Ui) {
        menu_width(ui, 200.0);
        let cur = self.current_index.map(|i| self.playlist[i].path.clone());
        if ui.add_enabled(cur.is_some(),
            egui::Button::new("＋ Bookmark current position")).clicked() {
            if let Some(ref p) = cur {
                self.bookmarks.add(p, self.elapsed().as_secs_f32());
                self.bookmarks.save(&moosik_dir());
            }
            ui.close_menu();
        }
        if let Some(ref p) = cur
            && let Some(marks) = self.bookmarks.for_track(p).cloned()
            && !marks.is_empty() {
            ui.separator();
            let mut jump: Option<f32> = None;
            let mut remove: Option<f32> = None;
            for m in marks {
                ui.horizontal(|ui| {
                    if ui.button(format!("↪ {}",
                        Self::format_duration(Duration::from_secs_f32(m)))).clicked() {
                        jump = Some(m);
                    }
                    if ui.small_button("✕").on_hover_text("Remove").clicked() {
                        remove = Some(m);
                    }
                });
            }
            if let Some(m) = jump {
                self.seek_to(Duration::from_secs_f32(m));
                ui.close_menu();
            }
            if let Some(m) = remove {
                self.bookmarks.remove(p, m);
                self.bookmarks.save(&moosik_dir());
            }
        }
    }

    /// Sleep timer.
    fn tb_sleep(&mut self, ui: &mut egui::Ui) {
        // ── Sleep timer ──────────────────────────────────────────
        let sleep_on = self.sleep_deadline.is_some() || self.sleep_end_of_track;
        let sleep_txt = if sleep_on {
            RichText::new("💤").size(16.0).color(pal::accent(ui.visuals().dark_mode))
        } else {
            RichText::new("💤").size(16.0)
        };
        let sleep_tip = if let Some(dl) = self.sleep_deadline {
            format!("Sleep in {}", Self::format_duration(dl.saturating_duration_since(Instant::now())))
        } else if self.sleep_end_of_track {
            "Sleep at end of track".to_string()
        } else {
            "Sleep timer".to_string()
        };
        ui.menu_button(sleep_txt, |ui| self.sleep_ui(ui)).response.on_hover_text(sleep_tip);
    }

    /// Off, a number of minutes, or the end of the track.
    pub(crate) fn sleep_ui(&mut self, ui: &mut egui::Ui) {
        menu_width(ui, 150.0);
        let sleep_on = self.sleep_deadline.is_some() || self.sleep_end_of_track;
        if ui.selectable_label(!sleep_on, "Off").clicked() {
            self.sleep_deadline = None;
            self.sleep_end_of_track = false;
            ui.close_menu();
        }
        for mins in [15u64, 30, 45, 60, 90] {
            if ui.selectable_label(false, format!("{mins} minutes")).clicked() {
                self.sleep_deadline = Some(Instant::now() + Duration::from_secs(mins * 60));
                self.sleep_end_of_track = false;
                ui.close_menu();
            }
        }
        if ui.selectable_label(self.sleep_end_of_track, "End of track").clicked() {
            self.sleep_end_of_track = true;
            self.sleep_deadline = None;
            ui.close_menu();
        }
        if let Some(dl) = self.sleep_deadline {
            ui.separator();
            ui.label(RichText::new(format!("⏳ {} left",
                Self::format_duration(dl.saturating_duration_since(Instant::now()))))
                .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
        }
    }

    /// Volume, locked while an exact route is open.
    fn tb_volume(&mut self, ui: &mut egui::Ui) {
        // Volume.
        //
        // Disabled outright while an exact route is open. There is no
        // gain on that path to move — no multiply exists between the
        // decoder and the device — so a slider that appeared to work
        // was reporting a state the audio could not be in. The saved
        // preference is untouched and comes back the moment normal
        // playback resumes.
        let lock = self.engine.as_ref()
            .map(|e| (e.bp_state.volume_locked(), e.bp_state.volume_lock_reason()))
            .unwrap_or((false, None));
        let (vol_locked, lock_reason) = lock;
        ui.label(RichText::new("🔊").size(16.0));
        let mut shown = if vol_locked { 1.0 } else { self.volume };
        let vol_slider = ui.add_enabled(
            !vol_locked,
            Slider::new(&mut shown, 0.0..=1.0)
                .show_value(false)
                .trailing_fill(true),
        );
        if vol_locked {
            vol_slider.on_disabled_hover_text(
                lock_reason.unwrap_or_else(|| "Volume is locked on this route".into()));
        } else if vol_slider.changed() {
            // `set_volume` owns the predicate and refuses if the route
            // has no gain stage, so the saved value cannot be moved by
            // a control that would have no effect.
            let applied = self.engine.as_mut().is_some_and(|e| e.set_volume(shown));
            if applied {
                self.volume = shown;
            }
        }
        ui.label(
            RichText::new(if vol_locked {
                              "100% · locked on this route".to_string()
                          } else {
                              format!("{}%", (self.volume * 100.0) as u32)
                          })
                .size(12.0)
                .color(pal::text_dim(ui.visuals().dark_mode)),
        );
    }

    /// Sample rate and bitrate (or the DSD route), and momentary loudness.
    fn tb_format(&mut self, ui: &mut egui::Ui) {
        let dsd_active = self.dsd_active();
        // Sample rate + PCM bitrate indicator (or DSD/DoP equivalent)
        if self.play_state != PlayState::Stopped {
            let sr = self.engine.as_ref().map(|e| e.last_sample_rate).unwrap_or(0);
            let dsd_fallback = self.engine.as_ref().is_some_and(|e| e.dsd_fallback);
            if dsd_active || dsd_fallback {
                let dsd_label = self.engine.as_ref()
                    .and_then(|e| e.dsd_label.clone())
                    .unwrap_or_else(|| "DSD".to_string());
                let native = self.engine.as_ref().is_some_and(|e| e.dsd_native);
                let text = if native {
                    let backend = if cfg!(windows) { "ASIO" } else { "ALSA" };
                    format!("{dsd_label} native ({backend})")
                } else if dsd_active {
                    format!("{dsd_label} via DoP · {}", fmt_hz(sr))
                } else {
                    format!("{dsd_label} → {} PCM (no DoP)", fmt_hz(sr))
                };
                ui.add_space(8.0);
                ui.label(RichText::new(text)
                    .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            } else if sr > 0 {
                let pcm = self.current_index.and_then(|i| {
                    let t = &self.playlist[i];
                    Some(sr * t.channels? as u32 * t.bit_depth? as u32 / 1000)
                });
                let label = match pcm {
                    Some(kbps) => format!("{}  ·  {}kbps", fmt_hz(sr), kbps),
                    None       => fmt_hz(sr),
                };
                ui.add_space(8.0);
                ui.label(RichText::new(label).size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            }
        }

        if self.play_state != PlayState::Stopped {
            let lufs = self.spectrum_window.momentary_lufs;
            if lufs.is_finite() {
                ui.add_space(6.0);
                ui.label(RichText::new(format!("{:.1} LUFS", lufs))
                    .size(11.0).color(pal::ok(ui.visuals().dark_mode)));
            }
        }
    }

    /// Add Files and Load Folder (right to left).
    fn tb_files(&mut self, ui: &mut egui::Ui) {
        if ui.button(RichText::new("+ Add Files").size(13.0)).clicked() {
            self.add_files();
        }
        ui.add_space(4.0);
        if ui.button(RichText::new("📁 Load Folder").size(13.0)).clicked() {
            self.add_folder();
        }
    }

    /// The analyser toggle.
    fn tb_spectrum(&mut self, ui: &mut egui::Ui) {
        let spectrum_label = if self.spectrum_window.open {
            RichText::new("📊 Spectrum").size(13.0).color(pal::accent(ui.visuals().dark_mode))
        } else {
            RichText::new("📊 Spectrum").size(13.0)
        };
        if ui.button(spectrum_label).clicked() {
            self.spectrum_window.open = !self.spectrum_window.open;
        }
    }

    /// Info, Lyrics and Tags (right to left).
    fn tb_windows(&mut self, ui: &mut egui::Ui) {
        let info_enabled = self.current_index.is_some();
        let info_label = if self.info_open {
            RichText::new("ℹ Info").size(13.0).color(pal::accent(ui.visuals().dark_mode))
        } else {
            RichText::new("ℹ Info").size(13.0)
        };
        if ui.add_enabled(info_enabled, egui::Button::new(info_label)).clicked() {
            self.info_open = !self.info_open;
        }
        ui.add_space(8.0);
        let lyr_label = if self.lyrics_window.is_open() {
            RichText::new("🎤 Lyrics").size(13.0).color(pal::accent(ui.visuals().dark_mode))
        } else {
            RichText::new("🎤 Lyrics").size(13.0)
        };
        if ui.add_enabled(info_enabled, egui::Button::new(lyr_label))
            .on_hover_text(
                "Lyrics for the playing track.\n\nReads a .lrc beside the file \
                 or the file's own tags, and can look the track up on LRCLIB, NetEase and QQ Music. \
                 Saved lyrics go to a .lrc — the audio file is never modified.")
            .clicked()
        {
            self.lyrics_window.toggle();
        }
        ui.add_space(8.0);
        let tag_label = if self.tag_window.open {
            RichText::new("🏷 Tags").size(13.0).color(pal::accent(ui.visuals().dark_mode))
        } else {
            RichText::new("🏷 Tags").size(13.0)
        };
        if ui.add_enabled(info_enabled, egui::Button::new(tag_label))
            .on_hover_text(
                "Edit the playing track's tags, and see every tag it carries.\n\n\
                 Writes go to a copy which then replaces the original, and are \
                 read back and checked. DSD files are read-only here.")
            .clicked()
        {
            self.tag_window.open = !self.tag_window.open;
        }
    }

    /// The bit-perfect toggle and its output-device menu.
    fn tb_bit_perfect(&mut self, ui: &mut egui::Ui) {
        let dsd_active = self.dsd_active();
        // ── Bit-perfect: device picker (▾) + toggle ─────────────
        // right_to_left layout: the toggle is added first so it
        // sits to the right of the picker.
        // Every visible surface derives from one presentation
        // object. The glyph and the words carry the state as well
        // as the colour does, so it survives a monochrome
        // screenshot and a colour-blind reader — and "requested"
        // can never render as "achieved".
        let mut present = self.engine.as_ref()
            .map(|e| e.bp_state.presentation())
            .unwrap_or_else(|| {
                bitperfect::state::OutputSessionState::default().presentation()
            });
        // The backend's own account of the open stream — driver
        // name, dropout count — as one more *detail* line. It
        // answers "what is this stream", never "is it exact", and
        // was previously the source of four hard-coded diamonds
        // because those two questions were not separated.
        if let Some(desc) = self.engine.as_ref().and_then(|e| e.bp_describe()) {
            present.detail.push(desc);
        }
        let dark = ui.visuals().dark_mode;
        let tint = match present.badge {
            bitperfect::state::Badge::PayloadExact => Some(pal::ok(dark)),
            bitperfect::state::Badge::Pending => Some(pal::text_dim(dark)),
            bitperfect::state::Badge::ValueExact => Some(pal::accent(dark)),
            bitperfect::state::Badge::Processed
            | bitperfect::state::Badge::Unverified
            | bitperfect::state::Badge::Faulted
            | bitperfect::state::Badge::Failed => Some(pal::warn(dark)),
            bitperfect::state::Badge::Off
            | bitperfect::state::Badge::Requested => None,
        };
        let caption = format!("{} Bit-Perfect", present.badge.glyph());
        let bp_label = match tint {
            Some(c) => RichText::new(caption).size(13.0).color(c),
            None => RichText::new(caption).size(13.0),
        };

        let mut hover = present.headline.clone();
        for line in &present.detail {
            hover.push('\n');
            hover.push_str(line);
        }
        if dsd_active {
            hover.push_str(
                "\n\nDSD always takes a dedicated route — this toggle only affects \
                 PCM tracks.");
        }
        hover.push_str(
            "\n\nExactness is claimed only as far as the audio driver. What the \
             USB link and the DAC do after that is not observable from here.");

        if ui.add_enabled(!dsd_active, egui::Button::new(bp_label))
            .on_hover_text(hover).clicked() {
            self.toggle_bit_perfect();
        }

        ui.menu_button(RichText::new("🔈▾").size(13.0), |ui| self.bp_route_ui(ui))
            .response.on_hover_text("Choose the output device for bit-perfect playback");
    }

    /// The output policy and the bit-perfect device, with native DSD where
    /// built in. Classic shows it as a menu, the shell inside the badge.
    pub(crate) fn bp_route_ui(&mut self, ui: &mut egui::Ui) {
        menu_width(ui, 320.0);
        self.upsampled_output_ui(ui);
        ui.separator();
        // What to do when an exact route is impossible. The
        // choice is the user's, it is per-track in effect, and
        // it never changes the bit-perfect request itself.
        ui.label(RichText::new("When exact output is impossible")
            .strong().size(12.0));
        let current = self.engine.as_ref()
            .map(|e| e.bp_state.policy)
            .unwrap_or_default();
        let mut chosen = current;
        for p in [bitperfect::state::OutputPolicy::StrictExact,
                  bitperfect::state::OutputPolicy::PreferExact,
                  bitperfect::state::OutputPolicy::HqProcessed] {
            ui.radio_value(&mut chosen, p, p.label())
                .on_hover_text(p.describe());
        }
        if chosen != current {
            if let Some(ref mut e) = self.engine {
                // A policy change is an explicit user action and
                // is persisted; it starts applying at the next
                // track rather than reopening under playback.
                e.bp_state.policy = chosen;
            }
            self.save_bp_settings();
        }
        ui.separator();

        ui.label(RichText::new("Bit-perfect output device").strong().size(12.0));
        ui.separator();

        let track_sr = self.current_index
            .and_then(|i| self.playlist.get(i))
            .and_then(|t| t.sample_rate);

        let mut pick: Option<Option<String>> = None;
        if ui.selectable_label(self.bp_device.is_none(), "System default").clicked() {
            pick = Some(None);
            ui.close_menu();
        }
        match self.bp_devices {
            None => {
                if wants_device_scan(true, false, self.bp_scan_rx.is_some()) {
                    self.bp_scan_rx = Some(bitperfect::spawn_device_scan());
                }
                ui.add_space(2.0); ui.spinner(); ui.label(RichText::new("Scanning devices…").size(11.0));
            }
            Some(ref devs) if devs.is_empty() => {
                ui.label(RichText::new("No output devices found").size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            }
            Some(ref devs) => {
                for d in devs {
                    let selected = self.bp_device.as_deref() == Some(d.name.as_str());
                    let mut name = d.name.clone();
                    if d.is_default { name.push_str("  (default)"); }
                    // Flag devices that can't do the current track's rate.
                    let caps = match track_sr {
                        Some(sr) if !d.supports_rate(sr) =>
                            format!("{}   ⚠ no {}", d.summary(), fmt_hz(sr)),
                        _ => d.summary(),
                    };
                    let resp = ui.selectable_label(selected, name)
                        .on_hover_text(&caps);
                    ui.label(RichText::new(caps).size(10.0).color(pal::text_faint(ui.visuals().dark_mode)));
                    if resp.clicked() {
                        pick = Some(Some(d.name.clone()));
                        ui.close_menu();
                    }
                }
            }
        }
        ui.separator();
        if ui.button(RichText::new("⟳ Rescan").size(12.0)).clicked() {
            self.bp_devices = None;
            self.bp_scan_rx = Some(bitperfect::spawn_device_scan());
        }
        if let Some(dev) = pick {
            self.select_bp_device(dev);
        }

        // ── Native DSD via ASIO (asio-dsd builds) ─────────
        #[cfg(all(windows, feature = "asio-dsd"))]
        {
            ui.separator();
            ui.label(RichText::new("Native DSD (ASIO)").strong().size(12.0));
            let current = self.engine.as_ref().and_then(|e| e.asio_driver.clone());
            let mut pick_asio: Option<Option<String>> = None;
            if ui.selectable_label(current.is_none(), "Off — DSD plays via DoP")
                .clicked() {
                pick_asio = Some(None);
                ui.close_menu();
            }
            let drivers = bitperfect::asio_dsd::list_asio_drivers();
            if drivers.is_empty() {
                ui.label(RichText::new("No ASIO drivers installed")
                    .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            }
            let mut probe: Option<String> = None;
            for d in &drivers {
                let sel = current.as_deref() == Some(d.as_str());
                if ui.selectable_label(sel, d)
                    .on_hover_text("Route DSD tracks as raw native DSD through \
                                    this ASIO driver — bit-perfect up to DSD512, \
                                    no DoP carrier-rate ceiling.")
                    .clicked() {
                    pick_asio = Some(Some(d.clone()));
                    ui.close_menu();
                }
            }

            // A diagnostic, and labelled as one.
            //
            // Moosik does not play PCM over ASIO: there is no
            // renderer, so there is no setting, no transport
            // and no claim. What there is, is an answer to
            // "what would this driver take?" that comes from
            // the driver rather than from guesswork — which is
            // the question that has to be settled before a
            // renderer is worth writing. It opens the driver,
            // asks, and closes it again.
            if !drivers.is_empty() {
                ui.separator();
                ui.label(
                    RichText::new("PCM capability probe (diagnostic)")
                        .size(11.0)
                        .color(pal::text_dim(ui.visuals().dark_mode)),
                );
                for d in &drivers {
                    if ui
                        .small_button(format!("Probe {d}"))
                        .on_hover_text(
                            "Ask this driver what it can do with ordinary PCM \
                             and write the answer to the log.\n\nMoosik does \
                             not play PCM over ASIO — this changes nothing \
                             about playback.",
                        )
                        .clicked()
                    {
                        probe = Some(d.clone());
                        ui.close_menu();
                    }
                }
            }
            if let Some(d) = probe {
                // A probe result is a message, not a claim
                // about what is playing. Written straight to
                // the text, it inherited whatever owner was
                // there — including the now-playing line's —
                // and the next tick regenerated it away.
                let line = match bitperfect::asio_dsd::probe_pcm(&d) {
                        Ok(caps) => {
                            let line = caps.describe();
                            crate::mlog!("[asio-pcm] {line}");
                            format!("ASIO PCM probe — {line}")
                        }
                        Err(e) => {
                            crate::mlog!("[asio-pcm] probe failed: {e}");
                            format!("ASIO PCM probe failed: {e}")
                        }
                };
                self.set_transient(line);
            }
            if let Some(sel) = pick_asio {
                let old = self.engine.as_ref()
                    .and_then(|e| e.asio_driver.clone());
                if let Some(e) = self.engine.as_mut() { e.asio_driver = sel.clone(); }
                self.save_bp_settings();
                self.set_transient(match &sel {
                    Some(n) => format!("Native DSD via ASIO: {n}"),
                    None => "DSD output: DoP".to_string(),
                });
                self.switch_native_output("Native DSD", move |e| {
                    e.asio_driver = old;
                });
            }
        }

        // ── Native DSD via ALSA (alsa-dsd builds) ─────────
        #[cfg(all(target_os = "linux", feature = "alsa-dsd"))]
        {
            ui.separator();
            ui.label(RichText::new("Native DSD (ALSA)").strong().size(12.0));
            let current = self.engine.as_ref().and_then(|e| e.alsa_dsd_device.clone());
            let mut pick_alsa: Option<Option<String>> = None;
            if ui.selectable_label(current.is_none(), "Off — DSD plays via DoP")
                .clicked() {
                pick_alsa = Some(None);
                ui.close_menu();
            }
            let devices = bitperfect::alsa_dsd::list_dsd_devices();
            if devices.is_empty() {
                ui.label(RichText::new("No direct hw: playback devices found")
                    .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            }
            for d in devices {
                let sel = current.as_deref() == Some(d.id.as_str());
                let resp = ui.selectable_label(sel, &d.id)
                    .on_hover_text("Route DSD tracks as raw native DSD \
                                    (DSD_U32_BE/U16/U8) through this device — \
                                    no DoP carrier-rate ceiling. Needs a card \
                                    whose driver advertises DSD formats, and \
                                    exclusive hw: access.");
                if !d.desc.is_empty() {
                    ui.label(RichText::new(&d.desc).size(10.0)
                        .color(pal::text_faint(ui.visuals().dark_mode)));
                }
                if resp.clicked() {
                    pick_alsa = Some(Some(d.id.clone()));
                    ui.close_menu();
                }
            }
            if ui.button(RichText::new("⟳ Rescan").size(12.0)).clicked() {
                bitperfect::alsa_dsd::rescan_devices();
            }
            if let Some(sel) = pick_alsa {
                let old = self.engine.as_ref()
                    .and_then(|e| e.alsa_dsd_device.clone());
                if let Some(e) = self.engine.as_mut() { e.alsa_dsd_device = sel.clone(); }
                self.save_bp_settings();
                self.set_transient(match &sel {
                    Some(n) => format!("Native DSD via ALSA: {n}"),
                    None => "DSD output: DoP".to_string(),
                });
                self.switch_native_output("Native DSD", move |e| {
                    e.alsa_dsd_device = old;
                });
            }
        }
    }

    /// ReplayGain.
    fn tb_rg(&mut self, ui: &mut egui::Ui) {
        // ── ReplayGain (loudness normalization) ─────────────────
        let rg_active = self.rg.mode != RgMode::Off;
        let rg_label = if rg_active {
            RichText::new(format!("🔊 RG {}", self.rg.mode.label()))
                .size(13.0).color(pal::ok(ui.visuals().dark_mode))
        } else {
            RichText::new("🔊 RG").size(13.0)
        };
        // Reflects the *active session's* routing, not just the global
        // toggle — a DSD track that fell back to PCM plays on the
        // ordinary sink and gets RG even with 💎 on for PCM tracks.
        let on_bp_stream = self.engine.as_ref().is_some_and(|e| e.on_bp_stream());
        let rg_hover = if on_bp_stream && rg_active {
            "ReplayGain is bypassed on the bit-perfect device stream — a gain change breaks bit-perfectness.".to_string()
        } else if rg_active {
            format!("Loudness normalization: {} · currently {:+.1} dB", self.rg.mode.label(), self.rg_applied_db())
        } else {
            "Loudness normalization (off) — plays original levels".to_string()
        };
        ui.menu_button(rg_label, |ui| {
            menu_width(ui, 250.0);
            self.rg_ui(ui);
        }).response.on_hover_text(rg_hover);
    }

    /// ReplayGain's choices: in the toolbar's menu, and in the shell's
    /// settings.
    /// The practice setting, as the engine has it.
    fn practice_setting(&self) -> crate::practice::Setting {
        self.engine.as_ref().and_then(|e| e.practice.lock().ok().map(|s| *s)).unwrap_or_default()
    }

    /// Settings → Practice: tempo and key, for playing along.
    pub(crate) fn practice_ui(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let mut s = self.practice_setting();
        let before = s;
        ui.horizontal(|ui| {
            ui.label("Tempo");
            ui.add(egui::Slider::new(&mut s.tempo, 0.5..=1.5).step_by(0.05)
                .custom_formatter(|v, _| format!("{:.0} %", v * 100.0)));
        });
        ui.horizontal(|ui| {
            ui.label("Key");
            ui.add(egui::Slider::new(&mut s.semitones, -6.0..=6.0).step_by(1.0)
                .custom_formatter(|v, _| if v == 0.0 { "as recorded".into() } else { format!("{v:+.0} semitones") }));
        });
        if !s.is_normal() && ui.small_button("Back to normal").clicked() {
            s = crate::practice::Setting::default();
        }
        // Loop one part of the song (from the sections Harmony finds), with
        // the A-B repeat.
        let parts: Vec<(f32, f32, char)> = self.current_sections().map(|p| p.iter().map(|x| (x.start, x.end, x.label)).collect()).unwrap_or_default();
        if !parts.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.label("Loop a part");
                for (start, end, label) in parts {
                    let on = self.ab_a == Some(Duration::from_secs_f32(start)) && self.ab_b == Some(Duration::from_secs_f32(end));
                    let text = format!("{label} {}:{:02}", start as u32 / 60, start as u32 % 60);
                    if ui.selectable_label(on, text).clicked() {
                        if on {
                            self.ab_a = None;
                            self.ab_b = None;
                        } else {
                            self.ab_a = Some(Duration::from_secs_f32(start));
                            self.ab_b = Some(Duration::from_secs_f32(end));
                            self.flush_gapless();
                            self.seek_to(Duration::from_secs_f32(start));
                        }
                    }
                }
            });
        }
        if s != before
            && let Some(e) = self.engine.as_mut()
        {
            e.set_practice(s);
        }
        ui.label(RichText::new("Slower or faster keeps the key; a new key keeps the tempo. For this session only; not in bit-perfect output.")
            .size(11.0).color(pal::text_faint(dark)));
    }

    /// Settings → Sound: the Labs prototypes on the shared route.
    pub(crate) fn labs_ui(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let mut s = self.labs.settings();
        let before = s;
        ui.label(RichText::new("Labs (prototypes)").strong());
        ui.label(RichText::new("Experimental. Off = untouched audio. Never on bit-perfect output.")
            .size(11.0).color(pal::text_faint(dark)));
        crate::panels::toggle(ui, &mut s.limiter, "Safety limiter")
            .on_hover_text("Turns down only the loudest peaks, so no sample leaving Labs goes past the ceiling. The volume, upsampling and the DAC's own reconstruction come after it and can still add a little. Switching it on or off never moves the music in time.");
        if s.limiter {
            ui.indent("labs_limiter", |ui| {
                ui.add(Slider::new(&mut s.limit_db, -3.0..=0.0).step_by(0.1).suffix(" dB").text("ceiling"))
                    .on_hover_text("The highest level a sample may reach, below full scale.");
            });
        }
        crate::panels::toggle(ui, &mut s.mono, "Mono")
            .on_hover_text("Plays the same mix of left and right on both sides.");
        let bal = ui.add(Slider::new(&mut s.balance_db, -12.0..=12.0).step_by(0.5).suffix(" dB").text("balance"))
            .on_hover_text("Turns one side down: minus moves the sound left, plus moves it right. Double-click to centre.");
        if bal.double_clicked() {
            s.balance_db = 0.0;
        }
        crate::panels::toggle(ui, &mut s.width_on, "Stereo width")
            .on_hover_text("Narrows or widens the stereo image. 1 = as recorded, 0 = mono. Above 1 the peaks can get louder, so turn the limiter on.");
        if s.width_on {
            ui.indent("labs_width", |ui| {
                let w = ui.add(Slider::new(&mut s.width, 0.0..=1.5).step_by(0.05).text("width"))
                    .on_hover_text("1 = untouched. Double-click to reset.");
                if w.double_clicked() {
                    s.width = 1.0;
                }
            });
        }
        crate::panels::toggle(ui, &mut s.bass_mono, "Bass mono")
            .on_hover_text("Gradually takes away the left/right difference in the deep bass, so bass panned to one side stops pulling on headphones: −6 dB at the cutoff, about −38 dB two octaves below (40 Hz at 120 Hz). Everything well above the cutoff stays stereo. While on, the whole signal goes through a phase shift (all-pass); the level of every frequency stays the same.");
        if s.bass_mono {
            ui.indent("labs_bass_mono", |ui| {
                ui.add(Slider::new(&mut s.bass_mono_hz, 40.0..=300.0).step_by(5.0).logarithmic(true).suffix(" Hz").text("below"))
                    .on_hover_text("Bass under this frequency goes to both ears equally. 80–150 Hz is typical.");
            });
        }
        crate::panels::toggle(ui, &mut s.tube, "Tube color")
            .on_hover_text("Adds what a valve amplifier adds: mostly the second harmonic (an octave up, warm), a little third, a gentle rounding of the loudest peaks, and the slightly fuller bass, forward upper mids and softer top a valve amp's output gives a typical speaker. Changes the sound; off is untouched.");
        if s.tube {
            ui.indent("labs_tube", |ui| {
                ui.add(Slider::new(&mut s.tube_warmth, 0.0..=2.0).step_by(0.05).text("warmth"))
                    .on_hover_text("1 is a typical valve amp played up: about 1.5 % second harmonic on a moderately loud note and a 1.5 dB bass bump. Above 1 is exaggerated, to learn what to listen for. Real valve amps are subtle; on speakers their own distortion hides much of it.");
            });
        }
        crate::panels::toggle(ui, &mut s.digital, "Early-digital color")
            .on_hover_text("Fewer bits and no dither, like early digital: the rounding error follows the music as a grainy distortion. Changes the sound; off is untouched.");
        if s.digital {
            ui.indent("labs_digital", |ui| {
                ui.add(Slider::new(&mut s.digital_bits, 6.0..=16.0).step_by(1.0).suffix(" bit").text("bits"))
                    .on_hover_text("16 is CD (still no dither); 12 was early samplers; 8 is plainly gritty.");
            });
        }
        crate::panels::toggle(ui, &mut s.loudness_comp, "Loudness compensation at low volume")
            .on_hover_text("Adds back the bass and a little of the treble that ears lose when the volume is turned down.");
        if s.loudness_comp {
            ui.indent("labs_loudness", |ui| {
                ui.add(Slider::new(&mut s.comp_ref_db, -30.0..=0.0).step_by(1.0).suffix(" dB").text("reference volume"))
                    .on_hover_text("The volume the music sounds right at; anything quieter gets compensated.");
            });
        }
        crate::panels::toggle(ui, &mut s.meters, "Live meters")
            .on_hover_text("Shows how loud the music is (LUFS) and how alike the left and right channels are.");
        if s.meters {
            // Tell the audio side the meters are on screen; it stops
            // measuring once nobody looks.
            self.labs.touch_meters();
            let m = self.labs.meters();
            let lufs = |v: f32| if v.is_finite() { format!("{v:.1} LUFS") } else { "—".to_owned() };
            ui.label(format!("Momentary {}   Short-term {}", lufs(m.momentary_lufs), lufs(m.short_term_lufs)))
                .on_hover_text("Momentary is the last 0.4 s, short-term the last 3 s (EBU R 128).");
            // Correlation bar, −1..+1, filled from the centre; eased between readings.
            let c = ui.ctx().animate_value_with_time(ui.id().with("labs_correlation"), m.correlation.clamp(-1.0, 1.0), 0.15);
            let (rect, resp) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(260.0), 10.0), egui::Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 3.0, pal::text_faint(dark).gamma_multiply(0.25));
            let mid = rect.center().x;
            let x = mid + c * rect.width() / 2.0;
            let fill = egui::Rect::from_x_y_ranges(mid.min(x)..=mid.max(x), rect.y_range());
            painter.rect_filled(fill, 3.0, if c < 0.0 { pal::amber(dark) } else { self.track_accent });
            painter.vline(mid, rect.y_range(), egui::Stroke::new(1.0, pal::text_faint(dark)));
            resp.on_hover_ui(|ui| {
                ui.label(format!(
                    "Correlation {c:+.2}: +1 is the same on both sides, 0 unrelated, below 0 partly cancels in mono."
                ));
            });
            // ~10 updates a second while this is on screen; nothing when it is not drawn.
            ui.ctx().request_repaint_after(Duration::from_millis(100));
        }
        if s != before {
            self.labs.set(s);
            self.appearance.labs = s;
            // The output panel says whether anything changes the samples.
            if let Some(e) = self.engine.as_mut() {
                e.bp_refresh_processing();
            }
            // Written when the drag ends, or every half second during it
            // (`persist_appearance_if_dirty`), not once per changed frame.
            self.appearance_dirty = true;
        }
    }

    /// Settings → Headphones: crossfeed.
    pub(crate) fn crossfeed_ui(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let mut auto = self.appearance.eq_auto_preamp;
        if crate::panels::toggle(ui, &mut auto, "Auto preamp")
            .on_hover_text("Adjusts headroom using each track's peak after EQ. While measuring, protects the EQ output as it plays. Applies to shared playback.")
            .changed()
        {
            self.appearance.eq_auto_preamp = auto;
            if let Ok(mut eq) = self.spectrum_window.eq_state.lock() {
                eq.auto_preamp = auto;
                eq.bump();
            }
            save_appearance(&moosik_dir(), &self.appearance);
        }
        if auto {
            let path = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.as_path());
            let status = self.spectrum_window.eq_state.lock().ok().and_then(|eq| eq.preamp_status(path));
            if self.engine.as_ref().is_some_and(|e| e.on_bp_stream() || e.on_native_stream()) {
                ui.label("Auto preamp is bypassed on the current output.");
            } else if let Some((factor, measured)) = status {
                let label = if measured { "Track peak" } else { "Filter estimate" };
                ui.label(format!("{label} · {:+.1} dB", 20.0 * factor.log10()));
            } else {
                ui.label("Waiting for a track and EQ settings.");
            }
        }
        ui.horizontal_wrapped(|ui| {
            ui.label("Crossfeed");
            let mut pick = None;
            if ui.selectable_label(self.appearance.crossfeed.is_none(), "Off").clicked() {
                pick = Some(None);
            }
            for (i, (name, f, d)) in spectrum::eq::CROSSFEED.iter().enumerate() {
                if ui.selectable_label(self.appearance.crossfeed == Some(i), *name)
                    .on_hover_ui(|ui| { ui.label(format!("{d} dB of the other channel below {f:.0} Hz")); })
                    .clicked()
                {
                    pick = Some(Some(i));
                }
            }
            if let Some(p) = pick {
                self.appearance.crossfeed = p;
                let mut eq = self.spectrum_window.eq_state.lock().unwrap();
                eq.crossfeed = crossfeed_of(p);
                eq.bump();
                drop(eq);
                save_appearance(&moosik_dir(), &self.appearance);
            }
        });
        ui.label(RichText::new("Each ear also hears a little of the other channel, as from speakers in front. Headphones only; not in bit-perfect output, which stays untouched.")
            .size(11.0).color(pal::text_faint(dark)));
        ui.add_space(8.0);
        let current = self.spectrum_window.eq_state.lock().unwrap().fir.as_ref().map(|f| (f.name.clone(), f.rate, f.taps.len(), f.taps[0].len()));
        ui.horizontal_wrapped(|ui| {
            ui.label("Room correction");
            match &current {
                Some((name, rate, ch, n)) => {
                    ui.label(RichText::new(format!("{name} ({} ch, {:.2} s at {rate} Hz)", ch, *n as f32 / *rate as f32)).size(11.5));
                    if ui.small_button("Remove").clicked() {
                        let mut eq = self.spectrum_window.eq_state.lock().unwrap();
                        eq.fir = None;
                        eq.bump();
                        drop(eq);
                        self.appearance.room_fir = None;
                        save_appearance(&moosik_dir(), &self.appearance);
                    }
                }
                None => {
                    if ui.small_button("Load impulse response…")
                        .on_hover_text("A WAV impulse response (one channel for both, or left and right) from REW or another room measurement tool")
                        .clicked()
                        && let Some(p) = rfd::FileDialog::new().add_filter("Impulse response", &["wav", "flac", "aiff", "aif"]).set_title("Room correction").pick_file()
                    {
                        match spectrum::fir::load(&p) {
                            Ok(fir) => {
                                let mut eq = self.spectrum_window.eq_state.lock().unwrap();
                                eq.fir = Some(std::sync::Arc::new(fir));
                                eq.bump();
                                drop(eq);
                                self.appearance.room_fir = Some(p);
                                save_appearance(&moosik_dir(), &self.appearance);
                            }
                            Err(e) => self.set_transient(format!("Room correction: {e}")),
                        }
                    }
                }
            }
        });
        ui.label(RichText::new("Convolved after the EQ, about 21 ms late. Not in bit-perfect output.").size(11.0).color(pal::text_faint(dark)));
    }

    /// Settings → Output: upsampling on the shared route.
    pub(crate) fn upsample_ui(&mut self, ui: &mut egui::Ui) {
        let dark = ui.visuals().dark_mode;
        let before = (self.appearance.upsample_mode, self.appearance.upsample_min_phase);
        ui.horizontal_wrapped(|ui| {
            ui.label("Upsampling");
            for (v, label, tip) in [
                (0u8, "Off", "The output's own conversion, as before."),
                (1, "Stopband", "Nothing above the file's Nyquist survives: 150 dB down from there."),
                (2, "Keep originals", "Every output that falls on an original sample's time is that sample as it reaches the upsampler (after EQ and practice tools; the volume comes after), bit for bit: all of them at ×2, ×4, ×8, one in every few otherwise. The cut is centred on Nyquist, so a little just above it is not removed."),
                (3, "Apodizing", "150 dB down from where the recording's own filter may start: whatever it left above there, its ringing included, goes. Where its longer filter does not fit (44.1 → 96 kHz among others), Stopband plays."),
            ] {
                ui.radio_value(&mut self.appearance.upsample_mode, v, label).on_hover_text(tip);
            }
        });
        ui.add_enabled_ui(self.appearance.upsample_mode == 1, |ui| {
            crate::panels::toggle(ui, &mut self.appearance.upsample_min_phase, "Minimum phase").on_hover_text("Its energy comes after a transient, very little before. Proven for Stopband at ×2 and a few other rate pairs only (not 44.1 → 48 or 96 kHz); elsewhere the linear-phase filter plays.").on_disabled_hover_text("Needs Stopband. Its energy comes after a transient, very little before. Proven for Stopband at ×2 and a few other rate pairs only (not 44.1 → 48 or 96 kHz); elsewhere the linear-phase filter plays.");
        });
        if self.appearance.upsample_mode != 1 {
            self.appearance.upsample_min_phase = false;
        }
        if before != (self.appearance.upsample_mode, self.appearance.upsample_min_phase) {
            save_appearance(&moosik_dir(), &self.appearance);
            if let Some(e) = self.engine.as_mut() {
                e.upsample = upsample_choice(&self.appearance);
            }
        }
        let rate = self.engine.as_ref().and_then(|e| e.shared_rate()).map(|r| format!("it runs at {:.1} kHz", r as f32 / 1000.0)).unwrap_or_else(|| "it is not open yet".into());
        ui.label(RichText::new(format!(
            "When the output runs faster than the song ({rate}), at the common rates up to ×8 whose filter is not too long (not 44.1 → 192 kHz), the rate is converted by a filter with a proven passband (±0.000105 dB) and stopband (150 dB) instead of the output's own linear interpolation; at any other rate, as before. Applies to songs queued after the change (the next one may already be queued a few seconds early). The first use of each rate prepares its filter in the background; until it is ready the song plays as before, and the guarantees hold from when it is. Gapless tracks through the same filter join without a seam once the next one is queued in time. Values between samples may go a little over full scale, as a band-limited signal does; the volume and the output decide what happens to them. Shared output only; bit-perfect output stays untouched. With Upsampled output below, Moosik opens the device at the rate you pick, so Windows' own setting does not matter."
        )).size(11.0).color(pal::text_faint(dark)));
        ui.add_space(6.0);
        self.upsampled_output_ui(ui);
    }

    pub(crate) fn rg_ui(&mut self, ui: &mut egui::Ui) {
        let on_bp_stream = self.engine.as_ref().is_some_and(|e| e.on_bp_stream());
        ui.label(RichText::new("ReplayGain — loudness normalization").strong().size(12.0));
        // A device stream has no gain stage, which is a fact
        // about the *route* and true whether or not the route
        // is exact. The diamond is a fact about the
        // *fidelity*, so this line states the first and lets
        // the presentation decide the second.
        if on_bp_stream {
            let exact = self
                .engine
                .as_ref()
                .is_some_and(|e| e.bp_state.shows_diamond());
            let (glyph, colour) = if exact {
                ("\u{1F48E}", pal::ok(ui.visuals().dark_mode))
            } else {
                ("\u{25C7}", pal::text_dim(ui.visuals().dark_mode))
            };
            ui.label(
                RichText::new(format!(
                    "{glyph} Bypassed on the output device stream"
                ))
                .size(11.0)
                .color(colour),
            );
        }
        ui.separator();
        let mut changed = false;
        for mode in [RgMode::Off, RgMode::Track, RgMode::Album] {
            if ui.selectable_label(self.rg.mode == mode, mode.label()).clicked() {
                self.rg.mode = mode;
                changed = true;
            }
        }
        ui.separator();
        if crate::panels::toggle(ui, &mut self.rg.prevent_clip, "Prevent clipping (cap gain by peak)").changed() {
            changed = true;
        }
        ui.separator();
        if self.rg.mode == RgMode::Off {
            ui.label(RichText::new("Off — original file levels")
                .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
        } else {
            let src = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| {
                let tagged = match self.rg.mode {
                    RgMode::Album => t.rg_album_gain.or(t.rg_track_gain),
                    _ => t.rg_track_gain.or(t.rg_album_gain),
                }.is_some();
                if tagged { "from ReplayGain tag" } else { "from measured loudness" }
            }).unwrap_or("—");
            ui.label(RichText::new(format!("Applied: {:+.1} dB  ({src})", self.rg_applied_db()))
                .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            ui.label(RichText::new(format!("Untagged target: {:.0} LUFS", RG_TARGET_LUFS))
                .size(10.0).color(pal::text_faint(ui.visuals().dark_mode)));
        }
        if changed {
            save_rg_settings(&moosik_dir(), &self.rg);
        }
    }

    /// The session log.
    fn tb_log(&mut self, ui: &mut egui::Ui) {
        // ── Session log ─────────────────────────────────────────
        // Reachable without a console, because the build that most
        // needs it is the one someone double-clicked. A bug report
        // that can attach this file is worth more than any amount
        // of asking what happened.
        // Gated on a file actually existing, not on the absence of
        // a recorded error — those are only the same thing while
        // every failure path remembers to record one.
        let log_ok = log::path().is_some();
        // Two tooltip paths, not one: egui only shows
        // `on_hover_text` on an *enabled* widget, so hanging the
        // failure reason there meant the disabled button explained
        // nothing at all.
        let log_tip = match log::path() {
            Some(p) => format!("Open this session's log
{}", p.display()),
            None => "Open the log folder".to_string(),
        };
        let log_why = match log::error() {
            Some(e) => format!("No log file this session — {e}"),
            None => "No log file this session".to_string(),
        };
        if ui.add_enabled(log_ok, egui::Button::new(RichText::new("🗎 Log").size(13.0)))
            .on_hover_text(log_tip)
            .on_disabled_hover_text(log_why)
            .clicked()
        {
            crash_report::open_log_folder();
        }
    }

    /// The Look menu.
    fn tb_look(&mut self, ui: &mut egui::Ui) {
        // ── Appearance (text size · accent) ─────────────────────
        // The spectrum palette lives in the spectrum window itself
        // (next to the View controls), since it only affects that view.
        ui.menu_button(RichText::new("🎨 Look").size(13.0), |ui| {
            menu_width(ui, 230.0);
            ui.label(RichText::new("Appearance").strong().size(12.0));
            ui.separator();
            self.look_ui(ui);
        }).response.on_hover_text("Palette, text size, and accent — all optional");
    }

    /// Theme, font, text size and accent: in the Look menu, and in the
    /// shell's settings.
    pub(crate) fn look_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let ctx = &ctx;
        let mut changed = false;

        changed |= crate::panels::toggle(ui, &mut self.appearance.visual.modern,
            "1.6.0 layout (off = classic)").changed();
        ui.add_space(4.0);

        ui.label(RichText::new("Theme")
            .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
        ui.horizontal(|ui| {
            for tm in [ThemeMode::Dark, ThemeMode::Light] {
                if ui.selectable_label(self.appearance.theme == tm, tm.label()).clicked()
                    && self.appearance.theme != tm
                {
                    self.appearance.theme = tm;
                    apply_theme(ctx, tm.is_dark());
                    changed = true;
                }
            }
        });

        ui.add_space(6.0);
        ui.separator();
        ui.label(RichText::new("Font")
            .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
        // Enumerating every system font means reading a few
        // hundred files, so it happens once, when the menu is
        // first opened, rather than every frame.
        if self.font_list.is_empty() { self.font_list = fonts::list(); }
        let current = self.appearance.ui_font.clone();
        let mut pick: Option<Option<String>> = None;
        // A plain scrolling list, not a ComboBox. A ComboBox
        // popup is its own egui Area, so a click inside it reads
        // as a click *outside* this menu — the menu closes and
        // swallows the click, and the font silently never
        // changed. Widgets placed directly in the menu do not
        // have that problem.
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.font_filter)
                   .desired_width(150.0).hint_text("filter…"));
            if ui.small_button("✕").on_hover_text("Clear").clicked() { self.font_filter.clear(); }
        });
        egui::ScrollArea::vertical().max_height(190.0)
            .id_salt("ui_font_list")
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if ui.selectable_label(current.is_none(), "Default").clicked() {
                    pick = Some(None);
                }
                ui.separator();
                let needle = self.font_filter.to_lowercase();
                for f in &self.font_list {
                    if !needle.is_empty()
                        && !f.family.to_lowercase().contains(&needle) { continue; }
                    let sel = current.as_deref() == Some(f.family.as_str());
                    if ui.selectable_label(sel, &f.family).clicked() {
                        pick = Some(Some(f.family.clone()));
                    }
                }
            });
        if let Some(choice) = pick {
            self.appearance.ui_font = choice;
            // Rebuild the whole set: the CJK fallbacks have to be
            // reinstalled behind the new primary, or Japanese
            // tags turn to tofu the moment a Latin font is picked.
            setup_fonts(ctx, self.appearance.ui_font.as_deref());
            changed = true;
        }
        ui.label(RichText::new(
            "CJK fallbacks stay active whatever you pick")
            .size(10.0).color(pal::text_faint(ui.visuals().dark_mode)));

        ui.add_space(6.0);
        ui.separator();
        ui.label(RichText::new("Text size")
            .size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
        // Edit a draft, then commit on Apply — a live zoom change
        // mid-drag resizes the menu under the cursor.
        ui.add(
            Slider::new(&mut self.ui_scale_draft, UI_SCALE_MIN..=UI_SCALE_MAX)
                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                .custom_parser(|s| {
                    s.trim().trim_end_matches('%').parse::<f64>().ok().map(|v| v / 100.0)
                }),
        );
        ui.horizontal(|ui| {
            let pending = (self.ui_scale_draft - self.appearance.ui_scale).abs() > 1e-3;
            if ui.add_enabled(pending, egui::Button::new("Apply")).clicked() {
                self.appearance.ui_scale =
                    self.ui_scale_draft.clamp(UI_SCALE_MIN, UI_SCALE_MAX);
                save_appearance(&moosik_dir(), &self.appearance);
            }
            if ui.small_button("Reset").clicked() {
                self.ui_scale_draft = 1.0;
                self.appearance.ui_scale = 1.0;
                save_appearance(&moosik_dir(), &self.appearance);
            }
            ui.label(RichText::new(format!("now {:.0}%", self.appearance.ui_scale * 100.0))
                .size(10.0).color(pal::text_faint(ui.visuals().dark_mode)));
        });

        ui.add_space(6.0);
        ui.separator();
        if crate::panels::toggle(ui, &mut self.appearance.art_accent,
            "Tint UI with album-art accent").changed() {
            changed = true;
        }
        ui.label(RichText::new("Off → fixed brand accent")
            .size(10.0).color(pal::text_faint(ui.visuals().dark_mode)));

        ui.add_space(6.0);
        ui.separator();
        if crate::panels::toggle(ui, &mut self.appearance.show_play_count,
            "Show play counts in playlist").changed() {
            changed = true;
        }
        #[cfg(windows)]
        if crate::panels::toggle(ui, &mut self.appearance.console, "Debug console window")
            .on_hover_text("Shows what Moosik prints while it runs, as earlier versions did.                             Its close button is off: closing a console would close Moosik too.")
            .changed() {
            set_console(self.appearance.console);
            changed = true;
        }

        if changed {
            save_appearance(&moosik_dir(), &self.appearance);
        }
    }

    /// The negotiated output and the transient status line.
    fn status_lines_ui(&mut self, ui: &mut egui::Ui) {
        // The negotiated output, kept where a transient status message
        // cannot reach it.
        //
        // Until 1.4.3 there was one `status_msg` and everything wrote to
        // it, so "playing at 24-bit through WASAPI exclusive" survived
        // until the next tag save or cache eviction wanted to say something
        // — and the state that matters most is exactly the one you want to
        // still be able to read a minute later.
        let present = self.engine.as_ref().map(|e| e.bp_state.presentation());
        if let Some(present) = present
            && self.play_state != PlayState::Stopped
        {
            let dark = ui.visuals().dark_mode;
            let head = match present.badge {
                bitperfect::state::Badge::PayloadExact => pal::ok(dark),
                bitperfect::state::Badge::ValueExact => pal::accent(dark),
                bitperfect::state::Badge::Processed
                | bitperfect::state::Badge::Unverified
                | bitperfect::state::Badge::Faulted
                | bitperfect::state::Badge::Failed => pal::warn(dark),
                _ => pal::text_dim(dark),
            };
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space(10.0);
                ui.label(RichText::new(&present.headline).size(11.0).color(head));
            });
            for line in &present.detail {
                ui.horizontal(|ui| {
                    ui.add_space(10.0);
                    ui.label(RichText::new(line).size(11.0).color(pal::text_dim(dark)));
                });
            }
        }

        if !self.status.text().is_empty() {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.add_space(10.0);
                ui.label(RichText::new(self.status.text()).size(11.0).color(pal::text_dim(ui.visuals().dark_mode)));
            });
        }
    }

    /// Playlist store bar, filter, sort and the playlist itself.
    /// Loads saved playlist `i` in place of the queue.
    pub(crate) fn load_saved_playlist(&mut self, i: usize) {
        let paths = self.playlist_store[i].paths.clone();
        self.forget_queue_undo();
        self.stop();
        self.playlist = self.tracks_later(paths);
        self.hydrate_later();
        self.current_index = None;
        self.selected.clear();
        self.last_clicked = None;
        self.active_saved_playlist = Some(i);
        self.show_save_playlist_input = false;
    }

    /// Saves the queue under the typed name; nothing for an empty name.
    pub(crate) fn save_named_playlist(&mut self) {
        let name = self.playlist_name_buf.trim().to_string();
        if !name.is_empty() {
            // An Undo of an earlier playlist delete or update would put back
            // the list without this one: it is dropped.
            if self.undo.as_ref().is_some_and(|u| matches!(u.kept, Kept::Playlists { .. }))
                && let Some(id) = self.undo.take().and_then(|u| u.toast)
            {
                self.toasts.dismiss(id, toast::Leave::Fade, self.last_time);
            }
            let paths = self.playlist.iter().map(|t| t.path.clone()).collect();
            self.playlist_store.push(SavedPlaylist { name, paths });
            self.active_saved_playlist = Some(self.playlist_store.len() - 1);
            save_playlist_store(&self.playlist_store);
            self.show_save_playlist_input = false;
            self.playlist_name_buf.clear();
        }
    }

    fn playlist_ui(&mut self, ui: &mut egui::Ui) {
        // ── Playlist store bar ──────────────────────────────────────
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            let selected_text = self.active_saved_playlist
                .and_then(|i| self.playlist_store.get(i))
                .map(|p| p.name.as_str())
                .unwrap_or("— unsaved —")
                .to_string();
            egui::ComboBox::from_id_salt("pl_combo")
                .selected_text(&selected_text)
                .width(150.0)
                .show_ui(ui, |ui| {
                    if ui.selectable_label(self.active_saved_playlist.is_none(), "— unsaved —").clicked() {
                        self.active_saved_playlist = None;
                    }
                    for i in 0..self.playlist_store.len() {
                        let name = self.playlist_store[i].name.clone();
                        let is_sel = self.active_saved_playlist == Some(i);
                        if ui.selectable_label(is_sel, &name).clicked() {
                            self.load_saved_playlist(i);
                        }
                    }
                });
            ui.add_space(4.0);
            if let Some(idx) = self.active_saved_playlist {
                if !self.playlist.is_empty()
                    && ui.small_button("🔄 Update").on_hover_text("Overwrite saved playlist").clicked()
                {
                    self.update_saved_playlist(idx);
                }
                ui.add_space(2.0);
                if ui.small_button(RichText::new("🗑").color(Color32::from_rgb(200, 80, 80)))
                    .on_hover_text("Delete saved playlist").clicked()
                {
                    self.delete_saved_playlist(idx);
                }
                ui.add_space(4.0);
            }
            if !self.playlist.is_empty() {
                let btn_label = if self.show_save_playlist_input { "✕" } else { "💾 Save As" };
                if ui.small_button(btn_label).clicked() {
                    self.show_save_playlist_input = !self.show_save_playlist_input;
                    if self.show_save_playlist_input && self.playlist_name_buf.is_empty() {
                        self.playlist_name_buf = "My Playlist".to_string();
                    }
                }
            }
        });

        if self.show_save_playlist_input {
            let mut do_save = false;
            let mut do_cancel = false;
            ui.horizontal(|ui| {
                ui.add_space(8.0);
                ui.label("Name:");
                let te = ui.add(
                    egui::TextEdit::singleline(&mut self.playlist_name_buf).desired_width(140.0)
                );
                if te.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                    do_save = true;
                }
                if ui.small_button("Save").clicked() { do_save = true; }
                if ui.small_button("Cancel").clicked() { do_cancel = true; }
            });
            if do_save {
                self.save_named_playlist();
            }
            if do_cancel {
                self.show_save_playlist_input = false;
            }
        }

        self.playlist_list_ui(ui);
    }

    /// The list itself: header, filter, sort and rows.
    pub(crate) fn playlist_list_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let ctx = &ctx;
        ui.add_space(2.0);

        // ── Playlist header ─────────────────────────────────────────
        let n_sel = self.selected.len();
        ui.horizontal(|ui| {
            ui.add_space(8.0);
            ui.label(RichText::new(format!("Playlist  ({} tracks)", self.playlist.len()))
                .size(13.0).color(pal::text_dim(ui.visuals().dark_mode)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.add_space(8.0);
                if let Some(what) = self.undo.as_ref().map(|u| u.what.clone())
                    && ui.small_button("Undo")
                        .on_hover_ui(|ui| { ui.label(format!("Undo {what} (Ctrl+Z)")); })
                        .clicked()
                {
                    self.undo_last();
                }
                if !self.playlist.is_empty()
                    && ui.small_button(RichText::new("Clear All").color(Color32::from_rgb(200, 80, 80))).clicked()
                {
                    let n = self.playlist.len();
                    self.snapshot("Clear All");
                    self.keep_stopped();
                    self.stop();
                    self.shell_playlist_cleared();
                    self.playlist.clear();
                    self.current_index = None;
                    self.selected.clear();
                    self.active_saved_playlist = None;
                    self.offer_undo(if n == 1 { "Cleared the queue (1 song)".to_string() } else { format!("Cleared the queue ({n} songs)") });
                }
                if n_sel > 0 {
                    ui.add_space(4.0);
                    let del_label = format!("Delete {n_sel} selected");
                    if ui.small_button(RichText::new(del_label).color(Color32::from_rgb(220, 100, 60))).clicked() {
                        self.snapshot(format!("removing {n_sel} songs"));
                        let mut to_remove: Vec<usize> = self.selected.drain().collect();
                        to_remove.sort_unstable();
                        let current_removed = self.current_index.is_some_and(|ci| to_remove.binary_search(&ci).is_ok());
                        if current_removed {
                            self.keep_stopped();
                        }
                        retain_sorted_playlist_rows(&mut self.playlist, &to_remove);
                        if current_removed {
                            self.stop();
                            self.current_index = None;
                        } else {
                            self.current_index = current_after_removal(self.current_index, &to_remove);
                            // The armed gapless successor is an index into the old order.
                            self.flush_gapless();
                        }
                        self.last_clicked = None;
                        self.offer_undo(if n_sel == 1 { "Removed 1 song".to_string() } else { format!("Removed {n_sel} songs") });
                    }
                }
            });
        });
        ui.separator();

        // ── Drag / selection tracking ────────────────────────────────
        // Escape drops a drag without moving anything; so does a button
        // that came up somewhere this list never saw the release.
        if self.drag_src.is_some()
            && (ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
                || !ctx.input(|i| i.pointer.primary_down() || i.pointer.primary_released()))
        {
            self.drag_src = None;
            self.drag_over_row = None;
            self.drag_rows.clear();
            self.drag_grab = None;
        }
        let dragging = self.drag_src.is_some();
        // How long the insertion line takes to glide to a new gap (0 = jump).
        let glide = {
            let v = &self.appearance.visual;
            if v.animations { 0.10 * v.duration_scale } else { 0.0 }
        };
        let pointer_released = ctx.input(|i| i.pointer.primary_released());
        // A drag that leaves the window loses the hover position; the
        // interaction position outlives it for that frame.
        let pointer_pos = ctx.input(|i| i.pointer.interact_pos().or(i.pointer.hover_pos()));
        let ctrl_held = ctx.input(|i| i.modifiers.ctrl);
        let shift_held = ctx.input(|i| i.modifiers.shift);

        let mut row_menu: Option<(usize, RowMenu, egui::Rect)> = None;
        let mut play_requested: Option<usize> = None;
        let mut drag_started_at: Option<(usize, egui::Rect)> = None;
        let mut click_action: Option<(usize, bool, bool)> = None;

        let n = self.playlist.len();
        const ROW_H: f32 = 32.0;
        let mut new_drop_row = n;

        // ── Search / filter ─────────────────────────────────────────
        ui.horizontal(|ui| {
            ui.label("🔍");
            ui.add(egui::TextEdit::singleline(&mut self.filter_query)
                .id(egui::Id::new("playlist_filter"))
                .hint_text(RichText::new("Filter by title, artist, or album…  (Ctrl+F)")
                    .color(pal::text_faint(ui.visuals().dark_mode)))
                // Narrow, it gives way to the sort row instead of running under it.
                .desired_width((ui.available_width() - 340.0).clamp(80.0, 240.0)));
            if !self.filter_query.is_empty()
                && ui.small_button("✕").on_hover_text("Clear filter (Esc)").clicked() {
                self.filter_query.clear();
            }

            // ── Sort columns (pushed to the right) ───────────────────
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let mut sort_click: Option<SortKey> = None;
                // right_to_left: add in reverse so they read Title→Time.
                for key in SortKey::ALL.iter().rev() {
                    let active = self.sort_key == Some(*key);
                    let arrow = if active { if self.sort_asc { " ▲" } else { " ▼" } } else { "" };
                    if ui.selectable_label(active,
                        RichText::new(format!("{}{}", key.label(), arrow)).size(12.0))
                        .on_hover_text("Sort by this column (click again to reverse)")
                        .clicked()
                    {
                        sort_click = Some(*key);
                    }
                }
                ui.label(RichText::new("Sort:").size(11.0)
                    .color(pal::text_faint(ui.visuals().dark_mode)));
                if let Some(k) = sort_click { self.sort_playlist(k); }
            });
        });
        ui.add_space(2.0);

        // Real playlist indices to display: all rows, or only those matching
        // the filter. Filtering disables drag-reorder (an ambiguous op on a
        // subset), so with no filter this is the identity 0..n and every
        // path below behaves exactly as before.
        let q = self.filter_query.trim().to_lowercase();
        let filtering = !q.is_empty();
        let visible: Vec<usize> = if filtering {
            let (ascii, mut scratch) = (q.is_ascii(), String::new());
            (0..n).filter(|&i| {
                let t = &self.playlist[i];
                [&t.title, &t.artist, &t.album].into_iter()
                    .any(|f| library::field_contains_lower(f, &q, ascii, &mut scratch))
            }).collect()
        } else {
            (0..n).collect()
        };
        let vn = visible.len();

        let scroll_out = egui::ScrollArea::vertical().auto_shrink([false, false]).show_rows(ui, ROW_H, vn, |ui, rows| {
            if self.playlist.is_empty() {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new("No tracks loaded").size(15.0).color(pal::text_faint(ui.visuals().dark_mode)));
                    ui.add_space(8.0);
                    ui.label(RichText::new("Click \"+ Add Files\" to get started").size(12.0).color(pal::text_faint(ui.visuals().dark_mode)));
                });
                return;
            }
            if visible.is_empty() {
                ui.add_space(40.0);
                ui.vertical_centered(|ui| {
                    ui.label(RichText::new(format!("No tracks match “{}”", self.filter_query.trim()))
                        .size(14.0).color(pal::text_faint(ui.visuals().dark_mode)));
                });
                return;
            }

            let available_w = ui.available_width();

            // Near the top or bottom edge a drag scrolls the list, faster the
            // closer the pointer gets (full speed past the edge).
            if dragging && let Some(pp) = pointer_pos {
                const EDGE: f32 = 36.0;
                let view = ui.clip_rect();
                let up = ((view.top() + EDGE - pp.y) / EDGE).clamp(0.0, 1.0);
                let down = ((pp.y - (view.bottom() - EDGE)) / EDGE).clamp(0.0, 1.0);
                if up > 0.0 || down > 0.0 {
                    let dt = ctx.input(|i| i.stable_dt).min(0.05);
                    // A positive y moves the content down, which scrolls up.
                    ui.scroll_with_delta_animation(Vec2::new(0.0, (up - down) * 900.0 * dt),
                        egui::style::ScrollAnimation::none());
                    ctx.request_repaint();
                }
            }

            // A drop can only target rows that are on screen (auto-scroll
            // brings the rest in), so scanning the visible range is enough.
            // If the pointer is above the first visible row, drop there.
            if dragging
                && let Some(pp) = pointer_pos
                && pp.y < ui.max_rect().top() {
                new_drop_row = rows.start;
            }
            let rows_end = rows.end;
            let first_row = rows.start;
            let mut first_rect: Option<egui::Rect> = None;

            for row in rows {
                let i = visible[row];
                let track_title  = self.playlist[i].display_title().to_string();
                let track_artist = self.playlist[i].artist.clone();
                let track_dur    = self.playlist[i].duration;
                let play_count   = self.stats.get(&self.playlist[i].path).map(|s| s.count).unwrap_or(0);
                let show_count   = self.appearance.show_play_count;
                let is_current        = self.current_index == Some(i);
                let is_selected       = self.selected.contains(&i);
                let is_being_dragged  = self.drag_rows.binary_search(&i).is_ok();
                let dark = ui.visuals().dark_mode;
                // A file gone from disk (checked off-frame, see `file_missing`).
                let missing = self.file_missing(&self.playlist[i].path);
                let moved_name = missing.then(|| self.moved_to(&self.playlist[i].path)
                    .and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned())).flatten();

                let base_color = if is_selected {
                    pal::row_selected(dark)
                } else if is_current {
                    pal::row_current(dark)
                } else if i % 2 == 0 {
                    pal::row_even(dark)
                } else {
                    pal::row_odd(dark)
                };

                let (rect, response) = ui.allocate_exact_size(
                    Vec2::new(available_w, ROW_H),
                    egui::Sense::click_and_drag(),
                );
                // Screen readers (and the offscreen tests) see the row by its title.
                response.widget_info(|| egui::WidgetInfo::selected(egui::WidgetType::SelectableLabel, true, is_selected, &track_title));
                first_rect.get_or_insert(rect);

                // Determine drop position: first row whose center is below pointer
                if dragging
                    && let Some(pp) = pointer_pos
                    && pp.y <= rect.center().y && new_drop_row == n {
                    new_drop_row = i;
                }

                if ui.is_rect_visible(rect) {
                    let alpha = if is_being_dragged { 80u8 } else { 255u8 };
                    let c = base_color;
                    ui.painter().rect_filled(
                        rect, 0.0,
                        Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), alpha),
                    );
                    // Polished rows: the playing track is tinted with its accent.
                    let fx = self.song_rows_fx();
                    if fx && is_current && !is_being_dragged {
                        ui.painter().rect_filled(rect, 0.0, self.row_playing_tint());
                    }
                    // A slim accent bar marks the track that's playing.
                    if is_current {
                        let bar = egui::Rect::from_min_max(
                            rect.left_top(),
                            egui::Pos2::new(rect.left() + 3.0, rect.bottom()),
                        );
                        ui.painter().rect_filled(bar, 0.0, self.track_accent);
                    }

                    let inner = rect.shrink2(Vec2::new(10.0, 0.0));
                    let cy = rect.center().y;

                    // Drag handle — 2×3 dot grid, no font dependency. The
                    // shell has the playing row dance there instead.
                    // (Polished rows dance in the number's place instead.)
                    if !(is_current && !fx && self.shell_row_eq(ui.painter(), egui::Pos2::new(inner.min.x + 6.0, cy))) {
                        for col in [0.0f32, 4.0] {
                            for row in [-4.0f32, 0.0, 4.0] {
                                ui.painter().circle_filled(
                                    egui::Pos2::new(inner.min.x + 4.0 + col, cy + row),
                                    1.5,
                                    Color32::from_gray(75),
                                );
                            }
                        }
                    }

                    // ── Album art thumbnail ───────────────────────────
                    let show_art = self.spectrum_window.art_settings.playlist_show;
                    let art_offset = if show_art { 34.0f32 } else { 0.0 };
                    if show_art {
                        let thumb_size = 28.0;
                        let thumb_x = inner.min.x + 14.0;
                        let thumb_y = cy - thumb_size / 2.0;
                        let thumb_rect = egui::Rect::from_min_size(
                            egui::Pos2::new(thumb_x, thumb_y),
                            Vec2::splat(thumb_size),
                        );
                        let track_path = &self.playlist[i].path;
                        let art = self.art_cache.get_or_load(track_path, ctx);
                        if let Some((tex_id, art_w, art_h)) = art {
                            let art_rect = fit_rect_preserve(thumb_rect, art_w, art_h);
                            ui.painter().image(
                                tex_id, art_rect,
                                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );

                            // Hover detection — show full art after 1s
                            let over = ctx.pointer_hover_pos()
                                .map_or(false, |p| thumb_rect.contains(p));
                            if over {
                                match self.art_hover {
                                    Some((idx, _)) if idx == i => {}
                                    _ => self.art_hover = Some((i, Instant::now())),
                                }
                                // One wake-up when the delay is up, so the full art shows
                                // without the mouse moving.
                                if let Some((_, since)) = self.art_hover {
                                    let left = Duration::from_secs(1).saturating_sub(since.elapsed());
                                    if !left.is_zero() {
                                        ctx.request_repaint_after(left);
                                    }
                                }
                            } else if self.art_hover.map_or(false, |(idx, _)| idx == i) {
                                self.art_hover = None;
                            }

                            if let Some((hi, since)) = self.art_hover {
                                if hi == i && since.elapsed().as_secs_f32() >= 1.0 {
                                    let max_dim = 512.0f32;
                                    let aspect = art_w as f32 / art_h.max(1) as f32;
                                    let (pw, ph) = if aspect >= 1.0 {
                                        (max_dim, max_dim / aspect)
                                    } else {
                                        (max_dim * aspect, max_dim)
                                    };
                                    let screen = ctx.screen_rect();
                                    let px = (thumb_rect.right() + 8.0)
                                        .min(screen.right() - pw - 4.0);
                                    let py = (thumb_rect.center().y - ph / 2.0)
                                        .clamp(screen.top() + 4.0, screen.bottom() - ph - 4.0);
                                    egui::Area::new(egui::Id::new("art_hover_popup"))
                                        .fixed_pos(egui::Pos2::new(px, py))
                                        .order(egui::Order::Tooltip)
                                        .interactable(false)
                                        .show(ctx, |ui| {
                                            let (_, r) = ui.allocate_space(Vec2::new(pw, ph));
                                            ui.painter().rect_filled(r.expand(2.0), 3.0, Color32::from_black_alpha(100));
                                            ui.painter().image(
                                                tex_id, r,
                                                egui::Rect::from_min_max(egui::Pos2::ZERO, egui::Pos2::new(1.0, 1.0)),
                                                Color32::WHITE,
                                            );
                                        });
                                }
                            }
                        } else if self.spectrum_window.art_settings.playlist_placeholder {
                            ui.painter().rect_filled(thumb_rect, 3.0, Color32::from_gray(35));
                            ui.painter().text(
                                thumb_rect.center(),
                                egui::Align2::CENTER_CENTER,
                                "♪",
                                egui::FontId::proportional(14.0),
                                Color32::from_gray(70),
                            );
                        }
                    }

                    // Track number; the playing track's gives way to its bars.
                    let num_at = egui::Pos2::new(inner.min.x + 24.0 + art_offset, cy);
                    if !fx {
                        ui.painter().text(
                            num_at,
                            egui::Align2::CENTER_CENTER,
                            format!("{}", i + 1),
                            egui::FontId::proportional(12.0),
                            if is_current { self.track_accent } else { pal::text_faint(dark) },
                        );
                    } else if !(is_current && self.paint_row_glyph(ui.painter(), num_at, 12.0)) {
                        shell::paint_tabular(ui.painter(), num_at, egui::Align2::CENTER_CENTER, &(i + 1).to_string(),
                            egui::FontId::proportional(12.0), if is_current { self.track_accent } else { pal::text_faint(dark) });
                    }

                    // Title
                    let title_x = inner.min.x + 42.0 + art_offset;
                    let title_w = (inner.width() * 0.45 - art_offset).max(0.0);
                    paint_one_line(ui, egui::Pos2::new(title_x, cy), &track_title,
                        name_font(&track_title, 13.0),
                        if missing { pal::text_faint(dark) } else if is_current && fx { self.row_playing_ink(pal::text_strong(dark)) }
                        else if is_current { pal::text_strong(dark) } else { pal::text(dark) }, title_w);

                    // Play count (optional) — sits left of the duration.
                    let dur_right = if show_count { inner.max.x - 52.0 } else { inner.max.x - 8.0 };

                    // Artist, up to the duration.
                    let artist_x = title_x + title_w + 8.0;
                    paint_one_line(ui, egui::Pos2::new(artist_x, cy), &track_artist,
                        name_font(&track_artist, 12.0), if missing { pal::text_faint(dark) } else { pal::text_dim(dark) }, dur_right - 48.0 - artist_x);
                    if show_count {
                        ui.painter().text(
                            egui::Pos2::new(inner.max.x - 8.0, cy),
                            egui::Align2::RIGHT_CENTER,
                            if play_count > 0 { format!("▶{play_count}") } else { "–".to_string() },
                            egui::FontId::proportional(11.0),
                            if play_count > 0 { pal::text_dim(dark) } else { pal::text_faint(dark) },
                        );
                    }

                    // Duration
                    if let Some(dur) = track_dur {
                        if fx {
                            shell::paint_tabular(ui.painter(), egui::Pos2::new(dur_right, cy), egui::Align2::RIGHT_CENTER,
                                &Self::format_duration(dur), egui::FontId::proportional(12.0), pal::text_faint(dark));
                        } else {
                            ui.painter().text(
                                egui::Pos2::new(dur_right, cy),
                                egui::Align2::RIGHT_CENTER,
                                Self::format_duration(dur),
                                egui::FontId::monospace(12.0),
                                pal::text_faint(dark),
                            );
                        }
                    }

                    let hl = if dark {
                        Color32::from_rgba_unmultiplied(255, 255, 255, 8)
                    } else {
                        Color32::from_rgba_unmultiplied(0, 0, 0, 12)
                    };
                    if fx {
                        // Eased in and out, and a touch stronger than the classic veil.
                        let h = self.row_hover(ctx, response.id.with("row_hover"), response.hovered() && !is_being_dragged);
                        if h > 0.0 {
                            ui.painter().rect_filled(rect, 0.0, hl.gamma_multiply(1.6 * h));
                        }
                    } else if response.hovered() && !is_being_dragged {
                        ui.painter().rect_filled(rect, 0.0, hl);
                    }
                }

                let response = if missing {
                    response.on_hover_text(match &moved_name {
                        Some(n) => format!("File not found. It seems to have moved to {n}; right-click to use it."),
                        None => "File not found. Right-click → Find it again…".to_string(),
                    })
                } else {
                    response
                };

                // Drag start (reorder is disabled while filtering — a subset
                // has no unambiguous drop position in the full list).
                if response.drag_started() && !dragging && !filtering {
                    drag_started_at = Some((i, rect));
                }

                // Click (only when not starting a drag)
                if !dragging && !response.drag_started() {
                    if response.double_clicked() {
                        play_requested = Some(i);
                    } else if response.clicked() {
                        click_action = Some((i, ctrl_held, shift_held));
                    }
                }
                let many = if is_selected { self.selected.len() } else { 1 };
                response.context_menu(|ui| {
                    let mut pick = |ui: &mut egui::Ui, act: RowMenu, label: &str, enabled: bool| {
                        if ui.add_enabled(enabled, egui::Button::new(label)).clicked() {
                            row_menu = Some((i, act, rect));
                            ui.close_menu();
                        }
                    };
                    if missing {
                        if let Some(n) = &moved_name {
                            pick(ui, RowMenu::UseMoved, &format!("Use the moved file ({n})"), true);
                        }
                        pick(ui, RowMenu::FindAgain, "Find it again…", true);
                        ui.separator();
                    }
                    pick(ui, RowMenu::Next, "Play next", !is_current);
                    pick(ui, RowMenu::Similar, "Play songs like this", true);
                    pick(ui, RowMenu::Remove, &if many > 1 { format!("Remove {many} songs") } else { "Remove from the queue".into() }, !is_current || many > 1);
                    ui.separator();
                    pick(ui, RowMenu::Album, "Go to album", true);
                    pick(ui, RowMenu::Artist, "Go to artist", true);
                    pick(ui, RowMenu::Folder, "Show in folder", true);
                    pick(ui, RowMenu::Upsample, "Upsample to a file…", true);
                });
            }

            // Pointer below every visible row's center → the drop target is
            // the first row just past the visible range (matches the old
            // full-scan behavior; equals n when scrolled to the bottom).
            if dragging && pointer_pos.is_some() && new_drop_row == n && rows_end < n {
                new_drop_row = rows_end;
            }

            // One insertion line for the drop gap, gliding from gap to gap.
            // It is hidden where the drop would change nothing.
            if dragging
                && let (Some(r0), Some(gap)) = (first_rect, self.drag_over_row)
            {
                let g = if glide > 0.0 {
                    ctx.animate_value_with_time(egui::Id::new("pl_drop_line"), gap as f32, glide)
                } else {
                    gap as f32
                };
                if !block_move_is_noop(&self.drag_rows, gap) {
                    let sp = ui.spacing().item_spacing.y;
                    let y = r0.top() + (g - first_row as f32) * (ROW_H + sp) - sp * 0.5;
                    let accent = pal::accent(ui.visuals().dark_mode);
                    ui.painter().line_segment(
                        [egui::pos2(r0.left(), y), egui::pos2(r0.right(), y)],
                        egui::Stroke::new(2.0, accent),
                    );
                    ui.painter().circle_filled(egui::pos2(r0.left() + 3.0, y), 3.0, accent);
                }
            }
        });
        if self.appearance.visual.modern && self.appearance.visual.scroll_fades {
            let fade_bg = if self.appearance.theme.is_dark() {
                Color32::from_rgb(0x0a, 0x0c, 0x10)
            } else {
                Color32::from_rgb(0xf3, 0xf3, 0xf1)
            };
            shell::paint_scroll_fades(
                ui.painter(),
                scroll_out.inner_rect,
                fade_bg,
                scroll_out.state.offset.y,
                scroll_out.content_size.y,
            );
        }

        // ── Apply drag start ─────────────────────────────────────────
        if let Some((i, rect)) = drag_started_at {
            // A selected row carries the whole selection; any other row
            // goes alone (and the stale selection is dropped).
            let mut rows: Vec<usize> = if self.selected.contains(&i) {
                self.selected.iter().copied().filter(|&r| r < n).collect()
            } else {
                self.selected.clear();
                vec![i]
            };
            rows.sort_unstable();
            let grab_y = ctx.input(|inp| inp.pointer.press_origin()).or(pointer_pos)
                .map_or(ROW_H * 0.5, |p| (p.y - rect.top()).clamp(0.0, ROW_H));
            self.drag_src = Some(i);
            self.drag_rows = rows;
            self.drag_over_row = Some(i);
            self.drag_grab = Some((rect, grab_y));
            // Start the line where this drag begins, not where the last one ended.
            let _ = ctx.animate_value_with_time(egui::Id::new("pl_drop_line"), i as f32, 0.0);
        }
        // No pointer (it left the window): keep the last gap rather than
        // jumping to the end of the list.
        if dragging && pointer_pos.is_some() {
            self.drag_over_row = Some(new_drop_row);
        }

        // ── The lifted row ───────────────────────────────────────────
        // A slightly larger copy of the grabbed row with a soft shadow,
        // following the pointer up and down.
        if dragging && !pointer_released
            && let (Some((rect, grab_y)), Some(pp), Some(src)) = (self.drag_grab, pointer_pos, self.drag_src)
            && src < n
        {
            ctx.set_cursor_icon(egui::CursorIcon::Grabbing);
            let dark = ui.visuals().dark_mode;
            let ghost = egui::Rect::from_min_size(egui::pos2(rect.left(), pp.y - grab_y), rect.size()).expand(2.0);
            let painter = ctx.layer_painter(egui::LayerId::new(egui::Order::Tooltip, egui::Id::new("pl_drag_ghost")));
            for k in 1..=4 {
                let k = k as f32;
                painter.rect_filled(ghost.translate(Vec2::new(0.0, 1.0 + k)).expand(k * 1.5), 4.0 + k,
                    Color32::from_black_alpha(if dark { 30 } else { 14 }));
            }
            painter.rect_filled(ghost, 4.0, pal::row_selected(dark));
            painter.rect_stroke(ghost, 4.0, egui::Stroke::new(1.0, pal::accent(dark)), egui::StrokeKind::Inside);
            let mut label = self.playlist[src].display_title().to_string();
            if self.drag_rows.len() > 1 {
                label = format!("{label}   +{} more", self.drag_rows.len() - 1);
            }
            painter.with_clip_rect(ghost.shrink(4.0)).text(
                egui::pos2(ghost.left() + 14.0, ghost.center().y), egui::Align2::LEFT_CENTER,
                &label, name_font(&label, 13.0), pal::text_strong(dark));
        }

        // ── Finalize drag on release ──────────────────────────────────
        if dragging && pointer_released {
            let src = self.drag_src.take();
            let gap = self.drag_over_row.take().unwrap_or(n);
            let rows = std::mem::take(&mut self.drag_rows);
            self.drag_grab = None;
            if !block_move_is_noop(&rows, gap) && rows.iter().all(|&r| r < n) && gap <= n {
                self.snapshot(if rows.len() == 1 { "moving a song".to_string() } else { format!("moving {} songs", rows.len()) });
                let (order, cur) = move_block(n, &rows, gap, self.current_index);
                let queued = self.queued_successor();
                let mut old: Vec<Option<Track>> = std::mem::take(&mut self.playlist).into_iter().map(Some).collect();
                self.playlist = order.iter().filter_map(|&k| old[k].take()).collect();
                // The playing song keeps playing; only its row number changes.
                self.current_index = cur;
                // Songs dragged as a selection stay selected at their new rows.
                let keep = src.is_some_and(|s| self.selected.contains(&s));
                self.selected.clear();
                if keep {
                    self.selected.extend(order.iter().enumerate()
                        .filter(|(_, o)| rows.binary_search(*o).is_ok()).map(|(k, _)| k));
                }
                self.last_clicked = None;
                self.art_hover = None;
                self.sort_key = None;
                // The armed gapless successor is an index into the old order:
                // rebind it, and flush only if a different song now follows.
                self.requeue_gapless(queued);
            }
        }

        // ── Apply click selection ─────────────────────────────────────
        if let Some(idx) = play_requested {
            self.play_index(idx);
        }
        if let Some((i, ctrl, shift)) = click_action {
            if ctrl {
                if self.selected.contains(&i) { self.selected.remove(&i); }
                else { self.selected.insert(i); }
                self.last_clicked = Some(i);
            } else if shift {
                let anchor = self.last_clicked.unwrap_or(i);
                let (lo, hi) = if anchor <= i { (anchor, i) } else { (i, anchor) };
                for j in lo..=hi { self.selected.insert(j); }
                self.last_clicked = Some(i);
            } else {
                self.selected.clear();
                self.selected.insert(i);
                self.last_clicked = Some(i);
            }
        }
        if let Some((i, act, rect)) = row_menu
            && i < self.playlist.len()
        {
            match act {
                RowMenu::Next => self.move_next(i),
                RowMenu::Remove => {
                    let rows: Vec<usize> = if self.selected.contains(&i) { self.selected.iter().copied().collect() } else { vec![i] };
                    if rows.len() == 1 {
                        let name = self.playlist[i].display_title().to_string();
                        self.tumble(rect, name);
                    }
                    self.remove_rows(rows);
                }
                RowMenu::Album => {
                    let p = self.playlist[i].path.clone();
                    self.go_to_album_of(&p);
                }
                RowMenu::Artist => {
                    let a = self.playlist[i].artist.clone();
                    self.go_to_artist(a);
                }
                RowMenu::Folder => show_in_folder(&self.playlist[i].path),
                RowMenu::FindAgain => self.find_again(i),
                RowMenu::UseMoved => {
                    if let Some(p) = self.moved_to(&self.playlist[i].path).map(Path::to_path_buf) {
                        self.repoint(i, p);
                    }
                }
                RowMenu::Upsample => self.shell.upsample = Some(upsample::ui::Dialog::new(self.playlist[i].path.clone())),
                RowMenu::Similar => {
                    let t = &self.playlist[i];
                    let seed = library::Song { path: t.path.clone(), size: 0, mtime: 0, title: t.title.clone(), artist: t.artist.clone(),
                        album: t.album.clone(), album_artist: None, year: t.year, genre: t.genre.clone(), disc: None, track: None, seconds: None, added: 0 };
                    let p = seed.path.clone();
                    self.play_similar(&p, Some(seed));
                }
                RowMenu::Add => {}
            }
        }
    }

    /// How loud a sleep timer leaves the music now: 1 until its last half
    /// minute (the last 10 s of the track for end-of-track), then down to 0,
    /// squared so the ear hears an even fade.
    fn sleep_fade(&self) -> f32 {
        if self.play_state != PlayState::Playing {
            return 1.0;
        }
        let left = match self.sleep_deadline {
            Some(dl) => dl.saturating_duration_since(Instant::now()).as_secs_f32() / 30.0,
            None if self.sleep_end_of_track => self.current_duration()
                .map_or(1.0, |d| d.saturating_sub(self.elapsed()).as_secs_f32() / 10.0),
            None => 1.0,
        };
        left.clamp(0.0, 1.0).powi(2)
    }

    /// Keep the queue as it is, for Undo. Quiet: `offer_undo` puts up the
    /// toast for the actions that destroy something.
    pub(crate) fn snapshot(&mut self, what: impl Into<String>) {
        self.keep_for_undo(what, Kept::Queue {
            tracks: self.playlist.clone(),
            current: self.current_index,
            selected: self.selected.clone(),
            active_saved: self.active_saved_playlist,
            stopped: None,
        });
    }

    /// The queue changed in a way Undo does not keep (a new queue, songs
    /// added, sorted, shuffled, moved up next): a queue kept for Undo earlier
    /// would now put back a queue from before this change, so it goes.
    pub(crate) fn forget_queue_undo(&mut self) {
        if self.undo.as_ref().is_some_and(|u| matches!(u.kept, Kept::Queue { .. }))
            && let Some(id) = self.undo.take().and_then(|u| u.toast)
        {
            self.toasts.dismiss(id, toast::Leave::Fade, self.last_time);
        }
    }

    /// The one step Undo can take back is now `kept`; an older one is gone,
    /// and so is its toast.
    fn keep_for_undo(&mut self, what: impl Into<String>, kept: Kept) {
        if let Some(id) = self.undo.take().and_then(|u| u.toast) {
            self.toasts.dismiss(id, toast::Leave::Fade, self.last_time);
        }
        self.undo = Some(Undo { what: what.into(), kept, toast: None });
    }

    /// The queue snapshot just kept: the song playing (or paused) now is
    /// about to be stopped by the action, so Undo should bring it back
    /// where it was. Call before `stop`.
    fn keep_stopped(&mut self) {
        let now = self.current_index.filter(|_| self.play_state != PlayState::Stopped)
            .and_then(|i| self.playlist.get(i))
            .map(|t| (t.path.clone(), self.elapsed(), self.play_state == PlayState::Paused));
        if let Some(Undo { kept: Kept::Queue { stopped, .. }, .. }) = self.undo.as_mut() {
            *stopped = now;
        }
    }

    /// A toast saying `done`, with an Undo button, for `UNDO_SECS`.
    fn offer_undo(&mut self, done: impl Into<String>) {
        if self.undo.is_none() {
            return;
        }
        let t = toast::Toast::info(done).with_action("Undo").with_ttl(UNDO_SECS);
        let id = self.toasts.push(t, self.last_time);
        if let Some(u) = self.undo.as_mut() {
            u.toast = Some(id);
        }
    }

    /// Ctrl+Z may take the step back: while its toast is up, and for the
    /// queue (whose Undo button stays in the list header) at any time.
    fn undo_by_key(&self) -> bool {
        self.undo.as_ref().is_some_and(|u| matches!(u.kept, Kept::Queue { .. }) || u.toast.is_some_and(|id| self.toasts.alive(id)))
    }

    /// Put back what the last Clear All, removal, move or delete took away,
    /// and save it again where the action had saved. What is playing now
    /// keeps playing, at its place in the old queue; a song the action
    /// stopped plays again from where it was (paused: Play picks up there).
    pub(crate) fn undo_last(&mut self) {
        let Some(Undo { what, kept, toast: shown }) = self.undo.take() else { return };
        if let Some(id) = shown {
            self.toasts.dismiss(id, toast::Leave::Fade, self.last_time);
        }
        match kept {
            Kept::Queue { mut tracks, current, selected, active_saved, stopped } => {
                let playing = self.current_index.filter(|_| self.play_state != PlayState::Stopped)
                    .and_then(|i| self.playlist.get(i)).map(|t| t.path.clone());
                // The song playing now was not in the kept queue (it came in
                // by a change Undo does not keep): it stays, at the end, so
                // it keeps its row.
                if let Some(p) = &playing
                    && !tracks.iter().any(|t| &t.path == p)
                    && let Some(t) = self.current_index.and_then(|i| self.playlist.get(i))
                {
                    tracks.push(t.clone());
                }
                let queued = self.queued_successor();
                let plan = undo_queue_plan(&tracks, |t| t.path.as_path(), current, playing.as_deref(),
                    stopped.as_ref().map(|(p, at, paused)| (p.as_path(), *at, *paused)));
                self.playlist = tracks;
                self.selected = selected.into_iter().filter(|&i| i < self.playlist.len()).collect();
                self.last_clicked = None;
                self.sort_key = None;
                self.active_saved_playlist = active_saved.filter(|&a| a < self.playlist_store.len());
                match plan {
                    UndoPlay::Keep(c) => {
                        self.current_index = c;
                        self.requeue_gapless(queued);
                    }
                    UndoPlay::Resume(i, at) => {
                        // The same play again, not a new one: the play count stays.
                        let stats = self.stats.clone();
                        self.play_index(i);
                        self.stats = stats;
                        self.stats.save(&moosik_dir());
                        if at > Duration::ZERO && self.play_state != PlayState::Stopped {
                            self.seek_to(at);
                        }
                    }
                    UndoPlay::PickUp(i, at) => {
                        self.flush_gapless();
                        self.current_index = Some(i);
                        self.pickup = Some((i, at));
                    }
                }
            }
            Kept::Playlists { store, active } => {
                self.playlist_store = store;
                self.active_saved_playlist = active.filter(|&a| a < self.playlist_store.len());
                save_playlist_store(&self.playlist_store);
            }
            Kept::EqPresets { library, active, modified } => {
                let w = &mut self.spectrum_window;
                w.preset_library = library;
                w.active_preset = active;
                w.preset_modified = modified;
                w.preset_library.save();
            }
            Kept::YoutubeRecent(recent) => {
                self.appearance.youtube_recent = recent;
                save_appearance(&moosik_dir(), &self.appearance);
            }
        }
        self.set_transient(format!("Undone: {what}"));
    }

    /// Overwrite saved playlist `idx` with the queue (Undo puts it back).
    pub(crate) fn update_saved_playlist(&mut self, idx: usize) {
        let Some(name) = self.playlist_store.get(idx).map(|p| p.name.clone()) else { return };
        self.keep_for_undo(format!("updating \"{name}\""),
            Kept::Playlists { store: self.playlist_store.clone(), active: self.active_saved_playlist });
        self.playlist_store[idx].paths = self.playlist.iter().map(|t| t.path.clone()).collect();
        save_playlist_store(&self.playlist_store);
        self.offer_undo(format!("Updated \"{name}\""));
    }

    /// Delete saved playlist `idx` (Undo puts it back).
    pub(crate) fn delete_saved_playlist(&mut self, idx: usize) {
        let Some(name) = self.playlist_store.get(idx).map(|p| p.name.clone()) else { return };
        self.keep_for_undo(format!("deleting \"{name}\""),
            Kept::Playlists { store: self.playlist_store.clone(), active: self.active_saved_playlist });
        self.playlist_store.remove(idx);
        self.active_saved_playlist = None;
        save_playlist_store(&self.playlist_store);
        self.offer_undo(format!("Deleted \"{name}\""));
    }

    /// Forget the recent YouTube searches (Undo puts them back).
    pub(crate) fn clear_youtube_recent(&mut self) {
        self.keep_for_undo("clearing the recent searches", Kept::YoutubeRecent(self.appearance.youtube_recent.clone()));
        self.appearance.youtube_recent.clear();
        save_appearance(&moosik_dir(), &self.appearance);
        self.offer_undo("Cleared the recent searches");
    }

    /// The spectrum window deleted an EQ preset: offer to put it back.
    fn take_preset_delete(&mut self) {
        let Some((name, library, active, modified)) = self.spectrum_window.preset_deleted.take() else { return };
        self.keep_for_undo(format!("deleting the EQ preset \"{name}\""), Kept::EqPresets { library, active, modified });
        self.offer_undo(format!("Deleted the EQ preset \"{name}\""));
    }

    /// The file an armed gapless hand-off has queued to play next.
    fn queued_successor(&self) -> Option<PathBuf> {
        self.gapless_next.and_then(|k| self.playlist.get(k)).map(|t| t.path.clone())
    }

    /// The queue was reordered around the playing song. When the same file
    /// still plays next, the armed hand-off only gets its new row; only a
    /// real change of successor flushes it (which, near the end of a track,
    /// re-seeks the playing one).
    fn requeue_gapless(&mut self, queued: Option<PathBuf>) {
        let next = self.upcoming_index()
            .filter(|&k| queued.as_deref() == Some(self.playlist[k].path.as_path()));
        match next {
            Some(k) if self.gapless_next.is_some() => {
                self.gapless_next = Some(k);
                self.gapless_tried = self.current_index;
            }
            _ => self.flush_gapless(),
        }
    }

    /// Queue row `i` to play right after the current song.
    fn move_next(&mut self, i: usize) {
        let Some(c) = self.current_index else { return };
        if i == c || i >= self.playlist.len() {
            return;
        }
        self.forget_queue_undo();
        let t = self.playlist.remove(i);
        let c = if i < c { c - 1 } else { c };
        self.current_index = Some(c);
        self.playlist.insert(c + 1, t);
        self.selected.clear();
        self.last_clicked = None;
        self.sort_key = None;
        self.flush_gapless();
    }

    /// Songs to play right after the current one (at the end with nothing playing).
    pub(crate) fn queue_next(&mut self, tracks: Vec<Track>) {
        self.forget_queue_undo();
        let at = self.current_index.map_or(self.playlist.len(), |c| c + 1);
        for (k, t) in tracks.into_iter().enumerate() {
            self.playlist.insert(at + k, t);
        }
        self.selected.clear();
        self.last_clicked = None;
        self.sort_key = None;
        self.flush_gapless();
    }

    /// Take rows out of the queue; the playing song stays.
    fn remove_rows(&mut self, mut rows: Vec<usize>) {
        rows.sort_unstable();
        rows.dedup();
        rows.retain(|&r| Some(r) != self.current_index && r < self.playlist.len());
        if rows.is_empty() {
            return;
        }
        self.snapshot(if rows.len() == 1 { "removing a song".to_string() } else { format!("removing {} songs", rows.len()) });
        retain_sorted_playlist_rows(&mut self.playlist, &rows);
        self.current_index = current_after_removal(self.current_index, &rows);
        self.selected.clear();
        self.last_clicked = None;
        self.flush_gapless();
        self.offer_undo(if rows.len() == 1 { "Removed 1 song".to_string() } else { format!("Removed {} songs", rows.len()) });
    }
}

// ---------------------------------------------------------------------------
// Playlist persistence
// ---------------------------------------------------------------------------

/// The upsampling Settings → Output asks for, if any.
fn upsample_choice(a: &Appearance) -> Option<(upsample::Keep, upsample::Phase)> {
    let keep = match a.upsample_mode {
        1 => upsample::Keep::Stopband,
        2 => upsample::Keep::Originals,
        3 => upsample::Keep::Apodizing,
        _ => return None,
    };
    let phase = if a.upsample_min_phase && keep == upsample::Keep::Stopband { upsample::Phase::Minimum } else { upsample::Phase::Linear };
    Some((keep, phase))
}

fn moosik_dir() -> PathBuf {
    // A test build: the private test profile root (see `spectrum::test_profile`).
    #[cfg(test)]
    return crate::spectrum::test_profile::root().join(".moosik");
    #[cfg(not(test))]
    std::env::var("USERPROFILE")
        .or_else(|_| std::env::var("HOME"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
        .join(".moosik")
}

#[derive(Serialize, Deserialize, Clone)]
struct SavedPlaylist {
    name: String,
    paths: Vec<PathBuf>,
}

/// Remove rows `ascending` (sorted, distinct, in range) in one pass: a
/// `drain` for a run, a `retain` otherwise. Removing one at a time moved the
/// tail each time (1.58 s for the first half of 20 000 songs; now 6 ms).
fn retain_sorted_playlist_rows<T>(items: &mut Vec<T>, ascending: &[usize]) {
    let (Some(&start), Some(&end)) = (ascending.first(), ascending.last()) else { return };
    if end - start == ascending.len() - 1 {
        items.drain(start..=end);
        return;
    }
    let mut rows = ascending.iter().copied().peekable();
    let mut original = 0;
    items.retain(|_| {
        let remove = rows.next_if_eq(&original).is_some();
        original += 1;
        !remove
    });
}

/// Move `rows` (sorted, no repeats, each below `len`) as one block into gap
/// `to_gap` (0 = before the first row, `len` = after the last), keeping
/// their order; rows that were apart close up into one block. Gives the new
/// order (new position -> old row) and the new row of `current`.
fn move_block(len: usize, rows: &[usize], to_gap: usize, current: Option<usize>) -> (Vec<usize>, Option<usize>) {
    let to_gap = to_gap.min(len);
    let moving = |r: &usize| rows.binary_search(r).is_ok();
    let mut order: Vec<usize> = (0..to_gap).filter(|r| !moving(r)).collect();
    order.extend_from_slice(rows);
    order.extend((to_gap..len).filter(|r| !moving(r)));
    let current = current.and_then(|c| order.iter().position(|&o| o == c));
    (order, current)
}

/// The row of the playing file in a queue put back by Undo: the row it had
/// when the queue was kept, if that row still holds it (a file queued twice
/// comes back to its own copy), else its first row.
fn restored_current<T>(queue: &[T], path_of: impl Fn(&T) -> &Path, was: Option<usize>, playing: Option<&Path>) -> Option<usize> {
    let playing = playing?;
    was.filter(|&w| queue.get(w).is_some_and(|t| path_of(t) == playing))
        .or_else(|| queue.iter().position(|t| path_of(t) == playing))
}

/// Seconds an Undo toast stays up.
const UNDO_SECS: f32 = 8.0;

/// The one step Undo can take back.
pub(crate) struct Undo {
    /// What was done, for the button's hover and "Undone: …".
    what: String,
    kept: Kept,
    /// The toast offering it, while it may be up (Ctrl+Z works then).
    toast: Option<u64>,
}

/// What an action took away, as it was.
enum Kept {
    /// The queue, its playing row, the selection and the open saved
    /// playlist; and the song the action stopped (file, where, paused).
    Queue {
        tracks: Vec<Track>,
        current: Option<usize>,
        selected: HashSet<usize>,
        active_saved: Option<usize>,
        stopped: Option<(PathBuf, Duration, bool)>,
    },
    /// The saved playlists and which one was open.
    Playlists { store: Vec<SavedPlaylist>, active: Option<usize> },
    /// The EQ presets, the one in use and whether it had been changed.
    EqPresets { library: spectrum::eq::EqPresetLibrary, active: Option<spectrum::eq::PresetRef>, modified: bool },
    /// The recent YouTube searches.
    YoutubeRecent(Vec<String>),
}

/// What Undo does with playback when it puts a queue back.
#[derive(Debug, PartialEq)]
enum UndoPlay {
    /// Playback is left alone; the playing row in the old queue (if any).
    Keep(Option<usize>),
    /// The song the action stopped plays again from row, position.
    Resume(usize, Duration),
    /// The song the action stopped was paused: it is the current row again
    /// and Play picks up at the position.
    PickUp(usize, Duration),
}

/// Undo of queue `old` (kept with playing row `was`): a song playing now
/// keeps playing, at its row in the old queue. With nothing playing, the
/// song the action stopped (`stopped`: file, position, paused) comes back;
/// else the old row is current again.
fn undo_queue_plan<T>(old: &[T], path_of: impl Fn(&T) -> &Path, was: Option<usize>, playing_now: Option<&Path>,
    stopped: Option<(&Path, Duration, bool)>) -> UndoPlay {
    if playing_now.is_some() {
        return UndoPlay::Keep(restored_current(old, path_of, was, playing_now));
    }
    if let Some((p, at, paused)) = stopped
        && let Some(i) = restored_current(old, &path_of, was, Some(p))
    {
        return if paused { UndoPlay::PickUp(i, at) } else { UndoPlay::Resume(i, at) };
    }
    UndoPlay::Keep(was.filter(|&w| w < old.len()))
}

/// The playing row after rows `removed` (sorted) are taken out: None when it
/// was one of them.
fn current_after_removal(current: Option<usize>, removed: &[usize]) -> Option<usize> {
    let c = current?;
    if removed.binary_search(&c).is_ok() {
        return None;
    }
    Some(c - removed.partition_point(|&r| r < c))
}

/// True when dropping `rows` into `gap` would change nothing: one unbroken
/// block dropped on its own top or bottom edge, or inside itself.
fn block_move_is_noop(rows: &[usize], gap: usize) -> bool {
    match (rows.first(), rows.last()) {
        (Some(&a), Some(&b)) => b - a + 1 == rows.len() && (a..=b + 1).contains(&gap),
        _ => true,
    }
}

/// A shuffled order of `0..artists.len()`, `first` (if any) leading. Same
/// artists are kept apart: the next song is the first in random order whose
/// artist differs from the last, unless one artist has so many left that it
/// must go now for the rest to stay apart.
fn seeded_shuffle_indices(len: usize, first: Option<usize>, mut seed: u64) -> Vec<usize> {
    let mut rest: Vec<usize> = (0..len).filter(|&i| Some(i) != first).collect();
    for i in (1..rest.len()).rev() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        rest.swap(i, (seed % (i as u64 + 1)) as usize);
    }
    rest
}

fn shuffle_artist_ids(artists: &[String]) -> (Vec<usize>, usize) {
    let mut ids = HashMap::new();
    let tracks = artists.iter().map(|s| {
        let next = ids.len();
        *ids.entry(s.as_str()).or_insert(next)
    }).collect();
    (tracks, ids.len())
}

// Linear-time artist separation after the seeded shuffle. While no artist is a strict majority, defer only a prefix
// of consecutive tracks by the last artist. Its tracks stay before the tail.
// Once artist M has a strict majority, the baseline alternates M and non-M
// in their original order, then drains M. This holds even if last == M.
fn spread_shuffle(artists: &[String], first: Option<usize>, seed: u64) -> Vec<usize> {
    let shuffled = seeded_shuffle_indices(artists.len(), first, seed);
    let (id, artist_count) = shuffle_artist_ids(artists);
    let mut count = vec![0usize; artist_count];
    // Level j XORs (artist ID + 1) for all artists with at least j remaining.
    // At level floor(remaining/2)+1 there is at most one. Zero means none.
    let mut levels = vec![0usize; shuffled.len() + 1];
    for &t in &shuffled {
        let a = id[t];
        count[a] += 1;
        levels[count[a]] ^= a + 1;
    }
    let n = shuffled.len();
    let mut tail = shuffled.into_iter().peekable();
    let mut prefix = VecDeque::<usize>::new();
    let mut out = Vec::with_capacity(artists.len());
    out.extend(first);
    for remaining in (1..=n).rev() {
        let last = out.last().map(|&t| id[t]);
        let singleton = levels[remaining / 2 + 1];
        if singleton != 0 {
            let major = singleton - 1;
            let (yes, no): (Vec<_>, Vec<_>) = prefix.into_iter().chain(tail).partition(|&t| id[t] == major);
            let mut yes = yes.into_iter();
            let mut no = no.into_iter();
            if last == Some(major) {
                out.extend(no.next());
            }
            for other in no {
                out.push(yes.next().unwrap());
                out.push(other);
            }
            out.extend(yes);
            break;
        }
        let track = if prefix.front().is_some_and(|&t| Some(id[t]) != last) {
            prefix.pop_front().unwrap()
        } else {
            while tail.peek().is_some_and(|&t| Some(id[t]) == last) {
                prefix.push_back(tail.next().unwrap());
            }
            // There is at least one non-last artist while no strict majority exists.
            tail.next().unwrap()
        };
        let a = id[track];
        levels[count[a]] ^= a + 1;
        count[a] -= 1;
        out.push(track);
    }
    out
}

/// What a song row's right-click menu asked for.
#[derive(Clone, Copy)]
enum RowMenu { Next, Add, Remove, Album, Artist, Folder, Similar, Upsample, FindAgain, UseMoved }

/// Open the file's folder in Explorer with the file selected.
fn show_in_folder(path: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("explorer").raw_arg(format!("/select,\"{}\"", path.display())).spawn();
    }
    #[cfg(not(windows))]
    {
        let _ = path;
    }
}

/// The audio files under a folder, sorted.
fn audio_files_under(root: PathBuf) -> Vec<PathBuf> {
    let mut stack = vec![root];
    let mut found = Vec::new();
    // A junction back up to a folder already walked must not loop.
    let mut seen = HashSet::new();
    while let Some(dir) = stack.pop() {
        if !seen.insert(std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone())) {
            continue;
        }
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for entry in rd.flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if audio_formats::is_importable(&path) {
                found.push(path);
            }
        }
    }
    found.sort();
    found
}

fn save_last_playlist(dir: &Path, tracks: &[Track]) {
    let _ = std::fs::create_dir_all(dir);
    let paths: Vec<&PathBuf> = tracks.iter().map(|t| &t.path).collect();
    if let Ok(json) = serde_json::to_string(&paths) {
        let _ = write_atomic(&dir.join("last_playlist.json"), json);
    }
}

/// Run the calling thread in Windows' background mode: lowest CPU priority
/// and low disk priority, so a helper analysis (beats, chords, lanes) never
/// competes with playback, the window or the main analysis.
pub(crate) fn background_thread() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_MODE_BACKGROUND_BEGIN};
        // SAFETY: the pseudo-handle of the calling thread, always valid.
        unsafe {
            SetThreadPriority(GetCurrentThread(), THREAD_MODE_BACKGROUND_BEGIN);
        }
    }
}

/// Run `f` on the analysis pool, so every `par_iter` inside it keeps to the
/// analysis budget (the Settings slider, two cores spare for the output and
/// the decoder) instead of adding the global pool's workers on top of it.
/// Nothing is stamped for the GPU calibration (that is the spectrum's own,
/// through `gpu_calib::install`). Falls back to running here when the pool
/// would not build.
pub(crate) fn on_analysis_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match crate::spectrum::gpu_calib::pool() {
        Some(p) => p.install(f),
        None => f(),
    }
}

/// A saved file, or the default when there is none. One that cannot be read
/// is set aside as `<name>.corrupt-<unix time>` first, so the next save cannot
/// overwrite the only copy of the user's playlists, stats or presets. Only a
/// missing file is "none": a read that keeps failing (a sharing violation
/// from antivirus or backup, access denied) is set aside too, or, if it cannot
/// even be moved, `write_atomic` refuses to save over it for this session.
pub(crate) fn load_json<T: serde::de::DeserializeOwned + Default>(path: &Path) -> T {
    let Some(bytes) = read_profile_file(path) else { return T::default() };
    // Bytes, not a string: bad UTF-8 is a parse error and is set aside too.
    match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            set_aside(path, &e.to_string());
            T::default()
        }
    }
}

/// A settings file (`None` when there is none): like `load_json`, but when it
/// does not parse (a hand edit, a NaN that was written as `null`), the copy is
/// set aside and every top-level field that still reads is kept, so one bad
/// value resets only itself.
pub(crate) fn load_settings<T: Serialize + serde::de::DeserializeOwned + Default>(path: &Path) -> Option<T> {
    let bytes = read_profile_file(path)?;
    match serde_json::from_slice(&bytes) {
        Ok(v) => Some(v),
        Err(e) => {
            set_aside(path, &e.to_string());
            let Ok(serde_json::Value::Object(file)) = serde_json::from_slice(&bytes) else { return Some(T::default()) };
            let mut out = serde_json::to_value(T::default()).ok()?;
            for (k, v) in file {
                let mut trial = out.clone();
                trial.as_object_mut()?.insert(k, v);
                if serde_json::from_value::<T>(trial.clone()).is_ok() {
                    out = trial;
                }
            }
            Some(serde_json::from_value(out).unwrap_or_default())
        }
    }
}

/// The bytes of a profile file; `None` when it is missing, or when it keeps
/// failing to read (then set aside, see `set_aside`).
fn read_profile_file(path: &Path) -> Option<Vec<u8>> {
    let mut tries = 0;
    loop {
        match std::fs::read(path) {
            Ok(b) => return Some(b),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            Err(_) if tries < 5 => {
                tries += 1;
                std::thread::sleep(Duration::from_millis(40));
            }
            Err(e) => {
                set_aside(path, &e.to_string());
                return None;
            }
        }
    }
}

/// Profile files that could not be read nor moved aside: never saved over.
static KEEP_OUT: std::sync::Mutex<Vec<PathBuf>> = std::sync::Mutex::new(Vec::new());

fn set_aside(path: &Path, why: &str) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut aside = path.as_os_str().to_owned();
    aside.push(format!(".corrupt-{secs}"));
    if std::fs::rename(path, &aside).is_ok() {
        crate::mlog!("profile {} unreadable ({why}); kept as {}", path.display(), PathBuf::from(aside).display());
    } else {
        crate::mlog!("profile {} unreadable ({why}) and cannot be moved; not saved over this session", path.display());
        KEEP_OUT.lock().unwrap_or_else(|p| p.into_inner()).push(path.to_path_buf());
    }
}

/// Replace `path` with `bytes` so that a crash or power cut at any moment
/// leaves either the old file or the new one, never a truncated one: written
/// beside it, flushed to disk, then renamed over it.
pub(crate) fn write_atomic(path: &Path, bytes: impl AsRef<[u8]>) -> std::io::Result<()> {
    use std::io::Write;
    if KEEP_OUT.lock().unwrap_or_else(|p| p.into_inner()).iter().any(|k| k == path) {
        return Err(std::io::Error::other("not saved over a profile file that could not be read"));
    }
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".{}-{n}.tmp", std::process::id()));
    let tmp = PathBuf::from(tmp);
    let written = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes.as_ref())?;
        f.sync_all()
    })();
    match written.and_then(|_| std::fs::rename(&tmp, path)) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

#[cfg(test)]
mod load_json_tests {
    use std::collections::HashMap;

    fn dir(name: &str) -> std::path::PathBuf {
        let d = crate::spectrum::test_profile::root().join("load-json").join(name);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn set_aside_copies(d: &std::path::Path) -> usize {
        std::fs::read_dir(d).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().contains(".corrupt-")).count()
    }

    #[test]
    fn a_missing_file_is_empty_and_nothing_is_set_aside() {
        let d = dir("missing");
        let v: HashMap<String, u32> = crate::load_json(&d.join("stats.json"));
        assert!(v.is_empty());
        assert_eq!(set_aside_copies(&d), 0);
    }

    /// One bad byte used to read as "no file", and the next save replaced it.
    #[test]
    fn bad_utf8_is_set_aside_not_treated_as_missing() {
        let d = dir("utf8");
        let f = d.join("stats.json");
        std::fs::write(&f, b"{\"a\": 1, \"\xff\": 2}").unwrap();
        let v: HashMap<String, u32> = crate::load_json(&f);
        assert!(v.is_empty());
        assert_eq!(set_aside_copies(&d), 1, "the unreadable file is kept as .corrupt-*");
    }

    /// A settings file with one field that no longer reads (here a NaN that
    /// serde_json wrote as `null`) keeps every other field and is set aside.
    #[test]
    fn one_bad_settings_field_resets_only_itself() {
        let d = dir("settings");
        let p = crate::PlayerPrefs { volume: f32::NAN, loop_mode: crate::LoopMode::RepeatOne };
        crate::save_player_prefs(&d, &p);
        let back = crate::load_player_prefs(&d);
        assert_eq!(back.volume, 0.8, "the NaN volume falls back to the default");
        assert!(back.loop_mode == crate::LoopMode::RepeatOne, "the loop mode is kept");
        assert_eq!(set_aside_copies(&d), 1, "the file that did not read is kept as .corrupt-*");
        // No file at all is still "none".
        assert!(crate::load_settings::<crate::PlayerPrefs>(&d.join("missing.json")).is_none());
    }

    /// A file held open without sharing (antivirus, backup) can be neither
    /// read nor moved: it must not be saved over.
    #[cfg(windows)]
    #[test]
    fn a_locked_file_is_not_saved_over() {
        use std::os::windows::fs::OpenOptionsExt;
        let d = dir("locked");
        let f = d.join("stats.json");
        std::fs::write(&f, b"{\"a\": 7}").unwrap();
        let held = std::fs::OpenOptions::new().read(true).share_mode(0).open(&f).unwrap();
        let v: HashMap<String, u32> = crate::load_json(&f);
        assert!(v.is_empty());
        assert!(crate::write_atomic(&f, b"{}").is_err(), "a save over the unread file is refused");
        drop(held);
        assert!(crate::write_atomic(&f, b"{}").is_err(), "still refused once the lock is gone");
        assert_eq!(std::fs::read(&f).unwrap(), b"{\"a\": 7}");
    }
}

fn save_pickup(dir: &Path, at: &Option<(usize, PathBuf, f32)>) {
    if let Ok(json) = serde_json::to_string(at) {
        let _ = write_atomic(&dir.join("pickup.json"), json);
    }
}

fn load_pickup() -> Option<(usize, PathBuf, f32)> {
    std::fs::read_to_string(moosik_dir().join("pickup.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).flatten()
}

fn load_last_playlist() -> Vec<PathBuf> {
    let path = moosik_dir().join("last_playlist.json");
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

fn save_playlist_store(playlists: &[SavedPlaylist]) {
    let dir = moosik_dir();
    let _ = std::fs::create_dir_all(&dir);
    if let Ok(json) = serde_json::to_string(playlists) {
        let _ = write_atomic(&dir.join("playlists.json"), json);
    }
}

fn load_playlist_store() -> Vec<SavedPlaylist> {
    load_json(&moosik_dir().join("playlists.json"))
}

fn row(ui: &mut egui::Ui, modern: bool, label: &str, value: &str) {
    let size = if modern { 12.5 } else { 12.0 };
    ui.label(egui::RichText::new(label).color(pal::text_dim(ui.visuals().dark_mode)).size(size));
    ui.label(egui::RichText::new(value).size(size));
    ui.end_row();
}

/// A heading in the Info grid: the 1.6.0 look sets it like the settings
/// drawer's (small capitals, spaced), the classic one as an accent rule.
fn section(ui: &mut egui::Ui, modern: bool, heading: &str) {
    if modern {
        ui.vertical(|ui| {
            ui.add_space(12.0);
            ui.label(egui::RichText::new(heading.to_uppercase()).size(11.0).strong()
                .color(pal::text_dim(ui.visuals().dark_mode)).extra_letter_spacing(0.8));
        });
    } else {
        ui.separator();
        ui.label(egui::RichText::new(heading).strong().size(13.0).color(pal::accent(ui.visuals().dark_mode)));
    }
    ui.end_row();
}

/// Info → Compare: this track against another master of it. Says whether
/// a blind test started, so the player can pause.
fn compare_section(ui: &mut egui::Ui, modern: bool, st: &mut measure::State, t: &Track) -> bool {
    use std::sync::atomic::Ordering;
    let dark = ui.visuals().dark_mode;
    if let Some(j) = &st.compare_job
        && let Some(r) = j.poll()
    {
        st.compared = Some((j.path.clone(), r));
        st.compare_job = None;
    }
    match st.compare_job.as_ref().filter(|j| j.path == t.path) {
        Some(j) => {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            ui.horizontal(|ui| {
                let q = j.progress.load(Ordering::Relaxed) as f32 / 1000.0;
                ui.add(egui::ProgressBar::new(q).desired_width(220.0).text(egui::RichText::new("Comparing…").size(11.0)));
                if ui.small_button("Cancel").clicked() {
                    j.cancel.store(true, Ordering::Relaxed);
                }
            });
        }
        None => {
            if ui.button("Compare with another file…")
                .on_hover_text("Another master of this song: how much louder it is, and its tone once the loudness is matched")
                .clicked()
                && let Some(b) = rfd::FileDialog::new()
                    .add_filter("Audio", &audio_formats::import_extensions())
                    .set_title("Another master to compare with")
                    .pick_file()
            {
                st.compare_job = Some(measure::Job::compare(t.path.clone(), b));
            }
        }
    }
    let Some((_, res)) = st.compared.as_ref().filter(|(p, _)| *p == t.path) else { return false };
    let c = match res {
        Ok(c) => c.clone(),
        Err(e) => {
            if e != "cancelled" {
                ui.label(egui::RichText::new(format!("Could not compare: {e}")).size(12.0).color(pal::warn(dark)));
            }
            return false;
        }
    };
    let other = c.b.file_name().and_then(|n| n.to_str()).unwrap_or("the other file");
    let louder = match c.louder_db {
        Some(d) if d.abs() < 0.05 => format!("{other} is as loud as this one."),
        Some(d) => format!("{other} is {:.1} LU {} than this one.", d.abs(), if d > 0.0 { "louder" } else { "quieter" }),
        None => format!("The loudness of {other} could not be measured."),
    };
    ui.label(egui::RichText::new(louder).size(12.0).color(pal::text(dark)));
    ui.label(egui::RichText::new("Its tone against this one, loudness matched (dB per third octave):").size(11.0).color(pal::text_dim(dark)));
    // The difference, 20 Hz to 20 kHz on a log axis, ±6 dB.
    let (rect, _) = ui.allocate_exact_size(egui::Vec2::new(ui.available_width().min(420.0), 90.0), egui::Sense::hover());
    let p = ui.painter_at(rect);
    p.rect_filled(rect, 4.0, if modern { pal::text_faint(dark).gamma_multiply(0.12) } else { Color32::from_rgb(10, 12, 18) });
    let x = |f: f32| rect.left() + ((f / 20.0).log10() / 3.0).clamp(0.0, 1.0) * rect.width();
    let y = |d: f32| rect.center().y - (d / 6.0).clamp(-1.0, 1.0) * rect.height() * 0.45;
    p.line_segment([egui::Pos2::new(rect.left(), y(0.0)), egui::Pos2::new(rect.right(), y(0.0))], egui::Stroke::new(1.0, pal::text_faint(dark)));
    for (f, label) in [(100.0, "100"), (1000.0, "1k"), (10_000.0, "10k")] {
        p.text(egui::Pos2::new(x(f), rect.bottom() - 2.0), egui::Align2::CENTER_BOTTOM, label, egui::FontId::proportional(9.0), pal::text_faint(dark));
    }
    p.text(rect.left_top() + egui::Vec2::new(3.0, 2.0), egui::Align2::LEFT_TOP, "+6", egui::FontId::proportional(9.0), pal::text_faint(dark));
    p.text(rect.left_bottom() + egui::Vec2::new(3.0, -12.0), egui::Align2::LEFT_BOTTOM, "−6", egui::FontId::proportional(9.0), pal::text_faint(dark));
    let pts: Vec<egui::Pos2> = c.diff.iter().map(|&(f, d)| egui::Pos2::new(x(f), y(d))).collect();
    p.add(egui::Shape::line(pts, egui::Stroke::new(1.5, pal::accent(dark))));
    ui.add_space(4.0);
    // Match EQ: an EQ that moves this song's tone toward the other's.
    let (pre, bands) = spectrum::match_eq::fit(&c.diff);
    let can = !bands.is_empty();
    if ui.add_enabled(can, egui::Button::new("Match EQ"))
        .on_hover_text(if can {
            format!("Make this song sound like {other}: {} bands fitted to the difference above (at most ±{:.0} dB a band, preamp {pre:.1} dB), \
                switched on and kept as a preset", bands.len(), spectrum::match_eq::LIMIT_DB)
        } else {
            "The two already have the same tone".to_string()
        })
        .clicked()
    {
        let stem = c.b.file_stem().and_then(|n| n.to_str()).unwrap_or("the other master");
        st.match_eq = Some((format!("Match · {stem}"), pre, bands));
    }
    ui.add_space(4.0);
    abx_section(ui, st, &c)
}

/// Info → Compare → Blind test: ABX between the track and the other master.
fn abx_section(ui: &mut egui::Ui, st: &mut measure::State, c: &measure::Comparison) -> bool {
    abx_run(ui, st, (&c.a, &c.b), ["A (this track)", "B (the other)"], "Blind test (ABX)…",
        "Play A, B and an unknown X, levels matched, and say which X is. Enough right answers in a row show you really hear a difference.",
        || measure::Job::abx(c.a.clone(), c.b.clone()))
}

/// A blind test between `ids` (what A and B are; a change of either ends a
/// test under way), started by `start`. Returns whether one started now.
pub(crate) fn abx_run(ui: &mut egui::Ui, st: &mut measure::State, ids: (&std::path::Path, &std::path::Path), labels: [&str; 2],
    button: &str, tip: &str, start: impl FnOnce() -> measure::Job<(abx::Clip, abx::Clip)>) -> bool {
    use std::sync::atomic::Ordering;
    let dark = ui.visuals().dark_mode;
    let mut started = false;
    if let Some(j) = &st.abx_loading
        && let Some(r) = j.poll()
    {
        st.abx_loading = None;
        match r.and_then(|(ca, cb)| abx::Session::start(ids.0.to_path_buf(), ids.1.to_path_buf(), ca, cb)) {
            Ok(s) => {
                st.abx = Some(s);
                st.abx_error = None;
                started = true;
            }
            Err(e) => st.abx_error = Some(e),
        }
    }
    if st.abx.as_ref().is_some_and(|s| s.a != ids.0 || s.b != ids.1) {
        st.abx = None;
    }
    let Some(s) = st.abx.as_mut() else {
        if st.abx_loading.is_some() {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            ui.label(egui::RichText::new("Loading both for a blind test…").size(11.5).color(pal::text_dim(dark)));
        } else if ui.button(button).on_hover_text(tip).clicked() {
            st.abx_loading = Some(start());
        }
        if let Some(e) = &st.abx_error {
            ui.label(egui::RichText::new(format!("Cannot run the test: {e}")).size(11.5).color(pal::warn(dark)));
        }
        return started;
    };
    ui.add_space(6.0);
    ui.label(egui::RichText::new(format!("Blind test ({}:{:02} of each, looping)", s.seconds as u32 / 60, s.seconds as u32 % 60)).strong().size(13.0));
    let (ta, tb) = s.trims;
    if ta < -0.05 || tb < -0.05 {
        let (which, by) = if ta < tb { ("A", -ta) } else { ("B", -tb) };
        ui.label(egui::RichText::new(format!("{which} is turned down {by:.1} dB so both are equally loud.")).size(11.0).color(pal::text_dim(dark)));
    }
    let side = s.shared.side();
    let playing = s.shared.playing.load(Ordering::Relaxed);
    ui.horizontal(|ui| {
        for (sd, label) in [(abx::Side::A, labels[0]), (abx::Side::B, labels[1]), (abx::Side::X, "X")] {
            if ui.selectable_label(playing && side == sd, label).clicked() {
                s.shared.set_side(sd);
                s.shared.playing.store(true, Ordering::Relaxed);
            }
        }
        if ui.small_button(if playing { "Stop" } else { "Play" }).clicked() {
            s.shared.playing.store(!playing, Ordering::Relaxed);
        }
    });
    ui.horizontal(|ui| {
        ui.label("X is");
        if ui.button("A").clicked() {
            s.answer(true);
        }
        if ui.button("B").clicked() {
            s.answer(false);
        }
        if ui.small_button("Back to the start").on_hover_text("Play from the beginning").clicked() {
            s.shared.pos.store(0, Ordering::Relaxed);
        }
    });
    let (right, n) = (s.right(), s.answers.len() as u32);
    if n > 0 {
        let p = abx::p_value(right, n);
        let verdict = if n < 8 {
            "keep going: a few trials prove little"
        } else if p < 0.01 {
            "very unlikely to be guessing: you hear a difference"
        } else if p < 0.05 {
            "unlikely to be guessing"
        } else {
            "could well be guessing"
        };
        ui.label(egui::RichText::new(format!("{right} of {n} right; {:.1} % chance by guessing — {verdict}", p * 100.0)).size(12.0).color(if p < 0.05 && n >= 8 { pal::ok(dark) } else { pal::text(dark) }));
    }
    if ui.small_button("End test").clicked() {
        st.abx = None;
    }
    ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    started
}

/// Info → Measure: run a whole-file measurement and show what it found.
fn measure_section(ui: &mut egui::Ui, modern: bool, st: &mut measure::State, t: &Track, cutoff: Option<f32>) -> bool {
    if let Some(j) = &st.job
        && let Some(r) = j.poll()
    {
        st.done = Some((j.path.clone(), r));
        st.job = None;
    }
    let dark = ui.visuals().dark_mode;
    ui.add_space(12.0);
    if modern {
        ui.label(egui::RichText::new("MEASURED").size(11.0).strong().color(pal::text_dim(dark)).extra_letter_spacing(0.8));
    } else {
        ui.separator();
        ui.label(egui::RichText::new("Measured").strong().size(13.0).color(pal::accent(dark)));
    }
    ui.add_space(4.0);
    let mine = st.done.as_ref().filter(|(p, _)| *p == t.path).map(|(_, r)| r.clone());
    match st.job.as_ref() {
        Some(j) if j.path == t.path => {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
            ui.horizontal(|ui| {
                let q = j.progress.load(std::sync::atomic::Ordering::Relaxed) as f32 / 1000.0;
                ui.add(egui::ProgressBar::new(q).desired_width(220.0).text(egui::RichText::new("Measuring…").size(11.0)));
                if ui.small_button("Cancel").clicked() {
                    j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
        }
        _ => {
            let label = if mine.is_some() { "Measure again" } else { "Measure this file" };
            if ui.button(label).on_hover_text("Loudness (BS.1770, EBU R128), true peak, clipping and overs, the bits it really uses, and FLAC's MD5 check").clicked() {
                if let Some(j) = st.job.take() {
                    j.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                st.job = Some(measure::Job::start(t.path.clone()));
            }
        }
    }
    // The comparison comes after this file's own results.
    let Some(r) = mine else { return compare_section(ui, modern, st, t) };
    let r = match r {
        Ok(r) => r,
        Err(e) => {
            if e != "cancelled" {
                ui.label(egui::RichText::new(format!("Could not measure: {e}")).size(12.0).color(pal::warn(dark)));
            }
            return compare_section(ui, modern, st, t);
        }
    };
    ui.add_space(4.0);
    for (level, text) in measure::verdicts(&r, t.lossless, cutoff) {
        let (mark, col) = match level {
            measure::Level::Good => ("✔", pal::ok(dark)),
            measure::Level::Note => ("•", pal::text_dim(dark)),
            measure::Level::Warn => ("⚠", pal::amber(dark)),
        };
        ui.label(egui::RichText::new(format!("{mark} {text}")).size(12.0).color(col));
    }
    ui.add_space(4.0);
    let lufs = |v: Option<f64>, unit: &str| v.map_or("—".to_string(), |v| format!("{v:.1} {unit}"));
    let spacing = if modern { [20.0, 6.0] } else { [12.0, 4.0] };
    egui::Grid::new("measure_grid").num_columns(2).spacing(spacing).striped(!modern).show(ui, |ui| {
        row(ui, modern, "Integrated loudness", &lufs(r.integrated, "LUFS"));
        row(ui, modern, "Loudness range", &lufs(r.lra, "LU"));
        row(ui, modern, "Max short-term", &lufs(r.max_short_term, "LUFS"));
        row(ui, modern, "Max momentary", &lufs(r.max_momentary, "LUFS"));
        row(ui, modern, "True peak", &format!("{:+.1} dBTP", r.true_peak));
        row(ui, modern, "Sample peak", &format!("{:+.1} dBFS", r.sample_peak));
        row(ui, modern, "PLR / PSR", &format!("{} / {}", lufs(r.plr, "dB"), lufs(r.psr, "dB")));
        row(ui, modern, "Crest factor", &format!("{:.1} dB", r.crest));
        row(ui, modern, "Dynamic range", &r.dr.map_or("—".to_string(), |d| format!("DR{}  ({d:.1} dB)", d.round())));
        let dc: Vec<String> = r.dc.iter().map(|d| format!("{:+.3} %", d * 100.0)).collect();
        row(ui, modern, "DC offset", &dc.join("  "));
        if let Some(c) = r.correlation {
            row(ui, modern, "L/R correlation", &format!("{c:+.2}"));
        }
        if let (Some(d), Some(u)) = (r.declared_bits, r.used_bits) {
            row(ui, modern, "Bits used", &format!("{u} of {d}"));
        }
        let times = |at: &[f32]| at.iter().take(5).map(|s| format!("{}:{:02}", *s as u32 / 60, *s as u32 % 60)).collect::<Vec<_>>().join(", ");
        row(ui, modern, "Clipped runs", &if r.clips == 0 { "None".into() } else { format!("{}  ({}{})", r.clips, times(&r.clip_at), if r.clips > 5 { ", …" } else { "" }) });
        row(ui, modern, "Inter-sample overs", &if r.overs == 0 { "None".into() } else { format!("{}  ({}{})", r.overs, times(&r.over_at), if r.overs > 5 { ", …" } else { "" }) });
        if let Some(ok) = r.md5_ok {
            row(ui, modern, "FLAC MD5", if ok { "Matches" } else { "Does not match" });
        }
    });
    ui.add_space(10.0);
    compare_section(ui, modern, st, t)
}

fn show_track_info(ui: &mut egui::Ui, modern: bool, t: &Track, stat: Option<PlayStat>, spectral_ceiling: Option<SpectralCeiling>, analysis: Option<&TrackAnalysis>) {
    use egui::Grid;

    let codec  = t.codec;
    let lossy  = t.lossless != Some(true);
    let fname  = t.path.file_name().and_then(|s| s.to_str()).unwrap_or("?");

    let spacing = if modern { [20.0, 6.0] } else { [12.0, 4.0] };
    Grid::new("info_grid").num_columns(2).spacing(spacing).striped(!modern).show(ui, |ui| {
        // ── File ────────────────────────────────────────────────────────
        section(ui, modern, "File");
        row(ui, modern, "Filename", fname);
        row(ui, modern, "Size",     &fmt_size(t.file_size));
        row(ui, modern, "Format",   codec);
        row(ui, modern, "Lossless", match t.lossless { Some(true) => "Yes", Some(false) => "No (lossy)", None => "Unknown" });
        if let Some(i) = youtube::store::lookup(&youtube::store::file(&moosik_dir()), &t.path) {
            row(ui, modern, "Source", &i.url);
        }

        // ── History ─────────────────────────────────────────────────────
        section(ui, modern, "History");
        let s = stat.unwrap_or_default();
        row(ui, modern, "Play count", &s.count.to_string());
        row(ui, modern, "Last played", &if s.count == 0 { "Never".to_string() } else { fmt_ago(s.last) });

        // ── Stream ──────────────────────────────────────────────────────
        section(ui, modern, "Stream");
        let is_dsd = t.bit_depth == Some(1);
        row(ui, modern, "Sample Rate", &t.sample_rate.map(|sr| if is_dsd {
                                    format!("{} Hz  ({} — {})", sr, dsd::rate_label(sr), dsd::fmt_mhz(sr))
                                } else {
                                    format!("{} Hz  ({})", sr, fmt_hz(sr))
                                }).unwrap_or_else(|| "Unknown".into()));
        row(ui, modern, "Bit Depth",   &t.bit_depth.map(|b| if is_dsd { format!("{b} bit  (DSD)") }
                                                    else { format!("{b} bit") })
                                            .unwrap_or_else(|| "Unknown".into()));
        row(ui, modern, "Channels",    &t.channels.map(|c| format!("{c}  ({})", channel_layout(c)))
                                           .unwrap_or_else(|| "Unknown".into()));
        row(ui, modern, "Duration",    &t.duration.map(|d| {
                                    let s = d.as_secs();
                                    format!("{:02}:{:02}", s / 60, s % 60)
                                }).unwrap_or_else(|| "--:--".into()));
        row(ui, modern, "Avg Bitrate", &t.bitrate.map(|b| format!("{b} kbps"))
                                          .unwrap_or_else(|| "Unknown".into()));

        // ── Tags ────────────────────────────────────────────────────────
        section(ui, modern, "Tags");
        row(ui, modern, "Title",    &t.title);
        row(ui, modern, "Artist",   &t.artist);
        row(ui, modern, "Album",    &t.album);
        row(ui, modern, "Year",     &t.year.map(|y| y.to_string()).unwrap_or_else(|| "—".into()));
        row(ui, modern, "Genre",    t.genre.as_deref().unwrap_or("—"));
        row(ui, modern, "Track #",  &t.track_number.map(|n| n.to_string()).unwrap_or_else(|| "—".into()));

        // ── Inferred ────────────────────────────────────────────────────
        section(ui, modern, "Inferred");

        // Raw stream throughput
        if let (Some(sr), Some(ch), Some(bd)) = (t.sample_rate, t.channels, t.bit_depth) {
            let kbps = sr as u64 * ch as u64 * bd as u64 / 1000;
            row(ui, modern, if is_dsd { "DSD throughput" } else { "PCM throughput" },
                &format!("{kbps} kbps  ({sr} × {ch} ch × {bd} bit)"));
        }

        // Nyquist
        if let Some(sr) = t.sample_rate {
            row(ui, modern, "Nyquist limit", &format!("{} Hz", sr / 2));
        }

        // Lossless-only: uncompressed size + compression ratio
        if !lossy
            && let (Some(sr), Some(ch), Some(bd), Some(dur)) =
                (t.sample_rate, t.channels, t.bit_depth, t.duration)
        {
            // Bit-based so 1-bit DSD doesn't truncate to zero.
            let uncompressed = sr as u64 * ch as u64 * bd as u64 * dur.as_secs() / 8;
            row(ui, modern, "Uncompressed", &fmt_size(uncompressed));
            if uncompressed > 0 && t.file_size > 0 {
                let ratio = t.file_size as f64 / uncompressed as f64 * 100.0;
                row(ui, modern, "Compression ratio", &format!("{ratio:.1}%  of uncompressed"));
            }
        }

        // Spectral ceiling + rolloff analysis
        match spectral_ceiling {
            None => { row(ui, modern, "Spectral ceiling", "Analyzing…"); }
            Some(sc) => {
                let hz_str = if sc.hz >= 1000.0 { format!("{:.1} kHz", sc.hz / 1000.0) }
                             else { format!("{:.0} Hz", sc.hz) };
                row(ui, modern, "Spectral ceiling", &hz_str);

                let rolloff_str = if sc.rolloff_octaves.is_finite() {
                    if sc.rolloff_octaves < 0.35 {
                        format!("{:.2} oct  —  steep (brick-wall)", sc.rolloff_octaves)
                    } else if sc.rolloff_octaves < 1.0 {
                        format!("{:.2} oct  —  moderate", sc.rolloff_octaves)
                    } else {
                        format!("{:.1} oct  —  gradual (natural)", sc.rolloff_octaves)
                    }
                } else {
                    "No clear cutoff  —  gradual".to_string()
                };
                row(ui, modern, "Rolloff shape", &rolloff_str);

                // Upsampling verdict — only flag when rolloff is steep AND ceiling
                // matches a standard Nyquist AND the file's SR is higher than that.
                let file_sr = t.sample_rate.unwrap_or(0);
                let verdict = if sc.rolloff_octaves < 0.35 {
                    match sc.matched_standard_sr {
                        Some(orig_sr) if file_sr > orig_sr + orig_sr / 4 =>
                            format!("⚠ Likely upsampled from {} Hz", orig_sr),
                        Some(_) =>
                            "⚠ Steep rolloff — check source".to_string(),
                        None =>
                            "⚠ Steep rolloff at ceiling".to_string(),
                    }
                } else {
                    "OK — natural rolloff".to_string()
                };
                row(ui, modern, "Hi-res check", &verdict);
            }
        }

        // ── Loudness & Dynamics ─────────────────────────────────────────
        if let Some(a) = analysis {
            section(ui, modern, "Loudness & Dynamics");
            let lufs_str = if a.integrated_lufs.is_finite() {
                format!("{:.1} LUFS", a.integrated_lufs)
            } else { "—".to_string() };
            row(ui, modern, "Integrated loudness", &lufs_str);
            row(ui, modern, "DR score", &format!("DR {:02}", a.dr_score));
            row(ui, modern, "Peak level", &format!("{:.1} dBFS", a.peak_dbfs));
            let clip_str = if a.clip_count == 0 {
                "None".to_string()
            } else {
                format!("{} sample{}", a.clip_count, if a.clip_count == 1 { "" } else { "s" })
            };
            row(ui, modern, "Clipping", &clip_str);

            // ── Musical ─────────────────────────────────────────────────
            section(ui, modern, "Musical");
            let bpm_str = if a.bpm > 0.0 { format!("{:.0} BPM", a.bpm) } else { "—".to_string() };
            row(ui, modern, "Estimated BPM", &bpm_str);
            let key_str = if a.key_name.is_empty() { "—".to_string() } else { a.key_name.clone() };
            row(ui, modern, "Detected key", &key_str);
        }
    });

    // ── Loudness history graph ───────────────────────────────────────────
    if let Some(a) = analysis
        && !a.loudness_history.is_empty() {
        ui.add_space(8.0);
            if modern {
                ui.add_space(8.0);
                ui.label(egui::RichText::new("LOUDNESS HISTORY (PER SECOND)").size(11.0).strong()
                    .color(pal::text_dim(ui.visuals().dark_mode)).extra_letter_spacing(0.8));
            } else {
                ui.label(egui::RichText::new("Loudness History (per second)")
                    .size(12.0).color(pal::accent(ui.visuals().dark_mode)));
            }
            ui.add_space(4.0);

            let plot_h = 60.0_f32;
            let (rect, _) = ui.allocate_exact_size(
                egui::Vec2::new(ui.available_width(), plot_h),
                egui::Sense::hover(),
            );
            if ui.is_rect_visible(rect) {
                let painter = ui.painter_at(rect);
                painter.rect_filled(rect, 2.0, Color32::from_rgb(10, 12, 18));

                let history = &a.loudness_history;
                let n = history.len();
                // Display range: −70 to −5 LUFS
                let lo = -70.0f32;
                let hi = -5.0f32;
                let span = hi - lo;

                // Reference lines: −14 LUFS (streaming), −23 LUFS (broadcast)
                for &ref_lufs in &[-14.0f32, -23.0f32] {
                    let t = ((ref_lufs - lo) / span).clamp(0.0, 1.0);
                    let y = rect.bottom() - t * rect.height();
                    painter.line_segment(
                        [egui::Pos2::new(rect.left(), y), egui::Pos2::new(rect.right(), y)],
                        egui::Stroke::new(0.5, Color32::from_rgba_unmultiplied(100, 100, 255, 80)),
                    );
                    let label = format!("{ref_lufs:.0}");
                    painter.text(
                        egui::Pos2::new(rect.left() + 2.0, y - 2.0),
                        egui::Align2::LEFT_BOTTOM,
                        label,
                        egui::FontId::monospace(8.0),
                        Color32::from_rgba_unmultiplied(100, 100, 255, 140),
                    );
                }

                // Draw the LUFS line
                if n >= 2 {
                    let points: Vec<egui::Pos2> = history.iter().enumerate().map(|(i, &v)| {
                        let x = rect.left() + (i as f32 / (n - 1) as f32) * rect.width();
                        let t = ((v - lo) / span).clamp(0.0, 1.0);
                        let y = rect.bottom() - t * rect.height();
                        egui::Pos2::new(x, y)
                    }).collect();
                    painter.add(egui::Shape::line(
                        points,
                        egui::Stroke::new(1.5, Color32::from_rgb(80, 200, 120)),
                    ));
                }
        }
    }
}

#[cfg(test)]
thread_local! {
    static V163R2_PIECE3_LEGACY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
pub(crate) fn v163r2_piece3_legacy() -> bool {
    V163R2_PIECE3_LEGACY.with(std::cell::Cell::get)
}

#[cfg(test)]
pub(crate) fn set_v163r2_piece3_legacy(legacy: bool) {
    V163R2_PIECE3_LEGACY.with(|flag| flag.set(legacy));
}

impl MoosikApp {
    /// `hwnd_hidden_or_minimized` for the root window (tests may stand in the flags).
    fn win32_hidden_or_minimized(&mut self) -> bool {
        #[cfg(test)]
        if let Some((visible, iconic)) = self.win32_flags_override {
            return update_hidden_or_minimized(&mut self.root_ever_visible, visible, iconic);
        }
        hwnd_hidden_or_minimized(self.root_hwnd, &mut self.root_ever_visible)
    }
}

impl eframe::App for MoosikApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        frame_log::root_pass();
        // The clock toasts pushed this frame are stamped with.
        self.last_time = ctx.input(|i| i.time);
        if let Some(e) = self.engine.as_mut().filter(|e| e.sink_volume_held) {
            e.push_sink_volume();
            // Paused: nothing plays the old boost, and resuming redraws anyway.
            if e.sink_volume_held && e.sink.as_ref().is_some_and(|s| !s.is_paused()) {
                ctx.request_repaint_after(Duration::from_millis(16));
            }
        }
        if let Some((i, at)) = self.pickup {
            if self.current_index != Some(i) {
                self.pickup = None;
            } else if self.play_state == PlayState::Playing {
                self.pickup = None;
                self.seek_to(at);
                self.welcome_back();
            }
        }
        if let Some((song, t)) = self.scrobble.tick(self.play_state == PlayState::Playing) {
            wrapped::log(&moosik_dir(), &wrapped::Listen { t, at: wrapped::local_now(), artist: song.artist, title: song.title,
                album: song.album, secs: song.seconds.unwrap_or(0.0) });
        }
        // Files, folders and playlists dropped on the window join the queue.
        let dropped: Vec<PathBuf> = ctx.input(|i| i.raw.dropped_files.iter().filter_map(|f| f.path.clone()).collect());
        for p in dropped {
            self.enqueue(p);
        }
        // --- Frame limiter ---------------------------------------------------
        // eframe + an immediate child viewport (the spectrum window) free-run
        // the repaint loop: the child requests a repaint every frame, which
        // overrides request_repaint_after, so the window was redrawing at
        // ~900 fps and burning ~30% CPU. request_repaint_after is only an
        // upper bound on the wait, so it cannot cap this on its own. Park the
        // UI thread to the target frame interval instead — this yields the CPU
        // (the thread sleeps, it does not spin) and hard-caps the real rate.
        //
        // Target = spectrum's max_fps while that window is open (it drives the
        // animation), else 60 fps for the main window's seek bar.
        // Every boundary the device has already crossed, folded first.
        //
        // The evidence below is scoped to the session generation it was raised
        // in, and the rollover is what advances that generation. Polling
        // before folding meant a callback that crossed A→B and dropped out in
        // B had its dropout applied while the state still said A: the track
        // that had finished cleanly was marked as having lost its claim, and
        // the track that had actually dropped out started clean a few
        // statements later. Both surfaces were wrong, in opposite directions.
        // Fold background startup playlist hydration & deferred AutoEq check.
        self.startup_frames = self.startup_frames.saturating_add(1);
        if self.autoeq_deferred && self.startup_frames >= 2 {
            self.autoeq_deferred = false;
            autoeq::refresh_in_background();
        }
        if let Some(rx) = self.playlist_hydrate_rx.take() {
            let mut disconnected = false;
            for _ in 0..32 {
                match rx.try_recv() {
                    Ok((path, full)) => {
                        for t in &mut self.playlist {
                            if t.path == path && t.sample_rate.is_none() {
                                *t = full.clone();
                            }
                        }
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if !disconnected {
                self.playlist_hydrate_rx = Some(rx);
            }
        }

        self.fold_reached_boundaries();
        if self.appearance.eq_auto_preamp || self.preamp_analysis.active() {
            let path = self.engine.as_ref()
                .filter(|_| self.play_state != PlayState::Stopped && !self.spectrum_window.analyzer.analysis_busy())
                .filter(|e| e.sink.is_some() && !e.on_bp_stream() && !e.on_native_stream())
                .and_then(|_| self.current_index)
                .and_then(|i| self.playlist.get(i))
                .map(|t| t.path.as_path());
            self.preamp_analysis.update(&self.spectrum_window.eq_state, path, ctx);
        }

        // Fold any realtime integrity fault into the session claim before
        // anything draws. A dropout revokes the diamond within a frame of
        // happening rather than at the end of the track.
        if let Some(ref mut engine) = self.engine {
            engine.bp_poll_integrity();
            let now = self.current_index
                .and_then(|i| self.playlist.get(i))
                .map(|t| t.path.clone());
            engine.poll_q31_scan(now.as_deref());
        }

        // And the cached now-playing line, which names a route that has just
        // had the chance to change under it.
        //
        // Compared on the whole headline rather than on the badge: a dropout
        // replaced by the backend write failure that ended the track is two
        // different sentences under one `Faulted` badge, and comparing badges
        // left the first one on screen. And only while playing — the refresh
        // used to fire regardless, so a stopped player got "Playing: …" put
        // back on the bar by the next tick.
        if let Some(idx) = self.current_index {
            let live = self
                .engine
                .as_ref()
                .map(|e| e.bp_state.headline())
                .unwrap_or_default();
            let playing = self.play_state != PlayState::Stopped;
            let playlist = &self.playlist;
            let engine = &self.engine;
            self.status.refresh(&live, playing, || {
                let title = playlist.get(idx).map(|t| t.title.as_str()).unwrap_or("");
                let presentation = engine.as_ref().map(|e| e.bp_state.presentation());
                now_playing_status(presentation.as_ref(), title).0
            });
        }

        #[cfg(test)]
        let piece3_legacy = v163r2_piece3_legacy();
        #[cfg(not(test))]
        let piece3_legacy = false;
        let detached_child_open = (!self.appearance.visual.modern && self.spectrum_window.open)
            || self.info_open
            || self.lyrics_window.is_open()
            || self.tag_window.open;
        let (egui_minimized_alone, root_focused_or_input, other_vp_visible) = ctx.input(|i| {
            let other_vis = i.raw.viewports.iter().any(|(id, vp)| *id != egui::ViewportId::ROOT && vp.minimized != Some(true));
            let min = !piece3_legacy
                && !detached_child_open
                && i.viewport().minimized == Some(true)
                && !other_vis;
            let active = i.focused || !i.events.is_empty();
            (min, active, other_vis)
        });
        let win32_hidden_or_min = !piece3_legacy
            && !detached_child_open
            && !other_vp_visible
            && self.win32_hidden_or_minimized();
        let root_minimized_alone = egui_minimized_alone || win32_hidden_or_min;
        let restored_from_min = self.was_hidden_or_min && !root_minimized_alone;
        self.was_hidden_or_min = root_minimized_alone;
        let clear_occl = root_focused_or_input || root_minimized_alone || detached_child_open;
        let cache_expired = self.occluded_checked.is_none_or(|t| t.elapsed() >= Duration::from_millis(200));
        let prev_occl = self.root_occluded;
        #[cfg(test)]
        let step_res = if let Some(ov) = self.occluded_override {
            self.root_occluded = ov;
            OcclusionStepResult { occluded: ov, queried: false, uncovered_now: prev_occl && !ov }
        } else {
            let res = step_occlusion_state(prev_occl, cache_expired, clear_occl, || {
                is_hwnd_fully_occluded(self.root_hwnd)
            });
            self.root_occluded = res.occluded;
            if clear_occl || res.queried {
                self.occluded_checked = Some(Instant::now());
            }
            res
        };
        #[cfg(not(test))]
        let step_res = {
            let res = step_occlusion_state(prev_occl, cache_expired, clear_occl, || {
                is_hwnd_fully_occluded(self.root_hwnd)
            });
            self.root_occluded = res.occluded;
            if clear_occl || res.queried {
                self.occluded_checked = Some(Instant::now());
            }
            res
        };
        if step_res.uncovered_now || restored_from_min {
            self.last_frame = None;
            ctx.request_repaint();
        }
        let root_occluded_alone = !piece3_legacy && !detached_child_open && !root_minimized_alone && self.root_occluded;
        let root_hidden_or_occluded = root_minimized_alone || root_occluded_alone;

        let spectrum_open = self.spectrum_window.open;
        let seeking = self.engine.as_ref().is_some_and(|e| e.is_seeking());
        let animating = self.play_state == PlayState::Playing
            || seeking
            // Owned or waiting, cancelled or not: the spectrum's tick has to keep
            // running until a finished job is consumed and the next one started,
            // or a request made while paused would never begin.
            || self.spectrum_window.analyzer.analysis_active();
        // Drive frames while anything is animating (incl. a pending background
        // seek), or to cap an open detached Classic spectrum viewport, or while
        // an idle embedded spectrum still has background completions in flight.
        let shell_anim = self.appearance.visual.modern && self.shell.animating;
        // A toy moving with the music asks for frames like a tween does, but
        // at the playing rate.
        let shell_ambient = self.appearance.visual.modern && self.shell.ambient;
        let spectrum_spin = if piece3_legacy {
            spectrum_open
        } else {
            (spectrum_open && !self.appearance.visual.modern)
                || (spectrum_open && self.spectrum_window.has_pending_idle_work())
        };
        let want_frames = !root_minimized_alone && !root_occluded_alone && (animating || spectrum_spin || shell_anim || shell_ambient);
        let plan = want_frames.then(|| {
            let pos = self.elapsed().as_secs_f64();
            repaint_plan(&RepaintState {
                playing: self.play_state == PlayState::Playing,
                busy: seeking || self.spectrum_window.analyzer.analysis_active(),
                spectrum_open,
                // Music-driven motion runs at the screen's rate only while the
                // music plays; paused, a spinning spectrum keeps its own pace.
                tween: shell_anim || (self.play_state == PlayState::Playing && self.shell_match_refresh()
                    && (shell_ambient || self.shell_moves_with_music())),
                // A detached window (Info, Lyrics, Tags) may move too.
                ambient: shell_ambient || self.shell_moves_with_music() || detached_child_open,
                max_fps: self.spectrum_window.max_fps,
                refresh_hz: self.refresh_hz,
                pos,
                total: self.current_duration().map(|d| d.as_secs_f64()),
                rate: self.practice_setting().tempo as f64,
                bar_px: self.seek_px,
                lyrics_due: self.shell_lyrics_due(),
            })
        });
        if let Some(Plan::After(d)) = plan {
            // Nothing moves but the seek bar and the clock: one wake-up when
            // either would change, instead of a frame every 60th of a second.
            self.last_frame = None;
            ctx.request_repaint_after(d);
        } else if let Some(Plan::Paced(target_fps)) = plan {
            // The screen the window is on now: it may have been dragged to
            // another one, or the rate changed in Windows' settings.
            if self.refresh_checked.is_none_or(|t| t.elapsed().as_secs_f32() > 1.0) {
                self.refresh_checked = Some(Instant::now());
                let at = ctx.input(|i| i.viewport().outer_rect.map(|r| {
                    let c = r.center() * i.pixels_per_point;
                    (c.x as i32, c.y as i32)
                }));
                // Asked on a thread: EnumDisplaySettingsW goes to the driver
                // and can take milliseconds of a 5.5 ms frame. The answer is
                // picked up from the next check on.
                static HZ: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                static ASKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                use std::sync::atomic::Ordering::Relaxed;
                if !ASKING.swap(true, Relaxed) {
                    let spawned = std::thread::Builder::new().name("refresh-rate".into()).spawn(move || {
                        if let Some(hz) = monitor_refresh_hz_at(at) {
                            HZ.store(hz.to_bits(), Relaxed);
                        }
                        ASKING.store(false, Relaxed);
                    });
                    if spawned.is_err() {
                        ASKING.store(false, Relaxed);
                    }
                }
                let hz = f32::from_bits(HZ.load(Relaxed));
                if hz > 0.0 {
                    self.refresh_hz = hz.clamp(30.0, 240.0);
                }
            }
            if let Some(last) = self.last_frame {
                let swap_wait = self.update_end.map_or(Duration::ZERO, |t| t.elapsed());
                pace_frame(last, swap_wait, target_fps, self.refresh_hz);
            }
            self.last_frame = Some(Instant::now());
            // Keep the loop running at our paced rate. We've already slept, so
            // this just schedules the next frame; when idle we skip it and fall
            // back to eframe's reactive (event-driven) mode → ~0% CPU.
            ctx.request_repaint();
        } else {
            self.last_frame = None;
        }
        let need_high_timer = matches!(plan, Some(Plan::Paced(_)))
            || self.play_state == PlayState::Playing
            || self.engine.as_ref().is_some_and(|e| e.on_bp_stream() || e.on_native_stream());
        self.timer_res.update(need_high_timer);

        // --- Typography / UI scale ---
        // Apply the configured zoom factor (egui scales point sizes too, so all
        // fixed `.size()` text scales proportionally). set_zoom_factor only
        // triggers a relayout when the value actually changes, so calling it
        // every frame is cheap.
        let scale = self.appearance.ui_scale.clamp(UI_SCALE_MIN, UI_SCALE_MAX);
        if (ctx.zoom_factor() - scale).abs() > f32::EPSILON {
            ctx.set_zoom_factor(scale);
        }

        // --- OS media-key / transport events ---
        self.handle_media_events();

        // --- Keyboard shortcuts: the table in `shortcuts.rs` ---
        // Ctrl+F (focus the search) works while typing; the rest wait until
        // no widget has the keyboard.
        self.shortcut_keys(ctx);

        // --- collect finished bit-perfect device scan ---
        if let Some(ref rx) = self.bp_scan_rx {
            match rx.try_recv() {
                Ok(devices) => {
                    self.bp_devices = Some(devices);
                    self.bp_scan_rx = None;
                    self.sync_up_rates();
                }
                // The scan never started or died: an empty list (Rescan
                // tries again), not "Scanning…" for ever.
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.bp_devices = Some(Vec::new());
                    self.bp_scan_rx = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
        }

        // The EQ is edited in the spectrum window, which has no way to call
        // back into the engine. Recomputing the published chain here costs two
        // atomics and a `try_lock` per frame and keeps the panel describing
        // what is in the path *now* rather than what was in it when the track
        // started.
        self.on_eq_changed();

        // --- install a completed background seek, if any ---
        let seek = self
            .engine
            .as_mut()
            .map(|e| e.poll_pending_seek())
            .unwrap_or(SeekOutcome::Idle);
        // The status line, through the one function that decides it, so that
        // "put the notice up" and "take it down again" cannot drift apart.
        if !matches!(seek, SeekOutcome::Idle) {
            let (resumed_line, resumed_headline) = match self.current_index {
                Some(i) => self.now_playing_pair(i),
                None => (String::new(), String::new()),
            };
            let mut notice = self.seek_notice;
            let line = seek_status_line(&seek, &mut notice, || resumed_line);
            self.seek_notice = notice;
            match seek {
                // A landing puts the now-playing line back — but only if it
                // had put a notice up to replace. A seek fast enough to land
                // before "Seeking to …" is ever shown produces no line here,
                // and taking ownership anyway handed the app whatever message
                // the listener was looking at, to be regenerated away on the
                // next tick.
                SeekOutcome::Landed(_) => {
                    self.status
                        .landed(line.is_some(), line.unwrap_or_default(), resumed_headline);
                }
                // A failure, and a provisional notice, are both things the
                // listener has just been told.
                SeekOutcome::Failed(_) | SeekOutcome::Provisional(_) => {
                    if let Some(line) = line {
                        self.set_transient(line);
                    }
                }
                // Nothing to say, and nothing changes hands.
                SeekOutcome::Idle | SeekOutcome::Working => {
                    debug_assert!(line.is_none());
                }
            }
        }
        match seek {
            SeekOutcome::Idle | SeekOutcome::Working | SeekOutcome::Provisional(_) => {}
            SeekOutcome::Landed(at) => {
                // The spectrum follows where the decoder actually landed, not
                // where the slider was dragged to — and so does the bar, which
                // was left showing the request. The source that landed is the
                // one now feeding the tap.
                let path = self.current_track_path();
                restart_spectrum(
                    self.engine.as_ref(),
                    &mut self.spectrum_window,
                    path.as_deref(),
                    Some(at),
                );
                self.seek_pos = self
                    .current_index
                    .and_then(|i| self.playlist.get(i))
                    .and_then(|t| t.duration)
                    .map(|d| (at.as_secs_f32() / d.as_secs_f32().max(0.001)).clamp(0.0, 1.0))
                    .unwrap_or(self.seek_pos);
            }
            SeekOutcome::Failed(why) => {
                // Said once, and playback stops rather than sitting silent
                // with the old position still on the slider. The engine has
                // already been put back where it was; every surface follows it
                // there, including the two that used to be left describing the
                // position the pointer was dropped on.
                crate::mlog!("seek failed: {}", why.describe());
                self.play_state = async_seek_failure_state();
                let at = self.elapsed();
                // Nothing is open after an abandoned seek: the tap goes too.
                let path = self.current_track_path();
                restart_spectrum(
                    self.engine.as_ref(),
                    &mut self.spectrum_window,
                    path.as_deref(),
                    Some(at),
                );
                self.seek_pos = self
                    .current_index
                    .and_then(|i| self.playlist.get(i))
                    .and_then(|t| t.duration)
                    .map(|d| (at.as_secs_f32() / d.as_secs_f32().max(0.001)).clamp(0.0, 1.0))
                    .unwrap_or(0.0);
            }
        }

        // --- gapless roll-over + auto-advance when a track finishes ---
        if self.play_state == PlayState::Playing {
            // A-B repeat keeps playback inside the current track: loop back to A
            // at B, and skip all advance / gapless logic while it's active.
            // Read every tick, so a claim made while nothing was waiting for one
            // (an A-B loop, a seek) is never taken later for a hand-off.
            let shared = self.engine.as_ref().map(|e| !e.on_bp_stream()).unwrap_or(false);
            let claimed = shared && self.engine.as_mut().is_some_and(|e| e.tap_claimed_since());
            if let (Some(a), Some(b)) = (self.ab_a, self.ab_b) {
                if self.elapsed() >= b {
                    self.seek_to(a);
                    self.shell.ab_laps += 1;
                }
            } else {
                // Bit-perfect: the device reports exact frame boundaries as it
                // plays through gaplessly-chained tracks (possibly several per
                // frame). Anything crossed since the fold at the top of this
                // tick is picked up here; the next tick folds before it polls,
                // so no boundary is ever read past.
                self.fold_reached_boundaries();
                // Normal mode: no per-source callback, so detect the boundary by time.
                // Excludes real bp/DoP sessions: those report frame-exact
                // boundaries above (bp_poll_boundary), and letting the clock
                // fire first would roll the UI over before the position base
                // advances (early title switch + position glitch). DSD fallback
                // is NOT excluded — on_bp_stream() is false for it even with
                // the global 💎 toggle on, since it's really on the rodio path
                // and the clock is the only boundary signal it has.
                // Timed by the track's declared duration, not observed.
                //
                // `rodio` reports nothing when one appended source ends and
                // the next begins, so on this route there is no boundary to
                // detect — only a clock and a number from a tag. A wrong or
                // missing duration moves the title, the spectrum and the
                // published source at the wrong moment, and there is nothing
                // here that could notice. The bit-perfect path is different in
                // kind: it counts frames the device has actually taken and the
                // render thread crosses at the sample.
                //
                // So the hand-off is now read off the tap where it can be: a
                // queued track's tap claims when the mixer first pulls from
                // it, and counts the frames pulled since. The declared length
                // only stands in if no claim ever comes. Timed by the tag
                // alone, every lap of Repeat One added the tag's error to the
                // clock, and the spectrum drifted away from the music.
                let overdue = self.current_index
                    .and_then(|i| self.playlist.get(i)).and_then(|t| t.duration)
                    .is_some_and(|d| self.elapsed() >= d + Duration::from_secs(5));
                if let Some(next) = self.gapless_next
                    && shared
                    && (claimed || overdue)
                {
                    if claimed {
                        let sr = self.playlist.get(next).and_then(|t| t.sample_rate)
                            .or_else(|| self.engine.as_ref().map(|e| e.last_sample_rate))
                            .unwrap_or(44_100);
                        if let Some(e) = self.engine.as_mut() {
                            let frames = e.tap_played_frames();
                            e.handoff_at = Some(Duration::from_secs_f64(frames as f64 / sr.max(1) as f64));
                        }
                    } else {
                        mlog!("handoff shared: no claim from the queued track; going by the declared length");
                    }
                    self.gapless_rollover();
                }


                // A stream that reached the end of its source advances —
                // unless the sleep timer is set to stop at the end of this
                // track. A stream that *failed* stops, once, visibly, and is
                // never reopened by anything but the user: this is the gate
                // that turned a deterministically failing file into hundreds
                // of consecutive reopens under Repeat One.
                let completion = self
                    .engine
                    .as_ref()
                    .map(|e| e.completion())
                    .unwrap_or(bitperfect::Completion::Running);
                match bitperfect::on_completion(completion, self.sleep_end_of_track) {
                    bitperfect::TickAction::Nothing => {}
                    bitperfect::TickAction::Advance => self.next_track(),
                    bitperfect::TickAction::StopAtEndOfTrack => {
                        self.sleep_end_of_track = false;
                        self.stop();
                    }
                    bitperfect::TickAction::Halt(reason) => self.halt_on_failure(reason),
                }

                // Prebuffer the next track once we're near the end of this one.
                // Suppressed when we'll stop at the end anyway.
                // Nothing to prebuffer onto a session that is already over —
                // and on a failed one, arming a successor is how the same
                // failure gets a second chance to look like progress.
                let over = self.engine.as_ref().map(|e| e.is_finished()).unwrap_or(true);
                if !self.sleep_end_of_track && !over {
                    self.try_arm_gapless();
                }
            }
        }

        // --- a backend that dies while paused still dies ---
        //
        // Everything above is inside `play_state == Playing`, which is right
        // for advancing a playlist and wrong for noticing a failure. A paused
        // session still holds an exclusive device, and a driver reset or a
        // dead render thread while paused left the player sitting on it: the
        // failure was recorded, nothing read it, and the handle was released
        // only when the listener happened to press play. Auto-advance stays
        // where it is — a paused track has not ended — but a failure is not an
        // ending and does not wait for one.
        if self.play_state == PlayState::Paused {
            let completion = self
                .engine
                .as_ref()
                .map(|e| e.completion())
                .unwrap_or(bitperfect::Completion::Running);
            match paused_completion(completion) {
                PausedTick::Nothing => {}
                PausedTick::Halt(reason) => self.halt_on_failure(reason),
            }
        }

        // --- Sleep timer (fixed deadline) ---
        if let Some(dl) = self.sleep_deadline
            && Instant::now() >= dl {
            self.sleep_deadline = None;
            if self.play_state == PlayState::Playing {
                self.toggle_play_pause(); // pause
            }
        }

        // The engine follows the volume, faded toward a sleep timer's end:
        // the user's setting itself never moves, so the next Play is at full
        // volume. A locked (bit-perfect) volume cannot fade and just pauses.
        let fade = self.sleep_fade();
        if fade < 1.0 {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
        let want = self.volume * fade;
        if let Some(ref mut engine) = self.engine
            && (engine.volume - want).abs() > 0.001 {
            engine.set_volume(want);
        }

        if root_minimized_alone {
            let elapsed_secs = self.elapsed().as_secs_f64();
            self.spectrum_window.bit_perfect =
                self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(self.bit_perfect);
            self.spectrum_window.palette_kind = self.appearance.spectrum_palette;
            self.spectrum_window.palette_accent = self.track_accent;
            self.shell_prepare_spectrum();
            self.spectrum_window.tick(elapsed_secs, false);
            if self.appearance.visual.modern {
                self.shell_tick_minimized(ctx);
            }
            self.sync_media_os();
            self.update_replay_gain();
            self.persist_player_prefs_if_changed();
            self.persist_session_if_due();
            self.persist_appearance_if_dirty(ctx);
            ctx.preserve_skipped_ui_pass();
            if animating || self.spectrum_window.has_pending_idle_work() {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
            return;
        }

        if root_occluded_alone && !eframe::moosik_counters::root_screenshot_pending() {
            let elapsed_secs = self.elapsed().as_secs_f64();
            let is_playing = self.play_state == PlayState::Playing;
            self.spectrum_window.bit_perfect =
                self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(self.bit_perfect);
            self.spectrum_window.palette_kind = self.appearance.spectrum_palette;
            self.spectrum_window.palette_accent = self.track_accent;
            self.spectrum_window.whole_track.occluded = true;
            self.shell_prepare_spectrum();
            self.spectrum_window.tick(elapsed_secs, false);
            let video = self.video_frame(ctx, true);
            self.spectrum_window.video = video.filter(|_| self.appearance.video_spectrum);
            self.spectrum_window.video_brightness = self.appearance.video_brightness;
            if self.occluded_last_track != self.current_index
                || self.spectrum_window.current_art.is_none()
            {
                if self.occluded_last_track != self.current_index {
                    self.occluded_dirty = true;
                    self.occluded_last_track = self.current_index;
                }
                self.spectrum_window.current_art = self.current_index
                    .and_then(|i| self.playlist.get(i))
                    .and_then(|t| self.art_cache.get_or_load(&t.path, ctx));
                self.track_accent = self.current_accent();
                self.spectrum_window.palette_accent = self.track_accent;
            } else {
                self.art_cache.poll(ctx);
            }
            if let Some(a) = &mut self.audition {
                let shared = self.engine.as_ref().and_then(|e| e.rodio_out.as_ref()).map(|(_, h)| h);
                if a.tick(shared, self.volume) {
                    ctx.request_repaint_after(Duration::from_millis(100));
                } else {
                    if let Some(e) = a.error.take() {
                        self.spectrum_window.whole_track.say(e);
                    }
                    self.audition = None;
                }
            }
            if is_playing && let Some(mut a) = self.audition.take() {
                a.stop();
            }
            if self.appearance.visual.modern {
                self.shell_tick_occluded(ctx, is_playing);
            }
            self.sync_media_os();
            self.update_replay_gain();
            self.persist_player_prefs_if_changed();
            self.persist_session_if_due();
            self.persist_appearance_if_dirty(ctx);
            ctx.preserve_skipped_ui_pass();
            eframe::moosik_counters::set_root_skip_paint(true);
            let any_frame_consumer = animating
                || spectrum_spin
                || shell_anim
                || shell_ambient
                || self.occluded_dirty
                || self.spectrum_window.has_pending_idle_work();
            if any_frame_consumer {
                ctx.request_repaint_after(Duration::from_millis(250));
            }
            self.update_end = Some(Instant::now());
            return;
        }
        self.occluded_dirty = false;
        self.occluded_last_track = self.current_index;

        // Repaint pacing is handled by the frame limiter at the top of update().

        // Advance spectrum analyzer and render window
        let elapsed_secs = self.elapsed().as_secs_f64();
        let is_playing = self.play_state == PlayState::Playing;
        // Whether EQ is actually out of the current audio path — drives the
        // "is the plotted spectrum EQ-modified" overlay logic. Pushed every
        // frame (not just on toggle) so it tracks the *active session*, not
        // the global bit-perfect toggle: a DSD track played via DoP has EQ
        // bypassed regardless of that toggle, while a DSD track that fell
        // back to PCM has EQ applied even with the toggle on.
        self.spectrum_window.bit_perfect =
            self.engine.as_ref().map(|e| e.on_bp_stream()).unwrap_or(self.bit_perfect);
        // Push the current appearance into the spectrum window so its visualisers
        // (incl. the spectrogram fed inside tick()) use the selected palette.
        self.spectrum_window.palette_kind = self.appearance.spectrum_palette;
        self.spectrum_window.palette_accent = self.track_accent;
        self.spectrum_window.whole_track.occluded = root_hidden_or_occluded;
        self.shell_prepare_spectrum();
        self.spectrum_window.tick(elapsed_secs, is_playing && !root_hidden_or_occluded);
        // Update current art for the spectrum window (loads it if needed), then
        // refresh the per-track accent now that the art is available.
        let video = self.video_frame(ctx, root_hidden_or_occluded);
        self.spectrum_window.video = video.filter(|_| self.appearance.video_spectrum);
        self.spectrum_window.video_brightness = self.appearance.video_brightness;
        self.spectrum_window.progress_ring = self.appearance.visual.skeletons;
        self.spectrum_window.current_art = self.current_index
            .and_then(|i| self.playlist.get(i))
            .and_then(|t| self.art_cache.get_or_load(&t.path, ctx));
        self.track_accent = self.current_accent();
        self.spectrum_window.palette_accent = self.track_accent;
        self.spectrum_window.show(ctx);
        // A click in the whole-track view seeks through the same path as the
        // seek bar and the arrow keys, and only with a current track.
        if let Some(t) = self.spectrum_window.take_seek_request()
            && self.current_index.is_some()
            && t.is_finite()
        {
            self.seek_to(Duration::from_secs_f64(t.max(0.0)));
        }
        // A box of the whole-track view to hear: the song pauses for it.
        if let Some(r) = self.spectrum_window.take_audition_request()
            && let Some(path) = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| t.path.clone())
        {
            if self.play_state == PlayState::Playing {
                self.toggle_play_pause();
            }
            self.audition = Some(audition::Player::start(path, r));
        }
        if let Some(a) = &mut self.audition {
            let shared = self.engine.as_ref().and_then(|e| e.rodio_out.as_ref()).map(|(_, h)| h);
            if a.tick(shared, self.volume) {
                ctx.request_repaint_after(Duration::from_millis(100));
            } else {
                if let Some(e) = a.error.take() {
                    self.spectrum_window.whole_track.say(e);
                }
                self.audition = None;
            }
        }
        if self.play_state == PlayState::Playing && let Some(mut a) = self.audition.take() {
            a.stop();
        }
        // The palette selector lives in the spectrum window; persist any change
        // it made back into the Appearance settings.
        if self.spectrum_window.palette_kind != self.appearance.spectrum_palette {
            self.appearance.spectrum_palette = self.spectrum_window.palette_kind;
            save_appearance(&moosik_dir(), &self.appearance);
        }

        self.headphone_eq_window(ctx);
        if let Some(d) = &mut self.shell.upsample
            && !d.show(ctx, &moosik_dir().join("cache"))
        {
            self.shell.upsample = None;
        }

        // --- Info window (separate OS viewport) ---
        if self.info_open
            && let Some(idx) = self.current_index {
            let track = self.playlist[idx].clone();
            let mut close = false;
            let mut abx_started = false;
            let vp_id = egui::ViewportId::from_hash_of("moosik_info");
            let vp_builder = egui::ViewportBuilder::default()
                .with_title(format!("Info — {}", track.title))
                .with_inner_size([460.0, 540.0])
                .with_resizable(true);
            ctx.show_viewport_immediate(vp_id, vp_builder, |vp_ctx, _class| {
                if vp_ctx.input(|i| i.viewport().close_requested()) {
                    close = true;
                    return;
                }
                egui::CentralPanel::default().frame(self.window_frame(vp_ctx)).show(vp_ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        show_track_info(ui, self.appearance.visual.modern, &track, self.stats.get(&track.path).cloned(), self.spectrum_window.spectral_ceiling.clone(), self.spectrum_window.track_analysis.as_ref());
                        // A sharp ceiling from the spectrum, for the lossy-source check.
                        let cutoff = self.spectrum_window.spectral_ceiling.as_ref().filter(|c| c.rolloff_octaves < 0.35).map(|c| c.hz);
                        abx_started |= measure_section(ui, self.appearance.visual.modern, &mut self.measure, &track, cutoff);
                    });
                });
            });
            if let Some((name, pre, bands)) = self.measure.match_eq.take() {
                self.spectrum_window.apply_correction(name, pre, bands);
            }
            if close {
                self.info_open = false;
                // A blind test ends with the window.
                self.measure.abx = None;
            }
            // A blind test plays on its own: the player pauses for it.
            if abx_started && self.play_state == PlayState::Playing {
                self.toggle_play_pause();
            }
        }

        // ---------------------------------------------------------------
        // Lyrics window (own viewport, so it can live on a second screen)
        // ---------------------------------------------------------------
        // Lyrics are looked for unasked (a setting, on at first), once per
        // song and only while something put lyrics on screen last frame
        // (Listen, theater subtitles, the overlay, the window): no requests for
        // a song whose lyrics nobody is looking at. A song with no artist to go
        // by is left to the button.
        if std::mem::take(&mut self.lyrics_window.shown)
            && self.appearance.lyrics_auto
            && let Some(t) = self.current_index.and_then(|i| self.playlist.get(i))
            && t.artist != "Unknown Artist"
            && self.lyrics_window.auto_for.as_deref() != Some(t.path.as_path())
        {
            self.lyrics_window.auto_for = Some(t.path.clone());
            let tref = lyrics::ui::TrackRef { path: &t.path, title: &t.title, artist: &t.artist, album: &t.album, duration: t.duration };
            self.lyrics_window.find_if_missing(tref);
        }
        if self.lyrics_window.is_open() {
            // The raw position, not the smoothed one: the editor's Stamp
            // saves it into lyric timings, and the shown position may run up
            // to 50 ms ahead. The karaoke sweep may step a little at high rates.
            let pos = self.elapsed();
            let tref = self.current_index.map(|i| {
                let t = &self.playlist[i];
                lyrics::ui::TrackRef {
                    path: &t.path, title: &t.title, artist: &t.artist,
                    album: &t.album, duration: t.duration,
                }
            });
            // The window never touches playback; it reports what it wants.
            self.lyrics_window.page_fill = self.page_fill();
            if let lyrics::ui::LyricsAction::Seek(to) =
                self.lyrics_window.ui(ctx, tref, pos)
            {
                self.seek_to(to);
            }
            // Its persisted preferences, written when they change — the text
            // size once a slider drag is let go, not once per step of it.
            let size = lyrics_text_size_to_save(
                self.lyrics_window.text_size(),
                self.appearance.lyrics_text_size,
                self.lyrics_window.text_size_settled(),
            );
            if self.lyrics_window.translation_display != self.appearance.lyrics_translation || size.is_some() {
                self.appearance.lyrics_translation = self.lyrics_window.translation_display;
                if let Some(s) = size {
                    self.appearance.lyrics_text_size = s;
                }
                save_appearance(&moosik_dir(), &self.appearance);
            }
        }

        // ---------------------------------------------------------------
        // Tag editor (own viewport)
        // ---------------------------------------------------------------
        if self.tag_window.open
            && let Some(i) = self.current_index
        {
            let (path, title) = (self.playlist[i].path.clone(), self.playlist[i].title.clone());
            self.tag_window.page_fill = self.page_fill();
            if self.tag_window.ui(ctx, Some(&path), &title) {
                // Tags changed on disk — the playlist row is now stale.
                self.playlist[i] = Track::load(path);
            }
        }

        // Frosted panels and switches (Modern only): the style goes in or
        // back out when the switch (or the layout) changes, and the drawer's
        // widgets learn how to look this frame.
        {
            let v = &self.appearance.visual;
            let frosted = v.modern && v.frosted_panels;
            if panels::sync_style(ctx, frosted) {
                apply_theme(ctx, self.appearance.theme.is_dark());
            }
            let secs = if v.animations { 0.22 * v.duration_scale.clamp(0.1, 4.0) } else { 0.0 };
            panels::set_look(ctx, panels::PanelLook { switches: frosted, secs, accent: self.track_accent });
        }
        self.spectrum_window.plot_look = self.appearance.visual.plot_look();
        if self.appearance.visual.modern {
            self.shell_ui(ctx, root_hidden_or_occluded);
        } else {
            // ---------------------------------------------------------------
            // Top panel – now playing metadata
            // ---------------------------------------------------------------
            egui::TopBottomPanel::top("now_playing").min_height(70.0).show(ctx, |ui| {
                ui.add_space(8.0);
                if let Some(idx) = self.current_index {
                    let track = &self.playlist[idx];
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        let dark = ui.visuals().dark_mode;
                        ui.vertical(|ui| {
                            ui.label(RichText::new(&track.title).font(name_font(&track.title, 18.0)).strong().color(pal::text_strong(dark)));
                            ui.label(
                                RichText::new(format!("{} — {}", track.artist, track.album))
                                    .size(13.0)
                                    .color(pal::text_dim(dark)),
                            );
                        });
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.add_space(12.0);
                            let dark = ui.visuals().dark_mode;
                            let (state_icon, state_col) = match self.play_state {
                                PlayState::Playing => ("▶ Playing", self.track_accent),
                                PlayState::Paused  => ("⏸ Paused",  pal::amber(dark)),
                                PlayState::Stopped => ("⏹ Stopped", pal::muted(dark)),
                            };
                            ui.label(RichText::new(state_icon).size(13.0).color(state_col));
                        });
                    });
                } else {
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        ui.add_space(12.0);
                        ui.label(RichText::new("No track loaded").size(16.0).color(pal::text_faint(ui.visuals().dark_mode)));
                    });
                }
                ui.add_space(8.0);
            });

            // ---------------------------------------------------------------
            // Bottom panel – controls + seek + volume
            // ---------------------------------------------------------------
            let panel_min_h = if self.spectrum_window.waveform.is_some() { 138.0 } else { 110.0 };
            egui::TopBottomPanel::bottom("controls").min_height(panel_min_h).show(ctx, |ui| {
                ui.add_space(10.0);
                self.seek_bar_ui(ui);
                ui.add_space(6.0);
                self.transport_toolbar_ui(ui);
                self.status_lines_ui(ui);
                ui.add_space(6.0);
            });

            // ---------------------------------------------------------------
            // Central panel – playlist store + playlist
            // ---------------------------------------------------------------
            egui::CentralPanel::default().show(ctx, |ui| self.playlist_ui(ui));
        }

        // Toasts float just above the player bar: after every panel, the
        // space panels left (the central one does not count) ends at the
        // bar's top in both layouts (Modern 134, Classic 110-138 and growing).
        // The mini player has no room for them (they would cover and catch
        // its buttons): they wait, timers stopped, until it is left.
        self.take_preset_delete();
        // Esc clears the playlist filter when it has focus, or when nothing
        // else is focused (so Esc while typing in another field is left alone).
        // After the UI: a sheet, the settings drawer or theater over the list
        // takes the Esc first (each consumes it), and only one thing closes.
        let filter_id = egui::Id::new("playlist_filter");
        if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            let (filter_focused, nothing_focused) =
                ctx.memory(|m| (m.has_focus(filter_id), m.focused().is_none()));
            if filter_focused || (nothing_focused && !self.filter_query.is_empty()) {
                ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
                self.filter_query.clear();
                ctx.memory_mut(|m| m.surrender_focus(filter_id));
            }
        }
        if self.appearance.visual.modern {
            self.esc_headshake(ctx);
        }
        // Ctrl+Z: not while a text field has the keys (it undoes typing there).
        if ctx.memory(|m| m.focused().is_none())
            && self.undo_by_key()
            && ctx.input(|i| i.modifiers.ctrl && !i.modifiers.shift && i.key_pressed(egui::Key::Z))
        {
            self.undo_last();
        }
        if self.appearance.visual.modern && self.shell.is_mini() {
            self.toasts.hold(ctx.input(|i| i.time));
        } else {
            let screen = ctx.screen_rect();
            let mut anchor = screen;
            anchor.max.y = ctx.available_rect().bottom().clamp(screen.top(), screen.bottom());
            if self.appearance.visual.modern && self.shell.settings_open() {
                // Center toasts in the visible content area beside the open Settings drawer.
                anchor.max.x = ctx.available_rect().right().clamp((screen.left() + 260.0).min(screen.right()), screen.right());
            }
            let v = &self.appearance.visual;
            let (scale, fx) = if v.animations { (v.duration_scale, v.fx_intensity) } else { (0.0, 0.0) };
            self.toasts.springy = v.modern && v.toast_spring;
            let style = self.shell_toast_style();
            let acted = self.toasts.show(ctx, anchor, &style, scale, fx);
            if acted.is_some() && acted == self.undo.as_ref().and_then(|u| u.toast) {
                self.undo_last();
            }
        }

        // Reflect final playback state of this frame to the OS controls.
        self.sync_media_os();
        // Apply ReplayGain (idempotent; catches track change, mode change,
        // bit-perfect toggle, and the measured LUFS landing mid-track).
        self.update_replay_gain();
        // Persist volume / loop mode if they changed this frame (throttled).
        self.persist_player_prefs_if_changed();
        self.persist_session_if_due();
        self.persist_appearance_if_dirty(ctx);
        let any_frame_consumer = animating
            || spectrum_spin
            || shell_anim
            || shell_ambient
            || self.spectrum_window.has_pending_idle_work();
        if root_occluded_alone && any_frame_consumer {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        self.update_end = Some(Instant::now());
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.timer_res.release();
        save_last_playlist(&moosik_dir(), &self.playlist);
        save_pickup(&moosik_dir(), &self.pickup_now());
        self.spectrum_window.art_settings.save();
        // Final flush of volume / loop mode (a change inside the throttle window
        // may not have been written yet).
        save_player_prefs(&moosik_dir(), &PlayerPrefs {
            volume: self.volume, loop_mode: self.loop_mode,
        });
        // A lyric size dragged up to the moment of closing, and a Labs
        // slider let go inside the last half second's throttle.
        if let Some(s) = lyrics_text_size_to_save(self.lyrics_window.text_size(), self.appearance.lyrics_text_size, true) {
            self.appearance.lyrics_text_size = s;
            self.appearance_dirty = true;
        }
        // Either side's unsaved change: the Labs one, or a Modern visuals
        // slider still held when the window closed.
        if self.appearance_dirty || self.shell.appearance_dirty {
            save_appearance(&moosik_dir(), &self.appearance);
        }
        // Last: everything above finished, so this run closed normally.
        crash_report::clean_exit();
    }
}

// ---------------------------------------------------------------------------
// Tests — DSD metadata integration (the parsers themselves are tested in dsd/)
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "main_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "r3_bench_tests.rs"]
mod r3_bench_tests;

#[cfg(test)]
#[path = "r4_bench_tests.rs"]
mod r4_bench_tests;

#[cfg(test)]
#[path = "r5_videomem_tests.rs"]
mod r5_videomem_tests;
#[cfg(test)]
#[path = "r5_idle_tests.rs"]
mod r5_idle_tests;

#[cfg(test)]
#[path = "r6_bench_tests.rs"]
mod r6_bench_tests;
#[cfg(test)]
#[path = "r7_theme_shots.rs"]
mod r7_theme_shots;
#[cfg(test)]
#[path = "r8_integration_shots.rs"]
mod r8_integration_shots;

/// 1.6.3: the linear shuffle (Codex) gives exactly the order the old one did.
#[cfg(test)]
mod shuffle_parity {
    use super::*;

    /// The shuffle as it was before 1.6.3, O(n × artists), kept as the oracle.
    fn old_spread_shuffle(artists: &[String], first: Option<usize>, mut seed: u64) -> Vec<usize> {
        let mut rest: Vec<usize> = (0..artists.len()).filter(|&i| Some(i) != first).collect();
        for i in (1..rest.len()).rev() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            rest.swap(i, (seed % (i as u64 + 1)) as usize);
        }
        let mut count: HashMap<&str, usize> = HashMap::new();
        for &i in &rest {
            *count.entry(artists[i].as_str()).or_default() += 1;
        }
        let mut out: Vec<usize> = first.into_iter().collect();
        while !rest.is_empty() {
            let n = rest.len();
            let last = out.last().map(|&i| artists[i].as_str());
            let must = count.iter().find(|&(a, &c)| c * 2 > n && Some(*a) != last).map(|(a, _)| *a);
            let k = rest.iter().position(|&i| match must {
                Some(m) => artists[i] == m,
                None => Some(artists[i].as_str()) != last,
            }).unwrap_or(0);
            let i = rest.remove(k);
            if let Some(c) = count.get_mut(artists[i].as_str()) {
                *c -= 1;
            }
            out.push(i);
        }
        out
    }

    #[test]
    fn the_linear_shuffle_matches_the_old_one_order_for_order() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let mut cases = 0;
        for len in 0..40usize {
            for _ in 0..60 {
                // Few artists, many, and one heavy: majorities come and go.
                let kinds = 1 + (next() % 6) as usize;
                let heavy = next() % 3 == 0;
                let artists: Vec<String> = (0..len)
                    .map(|_| if heavy && next() % 3 != 0 { "Ä".to_string() } else { format!("a{}", next() as usize % kinds) })
                    .collect();
                let first = if len > 0 && next() % 2 == 0 { Some(next() as usize % len) } else { None };
                let seed = next() | 1;
                assert_eq!(spread_shuffle(&artists, first, seed), old_spread_shuffle(&artists, first, seed),
                    "artists {artists:?} first {first:?} seed {seed}");
                cases += 1;
            }
        }
        assert_eq!(cases, 2400);
    }

    #[test]
    fn rows_leave_in_one_pass_as_one_at_a_time_would() {
        for rows in [vec![], vec![0], vec![3, 4, 5], vec![0, 2, 9], vec![1, 3, 5, 7, 8, 9]] {
            let mut a: Vec<usize> = (0..10).collect();
            let mut b = a.clone();
            retain_sorted_playlist_rows(&mut a, &rows);
            for &r in rows.iter().rev() {
                b.remove(r);
            }
            assert_eq!(a, b, "{rows:?}");
        }
    }
}
