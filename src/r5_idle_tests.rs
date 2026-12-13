//! Round 5 (`idle`): background cost while music plays.
//!
//! Run by exact name only:
//! `cargo test --release --bin moosik r5_idle_tests::r5_idle_matrix -- --exact --ignored --nocapture`
//!
//! Headless (`DiscardRenderer`, no OS window), silent (`BpStream::open_silent_paced`,
//! volume 0), isolated test profile. Unlike the r3 harness, the frame loop here
//! waits the way eframe's event loop does: on the requested repaint delay *and*
//! on repaint requests posted from other threads (through egui's repaint
//! callback), so a worker that pokes the UI shows up as frames and is counted
//! per thread.

use super::r3_bench_tests::{attach_silent_bp_track, seed_spectrum_cache, win_metrics, SCRATCH_SONGS};
use super::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[derive(Default)]
struct Wake {
    deadline: Option<Instant>,
    /// Repaint requests from threads other than the UI thread, by thread name.
    foreign: HashMap<String, u64>,
}

#[derive(Clone, Copy, PartialEq)]
enum Vis {
    Visible,
    Occluded,
    Minimized,
    Tray,
}

struct Row {
    label: String,
    fps: f64,
    cpu_ms_s: f64,
    ui_cpu_ms_s: f64,
    mcyc_s: f64,
    ui_mcyc_s: f64,
    wake_s: f64,
    allocs_per_frame: f64,
    allocs_s: f64,
    timer_1ms: bool,
    threads: Vec<(String, f64, f64)>,
    foreign: Vec<(String, f64)>,
}


/// A bare eframe-like driver: `Context::run` + `App::update` + tessellation,
/// with no AccessKit (egui_kittest always enables it, and it made up ~40 % of
/// the per-frame allocations, which the real app only pays when a UI
/// Automation client is attached). GPU painting is not included.
pub(crate) struct Rig {
    pub ctx: egui::Context,
    app: MoosikApp,
    frame: eframe::Frame,
    input: egui::RawInput,
    delay: Duration,
}

impl Rig {
    pub fn new(size: egui::Vec2, build: impl FnOnce(&mut eframe::CreationContext<'_>) -> MoosikApp) -> Self {
        let ctx = egui::Context::default();
        let mut cc = eframe::CreationContext::_new_kittest(ctx.clone());
        let app = build(&mut cc);
        let mut input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
            predicted_dt: 1.0 / 60.0,
            focused: false,
            ..Default::default()
        };
        let vp = input.viewports.entry(egui::ViewportId::ROOT).or_default();
        vp.native_pixels_per_point = Some(1.0);
        vp.focused = Some(false);
        vp.inner_rect = input.screen_rect;
        vp.outer_rect = input.screen_rect;
        Self { ctx, app, frame: eframe::Frame::_new_kittest(), input, delay: Duration::ZERO }
    }
    pub fn state(&self) -> &MoosikApp {
        &self.app
    }
    pub fn state_mut(&mut self) -> &mut MoosikApp {
        &mut self.app
    }
    pub fn input_mut(&mut self) -> &mut egui::RawInput {
        &mut self.input
    }
    pub fn step(&mut self) {
        let input = self.input.take();
        eframe::moosik_counters::set_root_skip_paint(false);
        let (app, frame) = (&mut self.app, &mut self.frame);
        let out = self.ctx.run(input, |ctx| eframe::App::update(app, ctx, frame));
        if eframe::moosik_counters::take_root_skip_paint() {
            drop(out.shapes);
        } else {
            let prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
            std::hint::black_box(&prims);
            self.ctx.recycle_primitives(prims);
        }
        self.delay = out.viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |v| v.repaint_delay);
    }
    /// The root viewport's requested repaint delay after the last step.
    pub fn repaint_delay(&self) -> Duration {
        self.delay
    }
}

#[cfg(windows)]
fn setup() -> (Rig, PathBuf) {

    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac = songs_dir.join("flac_48k_a.flac");
    assert!(flac.is_file(), "missing {}", flac.display());

    let tmp = std::env::temp_dir().join(format!("moosik_r5_idle_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let m = moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&flac]).unwrap()).unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"RepeatOne"}"#).unwrap();
    let mut app_cfg = load_appearance(&m);
    app_cfg.visual.modern = true;
    app_cfg.visual.mode = shell::UiMode::Analyze;
    app_cfg.visual.match_refresh = false;
    app_cfg.visual.stereo_panel = false;
    app_cfg.visual.harmony_panel = false;
    app_cfg.video_listen = false;
    app_cfg.video_spectrum = false;
    app_cfg.lyrics_auto = false;
    save_appearance(&m, &app_cfg);

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &flac, 48_000, &aslt_cfg);

    let mut h = Rig::new(egui::vec2(1300.0, 860.0), |cc| MoosikApp::new(cc));
    {
        let st = h.state_mut();
        st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
        st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
        st.spectrum_window.analyzer.aslt_cfg = aslt_cfg;
        st.refresh_hz = 60.0;
        st.spectrum_window.max_fps = 60.0;
        st.appearance.lyrics_auto = false;
        st.root_ever_visible = true;
    }

    attach_silent_bp_track(h.state_mut(), 0);
    (h, tmp)
}

#[test]
#[ignore = "Round 5 idle: background cost matrix while playing/paused"]
#[cfg(windows)]
fn r5_idle_matrix() {
    let (mut h, tmp) = setup();
    let ui_tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let wake = Arc::new((Mutex::new(Wake::default()), Condvar::new()));
    {
        let wake = Arc::clone(&wake);
        h.ctx.set_request_repaint_callback(move |info| {
            if info.viewport_id != egui::ViewportId::ROOT {
                return;
            }
            let Some(at) = Instant::now().checked_add(info.delay) else { return };
            let (lock, cv) = &*wake;
            let mut w = lock.lock().unwrap();
            w.deadline = Some(w.deadline.map_or(at, |d| d.min(at)));
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            if tid != ui_tid {
                let name = std::thread::current().name().unwrap_or("?").to_string();
                *w.foreign.entry(name).or_default() += 1;
            }
            cv.notify_all();
        });
    }

    let sim_clock = Instant::now();
    let secs = std::env::var("MOOSIK_R5_SECS").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(8.0);

    // One frame, exactly as eframe would run it, then wait like its event loop.
    let frame = |h: &mut Rig, vis: Vis, until: Instant, allocs: &mut u64| {
        {
            let st = h.state_mut();
            st.occluded_override = Some(vis == Vis::Occluded);
            st.win32_flags_override = Some(match vis {
                Vis::Tray => (false, false),
                Vis::Minimized => (true, true),
                _ => (true, false),
            });
        }
        let vp = h.input_mut().viewports.entry(egui::ViewportId::ROOT).or_default();
        vp.minimized = Some(vis == Vis::Minimized);
        h.input_mut().time = Some(sim_clock.elapsed().as_secs_f64() + 10.0);
        wake.0.lock().unwrap().deadline = None;
        let a = alloc_probe::arm();
        h.step();
        *allocs += alloc_probe::disarm(a);
        let delay = h.repaint_delay();
        let (lock, cv) = &*wake;
        let mut w = lock.lock().unwrap();
        if let Some(at) = Instant::now().checked_add(delay) {
            w.deadline = Some(w.deadline.map_or(at, |d| d.min(at)));
        }
        loop {
            let now = Instant::now();
            let target = w.deadline.unwrap_or(until).min(until);
            if now >= target {
                break;
            }
            w = cv.wait_timeout(w, target - now).unwrap().0;
        }
    };

    let run = |h: &mut Rig, label: &str, vis: Vis| -> Row {
        h.state_mut().shell.clear_found_toast_for_test();
        h.state_mut().shell.set_last_input_for_test(Instant::now());
        let mut junk = 0;
        let settle = Instant::now() + Duration::from_millis(3000);
        while Instant::now() < settle {
            frame(h, vis, settle, &mut junk);
        }
        h.state_mut().shell.clear_found_toast_for_test();
        wake.0.lock().unwrap().foreign.clear();
        let (_, th0) = win_metrics::snapshot_threads();
        let cpu0 = win_metrics::proc_cpu_ms();
        let (pc0, uc0) = (cycles::process(), cycles::this_thread());
        let t0 = Instant::now();
        let end = t0 + Duration::from_secs_f64(secs);
        let mut frames = 0u64;
        let mut allocs = 0u64;
        while Instant::now() < end {
            frame(h, vis, end, &mut allocs);
            frames += 1;
        }
        let wall = t0.elapsed().as_secs_f64();
        let (pc1, uc1) = (cycles::process(), cycles::this_thread());
        let cpu = (win_metrics::proc_cpu_ms() - cpu0) / wall;
        let (_, th1) = win_metrics::snapshot_threads();
        let mut threads = Vec::new();
        let mut csw = 0u64;
        let mut ui_cpu = 0.0;
        for (tid, s1) in &th1 {
            let (c0, w0) = th0.get(tid).map_or((0.0, 0), |s| (s.cpu_ms, s.ctx_switches));
            let dw = s1.ctx_switches.saturating_sub(w0);
            let dc = (s1.cpu_ms - c0).max(0.0);
            csw += dw;
            if *tid == ui_tid {
                ui_cpu = dc / wall;
            }
            if dw > 0 || dc > 0.5 {
                let name = if *tid == ui_tid { "UI (test main)".to_string() } else { s1.name.clone() };
                threads.push((name, dw as f64 / wall, dc / wall));
            }
        }
        threads.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut foreign: Vec<(String, f64)> = wake
            .0
            .lock()
            .unwrap()
            .foreign
            .iter()
            .map(|(k, v)| (k.clone(), *v as f64 / wall))
            .collect();
        foreign.sort_by(|a, b| b.1.total_cmp(&a.1));
        let row = Row {
            label: label.into(),
            fps: frames as f64 / wall,
            cpu_ms_s: cpu,
            ui_cpu_ms_s: ui_cpu,
            mcyc_s: (pc1 - pc0) as f64 / wall / 1e6,
            ui_mcyc_s: (uc1 - uc0) as f64 / wall / 1e6,
            wake_s: csw as f64 / wall,
            allocs_per_frame: allocs as f64 / frames.max(1) as f64,
            allocs_s: allocs as f64 / wall,
            timer_1ms: h.state().timer_res.is_active(),
            threads,
            foreign,
        };
        println!(
            "R5_IDLE [{:<22}] frames/s={:6.1} Mcyc/s={:7.1} uiMcyc/s={:7.1} cpu={:6.2}ms/s ui={:6.2}ms/s wake={:7.1}/s allocs/frame={:7.1} allocs/s={:8.1} timer1ms={}",
            row.label, row.fps, row.mcyc_s, row.ui_mcyc_s, row.cpu_ms_s, row.ui_cpu_ms_s, row.wake_s, row.allocs_per_frame, row.allocs_s, row.timer_1ms as u8
        );
        for (n, w, c) in &row.threads {
            println!("    thr {n:<32} wake={w:7.1}/s cpu={c:6.2}ms/s");
        }
        for (n, r) in &row.foreign {
            println!("    repaint-from {n:<24} {r:6.2}/s");
        }
        row
    };

    let mut rows = Vec::new();
    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    rows.push(run(&mut h, "play_spectrum", Vis::Visible));
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    rows.push(run(&mut h, "play_listen_nospec", Vis::Visible));
    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    rows.push(run(&mut h, "play_occluded", Vis::Occluded));
    rows.push(run(&mut h, "play_minimized", Vis::Minimized));
    rows.push(run(&mut h, "play_tray", Vis::Tray));
    h.state_mut().toggle_play_pause();
    assert_eq!(h.state().play_state, PlayState::Paused);
    rows.push(run(&mut h, "paused_spectrum", Vis::Visible));
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    rows.push(run(&mut h, "paused_listen", Vis::Visible));
    // Paused Library: queue rows and album wall (must settle to zero continuous repaints).
    for _ in 0..19 {
        let t = h.state().playlist[0].clone();
        h.state_mut().playlist.push(t);
    }
    h.state_mut().appearance.visual.mode = shell::UiMode::Library;
    h.state_mut().appearance.visual.song_rows = true;
    rows.push(run(&mut h, "paused_library_rows", Vis::Visible));
    let wall_songs: Vec<_> = (0..120u32)
        .map(|i| crate::library::Song {
            path: if i == 0 { h.state().playlist[0].path.clone() } else { PathBuf::from(format!("Z:/none/{i}.flac")) },
            size: 1,
            mtime: 1,
            title: format!("Song {i}"),
            artist: format!("Artist {}", i / 12),
            album: format!("Album {}", i / 10),
            album_artist: None,
            year: Some(2000),
            genre: None,
            disc: None,
            track: Some(i % 10 + 1),
            seconds: Some(200.0),
            added: 0,
        })
        .collect();
    h.state_mut().use_library(crate::library::Library { folders: vec![tmp.clone()], songs: wall_songs, ..Default::default() });
    h.state_mut().set_library_view_albums_for_test();
    rows.push(run(&mut h, "paused_library_wall", Vis::Visible));
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    rows.push(run(&mut h, "paused_minimized", Vis::Minimized));
    rows.push(run(&mut h, "paused_tray", Vis::Tray));

    println!("\n| state | frames/s | process Mcycles/s | UI Mcycles/s | CPU ms/s | UI ms/s | wakeups/s | allocs/frame | allocs/s | 1 ms timer |");
    println!("|---|---|---|---|---|---|---|---|---|---|");
    for r in &rows {
        println!(
            "| {} | {:.1} | {:.1} | {:.1} | {:.2} | {:.2} | {:.0} | {:.0} | {:.0} | {} |",
            r.label, r.fps, r.mcyc_s, r.ui_mcyc_s, r.cpu_ms_s, r.ui_cpu_ms_s, r.wake_s, r.allocs_per_frame, r.allocs_s,
            if r.timer_1ms { "held" } else { "off" }
        );
    }
    h.state_mut().stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[cfg(windows)]
mod cycles {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetCurrentThread() -> isize;
        fn QueryProcessCycleTime(p: isize, c: *mut u64) -> i32;
        fn QueryThreadCycleTime(t: isize, c: *mut u64) -> i32;
    }
    /// CPU cycles charged to the whole process (exact, not tick-sampled).
    pub fn process() -> u64 {
        let mut c = 0;
        unsafe { QueryProcessCycleTime(GetCurrentProcess(), &mut c) };
        c
    }
    /// CPU cycles charged to the calling thread.
    pub fn this_thread() -> u64 {
        let mut c = 0;
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
        c
    }
}

/// Where the UI thread's per-frame allocations come from: samples a backtrace
/// every 16th allocation over a few seconds of frames and ranks call sites.
#[test]
#[ignore = "Round 5 idle: allocation call sites per frame"]
#[cfg(windows)]
fn r5_idle_alloc_sites() {
    let (mut h, tmp) = setup();
    let mode = match std::env::var("MOOSIK_R5_MODE").as_deref() {
        Ok("listen") => shell::UiMode::Listen,
        _ => shell::UiMode::Analyze,
    };
    let paused = std::env::var("MOOSIK_R5_PAUSED").is_ok();
    h.state_mut().appearance.visual.mode = mode;
    h.state_mut().occluded_override = Some(false);
    h.state_mut().win32_flags_override = Some((true, false));
    if paused {
        h.state_mut().toggle_play_pause();
    }
    let clock = Instant::now();
    let step = |h: &mut Rig| {
        h.input_mut().time = Some(clock.elapsed().as_secs_f64() + 10.0);
        h.step();
        std::thread::sleep(Duration::from_millis(16));
    };
    for _ in 0..120 {
        step(&mut h);
    }
    alloc_probe::sample_every(16);
    alloc_probe::sample_big(64 * 1024);
    let _ = alloc_probe::take_bytes();
    let mut total = 0u64;
    let frames = 120u64;
    for _ in 0..frames {
        let a = alloc_probe::arm();
        h.input_mut().time = Some(clock.elapsed().as_secs_f64() + 10.0);
        h.step();
        total += alloc_probe::disarm(a);
        std::thread::sleep(Duration::from_millis(16));
    }
    alloc_probe::sample_every(0);
    alloc_probe::sample_big(0);
    let bytes = alloc_probe::take_bytes();
    let samples = alloc_probe::take_samples();
    let big = alloc_probe::take_big();
    println!(
        "R5_ALLOC mode={mode:?} paused={paused} allocs/frame={:.1} KB/frame={:.1} samples={} big(>=64KB)/frame={:.2}",
        total as f64 / frames as f64,
        bytes as f64 / 1024.0 / frames as f64,
        samples.len(),
        big.len() as f64 / frames as f64
    );
    {
        let mut by: HashMap<String, (u64, u64)> = HashMap::new();
        for (size, bt) in &big {
            let text = format!("{bt}");
            let chain: Vec<String> = text
                .lines()
                .filter_map(|l| l.trim_start().split_once(": ").filter(|(n, _)| n.parse::<u32>().is_ok()).map(|(_, r)| r.trim().to_string()))
                .filter(|f| f.contains("moosik::") || f.contains("egui") || f.contains("epaint"))
                .filter(|f| !f.contains("alloc_probe") && !f.contains("r5_idle_tests"))
                .take(6)
                .collect();
            let e = by.entry(chain.join(" < ")).or_default();
            e.0 += 1;
            e.1 += *size as u64;
        }
        let mut v: Vec<_> = by.into_iter().collect();
        v.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
        println!("--- allocations >= 64 KB (per frame: count, KB)");
        for (k, (n, b)) in v.into_iter().take(15) {
            println!("{:6.2} {:9.1}  {k}", n as f64 / frames as f64, b as f64 / 1024.0 / frames as f64);
        }
    }
    let skip = |f: &str| {
        f.contains("alloc_probe") || f.starts_with("alloc::") || f.starts_with("core::") || f.starts_with("std::")
            || f.starts_with("hashbrown::") || f.contains("__rust") || f.contains("backtrace") || f.starts_with("<alloc::")
            || f.starts_with("<core::") || f.starts_with("<std::") || f.starts_with("<hashbrown::") || f.starts_with("smallvec::")
            || f.starts_with("<smallvec::")
    };
    let mut by_caller: HashMap<String, u64> = HashMap::new();
    let mut by_chain: HashMap<String, u64> = HashMap::new();
    for bt in &samples {
        let text = format!("{bt}");
        // (symbol, "file:line") per frame.
        let mut frames: Vec<(String, String)> = Vec::new();
        for l in text.lines() {
            let t = l.trim_start();
            if let Some(at) = t.strip_prefix("at ") {
                if let Some(last) = frames.last_mut() {
                    let at = at.rsplit(['\\', '/']).next().unwrap_or(at);
                    last.1 = at.to_string();
                }
                continue;
            }
            if let Some((n, rest)) = t.split_once(": ")
                && n.parse::<u32>().is_ok()
            {
                frames.push((rest.trim().to_string(), String::new()));
            }
        }
        let caller = frames.iter().find(|f| !skip(&f.0)).map(|f| f.0.clone()).unwrap_or_else(|| "?".into());
        *by_caller.entry(caller).or_default() += 1;
        let chain: Vec<String> = frames
            .iter()
            .filter(|f| !skip(&f.0) && !f.0.contains("r5_idle_tests") && !f.0.contains("alloc_probe"))
            .take(7)
            .map(|f| {
                let name = f.0.rsplit("::").take(2).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("::");
                if f.1.is_empty() { name } else { format!("{name}@{}", f.1) }
            })
            .collect();
        *by_chain.entry(chain.join(" < ")).or_default() += 1;
    }
    let per_frame = |n: u64| n as f64 * 16.0 / frames as f64;
    for (title, map, n) in [("first non-std frame", &by_caller, 30), ("call chains", &by_chain, 60)] {
        let mut v: Vec<_> = map.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        println!("--- {title} (est. allocs/frame)");
        for (k, c) in v.into_iter().take(n) {
            println!("{:8.1}  {k}", per_frame(*c));
        }
    }
    h.state_mut().stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

/// A tiny sampling profiler for one thread of this process (x64 Windows):
/// suspend it, read its context, unwind with the OS unwinder, resume. Nothing
/// allocates while the target is suspended (it may hold the heap lock).
/// Symbols (with inline frames) are resolved afterwards through dbghelp.
#[cfg(all(windows, target_arch = "x86_64"))]
mod cpu_prof {
    use std::collections::HashMap;
    use std::ffi::c_void;

    #[repr(C, align(16))]
    struct Ctx([u8; 1232]);
    const CONTEXT_FULL: u32 = 0x0010_000B;
    const OFF_FLAGS: usize = 0x30;
    const OFF_RSP: usize = 0x98;
    const OFF_RIP: usize = 0xF8;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> isize;
        fn SuspendThread(h: isize) -> u32;
        fn ResumeThread(h: isize) -> u32;
        fn GetThreadContext(h: isize, ctx: *mut Ctx) -> i32;
        fn CloseHandle(h: isize) -> i32;
        fn GetCurrentProcess() -> isize;
        fn RtlLookupFunctionEntry(pc: u64, base: *mut u64, hist: *mut c_void) -> *mut c_void;
        fn RtlVirtualUnwind(
            ty: u32, base: u64, pc: u64, f: *mut c_void, ctx: *mut Ctx, data: *mut *mut c_void,
            frame: *mut u64, ptrs: *mut c_void,
        ) -> *mut c_void;
    }
    #[link(name = "dbghelp")]
    unsafe extern "system" {
        fn SymInitializeW(p: isize, path: *const u16, invade: i32) -> i32;
        fn SymSetOptions(o: u32) -> u32;
        fn SymFromAddrW(p: isize, a: u64, d: *mut u64, s: *mut u8) -> i32;
        fn SymGetLineFromAddrW64(p: isize, a: u64, d: *mut u32, l: *mut u8) -> i32;
        fn SymAddrIncludeInlineTrace(p: isize, a: u64) -> u32;
        fn SymQueryInlineTrace(p: isize, start: u64, sctx: u32, ret: u64, cur: u64, ctx: *mut u32, idx: *mut u32) -> i32;
        fn SymFromInlineContextW(p: isize, a: u64, ctx: u32, d: *mut u64, s: *mut u8) -> i32;
        fn SymGetLineFromInlineContextW(p: isize, a: u64, ctx: u32, base: u64, d: *mut u32, l: *mut u8) -> i32;
    }

    pub const DEPTH: usize = 48;

    pub struct Sampler {
        pub stacks: Vec<([u64; DEPTH], u8)>,
    }

    impl Sampler {
        /// Sample `tid` every `every` until `stop` is set.
        pub fn run(tid: u32, every: std::time::Duration, stop: &std::sync::atomic::AtomicBool) -> Sampler {
            let mut stacks = Vec::with_capacity(200_000);
            let h = unsafe { OpenThread(0x0002 | 0x0008 | 0x0040, 0, tid) }; // suspend|get_context|query
            assert!(h != 0, "OpenThread");
            let mut ctx = Ctx([0; 1232]);
            while !stop.load(std::sync::atomic::Ordering::Relaxed) && stacks.len() < stacks.capacity() {
                std::thread::sleep(every);
                let mut pcs = [0u64; DEPTH];
                let mut n = 0usize;
                unsafe {
                    if SuspendThread(h) == u32::MAX {
                        break;
                    }
                    ctx.0[OFF_FLAGS..OFF_FLAGS + 4].copy_from_slice(&CONTEXT_FULL.to_ne_bytes());
                    if GetThreadContext(h, &mut ctx) != 0 {
                        loop {
                            let rip = u64::from_ne_bytes(ctx.0[OFF_RIP..OFF_RIP + 8].try_into().unwrap());
                            if rip == 0 || n == DEPTH {
                                break;
                            }
                            pcs[n] = rip;
                            n += 1;
                            let mut base = 0u64;
                            let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
                            if f.is_null() {
                                let rsp = u64::from_ne_bytes(ctx.0[OFF_RSP..OFF_RSP + 8].try_into().unwrap());
                                if rsp == 0 {
                                    break;
                                }
                                let ret = *(rsp as *const u64);
                                ctx.0[OFF_RIP..OFF_RIP + 8].copy_from_slice(&ret.to_ne_bytes());
                                ctx.0[OFF_RSP..OFF_RSP + 8].copy_from_slice(&(rsp + 8).to_ne_bytes());
                            } else {
                                let mut data = std::ptr::null_mut();
                                let mut frame = 0u64;
                                RtlVirtualUnwind(0, base, rip, f, &mut ctx, &mut data, &mut frame, std::ptr::null_mut());
                            }
                        }
                    }
                    ResumeThread(h);
                }
                if n > 0 {
                    stacks.push((pcs, n as u8));
                }
            }
            unsafe { CloseHandle(h) };
            Sampler { stacks }
        }

        /// Frames of one address, innermost (inlined) first: (function, file:line).
        fn resolve(cache: &mut HashMap<u64, Vec<(String, String)>>, a: u64) -> Vec<(String, String)> {
            if let Some(v) = cache.get(&a) {
                return v.clone();
            }
            let p = unsafe { GetCurrentProcess() };
            let mut out = Vec::new();
            let mut sym = vec![0u64; (88 + 1024) / 8];
            let mut line = [0u64; 5];
            let name_of = |sym: &mut Vec<u64>| -> String {
                let b = sym.as_ptr() as *const u8;
                unsafe {
                    let len = *(b.add(76) as *const u32) as usize;
                    let s = std::slice::from_raw_parts(b.add(84) as *const u16, len.min(511));
                    String::from_utf16_lossy(s)
                }
            };
            let prep = |sym: &mut Vec<u64>| unsafe {
                let b = sym.as_mut_ptr() as *mut u8;
                std::ptr::write_bytes(b, 0, 88);
                *(b as *mut u32) = 88;
                *(b.add(80) as *mut u32) = 511;
            };
            let line_of = |line: &mut [u64; 5]| -> String {
                let b = line.as_ptr() as *const u8;
                unsafe {
                    let no = *(b.add(16) as *const u32);
                    let f = *(b.add(24) as *const *const u16);
                    if f.is_null() {
                        return String::new();
                    }
                    let mut l = 0;
                    while *f.add(l) != 0 {
                        l += 1;
                    }
                    let path = String::from_utf16_lossy(std::slice::from_raw_parts(f, l));
                    let short: Vec<&str> = path.rsplit(['\\', '/']).take(2).collect();
                    format!("{}/{}:{no}", short.get(1).unwrap_or(&""), short[0])
                }
            };
            let prep_line = |line: &mut [u64; 5]| {
                *line = [0; 5];
                unsafe { *(line.as_mut_ptr() as *mut u32) = 40 };
            };
            unsafe {
                let n = SymAddrIncludeInlineTrace(p, a);
                let (mut ictx, mut idx) = (0u32, 0u32);
                if n > 0 && SymQueryInlineTrace(p, a, 0, a, a, &mut ictx, &mut idx) != 0 {
                    for i in 0..n {
                        let mut d = 0u64;
                        prep(&mut sym);
                        let name = if SymFromInlineContextW(p, a, ictx + i, &mut d, sym.as_mut_ptr() as *mut u8) != 0 {
                            name_of(&mut sym)
                        } else {
                            "?".into()
                        };
                        let mut ld = 0u32;
                        prep_line(&mut line);
                        let at = if SymGetLineFromInlineContextW(p, a, ictx + i, 0, &mut ld, line.as_mut_ptr() as *mut u8) != 0 {
                            line_of(&mut line)
                        } else {
                            String::new()
                        };
                        out.push((name, at));
                    }
                }
                let mut d = 0u64;
                prep(&mut sym);
                let name = if SymFromAddrW(p, a, &mut d, sym.as_mut_ptr() as *mut u8) != 0 { name_of(&mut sym) } else { format!("{a:#x}") };
                let mut ld = 0u32;
                prep_line(&mut line);
                let at = if SymGetLineFromAddrW64(p, a, &mut ld, line.as_mut_ptr() as *mut u8) != 0 { line_of(&mut line) } else { String::new() };
                out.push((name, at));
            }
            cache.insert(a, out.clone());
            out
        }

        /// Print the top functions: inclusive (any frame), innermost own-code
        /// frame with its line, and leaf.
        pub fn report(&self, top: usize) {
            let p = unsafe { GetCurrentProcess() };
            unsafe {
                SymSetOptions(0x2 | 0x4 | 0x10);
                let _ = SymInitializeW(p, std::ptr::null(), 1);
            }
            let mut cache = HashMap::new();
            let mut incl: HashMap<String, u64> = HashMap::new();
            let mut own: HashMap<String, u64> = HashMap::new();
            let mut leaf: HashMap<String, u64> = HashMap::new();
            let mut own_chain: HashMap<String, u64> = HashMap::new();
            let mut leaf_chain: HashMap<String, u64> = HashMap::new();
            let (mut idle, mut busy) = (0u64, 0u64);
            for (pcs, n) in &self.stacks {
                let mut frames = Vec::new();
                for (i, &a) in pcs[..*n as usize].iter().enumerate() {
                    // Return addresses point after the call.
                    frames.extend(Self::resolve(&mut cache, if i == 0 { a } else { a - 1 }));
                }
                // Asleep between frames: not CPU.
                if frames.first().is_some_and(|f| {
                    f.0.contains("DelayExecution") || f.0.contains("WaitFor") || f.0.contains("YieldExecution")
                        || f.0.contains("AlpcSendWaitReceive")
                }) || frames.iter().any(|f| f.0 == "DwmFlush")
                {
                    idle += 1;
                    continue;
                }
                busy += 1;
                if let Some(f) = frames.first() {
                    *leaf.entry(f.0.clone()).or_default() += 1;
                }
                let mut seen = std::collections::HashSet::new();
                for f in &frames {
                    if seen.insert(f.0.clone()) {
                        *incl.entry(f.0.clone()).or_default() += 1;
                    }
                }
                let is_own = |f: &(String, String)| f.0.starts_with("moosik::") && !f.0.contains("r5_idle_tests") && !f.0.contains("alloc_probe");
                if let Some(f) = frames.iter().find(|f| is_own(*f)) {
                    *own.entry(format!("{} @{}", f.0, f.1)).or_default() += 1;
                }
                let chain: Vec<String> = frames.iter().filter(|f| is_own(*f)).take(4).map(|f| format!("{}@{}", f.0.rsplit("::").next().unwrap_or(""), f.1)).collect();
                *own_chain.entry(chain.join(" < ")).or_default() += 1;
                if let Some(l) = frames.first() {
                    let heavy = ["Heap", "CreateFile", "Close", "VirtualMemory", "memmove", "memset", "memcpy"];
                    if heavy.iter().any(|h| l.0.contains(h)) {
                        let outer: Vec<String> = frames.iter().skip(1).filter(|f| !f.0.starts_with("Rtl") && !f.0.starts_with("Nt") && !f.0.starts_with("Zw")).take(5).map(|f| format!("{}@{}", f.0.rsplit("::").next().unwrap_or(""), f.1)).collect();
                        *leaf_chain.entry(format!("{} <= {}", l.0, outer.join(" < "))).or_default() += 1;
                    }
                }
            }
            let total = busy.max(1) as f64;
            println!("samples: {busy} busy, {idle} asleep");
            for (title, map) in [("inclusive", &incl), ("innermost own frame", &own), ("own chains", &own_chain), ("leaf", &leaf), ("heavy leaves by caller", &leaf_chain)] {
                let mut v: Vec<_> = map.iter().collect();
                v.sort_by(|a, b| b.1.cmp(a.1));
                println!("--- {title} (% of busy samples)");
                for (k, c) in v.into_iter().take(top) {
                    println!("{:6.2}%  {k}", *c as f64 * 100.0 / total);
                }
            }
        }
    }
}

/// Where the UI thread's CPU goes while playing: samples its stack every
/// millisecond for `MOOSIK_R5_SECS` (default 10) seconds of eframe-paced frames.
#[test]
#[ignore = "Round 5 idle: CPU profile of the UI thread"]
#[cfg(all(windows, target_arch = "x86_64"))]
fn r5_idle_cpu_profile() {
    let (mut h, tmp) = setup();
    let mode = match std::env::var("MOOSIK_R5_MODE").as_deref() {
        Ok("listen") => shell::UiMode::Listen,
        _ => shell::UiMode::Analyze,
    };
    h.state_mut().appearance.visual.mode = mode;
    h.state_mut().occluded_override = Some(false);
    h.state_mut().win32_flags_override = Some((true, false));
    let secs = std::env::var("MOOSIK_R5_SECS").ok().and_then(|s| s.parse::<f64>().ok()).unwrap_or(10.0);
    let clock = Instant::now();
    let frame = |h: &mut Rig| {
        h.input_mut().time = Some(clock.elapsed().as_secs_f64() + 10.0);
        h.step();
        let d = h.repaint_delay();
        if d > Duration::ZERO && d < Duration::from_secs(1) {
            std::thread::sleep(d);
        }
    };
    let settle = Instant::now() + Duration::from_secs(3);
    while Instant::now() < settle {
        frame(&mut h);
    }
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let s2 = Arc::clone(&stop);
    let sampler = std::thread::spawn(move || cpu_prof::Sampler::run(tid, Duration::from_millis(1), &s2));
    let (c0, t0) = (cycles::this_thread(), Instant::now());
    let mut frames = 0u64;
    while t0.elapsed().as_secs_f64() < secs {
        frame(&mut h);
        frames += 1;
    }
    let mcyc = (cycles::this_thread() - c0) as f64 / t0.elapsed().as_secs_f64() / 1e6;
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let s = sampler.join().unwrap();
    println!("R5_CPU mode={mode:?} frames/s={:.1} ui Mcyc/s={mcyc:.1}", frames as f64 / secs);
    s.report(45);
    h.state_mut().stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Round 8 Item 2: once initial transitions finish, paused Listen, Analyze,
/// Library queue rows, Library Songs, and Library Album Wall must all rest
/// (never request immediate continuous repaints).
#[test]
fn paused_all_modes_stop_repainting() {
    let mut h = Rig::new(egui::vec2(1300.0, 860.0), |cc| MoosikApp::new(cc));
    let tmp = std::env::temp_dir().join(format!("moosik_r8_idle_chk_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp);
    let songs: Vec<_> = (0..24u32)
        .map(|i| crate::library::Song {
            path: PathBuf::from(format!("Z:/none/r8_idle_{i}.flac")),
            size: 1,
            mtime: 1,
            title: format!("Song {i}"),
            artist: "Artist".into(),
            album: format!("Album {}", i / 12),
            album_artist: None,
            year: Some(2000),
            genre: None,
            disc: None,
            track: Some(i % 12 + 1),
            seconds: Some(200.0),
            added: 0,
        })
        .collect();
    {
        let st = h.state_mut();
        let v = &mut st.appearance.visual;
        v.modern = true;
        v.animations = true;
        v.duration_scale = 1.0;
        v.toys = false;
        st.appearance.lyrics_auto = false;
        st.root_ever_visible = true;
        st.occluded_override = Some(false);
        st.win32_flags_override = Some((true, false));
        st.shell.zoomies = None;
        st.shell.found_toast = None;
        st.use_library(crate::library::Library { folders: vec![tmp.clone()], songs: songs.clone(), ..Default::default() });
        st.playlist = songs.iter().take(6).map(|s| Track::from_library_song(s.path.clone(), s)).collect();
        st.current_index = Some(0);
        st.play_state = PlayState::Paused;
    }

    let mut sim_t = 10.0_f64;
    let mut check = |h: &mut Rig, label: &str| {
        let t0 = Instant::now();
        // Let real-clock tweens (accent fade 0.6s, wall intro 0.8s, tools_w ~32 frames) settle.
        for _ in 0..45 {
            sim_t += 1.0 / 60.0;
            h.input_mut().time = Some(sim_t);
            h.step();
            std::thread::sleep(Duration::from_millis(22));
        }
        sim_t += 0.05;
        h.input_mut().time = Some(sim_t);
        h.step();
        let delay = h.repaint_delay();
        let causes = h.ctx.repaint_causes();
        let st = h.state();
        assert!(
            delay >= Duration::from_millis(200),
            "paused {label} must not repaint continuously after settling ({:.2}s): delay={delay:?} shell.animating={} shell.ambient={} spectrum_pending={} causes={causes:?}",
            t0.elapsed().as_secs_f64(),
            st.shell.animating,
            st.shell.ambient,
            st.spectrum_window.has_pending_idle_work(),
        );
    };

    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    check(&mut h, "Listen");

    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    check(&mut h, "Analyze");

    h.state_mut().appearance.visual.mode = shell::UiMode::Library;
    check(&mut h, "Library Queue");

    h.state_mut().set_library_view_songs_for_test();
    check(&mut h, "Library Songs");

    h.state_mut().set_library_view_albums_for_test();
    check(&mut h, "Library Album Wall");

    h.state_mut().stop();
    let _ = std::fs::remove_dir_all(&tmp);
}
