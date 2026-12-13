//! The real app rendered offscreen (wgpu, no window), for checking screens
//! without showing anything. Run by hand:
//!   MOOSIK_SHOTS=<folder> cargo test --release screens -- --ignored
//! Uses the test profile, never the owner's.

use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use std::path::PathBuf;

fn shot(h: &mut Harness<'_, crate::MoosikApp>, dir: &std::path::Path, name: &str) {
    match h.render() {
        Ok(img) => img.save(dir.join(format!("{name}.png"))).expect("save"),
        Err(e) => panic!("render {name}: {e}"),
    }
}

#[test]
#[ignore]
fn screens() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .wgpu()
        .build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(20);
    shot(&mut h, &dir, "01-start");
    h.get_by_label("Library").click();
    h.run_steps(30);
    shot(&mut h, &dir, "02-library");
    h.get_by_label("YouTube").click();
    h.run_steps(30);
    shot(&mut h, &dir, "03-youtube");
    h.get_by_label("All controls").click();
    h.run_steps(40);
    shot(&mut h, &dir, "04-settings");
    // Tall enough to show the whole drawer.
    h.set_size(egui::vec2(1300.0, 1900.0));
    h.run_steps(20);
    shot(&mut h, &dir, "04b-settings-tall");
}

/// Library → YouTube with the components in place: a real search (network).
/// MOOSIK_YT_TOOLS = a folder holding yt-dlp.exe and deno.exe.
#[test]
#[ignore]
fn youtube_search_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let tools = PathBuf::from(std::env::var("MOOSIK_YT_TOOLS").expect("set MOOSIK_YT_TOOLS"));
    let into = crate::youtube::install::dir(&crate::moosik_dir());
    std::fs::create_dir_all(&into).unwrap();
    for f in ["yt-dlp.exe", "deno.exe"] {
        std::fs::copy(tools.join(f), into.join(f)).unwrap();
    }
    let mut h = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .wgpu()
        .build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    h.get_by_label("Library").click();
    h.run_steps(20);
    h.get_by_label("YouTube").click();
    h.run_steps(20);
    let field = h.get_by_role(egui::accesskit::Role::TextInput);
    field.focus();
    field.type_text("me at the zoo");
    h.run_steps(2);
    h.press_key(egui::Key::Enter);
    // The search, then the thumbnails, arrive on their own threads.
    let t = std::time::Instant::now();
    while t.elapsed().as_secs() < 30 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(200));
        if h.query_all_by_label("Play").count() > 0 && t.elapsed().as_secs() > 6 {
            break;
        }
    }
    h.run_steps(5);
    shot(&mut h, &dir, "05-youtube-results");
    // What sits at a point (for checking overlaps).
    if let Ok(at) = std::env::var("MOOSIK_PROBE") {
        let mut it = at.split(',').map(|v| v.parse::<f64>().unwrap());
        let (x, y) = (it.next().unwrap(), it.next().unwrap());
        for n in h.query_all(egui_kittest::kittest::By::new().predicate(move |n| {
            n.bounding_box().is_some_and(|b| b.x0 <= x && x <= b.x1 && b.y0 <= y && y <= b.y1)
        })) {
            eprintln!("PROBE {:?} {:?} {:?}", n.role(), n.label(), n.bounding_box());
        }
    }
    let _ = std::fs::remove_dir_all(&into);
}

/// Click a control by its label if it is there; say so if not.
fn try_click(h: &mut Harness<'_, crate::MoosikApp>, label: &str) {
    match h.query_by_label(label) {
        Some(n) => n.click(),
        None => eprintln!("SCREENS: no control labelled {label:?}"),
    }
}

/// Analyze: the panels, the controls drawer and the EQ.
#[test]
#[ignore]
fn analyze_screens() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .wgpu()
        .build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    try_click(&mut h, "Analyze");
    h.run_steps(30);
    try_click(&mut h, "Harmony");
    h.run_steps(5);
    try_click(&mut h, "Stereo");
    h.run_steps(30);
    shot(&mut h, &dir, "06-analyze-panels");
    // The EQ switch's label carries a box glyph before "EQ".
    let eq = h.query_all(egui_kittest::kittest::By::new().label_contains("EQ")).map(|n| (n.label().unwrap_or_default(), n.role())).collect::<Vec<_>>();
    eprintln!("SCREENS: EQ candidates {eq:?}");
    if let Some(n) = h.query_all(egui_kittest::kittest::By::new().label_contains("EQ")).find(|n| n.label().is_some_and(|l| l.trim_start_matches(|c: char| !c.is_ascii_alphabetic()) == "EQ")) {
        n.click();
    }
    h.run_steps(30);
    shot(&mut h, &dir, "08-eq");
}

/// Info → Measured, Compare: the sections alone, with a measurement and a
/// comparison already done (a real fixture file when MOOSIK_FLAC is set).
#[test]
#[ignore]
fn info_measure_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let flac = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let (c, p) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicU32::new(0));
    let mut report = crate::measure::measure(&flac, &c, &p).unwrap();
    // Some findings to show.
    report.declared_bits = Some(24);
    report.used_bits = Some(16);
    report.overs = 3;
    report.over_at = vec![12.0, 40.5, 71.0];
    let cmp = crate::measure::compare(&flac, &flac, &c, &p).unwrap();
    let track = crate::Track::load(flac.clone());
    let mut st = crate::measure::State::default();
    st.done = Some((flac.clone(), Ok(report)));
    st.compared = Some((flac.clone(), Ok(cmp)));
    for (dark, name) in [(true, "09-info-measure-dark"), (false, "10-info-measure-light")] {
        let mut h = Harness::builder().with_size(egui::vec2(460.0, 760.0)).wgpu().build_ui(|ui| {
            crate::apply_theme(ui.ctx(), dark);
            egui::ScrollArea::vertical().show(ui, |ui| {
                crate::measure_section(ui, true, &mut st, &track, Some(16_000.0));
            });
        });
        h.run_steps(3);
        shot_ui(&mut h, &dir, name);
    }
}

fn shot_ui(h: &mut Harness<'_>, dir: &std::path::Path, name: &str) {
    match h.render() {
        Ok(img) => img.save(dir.join(format!("{name}.png"))).expect("save"),
        Err(e) => panic!("render {name}: {e}"),
    }
}

/// Library → Albums, an album, Songs: over MOOSIK_MUSIC (a folder of audio).
#[test]
#[ignore]
fn library_screens() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let music = PathBuf::from(std::env::var("MOOSIK_MUSIC").expect("set MOOSIK_MUSIC"));
    let lib = crate::library::Library { tags: crate::library::TAGS, folders: vec![music], songs: Vec::new() };
    crate::library::save(&crate::moosik_dir(), &lib).unwrap();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .wgpu()
        .build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    try_click(&mut h, "Library");
    // The scan, then the covers, arrive on their own threads.
    for _ in 0..40 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    try_click(&mut h, "Albums");
    for _ in 0..30 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    shot(&mut h, &dir, "11-library-albums");
    if let Some(n) = h.query_all(egui_kittest::kittest::By::new().role(egui::accesskit::Role::Button)).find(|n| n.label().is_some_and(|l| l == "Paper Harbors")) {
        n.click();
    } else {
        eprintln!("SCREENS: no album button found");
    }
    h.run_steps(20);
    shot(&mut h, &dir, "12-library-album");
    try_click(&mut h, "Songs");
    h.run_steps(20);
    shot(&mut h, &dir, "13-library-songs");
    try_click(&mut h, "Never played");
    h.run_steps(20);
    shot(&mut h, &dir, "14-library-never-played");
    let _ = std::fs::remove_file(crate::library::file(&crate::moosik_dir()));
}

/// 1.6.3: what a frame costs in each mode (CPU for the app's own update and
/// egui's layout/tessellation; no GPU). Prints mean and 95th percentile.
#[test]
#[ignore]
fn frame_budget() {
    let t0 = std::time::Instant::now();
    let mut h = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .build_eframe(|cc| crate::MoosikApp::new(cc));
    eprintln!("BUDGET start-up (app built) {:?}", t0.elapsed());
    h.step();
    eprintln!("BUDGET first frame done     {:?}", t0.elapsed());
    h.run_steps(30);
    // This thread's CPU cycles, in millions (the frame limiter's sleep costs none).
    fn mcycles() -> f64 {
        use windows_sys::Win32::System::Threading::GetCurrentThread;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
        }
        let mut c = 0u64;
        // SAFETY: the current thread's pseudo-handle and one out-parameter.
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
        c as f64 / 1e6
    }
    let measure = |h: &mut Harness<'_, crate::MoosikApp>, name: &str| {
        h.run_steps(20);
        let mut t: Vec<f64> = (0..120)
            .map(|_| {
                let s = mcycles();
                h.step();
                mcycles() - s
            })
            .collect();
        t.sort_by(|a, b| a.total_cmp(b));
        let mean = t.iter().sum::<f64>() / t.len() as f64;
        eprintln!("BUDGET {name:<22} mean {mean:6.2} Mcycles   p95 {:6.2}   max {:6.2}", t[t.len() * 95 / 100], t[t.len() - 1]);
    };
    measure(&mut h, "listen");
    try_click(&mut h, "Library");
    measure(&mut h, "library");
    try_click(&mut h, "Albums");
    measure(&mut h, "library-albums");
    try_click(&mut h, "Analyze");
    measure(&mut h, "analyze");
    try_click(&mut h, "Harmony");
    try_click(&mut h, "Stereo");
    measure(&mut h, "analyze-panels");
    try_click(&mut h, "All controls");
    measure(&mut h, "analyze-settings");
    let mem = {
        use windows_sys::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
        c.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        // SAFETY: the current process's pseudo-handle and a sized out-struct.
        unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        (c.WorkingSetSize / (1 << 20), c.PeakWorkingSetSize / (1 << 20))
    };
    eprintln!("BUDGET memory: working set {} MB, peak {} MB", mem.0, mem.1);
}

/// 1.6.3: what reading one track's tags and properties costs (MOOSIK_FLAC).
#[test]
#[ignore]
fn track_load_cost() {
    let f = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let _ = crate::Track::load(f.clone());
    let t = std::time::Instant::now();
    for _ in 0..100 {
        let _ = crate::Track::load(f.clone());
    }
    eprintln!("BUDGET Track::load {:?} each", t.elapsed() / 100);
}

/// 1.6.3: the whole process's CPU while a track plays (silently: volume 0),
/// per mode, over a few seconds each. MOOSIK_FLAC = the track.
#[test]
#[ignore]
fn playing_budget() {
    let f = std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC");
    let dir = crate::moosik_dir();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("last_playlist.json"), serde_json::to_string(&[f]).unwrap()).unwrap();
    std::fs::write(dir.join("player.json"), r#"{"volume":0.0,"loop_mode":"RepeatOne"}"#).unwrap();
    fn process_ms() -> f64 {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
        let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut a, mut b, mut k, mut u) = (z, z, z, z);
        // SAFETY: the current process's pseudo-handle and four out-parameters.
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut k, &mut u) };
        let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 / 10_000.0;
        ft(k) + ft(u)
    }
    let mut h = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    try_click(&mut h, "Play");
    let run = |h: &mut Harness<'_, crate::MoosikApp>, name: &str| {
        // Settle, then four seconds of frames at about 60 a second.
        for _ in 0..30 {
            h.step();
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        let (c0, t0) = (process_ms(), std::time::Instant::now());
        let mut frames = 0;
        while t0.elapsed().as_secs_f64() < 4.0 {
            h.step();
            frames += 1;
            std::thread::sleep(std::time::Duration::from_millis(16));
        }
        let wall = t0.elapsed().as_secs_f64() * 1000.0;
        let cpu = process_ms() - c0;
        eprintln!("PLAYING {name:<18} {:5.1} % of one core ({frames} frames)", 100.0 * cpu / wall);
    };
    run(&mut h, "listen (track start)");
    try_click(&mut h, "Library");
    run(&mut h, "library");
    try_click(&mut h, "Analyze");
    run(&mut h, "analyze");
    try_click(&mut h, "Harmony");
    try_click(&mut h, "Stereo");
    run(&mut h, "analyze+panels");
    try_click(&mut h, "Listen");
    run(&mut h, "listen (again)");
    try_click(&mut h, "Stop");
    h.run_steps(5);
    let _ = std::fs::remove_file(dir.join("last_playlist.json"));
    let _ = std::fs::remove_file(dir.join("player.json"));
}

/// A playlist dropped on the window fills the queue with the songs it names.
#[test]
#[ignore]
fn a_dropped_playlist_joins_the_queue() {
    let dir = std::env::temp_dir().join(format!("moosik-drop-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let song = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let list = dir.join("mix.m3u8");
    std::fs::write(&list, crate::m3u::write(&[(song.clone(), None, "x".into()), (dir.join("gone.flac"), None, "y".into())])).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1000.0, 700.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(3);
    let before = h.state().playlist.len();
    h.input_mut().dropped_files.push(egui::DroppedFile { path: Some(list), ..Default::default() });
    h.run_steps(3);
    assert_eq!(h.state().playlist.len(), before + 1);
    assert_eq!(h.state().playlist.last().unwrap().path, song);
    let _ = std::fs::remove_dir_all(&dir);
}

/// 1.6.3: the Scrobbling settings.
#[test]
#[ignore]
fn scrobbling_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    // Tall enough for the whole settings drawer without scrolling.
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 6000.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    try_click(&mut h, "All controls");
    h.run_steps(40);
    shot(&mut h, &dir, "21-scrobbling");
}

/// 1.6.3 toys: the catching box under dragged files, and the paper plane.
#[test]
#[ignore]
fn together_toys_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    h.input_mut().hovered_files.push(egui::HoveredFile { path: Some("a.flac".into()), ..Default::default() });
    h.run_steps(5);
    shot(&mut h, &dir, "22-catching-box");
    h.input_mut().hovered_files.clear();
    h.state_mut().scrobble.sent = 1;
    h.run_steps(2);
    std::thread::sleep(std::time::Duration::from_millis(900));
    h.run_steps(2);
    shot(&mut h, &dir, "23-paper-plane");
}

/// 1.6.3: the mini player, and back.
#[test]
#[ignore]
fn mini_player_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(10);
    try_click(&mut h, "Mini player");
    h.run_steps(2);
    assert!(h.state().shell.is_mini());
    h.set_size(egui::vec2(380.0, 128.0));
    h.run_steps(10);
    shot(&mut h, &dir, "24-mini");
    try_click(&mut h, "Full player");
    h.set_size(egui::vec2(1300.0, 860.0));
    h.run_steps(10);
    shot(&mut h, &dir, "25-back-from-mini");
}

/// 1.6.3: Shuffle in the player bar, and its die.
#[test]
#[ignore]
fn shuffle_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let f = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    for _ in 0..3 {
        h.input_mut().dropped_files.push(egui::DroppedFile { path: Some(f.clone()), ..Default::default() });
        h.run_steps(1);
    }
    h.run_steps(3);
    try_click(&mut h, "Shuffle");
    h.run_steps(2);
    std::thread::sleep(std::time::Duration::from_millis(1000));
    h.run_steps(2);
    shot(&mut h, &dir, "26-shuffle-dice");
}

/// 1.6.3: Library → Your year, mid-unwrap and open (a made-up log in the test profile).
#[test]
#[ignore]
fn wrapped_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let m = crate::moosik_dir();
    let year = crate::wrapped::local_now().0;
    let songs = [("Aimer", "残響散歌", "Walpurgis"), ("YOASOBI", "アイドル", "THE BOOK 3"), ("Aimer", "Ref:rain", "Walpurgis"),
        ("Radiohead", "Weird Fishes", "In Rainbows"), ("宇多田ヒカル", "First Love", "First Love")];
    for i in 0..140u16 {
        let (a, t, al) = songs[(i as usize * 7 + i as usize / 3) % songs.len()];
        crate::wrapped::log(&m, &crate::wrapped::Listen { t: 0, at: (year, 1 + i % 10, 1 + i % 27, [23, 22, 0, 1, 20, 14, 23, 9][i as usize % 8]),
            artist: a.into(), title: t.into(), album: al.into(), secs: 240.0 });
    }
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 900.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    try_click(&mut h, "Library");
    h.run_steps(5);
    try_click(&mut h, "Your year");
    h.run_steps(2);
    std::thread::sleep(std::time::Duration::from_millis(700));
    h.run_steps(1);
    shot(&mut h, &dir, "27-wrapped-gift");
    std::thread::sleep(std::time::Duration::from_millis(1200));
    h.run_steps(3);
    shot(&mut h, &dir, "28-wrapped");
    h.set_size(egui::vec2(1300.0, 1500.0));
    h.run_steps(3);
    shot(&mut h, &dir, "29-wrapped-tall");
    let _ = std::fs::remove_file(m.join("listens.jsonl"));
}

/// 1.6.3: the keyboard shortcuts list, with a key held.
#[test]
#[ignore]
fn keys_screen() {
    fn key(h: &mut Harness<'_, crate::MoosikApp>, key: egui::Key, pressed: bool) {
        h.input_mut().events.push(egui::Event::Key { key, physical_key: None, pressed, repeat: false, modifiers: Default::default() });
    }
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    key(&mut h, egui::Key::Questionmark, true);
    h.run_steps(1);
    key(&mut h, egui::Key::Questionmark, false);
    h.run_steps(2);
    key(&mut h, egui::Key::Num2, true);
    h.run_steps(3);
    shot(&mut h, &dir, "30-keys");
    key(&mut h, egui::Key::Num2, false);
    key(&mut h, egui::Key::Escape, true);
    h.run_steps(1);
    key(&mut h, egui::Key::Escape, false);
    h.run_steps(3);
    shot(&mut h, &dir, "31-keys-closed-library");
}

/// 1.6.3: Play next, Remove and the row menu on the queue.
#[test]
#[ignore]
fn row_menu_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let fx = PathBuf::from(std::env::var("MOOSIK_FIXTURES").expect("set MOOSIK_FIXTURES"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    for n in ["01", "02", "03", "04"] {
        h.input_mut().dropped_files.push(egui::DroppedFile { path: Some(fx.join(format!("{n}.flac"))), ..Default::default() });
        h.run_steps(1);
    }
    let names = |h: &Harness<'_, crate::MoosikApp>| h.state().playlist.iter().map(|t| t.path.file_stem().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>();
    h.state_mut().current_index = Some(0);
    h.state_mut().move_next(3);
    assert_eq!(names(&h), ["01", "04", "02", "03"]);
    h.state_mut().remove_rows(vec![0, 2]);
    assert_eq!(names(&h), ["01", "04", "03"], "the playing song stays");
    assert_eq!(h.state().current_index, Some(0));
    h.state_mut().current_index = Some(2);
    h.state_mut().remove_rows(vec![0]);
    assert_eq!((names(&h), h.state().current_index), (vec!["04".to_string(), "03".to_string()], Some(1)));
    try_click(&mut h, "Library");
    // The cover flies to the inspector first; it would take the click.
    for _ in 0..12 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let title = h.state().playlist[0].display_title().to_string();
    let r = h.get_by_label(&title).raw_bounds().expect("row on screen");
    let pos = egui::pos2(((r.x0 + r.x1) / 2.0) as f32, ((r.y0 + r.y1) / 2.0) as f32);
    for pressed in [true, false] {
        h.input_mut().events.push(egui::Event::PointerMoved(pos));
        h.input_mut().events.push(egui::Event::PointerButton { pos, button: egui::PointerButton::Secondary, pressed, modifiers: Default::default() });
        h.run_steps(1);
    }
    h.run_steps(3);
    shot(&mut h, &dir, "32-row-menu");
}

/// 1.6.3: Undo puts the queue back; what plays stays playing.
#[test]
#[ignore]
fn undo_puts_the_queue_back() {
    let fx = PathBuf::from(std::env::var("MOOSIK_FIXTURES").expect("set MOOSIK_FIXTURES"));
    let mut h = Harness::builder().with_size(egui::vec2(1000.0, 700.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(3);
    for n in ["01", "02", "03"] {
        h.input_mut().dropped_files.push(egui::DroppedFile { path: Some(fx.join(format!("{n}.flac"))), ..Default::default() });
        h.run_steps(1);
    }
    let names = |h: &Harness<'_, crate::MoosikApp>| h.state().playlist.iter().map(|t| t.path.file_stem().unwrap().to_string_lossy().into_owned()).collect::<Vec<_>>();
    h.state_mut().remove_rows(vec![0, 2]);
    assert_eq!(names(&h), ["02"]);
    h.input_mut().modifiers = egui::Modifiers::CTRL;
    h.input_mut().events.push(egui::Event::Key { key: egui::Key::Z, physical_key: None, pressed: true, repeat: false, modifiers: egui::Modifiers::CTRL });
    h.run_steps(1);
    h.input_mut().modifiers = egui::Modifiers::NONE;
    h.run_steps(1);
    assert_eq!(names(&h), ["01", "02", "03"]);
    assert!(h.state().undo.is_none(), "one step of undo");
}

/// 1.6.3: Play songs like this starts a queue from the library.
#[test]
#[ignore]
fn play_similar_builds_a_queue() {
    let fx = PathBuf::from(std::env::var("MOOSIK_FIXTURES").expect("set MOOSIK_FIXTURES"));
    let song = |n: &str, genre: &str| crate::library::Song {
        path: fx.join(format!("{n}.flac")), size: 1, mtime: 1, title: n.into(), artist: format!("Artist {n}"), album: format!("Album {n}"),
        album_artist: None, year: Some(2000), genre: Some(genre.into()), disc: None, track: None, seconds: None, added: 0,
    };
    let lib = crate::library::Library { tags: crate::library::TAGS, folders: vec![fx.clone()], songs: vec![song("01", "Pop"), song("02", "Rock"), song("03", "Pop"), song("04", "Pop")] };
    crate::library::save(&crate::moosik_dir(), &lib).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1000.0, 700.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(3);
    h.state_mut().play_similar(&fx.join("01.flac"), None);
    h.run_steps(2);
    let names: Vec<String> = h.state().playlist.iter().map(|t| t.path.file_stem().unwrap().to_string_lossy().into_owned()).collect();
    let _ = std::fs::remove_file(crate::library::file(&crate::moosik_dir()));
    h.state_mut().stop();
    // The startup rescan may have replaced the made-up library with the folder's real one.
    assert_eq!(names[0], "01");
    assert!(names.len() > 1 && !names[1..].contains(&"01".to_string()), "{names:?}");
    assert!(h.state().undo.is_some(), "undoable");
}

/// 1.6.3: the radio tower.
#[test]
#[ignore]
fn radio_tower_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    h.state_mut().shell.radio = Some(std::time::Instant::now());
    h.run_steps(2);
    std::thread::sleep(std::time::Duration::from_millis(400));
    h.run_steps(1);
    shot(&mut h, &dir, "33-radio");
}

/// 1.6.3: the song the last session stopped in plays on from where it was.
#[test]
#[ignore]
fn the_last_song_picks_up_where_it_stopped() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let f = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let m = crate::moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&f]).unwrap()).unwrap();
    std::fs::write(m.join("pickup.json"), serde_json::to_string(&Some((0usize, &f, 30.0f32))).unwrap()).unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"Sequential"}"#).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    assert_eq!(h.state().current_index, Some(0));
    shot(&mut h, &dir, "34-pickup");
    try_click(&mut h, "Play");
    for _ in 0..10 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    let at = h.state().elapsed().as_secs_f32();
    h.state_mut().stop();
    h.run_steps(1);
    for n in ["last_playlist.json", "pickup.json", "player.json"] {
        let _ = std::fs::remove_file(m.join(n));
    }
    assert!((29.0..40.0).contains(&at), "played from {at}");
    assert!(h.state().pickup.is_none());
}

/// 1.6.3: a sleep timer fades the music out, then pauses at full volume.
#[test]
#[ignore]
fn a_sleep_timer_fades_out() {
    let f = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let m = crate::moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&f]).unwrap()).unwrap();
    // Near silent: this plays on the real output device.
    std::fs::write(m.join("player.json"), r#"{"volume":0.02,"loop_mode":"Sequential"}"#).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1000.0, 700.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(3);
    h.state_mut().play_index(0);
    h.state_mut().sleep_deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs(15));
    h.run_steps(3);
    let mid = h.state().engine.as_ref().map(|e| e.volume).unwrap_or(-1.0);
    h.state_mut().sleep_deadline = Some(std::time::Instant::now());
    h.run_steps(3);
    let after = (h.state().play_state == crate::PlayState::Paused, h.state().engine.as_ref().map(|e| e.volume).unwrap_or(-1.0), h.state().volume);
    h.state_mut().stop();
    h.run_steps(1);
    for n in ["last_playlist.json", "player.json"] {
        let _ = std::fs::remove_file(m.join(n));
    }
    assert!((mid - 0.005).abs() < 0.001, "a quarter of the volume halfway through the last half minute: {mid}");
    assert_eq!(after, (true, 0.02, 0.02), "paused, and the volume back for the next Play");
}

/// 1.6.3: lights out during a sleep timer's fade.
#[test]
#[ignore]
fn lights_out_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let f = PathBuf::from(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"));
    let m = crate::moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&f]).unwrap()).unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"Sequential"}"#).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(3);
    h.state_mut().play_index(0);
    h.state_mut().sleep_deadline = Some(std::time::Instant::now() + std::time::Duration::from_secs(5));
    h.run_steps(3);
    shot(&mut h, &dir, "35-lights-out");
    h.state_mut().stop();
    h.run_steps(1);
    for n in ["last_playlist.json", "player.json"] {
        let _ = std::fs::remove_file(m.join(n));
    }
}

/// 1.6.3: On this day, with a song heard on this date last year.
#[test]
#[ignore]
fn on_this_day_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let fx = PathBuf::from(std::env::var("MOOSIK_FIXTURES").expect("set MOOSIK_FIXTURES"));
    let m = crate::moosik_dir();
    let (y, mo, d, _) = crate::wrapped::local_now();
    let song = crate::library::Song { path: fx.join("01.flac"), size: 1, mtime: 1, title: "Morning Static".into(), artist: "Lumen Drift".into(),
        album: "Paper Harbors".into(), album_artist: None, year: None, genre: None, disc: None, track: None, seconds: Some(90.0), added: 0 };
    // The fixtures' own 01.flac is tagged Morning Static by Lumen Drift, so the startup rescan keeps the match.
    crate::library::save(&m, &crate::library::Library { tags: crate::library::TAGS, folders: vec![fx.clone()], songs: vec![song] }).unwrap();
    crate::wrapped::log(&m, &crate::wrapped::Listen { t: 0, at: (y - 1, mo, d, 21), artist: "Lumen Drift".into(), title: "Morning Static".into(),
        album: "Paper Harbors".into(), secs: 90.0 });
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(3);
    try_click(&mut h, "Library");
    h.run_steps(3);
    try_click(&mut h, "On this day");
    for _ in 0..8 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    shot(&mut h, &dir, "36-on-this-day");
    let _ = std::fs::remove_file(crate::library::file(&m));
    let _ = std::fs::remove_file(m.join("listens.jsonl"));
}

/// 1.6.3: what a frame of the album wall costs with a big library (made up,
/// 20 000 songs in 1 733 albums, no covers).
#[test]
#[ignore]
fn big_album_wall_frame_cost() {
    let m = crate::moosik_dir();
    let n: u32 = std::env::var("MOOSIK_WALL_SONGS").ok().and_then(|s| s.parse().ok()).unwrap_or(20_000);
    let songs = (0..n).map(|i| crate::library::Song {
        path: PathBuf::from(format!("Z:/none/{i}.flac")), size: 1, mtime: 1, title: format!("Song {i}"), artist: format!("Artist {}", i / 200),
        album: format!("Album {}", i / 12), album_artist: None, year: Some(2000), genre: Some("Rock".into()), disc: None, track: Some(i % 12), seconds: Some(200.0), added: 0,
    }).collect();
    // Tall: the Look tab has grown, and the Library sliders sit near its end.
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 2400.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
    h.state_mut().use_library(crate::library::Library { tags: crate::library::TAGS, folders: vec![m.clone()], songs });
    h.run_steps(3);
    try_click(&mut h, "Library");
    h.run_steps(3);
    let mut out = Vec::new();
    for view in ["Albums", "Artists", "Genres", "Songs"] {
        try_click(&mut h, view);
        h.run_steps(3);
        // The UI thread's own cycles: the harness paces steps at a fixed
        // wall time (5.55 ms here), which says nothing about the library.
        let mut c = Vec::new();
        for _ in 0..40 {
            let s = thread_mcycles();
            h.step();
            c.push(thread_mcycles() - s);
        }
        c.sort_by(f64::total_cmp);
        out.push(format!("{view} median {:.2} Mcycles/frame", c[c.len() / 2]));
    }
    println!("WALL {n} songs: {}", out.join(", "));
}

/// The album wall after it lays out only the rows on screen: still a wall, scrolled.
#[test]
#[ignore]
fn big_album_wall_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let songs = (0..600u32).map(|i| crate::library::Song {
        path: PathBuf::from(format!("Z:/none/{i}.flac")), size: 1, mtime: 1, title: format!("Song {i}"), artist: format!("Artist {}", i / 60),
        album: format!("Album {}", i / 12), album_artist: None, year: Some(2000), genre: Some("Rock".into()), disc: None, track: Some(i % 12), seconds: Some(200.0), added: 0,
    }).collect();
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.state_mut().use_library(crate::library::Library { tags: crate::library::TAGS, folders: vec![crate::moosik_dir()], songs });
    h.run_steps(3);
    try_click(&mut h, "Library");
    h.run_steps(3);
    try_click(&mut h, "Albums");
    for _ in 0..6 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    shot(&mut h, &dir, "37-wall-top");
    let c = egui::pos2(600.0, 400.0);
    h.input_mut().events.push(egui::Event::PointerMoved(c));
    h.input_mut().events.push(egui::Event::MouseWheel { unit: egui::MouseWheelUnit::Point, delta: egui::vec2(0.0, -2000.0), modifiers: Default::default() });
    for _ in 0..6 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    shot(&mut h, &dir, "38-wall-scrolled");
}

/// 1.6.1: a song with a music video beside it shows the video behind
/// Listen and the spectrum, following the song. MOOSIK_TEST_VIDEO = a VP9
/// `.webm` from YouTube; MOOSIK_FLAC = any song.
#[test]
#[ignore]
fn a_music_video_plays_behind_listen_and_the_spectrum() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let songs = std::env::temp_dir().join(format!("moosik-mv-{}", std::process::id()));
    std::fs::create_dir_all(&songs).unwrap();
    let song = songs.join("song.flac");
    std::fs::copy(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"), &song).unwrap();
    std::fs::copy(std::env::var("MOOSIK_TEST_VIDEO").expect("set MOOSIK_TEST_VIDEO"), songs.join("song.video.webm")).unwrap();
    let m = crate::moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&song]).unwrap()).unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"Sequential"}"#).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    try_click(&mut h, "Play");
    let mut seen = None;
    for _ in 0..40 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(50));
        seen = seen.or(h.state().spectrum_window.video);
    }
    shot(&mut h, &dir, "40-music-video-listen");
    try_click(&mut h, "Analyze");
    for _ in 0..20 {
        h.step();
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    shot(&mut h, &dir, "41-music-video-spectrum");
    h.state_mut().stop();
    h.run_steps(1);
    for n in ["last_playlist.json", "player.json"] {
        let _ = std::fs::remove_file(m.join(n));
    }
    let _ = std::fs::remove_dir_all(&songs);
    let size = seen.expect("a picture reached the spectrum").size;
    assert!(size.x >= 640.0, "{size:?}");
}

/// This thread's CPU cycles, in millions.
fn thread_mcycles() -> f64 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn QueryThreadCycleTime(thread: *mut std::ffi::c_void, cycles: *mut u64) -> i32;
    }
    let mut c = 0u64;
    unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
    c as f64 / 1e6
}

/// 1.6.4: the settings drawer's tabs at the usual width and dragged wide by
/// its left edge, and a search ("upsampl") showing the one card that matches.
#[test]
#[ignore]
fn settings_tabs_screens() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.state_mut().appearance.visual.settings_w = 0.0;
    h.run_steps(10);
    try_click(&mut h, "All controls");
    // Tweens run on the clock, not on steps: give them time to land.
    let settle = |h: &mut Harness<'_, crate::MoosikApp>| {
        for _ in 0..30 {
            h.step();
            std::thread::sleep(std::time::Duration::from_millis(25));
        }
    };
    settle(&mut h);
    let tabs = ["sound", "look", "library", "tools"];
    for (i, name) in tabs.iter().enumerate() {
        h.state_mut().appearance.visual.settings_tab = i;
        settle(&mut h);
        shot(&mut h, &dir, &format!("30-settings-{name}"));
    }
    // Drag the left edge (380 wide in a 1300 window, so at x 920) out to 700.
    let at = |x: f32| egui::pos2(x, 430.0);
    let press = |pressed: bool, x: f32| egui::Event::PointerButton { pos: at(x), button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    h.input_mut().events.push(egui::Event::PointerMoved(at(924.0)));
    h.run_steps(2);
    h.input_mut().events.push(press(true, 924.0));
    h.run_steps(2);
    for x in [900.0, 800.0, 700.0, 604.0] {
        h.input_mut().events.push(egui::Event::PointerMoved(at(x)));
        h.run_steps(2);
    }
    h.input_mut().events.push(press(false, 604.0));
    h.run_steps(2);
    let w = h.state().appearance.visual.settings_w;
    if (w - 700.0).abs() > 4.0 {
        eprintln!("SCREENS: the drag left the drawer {w} wide; setting 700");
        h.state_mut().appearance.visual.settings_w = 700.0;
    }
    h.input_mut().events.push(egui::Event::PointerMoved(at(300.0)));
    for (i, name) in tabs.iter().enumerate() {
        h.state_mut().appearance.visual.settings_tab = i;
        settle(&mut h);
        shot(&mut h, &dir, &format!("31-settings-wide-{name}"));
    }
    h.state_mut().shell.settings_query = "upsampl".into();
    settle(&mut h);
    shot(&mut h, &dir, "32-settings-search-upsampl");
    // Leave the test profile as it was.
    h.state_mut().shell.settings_query.clear();
    let v = &mut h.state_mut().appearance.visual;
    v.settings_w = 0.0;
    v.settings_tab = 0;
    crate::save_appearance(&crate::moosik_dir(), &h.state().appearance);
}

/// 1.6.4: the player bar's flourishes caught mid-flight (wall clock: a short
/// sleep between frames): the play glyph folding into pause and squished, the
/// volume bubble, and the seek bar's glow, time tip and click ripple; then
/// settled. MOOSIK_FLAC (optional) gives the seek bar a length for its tip.
#[test]
#[ignore]
fn bar_fx_screen() {
    let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
    std::fs::create_dir_all(&dir).unwrap();
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
    h.run_steps(5);
    if let Ok(f) = std::env::var("MOOSIK_FLAC") {
        h.input_mut().dropped_files.push(egui::DroppedFile { path: Some(PathBuf::from(f)), ..Default::default() });
    }
    h.run_steps(10);
    // The seek row is the top of the 134-point bar; 742 is inside it with or without a waveform.
    let at = egui::pos2(650.0, 742.0);
    let press = |pressed: bool| egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    h.input_mut().events.push(egui::Event::PointerMoved(at));
    h.run_steps(2);
    h.input_mut().events.push(press(true));
    h.run_steps(1);
    h.input_mut().events.push(press(false));
    let flip = if h.state().play_state == crate::PlayState::Playing { crate::PlayState::Paused } else { crate::PlayState::Playing };
    h.state_mut().play_state = flip;
    h.state_mut().shell.poke_bar_fx();
    h.run_steps(1);
    std::thread::sleep(std::time::Duration::from_millis(70));
    h.run_steps(1);
    shot(&mut h, &dir, "33-bar-fx-mid");
    std::thread::sleep(std::time::Duration::from_millis(900));
    h.run_steps(3);
    shot(&mut h, &dir, "34-bar-fx-settled");
}

/// Owner 12-02: "album tiles / album page cover / list text do nothing".
#[test]
fn library_size_sliders_reach_the_library() {
    let songs = (0..24u32).map(|i| crate::library::Song {
        path: PathBuf::from(format!("Z:/none/{i}.flac")), size: 1, mtime: 1, title: format!("Song {i}"), artist: "Artist".into(),
        album: format!("Album {}", i / 12), album_artist: None, year: Some(2000), genre: Some("Rock".into()), disc: None, track: Some(i % 12), seconds: Some(200.0), added: 0,
    }).collect();
    // Tall: the Look tab has grown with r7/r8 switches, and the Library sliders sit near its end.
    let mut h = Harness::builder().with_size(egui::vec2(1300.0, 1500.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
    h.state_mut().use_library(crate::library::Library { tags: crate::library::TAGS, folders: vec![crate::moosik_dir()], songs });
    h.run_steps(3);
    try_click(&mut h, "Library");
    h.run_steps(3);
    try_click(&mut h, "Albums");
    h.run_steps(3);
    let w0 = { let b = h.get_by_label("Album 0").bounding_box().expect("bounds"); (b.x1 - b.x0) as f32 };
    h.state_mut().appearance.visual.album_tile = 300.0;
    h.run_steps(3);
    let w1 = { let b = h.get_by_label("Album 0").bounding_box().expect("bounds"); (b.x1 - b.x0) as f32 };
    eprintln!("TILE {w0} -> {w1}");
    assert!((w1 - 300.0).abs() < 1.0, "tile {w0} -> {w1}");
    // Now the way the owner does it: Settings → Look, drag the slider.
    h.state_mut().appearance.visual.album_tile = 150.0;
    // Still: nothing may slide between finding the slider and pressing it.
    h.state_mut().appearance.visual.animations = false;
    try_click(&mut h, "All controls");
    h.state_mut().appearance.visual.settings_tab = 1;
    h.run_steps(5);
    // The Look tab is long now: bring the slider into the drawer's view, as a
    // settings search result does (a widget scrolled out of view takes no drag).
    h.state_mut().shell.spot_setting_for_test("Album tile size");
    h.run_steps(20);
    // AccessKit lists controls below the scroll area's clip rect too.
    // Bring the slider into view before sending pointer events to it.
    let b = h.query_all_by(|n| n.role() == egui::accesskit::Role::Slider && n.label().is_some_and(|label| label == "Album tile size")).next().expect("slider").bounding_box().expect("bounds");
    let anchor = egui::pos2(((b.x0 + b.x1) / 2.0) as f32, 520.0);
    let dy = anchor.y - ((b.y0 + b.y1) / 2.0) as f32;
    h.input_mut().events.push(egui::Event::PointerMoved(anchor));
    h.input_mut().events.push(egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point, delta: egui::vec2(0.0, dy), modifiers: Default::default(),
    });
    h.run_steps(20);
    let b = h.query_all_by(|n| n.role() == egui::accesskit::Role::Slider && n.label().is_some_and(|label| label == "Album tile size")).next().expect("slider").bounding_box().expect("bounds");
    let y = ((b.y0 + b.y1) / 2.0) as f32;
    assert!((100.0..780.0).contains(&y), "slider still outside the settings viewport at y={y}");
    let (x0, x1) = (b.x0 as f32 + 8.0, b.x0 as f32 + 90.0);
    let press = |pressed: bool, x: f32| egui::Event::PointerButton { pos: egui::pos2(x, y), button: egui::PointerButton::Primary, pressed, modifiers: Default::default() };
    h.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(x0, y)));
    h.run_steps(2);
    h.input_mut().events.push(press(true, x0));
    h.run_steps(2);
    h.input_mut().events.push(egui::Event::PointerMoved(egui::pos2(x1, y)));
    h.run_steps(2);
    h.input_mut().events.push(press(false, x1));
    h.run_steps(3);
    eprintln!("AFTER DRAG album_tile = {}", h.state().appearance.visual.album_tile);
    assert!(h.state().appearance.visual.album_tile > 200.0);
    // Leave the shared test profile clean so other tests don't load animations=false.
    let v = &mut h.state_mut().appearance.visual;
    v.animations = true;
    v.album_tile = crate::shell::VisualSettings::default().album_tile;
    v.settings_tab = 0;
    crate::save_appearance(&crate::moosik_dir(), &h.state().appearance);
}
