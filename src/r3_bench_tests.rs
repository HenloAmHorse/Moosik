//! Round 3 (1.6.4 polish) headless release benchmarks & measurements.
//!
//! Run explicitly by exact name (`--exact --ignored`):
//! - `r3_bench_tests::r3_item1_footprint_states`
//! - `r3_bench_tests::r3_item1_soak_1h`
//! - `r3_bench_tests::r3_item2_play_latency`
//!
//! Safety invariants:
//! - Strictly headless (`egui_kittest::Harness::wgpu()`, no visible OS window).
//! - Strictly silent (volume 0.0 on shared path, `BpStream::open_silent_paced`
//!   for bit-perfect pipeline; read-only WASAPI queries only, never opens
//!   exclusive mode on the owner's DAC).
//! - Strictly isolated profile (`moosik_dir()` test profile) and read-only copies
//!   of audio/cache fixtures under the scratch directory.

use super::*;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub(crate) const SCRATCH_SONGS: &str =
    r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r3_songs";
const REF_G_MIX_U16: &str =
    r"C:\Users\PC\Programming\moosik-v160-home\notes-162-analysis\refs_r8t_N\G_mix.u16";

// ---------------------------------------------------------------------------
// Windows kernel / PDH telemetry helpers (read-only process instrumentation)
// ---------------------------------------------------------------------------

#[cfg(windows)]
pub(crate) mod win_metrics {
    use std::collections::HashMap;

    #[repr(C)]
    struct PmcEx {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
        private_usage: usize,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetCurrentProcessId() -> u32;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut PmcEx, cb: u32) -> i32;
        fn GetProcessHandleCount(process: isize, count: *mut u32) -> i32;
        fn OpenThread(access: u32, inherit: i32, tid: u32) -> isize;
        fn CloseHandle(handle: isize) -> i32;
        fn GetThreadDescription(thread: isize, desc: *mut *mut u16) -> i32;
        fn LocalFree(mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    }

    #[link(name = "ntdll")]
    unsafe extern "system" {
        fn NtQuerySystemInformation(
            class: u32,
            info: *mut u8,
            len: u32,
            ret_len: *mut u32,
        ) -> i32;
        fn NtQueryTimerResolution(min: *mut u32, max: *mut u32, cur: *mut u32) -> i32;
    }

    pub fn proc_cpu_ms() -> f64 {
        use windows_sys::Win32::Foundation::FILETIME;
        use windows_sys::Win32::System::Threading::{GetCurrentProcess as Gcp, GetProcessTimes};
        let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut a, mut b, mut k, mut u) = (z, z, z, z);
        unsafe { GetProcessTimes(Gcp(), &mut a, &mut b, &mut k, &mut u) };
        let ft = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 / 10_000.0;
        ft(k) + ft(u)
    }

    /// Returns `(working_set_mb, private_bytes_mb, handle_count)`.
    pub fn mem_and_handles() -> (f64, f64, u32) {
        let mut pmc: PmcEx = unsafe { std::mem::zeroed() };
        pmc.cb = std::mem::size_of::<PmcEx>() as u32;
        let h = unsafe { GetCurrentProcess() };
        let ok = unsafe { K32GetProcessMemoryInfo(h, &mut pmc, pmc.cb) };
        assert!(ok != 0, "K32GetProcessMemoryInfo failed");
        let mut handles = 0u32;
        unsafe { GetProcessHandleCount(h, &mut handles) };
        (
            pmc.working_set_size as f64 / (1024.0 * 1024.0),
            pmc.private_usage as f64 / (1024.0 * 1024.0),
            handles,
        )
    }

    /// Active Windows system timer resolution in ms (e.g. 1.0 vs 15.625).
    pub fn timer_res_ms() -> f64 {
        let (mut min, mut max, mut cur) = (0u32, 0u32, 0u32);
        let st = unsafe { NtQueryTimerResolution(&mut min, &mut max, &mut cur) };
        if st >= 0 {
            cur as f64 / 10_000.0
        } else {
            -1.0
        }
    }

    #[derive(Clone, Debug)]
    pub struct ThreadSnap {
        pub name: String,
        pub cpu_ms: f64,
        pub ctx_switches: u64,
    }

    fn thread_name(tid: u32) -> String {
        const THREAD_QUERY_LIMITED_INFORMATION: u32 = 0x0800;
        unsafe {
            let h = OpenThread(THREAD_QUERY_LIMITED_INFORMATION, 0, tid);
            if h == 0 {
                return format!("tid-{tid}");
            }
            let mut ptr: *mut u16 = std::ptr::null_mut();
            let hr = GetThreadDescription(h, &mut ptr);
            let name = if hr >= 0 && !ptr.is_null() {
                let mut len = 0usize;
                while *ptr.add(len) != 0 {
                    len += 1;
                }
                let s = String::from_utf16_lossy(std::slice::from_raw_parts(ptr, len));
                LocalFree(ptr as *mut _);
                if s.is_empty() { format!("tid-{tid}") } else { s }
            } else {
                format!("tid-{tid}")
            };
            CloseHandle(h);
            name
        }
    }

    /// Snapshot every thread of the current process via `NtQuerySystemInformation(5)`.
    /// Returns `(thread_count, map<tid, ThreadSnap>)`.
    pub fn snapshot_threads() -> (u32, HashMap<u32, ThreadSnap>) {
        const SYSTEM_PROCESS_INFORMATION: u32 = 5;
        const STATUS_INFO_LENGTH_MISMATCH: i32 = 0xC000_0004u32 as i32;
        let my_pid = unsafe { GetCurrentProcessId() } as usize;
        let mut cap = 512 * 1024usize;
        let mut buf: Vec<u8> = vec![0; cap];
        loop {
            let mut ret_len = 0u32;
            let st = unsafe {
                NtQuerySystemInformation(
                    SYSTEM_PROCESS_INFORMATION,
                    buf.as_mut_ptr(),
                    buf.len() as u32,
                    &mut ret_len,
                )
            };
            if st == STATUS_INFO_LENGTH_MISMATCH {
                cap = (ret_len as usize).max(cap * 2) + 65_536;
                buf.resize(cap, 0);
                continue;
            }
            assert!(st >= 0, "NtQuerySystemInformation(5) failed: {st:#x}");
            break;
        }

        let mut out = HashMap::new();
        let mut off = 0usize;
        loop {
            let entry = &buf[off..];
            let next = u32::from_ne_bytes(entry[0..4].try_into().unwrap()) as usize;
            let n_threads = u32::from_ne_bytes(entry[4..8].try_into().unwrap());
            let pid = usize::from_ne_bytes(entry[0x50..0x58].try_into().unwrap());
            if pid == my_pid {
                // On x86_64 Windows, sizeof(SYSTEM_PROCESS_INFORMATION) == 0x100 (256),
                // sizeof(SYSTEM_THREAD_INFORMATION) == 0x50 (80).
                let base = off + 0x100;
                for i in 0..n_threads as usize {
                    let t = &buf[base + i * 0x50..base + (i + 1) * 0x50];
                    let kern = i64::from_ne_bytes(t[0x00..0x08].try_into().unwrap());
                    let user = i64::from_ne_bytes(t[0x08..0x10].try_into().unwrap());
                    let t_pid = usize::from_ne_bytes(t[0x28..0x30].try_into().unwrap());
                    let tid = usize::from_ne_bytes(t[0x30..0x38].try_into().unwrap()) as u32;
                    let csw = u32::from_ne_bytes(t[0x40..0x44].try_into().unwrap()) as u64;
                    assert_eq!(
                        t_pid, my_pid,
                        "SYSTEM_THREAD_INFORMATION layout mismatch at thread {i}"
                    );
                    out.insert(
                        tid,
                        ThreadSnap {
                            name: thread_name(tid),
                            cpu_ms: (kern + user) as f64 / 10_000.0,
                            ctx_switches: csw,
                        },
                    );
                }
                return (n_threads, out);
            }
            if next == 0 {
                break;
            }
            off += next;
        }
        panic!("current pid {my_pid} not found in SystemProcessInformation");
    }

    // --- Windows PDH GPU Engine Utilization per PID ---

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        _pad: u32,
        double_value: f64,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

    #[link(name = "pdh")]
    unsafe extern "system" {
        fn PdhOpenQueryW(src: *const u16, user_data: usize, query: *mut isize) -> u32;
        fn PdhAddEnglishCounterW(
            query: isize,
            path: *const u16,
            user_data: usize,
            counter: *mut isize,
        ) -> u32;
        fn PdhCollectQueryData(query: isize) -> u32;
        fn PdhGetFormattedCounterArrayW(
            counter: isize,
            fmt: u32,
            buf_size: *mut u32,
            item_count: *mut u32,
            item_buf: *mut PdhFmtCounterValueItemW,
        ) -> u32;
        fn PdhCloseQuery(query: isize) -> u32;
    }

    #[derive(Clone, Copy, Debug, Default, serde::Serialize)]
    pub struct GpuUtil {
        pub d3d_pct: f64,
        pub video_decode_pct: f64,
        pub video_proc_pct: f64,
        pub copy_pct: f64,
        pub total_pct: f64,
    }

    pub struct PdhGpuSampler {
        query: isize,
        counter: isize,
    }

    impl PdhGpuSampler {
        pub fn new_for_current_pid() -> Option<Self> {
            let pid = unsafe { GetCurrentProcessId() };
            let path = format!("\\GPU Engine(pid_{pid}_*)\\Utilization Percentage");
            let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
            let mut query = 0isize;
            let mut counter = 0isize;
            unsafe {
                if PdhOpenQueryW(std::ptr::null(), 0, &mut query) != 0 {
                    return None;
                }
                if PdhAddEnglishCounterW(query, wide.as_ptr(), 0, &mut counter) != 0 {
                    PdhCloseQuery(query);
                    return None;
                }
                let _ = PdhCollectQueryData(query);
            }
            Some(Self { query, counter })
        }

        pub fn reset_baseline(&self) {
            unsafe {
                let _ = PdhCollectQueryData(self.query);
            }
        }

        pub fn sample(&self) -> GpuUtil {
            let mut util = GpuUtil::default();
            unsafe {
                if PdhCollectQueryData(self.query) != 0 {
                    return util;
                }
                let mut buf_size = 0u32;
                let mut count = 0u32;
                let st = PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut buf_size,
                    &mut count,
                    std::ptr::null_mut(),
                );
                if st != PDH_MORE_DATA || buf_size == 0 {
                    return util;
                }
                let mut raw = vec![0u8; buf_size as usize];
                let st2 = PdhGetFormattedCounterArrayW(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut buf_size,
                    &mut count,
                    raw.as_mut_ptr() as *mut PdhFmtCounterValueItemW,
                );
                if st2 != 0 {
                    return util;
                }
                let items = std::slice::from_raw_parts(
                    raw.as_ptr() as *const PdhFmtCounterValueItemW,
                    count as usize,
                );
                for it in items {
                    if it.fmt_value.c_status != 0 || it.sz_name.is_null() {
                        continue;
                    }
                    let v = it.fmt_value.double_value;
                    if !v.is_finite() || v <= 0.0 {
                        continue;
                    }
                    let mut len = 0usize;
                    while *it.sz_name.add(len) != 0 {
                        len += 1;
                    }
                    let name = String::from_utf16_lossy(std::slice::from_raw_parts(it.sz_name, len));
                    if name.contains("engtype_3D") {
                        util.d3d_pct += v;
                    } else if name.contains("engtype_VideoDecode") {
                        util.video_decode_pct += v;
                    } else if name.contains("engtype_VideoProcessing") {
                        util.video_proc_pct += v;
                    } else if name.contains("engtype_Copy") {
                        util.copy_pct += v;
                    }
                    util.total_pct += v;
                }
            }
            util
        }
    }

    impl Drop for PdhGpuSampler {
        fn drop(&mut self) {
            unsafe {
                let _ = PdhCloseQuery(self.query);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Shared fixture helpers
// ---------------------------------------------------------------------------

pub(crate) fn seed_spectrum_cache(cache_dir: &Path, song: &Path, sample_rate: u32, aslt_cfg: &spectrum::aslt::AsltConfig) {
    let raw_u16 = std::fs::read(REF_G_MIX_U16).expect("read G_mix.u16 reference");
    let codes: Vec<u16> = raw_u16
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let nf = codes.len() / 1024;
    let frames_seed = spectrum::cache::PreFrames::from_v4_codes(codes, nf, 1024);
    let mut win_seed = spectrum::SpectrumWindow::new_fresh_profile();
    win_seed.analyzer.cache_dir_override = Some(cache_dir.to_path_buf());
    win_seed.bar_mapping = spectrum::BarMappingMode::Superlet;
    win_seed.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
    win_seed.analyzer.aslt_cfg = aslt_cfg.clone();
    win_seed.analyzer.sample_rate = sample_rate;
    let settings = win_seed.analyzer.effective_settings(song);
    spectrum::seed_generation(cache_dir, &settings, sample_rate, &frames_seed, None);
}

pub(crate) fn attach_silent_bp_track(app: &mut MoosikApp, idx: usize) {
    let path = app.playlist[idx].path.clone();
    let dur = app.playlist[idx].duration;
    let prep = bitperfect::prepare(&path, Duration::ZERO).expect("bitperfect::prepare");
    let sr = prep.sample_rate;
    let source = prep.source;
    let plan = match source.kind {
        bitperfect::format::PcmKind::Float32 | bitperfect::format::PcmKind::Float64 => {
            bitperfect::PayloadPlan::Q31
        }
        bitperfect::format::PcmKind::Integer { .. } => bitperfect::PayloadPlan::Identity,
    };
    let endpoint = bitperfect::state::EndpointIdentity::from_name("SilentPaced Test DAC");
    app.bit_perfect = true;
    app.spectrum_window.bit_perfect = true;
    if let Some(e) = app.engine.as_mut() {
        e.stop();
        e.bit_perfect = true;
        e.bp_state.requested = true;
        let bp = bitperfect::BpStream::open_silent_paced(
            endpoint,
            source,
            plan,
            e.sample_buf.clone(),
            e.stereo_buf.clone(),
        );
        bp.start(prep).expect("bp.start");
        e.bp_audio_gen = bp.audio_generation();
        let media = bitperfect::state::MediaSource::pcm(source);
        e.bp = Some(bp);
        e.last_sample_rate = sr;
        e.last_prepared = Some((path.clone(), source));
        e.bp_base = Duration::ZERO;
        e.bp_played_at_track_start = Duration::ZERO;
        e.started_at = Some(Instant::now());
        e.paused_elapsed = Duration::ZERO;
        e.current_duration = dur;
        e.note_current(&path, Some(media.clone()), Duration::ZERO);
        e.bp_note_opened(media);
    }
    app.current_index = Some(idx);
    app.play_state = PlayState::Playing;
    app.set_now_playing(idx);
    app.spectrum_window.on_play_live(&path, sr, Some(sr));
}

/// No-op `TestRenderer` used in non-WARP (`cpu`) mode so `egui_kittest::LazyRenderer`
/// does not buffer every video frame's `TexturesDelta` in an unbounded `Vec`.
struct DiscardRenderer;

impl egui_kittest::TestRenderer for DiscardRenderer {
    fn handle_delta(&mut self, _delta: &egui::TexturesDelta) {}
    fn render(
        &mut self,
        _ctx: &egui::Context,
        _output: &egui::FullOutput,
    ) -> Result<image::RgbaImage, String> {
        Err("DiscardRenderer does not render pixels".into())
    }
}

#[derive(serde::Serialize)]
struct ThreadDelta {
    name: String,
    cpu_ms_per_s: f64,
    wakeups_per_s: f64,
}

#[derive(serde::Serialize)]
struct StateReport {
    label: String,
    wall_s: f64,
    frames: u64,
    fps_presented: f64,
    step_ms_per_frame: f64,
    render_ms_per_frame: f64,
    proc_cpu_ms_per_s: f64,
    proc_cpu_pct_1core: f64,
    proc_cpu_pct_total: f64,
    wakeups_per_s: f64,
    gpu_3d_pct: f64,
    gpu_video_decode_pct: f64,
    gpu_video_proc_pct: f64,
    gpu_copy_pct: f64,
    gpu_total_pct: f64,
    ws_mb: f64,
    priv_mb: f64,
    handles: u32,
    threads: u32,
    timer_res_ms: f64,
    timer_guard_active: bool,
    top_threads: Vec<ThreadDelta>,
}

// ---------------------------------------------------------------------------
// Item 1a — 5-State Footprint Matrix (FLAC bit-perfect + YouTube+video)
// ---------------------------------------------------------------------------

#[test]
#[ignore = "Round 3 Item 1 headless release footprint across 5 states"]
#[cfg(windows)]
fn r3_item1_footprint_states() {
    use egui_kittest::Harness;

    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac_48k = songs_dir.join("flac_48k_a.flac");
    let yt_audio = songs_dir.join("RkcI7ase0H0.webm");
    assert!(flac_48k.is_file(), "missing {}", flac_48k.display());
    assert!(yt_audio.is_file(), "missing {}", yt_audio.display());

    let tmp = std::env::temp_dir().join(format!("moosik_r3_item1_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let m = moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    let _ = std::fs::copy(songs_dir.join("stats.json"), m.join("stats.json"));
    let _ = std::fs::copy(songs_dir.join("eq_presets.json"), m.join("eq_presets.json"));
    std::fs::write(
        m.join("last_playlist.json"),
        serde_json::to_string(&[&flac_48k, &yt_audio]).unwrap(),
    )
    .unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"RepeatOne"}"#).unwrap();

    // Seed appearance: Modern, video behind Listen + Spectrum, animations on, 180 Hz match_refresh.
    let mut app_cfg = load_appearance(&m);
    app_cfg.visual.modern = true;
    app_cfg.visual.mode = shell::UiMode::Analyze;
    app_cfg.visual.match_refresh = true;
    app_cfg.visual.stereo_panel = false;
    app_cfg.visual.harmony_panel = false;
    app_cfg.video_listen = true;
    app_cfg.video_spectrum = true;
    app_cfg.lyrics_auto = false; // never hit network in tests
    save_appearance(&m, &app_cfg);

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &flac_48k, 48_000, &aslt_cfg);
    seed_spectrum_cache(&cache_dir, &yt_audio, 48_000, &aslt_cfg);

    let use_wgpu = std::env::var("MOOSIK_R3_RENDER")
        .map(|s| s.eq_ignore_ascii_case("wgpu"))
        .unwrap_or(false);

    let mut builder = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .with_step_dt(1.0 / 180.0);
    if use_wgpu {
        builder = builder.wgpu();
    } else {
        builder = builder.renderer(DiscardRenderer);
    }
    let mut h = builder.build_eframe(|cc| MoosikApp::new(cc));

    {
        let st = h.state_mut();
        st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
        st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
        st.spectrum_window.analyzer.aslt_cfg = aslt_cfg;
        st.refresh_hz = 180.0;
        st.spectrum_window.max_fps = 180.0;
        st.appearance.lyrics_auto = false;
    }

    let n_cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
    let sim_clock = Instant::now();
    let pdh = win_metrics::PdhGpuSampler::new_for_current_pid();

    let run_state = |h: &mut Harness<'_, MoosikApp>,
                     label: &str,
                     dur_s: f64,
                     minimized: bool,
                     occluded: bool|
     -> StateReport {
        h.state_mut().occluded_override = Some(occluded);
        // Clear any leftover "Found: <toy>" toast / welcome from a prior state so we measure true steady-state.
        h.state_mut().shell.clear_found_toast_for_test();
        // Settle for 2.5 s first so transition tweens / 2s timer hysteresis settle before sampling.
        let settle_end = Instant::now() + Duration::from_millis(2500);
        while Instant::now() < settle_end {
            h.input_mut()
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .minimized = Some(minimized);
            h.input_mut().time = Some(sim_clock.elapsed().as_secs_f64() + 10.0);
            h.step();
            if use_wgpu {
                let _ = h.render();
            }
            let delay = h
                .output()
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .map_or(Duration::MAX, |v| v.repaint_delay);
            if delay > Duration::ZERO {
                std::thread::sleep(delay.min(Duration::from_millis(50)));
            }
        }
        // Clear any toy toast triggered during settle (e.g. first time `doze` or `rumble` triggers).
        h.state_mut().shell.clear_found_toast_for_test();
        // Run two extra frames after clearing toast so `shell.animating` and
        // `last_frame` both reset cleanly before sampling begins.
        for _ in 0..2 {
            h.input_mut()
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .minimized = Some(minimized);
            h.input_mut().time = Some(sim_clock.elapsed().as_secs_f64() + 10.0);
            h.step();
            if use_wgpu {
                let _ = h.render();
            }
        }

        if let Some(p) = &pdh {
            p.reset_baseline();
        }
        let (_, th0) = win_metrics::snapshot_threads();
        let cpu0 = win_metrics::proc_cpu_ms();
        let t0 = Instant::now();
        let dur = Duration::from_secs_f64(dur_s);
        let mut frames = 0u64;
        let mut step_ms_tot = 0.0f64;
        let mut render_ms_tot = 0.0f64;

        while t0.elapsed() < dur {
            h.input_mut()
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .minimized = Some(minimized);
            h.input_mut().time = Some(sim_clock.elapsed().as_secs_f64() + 10.0);
            let ts = Instant::now();
            h.step();
            step_ms_tot += ts.elapsed().as_secs_f64() * 1e3;
            if use_wgpu {
                let tr = Instant::now();
                let _ = h.render();
                render_ms_tot += tr.elapsed().as_secs_f64() * 1e3;
            }
            frames += 1;

            let delay = h
                .output()
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .map_or(Duration::MAX, |v| v.repaint_delay);
            let left = dur.saturating_sub(t0.elapsed());
            if left.is_zero() {
                break;
            }
            if delay == Duration::MAX {
                std::thread::sleep(left);
                break;
            } else if delay > Duration::ZERO {
                std::thread::sleep(delay.min(left));
            }
        }

        let wall_s = t0.elapsed().as_secs_f64().max(1e-6);
        let proc_cpu_ms = (win_metrics::proc_cpu_ms() - cpu0).max(0.0);
        let (n_threads, th1) = win_metrics::snapshot_threads();
        let gpu = pdh.as_ref().map(|p| p.sample()).unwrap_or_default();
        let (ws_mb, priv_mb, handles) = win_metrics::mem_and_handles();
        let timer_res = win_metrics::timer_res_ms();

        let mut total_csw = 0u64;
        let mut deltas: Vec<ThreadDelta> = Vec::new();
        for (tid, s1) in &th1 {
            let (c0, sw0) = th0
                .get(tid)
                .map(|s| (s.cpu_ms, s.ctx_switches))
                .unwrap_or((0.0, 0));
            let d_sw = s1.ctx_switches.saturating_sub(sw0);
            let d_cpu = (s1.cpu_ms - c0).max(0.0);
            total_csw += d_sw;
            if d_sw > 0 || d_cpu > 0.5 {
                deltas.push(ThreadDelta {
                    name: s1.name.clone(),
                    cpu_ms_per_s: d_cpu / wall_s,
                    wakeups_per_s: d_sw as f64 / wall_s,
                });
            }
        }
        deltas.sort_by(|a, b| b.wakeups_per_s.total_cmp(&a.wakeups_per_s));
        deltas.truncate(6);

        let last_delay = h
            .output()
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);
        let fps = if frames <= 1 && last_delay >= Duration::from_secs(5) {
            0.0
        } else {
            frames as f64 / wall_s
        };
        let cpu_ms_s = proc_cpu_ms / wall_s;
        let rep = StateReport {
            label: label.to_string(),
            wall_s,
            frames,
            fps_presented: fps,
            step_ms_per_frame: step_ms_tot / frames.max(1) as f64,
            render_ms_per_frame: render_ms_tot / frames.max(1) as f64,
            proc_cpu_ms_per_s: cpu_ms_s,
            proc_cpu_pct_1core: cpu_ms_s / 10.0,
            proc_cpu_pct_total: (cpu_ms_s / 10.0) / n_cores,
            wakeups_per_s: total_csw as f64 / wall_s,
            gpu_3d_pct: gpu.d3d_pct,
            gpu_video_decode_pct: gpu.video_decode_pct,
            gpu_video_proc_pct: gpu.video_proc_pct,
            gpu_copy_pct: gpu.copy_pct,
            gpu_total_pct: gpu.total_pct,
            ws_mb,
            priv_mb,
            handles,
            threads: n_threads,
            timer_res_ms: timer_res,
            timer_guard_active: h.state().timer_res.is_active(),
            top_threads: deltas,
        };
        println!(
            "R3_STATE [{:<36}] fps={:6.1} cpu={:5.1}%1c({:4.2}%all) wake={:7.1}/s gpu={:5.1}%(3d={:4.1},vd={:4.1}) ws={:6.1}MB priv={:6.1}MB hnd={:4} thr={:2} tmr={:.2}ms(grd={}) step={:.2}ms rnd={:.2}ms",
            rep.label,
            rep.fps_presented,
            rep.proc_cpu_pct_1core,
            rep.proc_cpu_pct_total,
            rep.wakeups_per_s,
            rep.gpu_total_pct,
            rep.gpu_3d_pct,
            rep.gpu_video_decode_pct,
            rep.ws_mb,
            rep.priv_mb,
            rep.handles,
            rep.threads,
            rep.timer_res_ms,
            rep.timer_guard_active as u8,
            rep.step_ms_per_frame,
            rep.render_ms_per_frame,
        );
        for td in &rep.top_threads {
            println!("    thr {:<24} wake={:7.1}/s cpu={:6.2}ms/s", td.name, td.wakeups_per_s, td.cpu_ms_per_s);
        }
        rep
    };

    let dur = std::env::var("MOOSIK_R3_STATE_SECS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(6.0);
    let mut reports = Vec::new();

    // --- 1a. Playing FLAC (bit-perfect pipeline), visible, Analyze (spectrum ON) ---
    attach_silent_bp_track(h.state_mut(), 0);
    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    reports.push(run_state(&mut h, "S1a_play_flac_bp_vis_analyze", dur, false, false));

    // --- 2a. Playing FLAC (bit-perfect pipeline), minimized ---
    reports.push(run_state(&mut h, "S2a_play_flac_bp_minimized", dur, true, false));

    // --- 3a. Playing FLAC (bit-perfect pipeline), fully covered ---
    reports.push(run_state(&mut h, "S3a_play_flac_bp_covered", dur, false, true));

    // --- 4a. Paused FLAC (bit-perfect pipeline), visible, t < 10 min ---
    h.state_mut().toggle_play_pause();
    assert_eq!(h.state().play_state, PlayState::Paused);
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    reports.push(run_state(&mut h, "S4a_paused_flac_bp_vis_lt10m", dur, false, false));

    // --- 4b. Paused FLAC (bit-perfect), visible, Stereo panel on sub-bass frame (`rumble`) ---
    {
        let st = h.state_mut();
        st.appearance.visual.stereo_panel = true;
        st.shell.set_sub_bass_rumble_for_test(flac_48k.clone());
        st.shell.set_last_input_for_test(Instant::now());
    }
    reports.push(run_state(&mut h, "S4b_paused_flac_bp_stereo_rumble", dur, false, false));
    h.state_mut().appearance.visual.stereo_panel = false;

    // --- 4c. Paused FLAC (bit-perfect), visible, t > 10 min (past DOZE_SECS=600s!) ---
    h.state_mut().shell.set_last_input_for_test(Instant::now() - Duration::from_secs(610));
    reports.push(run_state(&mut h, "S4c_paused_flac_bp_vis_gt10m_doze", dur, false, false));

    // --- 1b. Playing YouTube + Video, visible, Analyze (spectrum + video ON) ---
    attach_silent_bp_track(h.state_mut(), 1);
    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    h.state_mut().occluded_override = Some(false);
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    // Warm up Media Foundation decoder so video texture is active.
    for _ in 0..40 {
        h.input_mut().time = Some(sim_clock.elapsed().as_secs_f64() + 10.0);
        h.step();
        if use_wgpu {
            let _ = h.render();
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    reports.push(run_state(&mut h, "S1b_play_yt_vid_vis_analyze", dur, false, false));

    // --- 1c. Playing YouTube + Video, visible, Listen (video backdrop) ---
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    reports.push(run_state(&mut h, "S1c_play_yt_vid_vis_listen", dur, false, false));

    // --- 2b. Playing YouTube + Video, minimized ---
    reports.push(run_state(&mut h, "S2b_play_yt_vid_minimized", dur, true, false));

    // --- 3b. Playing YouTube + Video, fully covered ---
    reports.push(run_state(&mut h, "S3b_play_yt_vid_covered", dur, false, true));

    // --- 4d. Paused YouTube + Video, visible, t < 10 min ---
    h.state_mut().toggle_play_pause();
    assert_eq!(h.state().play_state, PlayState::Paused);
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    reports.push(run_state(&mut h, "S4d_paused_yt_vid_vis_lt10m", dur, false, false));

    // --- 4e. Paused YouTube + Video, visible, t > 10 min (DOZE) ---
    h.state_mut().shell.set_last_input_for_test(Instant::now() - Duration::from_secs(610));
    reports.push(run_state(&mut h, "S4e_paused_yt_vid_vis_gt10m_doze", dur, false, false));

    // --- 5a. Stopped, idle, visible, t < 10 min ---
    h.state_mut().stop();
    h.state_mut().shell.clear_video_for_test();
    h.state_mut().current_index = None;
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    // When stop() releases bit-perfect volume lock while test volume == 0.0,
    // the speaker `faint` toy plays a 4.0 s one-shot dizzy animation; step
    // past it so S5a measures true steady-state stopped idle + TimerResGuard release.
    let faint_end = Instant::now() + Duration::from_millis(4200);
    while Instant::now() < faint_end {
        h.input_mut().time = Some(sim_clock.elapsed().as_secs_f64() + 10.0);
        h.step();
        if use_wgpu {
            let _ = h.render();
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    h.state_mut().shell.set_last_input_for_test(Instant::now());
    reports.push(run_state(&mut h, "S5a_stopped_idle_vis_lt10m", dur, false, false));

    // --- 5b. Stopped, idle, visible, t > 10 min (DOZE!) ---
    h.state_mut().shell.set_last_input_for_test(Instant::now() - Duration::from_secs(610));
    reports.push(run_state(&mut h, "S5b_stopped_idle_vis_gt10m_doze", dur, false, false));

    if let Ok(out) = std::env::var("MOOSIK_R3_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&reports).unwrap()).unwrap();
        println!("R3_ITEM1_SAVED {out}");
    }

    h.state_mut().stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

// ---------------------------------------------------------------------------
// Item 1b — 1-Hour Real Wall-Clock Growth Soak
// ---------------------------------------------------------------------------

#[test]
#[ignore = "Round 3 Item 1 real wall-clock >=1h growth soak"]
#[cfg(windows)]
fn r3_item1_soak_1h() {
    use egui_kittest::Harness;

    let total_secs: u64 = std::env::var("MOOSIK_SOAK_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3660); // 61 minutes
    let step_secs: u64 = std::env::var("MOOSIK_SOAK_STEP_SECS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(60);
    let csv_path = std::env::var("MOOSIK_R3_SOAK_CSV").unwrap_or_else(|_| {
        r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r3_soak.csv".into()
    });

    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac_48k = songs_dir.join("flac_48k_a.flac");
    let flac_44k = songs_dir.join("flac_44k_a.flac");
    let yt_audio = songs_dir.join("RkcI7ase0H0.webm");

    let tmp = std::env::temp_dir().join(format!("moosik_r3_soak_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let m = moosik_dir();
    std::fs::create_dir_all(&m).unwrap();
    let _ = std::fs::copy(songs_dir.join("stats.json"), m.join("stats.json"));
    let _ = std::fs::copy(songs_dir.join("eq_presets.json"), m.join("eq_presets.json"));
    std::fs::write(
        m.join("last_playlist.json"),
        serde_json::to_string(&[&flac_48k, &flac_44k, &yt_audio]).unwrap(),
    )
    .unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"RepeatOne"}"#).unwrap();

    let mut app_cfg = load_appearance(&m);
    app_cfg.visual.modern = true;
    app_cfg.visual.mode = shell::UiMode::Analyze;
    app_cfg.visual.match_refresh = true;
    app_cfg.video_listen = true;
    app_cfg.video_spectrum = true;
    app_cfg.lyrics_auto = false;
    save_appearance(&m, &app_cfg);

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &flac_48k, 48_000, &aslt_cfg);
    seed_spectrum_cache(&cache_dir, &flac_44k, 44_100, &aslt_cfg);
    seed_spectrum_cache(&cache_dir, &yt_audio, 48_000, &aslt_cfg);

    let use_wgpu = std::env::var("MOOSIK_R3_RENDER")
        .map(|s| s.eq_ignore_ascii_case("wgpu"))
        .unwrap_or(false);
    let cliff_only = std::env::var("MOOSIK_SOAK_PROFILE")
        .map(|s| s.eq_ignore_ascii_case("cliff"))
        .unwrap_or(false);

    let mut builder = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .with_step_dt(1.0 / 180.0);
    if use_wgpu {
        builder = builder.wgpu();
    } else {
        builder = builder.renderer(DiscardRenderer);
    }
    let mut h = builder.build_eframe(|cc| MoosikApp::new(cc));
    {
        let st = h.state_mut();
        st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
        st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
        st.spectrum_window.analyzer.aslt_cfg = aslt_cfg;
        st.refresh_hz = 180.0;
        st.spectrum_window.max_fps = 180.0;
        st.appearance.lyrics_auto = false;
    }

    let mut csv = std::fs::File::create(&csv_path).expect("create soak csv");
    writeln!(
        csv,
        "t_s,phase,fps,cpu_pct_1c,wakeups_s,gpu_3d_pct,gpu_vd_pct,gpu_total_pct,ws_mb,priv_mb,handles,threads,timer_res_ms"
    )
    .unwrap();
    csv.flush().unwrap();

    let pdh = win_metrics::PdhGpuSampler::new_for_current_pid();
    let soak_start = Instant::now();
    let mut current_phase = "";
    let mut flac_idx = 0usize;
    let mut last_flac_switch = Instant::now();

    // Phases over 61 min (proportional if MOOSIK_SOAK_SECS < 3660):
    // 0..12m: play FLAC bit-perfect visible (track switch every 3 min)
    // 12..24m: play YT+video visible
    // 24..35m: play YT+video covered
    // 35..48m: paused YT+video visible (crosses real wall-clock 10m DOZE_SECS!)
    // 48..61m: stopped idle visible (crosses real wall-clock 10m DOZE_SECS!)
    let p1 = (total_secs * 12) / 61;
    let p2 = (total_secs * 24) / 61;
    let p3 = (total_secs * 35) / 61;
    let p4 = (total_secs * 48) / 61;

    while soak_start.elapsed().as_secs() < total_secs {
        let elapsed_s = soak_start.elapsed().as_secs();
        let (phase, minimized) = if cliff_only {
            ("paused_yt_vid_vis", false)
        } else if elapsed_s < p1 {
            ("play_flac_vis", false)
        } else if elapsed_s < p2 {
            ("play_yt_vid_vis", false)
        } else if elapsed_s < p3 {
            ("play_yt_vid_cov", false)
        } else if elapsed_s < p4 {
            ("paused_yt_vid_vis", false)
        } else {
            ("stopped_idle_vis", false)
        };

        if phase != current_phase {
            current_phase = phase;
            match phase {
                "play_flac_vis" => {
                    h.state_mut().occluded_override = Some(false);
                    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
                    attach_silent_bp_track(h.state_mut(), 0);
                    h.state_mut().shell.set_last_input_for_test(Instant::now());
                    last_flac_switch = Instant::now();
                }
                "play_yt_vid_vis" => {
                    h.state_mut().occluded_override = Some(false);
                    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
                    attach_silent_bp_track(h.state_mut(), 2);
                    h.state_mut().shell.set_last_input_for_test(Instant::now());
                }
                "play_yt_vid_cov" => {
                    h.state_mut().occluded_override = Some(true);
                    h.state_mut().shell.set_last_input_for_test(Instant::now());
                }
                "paused_yt_vid_vis" => {
                    h.state_mut().occluded_override = Some(false);
                    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
                    if h.state().current_index != Some(2) {
                        attach_silent_bp_track(h.state_mut(), 2);
                        for _ in 0..30 {
                            h.input_mut().time = Some(soak_start.elapsed().as_secs_f64() + 10.0);
                            h.step();
                            if use_wgpu {
                                let _ = h.render();
                            }
                            std::thread::sleep(Duration::from_millis(25));
                        }
                    }
                    if h.state().play_state == PlayState::Playing {
                        h.state_mut().toggle_play_pause();
                    }
                    h.state_mut().shell.clear_found_toast_for_test();
                    h.state_mut().shell.set_last_input_for_test(Instant::now());
                }
                "stopped_idle_vis" => {
                    h.state_mut().occluded_override = Some(false);
                    h.state_mut().stop();
                    h.state_mut().shell.clear_video_for_test();
                    h.state_mut().current_index = None;
                    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
                    h.state_mut().shell.clear_found_toast_for_test();
                    h.state_mut().shell.set_last_input_for_test(Instant::now());
                }
                _ => {}
            }
        }

        if phase == "play_flac_vis" && last_flac_switch.elapsed() >= Duration::from_secs(180) {
            flac_idx = 1 - flac_idx;
            attach_silent_bp_track(h.state_mut(), flac_idx);
            last_flac_switch = Instant::now();
        }

        // Keep track looping if a silent-paced file hits EOF.
        if (phase == "play_flac_vis" || phase == "play_yt_vid_vis" || phase == "play_yt_vid_cov")
            && h.state().engine.as_ref().is_some_and(|e| e.is_finished())
        {
            let idx = if phase == "play_flac_vis" { flac_idx } else { 2 };
            attach_silent_bp_track(h.state_mut(), idx);
        }

        if let Some(p) = &pdh {
            p.reset_baseline();
        }
        let (_, th0) = win_metrics::snapshot_threads();
        let cpu0 = win_metrics::proc_cpu_ms();
        let w0 = Instant::now();
        let win_dur = Duration::from_secs(step_secs).min(Duration::from_secs(total_secs - elapsed_s));
        let mut frames = 0u64;

        while w0.elapsed() < win_dur {
            h.input_mut()
                .viewports
                .entry(egui::ViewportId::ROOT)
                .or_default()
                .minimized = Some(minimized);
            h.input_mut().time = Some(soak_start.elapsed().as_secs_f64() + 10.0);
            h.step();
            if use_wgpu {
                let _ = h.render();
            }
            frames += 1;

            let delay = h
                .output()
                .viewport_output
                .get(&egui::ViewportId::ROOT)
                .map_or(Duration::MAX, |v| v.repaint_delay);
            let left = win_dur.saturating_sub(w0.elapsed());
            if left.is_zero() {
                break;
            }
            if delay == Duration::MAX {
                std::thread::sleep(left);
                break;
            } else if delay > Duration::ZERO {
                std::thread::sleep(delay.min(left));
            }
        }

        let wall_s = w0.elapsed().as_secs_f64().max(1e-6);
        let cpu_pct_1c = (win_metrics::proc_cpu_ms() - cpu0).max(0.0) / wall_s / 10.0;
        let (n_threads, th1) = win_metrics::snapshot_threads();
        let mut total_csw = 0u64;
        for (tid, s1) in &th1 {
            let sw0 = th0.get(tid).map_or(0, |s| s.ctx_switches);
            total_csw += s1.ctx_switches.saturating_sub(sw0);
        }
        let wake_s = total_csw as f64 / wall_s;
        let gpu = pdh.as_ref().map(|p| p.sample()).unwrap_or_default();
        let (ws_mb, priv_mb, handles) = win_metrics::mem_and_handles();
        let tmr = win_metrics::timer_res_ms();
        let last_delay = h
            .output()
            .viewport_output
            .get(&egui::ViewportId::ROOT)
            .map_or(Duration::MAX, |v| v.repaint_delay);
        let fps = if frames <= 1 && last_delay >= Duration::from_secs(5) {
            0.0
        } else {
            frames as f64 / wall_s
        };
        let t_now = soak_start.elapsed().as_secs();
        writeln!(
            csv,
            "{t_now},{phase},{fps:.2},{cpu_pct_1c:.2},{wake_s:.1},{:.2},{:.2},{:.2},{ws_mb:.2},{priv_mb:.2},{handles},{n_threads},{tmr:.2}",
            gpu.d3d_pct, gpu.video_decode_pct, gpu.total_pct
        )
        .unwrap();
        csv.flush().unwrap();
        println!(
            "R3_SOAK t={t_now:4}s [{phase:<18}] fps={fps:5.1} cpu={cpu_pct_1c:5.1}% wake={wake_s:6.1}/s gpu={:4.1}% ws={ws_mb:6.1}MB priv={priv_mb:6.1}MB hnd={handles:4} thr={n_threads:2} tmr={tmr:.2}ms",
            gpu.total_pct
        );
    }

    h.state_mut().stop();
    let _ = std::fs::remove_dir_all(&tmp);
    println!("R3_SOAK_DONE {csv_path}");
}

// ---------------------------------------------------------------------------
// Item 2 — Local Play & Manual Track Change Step-by-Step Latency
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
struct StatSummary {
    name: String,
    n: usize,
    median_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

fn summarize(name: &str, mut ms: Vec<f64>) -> StatSummary {
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    let med = ms[n / 2];
    let p95 = ms[((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1)];
    let s = StatSummary {
        name: name.to_string(),
        n,
        median_ms: med,
        p95_ms: p95,
        min_ms: ms[0],
        max_ms: ms[n - 1],
    };
    println!(
        "R3_ITEM2 [{:<46}] med={:8.3} ms | p95={:8.3} ms | min={:8.3} ms | max={:8.3} ms (n={n})",
        s.name, s.median_ms, s.p95_ms, s.min_ms, s.max_ms
    );
    s
}

#[test]
#[ignore = "Round 3 Item 2 local play & manual track change latency breakdown"]
#[cfg(windows)]
fn r3_item2_play_latency() {
    use symphonia::core::codecs::DecoderOptions;
    use symphonia::core::formats::FormatOptions;
    use symphonia::core::io::MediaSourceStream;
    use symphonia::core::meta::MetadataOptions;
    use symphonia::core::probe::Hint;

    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac_44a = songs_dir.join("flac_44k_a.flac");
    let flac_44b = songs_dir.join("flac_44k_b.flac");
    let flac_48a = songs_dir.join("flac_48k_a.flac");
    let flac_96 = songs_dir.join("flac_96k.flac");
    let yt_opus = songs_dir.join("RkcI7ase0H0.webm");

    let tmp = std::env::temp_dir().join(format!("moosik_r3_item2_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("cache");
    let v2_dir = cache_dir.join("v2");
    std::fs::create_dir_all(&v2_dir).unwrap();

    // Populate cache/v2 with 413 realistic dummy .coord/.pub files mirroring owner's ~/.moosik/cache/v2
    // (287 .coord + 126 .pub) without touching ~/.moosik.
    for i in 0..287usize {
        std::fs::write(v2_dir.join(format!("{i:016x}_{i:016x}.coord")), b"").unwrap();
    }
    for i in 0..126usize {
        std::fs::write(v2_dir.join(format!("{i:016x}_{i:016x}.pub")), b"").unwrap();
    }

    let mut results = Vec::new();
    let trials = 10usize;

    // 1. Track::load (tags & header)
    for (tag, p) in [("44k", &flac_44a), ("48k", &flac_48a), ("96k", &flac_96)] {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let tr = Track::load(p.clone());
            std::hint::black_box(&tr.title);
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize(&format!("track_load_{tag}"), v));
    }

    // 2. bitperfect::prepare breakdown
    for (tag, p) in [("44k", &flac_44a), ("48k", &flac_48a), ("96k", &flac_96), ("yt_opus", &yt_opus)] {
        let (mut v_open, mut v_probe, mut v_codec, mut v_pkt, mut v_tot) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..trials {
            let t0 = Instant::now();
            let f = youtube::stream::open(p).unwrap();
            let mss = MediaSourceStream::new(Box::new(f), Default::default());
            let mut hint = Hint::new();
            if let Some(ext) = p.extension().and_then(|e| e.to_str()) {
                hint.with_extension(ext);
            }
            let d_open = t0.elapsed();

            let t1 = Instant::now();
            let mut format = symphonia::default::get_probe()
                .format(&hint, mss, &FormatOptions { enable_gapless: true, ..Default::default() }, &MetadataOptions::default())
                .unwrap()
                .format;
            let track = crate::audio_probe::audio_track(format.as_ref()).unwrap();
            let tid = track.id;
            let params = track.codec_params.clone();
            let d_probe = t1.elapsed();

            let t2 = Instant::now();
            let mut decoder = symphonia::default::get_codecs().make(&params, &DecoderOptions::default()).unwrap();
            let d_codec = t2.elapsed();

            let t3 = Instant::now();
            loop {
                let pkt = format.next_packet().unwrap();
                if pkt.track_id() == tid {
                    let dec = decoder.decode(&pkt).unwrap();
                    std::hint::black_box(dec.frames());
                    break;
                }
            }
            let d_pkt = t3.elapsed();

            v_open.push(d_open.as_secs_f64() * 1e3);
            v_probe.push(d_probe.as_secs_f64() * 1e3);
            v_codec.push(d_codec.as_secs_f64() * 1e3);
            v_pkt.push(d_pkt.as_secs_f64() * 1e3);

            let tp = Instant::now();
            let prep = bitperfect::prepare(p, Duration::ZERO).unwrap();
            std::hint::black_box(prep.sample_rate);
            v_tot.push(tp.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize(&format!("prepare_{tag}_open"), v_open));
        results.push(summarize(&format!("prepare_{tag}_symphonia_probe"), v_probe));
        results.push(summarize(&format!("prepare_{tag}_codec_make"), v_codec));
        results.push(summarize(&format!("prepare_{tag}_first_packet"), v_pkt));
        results.push(summarize(&format!("prepare_{tag}_total"), v_tot));
    }

    // 3. Read-only WASAPI endpoint & negotiation timings on real default device (NO exclusive open!)
    {
        let mut v_resolve = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let ep = bitperfect::resolve_endpoint(None);
            std::hint::black_box(&ep);
            v_resolve.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("wasapi_resolve_endpoint_default", v_resolve));

        if let Ok(first) = bitperfect::probe_step_timings_readonly(None, 48_000, 2) {
            println!(
                "R3_ITEM2_DAC endpoint=\"{}\" ok_24i32={} ok_32f={} supported_rates={} period={:.2}ms",
                first.dev_name, first.ok_i24, first.ok_f32, first.supported_rates, first.period_hns as f64 / 10_000.0
            );
            let (mut v_en, mut v_dev, mut v_cli, mut v_i24, mut v_f32, mut v_all, mut v_per) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for _ in 0..trials {
                let m = bitperfect::probe_step_timings_readonly(None, 48_000, 2).unwrap();
                v_en.push(m.enum_us / 1e3);
                v_dev.push(m.get_device_us / 1e3);
                v_cli.push(m.get_client_us / 1e3);
                v_i24.push(m.check_i24_us / 1e3);
                v_f32.push(m.check_f32_us / 1e3);
                v_all.push(m.probe_all_rates_us / 1e3);
                v_per.push(m.get_period_us / 1e3);
            }
            results.push(summarize("wasapi_device_enumerator_new", v_en));
            results.push(summarize("wasapi_get_default_device", v_dev));
            results.push(summarize("wasapi_get_iaudioclient", v_cli));
            results.push(summarize("wasapi_is_supported_24i32_excl", v_i24));
            results.push(summarize("wasapi_is_supported_32f_excl", v_f32));
            results.push(summarize("wasapi_errpath_probe_all_55_formats", v_all));
            results.push(summarize("wasapi_get_device_period", v_per));
        }
    }

    // 4. First buffer & teardown timings on real BpStream (SilentPaced, zero sound)
    {
        let mut v_start_call = Vec::new();
        let mut v_first_sample = Vec::new();
        let mut v_immediate_pop = Vec::new();
        let mut v_teardown = Vec::new();
        let sample_buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let stereo_buf = spectrum::new_stereo_buf();

        for _ in 0..trials {
            let prep = bitperfect::prepare(&flac_48a, Duration::ZERO).unwrap();
            let src = prep.source;
            let ep = bitperfect::state::EndpointIdentity::from_name("SilentTest");
            let bp = bitperfect::BpStream::open_silent_paced(
                ep,
                src,
                bitperfect::PayloadPlan::Identity,
                sample_buf.clone(),
                stereo_buf.clone(),
            );
            let t0 = Instant::now();
            bp.start(prep).unwrap();
            let d_start = t0.elapsed();
            // Immediate pop before sleeping: measures if primed packet is ALREADY in ring!
            let got_now = bp.pop_one_for_latency_test(64);
            v_immediate_pop.push(got_now as f64);
            let mut got = got_now;
            while got == 0 && t0.elapsed() < Duration::from_millis(200) {
                got = bp.pop_one_for_latency_test(64);
                if got == 0 {
                    std::thread::yield_now();
                }
            }
            let d_first = t0.elapsed();
            v_start_call.push(d_start.as_secs_f64() * 1e3);
            v_first_sample.push(d_first.as_secs_f64() * 1e3);

            let td = Instant::now();
            drop(bp); // matches Engine::release_bp() joining render_thread's 5ms sleep!
            v_teardown.push(td.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("bp_stream_start_call", v_start_call));
        results.push(summarize("bp_stream_immediate_frames_available", v_immediate_pop));
        results.push(summarize("bp_stream_until_first_sample_ready", v_first_sample));
        results.push(summarize("bp_stream_teardown_join_5ms_loop", v_teardown));
    }

    // 5. UI-thread post-audio steps: stats.save, eq_presets.save, spectrum on_play_live
    {
        let stats_dir = tmp.join("profile");
        std::fs::create_dir_all(&stats_dir).unwrap();
        let _ = std::fs::copy(songs_dir.join("stats.json"), stats_dir.join("stats.json"));
        let mut stats = PlayStats::load(&stats_dir);
        let mut v_stats = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            stats.record(&flac_48a);
            stats.save(&stats_dir);
            v_stats.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("ui_on_track_started_stats_save_22kb", v_stats));

        // Spectrum on_play_live: (a) uncached HP mode, (b) cached v5 store hit, (c) repeat retained
        let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
        let mut win = spectrum::SpectrumWindow::new_fresh_profile();
        win.analyzer.cache_dir_override = Some(cache_dir.clone());
        win.bar_mapping = spectrum::BarMappingMode::Superlet;
        win.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
        win.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
        win.analyzer.aslt_cfg = aslt_cfg.clone();

        let clear_published_in_v2 = |v2: &Path| {
            if let Ok(rd) = std::fs::read_dir(v2) {
                for ent in rd.flatten() {
                    let p = ent.path();
                    if let Some(ext) = p.extension().and_then(|e| e.to_str())
                        && matches!(ext, "head" | "mix" | "lr" | "pin")
                    {
                        let _ = std::fs::remove_file(p);
                    }
                }
            }
        };

        // Warm up Store::open once so we measure steady-state track change (and also measure cold Store::open).
        let mut v_uncached_std = Vec::new();
        let mut v_uncached_hp = Vec::new();
        for _ in 0..trials {
            clear_published_in_v2(&v2_dir);
            win.analyzer.hp.enabled = false;
            win.clear_current_path_for_test();
            win.analyzer.clear_pre_frames();
            let t0 = Instant::now();
            win.on_play_live(&flac_44b, 44_100, Some(44_100));
            v_uncached_std.push(t0.elapsed().as_secs_f64() * 1e3);
            win.retire_analysis_for_test();
            while win.analyzer.analysis_active() {
                win.tick(0.0, false);
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        results.push(summarize("spectrum_on_play_uncached_standard_413files", v_uncached_std));

        for _ in 0..trials {
            clear_published_in_v2(&v2_dir);
            win.analyzer.hp.enabled = true;
            win.clear_current_path_for_test();
            win.analyzer.clear_pre_frames();
            let t0 = Instant::now();
            win.on_play_live(&flac_44b, 44_100, Some(44_100));
            v_uncached_hp.push(t0.elapsed().as_secs_f64() * 1e3);
            win.retire_analysis_for_test();
            while win.analyzer.analysis_active() {
                win.tick(0.0, false);
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        results.push(summarize("spectrum_on_play_uncached_hp_413files", v_uncached_hp));

        // Seed a realistic cached v5 .mix generation for flac_48a and measure exact hit + repeat!
        win.analyzer.hp.enabled = false;
        seed_spectrum_cache(&cache_dir, &flac_48a, 48_000, &aslt_cfg);
        let mut v_cached_hit = Vec::new();
        for _ in 0..trials {
            win.clear_current_path_for_test(); // force fresh cache load as on switching to a cached song
            win.analyzer.clear_pre_frames();
            let t0 = Instant::now();
            win.on_play_live(&flac_48a, 48_000, Some(48_000));
            v_cached_hit.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("spectrum_on_play_cached_v5_hit", v_cached_hit));

        let mut v_repeat = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            win.on_play_live(&flac_48a, 48_000, Some(48_000));
            v_repeat.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("spectrum_on_play_repeat_retained", v_repeat));

        // Also time SourceSnapshot::of_path(1 MiB read+SHA256) and refresh_alternates in isolation
        let mut v_snap = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let s = spectrum::store::SourceSnapshot::of_path(&flac_48a).unwrap();
            std::hint::black_box(&s);
            v_snap.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("spectrum_source_snapshot_1mib_sha256", v_snap));

        let mut v_alt = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            win.refresh_alternates_for_test();
            v_alt.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("spectrum_refresh_alternates_413files", v_alt));

        // Async cache-load mode (matches live MoosikApp): UI-thread stall vs background ready time
        win.analyzer.async_cache_load = true;
        let mut v_async_ui = Vec::new();
        let mut v_async_ready = Vec::new();
        for _ in 0..trials {
            win.clear_current_path_for_test();
            win.analyzer.clear_pre_frames();
            let t0 = Instant::now();
            win.on_play_live(&flac_48a, 48_000, Some(48_000));
            v_async_ui.push(t0.elapsed().as_secs_f64() * 1e3);
            while win.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(5) {
                win.tick(0.0, false);
                std::thread::sleep(Duration::from_millis(1));
            }
            assert!(!win.analyzer.pre_frames.is_empty(), "async cache load did not install frames");
            v_async_ready.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        results.push(summarize("spectrum_on_play_cached_v5_async_ui", v_async_ui));
        results.push(summarize("spectrum_on_play_cached_v5_async_ready", v_async_ready));

        // End-to-end Engine::play_file_at manual same-format track switch on a SilentPaced BpStream
        // (zero DAC touch, exercises real prepare_for_switch + start_bp reuse + bring_up + bp.start).
        if let Some(ep) = bitperfect::resolve_endpoint(None) {
            let prep0 = bitperfect::prepare(&flac_48a, Duration::ZERO).unwrap();
            let src0 = prep0.source;
            let sample_buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let stereo_buf = spectrum::new_stereo_buf();
            if let Some(mut eng) = Engine::new(sample_buf.clone(), stereo_buf.clone()) {
                eng.bit_perfect = true;
                eng.bp_state.requested = true;
                let bp = bitperfect::BpStream::open_silent_paced(
                    ep,
                    src0,
                    bitperfect::PayloadPlan::Identity,
                    sample_buf,
                    stereo_buf,
                );
                bp.start(prep0).unwrap();
                eng.bp_audio_gen = bp.audio_generation();
                eng.bp = Some(bp);
                eng.bp_note_opened(bitperfect::state::MediaSource::pcm(src0));
                let ptr_before = eng.bp.as_ref().unwrap() as *const bitperfect::BpStream as usize;

                let mut v_reuse = Vec::new();
                for _ in 0..trials {
                    let t0 = Instant::now();
                    eng.play_file_at(&flac_48a, None, Opening::at(Duration::ZERO))
                        .expect("same-format manual switch should reuse open BpStream");
                    v_reuse.push(t0.elapsed().as_secs_f64() * 1e3);
                    let ptr_after = eng.bp.as_ref().unwrap() as *const bitperfect::BpStream as usize;
                    assert_eq!(ptr_before, ptr_after, "BpStream should be reused in place");
                }
                results.push(summarize("engine_manual_switch_same_fmt_reuse", v_reuse));
                eng.stop();
            }
        }
    }

    if let Ok(out) = std::env::var("MOOSIK_R3_ITEM2_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&results).unwrap()).unwrap();
        println!("R3_ITEM2_SAVED {out}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

// ---------------------------------------------------------------------------
// Item 1 Unit Tests (non-ignored, fast, zero hardware / zero visible windows)
// ---------------------------------------------------------------------------

#[test]
fn r3_item1_occlusion_rect_subtraction() {
    let target = IRect { l: 100, t: 100, r: 900, b: 700 };
    // Empty blocker list -> never covered.
    assert!(!rects_fully_covered(target, &[]));
    // Single maximized window covering target completely.
    assert!(rects_fully_covered(target, &[IRect { l: 0, t: 0, r: 1920, b: 1080 }]));
    // Two side-by-side windows covering left and right halves.
    assert!(rects_fully_covered(
        target,
        &[
            IRect { l: 0, t: 0, r: 500, b: 1080 },
            IRect { l: 500, t: 0, r: 1920, b: 1080 },
        ]
    ));
    // 1 px gap between two blockers -> NOT covered.
    assert!(!rects_fully_covered(
        target,
        &[
            IRect { l: 0, t: 0, r: 499, b: 1080 },
            IRect { l: 500, t: 0, r: 1920, b: 1080 },
        ]
    ));
    // Inset for rounded corners leaves edges uncovered if blocker matches target exactly.
    let floating = target.inset(8);
    assert!(!rects_fully_covered(target, &[floating]));
    // Empty target -> false.
    assert!(!rects_fully_covered(IRect { l: 10, t: 10, r: 10, b: 50 }, &[IRect { l: 0, t: 0, r: 100, b: 100 }]));
}

#[test]
fn r3_item1_doze_settles_and_paused_rumble_stays_idle() {
    use egui_kittest::Harness;

    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 820.0))
        .with_step_dt(1.0 / 60.0)
        .renderer(DiscardRenderer)
        .build_eframe(|cc| MoosikApp::new(cc));

    // Stopped + Listen + past DOZE_SECS + 3 s settle -> must NOT ask for continuous repaints!
    {
        let st = h.state_mut();
        st.appearance.visual.modern = true;
        st.appearance.visual.mode = shell::UiMode::Listen;
        st.play_state = PlayState::Stopped;
        st.volume = 0.5;
        st.refresh_hz = 60.0;
        st.shell.zoomies = Some(Instant::now() - Duration::from_secs(60));
        st.shell.set_last_input_for_test(Instant::now() - Duration::from_secs(610));
    }
    // Let initial 360 ms veil tween finish, then clear the first-time doze toast.
    let settle = Instant::now() + Duration::from_millis(500);
    while Instant::now() < settle {
        h.step();
        h.state_mut().shell.clear_found_toast_for_test();
        std::thread::sleep(Duration::from_millis(20));
    }
    for _ in 0..3 {
        h.step();
        h.state_mut().shell.clear_found_toast_for_test();
    }
    let delay = h
        .output()
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .map_or(Duration::MAX, |v| v.repaint_delay);
    assert!(
        delay >= Duration::from_secs(5),
        "post-settle doze should rest at 0 FPS, got repaint_delay={delay:?}"
    );

    // Paused + Analyze + stereo_panel with sub-bass frame -> rumble must NOT set ambient=true!
    {
        let st = h.state_mut();
        st.appearance.visual.mode = shell::UiMode::Analyze;
        st.appearance.visual.stereo_panel = true;
        st.play_state = PlayState::Paused;
        let p = PathBuf::from("dummy_paused.flac");
        st.playlist = vec![Track::load(p.clone())];
        st.current_index = Some(0);
        st.shell.set_sub_bass_rumble_for_test(p);
        st.shell.set_last_input_for_test(Instant::now());
    }
    for _ in 0..3 {
        h.step();
        h.state_mut().shell.clear_found_toast_for_test();
    }
    assert!(
        !h.state().shell.ambient,
        "paused stereo_panel rumble must not keep shell.ambient active"
    );
}

#[test]
fn r3_item1_occluded_analyze_throttles_to_housekeeping() {
    use egui_kittest::Harness;

    let mut h = Harness::builder()
        .with_size(egui::vec2(1280.0, 820.0))
        .with_step_dt(1.0 / 60.0)
        .renderer(DiscardRenderer)
        .build_eframe(|cc| MoosikApp::new(cc));

    {
        let st = h.state_mut();
        st.appearance.visual.modern = true;
        st.appearance.visual.mode = shell::UiMode::Analyze;
        st.appearance.visual.beat_pulse = true;
        st.play_state = PlayState::Playing;
        st.volume = 0.5;
        st.refresh_hz = 180.0;
        st.shell.zoomies = Some(Instant::now() - Duration::from_secs(60));
        st.occluded_override = Some(true);
    }
    for _ in 0..4 {
        // Feed active spectrum energy so `tuning_fork` sets `self.shell.ambient = true`.
        h.state_mut().spectrum_window.analyzer.magnitudes = vec![0.85; 64];
        h.step();
        h.state_mut().shell.clear_found_toast_for_test();
    }
    assert!(
        h.state().shell.ambient,
        "test setup expects Analyze playing mode to mark shell.ambient (tuning_fork)"
    );
    let delay = h
        .output()
        .viewport_output
        .get(&egui::ViewportId::ROOT)
        .map_or(Duration::MAX, |v| v.repaint_delay);
    assert!(
        delay >= Duration::from_millis(200),
        "occluded Analyze mode must throttle to ~250 ms housekeeping (not 0 ns spin), got {delay:?}"
    );
}

#[test]
fn r3_item1_headline_matches_presentation() {
    let mut st = bitperfect::state::OutputSessionState::default();
    assert_eq!(st.headline(), st.presentation().headline);
    st.requested = true;
    assert_eq!(st.headline(), st.presentation().headline);
    st.begin_open();
    assert_eq!(st.headline(), st.presentation().headline);
    st.stopped();
    assert_eq!(st.headline(), st.presentation().headline);
}

// ---------------------------------------------------------------------------
// Item 2 Unit Tests (non-ignored, fast, zero hardware / zero visible windows)
// ---------------------------------------------------------------------------

fn write_test_wav_16bit_stereo(path: &Path, sample_rate: u32, frames: usize) {
    let ch = 2u16;
    let bps = 16u16;
    let data_bytes = (frames * ch as usize * 2) as u32;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    buf.extend_from_slice(b"WAVEfmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&ch.to_le_bytes());
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&(sample_rate * ch as u32 * 2).to_le_bytes());
    buf.extend_from_slice(&(ch * 2).to_le_bytes());
    buf.extend_from_slice(&bps.to_le_bytes());
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..frames {
        let s = ((i as f32 * 0.05).sin() * 12_000.0) as i16;
        buf.extend_from_slice(&s.to_le_bytes());
        buf.extend_from_slice(&(-s).to_le_bytes());
    }
    std::fs::write(path, buf).unwrap();
}

#[test]
fn r3_item2_bp_start_primed_frames_immediately_available() {
    let dir = std::env::temp_dir().join(format!("moosik_r3_primed_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let wav = dir.join("tone_48k.wav");
    write_test_wav_16bit_stereo(&wav, 48_000, 48_000);

    let prep = bitperfect::prepare(&wav, Duration::ZERO).unwrap();
    let src = prep.source;
    let sample_buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let stereo_buf = spectrum::new_stereo_buf();
    let bp = bitperfect::BpStream::open_silent_paced(
        bitperfect::state::EndpointIdentity::from_name("UnitTest Silent"),
        src,
        bitperfect::PayloadPlan::Identity,
        sample_buf,
        stereo_buf,
    );
    bp.start(prep).unwrap();
    // Without waiting for bp-decode thread scheduling, primed frames are ALREADY in the ring!
    let got = bp.pop_one_for_latency_test(64);
    assert_eq!(got, 64, "prep.primed should be synchronously pre-pushed into the ring");
    drop(bp);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r3_item2_walk_ladder_with_last_flags_only_final_rung() {
    let mut seen = Vec::new();
    let res: Result<(), bitperfect::OpenError> = bitperfect::walk_ladder_with_last(
        bitperfect::format::PcmKind::Float32,
        bitperfect::state::OutputPolicy::PreferExact,
        |plan, is_last| {
            seen.push((plan, is_last));
            Err(bitperfect::OpenError::device_format("refused"))
        },
    );
    assert!(res.is_err());
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0], (bitperfect::PayloadPlan::Identity, false));
    assert_eq!(seen[1], (bitperfect::PayloadPlan::Q31, true));
}

#[test]
fn r3_item2_play_file_at_reuses_compatible_bp_and_releases_on_mismatch() {
    let Some(ep) = bitperfect::resolve_endpoint(None) else { return };
    let dir = std::env::temp_dir().join(format!("moosik_r3_reuse_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let wav_a = dir.join("a_48k.wav");
    let wav_b = dir.join("b_48k.wav");
    write_test_wav_16bit_stereo(&wav_a, 48_000, 24_000);
    write_test_wav_16bit_stereo(&wav_b, 48_000, 24_000);

    let sample_buf = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let stereo_buf = spectrum::new_stereo_buf();
    let Some(mut eng) = Engine::new(sample_buf.clone(), stereo_buf.clone()) else {
        let _ = std::fs::remove_dir_all(&dir);
        return;
    };
    eng.bit_perfect = true;
    eng.bp_state.requested = true;
    let prep_a = bitperfect::prepare(&wav_a, Duration::ZERO).unwrap();
    let src_a = prep_a.source;
    let bp = bitperfect::BpStream::open_silent_paced(
        ep,
        src_a,
        bitperfect::PayloadPlan::Identity,
        sample_buf,
        stereo_buf,
    );
    bp.start(prep_a).unwrap();
    eng.bp_audio_gen = bp.audio_generation();
    eng.bp = Some(bp);
    eng.bp_note_opened(bitperfect::state::MediaSource::pcm(src_a));
    let id_before = eng.bp.as_ref().unwrap() as *const bitperfect::BpStream as usize;

    // 1. Compatible manual switch -> reuses the exact same BpStream without reopening DAC.
    eng.play_file_at(&wav_b, None, Opening::at(Duration::ZERO))
        .expect("compatible manual switch must reuse open BpStream");
    let id_after = eng.bp.as_ref().unwrap() as *const bitperfect::BpStream as usize;
    assert_eq!(id_before, id_after, "same-format switch must keep the open BpStream");

    // 2. Incompatible target device (nonexistent -> safe, zero hardware open) -> releases old BpStream cleanly.
    eng.bp_device = Some("__nonexistent_r3_test_device__".into());
    let err = eng.play_file_at(&wav_a, None, Opening::at(Duration::ZERO));
    assert!(err.is_err(), "nonexistent device must fail cleanly");
    assert!(eng.bp.is_none(), "old BpStream must be released when reuse is false");

    eng.stop();
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn r3_item2_async_cache_load_installs_and_discards_stale() {
    let dir = std::env::temp_dir().join(format!("moosik_r3_asynccache_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let cache_dir = dir.join("cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let wav_a = dir.join("a.wav");
    let wav_b = dir.join("b.wav");
    write_test_wav_16bit_stereo(&wav_a, 48_000, 48_000);
    write_test_wav_16bit_stereo(&wav_b, 48_000, 48_000);

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    let codes = vec![32_768u16; 128 * 1024];
    let frames_seed = spectrum::cache::PreFrames::from_v4_codes(codes, 128, 1024);

    let mut win = spectrum::SpectrumWindow::new_fresh_profile();
    win.analyzer.cache_dir_override = Some(cache_dir.clone());
    win.bar_mapping = spectrum::BarMappingMode::Superlet;
    win.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
    win.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
    win.analyzer.aslt_cfg = aslt_cfg;
    win.analyzer.sample_rate = 48_000;
    let settings_a = win.analyzer.effective_settings(&wav_a);
    spectrum::seed_generation(&cache_dir, &settings_a, 48_000, &frames_seed, None);

    // Enable async cache load: on_play_live returns before installing, then tick() installs exact 128 rows.
    win.analyzer.async_cache_load = true;
    win.on_play_live(&wav_a, 48_000, Some(48_000));
    let t0 = Instant::now();
    while win.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(3) {
        win.tick(0.0, false);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(win.analyzer.pre_frames.len(), 128, "async cache load must install seeded frames");

    // Trigger another async load for wav_a, then immediately abort before polling -> must NOT install!
    win.clear_current_path_for_test();
    win.analyzer.clear_pre_frames();
    win.on_play_live(&wav_a, 48_000, Some(48_000));
    win.analyzer.abort_preprocess();
    std::thread::sleep(Duration::from_millis(50));
    win.tick(0.0, false);
    assert!(win.analyzer.pre_frames.is_empty(), "aborted async cache load must be discarded");

    let _ = std::fs::remove_dir_all(&dir);
}
