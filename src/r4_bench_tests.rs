//! Round 4 (Gemini brief) headless release measurement harnesses:
//! - Item 1: Steady-state memory breakdown across 3 songs (4-min FLAC HP stereo,
//!   YouTube + 1080p video, 7-min FLAC HP stereo) and all 7 memory categories.
//! - Item 2: Cold start timing breakdown (launch -> first frame -> library usable
//!   -> first song playable) against a read-only copy of the owner's ~/.moosik profile.

use super::*;
use std::path::Path;
use std::time::{Duration, Instant};

pub(crate) const R4_FIXTURES: &str =
    r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r4_fixtures";

struct DiscardRenderer;

impl egui_kittest::TestRenderer for DiscardRenderer {
    fn handle_delta(&mut self, _delta: &egui::TexturesDelta) {}

    fn render(
        &mut self,
        _ctx: &egui::Context,
        _output: &egui::FullOutput,
    ) -> Result<image::RgbaImage, String> {
        Err("DiscardRenderer does not produce pixels".into())
    }
}

#[cfg(windows)]
pub(crate) mod mem_probe {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCountersEx {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
        PrivateUsage: usize,
    }

    #[link(name = "psapi")]
    unsafe extern "system" {
        fn GetProcessMemoryInfo(
            process: isize,
            ppsmemcounters: *mut ProcessMemoryCountersEx,
            cb: u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessHandleCount(process: isize, count: *mut u32) -> i32;
    }

    #[repr(C)]
    #[allow(non_snake_case)]
    struct ThreadEntry32 {
        dwSize: u32,
        cntUsage: u32,
        th32ThreadID: u32,
        th32OwnerProcessID: u32,
        tpBasePri: i32,
        tpDeltaPri: i32,
        dwFlags: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateToolhelp32Snapshot(flags: u32, pid: u32) -> isize;
        fn Thread32First(snap: isize, te: *mut ThreadEntry32) -> i32;
        fn Thread32Next(snap: isize, te: *mut ThreadEntry32) -> i32;
        fn CloseHandle(h: isize) -> i32;
    }

    pub fn snapshot() -> (f64, f64, f64, u32, usize) {
        unsafe {
            let proc = GetCurrentProcess();
            let mut pmc: ProcessMemoryCountersEx = std::mem::zeroed();
            pmc.cb = std::mem::size_of::<ProcessMemoryCountersEx>() as u32;
            let _ = GetProcessMemoryInfo(proc, &mut pmc, pmc.cb);
            let mut hnd = 0u32;
            let _ = GetProcessHandleCount(proc, &mut hnd);
            let pid = std::process::id();
            let mut threads = 0usize;
            let snap = CreateToolhelp32Snapshot(0x0000_0004, 0);
            if snap != -1 && snap != 0 {
                let mut te: ThreadEntry32 = std::mem::zeroed();
                te.dwSize = std::mem::size_of::<ThreadEntry32>() as u32;
                if Thread32First(snap, &mut te) != 0 {
                    loop {
                        if te.th32OwnerProcessID == pid {
                            threads += 1;
                        }
                        if Thread32Next(snap, &mut te) == 0 {
                            break;
                        }
                    }
                }
                CloseHandle(snap);
            }
            (
                pmc.WorkingSetSize as f64 / (1024.0 * 1024.0),
                pmc.PrivateUsage as f64 / (1024.0 * 1024.0),
                pmc.PeakWorkingSetSize as f64 / (1024.0 * 1024.0),
                hnd,
                threads,
            )
        }
    }
}

pub(crate) fn copy_dir_recursive(src: &Path, dst: &Path) {
    let _ = std::fs::create_dir_all(dst);
    let Ok(rd) = std::fs::read_dir(src) else { return };
    for entry in rd.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().to_ascii_lowercase().contains("cookie") {
            continue;
        }
        let p = entry.path();
        let out = dst.join(name);
        if p.is_dir() {
            copy_dir_recursive(&p, &out);
        } else {
            let _ = std::fs::copy(&p, &out);
        }
    }
}

/// Deterministic realistic 12-bit Superlet-like PreFrames (with smooth spectral decay + modulation)
/// at exact duration * 180 fps × 1024 bars. Optionally applies YouTube light-format coarsening.
fn synthetic_preframes(frames: usize, bars: usize, seed: u32, coarse_shift: u8) -> spectrum::cache::PreFrames {
    let total = frames * bars;
    let mut codes = Vec::with_capacity(total);
    for f in 0..frames {
        let env = ((f as f32 * 0.017 + seed as f32).sin() * 0.3 + 0.7) * 2800.0;
        let phase = (f.wrapping_mul(2654435761) ^ (seed as usize).wrapping_mul(374761393)) as u32;
        for b in 0..bars {
            let decay = 1.0 - (b as f32 / bars as f32) * 0.75;
            let ripple = (((phase.wrapping_add((b as u32).wrapping_mul(668265263))) >> 22) & 0x1FF) as f32;
            let raw = ((env * decay + ripple).clamp(0.0, 4095.0)) as u16;
            codes.push(raw);
        }
    }
    let mut pf = spectrum::cache::PreFrames::from_v4_codes(codes, frames, bars);
    if coarse_shift > 0 {
        pf.coarsen(coarse_shift);
    }
    pf
}

pub(crate) fn seed_hp_stereo_cache(
    cache_dir: &Path,
    song: &Path,
    sample_rate: u32,
    duration_secs: f64,
    aslt_cfg: &spectrum::aslt::AsltConfig,
    is_youtube_light: bool,
) {
    let frames = (duration_secs * 180.0).round() as usize;
    let bars = 1024usize;
    let (m_sh, c_sh) = if is_youtube_light { (6u8, 7u8) } else { (0u8, 0u8) };
    let mix = synthetic_preframes(frames, bars, 11, m_sh);
    let left = synthetic_preframes(frames, bars, 23, c_sh);
    let right = synthetic_preframes(frames, bars, 37, c_sh);
    let pair = spectrum::stereo::Stereo::new(left, right).expect("stereo pair");

    let mut win_seed = spectrum::SpectrumWindow::new_fresh_profile();
    win_seed.analyzer.cache_dir_override = Some(cache_dir.to_path_buf());
    win_seed.bar_mapping = spectrum::BarMappingMode::Superlet;
    win_seed.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
    win_seed.analyzer.aslt_preset = None;
    win_seed.analyzer.aslt_cfg = aslt_cfg.clone();
    win_seed.analyzer.set_hp_enabled(true);
    win_seed.analyzer.pre_stereo_enabled = true;
    win_seed.analyzer.pre_fps = 180.0;
    win_seed.analyzer.sample_rate = sample_rate;
    let settings = win_seed.analyzer.effective_settings(song);
    spectrum::seed_generation(cache_dir, &settings, sample_rate, &mix, Some(&pair));
}

pub(crate) fn attach_silent_bp_r4(app: &mut MoosikApp, idx: usize) {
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
    let endpoint = bitperfect::state::EndpointIdentity::from_name("R4 SilentPaced DAC");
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
        e.bp = Some(bp);
        e.bp_base = Duration::ZERO;
        e.bp_played_at_track_start = Duration::ZERO;
        e.current_duration = dur;
        e.last_sample_rate = sr;
        e.bp_note_opened(bitperfect::state::MediaSource::pcm(source));
    }
    app.current_index = Some(idx);
    app.play_state = PlayState::Playing;
    app.spectrum_window.on_play_live(&path, sr, Some(sr));
}

#[derive(serde::Serialize)]
pub(crate) struct MemSample {
    pub(crate) stage: String,
    pub(crate) ws_mb: f64,
    pub(crate) priv_mb: f64,
    pub(crate) peak_ws_mb: f64,
    pub(crate) handles: u32,
    pub(crate) threads: usize,
    pub(crate) mix_plane_mb: f64,
    pub(crate) lr_plane_mb: f64,
    pub(crate) wt_cpu_mb: f64,
    pub(crate) wt_gpu_mb: f64,
    pub(crate) spec_buf_mb: f64,
    pub(crate) spec_tex_mb: f64,
    pub(crate) fft_scratch_mb: f64,
    pub(crate) art_count: usize,
    pub(crate) art_tex_mb: f64,
    pub(crate) vid_cpu_mb: f64,
    pub(crate) vid_tex_mb: f64,
    pub(crate) lib_songs: usize,
    pub(crate) lib_meta_mb: f64,
    pub(crate) playlist_meta_mb: f64,
    pub(crate) chords_loaded: bool,
}

fn mb(b: usize) -> f64 {
    b as f64 / (1024.0 * 1024.0)
}

fn playlist_heap_bytes(list: &[Track]) -> usize {
    list.iter()
        .map(|t| {
            std::mem::size_of::<Track>()
                + t.path.as_os_str().len()
                + t.title.capacity()
                + t.artist.capacity()
                + t.album.capacity()
                + t.genre.as_ref().map_or(0, String::capacity)
        })
        .sum()
}

pub(crate) fn record_sample(stage: &str, app: Option<&MoosikApp>) -> MemSample {
    let (ws_mb, priv_mb, peak_ws_mb, handles, threads) = mem_probe::snapshot();
    let (spec, art_count, art_tex, lib_songs, lib_bytes, vid_cpu, vid_tex, chords_loaded, pl_bytes) =
        if let Some(a) = app {
            let s = a.spectrum_window.memory_breakdown_for_test();
            let (ac, at) = a.art_cache.memory_breakdown_for_test();
            let (ls, lb, vc, vt, cl) = a.shell.memory_breakdown_for_test();
            let pb = playlist_heap_bytes(&a.playlist);
            (s, ac, at, ls, lb, vc, vt, cl, pb)
        } else {
            (spectrum::SpectrumMemBreakdown::default(), 0, 0, 0, 0, 0, 0, false, 0)
        };
    let s = MemSample {
        stage: stage.to_string(),
        ws_mb,
        priv_mb,
        peak_ws_mb,
        handles,
        threads,
        mix_plane_mb: mb(spec.mix_plane_bytes),
        lr_plane_mb: mb(spec.lr_plane_bytes),
        wt_cpu_mb: mb(spec.wt_cpu_bytes),
        wt_gpu_mb: mb(spec.wt_gpu_bytes),
        spec_buf_mb: mb(spec.spectrogram_buf_bytes + spec.waterfall_buf_bytes),
        spec_tex_mb: mb(spec.spectrogram_tex_bytes + spec.waterfall_tex_bytes),
        fft_scratch_mb: mb(spec.fft_scratch_bytes + spec.waveform_bytes),
        art_count,
        art_tex_mb: mb(art_tex),
        vid_cpu_mb: mb(vid_cpu),
        vid_tex_mb: mb(vid_tex),
        lib_songs,
        lib_meta_mb: mb(lib_bytes),
        playlist_meta_mb: mb(pl_bytes),
        chords_loaded,
    };
    println!(
        "R4_MEM [{:<28}] WS={:6.1}MB Priv={:6.1}MB Hnd={:4} Thr={:2} | mix={:5.1} lr={:5.1} wt={:5.1}/{:4.1} spec={:4.2} fft={:4.2} art={:4.2}({:2}) vid={:5.1}/{:4.1} lib={:4.2}({:3})",
        s.stage,
        s.ws_mb,
        s.priv_mb,
        s.handles,
        s.threads,
        s.mix_plane_mb,
        s.lr_plane_mb,
        s.wt_cpu_mb,
        s.wt_gpu_mb,
        s.spec_buf_mb + s.spec_tex_mb,
        s.fft_scratch_mb,
        s.art_tex_mb,
        s.art_count,
        s.vid_cpu_mb,
        s.vid_tex_mb,
        s.lib_meta_mb + s.playlist_meta_mb,
        s.lib_songs,
    );
    s
}

#[test]
#[ignore = "Round 4 Item 1 steady-state memory breakdown across 3 songs"]
#[cfg(windows)]
fn r4_item1_memory_breakdown() {
    use egui_kittest::Harness;

    let mut samples = Vec::new();
    samples.push(record_sample("M0_bare_process", None));

    // Stage 1: measure CJK font load delta directly before MoosikApp::new
    let cjk = cjk_fallbacks_cached();
    let cjk_bytes: usize = cjk.iter().map(|(_, d)| d.font.len()).sum();
    println!("R4_MEM_NOTE cjk_fonts_count={} total_font_bytes={:.2} MB", cjk.len(), mb(cjk_bytes));
    samples.push(record_sample("M1_cjk_fonts_loaded", None));

    // Populate isolated test moosik_dir with read-only copy of owner profile (no cookies!)
    let m = moosik_dir();
    let _ = std::fs::remove_dir_all(&m);
    copy_dir_recursive(&Path::new(R4_FIXTURES).join("moosik_profile"), &m);

    let songs_dir = Path::new(R4_FIXTURES).join("songs");
    let song1_4m = songs_dir.join("song1_4min.flac");
    let song2_yt = songs_dir.join("RkcI7ase0H0.webm");
    let song3_7m = songs_dir.join("song3_7min.flac");

    // Keep owner's realistic library.json/stats/q31/etc., set playlist to our 3 target songs + volume 0
    std::fs::write(
        m.join("last_playlist.json"),
        serde_json::to_string(&[&song1_4m, &song2_yt, &song3_7m]).unwrap(),
    )
    .unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"Sequential"}"#).unwrap();
    let mut app_cfg = load_appearance(&m);
    app_cfg.visual.modern = true;
    app_cfg.visual.mode = shell::UiMode::Listen;
    app_cfg.visual.match_refresh = true;
    app_cfg.video_listen = true;
    app_cfg.video_spectrum = true;
    app_cfg.lyrics_auto = false;
    save_appearance(&m, &app_cfg);

    // Seed realistic HP stereo caches for all 3 songs in isolated cache dir
    let cache_dir = m.join("r4_mem_cache");
    let _ = std::fs::create_dir_all(&cache_dir);
    let hp_cfg = spectrum::aslt::AsltConfig {
        q_ratio: 2.0,
        max_window_s: 0.25,
        n_wavelets: 9,
        spread: 0.5,
        scale: spectrum::freq_scale::FreqScale::Blend(0.5),
    };
    seed_hp_stereo_cache(&cache_dir, &song1_4m, 44_100, 241.3, &hp_cfg, false);
    seed_hp_stereo_cache(&cache_dir, &song2_yt, 48_000, 242.7, &hp_cfg, true);
    seed_hp_stereo_cache(&cache_dir, &song3_7m, 44_100, 442.9, &hp_cfg, false);

    let use_wgpu = std::env::var("MOOSIK_R4_RENDER")
        .map(|s| s.eq_ignore_ascii_case("wgpu"))
        .unwrap_or(false);

    let mut builder = Harness::builder()
        .with_size(egui::vec2(1300.0, 860.0))
        .with_step_dt(1.0 / 60.0);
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
        st.spectrum_window.analyzer.aslt_preset = None;
        st.spectrum_window.analyzer.aslt_cfg = hp_cfg;
        st.spectrum_window.analyzer.set_hp_enabled(true);
        st.spectrum_window.analyzer.pre_stereo_enabled = true;
        st.spectrum_window.analyzer.pre_fps = 180.0;
        st.spectrum_window.max_fps = 180.0;
        st.refresh_hz = 180.0;
        st.appearance.lyrics_auto = false;
        st.occluded_override = Some(false);
    }
    samples.push(record_sample("M2_app_created", Some(h.state())));

    let clock = Instant::now();
    let step_n = |h: &mut Harness<'_, MoosikApp>, n: usize, sleep_ms: u64| {
        for _ in 0..n {
            h.input_mut().time = Some(clock.elapsed().as_secs_f64() + 1.0);
            h.step();
            if use_wgpu {
                let _ = h.render();
            }
            if sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
    };

    // Frame 1..5: builds egui FontAtlas + loads library.json (573 songs + albums)
    step_n(&mut h, 5, 20);
    samples.push(record_sample("M3_frame1_atlas_and_lib", Some(h.state())));

    // Stage 4: measure startup gpu_calib::warm() (in Commit 2, skips Vulkan/wgpu init
    // when gpu_calibration_v2.json is already cached on disk; falls back to GpuFft::describe otherwise).
    let t_gpu = Instant::now();
    let deferred = spectrum::gpu_calib::warm_startup_for_test();
    let gpu_name = if deferred {
        Some("deferred (cached gpu_calibration_v2.json)".to_string())
    } else {
        spectrum::gpu::GpuFft::describe()
    };
    println!(
        "R4_MEM_NOTE gpu_warm_deferred={deferred} gpu_describe={:?} elapsed={:.2} ms",
        gpu_name,
        t_gpu.elapsed().as_secs_f64() * 1e3
    );
    samples.push(record_sample("M4_after_gpu_describe_vk", Some(h.state())));

    // Helper to wait for async cache load and optional L/R sidecar load
    let wait_mix = |h: &mut Harness<'_, MoosikApp>| {
        let t0 = Instant::now();
        while h.state().spectrum_window.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(5) {
            step_n(h, 2, 15);
        }
        step_n(h, 4, 15);
    };
    let wait_lr = |h: &mut Harness<'_, MoosikApp>| {
        let t0 = Instant::now();
        while !h.state().spectrum_window.analyzer.pre_channels_resident() && t0.elapsed() < Duration::from_secs(5) {
            step_n(h, 2, 15);
        }
        step_n(h, 4, 15);
    };
    let wait_wt = |h: &mut Harness<'_, MoosikApp>| {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(4) {
            step_n(h, 2, 20);
            if h.state().spectrum_window.whole_track.usage.cpu_bytes > 0
                && !h.state().spectrum_window.whole_track.has_pending_work()
            {
                break;
            }
        }
        step_n(h, 4, 15);
    };

    // === SONG 1: 4-minute local FLAC (HP stereo) ===
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    h.state_mut().spectrum_window.channel_view = spectrum::channels::ChannelView::Mix;
    h.state_mut().spectrum_window.whole_track.close();
    attach_silent_bp_r4(h.state_mut(), 0);
    wait_mix(&mut h);
    samples.push(record_sample("S1_4min_listen", Some(h.state())));

    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    step_n(&mut h, 6, 15);
    samples.push(record_sample("S1_4min_analyze_mix", Some(h.state())));

    h.state_mut().spectrum_window.channel_view = spectrum::channels::ChannelView::Split;
    wait_lr(&mut h);
    samples.push(record_sample("S1_4min_analyze_split_lr", Some(h.state())));

    h.state_mut().spectrum_window.whole_track.open = true;
    h.state_mut().spectrum_window.whole_track.plane = spectrum::wholetrack_ui::Plane::Mix;
    wait_wt(&mut h);
    samples.push(record_sample("S1_4min_wholetrack_mix", Some(h.state())));

    h.state_mut().spectrum_window.whole_track.plane = spectrum::wholetrack_ui::Plane::Split;
    wait_wt(&mut h);
    samples.push(record_sample("S1_4min_wholetrack_split", Some(h.state())));

    h.state_mut().spectrum_window.whole_track.close();
    h.state_mut().spectrum_window.channel_view = spectrum::channels::ChannelView::Mix;
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    step_n(&mut h, 6, 15);
    samples.push(record_sample("S1_4min_back_to_listen", Some(h.state())));

    // === SONG 2: YouTube song with 1080p HW video ===
    attach_silent_bp_r4(h.state_mut(), 1);
    wait_mix(&mut h);
    // Warm up Media Foundation decoder so 1080p video frames flow
    step_n(&mut h, 35, 30);
    samples.push(record_sample("S2_yt_vid_listen", Some(h.state())));

    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    h.state_mut().spectrum_window.channel_view = spectrum::channels::ChannelView::Split;
    wait_lr(&mut h);
    step_n(&mut h, 10, 25);
    samples.push(record_sample("S2_yt_vid_analyze_lr", Some(h.state())));

    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    h.state_mut().spectrum_window.channel_view = spectrum::channels::ChannelView::Mix;
    h.state_mut().toggle_play_pause();
    step_n(&mut h, 15, 25);
    samples.push(record_sample("S2_yt_vid_paused", Some(h.state())));

    // === SONG 3: 7-minute local FLAC (HP stereo + cover art) ===
    h.state_mut().appearance.visual.mode = shell::UiMode::Listen;
    attach_silent_bp_r4(h.state_mut(), 2);
    wait_mix(&mut h);
    step_n(&mut h, 15, 25); // allow cover art worker to upload
    samples.push(record_sample("S3_7min_listen", Some(h.state())));

    h.state_mut().appearance.visual.mode = shell::UiMode::Analyze;
    step_n(&mut h, 6, 15);
    samples.push(record_sample("S3_7min_analyze_mix", Some(h.state())));

    h.state_mut().spectrum_window.channel_view = spectrum::channels::ChannelView::Split;
    wait_lr(&mut h);
    samples.push(record_sample("S3_7min_analyze_split_lr", Some(h.state())));

    h.state_mut().spectrum_window.whole_track.open = true;
    h.state_mut().spectrum_window.whole_track.plane = spectrum::wholetrack_ui::Plane::Split;
    wait_wt(&mut h);
    samples.push(record_sample("S3_7min_wholetrack_split", Some(h.state())));

    h.state_mut().spectrum_window.whole_track.close();
    h.state_mut().stop();
    h.state_mut().current_index = None;
    step_n(&mut h, 10, 20);
    samples.push(record_sample("S4_stopped_idle", Some(h.state())));

    if let Ok(out) = std::env::var("MOOSIK_R4_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&samples).unwrap()).unwrap();
        println!("R4_MEM_SAVED {out}");
    }
}

#[test]
fn r4_item1_compact_preframes_and_mmap_fonts_bit_identical() {
    // 1. Verify Packed12 (12-bit FLAC) and Packed8 (coarse YouTube shift 6/7)
    //    produce bit-identical codes, v4/v5 round-trip, and Pyramid/Level maxima.
    for &(frames, bars) in &[(137usize, 1024usize), (29, 37), (64, 128)] {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let raw: Vec<u16> = (0..frames * bars)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 52) as u16) & 4095
            })
            .collect();
        let pf12 = spectrum::cache::PreFrames::from_v4_codes(raw.clone(), frames, bars);
        let cells = frames * bars;
        assert_eq!(pf12.payload_bytes(), cells + cells.div_ceil(2));
        for f in 0..frames {
            let row = pf12.row(f).unwrap();
            assert_eq!(&row[..], &raw[f * bars..(f + 1) * bars]);
            let mut buf = vec![0u16; bars];
            assert!(pf12.read_row_into(f, &mut buf));
            assert_eq!(buf, raw[f * bars..(f + 1) * bars]);
        }
        // v4 encode + decode round-trip must be bit-identical
        let v4_bytes = pf12.to_v4();
        let back_v4 = spectrum::cache::decode_with(
            &v4_bytes,
            bars,
            spectrum::MAX_BAR_COUNT,
            spectrum::cache::Limits::default(),
        )
        .unwrap();
        assert_eq!(pf12, back_v4);

        // Coarse YouTube shift 6 -> Packed8 (1.0 B/cell, -50% vs u16)
        let mut pf8 = pf12.clone();
        pf8.coarsen(6);
        assert_eq!(pf8.payload_bytes(), cells);
        for f in 0..frames {
            let row = pf8.row(f).unwrap();
            for (b, &got) in row.iter().enumerate() {
                let want = spectrum::cache::coarse_code(raw[f * bars + b], 6);
                assert_eq!(got, want, "coarse shift 6 mismatch at ({f},{b})");
            }
        }
        // v5 round-trip on Packed8 must stay Packed8 and bit-identical
        let v5_bytes = pf8.to_v5_with(&[], None).unwrap();
        let back_v5 = spectrum::cache::decode_with(
            &v5_bytes,
            bars,
            spectrum::MAX_BAR_COUNT,
            spectrum::cache::Limits::default(),
        )
        .unwrap();
        assert_eq!(back_v5.payload_bytes(), cells);
        assert_eq!(pf8, back_v5);

        // Pyramid on Packed12 and Packed8 must match exact brute-force column maxima
        let no = std::sync::atomic::AtomicBool::new(false);
        let pyr12 = spectrum::wholetrack::Pyramid::build(&pf12, bars, &no).unwrap();
        let pyr8 = spectrum::wholetrack::Pyramid::build(&pf8, bars, &no).unwrap();
        assert!(pyr8.bytes() < pyr12.bytes(), "Packed8 pyramid should be smaller than Packed12");
        let mut a = vec![0u16; bars];
        let mut b = vec![0u16; bars];
        spectrum::wholetrack::column_max(&pf12, (3, frames.min(57)), &mut a);
        pyr12.column_max(&pf12, (3, frames.min(57)), &mut b);
        assert_eq!(a, b);
        spectrum::wholetrack::column_max(&pf8, (3, frames.min(57)), &mut a);
        pyr8.column_max(&pf8, (3, frames.min(57)), &mut b);
        assert_eq!(a, b);
    }

    // 2. Verify Windows fixed-drive read-only mmap returns exact same bytes as std::fs::read.
    #[cfg(windows)]
    {
        let mut mapped_any = false;
        for &(_, paths) in CJK_SCRIPTS {
            for p in paths {
                let path = Path::new(p);
                if path.is_file() {
                    let mapped = mmap_fixed_drive_static(path)
                        .expect("expected Windows system font on fixed drive to mmap cleanly");
                    let disk = std::fs::read(path).unwrap();
                    assert_eq!(mapped.len(), disk.len(), "font size mismatch for {p}");
                    assert_eq!(mapped, disk.as_slice(), "font bytes mismatch for {p}");
                    mapped_any = true;
                    break;
                }
            }
        }
        assert!(mapped_any, "expected at least one Windows CJK font on this machine");
    }
}

#[derive(serde::Serialize)]
struct ColdStat {
    name: String,
    n: usize,
    first_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    min_ms: f64,
    max_ms: f64,
}

fn summarize_cold(name: &str, v: Vec<f64>) -> ColdStat {
    let first_ms = v[0];
    let mut s = v;
    s.sort_by(f64::total_cmp);
    let n = s.len();
    let med = s[n / 2];
    let p95 = s[((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1)];
    let st = ColdStat {
        name: name.to_string(),
        n,
        first_ms,
        median_ms: med,
        p95_ms: p95,
        min_ms: s[0],
        max_ms: s[n - 1],
    };
    println!(
        "R4_COLD [{:<38}] first={:7.2}ms | med={:7.2}ms | p95={:7.2}ms | min={:7.2}ms max={:7.2}ms (n={n})",
        st.name, st.first_ms, st.median_ms, st.p95_ms, st.min_ms, st.max_ms
    );
    st
}

#[test]
#[ignore = "Round 4 Item 2 cold start timing breakdown on read-only copy of ~/.moosik"]
#[cfg(windows)]
fn r4_item2_cold_start() {
    use egui_kittest::Harness;

    let m = moosik_dir();
    let _ = std::fs::remove_dir_all(&m);
    copy_dir_recursive(&Path::new(R4_FIXTURES).join("moosik_profile"), &m);
    // Keep volume 0.0 so zero sound can ever occur.
    std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"Sequential"}"#).unwrap();

    let trials = 5usize;
    let mut stats = Vec::new();

    // 1. Icon PNG decode
    {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap();
            std::hint::black_box(icon.width);
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_icon_png_decode", v));
    }

    // 2. load_appearance
    {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let a = load_appearance(&m);
            std::hint::black_box(a.ui_scale);
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_load_appearance", v));
    }

    // 3. CJK fonts fresh read (cold process reads 61.13 MiB from C:\Windows\Fonts)
    {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let fd = build_font_definitions(None, true);
            std::hint::black_box(fd.font_data.len());
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_fonts_fresh_build_61mb", v));
    }

    // 4. Q31Cache::load (12 cached verdicts from owner's q31_verdicts.json)
    {
        let mut v = Vec::new();
        let mut count = 0usize;
        for _ in 0..trials {
            let t0 = Instant::now();
            let c = bitperfect::q31::Q31Cache::load(&m);
            count = c.len();
            std::hint::black_box(count);
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("R4_COLD_NOTE q31_verdicts_count={count}");
        stats.push(summarize_cold("step_q31_cache_load_12", v));
    }

    // 5. SpectrumWindow::new() (incl. EqPresetLibrary::load + spectrum.json + 65536/16384 FFT plans)
    {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let w = spectrum::SpectrumWindow::new();
            std::hint::black_box(w.bar_count);
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_spectrum_window_new", v));
    }

    // 6. last_playlist.json load (106 tracks parallel Track::load via lofty!)
    {
        let mut v = Vec::new();
        let mut n_tracks = 0usize;
        for _ in 0..trials {
            let t0 = Instant::now();
            let saved = load_last_playlist();
            n_tracks = saved.len();
            let playlist: Vec<Track> = if saved.len() >= 8 {
                use rayon::prelude::*;
                saved.into_par_iter().map(Track::load).collect()
            } else {
                saved.into_iter().map(Track::load).collect()
            };
            std::hint::black_box(playlist.len());
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("R4_COLD_NOTE last_playlist_count={n_tracks}");
        stats.push(summarize_cold("step_last_playlist_106_track_load", v));
    }

    // 6b. Hydrated startup last_playlist (library.json + 1 active Track::load)
    {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let saved = load_last_playlist();
            let init_lib = library::load(&m);
            let (playlist, to_hydrate) = hydrate_startup_playlist(saved, &init_lib, Some(0));
            std::hint::black_box((playlist.len(), to_hydrate.len()));
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_last_playlist_106_hydrated", v));
    }

    // 7. PlayStats::load + Bookmarks::load + Scrobbler::new
    {
        let mut v = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let ps = PlayStats::load(&m);
            let bm = Bookmarks::load(&m);
            let sc = scrobble::Scrobbler::new(&m);
            std::hint::black_box((ps.plays.len(), bm.marks.len(), sc.sent));
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_stats_bookmarks_scrobble", v));
    }

    // 8. library::load (573 songs) + library::albums
    {
        let mut v = Vec::new();
        let mut n_songs = 0usize;
        let mut n_albums = 0usize;
        for _ in 0..trials {
            let t0 = Instant::now();
            let l = library::load(&m);
            let al = library::albums(&l);
            n_songs = l.songs.len();
            n_albums = al.len();
            std::hint::black_box((n_songs, n_albums));
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        println!("R4_COLD_NOTE library_songs={n_songs} albums={n_albums}");
        stats.push(summarize_cold("step_library_load_573_and_albums", v));
    }

    // 9. Store::open on owner's 421-file cache/v2 copy + list_heads scan
    {
        let mut v_open = Vec::new();
        let mut v_heads = Vec::new();
        let v2_dir = m.join("cache").join("v2");
        let first_song = load_last_playlist().into_iter().next().unwrap_or_else(|| {
            Path::new(R4_FIXTURES).join("songs").join("song1_4min.flac")
        });
        for _ in 0..trials {
            let t0 = Instant::now();
            let st = spectrum::store::Store::open(&v2_dir).unwrap();
            v_open.push(t0.elapsed().as_secs_f64() * 1e3);
            let t1 = Instant::now();
            let heads = st.heads_for(&first_song);
            std::hint::black_box(heads.len());
            v_heads.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_store_open_cache_v2", v_open));
        stats.push(summarize_cold("step_store_heads_for_421files", v_heads));
    }

    // 10. AutoEq local freshness check (without network)
    {
        let mut v = Vec::new();
        let checked = m.join("autoeq").join("checked");
        for _ in 0..trials {
            let t0 = Instant::now();
            let recent = std::fs::metadata(&checked)
                .and_then(|md| md.modified())
                .ok()
                .and_then(|t| t.elapsed().ok())
                .is_some_and(|age| age < Duration::from_secs(3600));
            std::hint::black_box(recent);
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_autoeq_checked_stat", v));
    }

    // 11. GPU startup warm (Commit 2 defers Vulkan init when gpu_calibration_v2.json is cached)
    {
        let mut v_warm = Vec::new();
        for _ in 0..trials {
            let t0 = Instant::now();
            let deferred = spectrum::gpu_calib::warm_startup_for_test();
            std::hint::black_box(deferred);
            v_warm.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        stats.push(summarize_cold("step_gpu_warm_deferred_disk_cache", v_warm));

        let t0 = Instant::now();
        let desc = spectrum::gpu::GpuFft::describe();
        let d_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("R4_COLD_NOTE gpu_describe={desc:?} first_ms={d_ms:.2}");
        stats.push(summarize_cold("step_gpu_describe_vulkan_first", vec![d_ms]));
    }

    // 11b. Windows fixed-drive mmap font load (actual production path: read_cjk_fallbacks_parallel(true))
    {
        let t0 = Instant::now();
        let cjk = cjk_fallbacks_cached();
        let d_ms = t0.elapsed().as_secs_f64() * 1e3;
        println!("R4_COLD_NOTE cjk_mmap_count={} first_ms={d_ms:.2}", cjk.len());
        stats.push(summarize_cold("step_fonts_mmap_first", vec![d_ms]));
    }

    // 12. End-to-end milestones: launch -> MoosikApp::new -> first frame -> library usable -> first song playable
    {
        let mut v_new = Vec::new();
        let mut v_f1 = Vec::new();
        let mut v_lib = Vec::new();
        let mut v_play = Vec::new();
        for _ in 0..3 {
            let t_launch = Instant::now();
            let _icon = eframe::icon_data::from_png_bytes(include_bytes!("../assets/icon.png")).unwrap();
            let mut h = Harness::builder()
                .with_size(egui::vec2(1300.0, 860.0))
                .with_step_dt(1.0 / 60.0)
                .renderer(DiscardRenderer)
                .build_eframe(|cc| MoosikApp::new(cc));
            let d_new = t_launch.elapsed().as_secs_f64() * 1e3;
            v_new.push(d_new);

            // Frame 1: builds egui FontAtlas + lays out initial UI + triggers tick_library
            h.state_mut().appearance.lyrics_auto = false;
            h.input_mut().time = Some(1.0);
            h.step();
            let d_f1 = t_launch.elapsed().as_secs_f64() * 1e3;
            v_f1.push(d_f1);

            // Switch to Library mode so library.json (573 songs + albums) is rendered and usable
            h.state_mut().appearance.visual.mode = shell::UiMode::Library;
            h.input_mut().time = Some(1.05);
            h.step();
            let (ls, _, _, _, _) = h.state().shell.memory_breakdown_for_test();
            assert!(ls > 0, "library must be loaded and usable");
            let d_lib = t_launch.elapsed().as_secs_f64() * 1e3;
            v_lib.push(d_lib);

            // First song playable: prepare + SilentPaced bp.start + spectrum on_play_live (opens Store!)
            let play_idx = h.state().current_index.unwrap_or(0);
            attach_silent_bp_r4(h.state_mut(), play_idx);
            let got = h
                .state()
                .engine
                .as_ref()
                .and_then(|e| e.bp.as_ref())
                .map_or(0, |bp| bp.pop_one_for_latency_test(64));
            assert!(got > 0, "first song must have audio frames ready");
            let d_play = t_launch.elapsed().as_secs_f64() * 1e3;
            v_play.push(d_play);

            h.state_mut().stop();
        }
        stats.push(summarize_cold("e2e_launch_to_app_new", v_new));
        stats.push(summarize_cold("e2e_launch_to_first_frame", v_f1));
        stats.push(summarize_cold("e2e_launch_to_library_usable", v_lib));
        stats.push(summarize_cold("e2e_launch_to_first_song_playable", v_play));
    }

    if let Ok(out) = std::env::var("MOOSIK_R4_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&stats).unwrap()).unwrap();
        println!("R4_COLD_SAVED {out}");
    }
}

#[test]
fn r4_item2_hydrated_playlist_matches_library_and_keeps_active_full() {
    let dir = std::env::temp_dir().join(format!("moosik_r4_hydrate_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let paths: Vec<PathBuf> = (0..10).map(|i| dir.join(format!("track_{i}.flac"))).collect();
    let lib = library::Library {
        folders: vec![dir.clone()],
        tags: library::TAGS,
        songs: paths
            .iter()
            .enumerate()
            .map(|(i, p)| library::Song {
                path: p.clone(),
                size: 1000 + i as u64,
                mtime: 12345,
                title: format!("Title {i}"),
                artist: format!("Artist {i}"),
                album: "Test Album".into(),
                album_artist: None,
                year: Some(2024),
                genre: Some("Rock".into()),
                disc: None, track: Some((i + 1) as u32),
                seconds: Some(180.0 + i as f32),
                added: 12345,
            })
            .collect(),
    };
    let (playlist, to_hydrate) = hydrate_startup_playlist(paths.clone(), &lib, Some(3));
    assert_eq!(playlist.len(), 10);
    assert_eq!(to_hydrate.len(), 9, "only non-active tracks should queue for background hydration");
    assert!(!to_hydrate.contains(&paths[3]), "active track 3 must be loaded synchronously");
    assert_eq!(playlist[0].title, "Title 0");
    assert_eq!(playlist[0].artist, "Artist 0");
    assert_eq!(playlist[0].album, "Test Album");
    assert_eq!(playlist[0].duration, Some(Duration::from_secs(180)));
    assert_eq!(playlist[0].codec, "FLAC");
    assert_eq!(playlist[0].lossless, Some(true));
    assert!(playlist[0].sample_rate.is_none(), "non-active track waits for background hydration");
    let _ = std::fs::remove_dir_all(&dir);
}

fn opaque_occ(rect: IRect, dpi: u32, zoomed: bool) -> OccluderInfo {
    OccluderInfo {
        rect,
        dpi,
        zoomed,
        visible: true,
        iconic: false,
        cloaked: false,
        ex_style: 0,
        layered_opaque: true,
        shaped_region: false,
        is_desktop_shell: false,
    }
}

#[test]
fn r4_item3_multi_monitor_and_offscreen_clipping() {
    // Left monitor in negative virtual desktop coordinates + primary monitor.
    let monitors = [
        IRect { l: -1920, t: 0, r: 0, b: 1080 },
        IRect { l: 0, t: 0, r: 2560, b: 1440 },
    ];
    // Window spanning the seam between left and right monitors.
    let spanning = IRect { l: -600, t: 100, r: 600, b: 900 };
    let b_left = opaque_occ(IRect { l: -1920, t: 0, r: 0, b: 1080 }, 96, true);
    let b_right = opaque_occ(IRect { l: 0, t: 0, r: 2560, b: 1440 }, 96, true);
    assert!(
        !rects_fully_covered_on_monitors(spanning, false, &monitors, &[b_left]),
        "spanning window covered on only one monitor must not be occluded"
    );
    assert!(
        rects_fully_covered_on_monitors(spanning, false, &monitors, &[b_left, b_right]),
        "spanning window covered across both monitors must be occluded"
    );

    // Partially off-screen on right edge of monitor 2: on-screen half [2200..2560] is 100% covered.
    let off_edge = IRect { l: 2200, t: 100, r: 2900, b: 700 };
    assert!(
        rects_fully_covered_on_monitors(off_edge, false, &monitors, &[b_right]),
        "window hanging off monitor edge whose on-screen pixels are 100% covered should occlude"
    );

    // Completely off all monitors -> conservatively NOT occluded.
    let all_off = IRect { l: 5000, t: 100, r: 5800, b: 700 };
    assert!(!rects_fully_covered_on_monitors(all_off, false, &monitors, &[b_right]));
}

#[test]
fn r4_item3_partial_cover_and_transparent_shaped_overlays() {
    let target = IRect { l: 100, t: 100, r: 900, b: 700 };
    let mon = [IRect { l: 0, t: 0, r: 1920, b: 1080 }];
    let full = IRect { l: 0, t: 0, r: 1920, b: 1080 };

    // 1 px visible sliver on the right -> not occluded.
    assert!(!rects_fully_covered_on_monitors(
        target,
        false,
        &mon,
        &[opaque_occ(IRect { l: 0, t: 0, r: 899, b: 1080 }, 96, true)]
    ));

    // DirectComposition / WinUI transparent overlay (WS_EX_NOREDIRECTIONBITMAP without WS_EX_LAYERED).
    let mut dcomp = opaque_occ(full, 96, true);
    dcomp.ex_style = OCCL_EX_NOREDIRECTIONBITMAP;
    assert!(!rects_fully_covered_on_monitors(target, false, &mon, &[dcomp]));

    // Floating tool window overlay (WS_EX_TOOLWINDOW).
    let mut tool = opaque_occ(full, 96, true);
    tool.ex_style = OCCL_EX_TOOLWINDOW;
    assert!(!rects_fully_covered_on_monitors(target, false, &mon, &[tool]));

    // Semi-transparent or colorkeyed layered window.
    let mut layered_semi = opaque_occ(full, 96, true);
    layered_semi.ex_style = OCCL_EX_LAYERED;
    layered_semi.layered_opaque = false;
    assert!(!rects_fully_covered_on_monitors(target, false, &mon, &[layered_semi]));

    // Opaque layered window (alpha == 255, no colorkey) -> valid blocker.
    let mut layered_solid = layered_semi;
    layered_solid.layered_opaque = true;
    assert!(rects_fully_covered_on_monitors(target, false, &mon, &[layered_solid]));

    // Non-rectangular / clipped shaped window region.
    let mut shaped = opaque_occ(full, 96, true);
    shaped.shaped_region = true;
    assert!(!rects_fully_covered_on_monitors(target, false, &mon, &[shaped]));
}

#[test]
fn r4_item3_always_on_top_windows() {
    let target = IRect { l: 100, t: 100, r: 500, b: 300 };
    let mon = [IRect { l: 0, t: 0, r: 1920, b: 1080 }];
    let full = IRect { l: 0, t: 0, r: 1920, b: 1080 };

    // Normal Moosik under an opaque always-on-top window -> occluded.
    let mut topmost_solid = opaque_occ(full, 96, true);
    topmost_solid.ex_style = OCCL_EX_TOPMOST;
    assert!(rects_fully_covered_on_monitors(target, false, &mon, &[topmost_solid]));

    // Normal Moosik under a topmost DComp/GameBar overlay -> NOT occluded.
    let mut topmost_overlay = topmost_solid;
    topmost_overlay.ex_style = OCCL_EX_TOPMOST | OCCL_EX_NOREDIRECTIONBITMAP;
    assert!(!rects_fully_covered_on_monitors(target, false, &mon, &[topmost_overlay]));

    // Mini-player Moosik (always-on-top) cannot be occluded by a normal-band window.
    let normal_max = opaque_occ(full, 96, true);
    assert!(!rects_fully_covered_on_monitors(target, true, &mon, &[normal_max]));

    // Mini-player Moosik covered by another opaque topmost window above it -> occluded.
    assert!(rects_fully_covered_on_monitors(target, true, &mon, &[topmost_solid]));
}

#[test]
fn r4_item3_dpi_scaling_rounded_corners() {
    assert_eq!(rounded_corner_inset_px(96), 8);
    assert_eq!(rounded_corner_inset_px(120), 10);
    assert_eq!(rounded_corner_inset_px(144), 12);
    assert_eq!(rounded_corner_inset_px(168), 14);
    assert_eq!(rounded_corner_inset_px(192), 16);

    let mon = [IRect { l: 0, t: 0, r: 3840, b: 2160 }];
    let target = IRect { l: 200, t: 200, r: 1000, b: 800 };

    // At 200% DPI (192 DPI), Win11 rounded corners are 16 physical px.
    // A floating blocker extending only 12 px past target's edges leaves rounded corners exposed.
    let floating_12px_margin = opaque_occ(
        IRect { l: 188, t: 188, r: 1012, b: 812 },
        192,
        false,
    );
    assert!(
        !rects_fully_covered_on_monitors(target, false, &mon, &[floating_12px_margin]),
        "at 200% DPI a 12 px margin must not cover the 16 px rounded corner"
    );

    // Extending 16 px past target's edges covers target even after the 16 px inset.
    let floating_16px_margin = opaque_occ(
        IRect { l: 184, t: 184, r: 1016, b: 816 },
        192,
        false,
    );
    assert!(rects_fully_covered_on_monitors(target, false, &mon, &[floating_16px_margin]));

    // Maximized blocker at 200% DPI has square edges (0 inset) -> exact edge match covers.
    let zoomed_exact = opaque_occ(target, 192, true);
    assert!(rects_fully_covered_on_monitors(target, false, &mon, &[zoomed_exact]));
}

#[test]
fn r4_item3_minimized_to_tray_and_restore() {
    let mut ever_visible = false;
    // Before first show (or headless): never throttles.
    assert!(!update_hidden_or_minimized(&mut ever_visible, false, false));
    assert!(!ever_visible);

    // Window becomes visible.
    assert!(!update_hidden_or_minimized(&mut ever_visible, true, false));
    assert!(ever_visible);

    // Minimized to system tray (`SW_HIDE`: IsWindowVisible == 0, IsIconic == 0) -> throttled!
    assert!(update_hidden_or_minimized(&mut ever_visible, false, false));

    // Restored from tray (`SW_SHOW`: IsWindowVisible == 1, IsIconic == 0) -> immediately unthrottled!
    assert!(!update_hidden_or_minimized(&mut ever_visible, true, false));

    // Taskbar minimized (`IsIconic == 1`) -> throttled; restored -> unthrottled.
    assert!(update_hidden_or_minimized(&mut ever_visible, true, true));
    assert!(!update_hidden_or_minimized(&mut ever_visible, true, false));
}

#[test]
fn r4_item3_win_d_and_never_stay_throttled_invariant() {
    let mon = [IRect { l: 0, t: 0, r: 1920, b: 1080 }];
    let target = IRect { l: 200, t: 150, r: 1200, b: 850 };

    // Win+D raises WorkerW hosting SHELLDLL_DefView above normal windows.
    let mut desktop_win_d = opaque_occ(mon[0], 96, false);
    desktop_win_d.ex_style = OCCL_EX_TOOLWINDOW | OCCL_EX_NOACTIVATE;
    desktop_win_d.is_desktop_shell = true;
    assert!(
        rects_fully_covered_on_monitors(target, false, &mon, &[desktop_win_d]),
        "Win+D desktop shell above target must detect occlusion"
    );

    // An empty WorkerW helper (is_desktop_shell = false) must NOT occlude.
    let mut empty_workerw = desktop_win_d;
    empty_workerw.is_desktop_shell = false;
    assert!(!rects_fully_covered_on_monitors(target, false, &mon, &[empty_workerw]));

    // Critical invariant: once occluded (`was_occluded == true`), if the window
    // becomes uncovered BEFORE the 200 ms probe cache expires (e.g. Win+D
    // toggle back or covering window closed while Moosik stays unfocused),
    // `step_occlusion_state` MUST bypass the cache and immediately unthrottle!
    let r = step_occlusion_state(
        true,  // was_occluded
        false, // cache_expired (within 200 ms!)
        false, // clear_immediately (unfocused, no input events!)
        || false, // live OS probe says window is now visible!
    );
    assert!(r.queried, "must re-query OS when currently throttled");
    assert!(!r.occluded, "covered window must never stay throttled once visible again");
    assert!(r.uncovered_now, "must signal immediate repaint on true -> false transition");

    // While NOT occluded and within 200 ms cache window, skips OS probe (zero spam).
    let r_idle = step_occlusion_state(false, false, false, || panic!("should not probe within 200ms when visible"));
    assert!(!r_idle.queried && !r_idle.occluded && !r_idle.uncovered_now);

    // Focus/input clears occlusion immediately without needing an OS z-order walk.
    let r_focus = step_occlusion_state(true, false, true, || panic!("should clear without probing"));
    assert!(!r_focus.occluded && r_focus.uncovered_now && !r_focus.queried);
}

// ---------------------------------------------------------------------------
// Item 4: File Authenticity Synthetic Corpus + Read-Only Audio Archive Scan
// ---------------------------------------------------------------------------

fn write_stereo_wav_i24(path: &Path, rate: u32, frames: &[[i32; 2]]) {
    let data_bytes = (frames.len() * 6) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&2u16.to_le_bytes()); // stereo
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 6).to_le_bytes());
    out.extend_from_slice(&6u16.to_le_bytes());
    out.extend_from_slice(&24u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &[l, r] in frames {
        out.extend_from_slice(&l.to_le_bytes()[0..3]);
        out.extend_from_slice(&r.to_le_bytes()[0..3]);
    }
    std::fs::write(path, out).unwrap();
}

fn run_ffmpeg(args: &[&str]) {
    let status = std::process::Command::new("ffmpeg")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-y")
        .args(args)
        .status()
        .expect("ffmpeg must be on PATH for r4_item4_authenticity_eval");
    assert!(status.success(), "ffmpeg failed: {args:?}");
}

fn synth_rich_music_frames(rate: u32, secs: f64, hf_scale: f64, dsd_shaping: bool) -> Vec<[i32; 2]> {
    let n = (rate as f64 * secs).round() as usize;
    let mut out = Vec::with_capacity(n);
    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_f64 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((rng >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0
    };
    let mut lp_l = 0.0f64;
    let mut lp_r = 0.0f64;
    let mut prev_n_l = 0.0f64;
    let mut prev_n_r = 0.0f64;
    let mut prev2_n_l = 0.0f64;
    let mut prev2_n_r = 0.0f64;
    let alpha_dark = 1.0 - (-2.0 * std::f64::consts::PI * 3500.0 / rate as f64).exp();
    let freqs = [110.0, 220.0, 277.18, 329.63, 440.0, 659.25, 1174.66, 2637.02, 5274.04];

    for i in 0..n {
        let t = i as f64 / rate as f64;
        // Musical dynamics: verse/chorus envelope + 8 Hz rhythmic pulse
        let dyn_env = 0.45 + 0.45 * (2.0 * std::f64::consts::PI * 0.25 * t).sin().abs();
        let beat_phase = (t * 4.0).fract(); // 16th notes @ 60 bpm
        let hat_env = (-beat_phase * 18.0).exp();

        let mut ml = 0.0f64;
        let mut mr = 0.0f64;
        for (k, &f) in freqs.iter().enumerate() {
            let amp = 0.06 / (1.0 + 0.35 * k as f64);
            let ph = 2.0 * std::f64::consts::PI * f * t;
            ml += amp * (ph + 0.1 * k as f64).sin();
            mr += amp * (ph + 0.35 * k as f64).sin();
        }

        // Broadband cymbal/air noise extending up to Nyquist (realistic commercial
        // treble energy ~ -50 to -58 dBFS per 250 Hz subband even on 192 kHz master).
        let wl = next_f64();
        let wr = next_f64();
        // High-pass tilted air + transient hats
        let air_l = (wl - 0.5 * prev_n_l) * (0.045 + 0.18 * hat_env) * hf_scale;
        let air_r = (wr - 0.5 * prev_n_r) * (0.045 + 0.18 * hat_env) * hf_scale;

        let mut sl = (ml + air_l) * dyn_env;
        let mut sr = (mr + air_r) * dyn_env;

        // Optional gentle acoustic 1-pole rolloff (NO brick wall)
        if hf_scale < 0.05 {
            lp_l += alpha_dark * (sl - lp_l);
            lp_r += alpha_dark * (sr - lp_r);
            sl = lp_l;
            sr = lp_r;
        }

        // Optional SACD/DSD-style 2nd-order ultrasonic noise-shaping hump above ~25 kHz
        if dsd_shaping {
            let shaped_l = (wl - 2.0 * prev_n_l + prev2_n_l) * 0.008;
            let shaped_r = (wr - 2.0 * prev_n_r + prev2_n_r) * 0.008;
            sl += shaped_l;
            sr += shaped_r;
        }

        prev2_n_l = prev_n_l;
        prev2_n_r = prev_n_r;
        prev_n_l = wl;
        prev_n_r = wr;

        let q = |x: f64| (x.clamp(-0.92, 0.92) * 8_388_607.0).round() as i32;
        out.push([q(sl), q(sr)]);
    }
    out
}

#[derive(serde::Serialize)]
struct SynthEvalRow {
    group: String,
    case: String,
    expected_positive: bool,
    detected_positive: bool,
    verdict: String,
    detail: String,
    elapsed_ms: f64,
}

#[derive(serde::Serialize)]
struct DetectorScore {
    detector: String,
    tp: usize,
    fp: usize,
    tn: usize,
    fn_count: usize,
    precision: f64,
    recall: f64,
    accuracy: f64,
    mean_ms: f64,
}

#[test]
#[ignore = "Round 4 Item 4 synthetic ground-truth + Audio Archive authenticity evaluation"]
fn r4_item4_authenticity_eval() {
    use authenticity::*;
    use rayon::prelude::*;

    let synth_dir = Path::new(
        r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r4_auth_synth",
    );
    let _ = std::fs::remove_dir_all(synth_dir);
    std::fs::create_dir_all(synth_dir).unwrap();

    // 1. Generate 192 kHz / 24-bit bright master + dark acoustic master + DSD-shaped 88.2k master
    let master_192 = synth_dir.join("master_192k_24b.wav");
    write_stereo_wav_i24(&master_192, 192_000, &synth_rich_music_frames(192_000, 6.0, 1.0, false));
    let master_96_dark = synth_dir.join("master_96k_dark.wav");
    write_stereo_wav_i24(&master_96_dark, 96_000, &synth_rich_music_frames(96_000, 6.0, 0.02, false));
    let master_88_dsd = synth_dir.join("master_88k_dsd.wav");
    write_stereo_wav_i24(&master_88_dsd, 88_200, &synth_rich_music_frames(88_200, 6.0, 0.25, true));
    let master_48 = synth_dir.join("master_48k_24b.wav");
    write_stereo_wav_i24(&master_48, 48_000, &synth_rich_music_frames(48_000, 6.0, 1.0, false));
    let master_44_wav = synth_dir.join("master_44k_16b.wav");
    run_ffmpeg(&[
        "-i", master_192.to_str().unwrap(),
        "-ar", "44100", "-sample_fmt", "s16",
        master_44_wav.to_str().unwrap(),
    ]);

    let s = |p: &Path| p.to_str().unwrap().to_string();
    let flac = |name: &str| synth_dir.join(name);

    // --- Group A: Fake Hi-Res (10 files) ---
    let mut hires_cases: Vec<(String, PathBuf, bool)> = Vec::new();
    let f = flac("hires_true_96k_bright.flac");
    run_ffmpeg(&["-i", &s(&master_192), "-ar", "96000", "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    hires_cases.push(("true_96k_bright".into(), f, false));

    let f = flac("hires_true_192k_bright.flac");
    run_ffmpeg(&["-i", &s(&master_192), "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    hires_cases.push(("true_192k_bright".into(), f, false));

    let f = flac("hires_true_88k_bright.flac");
    run_ffmpeg(&["-i", &s(&master_192), "-ar", "88200", "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    hires_cases.push(("true_88k_bright".into(), f, false));

    let f = flac("hires_true_96k_dark_acoustic.flac");
    run_ffmpeg(&["-i", &s(&master_96_dark), "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    hires_cases.push(("true_96k_dark_acoustic".into(), f, false));

    let f = flac("hires_true_88k_dsd_shaped.flac");
    run_ffmpeg(&["-i", &s(&master_88_dsd), "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    hires_cases.push(("true_88k_dsd_shaped".into(), f, false));

    for &(tag, src, dst_sr) in &[
        ("fake_44k_to_88k", &master_44_wav, "88200"),
        ("fake_44k_to_96k", &master_44_wav, "96000"),
        ("fake_48k_to_96k", &master_48, "96000"),
        ("fake_44k_to_192k", &master_44_wav, "192000"),
        ("fake_48k_to_192k", &master_48, "192000"),
    ] {
        let f = flac(&format!("hires_{tag}.flac"));
        run_ffmpeg(&["-i", &s(src), "-ar", dst_sr, "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
        hires_cases.push((tag.into(), f, true));
    }

    // --- Group B: Lossy Transcodes -> FLAC (15 files) ---
    let mut lossy_cases: Vec<(String, PathBuf, bool)> = Vec::new();
    let f = flac("lossless_44k_bright.flac");
    run_ffmpeg(&["-i", &s(&master_44_wav), "-c:a", "flac", &s(&f)]);
    lossy_cases.push(("clean_44k_bright".into(), f, false));

    let f = flac("lossless_44k_acoustic.flac");
    run_ffmpeg(&["-i", &s(&master_96_dark), "-ar", "44100", "-c:a", "flac", "-sample_fmt", "s16", &s(&f)]);
    lossy_cases.push(("clean_44k_acoustic".into(), f, false));

    let f = flac("lossless_44k_cd_20k8.flac");
    run_ffmpeg(&["-i", &s(&master_44_wav), "-af", "lowpass=f=20800:poles=2", "-c:a", "flac", &s(&f)]);
    lossy_cases.push(("clean_44k_cd_20k8".into(), f, false));

    let f = flac("lossless_48k_bright.flac");
    run_ffmpeg(&["-i", &s(&master_48), "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    lossy_cases.push(("clean_48k_bright".into(), f, false));

    let f = flac("lossless_48k_acoustic.flac");
    run_ffmpeg(&["-i", &s(&master_96_dark), "-ar", "48000", "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&f)]);
    lossy_cases.push(("clean_48k_acoustic".into(), f, false));

    let transcode = |tag: &str, src: &Path, ext: &str, enc_args: &[&str]| -> PathBuf {
        let tmp = synth_dir.join(format!("tmp_{tag}.{ext}"));
        let mut a1 = vec!["-i", src.to_str().unwrap()];
        a1.extend_from_slice(enc_args);
        a1.push(tmp.to_str().unwrap());
        run_ffmpeg(&a1);
        let out = synth_dir.join(format!("transcode_{tag}_to_flac.flac"));
        run_ffmpeg(&["-i", tmp.to_str().unwrap(), "-c:a", "flac", out.to_str().unwrap()]);
        let _ = std::fs::remove_file(&tmp);
        out
    };
    lossy_cases.push(("mp3_128".into(), transcode("mp3_128", &master_44_wav, "mp3", &["-c:a", "libmp3lame", "-b:a", "128k"]), true));
    lossy_cases.push(("mp3_192".into(), transcode("mp3_192", &master_44_wav, "mp3", &["-c:a", "libmp3lame", "-b:a", "192k"]), true));
    lossy_cases.push(("mp3_v2".into(), transcode("mp3_v2", &master_44_wav, "mp3", &["-c:a", "libmp3lame", "-q:a", "2"]), true));
    lossy_cases.push(("mp3_v0".into(), transcode("mp3_v0", &master_44_wav, "mp3", &["-c:a", "libmp3lame", "-q:a", "0"]), true));
    lossy_cases.push(("mp3_320".into(), transcode("mp3_320", &master_44_wav, "mp3", &["-c:a", "libmp3lame", "-b:a", "320k"]), true));
    lossy_cases.push(("aac_128".into(), transcode("aac_128", &master_44_wav, "m4a", &["-c:a", "aac", "-b:a", "128k"]), true));
    lossy_cases.push(("aac_192".into(), transcode("aac_192", &master_44_wav, "m4a", &["-c:a", "aac", "-b:a", "192k"]), true));
    lossy_cases.push(("aac_256".into(), transcode("aac_256", &master_44_wav, "m4a", &["-c:a", "aac", "-b:a", "256k"]), true));
    lossy_cases.push(("opus_128".into(), transcode("opus_128", &master_48, "opus", &["-c:a", "libopus", "-b:a", "128k"]), true));
    lossy_cases.push(("opus_256".into(), transcode("opus_256", &master_48, "opus", &["-c:a", "libopus", "-b:a", "256k"]), true));

    // --- Group C: Clipping & ISP (5 files) ---
    let mut clip_cases: Vec<(String, PathBuf, bool)> = Vec::new();
    let f = flac("clip_clean_m3db.flac");
    run_ffmpeg(&["-i", &s(&master_44_wav), "-af", "volume=-3dB", "-c:a", "flac", &s(&f)]);
    clip_cases.push(("clean_m3db".into(), f, false));

    let clean_m03_wav = synth_dir.join("clip_clean_m03.wav");
    let clean_m03: Vec<[i32; 2]> = (0..44_100 * 3)
        .map(|i| {
            let v = (0.94 * (2.0 * std::f64::consts::PI * 1000.0 * i as f64 / 44_100.0).sin() * 8_388_607.0).round() as i32;
            [v, v]
        })
        .collect();
    write_stereo_wav_i24(&clean_m03_wav, 44_100, &clean_m03);
    let f = flac("clip_clean_m03.flac");
    run_ffmpeg(&["-i", &s(&clean_m03_wav), "-c:a", "flac", "-sample_fmt", "s16", &s(&f)]);
    clip_cases.push(("clean_m03_sine".into(), f, false));

    let pure_isp_wav = synth_dir.join("clip_pure_isp.wav");
    let pure_isp: Vec<[i32; 2]> = (0..44_100 * 3)
        .map(|i| {
            let ph = std::f64::consts::FRAC_PI_4 + i as f64 * std::f64::consts::FRAC_PI_2;
            let amp = if (i / 4410) % 2 == 0 { 0.92 * std::f64::consts::SQRT_2 } else { 0.35 };
            let s = (amp * ph.sin()).clamp(-0.92, 0.92);
            let v = (s * 8_388_607.0).round() as i32;
            [v, v]
        })
        .collect();
    write_stereo_wav_i24(&pure_isp_wav, 44_100, &pure_isp);
    let f = flac("clip_pure_isp.flac");
    run_ffmpeg(&["-i", &s(&pure_isp_wav), "-c:a", "flac", "-sample_fmt", "s16", &s(&f)]);
    clip_cases.push(("pure_isp_p2db".into(), f, true));

    let hard_clip_wav = synth_dir.join("clip_hard.wav");
    let hard_clip: Vec<[i32; 2]> = (0..44_100 * 3)
        .map(|i| {
            let v = (1.8 * (2.0 * std::f64::consts::PI * 330.0 * i as f64 / 44_100.0).sin()).clamp(-1.0, 1.0);
            let q = (v * 8_388_607.0).round() as i32;
            [q, q]
        })
        .collect();
    write_stereo_wav_i24(&hard_clip_wav, 44_100, &hard_clip);
    let f = flac("clip_hard.flac");
    run_ffmpeg(&["-i", &s(&hard_clip_wav), "-c:a", "flac", "-sample_fmt", "s16", &s(&f)]);
    clip_cases.push(("hard_clipped".into(), f, true));

    let f = flac("clip_hot_overdrive.flac");
    run_ffmpeg(&["-i", &s(&master_44_wav), "-af", "volume=+22dB", "-c:a", "flac", &s(&f)]);
    clip_cases.push(("hot_overdrive".into(), f, true));

    // --- Group D: Fake Bit Depth (7 files, all 24-bit FLAC) ---
    let mut bits_cases: Vec<(String, PathBuf, bool)> = Vec::new();
    let base24 = synth_rich_music_frames(48_000, 4.0, 1.0, false);
    let to_flac24 = |tag: &str, frames: &[[i32; 2]]| -> PathBuf {
        let w = synth_dir.join(format!("bits_{tag}.wav"));
        write_stereo_wav_i24(&w, 48_000, frames);
        let out = synth_dir.join(format!("bits_{tag}.flac"));
        run_ffmpeg(&["-i", &s(&w), "-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24", &s(&out)]);
        let _ = std::fs::remove_file(&w);
        out
    };
    bits_cases.push(("true_24_bright".into(), to_flac24("true_24_bright", &base24), false));
    let quiet24: Vec<[i32; 2]> = base24.iter().map(|&[l, r]| [l / 128, r / 128]).collect();
    bits_cases.push(("true_24_quiet".into(), to_flac24("true_24_quiet", &quiet24), false));
    let pad16: Vec<[i32; 2]> = base24.iter().map(|&[l, r]| [(l >> 8) << 8, (r >> 8) << 8]).collect();
    bits_cases.push(("fake_16in24_exact".into(), to_flac24("fake_16in24_exact", &pad16), true));
    let mut out16 = pad16.clone();
    for k in (0..out16.len()).step_by(2500) {
        out16[k][0] |= 1;
    }
    bits_cases.push(("fake_16in24_outlier".into(), to_flac24("fake_16in24_outlier", &out16), true));
    let pad20: Vec<[i32; 2]> = base24.iter().map(|&[l, r]| [(l >> 4) << 4, (r >> 4) << 4]).collect();
    bits_cases.push(("fake_20in24_exact".into(), to_flac24("fake_20in24_exact", &pad20), true));
    let scaled16: Vec<[i32; 2]> = pad16
        .iter()
        .map(|&[l, r]| [((l as f64) * 0.707945784).round() as i32, ((r as f64) * 0.707945784).round() as i32])
        .collect();
    bits_cases.push(("fake_16in24_scaled_m3db".into(), to_flac24("fake_16in24_scaled_m3db", &scaled16), true));
    let mut rng_d = 0x55AA_33CCu64;
    let dither16: Vec<[i32; 2]> = pad16
        .iter()
        .map(|&[l, r]| {
            rng_d = rng_d.wrapping_mul(6364136223846793005).wrapping_add(1);
            let dl = ((rng_d >> 60) % 3) as i32 - 1;
            let dr = ((rng_d >> 56) % 3) as i32 - 1;
            [l.saturating_add(dl), r.saturating_add(dr)]
        })
        .collect();
    bits_cases.push(("fake_16in24_dithered".into(), to_flac24("fake_16in24_dithered", &dither16), true));

    // Evaluate all 4 synthetic groups
    let no = std::sync::atomic::AtomicBool::new(false);
    let mut synth_rows: Vec<SynthEvalRow> = Vec::new();
    let mut scores: Vec<DetectorScore> = Vec::new();

    let score_of = |name: &str, rows: &[SynthEvalRow]| -> DetectorScore {
        let mut tp = 0; let mut fp = 0; let mut tn = 0; let mut fn_c = 0;
        let mut sum_ms = 0.0;
        for r in rows {
            sum_ms += r.elapsed_ms;
            match (r.expected_positive, r.detected_positive) {
                (true, true) => tp += 1,
                (false, true) => fp += 1,
                (false, false) => tn += 1,
                (true, false) => fn_c += 1,
            }
        }
        let prec = if tp + fp > 0 { tp as f64 / (tp + fp) as f64 } else { 1.0 };
        let rec = if tp + fn_c > 0 { tp as f64 / (tp + fn_c) as f64 } else { 1.0 };
        let acc = (tp + tn) as f64 / rows.len().max(1) as f64;
        DetectorScore {
            detector: name.to_string(),
            tp,
            fp,
            tn,
            fn_count: fn_c,
            precision: prec,
            recall: rec,
            accuracy: acc,
            mean_ms: sum_ms / rows.len().max(1) as f64,
        }
    };

    // Eval Group A
    let mut g_rows = Vec::new();
    for (name, path, exp) in &hires_cases {
        let rep = analyze_file(path, &no).unwrap();
        let det = rep.fake_hires.verdict == HiResVerdict::FakeHiRes;
        let row = SynthEvalRow {
            group: "fake_hires".into(),
            case: name.clone(),
            expected_positive: *exp,
            detected_positive: det,
            verdict: format!("{:?}", rep.fake_hires.verdict),
            detail: format!(
                "sr={} cliff={:.1}dB hf={:.1}dB ultra={:.1}dB dsd_rise={:+.1}dB cut={:?}",
                rep.sample_rate, rep.fake_hires.cliff_db, rep.fake_hires.hf_15_5_19_5k_db,
                rep.fake_hires.ultra_25_44k_db, rep.fake_hires.dsd_rise_db, rep.fake_hires.cutoff_hz
            ),
            elapsed_ms: rep.elapsed_ms,
        };
        println!("R4_AUTH_SYNTH [hires ] {:24} exp={:<5} det={:<5} | {} | {} ({:.1}ms)",
            row.case, row.expected_positive, row.detected_positive, row.verdict, row.detail, row.elapsed_ms);
        g_rows.push(row);
    }
    scores.push(score_of("fake_hires", &g_rows));
    synth_rows.extend(g_rows);

    // Eval Group B
    let mut g_rows = Vec::new();
    for (name, path, exp) in &lossy_cases {
        let rep = analyze_file(path, &no).unwrap();
        let det = matches!(rep.lossy_transcode.verdict, LossyVerdict::LikelyLossy | LossyVerdict::SuspectLossy);
        let row = SynthEvalRow {
            group: "lossy_transcode".into(),
            case: name.clone(),
            expected_positive: *exp,
            detected_positive: det,
            verdict: format!("{:?}", rep.lossy_transcode.verdict),
            detail: format!(
                "sr={} cut={:?} cliff={:.1}dB above={:.1}dB sfb21={:.2}({}f) enc={:?}",
                rep.sample_rate, rep.lossy_transcode.cutoff_hz, rep.lossy_transcode.cliff_db,
                rep.lossy_transcode.above_shelf_db, rep.lossy_transcode.sfb21_hole_ratio,
                rep.lossy_transcode.sfb21_active_frames, rep.lossy_transcode.likely_encoder
            ),
            elapsed_ms: rep.elapsed_ms,
        };
        println!("R4_AUTH_SYNTH [lossy ] {:24} exp={:<5} det={:<5} | {} | {} ({:.1}ms)",
            row.case, row.expected_positive, row.detected_positive, row.verdict, row.detail, row.elapsed_ms);
        g_rows.push(row);
    }
    scores.push(score_of("lossy_transcode", &g_rows));
    synth_rows.extend(g_rows);

    // Eval Group C
    let mut g_rows = Vec::new();
    for (name, path, exp) in &clip_cases {
        let rep = analyze_file(path, &no).unwrap();
        let det = matches!(rep.clipping_isp.verdict, ClippingVerdict::HotIsp | ClippingVerdict::Clipped);
        let row = SynthEvalRow {
            group: "clipping_isp".into(),
            case: name.clone(),
            expected_positive: *exp,
            detected_positive: det,
            verdict: format!("{:?}", rep.clipping_isp.verdict),
            detail: format!(
                "sp={:+.2}dBFS tp={:+.2}dBTP runs={} overs={}",
                rep.clipping_isp.sample_peak_dbfs, rep.clipping_isp.true_peak_dbtp,
                rep.clipping_isp.clipped_runs, rep.clipping_isp.isp_overs
            ),
            elapsed_ms: rep.elapsed_ms,
        };
        println!("R4_AUTH_SYNTH [clip  ] {:24} exp={:<5} det={:<5} | {} | {} ({:.1}ms)",
            row.case, row.expected_positive, row.detected_positive, row.verdict, row.detail, row.elapsed_ms);
        g_rows.push(row);
    }
    scores.push(score_of("clipping_isp", &g_rows));
    synth_rows.extend(g_rows);

    // Eval Group D
    let mut g_rows = Vec::new();
    for (name, path, exp) in &bits_cases {
        let rep = analyze_file(path, &no).unwrap();
        let det = !matches!(rep.fake_bit_depth.verdict, BitDepthVerdict::TrueBitDepth | BitDepthVerdict::NotApplicable);
        let row = SynthEvalRow {
            group: "fake_bit_depth".into(),
            case: name.clone(),
            expected_positive: *exp,
            detected_positive: det,
            verdict: format!("{:?}", rep.fake_bit_depth.verdict),
            detail: format!(
                "decl={:?} strict={:?} eff={:?} z8={:.4} m256={:.3} p5={} sg={:.4} step={:?}",
                rep.fake_bit_depth.declared_bits, rep.fake_bit_depth.strict_used_bits,
                rep.fake_bit_depth.effective_used_bits, rep.fake_bit_depth.zero_low8_frac,
                rep.fake_bit_depth.mod256_near0_frac, rep.fake_bit_depth.gap_p5,
                rep.fake_bit_depth.small_gap_frac, rep.fake_bit_depth.dominant_step
            ),
            elapsed_ms: rep.elapsed_ms,
        };
        println!("R4_AUTH_SYNTH [bits  ] {:24} exp={:<5} det={:<5} | {} | {} ({:.1}ms)",
            row.case, row.expected_positive, row.detected_positive, row.verdict, row.detail, row.elapsed_ms);
        g_rows.push(row);
    }
    scores.push(score_of("fake_bit_depth", &g_rows));
    synth_rows.extend(g_rows);

    for sc in &scores {
        println!(
            "R4_AUTH_SCORE [{:16}] TP={} FP={} TN={} FN={} | prec={:.1}% rec={:.1}% acc={:.1}% | mean={:.1}ms",
            sc.detector, sc.tp, sc.fp, sc.tn, sc.fn_count,
            sc.precision * 100.0, sc.recall * 100.0, sc.accuracy * 100.0, sc.mean_ms
        );
    }

    // 2. Strictly read-only scan of owner's Documents\ASYN\Audio Archive (.flac + .wav)
    let archive_root = Path::new(r"C:\Users\PC\Documents\ASYN\Audio Archive");
    let mut archive_files: Vec<PathBuf> = Vec::new();
    fn walk_ro(dir: &Path, out: &mut Vec<PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.is_dir() {
                    walk_ro(&p, out);
                } else if matches!(
                    p.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref(),
                    Some("flac" | "wav" | "aif" | "aiff")
                ) {
                    out.push(p);
                }
            }
        }
    }
    walk_ro(archive_root, &mut archive_files);
    archive_files.sort();
    println!("R4_AUTH_ARCHIVE discovered {} lossless PCM files (read-only scan)", archive_files.len());

    let t_scan = Instant::now();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(6).build().unwrap();
    let archive_reports: Vec<AuthenticityReport> = pool.install(|| {
        archive_files
            .par_iter()
            .filter_map(|p| analyze_file(p, &no).ok())
            .collect()
    });
    let scan_secs = t_scan.elapsed().as_secs_f64();
    let mut ms_list: Vec<f64> = archive_reports.iter().map(|r| r.elapsed_ms).collect();
    ms_list.sort_by(|a, b| a.total_cmp(b));
    let med_ms = ms_list.get(ms_list.len() / 2).copied().unwrap_or(0.0);
    let p95_ms = ms_list.get((ms_list.len() * 95) / 100).copied().unwrap_or(0.0);
    let mean_ms = if !ms_list.is_empty() { ms_list.iter().sum::<f64>() / ms_list.len() as f64 } else { 0.0 };

    let n_hires_app = archive_reports.iter().filter(|r| r.fake_hires.applicable).count();
    let n_hires_fake = archive_reports.iter().filter(|r| r.fake_hires.verdict == HiResVerdict::FakeHiRes).count();
    let n_hires_gen = archive_reports.iter().filter(|r| r.fake_hires.verdict == HiResVerdict::GenuineHiRes).count();
    let n_hires_dsd = archive_reports.iter().filter(|r| r.fake_hires.verdict == HiResVerdict::DsdSourcedHiRes).count();
    let n_hires_inc = archive_reports.iter().filter(|r| r.fake_hires.verdict == HiResVerdict::InconclusiveLowHf).count();

    let n_lossy_likely = archive_reports.iter().filter(|r| r.lossy_transcode.verdict == LossyVerdict::LikelyLossy).count();
    let n_lossy_suspect = archive_reports.iter().filter(|r| r.lossy_transcode.verdict == LossyVerdict::SuspectLossy).count();
    let n_lossy_inc = archive_reports.iter().filter(|r| r.lossy_transcode.verdict == LossyVerdict::InconclusiveLowHf).count();

    let n_clipped = archive_reports.iter().filter(|r| r.clipping_isp.verdict == ClippingVerdict::Clipped).count();
    let n_hot_isp = archive_reports.iter().filter(|r| r.clipping_isp.verdict == ClippingVerdict::HotIsp).count();
    let n_minor_isp = archive_reports.iter().filter(|r| r.clipping_isp.verdict == ClippingVerdict::MinorIsp).count();
    let n_any_isp = archive_reports.iter().filter(|r| r.clipping_isp.has_isp).count();

    let n_bits_app = archive_reports.iter().filter(|r| r.fake_bit_depth.applicable).count();
    let n_bits_pad = archive_reports.iter().filter(|r| r.fake_bit_depth.verdict == BitDepthVerdict::PaddedZeroBits).count();
    let n_bits_out = archive_reports.iter().filter(|r| r.fake_bit_depth.verdict == BitDepthVerdict::OutlierPaddedBits).count();
    let n_bits_dith = archive_reports.iter().filter(|r| r.fake_bit_depth.verdict == BitDepthVerdict::DitheredLowerBits).count();
    let n_bits_scal = archive_reports.iter().filter(|r| r.fake_bit_depth.verdict == BitDepthVerdict::ScaledLowerBits).count();

    println!(
        "R4_AUTH_ARCHIVE_SUMMARY n={} wall={:.2}s | per-track med={:.1}ms mean={:.1}ms p95={:.1}ms",
        archive_reports.len(), scan_secs, med_ms, mean_ms, p95_ms
    );
    println!("  HiRes (>48k): applicable={n_hires_app} genuine={n_hires_gen} dsd={n_hires_dsd} fake={n_hires_fake} inconclusive={n_hires_inc}");
    println!("  Lossy:        likely={n_lossy_likely} suspect={n_lossy_suspect} inconclusive={n_lossy_inc}");
    println!("  Clip/ISP:     clipped={n_clipped} hot_isp={n_hot_isp} minor_isp={n_minor_isp} any_isp_gt0={n_any_isp}");
    println!("  BitDepth>16:  applicable={n_bits_app} padded={n_bits_pad} outlier={n_bits_out} dithered={n_bits_dith} scaled={n_bits_scal}");

    // Print concrete flagged examples (redacted to filename only) for inspection
    for r in &archive_reports {
        let fname = r.path.file_name().and_then(|s| s.to_str()).unwrap_or("?");
        if r.fake_hires.verdict == HiResVerdict::FakeHiRes {
            println!("  [FAKE_HIRES] {fname} ({}Hz/{:?}b): est={:?} cut={:?} cliff={:.1}dB hf={:.1} ultra={:.1}",
                r.sample_rate, r.declared_bits, r.fake_hires.estimated_source_rate_hz,
                r.fake_hires.cutoff_hz, r.fake_hires.cliff_db, r.fake_hires.hf_15_5_19_5k_db, r.fake_hires.ultra_25_44k_db);
        }
        if matches!(r.lossy_transcode.verdict, LossyVerdict::LikelyLossy | LossyVerdict::SuspectLossy) {
            println!("  [{:?}] {fname} ({}Hz): cut={:?} cliff={:.1}dB above={:.1}dB sfb21={:.2}({}f) enc={:?}",
                r.lossy_transcode.verdict, r.sample_rate, r.lossy_transcode.cutoff_hz,
                r.lossy_transcode.cliff_db, r.lossy_transcode.above_shelf_db,
                r.lossy_transcode.sfb21_hole_ratio, r.lossy_transcode.sfb21_active_frames,
                r.lossy_transcode.likely_encoder);
        }
        if !matches!(r.fake_bit_depth.verdict, BitDepthVerdict::TrueBitDepth | BitDepthVerdict::NotApplicable) {
            println!("  [FAKE_BITS:{:?}] {fname} ({}Hz/{:?}b): strict={:?} eff={:?} z8={:.4} m256={:.3} step={:?}",
                r.fake_bit_depth.verdict, r.sample_rate, r.declared_bits,
                r.fake_bit_depth.strict_used_bits, r.fake_bit_depth.effective_used_bits,
                r.fake_bit_depth.zero_low8_frac, r.fake_bit_depth.mod256_near0_frac, r.fake_bit_depth.dominant_step);
        }
    }

    if let Ok(out) = std::env::var("MOOSIK_R4_OUT") {
        let payload = serde_json::json!({
            "synthetic_scores": scores,
            "synthetic_rows": synth_rows,
            "archive_summary": {
                "scanned": archive_reports.len(),
                "wall_secs": scan_secs,
                "med_ms": med_ms,
                "mean_ms": mean_ms,
                "p95_ms": p95_ms,
                "hires": { "applicable": n_hires_app, "genuine": n_hires_gen, "dsd": n_hires_dsd, "fake": n_hires_fake, "inconclusive": n_hires_inc },
                "lossy": { "likely": n_lossy_likely, "suspect": n_lossy_suspect, "inconclusive": n_lossy_inc },
                "clip_isp": { "clipped": n_clipped, "hot_isp": n_hot_isp, "minor_isp": n_minor_isp, "any_isp_gt0": n_any_isp },
                "bit_depth": { "applicable": n_bits_app, "padded": n_bits_pad, "outlier": n_bits_out, "dithered": n_bits_dith, "scaled": n_bits_scal },
            },
            "archive_reports": archive_reports,
        });
        std::fs::write(&out, serde_json::to_string_pretty(&payload).unwrap()).unwrap();
        println!("R4_AUTH_SAVED {out}");
    }
    let _ = std::fs::remove_dir_all(synth_dir);
}
