//! Round 6 (Gemini brief) headless measurement & pixel-parity harnesses:
//! - Pixel-parity verification via headless `egui_kittest::Harness::wgpu()`
//!   (Analyze, Listen, and first uncovered frame after occlusion).
//! - Item 4: Real `egui_glow` / OpenGL memory and per-frame cost measurement
//!   using a strictly hidden Win32 WGL + OpenGL 3.3 Core offscreen FBO
//!   (`IsWindowVisible == 0` asserted; zero visible windows).

use super::r3_bench_tests::{attach_silent_bp_track, seed_spectrum_cache, SCRATCH_SONGS};
use super::r4_bench_tests::{
    attach_silent_bp_r4, copy_dir_recursive, record_sample, seed_hp_stereo_cache, R4_FIXTURES,
};
use super::*;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

const R6_REF_DIR: &str =
    r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r6_refs";

#[cfg(windows)]
mod hidden_glow {
    use eframe::glow::{self, HasContext as _};
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::sync::Arc;
    use windows_sys::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
    use windows_sys::Win32::Graphics::Gdi::{GetDC, ReleaseDC, HDC};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DefWindowProcW, DestroyWindow, IsWindowVisible, RegisterClassW, CS_OWNDC,
        WNDCLASSW, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_POPUP,
    };

    #[repr(C)]
    #[allow(non_snake_case)]
    struct PixelFormatDescriptor {
        nSize: u16,
        nVersion: u16,
        dwFlags: u32,
        iPixelType: u8,
        cColorBits: u8,
        cRedBits: u8,
        cRedShift: u8,
        cGreenBits: u8,
        cGreenShift: u8,
        cBlueBits: u8,
        cBlueShift: u8,
        cAlphaBits: u8,
        cAlphaShift: u8,
        cAccumBits: u8,
        cAccumRedBits: u8,
        cAccumGreenBits: u8,
        cAccumBlueBits: u8,
        cAccumAlphaBits: u8,
        cDepthBits: u8,
        cStencilBits: u8,
        cAuxBuffers: u8,
        iLayerType: u8,
        bReserved: u8,
        dwLayerMask: u32,
        dwVisibleMask: u32,
        dwDamageMask: u32,
    }

    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn ChoosePixelFormat(hdc: HDC, ppfd: *const PixelFormatDescriptor) -> i32;
        fn SetPixelFormat(hdc: HDC, format: i32, ppfd: *const PixelFormatDescriptor) -> i32;
    }

    #[link(name = "opengl32")]
    unsafe extern "system" {
        fn wglCreateContext(hdc: HDC) -> *mut c_void;
        fn wglDeleteContext(hglrc: *mut c_void) -> i32;
        fn wglMakeCurrent(hdc: HDC, hglrc: *mut c_void) -> i32;
        fn wglGetProcAddress(name: *const c_char) -> *const c_void;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleHandleW(lpModuleName: *const u16) -> HINSTANCE;
        fn LoadLibraryA(lpLibFileName: *const c_char) -> *mut c_void;
        fn FreeLibrary(hLibModule: *mut c_void) -> i32;
        #[link_name = "GetProcAddress"]
        fn k32_get_proc_address(hModule: *mut c_void, lpProcName: *const c_char) -> *const c_void;
    }

    type WglCreateContextAttribsArb =
        unsafe extern "system" fn(HDC, *mut c_void, *const i32) -> *mut c_void;

    unsafe extern "system" fn wnd_proc(
        hwnd: HWND,
        msg: u32,
        wparam: WPARAM,
        lparam: LPARAM,
    ) -> LRESULT {
        unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) }
    }

    pub struct HiddenGlow {
        hwnd: HWND,
        hdc: HDC,
        hglrc: *mut c_void,
        opengl32: *mut c_void,
        pub gl: Arc<glow::Context>,
        pub painter: eframe::egui_glow::Painter,
        pub fbo: glow::Framebuffer,
        rbo: glow::Renderbuffer,
        pub size: [u32; 2],
        pub vendor: String,
        pub renderer: String,
        pub version: String,
    }

    impl HiddenGlow {
        pub fn new(w: u32, h: u32) -> Self {
            unsafe {
                let hinst = GetModuleHandleW(std::ptr::null());
                let cls: Vec<u16> = "MoosikR6HiddenGlClass\0".encode_utf16().collect();
                let wc = WNDCLASSW {
                    style: CS_OWNDC,
                    lpfnWndProc: Some(wnd_proc),
                    cbClsExtra: 0,
                    cbWndExtra: 0,
                    hInstance: hinst,
                    hIcon: std::ptr::null_mut(),
                    hCursor: std::ptr::null_mut(),
                    hbrBackground: std::ptr::null_mut(),
                    lpszMenuName: std::ptr::null(),
                    lpszClassName: cls.as_ptr(),
                };
                let _ = RegisterClassW(&wc);

                // Strictly invisible: WS_POPUP WITHOUT WS_VISIBLE, never ShowWindow.
                let hwnd = CreateWindowExW(
                    WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
                    cls.as_ptr(),
                    cls.as_ptr(),
                    WS_POPUP,
                    -32000,
                    -32000,
                    w as i32,
                    h as i32,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    hinst,
                    std::ptr::null(),
                );
                assert!(!hwnd.is_null(), "CreateWindowExW failed");
                assert_eq!(IsWindowVisible(hwnd), 0, "hidden GL window must NEVER be visible");

                let hdc = GetDC(hwnd);
                assert!(!hdc.is_null(), "GetDC failed");

                let mut pfd: PixelFormatDescriptor = std::mem::zeroed();
                pfd.nSize = std::mem::size_of::<PixelFormatDescriptor>() as u16;
                pfd.nVersion = 1;
                // PFD_DRAW_TO_WINDOW (0x4) | PFD_SUPPORT_OPENGL (0x20) | PFD_DOUBLEBUFFER (0x1)
                pfd.dwFlags = 0x0000_0025;
                pfd.iPixelType = 0; // PFD_TYPE_RGBA
                pfd.cColorBits = 32;
                pfd.cAlphaBits = 8;
                pfd.cDepthBits = 0;
                pfd.cStencilBits = 0;
                let pf = ChoosePixelFormat(hdc, &pfd);
                assert!(pf != 0, "ChoosePixelFormat failed");
                assert!(SetPixelFormat(hdc, pf, &pfd) != 0, "SetPixelFormat failed");

                let legacy = wglCreateContext(hdc);
                assert!(!legacy.is_null(), "wglCreateContext failed");
                assert!(wglMakeCurrent(hdc, legacy) != 0, "wglMakeCurrent(legacy) failed");

                // Upgrade to OpenGL 3.3 Core when supported, matching eframe/glutin.
                let mut hglrc = legacy;
                let arb_name = CString::new("wglCreateContextAttribsARB").unwrap();
                let arb_ptr = wglGetProcAddress(arb_name.as_ptr());
                if !arb_ptr.is_null() && (arb_ptr as usize) > 4 {
                    let create_attribs: WglCreateContextAttribsArb = std::mem::transmute(arb_ptr);
                    let attribs: [i32; 7] = [
                        0x2091, 3, // WGL_CONTEXT_MAJOR_VERSION_ARB
                        0x2092, 3, // WGL_CONTEXT_MINOR_VERSION_ARB
                        0x9126, 1, // WGL_CONTEXT_PROFILE_MASK_ARB = CORE
                        0,
                    ];
                    let core = create_attribs(hdc, std::ptr::null_mut(), attribs.as_ptr());
                    if !core.is_null() && wglMakeCurrent(hdc, core) != 0 {
                        wglDeleteContext(legacy);
                        hglrc = core;
                    }
                }

                let opengl32 = LoadLibraryA(c"opengl32.dll".as_ptr());
                assert!(!opengl32.is_null(), "LoadLibraryA(opengl32.dll) failed");

                let opengl32_addr = opengl32 as usize;
                let gl = Arc::new(glow::Context::from_loader_function(move |name| {
                    let c = CString::new(name).unwrap();
                    let p = wglGetProcAddress(c.as_ptr());
                    if !p.is_null() && (p as usize) > 4 && (p as isize) != -1 {
                        return p;
                    }
                    k32_get_proc_address(opengl32_addr as *mut c_void, c.as_ptr())
                }));

                let vendor = gl.get_parameter_string(glow::VENDOR);
                let renderer = gl.get_parameter_string(glow::RENDERER);
                let version = gl.get_parameter_string(glow::VERSION);

                // Offscreen FBO + RGBA8 color renderbuffer (never touches any visible surface).
                let fbo = gl.create_framebuffer().expect("create_framebuffer");
                let rbo = gl.create_renderbuffer().expect("create_renderbuffer");
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fbo));
                gl.bind_renderbuffer(glow::RENDERBUFFER, Some(rbo));
                gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA8, w as i32, h as i32);
                gl.framebuffer_renderbuffer(
                    glow::FRAMEBUFFER,
                    glow::COLOR_ATTACHMENT0,
                    glow::RENDERBUFFER,
                    Some(rbo),
                );
                let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
                assert_eq!(status, glow::FRAMEBUFFER_COMPLETE, "FBO incomplete: {status:#x}");

                let painter = eframe::egui_glow::Painter::new(gl.clone(), "", None, false)
                    .expect("egui_glow::Painter::new");

                assert_eq!(IsWindowVisible(hwnd), 0, "hidden GL window became visible");
                let _ = CStr::from_bytes_with_nul(b"\0");

                Self {
                    hwnd,
                    hdc,
                    hglrc,
                    opengl32,
                    gl,
                    painter,
                    fbo,
                    rbo,
                    size: [w, h],
                    vendor,
                    renderer,
                    version,
                }
            }
        }

        pub fn assert_hidden(&self) {
            unsafe {
                assert_eq!(IsWindowVisible(self.hwnd), 0, "hidden GL window must stay invisible");
            }
        }

        pub fn bind_fbo(&self) {
            unsafe {
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            }
        }

        pub fn finish(&self) {
            unsafe {
                self.gl.finish();
            }
        }

        /// Read back the FBO RGBA bytes to verify non-blank rendering.
        pub fn read_fbo_rgba(&self) -> Vec<u8> {
            let mut buf = vec![0u8; (self.size[0] * self.size[1] * 4) as usize];
            unsafe {
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
                self.gl.read_pixels(
                    0,
                    0,
                    self.size[0] as i32,
                    self.size[1] as i32,
                    glow::RGBA,
                    glow::UNSIGNED_BYTE,
                    glow::PixelPackData::Slice(Some(&mut buf)),
                );
            }
            buf
        }
    }

    impl Drop for HiddenGlow {
        fn drop(&mut self) {
            self.painter.destroy();
            unsafe {
                self.gl.bind_framebuffer(glow::FRAMEBUFFER, None);
                self.gl.delete_framebuffer(self.fbo);
                self.gl.delete_renderbuffer(self.rbo);
                wglMakeCurrent(std::ptr::null_mut(), std::ptr::null_mut());
                wglDeleteContext(self.hglrc);
                ReleaseDC(self.hwnd, self.hdc);
                DestroyWindow(self.hwnd);
                FreeLibrary(self.opengl32);
            }
        }
    }
}

#[cfg(windows)]
mod cycles {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> isize;
        fn QueryThreadCycleTime(t: isize, c: *mut u64) -> i32;
    }
    pub fn this_thread() -> u64 {
        let mut c = 0;
        unsafe { QueryThreadCycleTime(GetCurrentThread(), &mut c) };
        c
    }
}

/// Real `egui_glow` + hidden OpenGL 3.3 Core driver rig (no AccessKit, no visible window).
#[cfg(windows)]
struct GlowRig {
    glow: hidden_glow::HiddenGlow,
    ctx: egui::Context,
    app: MoosikApp,
    frame: eframe::Frame,
    input: egui::RawInput,
}

#[cfg(windows)]
impl GlowRig {
    fn new(w: u32, h: u32, build: impl FnOnce(&mut eframe::CreationContext<'_>) -> MoosikApp) -> Self {
        let glow = hidden_glow::HiddenGlow::new(w, h);
        let ctx = egui::Context::default();
        let mut cc = eframe::CreationContext::_new_kittest(ctx.clone());
        cc.gl = Some(glow.gl.clone());
        let app = build(&mut cc);
        let size = egui::vec2(w as f32, h as f32);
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
        Self { glow, ctx, app, frame: eframe::Frame::_new_kittest(), input }
    }

    fn step_timed(&mut self, time_s: f64) -> (f64, f64, f64, f64) {
        self.input.time = Some(time_s);
        // Measure active CPU + GL cost without `pace_frame` sleep.
        self.app.last_frame = None;
        let input = self.input.take();
        let clear_color = eframe::App::clear_color(&self.app, &self.ctx.style().visuals);

        eframe::moosik_counters::set_root_skip_paint(false);
        let t0 = Instant::now();
        let (app, frame) = (&mut self.app, &mut self.frame);
        let out = self.ctx.run(input, |ctx| eframe::App::update(app, ctx, frame));
        let t1 = Instant::now();
        let skip_paint = eframe::moosik_counters::take_root_skip_paint();
        if skip_paint {
            drop(out.shapes);
            let t2 = Instant::now();
            if !out.textures_delta.is_empty() {
                for (id, image_delta) in &out.textures_delta.set {
                    self.glow.painter.set_texture(*id, image_delta);
                }
                for &id in &out.textures_delta.free {
                    self.glow.painter.free_texture(id);
                }
            }
            let t3 = Instant::now();
            return (
                (t1 - t0).as_secs_f64() * 1e6,
                (t2 - t1).as_secs_f64() * 1e6,
                (t3 - t2).as_secs_f64() * 1e6,
                0.0,
            );
        }
        let prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
        let t2 = Instant::now();
        self.glow.bind_fbo();
        self.glow.painter.clear(self.glow.size, clear_color);
        self.glow.painter.paint_and_update_textures(
            self.glow.size,
            out.pixels_per_point,
            &prims,
            &out.textures_delta,
        );
        self.ctx.recycle_primitives(prims);
        let t3 = Instant::now();
        self.glow.finish();
        let t4 = Instant::now();
        (
            (t1 - t0).as_secs_f64() * 1e6,
            (t2 - t1).as_secs_f64() * 1e6,
            (t3 - t2).as_secs_f64() * 1e6,
            (t4 - t3).as_secs_f64() * 1e6,
        )
    }
}

/// Round 6 Item 4 (Memory): real OpenGL / `egui_glow` steady-state memory breakdown
/// across the exact r4/r5 3-song stages + 25 s post-video settle, completely invisible.
#[test]
#[ignore = "Round 6 Item 4: real glow/OpenGL hidden offscreen memory breakdown"]
#[cfg(windows)]
fn r6_item4_glow_memory() {
    let mut samples = Vec::new();
    samples.push(record_sample("M0_bare_process", None));

    let cjk = cjk_fallbacks_cached();
    let cjk_bytes: usize = cjk.iter().map(|(_, d)| d.font.len()).sum();
    println!(
        "R6_GL_MEM_NOTE cjk_fonts_count={} total_font_bytes={:.2} MB",
        cjk.len(),
        cjk_bytes as f64 / (1024.0 * 1024.0)
    );
    samples.push(record_sample("M1_cjk_fonts_loaded", None));

    let m = moosik_dir();
    let _ = std::fs::remove_dir_all(&m);
    copy_dir_recursive(&Path::new(R4_FIXTURES).join("moosik_profile"), &m);

    let songs_dir = Path::new(R4_FIXTURES).join("songs");
    let song1_4m = songs_dir.join("song1_4min.flac");
    let song2_yt = songs_dir.join("RkcI7ase0H0.webm");
    let song3_7m = songs_dir.join("song3_7min.flac");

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

    let cache_dir = m.join("r6_gl_mem_cache");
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

    let mut rig = GlowRig::new(1300, 860, |cc| MoosikApp::new(cc));
    println!(
        "R6_GL_INFO vendor={:?} renderer={:?} version={:?}",
        rig.glow.vendor, rig.glow.renderer, rig.glow.version
    );
    {
        let st = &mut rig.app;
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
        st.win32_flags_override = Some((true, false));
        st.root_ever_visible = true;
    }
    samples.push(record_sample("M2_app_created_gl", Some(&rig.app)));

    let clock = Instant::now();
    let step_n = |rig: &mut GlowRig, n: usize, sleep_ms: u64| {
        for _ in 0..n {
            let _ = rig.step_timed(clock.elapsed().as_secs_f64() + 1.0);
            if sleep_ms > 0 {
                std::thread::sleep(Duration::from_millis(sleep_ms));
            }
        }
        rig.glow.assert_hidden();
    };

    step_n(&mut rig, 5, 20);
    samples.push(record_sample("M3_frame1_atlas_and_lib", Some(&rig.app)));

    let t_gpu = Instant::now();
    let deferred = spectrum::gpu_calib::warm_startup_for_test();
    println!(
        "R6_GL_MEM_NOTE gpu_warm_deferred={deferred} elapsed={:.2} ms",
        t_gpu.elapsed().as_secs_f64() * 1e3
    );
    samples.push(record_sample("M4_after_gpu_warm", Some(&rig.app)));

    let wait_mix = |rig: &mut GlowRig| {
        let t0 = Instant::now();
        while rig.app.spectrum_window.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(5) {
            step_n(rig, 2, 15);
        }
        step_n(rig, 4, 15);
    };
    let wait_lr = |rig: &mut GlowRig| {
        let t0 = Instant::now();
        while !rig.app.spectrum_window.analyzer.pre_channels_resident() && t0.elapsed() < Duration::from_secs(5) {
            step_n(rig, 2, 15);
        }
        step_n(rig, 4, 15);
    };
    let wait_wt = |rig: &mut GlowRig| {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(4) {
            step_n(rig, 2, 20);
            if rig.app.spectrum_window.whole_track.usage.cpu_bytes > 0
                && !rig.app.spectrum_window.whole_track.has_pending_work()
            {
                break;
            }
        }
        step_n(rig, 4, 15);
    };

    // Song 1: 4-min FLAC
    rig.app.appearance.visual.mode = shell::UiMode::Listen;
    rig.app.spectrum_window.channel_view = spectrum::channels::ChannelView::Mix;
    rig.app.spectrum_window.whole_track.close();
    attach_silent_bp_r4(&mut rig.app, 0);
    wait_mix(&mut rig);
    samples.push(record_sample("S1_4min_listen", Some(&rig.app)));

    rig.app.appearance.visual.mode = shell::UiMode::Analyze;
    step_n(&mut rig, 6, 15);
    let rgba = rig.glow.read_fbo_rgba();
    let non_black = rgba.chunks_exact(4).filter(|p| p[0] > 20 || p[1] > 20 || p[2] > 20).count();
    assert!(non_black > 50_000, "OpenGL FBO rendered blank frame (non_black={non_black})");
    println!("R6_GL_VERIFY non_black_pixels={non_black} / {}", 1300 * 860);
    samples.push(record_sample("S1_4min_analyze_mix", Some(&rig.app)));

    rig.app.spectrum_window.channel_view = spectrum::channels::ChannelView::Split;
    wait_lr(&mut rig);
    samples.push(record_sample("S1_4min_analyze_split_lr", Some(&rig.app)));

    rig.app.spectrum_window.whole_track.open = true;
    rig.app.spectrum_window.whole_track.plane = spectrum::wholetrack_ui::Plane::Mix;
    wait_wt(&mut rig);
    samples.push(record_sample("S1_4min_wholetrack_mix", Some(&rig.app)));

    rig.app.spectrum_window.whole_track.plane = spectrum::wholetrack_ui::Plane::Split;
    wait_wt(&mut rig);
    samples.push(record_sample("S1_4min_wholetrack_split", Some(&rig.app)));

    rig.app.spectrum_window.whole_track.close();
    rig.app.spectrum_window.channel_view = spectrum::channels::ChannelView::Mix;
    rig.app.appearance.visual.mode = shell::UiMode::Listen;
    step_n(&mut rig, 6, 15);
    samples.push(record_sample("S1_4min_back_to_listen", Some(&rig.app)));

    // Song 2: YouTube + 1080p video
    attach_silent_bp_r4(&mut rig.app, 1);
    wait_mix(&mut rig);
    step_n(&mut rig, 35, 30);
    samples.push(record_sample("S2_yt_vid_listen", Some(&rig.app)));

    rig.app.appearance.visual.mode = shell::UiMode::Analyze;
    rig.app.spectrum_window.channel_view = spectrum::channels::ChannelView::Split;
    wait_lr(&mut rig);
    step_n(&mut rig, 10, 25);
    samples.push(record_sample("S2_yt_vid_analyze_lr", Some(&rig.app)));

    rig.app.appearance.visual.mode = shell::UiMode::Listen;
    rig.app.spectrum_window.channel_view = spectrum::channels::ChannelView::Mix;
    rig.app.toggle_play_pause();
    step_n(&mut rig, 15, 25);
    samples.push(record_sample("S2_yt_vid_paused", Some(&rig.app)));

    // Song 3: 7-min FLAC
    rig.app.appearance.visual.mode = shell::UiMode::Listen;
    attach_silent_bp_r4(&mut rig.app, 2);
    wait_mix(&mut rig);
    step_n(&mut rig, 15, 25);
    samples.push(record_sample("S3_7min_listen", Some(&rig.app)));

    rig.app.appearance.visual.mode = shell::UiMode::Analyze;
    step_n(&mut rig, 6, 15);
    samples.push(record_sample("S3_7min_analyze_mix", Some(&rig.app)));

    rig.app.spectrum_window.channel_view = spectrum::channels::ChannelView::Split;
    wait_lr(&mut rig);
    samples.push(record_sample("S3_7min_analyze_split_lr", Some(&rig.app)));

    rig.app.spectrum_window.whole_track.open = true;
    rig.app.spectrum_window.whole_track.plane = spectrum::wholetrack_ui::Plane::Split;
    wait_wt(&mut rig);
    samples.push(record_sample("S3_7min_wholetrack_split", Some(&rig.app)));

    rig.app.spectrum_window.whole_track.close();
    rig.app.stop();
    rig.app.current_index = None;
    step_n(&mut rig, 10, 20);
    samples.push(record_sample("S4_stopped_idle", Some(&rig.app)));

    // Also capture 8 s settled post-video idle (MF frees within 3-4 s per REPORT_VIDEOMEM).
    std::thread::sleep(Duration::from_secs(8));
    step_n(&mut rig, 4, 20);
    samples.push(record_sample("S4_stopped_idle_8s", Some(&rig.app)));

    if let Ok(out) = std::env::var("MOOSIK_R6_OUT") {
        std::fs::write(&out, serde_json::to_string_pretty(&samples).unwrap()).unwrap();
        println!("R6_GL_MEM_SAVED {out}");
    }
}

/// Round 6 Item 4 (Frame cost): per-stage real OpenGL (`egui_glow`) frame timing
/// (update, tessellate, gl paint + texture upload, glFinish), allocations, and UI cycles.
#[test]
#[ignore = "Round 6 Item 4: real glow/OpenGL hidden offscreen frame cost"]
#[cfg(windows)]
fn r6_item4_glow_frame_cost() {
    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac = songs_dir.join("flac_48k_a.flac");
    assert!(flac.is_file(), "missing {}", flac.display());

    let tmp = std::env::temp_dir().join(format!("moosik_r6_glow_fc_{}", std::process::id()));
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

    let mut rig = GlowRig::new(1300, 860, |cc| MoosikApp::new(cc));
    println!(
        "R6_GL_INFO vendor={:?} renderer={:?} version={:?}",
        rig.glow.vendor, rig.glow.renderer, rig.glow.version
    );
    {
        let st = &mut rig.app;
        st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
        st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
        st.spectrum_window.analyzer.aslt_cfg = aslt_cfg;
        st.refresh_hz = 60.0;
        st.spectrum_window.max_fps = 60.0;
        st.appearance.lyrics_auto = false;
        st.root_ever_visible = true;
        st.occluded_override = Some(false);
        st.win32_flags_override = Some((true, false));
    }
    attach_silent_bp_track(&mut rig.app, 0);

    let clock = Instant::now();
    let measure = |rig: &mut GlowRig, label: &str, mode: shell::UiMode, occluded: bool, eq_on: bool| {
        rig.app.appearance.visual.mode = mode;
        rig.app.occluded_override = Some(occluded);
        rig.app.spectrum_window.show_eq = eq_on;
        rig.app.spectrum_window.set_eq_enabled(eq_on);
        rig.app.shell.clear_found_toast_for_test();
        for _ in 0..60 {
            let _ = rig.step_timed(clock.elapsed().as_secs_f64() + 10.0);
            std::thread::sleep(Duration::from_millis(8));
        }
        let n = 120usize;
        let (mut ups, mut tess, mut paints, mut fins) = (
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
            Vec::with_capacity(n),
        );
        let _ = alloc_probe::take_bytes();
        let mut allocs = 0u64;
        let mut cyc_total = 0u64;
        for _ in 0..n {
            let a = alloc_probe::arm();
            let c0 = cycles::this_thread();
            let (u, t, p, f) = rig.step_timed(clock.elapsed().as_secs_f64() + 10.0);
            cyc_total += cycles::this_thread().saturating_sub(c0);
            allocs += alloc_probe::disarm(a);
            ups.push(u);
            tess.push(t);
            paints.push(p);
            fins.push(f);
            std::thread::sleep(Duration::from_millis(8));
        }
        let bytes = alloc_probe::take_bytes();
        let med = |mut v: Vec<f64>| {
            v.sort_by(|a, b| a.total_cmp(b));
            v[v.len() / 2]
        };
        let (mu, mt, mp, mf) = (med(ups), med(tess), med(paints), med(fins));
        rig.glow.assert_hidden();
        println!(
            "R6_GL_FRAME [{:<20}] update={:6.1}us tess={:6.1}us gl_paint={:6.1}us gl_finish={:6.1}us total={:6.1}us | Mcyc/f={:5.2} allocs/f={:6.1} KB/f={:7.1}",
            label,
            mu,
            mt,
            mp,
            mf,
            mu + mt + mp + mf,
            cyc_total as f64 / n as f64 / 1e6,
            allocs as f64 / n as f64,
            bytes as f64 / 1024.0 / n as f64,
        );
    };

    measure(&mut rig, "analyze_play", shell::UiMode::Analyze, false, false);
    measure(&mut rig, "analyze_play_eq", shell::UiMode::Analyze, false, true);
    // The Line style with its gradient and glow (1.6.4 r7), then back to Bars.
    rig.app.spectrum_window.style = spectrum::VizStyle::Line;
    measure(&mut rig, "analyze_play_line", shell::UiMode::Analyze, false, false);
    rig.app.spectrum_window.style = spectrum::VizStyle::Bars;
    measure(&mut rig, "listen_play", shell::UiMode::Listen, false, false);
    // The Listen visualizer (1.6.4), each look.
    rig.app.shell.viz.open = true;
    for (style, label) in [(0u8, "listen_viz_halo"), (1, "listen_viz_waves"), (2, "listen_viz_aurora")] {
        rig.app.appearance.visual.viz_style = style;
        measure(&mut rig, label, shell::UiMode::Listen, false, false);
    }
    rig.app.shell.viz.open = false;
    measure(&mut rig, "occluded_play", shell::UiMode::Analyze, true, false);
    // The Library's queue, a screenful of rows, polished (1.6.4) and classic.
    for _ in 0..39 {
        let t = rig.app.playlist[0].clone();
        rig.app.playlist.push(t);
    }
    rig.app.appearance.visual.song_rows = true;
    measure(&mut rig, "library_play_rows", shell::UiMode::Library, false, false);
    rig.app.appearance.visual.song_rows = false;
    measure(&mut rig, "library_play_classic", shell::UiMode::Library, false, false);
    // Library album wall (400 albums, playing, motion + playing badge on).
    let wall_songs: Vec<_> = (0..4000u32)
        .map(|i| crate::library::Song {
            path: if i == 13 { flac.clone() } else { PathBuf::from(format!("Z:/none/{i}.flac")) },
            size: 1,
            mtime: 1,
            title: format!("Song {i}"),
            artist: format!("Artist {}", i / 40),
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
    rig.app.use_library(crate::library::Library { folders: vec![tmp.clone()], songs: wall_songs, ..Default::default() });
    rig.app.set_library_view_albums_for_test();
    rig.app.appearance.visual.song_rows = true;
    rig.app.appearance.visual.album_wall_motion = true;
    rig.app.appearance.visual.album_wall_playing = true;
    measure(&mut rig, "library_play_wall", shell::UiMode::Library, false, false);

    rig.app.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

fn compare_or_save_rgba(name: &str, img: &image::RgbaImage) {
    let dir = Path::new(R6_REF_DIR);
    let _ = std::fs::create_dir_all(dir);
    let path = dir.join(format!("{name}.rgba"));
    let raw = img.as_raw();
    if std::env::var("MOOSIK_R6_SAVE_REF").ok().as_deref() == Some("1") {
        std::fs::write(&path, raw).expect("save ref rgba");
        println!("R6_PIXEL_SAVED {} ({}x{}, {} bytes)", path.display(), img.width(), img.height(), raw.len());
        return;
    }
    let expected = std::fs::read(&path).unwrap_or_else(|e| {
        panic!("missing reference snapshot {} (run with MOOSIK_R6_SAVE_REF=1 on baseline first): {e}", path.display())
    });
    assert_eq!(raw.len(), expected.len(), "dimension mismatch for {name}");
    let mut diff_px = 0usize;
    let mut max_ch = 0u8;
    let mut first_diff = None;
    for (idx, (a, b)) in raw.chunks_exact(4).zip(expected.chunks_exact(4)).enumerate() {
        if a != b {
            diff_px += 1;
            for k in 0..4 {
                max_ch = max_ch.max(a[k].abs_diff(b[k]));
            }
            if first_diff.is_none() {
                let x = idx as u32 % img.width();
                let y = idx as u32 / img.width();
                first_diff = Some((x, y, a, b));
            }
        }
    }
    println!(
        "R6_PIXEL_CHECK [{:<20}] diff_pixels={} / {} max_channel_diff={} first={:?}",
        name,
        diff_px,
        img.width() * img.height(),
        max_ch,
        first_diff,
    );
    assert_eq!(diff_px, 0, "pixel mismatch on {name}: {diff_px} pixels differ (max_ch={max_ch}, first={first_diff:?})");
}

/// Deterministic headless wgpu pixel-parity harness for Items 1, 2, and 3:
/// saves/compares Analyze, Listen, and first-uncovered frames after occlusion.
#[test]
#[ignore = "Round 6 Items 1-3: headless wgpu pixel-parity verification"]
#[cfg(windows)]
fn r6_pixel_parity_wgpu() {
    use egui_kittest::Harness;

    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac = songs_dir.join("flac_48k_a.flac");
    assert!(flac.is_file(), "missing {}", flac.display());

    let tmp = std::env::temp_dir().join(format!("moosik_r6_px_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let m = moosik_dir();
    let _ = std::fs::remove_dir_all(&m);
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&flac]).unwrap()).unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.5,"loop_mode":"RepeatOne"}"#).unwrap();
    let mut app_cfg = load_appearance(&m);
    app_cfg.visual.modern = true;
    app_cfg.visual.mode = shell::UiMode::Analyze;
    app_cfg.visual.animations = false;
    app_cfg.visual.ambient_drift = false;
    app_cfg.visual.match_refresh = false;
    app_cfg.visual.stereo_panel = false;
    app_cfg.visual.harmony_panel = false;
    app_cfg.video_listen = false;
    app_cfg.video_spectrum = false;
    app_cfg.lyrics_auto = false;
    save_appearance(&m, &app_cfg);

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &flac, 48_000, &aslt_cfg);

    let build_scene = |mode: shell::UiMode| {
        let mut h = Harness::builder()
            .with_size(egui::vec2(1300.0, 860.0))
            .with_step_dt(1.0 / 60.0)
            .wgpu()
            .build_eframe(|cc| MoosikApp::new(cc));
        {
            let st = h.state_mut();
            st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
            st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
            st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
            st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
            st.spectrum_window.analyzer.aslt_cfg = aslt_cfg.clone();
            st.appearance.visual.mode = mode;
            st.appearance.visual.animations = false;
            st.appearance.visual.ambient_drift = false;
            st.appearance.lyrics_auto = false;
            st.root_ever_visible = true;
            st.occluded_override = Some(false);
            st.win32_flags_override = Some((true, false));
            st.current_index = Some(0);
            st.play_state = PlayState::Paused;
            st.seek_pos = 0.25;
            st.spectrum_window.on_play_live(&flac, 48_000, Some(48_000));
            st.spectrum_window.show_eq = true;
            st.spectrum_window.set_eq_enabled(true);
            // Deterministic synthetic waveform so seek_bar_ui wave_mesh is exercised.
            st.spectrum_window.waveform = Some(
                (0..400).map(|i| 0.2 + 0.7 * ((i as f32 * 0.13).sin().abs())).collect(),
            );
        }
        // Let async cache load finish and settle deterministically.
        let t0 = Instant::now();
        while h.state().spectrum_window.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(5) {
            h.input_mut().time = Some(10.0);
            h.step();
            std::thread::sleep(Duration::from_millis(10));
        }
        // Pin deterministic state so wall-clock jitter cannot shift a single pixel.
        let pin = |h: &mut Harness<'_, MoosikApp>| {
            let st = h.state_mut();
            st.shell.clear_found_toast_for_test();
            st.spectrum_window.analyzer.snap_pre_to(42.0);
            st.spectrum_window.set_fps_for_test(60.0);
            st.spectrum_window.momentary_lufs = -14.2;
            st.seek_pos = 0.25;
            h.input_mut().time = Some(10.0);
        };
        for _ in 0..6 {
            pin(&mut h);
            h.step();
        }
        pin(&mut h);
        h.step();
        h
    };

    // 1. Visible Analyze
    {
        let mut h = build_scene(shell::UiMode::Analyze);
        let img = h.render().expect("wgpu render analyze");
        compare_or_save_rgba("analyze_visible", &img);

        // Occlude for 10 ticks, then uncover and capture the VERY FIRST uncovered frame!
        h.state_mut().occluded_override = Some(true);
        for k in 0..10 {
            h.input_mut().time = Some(10.25 + k as f64 * 0.25);
            h.step();
        }
        h.state_mut().occluded_override = Some(false);
        h.state_mut().spectrum_window.analyzer.snap_pre_to(42.0);
        h.state_mut().spectrum_window.set_fps_for_test(60.0);
        h.state_mut().spectrum_window.momentary_lufs = -14.2;
        h.state_mut().seek_pos = 0.25;
        h.input_mut().time = Some(13.0);
        h.step();
        let img_unc = h.render().expect("wgpu render uncover_analyze");
        compare_or_save_rgba("analyze_uncover_frame1", &img_unc);
        h.state_mut().stop();
    }

    // 2. Visible Listen
    {
        let mut h = build_scene(shell::UiMode::Listen);
        let img = h.render().expect("wgpu render listen");
        compare_or_save_rgba("listen_visible", &img);

        h.state_mut().occluded_override = Some(true);
        for k in 0..10 {
            h.input_mut().time = Some(10.25 + k as f64 * 0.25);
            h.step();
        }
        h.state_mut().occluded_override = Some(false);
        h.state_mut().spectrum_window.analyzer.snap_pre_to(42.0);
        h.state_mut().spectrum_window.set_fps_for_test(60.0);
        h.state_mut().spectrum_window.momentary_lufs = -14.2;
        h.state_mut().seek_pos = 0.25;
        h.input_mut().time = Some(13.0);
        h.step();
        let img_unc = h.render().expect("wgpu render uncover_listen");
        compare_or_save_rgba("listen_uncover_frame1", &img_unc);
        h.state_mut().stop();
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

/// Round 6 Item 2: prove via real hidden OpenGL/glow FBO that:
/// 1. Occluded frames skip paint (`tess == 0`, `gl_finish == 0`) AND leave the
///    rendered FBO front buffer 100% pixel-identical (never cleared/blank).
/// 2. Cached text galleys survive 10 occluded ticks without eviction.
/// 3. Uncovering repaints Frame 1 cleanly with updated state (and pending
///    screenshot forces painting even while occluded).
#[test]
#[ignore = "Round 6 Item 2: real glow/OpenGL occluded front-buffer and uncover proof"]
#[cfg(windows)]
fn r6_item2_occluded_front_buffer_and_uncover() {
    let songs_dir = PathBuf::from(SCRATCH_SONGS);
    let flac = songs_dir.join("flac_48k_a.flac");
    assert!(flac.is_file(), "missing {}", flac.display());

    let tmp = std::env::temp_dir().join(format!("moosik_r6_occl_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();

    let m = moosik_dir();
    let _ = std::fs::remove_dir_all(&m);
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&flac]).unwrap()).unwrap();
    std::fs::write(m.join("player.json"), r#"{"volume":0.5,"loop_mode":"RepeatOne"}"#).unwrap();
    let mut app_cfg = load_appearance(&m);
    app_cfg.visual.modern = true;
    app_cfg.visual.mode = shell::UiMode::Analyze;
    app_cfg.visual.animations = false;
    app_cfg.visual.ambient_drift = false;
    app_cfg.lyrics_auto = false;
    save_appearance(&m, &app_cfg);

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &flac, 48_000, &aslt_cfg);

    let mut rig = GlowRig::new(1300, 860, |cc| MoosikApp::new(cc));
    {
        let st = &mut rig.app;
        st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
        st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
        st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
        st.spectrum_window.analyzer.aslt_cfg = aslt_cfg;
        st.appearance.visual.mode = shell::UiMode::Analyze;
        st.root_ever_visible = true;
        st.occluded_override = Some(false);
        st.win32_flags_override = Some((true, false));
        st.current_index = Some(0);
        st.play_state = PlayState::Paused;
        st.seek_pos = 0.25;
        st.spectrum_window.on_play_live(&flac, 48_000, Some(48_000));
    }

    for k in 0..8 {
        let _ = rig.step_timed(10.0 + k as f64 * 0.05);
    }
    let galleys_before = rig.ctx.fonts(|f| f.num_galleys_in_cache());
    assert!(galleys_before > 10, "expected cached galleys, got {galleys_before}");
    let fbo_before = rig.glow.read_fbo_rgba();
    let non_black_before = fbo_before.chunks_exact(4).filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8).count();
    assert!(non_black_before > 50_000, "expected rendered UI, got {non_black_before}");

    // 10 occluded ticks: must skip GL paint and preserve FBO & galley cache.
    rig.app.occluded_override = Some(true);
    for k in 0..10 {
        let (_u, t, _p, f) = rig.step_timed(10.5 + k as f64 * 0.25);
        assert_eq!(f, 0.0, "occluded tick {k} must not run GL paint/glFinish (t={t}us)");
    }
    let galleys_occluded = rig.ctx.fonts(|f| f.num_galleys_in_cache());
    assert_eq!(
        galleys_occluded, galleys_before,
        "occluded ticks must preserve galley cache ({galleys_occluded} vs {galleys_before})"
    );
    let fbo_during_occlusion = rig.glow.read_fbo_rgba();
    assert_eq!(
        fbo_during_occlusion, fbo_before,
        "occluded ticks must leave front buffer pixel-identical (never blanked)"
    );

    // Pending screenshot while occluded MUST paint instead of skipping.
    eframe::moosik_counters::set_root_screenshot_pending(true);
    let (_u, _t, _p, f_shot) = rig.step_timed(13.25);
    eframe::moosik_counters::set_root_screenshot_pending(false);
    assert!(f_shot > 0.0, "pending screenshot while occluded must still paint");

    // Uncover: Frame 1 must paint cleanly with updated state (show EQ strip + new LUFS).
    rig.app.occluded_override = Some(false);
    rig.app.spectrum_window.show_eq = true;
    rig.app.spectrum_window.momentary_lufs = -8.5;
    let (_u, _t, _p, f_unc) = rig.step_timed(13.5);
    assert!(f_unc > 0.0, "uncover Frame 1 must paint immediately");
    let fbo_after = rig.glow.read_fbo_rgba();
    let non_black_after = fbo_after.chunks_exact(4).filter(|p| p[0] > 8 || p[1] > 8 || p[2] > 8).count();
    assert!(non_black_after > 50_000, "uncover Frame 1 must be non-blank ({non_black_after})");
    let uncover_changed_px = fbo_after
        .chunks_exact(4)
        .zip(fbo_before.chunks_exact(4))
        .filter(|(a, b)| a != b)
        .count();
    assert!(
        uncover_changed_px > 1000,
        "uncover Frame 1 must reflect updated state (only {uncover_changed_px} px changed)"
    );
    rig.glow.assert_hidden();
    println!(
        "R6_ITEM2_GL_OCCL_OK galleys={galleys_before}->{galleys_occluded} fbo_unchanged_while_occluded=true uncover_non_black={non_black_after} uncover_changed_px={uncover_changed_px}"
    );

    rig.app.stop();
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Round 7: the shader backdrop (`shader_bg`), drawn by egui_glow on the
/// hidden OpenGL 3.3 rig as the app draws it: the page's colour, the layers,
/// the veil.
#[cfg(windows)]
mod r7_shader_bg {
    use super::hidden_glow::HiddenGlow;
    use crate::shader_bg::{self, Look, ShaderBg};
    use eframe::glow::{self, HasContext as _};
    use egui::{Color32, Pos2, Rect, Vec2};
    use std::sync::Arc;

    const BG_DARK: Color32 = Color32::from_rgb(0x0a, 0x0c, 0x10);
    const BG_LIGHT: Color32 = Color32::from_rgb(0xf2, 0xf3, 0xf5);

    /// A cover made as `ArtCache::decode` makes the backdrop: 40×40, blurred.
    fn ambient(cover: &image::RgbaImage) -> egui::ColorImage {
        let small = image::imageops::resize(cover, 40, 40, image::imageops::FilterType::Triangle);
        let soft = image::imageops::blur(&small, 4.0);
        egui::ColorImage { size: [40, 40], pixels: soft.pixels().map(|p| Color32::from_rgb(p.0[0], p.0[1], p.0[2])).collect() }
    }

    /// Red on the left, blue on the right.
    fn split_cover() -> image::RgbaImage {
        image::RgbaImage::from_fn(256, 256, |x, _| if x < 128 { image::Rgba([200, 40, 60, 255]) } else { image::Rgba([40, 60, 200, 255]) })
    }

    /// Something like an album cover: a dusk sky, a sun, a teal sea.
    fn dusk_cover() -> image::RgbaImage {
        image::RgbaImage::from_fn(512, 512, |x, y| {
            let (fx, fy) = (x as f32 / 511.0, y as f32 / 511.0);
            let sun = ((fx - 0.62).powi(2) + (fy - 0.42).powi(2)).sqrt() < 0.13;
            let c = if sun {
                [255.0, 196.0, 92.0]
            } else if fy > 0.6 {
                [20.0 + 30.0 * fx, 110.0 - 40.0 * (fy - 0.6), 130.0]
            } else {
                [90.0 + 160.0 * fy, 40.0 + 40.0 * fy, 140.0 - 60.0 * fy]
            };
            image::Rgba([c[0] as u8, c[1] as u8, c[2] as u8, 255])
        })
    }

    struct Rig {
        hidden: HiddenGlow,
        ctx: egui::Context,
        tex: egui::TextureHandle,
        bg: Arc<ShaderBg>,
        screen: Rect,
    }

    impl Rig {
        fn new(w: u32, h: u32, cover: &image::RgbaImage) -> Self {
            let hidden = HiddenGlow::new(w, h);
            let ctx = egui::Context::default();
            let tex = ctx.load_texture("cover", ambient(cover), egui::TextureOptions::LINEAR);
            let bg = ShaderBg::new(&hidden.gl).expect("the shader on OpenGL 3.3");
            Self { hidden, ctx, tex, bg, screen: Rect::from_min_size(Pos2::ZERO, Vec2::new(w as f32, h as f32)) }
        }

        /// The backdrop's rectangle as `paint_backdrop` lays it out at drift `d`.
        fn rect(&self, d: f32) -> Rect {
            let s = self.screen;
            s.expand2(s.size() * 0.18).translate(Vec2::new((d * 0.05).sin() * 40.0, (d * 0.037).cos() * 30.0))
        }

        fn look(&self, d: f32, alpha: f32) -> Look {
            Look { rect: self.rect(d), time: d, energy: 0.0, flow: 1.0, grain: shader_bg::grain_for(0.35), alpha }
        }

        /// Paints one frame (on the card when `shader`, else as today) and
        /// returns how long the card took, in ns.
        fn paint(&mut self, shader: bool, layers: &[Look], page: Color32, veil: f32) -> u64 {
            let mut input = egui::RawInput { screen_rect: Some(self.screen), ..Default::default() };
            input.viewports.entry(egui::ViewportId::ROOT).or_default().native_pixels_per_point = Some(1.0);
            let (bg, tex, screen) = (self.bg.clone(), self.tex.id(), self.screen);
            let out = self.ctx.run(input, |ctx| {
                let p = ctx.layer_painter(egui::LayerId::background());
                p.rect_filled(screen, 0.0, page);
                for l in layers {
                    if shader {
                        p.add(shader_bg::callback(&bg, tex, screen, *l));
                    } else {
                        crate::shell::flow_image(&p, tex, l.rect, l.alpha, l.time, l.flow > 0.5);
                    }
                }
                p.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(page.r(), page.g(), page.b(), (veil * 255.0) as u8));
            });
            let prims = self.ctx.tessellate(out.shapes, out.pixels_per_point);
            let gl = self.hidden.gl.clone();
            self.hidden.bind_fbo();
            unsafe {
                let q = gl.create_query().unwrap();
                gl.begin_query(glow::TIME_ELAPSED, q);
                self.hidden.painter.clear(self.hidden.size, [0.0, 0.0, 0.0, 1.0]);
                self.hidden.painter.paint_and_update_textures(self.hidden.size, 1.0, &prims, &out.textures_delta);
                gl.end_query(glow::TIME_ELAPSED);
                let ns = gl.get_query_parameter_u32(q, glow::QUERY_RESULT) as u64;
                gl.delete_query(q);
                ns
            }
        }

        fn shot(&mut self, shader: bool, layers: &[Look], page: Color32, veil: f32) -> image::RgbaImage {
            self.paint(shader, layers, page, veil);
            self.hidden.finish();
            let [w, h] = self.hidden.size;
            let mut img = image::RgbaImage::from_raw(w, h, self.hidden.read_fbo_rgba()).unwrap();
            image::imageops::flip_vertical_in_place(&mut img);
            img
        }
    }

    fn mean(img: &image::RgbaImage, x0: u32, x1: u32) -> [f32; 3] {
        let mut s = [0.0; 3];
        let mut n = 0.0;
        for y in 0..img.height() {
            for x in x0..x1 {
                let p = img.get_pixel(x, y).0;
                (0..3).for_each(|k| s[k] += p[k] as f32);
                n += 1.0;
            }
        }
        s.map(|v| v / n)
    }

    /// The shader backdrop is a function of its look alone (paused: the same
    /// picture, no motion), it moves with the drift and swells with the
    /// energy, its colours and their places come from the cover, and at no
    /// opacity it leaves the page as it was.
    #[test]
    fn r7_shader_backdrop_follows_the_cover_and_is_still_when_paused() {
        let mut rig = Rig::new(320, 200, &split_cover());
        let look = rig.look(12.0, 1.0);
        let a = rig.shot(true, &[look], BG_DARK, 0.0);
        assert_eq!(a, rig.shot(true, &[look], BG_DARK, 0.0), "the same look, the same picture");
        assert_ne!(a, rig.shot(true, &[rig.look(17.0, 1.0)], BG_DARK, 0.0), "it moves with the drift");
        assert_ne!(a, rig.shot(true, &[Look { energy: 1.0, ..look }], BG_DARK, 0.0), "it swells with the music");
        let (l, r) = (mean(&a, 0, 100), mean(&a, 220, 320));
        assert!(l[0] > l[2] + 40.0 && r[2] > r[0] + 40.0, "red on the left, blue on the right: {l:?} {r:?}");
        assert!(a.pixels().all(|p| p.0[1] < 120), "no colour the cover does not have");
        let none = rig.shot(false, &[], BG_DARK, 0.35);
        assert_eq!(rig.shot(true, &[Look { alpha: 0.0, ..look }], BG_DARK, 0.35), none, "nothing at no opacity");
        assert_ne!(rig.shot(true, &[look], BG_DARK, 0.35), none);
    }

    /// What the backdrop costs the graphics card at 1300×860 (GL timer
    /// query): nothing but the page, today's layers, the shader (one layer,
    /// and two while tracks cross-fade). Saves before/after pictures.
    #[test]
    #[ignore = "r7: GPU cost and pictures of the shader backdrop"]
    fn r7_shader_backdrop_gpu_cost() {
        let mut rig = Rig::new(1300, 860, &dusk_cover());
        println!("R7_GL_INFO {:?} {:?} {:?}", rig.hidden.vendor, rig.hidden.renderer, rig.hidden.version);
        let n = 240;
        let mut run = |rig: &mut Rig, label: &str, shader: bool, layers: usize| {
            let mut v: Vec<u64> = (0..n).map(|i| {
                let d = 30.0 + i as f32 / 60.0;
                let ls: Vec<Look> = (0..layers).map(|k| rig.look(d, if k == 0 { 1.0 } else { 0.5 })).collect();
                rig.paint(shader, &ls, BG_DARK, 0.35)
            }).collect();
            v.sort_unstable();
            let (med, p95) = (v[n / 2] as f64 / 1000.0, v[n * 95 / 100] as f64 / 1000.0);
            println!("R7_SHADER_BG_GPU [{label:<22}] median={med:7.1}us p95={p95:7.1}us");
            med
        };
        let plain = run(&mut rig, "page+veil only", false, 0);
        let cpu = run(&mut rig, "today (flow images)", false, 1);
        let one = run(&mut rig, "shader, 1 layer", true, 1);
        let two = run(&mut rig, "shader, cross-fade", true, 2);
        println!("R7_SHADER_BG_GPU backdrop alone: today {:.1}us, shader {:.1}us, cross-fade {:.1}us", cpu - plain, one - plain, two - plain);
        let dir = std::path::Path::new(r"C:\Users\PC\Programming\moosik-v160-home\notes-164-visual-r7\agents\shader-bg-shots");
        std::fs::create_dir_all(dir).unwrap();
        for (name, page, veil, k) in [("dark", BG_DARK, 0.35, 1.0), ("light", BG_LIGHT, 0.45, 0.75), ("dark-noveil", BG_DARK, 0.0, 1.0)] {
            let look = Look { grain: shader_bg::grain_for(veil), alpha: k, ..rig.look(40.0, 1.0) };
            rig.shot(false, &[look], page, veil).save(dir.join(format!("before-{name}.png"))).unwrap();
            rig.shot(true, &[look], page, veil).save(dir.join(format!("after-{name}.png"))).unwrap();
        }
        let swell = Look { energy: 1.0, grain: shader_bg::grain_for(0.35), ..rig.look(40.0, 1.0) };
        rig.shot(true, &[swell], BG_DARK, 0.35).save(dir.join("after-dark-energy1.png")).unwrap();
        rig.hidden.assert_hidden();
    }
}
