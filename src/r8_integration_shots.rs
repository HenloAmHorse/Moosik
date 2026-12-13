//! Round 8 (Gemini brief, Item 1): headless wgpu integration screenshots of
//! the merged app across every screen, dark & light, cover-tinted & plain.
//!
//! Run by exact name:
//! `MOOSIK_R8_SHOTS=<dir> cargo test r8_integration_shots::r8_integration_shots -- --exact --ignored --nocapture`

use super::r3_bench_tests::{seed_spectrum_cache, SCRATCH_SONGS};
use super::*;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn synthetic_cover(c0: [u8; 3], c1: [u8; 3], accent: [u8; 3], seed: u32) -> (egui::ColorImage, egui::ColorImage, Color32) {
    let side = 256usize;
    let mut px = vec![Color32::BLACK; side * side];
    for y in 0..side {
        let v = y as f32 / (side - 1) as f32;
        for x in 0..side {
            let u = x as f32 / (side - 1) as f32;
            let dx = u - (0.35 + 0.3 * ((seed as f32 * 0.618).fract()));
            let dy = v - (0.35 + 0.3 * ((seed as f32 * 0.382).fract()));
            let glow = (-((dx * dx + dy * dy) * 7.5)).exp();
            let ring = (((dx * dx + dy * dy).sqrt() * 18.0 + seed as f32).sin() * 0.5 + 0.5) * 0.14;
            let mix = (0.65 * u + 0.35 * v).clamp(0.0, 1.0);
            let ch = |i: usize| -> u8 {
                let base = c0[i] as f32 * (1.0 - mix) + c1[i] as f32 * mix;
                let lit = base * (1.0 - 0.55 * glow) + accent[i] as f32 * (0.65 * glow + ring);
                lit.round().clamp(0.0, 255.0) as u8
            };
            px[y * side + x] = Color32::from_rgb(ch(0), ch(1), ch(2));
        }
    }
    let cover = egui::ColorImage { size: [side, side], pixels: px };
    let aw = 32usize;
    let mut apx = vec![Color32::BLACK; aw * aw];
    for y in 0..aw {
        let v = y as f32 / (aw - 1) as f32;
        for x in 0..aw {
            let u = x as f32 / (aw - 1) as f32;
            let mix = (0.5 * u + 0.5 * v).clamp(0.0, 1.0);
            let ch = |i: usize| -> u8 {
                ((c0[i] as f32 * (1.0 - mix) + c1[i] as f32 * mix) * 0.75 + accent[i] as f32 * 0.25)
                    .round()
                    .clamp(0.0, 255.0) as u8
            };
            apx[y * aw + x] = Color32::from_rgb(ch(0), ch(1), ch(2));
        }
    }
    let ambient = egui::ColorImage { size: [aw, aw], pixels: apx };
    (cover, ambient, Color32::from_rgb(accent[0], accent[1], accent[2]))
}

fn inject_art(
    app: &mut MoosikApp,
    ctx: &egui::Context,
    path: &Path,
    c0: [u8; 3],
    c1: [u8; 3],
    accent: [u8; 3],
    seed: u32,
) -> Color32 {
    let (img, amb, acc) = synthetic_cover(c0, c1, accent, seed);
    let tex = ctx.load_texture(format!("r8_cover_{seed}"), img, egui::TextureOptions::LINEAR);
    let amb_tex = ctx.load_texture(format!("r8_amb_{seed}"), amb, egui::TextureOptions::LINEAR);
    app.art_cache.entries.insert(
        path.to_path_buf(),
        ArtEntry::Loaded { texture: tex, width: 256, height: 256, accent: acc, ambient: amb_tex },
    );
    app.art_cache.last_hit = None;
    acc
}

fn sample_magnitudes() -> Vec<f32> {
    (0..128)
        .map(|i| {
            let u = i as f32 / 128.0;
            (0.92 - 0.52 * u + 0.16 * (u * 19.0 + 0.7).sin() + 0.08 * (u * 41.0).cos()).clamp(0.05, 1.0)
        })
        .collect()
}

fn sample_waveform() -> Vec<f32> {
    (0..400)
        .map(|i| 0.22 + 0.68 * ((i as f32 * 0.11).sin().abs() * 0.7 + (i as f32 * 0.037).cos().abs() * 0.3))
        .collect()
}

#[test]
#[ignore = "Round 8 Item 1: merged app headless wgpu integration screenshots"]
fn r8_integration_shots() {
    use egui_kittest::Harness;

    let out_dir = PathBuf::from(
        std::env::var("MOOSIK_R8_SHOTS").unwrap_or_else(|_| {
            r"C:\Users\PC\.gemini\antigravity\brain\06849ea9-5f81-422e-b395-7e4699fc69fe\scratch\r8_shots".to_string()
        }),
    );
    std::fs::create_dir_all(&out_dir).unwrap();

    let src_flac = PathBuf::from(SCRATCH_SONGS).join("flac_48k_a.flac");
    assert!(src_flac.is_file(), "missing {}", src_flac.display());

    let tmp = std::env::temp_dir().join(format!("moosik_r8_shots_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    let songs_dir = tmp.join("music");
    std::fs::create_dir_all(&cache_dir).unwrap();
    std::fs::create_dir_all(&songs_dir).unwrap();

    // Main track with a real synced .lrc sidecar (Latin + Traditional Chinese + Japanese).
    let main_flac = songs_dir.join("01_midnight_echoes.flac");
    std::fs::copy(&src_flac, &main_flac).unwrap();
    let lrc = "\
[00:00.00]Midnight over harbour lights
[00:18.00]東京の夜に響くメロディ
[00:36.00]星光落在潮濕的街道上 — 記得那首未完的歌
[00:54.00]Hold the quiet chord before the chorus breaks
[01:12.00]Every overtone fades gently into dawn
[01:30.00]直到天亮之前我們都不必道別
";
    std::fs::write(main_flac.with_extension("lrc"), lrc).unwrap();

    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &main_flac, 48_000, &aslt_cfg);

    // Rich sample library (8 albums, mix of English & CJK names).
    let album_specs: &[(&str, &str, u32, [u8; 3], [u8; 3], [u8; 3])] = &[
        ("Midnight Echoes", "Harbour Trio", 2024, [0x48, 0x1a, 0x2a], [0x1c, 0x26, 0x42], [0xd8, 0x76, 0x82]),
        ("東京夜景 · Nocturne", "東京事変", 2021, [0x15, 0x2c, 0x44], [0x3c, 0x1f, 0x52], [0x6e, 0xb6, 0xf2]),
        ("自傳 · History of Tomorrow", "五月天", 2016, [0x3a, 0x28, 0x14], [0x6c, 0x3b, 0x1e], [0xe8, 0xa8, 0x58]),
        ("Glass Conservatory", "Nils Frahm", 2022, [0x16, 0x3a, 0x32], [0x26, 0x52, 0x48], [0x6c, 0xd4, 0xa8]),
        ("Velvet Horizon", "Mina Park", 2023, [0x4a, 0x22, 0x46], [0x24, 0x18, 0x3a], [0xc8, 0x7c, 0xe0]),
        ("North Sea Sketches", "Ólafur Arnalds", 2020, [0x1e, 0x2c, 0x3a], [0x3b, 0x4a, 0x5c], [0x8c, 0xb8, 0xdc]),
        ("雨後的吉他", "草東沒有派對", 2019, [0x32, 0x26, 0x1e], [0x1c, 0x22, 0x26], [0xc8, 0x9c, 0x6c]),
        ("Amber Signal", "Ryuichi Ensemble", 2025, [0x4c, 0x1e, 0x14], [0x28, 0x18, 0x1a], [0xf0, 0x84, 0x52]),
    ];

    let mut lib_songs = Vec::new();
    let mut track_paths = Vec::new();
    for (ai, (album, artist, year, _, _, _)) in album_specs.iter().enumerate() {
        for ti in 0..4u32 {
            let p = if ai == 0 && ti == 0 {
                main_flac.clone()
            } else {
                songs_dir.join(format!("alb{ai}_trk{ti}.flac"))
            };
            let title = if ai == 0 && ti == 0 {
                "Harbour Lights (Live at Suntory Hall — Extended Version)".to_string()
            } else if ai == 0 && ti == 1 {
                "Still Water at 3 AM".to_string()
            } else if ai == 1 && ti == 0 {
                "閃光少女 · 夜間演奏版".to_string()
            } else if ai == 2 && ti == 0 {
                "任意門 · 台北小巨蛋現場".to_string()
            } else {
                format!("{album} — Track {}", ti + 1)
            };
            lib_songs.push(library::Song {
                path: p.clone(),
                size: 42_000_000,
                mtime: 1_700_000_000,
                title,
                artist: (*artist).to_string(),
                album: (*album).to_string(),
                album_artist: None,
                year: Some(*year),
                genre: Some("Ambient".into()),
                disc: Some(1),
                track: Some(ti + 1),
                seconds: Some(215.0 + (ai * 17 + ti as usize * 13) as f32),
                added: 1_700_000_000,
            });
            if ti == 0 {
                track_paths.push(p);
            }
        }
    }

    let make_harness = |theme: ThemeMode, mode: shell::UiMode, tint: bool, playing: bool| -> Harness<'static, MoosikApp> {
        let m = moosik_dir();
        let _ = std::fs::remove_dir_all(&m);
        std::fs::create_dir_all(&m).unwrap();
        let mut cfg = load_appearance(&m);
        cfg.theme = theme;
        cfg.visual = shell::VisualSettings::default();
        cfg.visual.modern = true;
        cfg.visual.mode = mode;
        cfg.visual.cover_tint = tint;
        cfg.visual.animations = playing;
        cfg.visual.ambient_drift = false;
        cfg.visual.match_refresh = false;
        cfg.visual.toys = false;
        cfg.video_listen = false;
        cfg.video_spectrum = false;
        cfg.lyrics_auto = false;
        save_appearance(&m, &cfg);

        let mut h = Harness::builder()
            .with_size(egui::vec2(1300.0, 860.0))
            .with_step_dt(1.0 / 60.0)
            .wgpu()
            .build_eframe(|cc| MoosikApp::new(cc));

        let ctx = h.ctx.clone();
        {
            let st = h.state_mut();
            st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
            st.spectrum_window.bar_mapping = spectrum::BarMappingMode::Superlet;
            st.spectrum_window.analyzer.bar_mapping = spectrum::BarMappingMode::Superlet;
            st.spectrum_window.analyzer.aslt_preset = Some(spectrum::aslt::AsltPreset::Standard);
            st.spectrum_window.analyzer.aslt_cfg = aslt_cfg.clone();
            st.appearance.theme = theme;
            apply_theme(&ctx, theme.is_dark());
            st.appearance.visual.mode = mode;
            st.appearance.visual.cover_tint = tint;
            st.appearance.visual.animations = playing;
            st.appearance.visual.ambient_drift = false;
            st.appearance.visual.toys = false;
            st.appearance.lyrics_auto = false;
            st.root_ever_visible = true;
            st.occluded_override = Some(false);
            st.win32_flags_override = Some((true, false));
            st.shell.zoomies = None;
            st.shell.found_toast = None;

            // Populate library & queue
            st.use_library(library::Library {
                folders: vec![songs_dir.clone()],
                songs: lib_songs.clone(),
                ..Default::default()
            });
            let mut queue = Vec::new();
            for s in lib_songs.iter().take(10) {
                let mut t = Track::from_library_song(s.path.clone(), s);
                t.codec = "FLAC";
                t.sample_rate = Some(96_000);
                t.bit_depth = Some(24);
                t.lossless = Some(true);
                queue.push(t);
            }
            st.playlist = queue;
            st.current_index = Some(0);
            st.play_state = if playing { PlayState::Playing } else { PlayState::Paused };
            st.seek_pos = 0.22;
            st.spectrum_window.waveform = Some(sample_waveform());
            st.spectrum_window.analyzer.magnitudes = sample_magnitudes();
            st.spectrum_window.on_play_live(&main_flac, 48_000, Some(48_000));
            st.spectrum_window.set_fps_for_test(60.0);
            st.spectrum_window.momentary_lufs = -13.4;

            // Inject crisp synthetic covers for all 8 albums.
            let mut main_accent = Color32::from_rgb(0xd8, 0x76, 0x82);
            for (ai, (_, _, _, c0, c1, acc)) in album_specs.iter().enumerate() {
                let a = inject_art(st, &ctx, &track_paths[ai], *c0, *c1, *acc, (ai + 1) as u32);
                if ai == 0 {
                    main_accent = a;
                }
            }
            let pinned = if theme.is_dark() { main_accent } else { dim_for_light(main_accent) };
            st.shell.accent_pin = Some(pinned);
            st.track_accent = pinned;
        }

        // Let spectrum cache load and initial transitions settle.
        let t0 = Instant::now();
        while h.state().spectrum_window.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(4) {
            h.input_mut().time = Some(10.0);
            h.step();
            std::thread::sleep(Duration::from_millis(10));
        }
        for k in 0..12 {
            let st = h.state_mut();
            st.shell.found_toast = None;
            st.spectrum_window.analyzer.snap_pre_to(42.0);
            st.spectrum_window.analyzer.magnitudes = sample_magnitudes();
            h.input_mut().time = Some(10.0 + k as f64 / 60.0);
            h.step();
        }
        h
    };

    let save = |h: &mut Harness<'_, MoosikApp>, name: &str| {
        let img = h.render().unwrap_or_else(|e| panic!("wgpu render {name}: {e}"));
        let p = out_dir.join(format!("{name}.png"));
        img.save(&p).unwrap();
        println!("R8_SHOT {}", p.display());
    };

    // 1. Listen (dark/light × tinted/plain, playing so cover_ring & ribbon & lyrics show)
    for (theme, tn) in [(ThemeMode::Dark, "dark"), (ThemeMode::Light, "light")] {
        for (tint, tin) in [(true, "tinted"), (false, "plain")] {
            let mut h = make_harness(theme, shell::UiMode::Listen, tint, true);
            for k in 0..8 {
                let st = h.state_mut();
                st.spectrum_window.analyzer.magnitudes = sample_magnitudes();
                st.shell.found_toast = None;
                h.input_mut().time = Some(12.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, &format!("listen_{tn}_{tin}"));
            h.state_mut().stop();
        }
    }

    // 2. Library: Album wall (dark tinted, light tinted, dark plain), Album page, Songs
    for (theme, tn, tint, tin) in [
        (ThemeMode::Dark, "dark", true, "tinted"),
        (ThemeMode::Light, "light", true, "tinted"),
        (ThemeMode::Dark, "dark", false, "plain"),
    ] {
        let mut h = make_harness(theme, shell::UiMode::Library, tint, false);
        h.state_mut().set_library_view_albums_for_test();
        // Wait for album wall intro (animations=false -> instant) and settle
        for k in 0..6 {
            h.input_mut().time = Some(12.0 + k as f64 / 60.0);
            h.step();
        }
        save(&mut h, &format!("library_wall_{tn}_{tin}"));

        if tint {
            h.state_mut().set_library_view_album_for_test("Midnight Echoes", "Harbour Trio");
            for k in 0..6 {
                h.input_mut().time = Some(13.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, &format!("library_album_{tn}_{tin}"));

            h.state_mut().set_library_view_songs_for_test();
            for k in 0..6 {
                h.input_mut().time = Some(14.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, &format!("library_songs_{tn}_{tin}"));

            if theme.is_dark() {
                // Showcase Item 3: pending covers shimmering beside loaded covers.
                {
                    let st = h.state_mut();
                    st.set_library_view_albums_for_test();
                    st.appearance.visual.animations = true;
                    st.appearance.visual.album_wall_motion = false;
                    st.appearance.visual.skeletons = true;
                    for p in &track_paths[2..5] {
                        st.art_cache.entries.insert(p.clone(), ArtEntry::Pending);
                    }
                }
                for k in 0..6 {
                    h.input_mut().time = Some(15.35 + k as f64 / 60.0);
                    h.step();
                }
                save(&mut h, "library_wall_shimmer_dark_tinted");
            }
        }
        h.state_mut().stop();
    }

    // 3. Analyze: Bars (dark/light, tinted/plain) and Line + EQ (dark tinted)
    for (theme, tn, tint, tin) in [
        (ThemeMode::Dark, "dark", true, "tinted"),
        (ThemeMode::Light, "light", true, "tinted"),
        (ThemeMode::Light, "light", false, "plain"),
    ] {
        let mut h = make_harness(theme, shell::UiMode::Analyze, tint, false);
        h.state_mut().spectrum_window.style = spectrum::VizStyle::Bars;
        h.state_mut().spectrum_window.show_eq = false;
        for k in 0..6 {
            h.state_mut().spectrum_window.analyzer.snap_pre_to(42.0);
            h.input_mut().time = Some(12.0 + k as f64 / 60.0);
            h.step();
        }
        save(&mut h, &format!("analyze_bars_{tn}_{tin}"));

        if theme.is_dark() && tint {
            h.state_mut().spectrum_window.style = spectrum::VizStyle::Line;
            h.state_mut().spectrum_window.show_eq = true;
            h.state_mut().spectrum_window.set_eq_enabled(true);
            for k in 0..6 {
                h.state_mut().spectrum_window.analyzer.snap_pre_to(42.0);
                h.input_mut().time = Some(13.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, "analyze_line_eq_dark_tinted");
        }
        h.state_mut().stop();
    }

    // 4. Settings drawer (Visuals tab, Search results, Toasts) — dark & light tinted
    for (theme, tn) in [(ThemeMode::Dark, "dark"), (ThemeMode::Light, "light")] {
        let mut h = make_harness(theme, shell::UiMode::Listen, true, false);
        {
            let st = h.state_mut();
            st.shell.more_open = true;
            st.appearance.visual.settings_tab = 1; // Look / Visuals
            st.appearance.visual.settings_w = 0.0;
        }
        for k in 0..8 {
            h.input_mut().time = Some(12.0 + k as f64 / 60.0);
            h.step();
        }
        save(&mut h, &format!("settings_visuals_{tn}_tinted"));

        if theme.is_dark() {
            h.state_mut().shell.settings_query = "color".into();
            for k in 0..6 {
                h.input_mut().time = Some(13.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, "settings_search_dark_tinted");
            h.state_mut().shell.settings_query.clear();
        }

        // Stacked toasts (Success with Undo, Warning, long Error) with drawer closed
        h.state_mut().shell.more_open = false;
        let now = 14.0;
        h.state_mut().toasts.push(
            toast::Toast::success("Removed 任意門 · 台北小巨蛋現場").with_action("Undo"),
            now,
        );
        h.state_mut().toasts.push(
            toast::Toast::warning("Exclusive mode unavailable; playing through Windows mixer."),
            now,
        );
        h.state_mut().toasts.push(
            toast::Toast::error(
                "Could not open WASAPI exclusive stream on DAC (48 kHz / 24-bit): device is currently held by another application.",
            ),
            now,
        );
        for k in 0..6 {
            h.input_mut().time = Some(now + k as f64 / 60.0);
            h.step();
        }
        save(&mut h, &format!("settings_toast_{tn}_tinted"));
        if theme.is_dark() {
            h.state_mut().toasts.clear(14.5);
            h.state_mut().shell.keys_open = true;
            for k in 0..4 {
                h.input_mut().time = Some(15.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, "keys_sheet_dark_tinted");
            h.state_mut().shell.keys_open = false;
        }
        h.state_mut().stop();
    }

    // 5. Visualizer: Halo, Waves, Aurora (dark) + Halo (light)
    for (theme, tn, styles) in [
        (ThemeMode::Dark, "dark", vec![(0u8, "halo"), (1, "waves"), (2, "aurora")]),
        (ThemeMode::Light, "light", vec![(0u8, "halo")]),
    ] {
        for (style, sn) in styles {
            let mut h = make_harness(theme, shell::UiMode::Listen, true, true);
            {
                let st = h.state_mut();
                st.appearance.visual.viz_style = style;
                st.shell.viz.open = true;
            }
            for k in 0..24 {
                let t = k as f32 * 0.18;
                h.state_mut().spectrum_window.analyzer.magnitudes = (0..96)
                    .map(|i| {
                        let u = i as f32 / 96.0;
                        (0.92 - 0.50 * u + 0.18 * (u * 21.0 + t).sin()).clamp(0.05, 1.0)
                    })
                    .collect();
                h.input_mut().time = Some(12.0 + k as f64 / 60.0);
                h.step();
            }
            save(&mut h, &format!("visualizer_{sn}_{tn}"));
            h.state_mut().stop();
        }
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
