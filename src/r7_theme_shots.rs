//! Round 7 (theme): headless wgpu pictures of the cover-tinted colours, dark
//! and light, tint off and on, for the owner to compare by eye.

use super::r3_bench_tests::{seed_spectrum_cache, SCRATCH_SONGS};
use super::*;
use std::path::PathBuf;
use std::time::{Duration, Instant};

const SHOTS: &str = r"C:\Users\PC\Programming\moosik-v160-home\notes-164-visual-r7\agents\theme-shots";

#[test]
#[ignore = "r7 theme: writes before/after PNGs (headless wgpu)"]
fn r7_theme_shots() {
    use egui_kittest::Harness;

    let flac = PathBuf::from(SCRATCH_SONGS).join("flac_48k_a.flac");
    assert!(flac.is_file(), "missing {}", flac.display());
    let tmp = std::env::temp_dir().join(format!("moosik_r7_theme_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let cache_dir = tmp.join("spec_cache");
    std::fs::create_dir_all(&cache_dir).unwrap();
    let m = moosik_dir();
    let _ = std::fs::remove_dir_all(&m);
    std::fs::create_dir_all(&m).unwrap();
    std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&flac]).unwrap()).unwrap();
    let mut cfg = load_appearance(&m);
    cfg.visual.modern = true;
    cfg.visual.animations = false;
    cfg.visual.ambient_drift = false;
    cfg.lyrics_auto = false;
    cfg.video_listen = false;
    save_appearance(&m, &cfg);
    let aslt_cfg = spectrum::aslt::AsltPreset::Standard.config();
    seed_spectrum_cache(&cache_dir, &flac, 48_000, &aslt_cfg);
    std::fs::create_dir_all(SHOTS).unwrap();

    // A warm cover's accent, as `vibrant_accent` would make it.
    let warm = egui::Color32::from_rgb(0xc8, 0x9e, 0xa6);
    for (mode, mname) in [(shell::UiMode::Listen, "listen"), (shell::UiMode::Library, "library"), (shell::UiMode::Analyze, "analyze")] {
        for (theme, tname) in [(ThemeMode::Dark, "dark"), (ThemeMode::Light, "light")] {
            for (tint, label) in [(false, "plain"), (true, "tinted")] {
                let mut c = cfg.clone();
                c.theme = theme;
                c.visual.mode = mode;
                c.visual.cover_tint = tint;
                save_appearance(&m, &c);
                let mut h = Harness::builder()
                    .with_size(egui::vec2(1300.0, 860.0))
                    .with_step_dt(1.0 / 60.0)
                    .wgpu()
                    .build_eframe(|cc| MoosikApp::new(cc));
                {
                    let st = h.state_mut();
                    st.spectrum_window.analyzer.cache_dir_override = Some(cache_dir.clone());
                    st.appearance.visual.mode = mode;
                    st.appearance.visual.animations = false;
                    st.appearance.visual.cover_tint = tint;
                    st.shell.accent_pin = Some(if theme.is_dark() { warm } else { dim_for_light(warm) });
                    st.shell.found_toast = None;
                    st.shell.zoomies = None;
                    st.root_ever_visible = true;
                    st.occluded_override = Some(false);
                    st.current_index = Some(0);
                    st.play_state = PlayState::Paused;
                    st.seek_pos = 0.3;
                    st.spectrum_window.on_play_live(&flac, 48_000, Some(48_000));
                }
                let t0 = Instant::now();
                while h.state().spectrum_window.analyzer.pre_frames.is_empty() && t0.elapsed() < Duration::from_secs(5) {
                    h.step();
                    std::thread::sleep(Duration::from_millis(10));
                }
                for _ in 0..8 {
                    h.state_mut().shell.found_toast = None;
                    h.step();
                }
                let img = h.render().expect("wgpu render");
                img.save(format!(r"{SHOTS}\{mname}_{tname}_{label}.png")).unwrap();
                h.state_mut().stop();
            }
        }
    }
    let _ = std::fs::remove_dir_all(&tmp);
}
