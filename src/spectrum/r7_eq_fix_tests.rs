//! Round 7 EQ panel fixes (audit r7 spectrum-ui): each test fails if its fix
//! is undone.

use super::*;

fn eq_now(w: &SpectrumWindow) -> (usize, f32, bool) {
    let eq = w.eq_state.lock().unwrap();
    (eq.bands.len(), eq.preamp_db, eq.is_active())
}

/// 1: a track with no preset clears an imported correction's preamp along
/// with its bands, so the next song is not played quieter with no EQ.
#[test]
fn track_change_without_preset_resets_preamp() {
    let mut w = SpectrumWindow::new_fresh_profile();
    w.apply_correction("HD 650 · AutoEq".into(), -6.5, vec![EqBand::default_peak(200.0)]);
    w.preset_library.default_id = None;
    w.auto_load_preset_for(Path::new("C:/no/preset/here.flac"));
    assert_eq!(eq_now(&w), (0, 0.0, false));
    w.refresh_preset_modified();
    assert!(!w.preset_modified);
}

/// 1: "Discard" with no active preset goes all the way back to flat, so the
/// panel stops saying "(custom) *".
#[test]
fn discard_without_preset_resets_preamp() {
    let mut w = SpectrumWindow::new_fresh_profile();
    {
        let mut eq = w.eq_state.lock().unwrap();
        eq.bands.push(EqBand::default_peak(1_000.0));
        eq.preamp_db = -3.0;
        eq.bump();
    }
    w.refresh_preset_modified();
    assert!(w.preset_modified);
    w.discard_eq_edits();
    w.refresh_preset_modified();
    assert!(!w.preset_modified);
    assert_eq!(eq_now(&w), (0, 0.0, false));
}

/// Draw the controls (with the EQ panel open) for a couple of frames.
fn show_controls(w: &mut SpectrumWindow) {
    let ctx = egui::Context::default();
    for _ in 0..2 {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1600.0, 4000.0))),
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| w.controls_ui(ui));
        });
    }
}

/// 2: opening the EQ panel shows imported values outside the drag ranges as
/// they are; it does not clamp them (which changes the sound).
#[test]
fn opening_the_panel_keeps_imported_values() {
    let mut w = SpectrumWindow::new_fresh_profile();
    w.open = true;
    w.show_eq = true;
    let hp = EqBand { freq: 10.0, gain_db: 0.0, q: 0.7, kind: BandKind::HighPass, enabled: true };
    let peak = EqBand { freq: 25_000.0, gain_db: 30.0, q: 1.0, kind: BandKind::Peaking, enabled: true };
    let version = {
        let mut eq = w.eq_state.lock().unwrap();
        eq.bands = vec![hp, peak];
        eq.preamp_db = -26.0;
        eq.bump();
        eq.version
    };
    show_controls(&mut w);
    let eq = w.eq_state.lock().unwrap();
    assert_eq!(eq.preamp_db, -26.0);
    assert_eq!(eq.bands[0].freq, 10.0);
    assert_eq!((eq.bands[1].freq, eq.bands[1].gain_db), (25_000.0, 30.0));
    assert_eq!(eq.version, version, "drawing the panel bumped the EQ");
}

/// 3: the active song preset is named from the current track's presets,
/// whichever other tracks have presets too.
#[test]
fn song_preset_label_uses_the_current_track() {
    let mut lib = EqPresetLibrary::default();
    for (i, track) in ["a.flac", "b.flac", "c.flac", "d.flac"].iter().enumerate() {
        let p = EqPreset { id: i as u64, name: format!("song {i}"), bands: Vec::new(), preamp_db: 0.0 };
        lib.per_track.insert(track.to_string(), vec![p]);
    }
    for (i, track) in ["a.flac", "b.flac", "c.flac", "d.flac"].iter().enumerate() {
        let r = Some(PresetRef { scope: PresetScope::Local, id: i as u64 });
        assert_eq!(preset_label(&lib, &r, false, Some(track)), format!("song {i}"));
        assert_eq!(preset_label(&lib, &r, true, Some(track)), format!("song {i} *"));
    }
}

fn plot() -> Rect { Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(800.0, 400.0)) }

/// 5: dragging a node straight up changes its gain only, even when it sits
/// pinned at the plot's edge (below Min Hz) or is an imported 10 Hz band.
#[test]
fn vertical_node_drag_keeps_the_frequency() {
    let scale = freq_scale::FreqScale::Log;
    for freq in [25.0, 10.0, 22_000.0] {
        let mut b = EqBand::default_peak(freq);
        drag_eq_band(&mut b, egui::vec2(0.0, -20.0), plot(), 40.0, 20_000.0, scale);
        assert_eq!(b.freq, freq);
        assert!(b.gain_db > 0.0);
    }
    // A horizontal drag still moves it, and leaves the gain alone.
    let mut b = EqBand::default_peak(1_000.0);
    b.gain_db = 3.0;
    drag_eq_band(&mut b, egui::vec2(40.0, 0.0), plot(), 40.0, 20_000.0, scale);
    assert!(b.freq > 1_000.0);
    assert_eq!(b.gain_db, 3.0);
}

/// 5: the hit test picks the nearest node, and the one painted on top
/// (the later band) when two overlap exactly.
#[test]
fn node_hit_test_picks_the_nearest() {
    let scale = freq_scale::FreqScale::Log;
    let (lo, hi) = (20.0, 20_000.0);
    let bands = vec![EqBand::default_peak(1_000.0), EqBand::default_peak(1_050.0)];
    let p1 = eq_node_pos(&bands[1], plot(), lo, hi, scale);
    assert_eq!(nearest_eq_node(&bands, p1, plot(), lo, hi, scale), Some(1));
    let p0 = eq_node_pos(&bands[0], plot(), lo, hi, scale);
    assert_eq!(nearest_eq_node(&bands, p0, plot(), lo, hi, scale), Some(0));
    let same = vec![EqBand::default_peak(1_000.0); 3];
    assert_eq!(nearest_eq_node(&same, p0, plot(), lo, hi, scale), Some(2));
    assert_eq!(nearest_eq_node(&same, p0 + egui::vec2(0.0, 30.0), plot(), lo, hi, scale), None);
}

/// 6: octave bands draw only their own frequency labels, not the shared
/// axis on top of them.
#[test]
fn octave_bands_have_one_set_of_frequency_labels() {
    assert!(!draws_shared_freq_labels(&VizStyle::OctaveBands));
    assert!(!draws_shared_freq_labels(&VizStyle::Spectrogram));
    assert!(!draws_shared_freq_labels(&VizStyle::Phasescope));
    assert!(draws_shared_freq_labels(&VizStyle::Waterfall));
}

/// 8: one Ctrl+wheel notch zooms the whole-track view once, by the raw
/// wheel alone, and not again on the frames after it.
#[test]
fn ctrl_wheel_zooms_once() {
    let ctx = egui::Context::default();
    let ctrl = egui::Modifiers { ctrl: true, command: true, ..Default::default() };
    let mut seen = Vec::new();
    for frame in 0..8 {
        let mut input = egui::RawInput { time: Some(frame as f64 / 60.0), modifiers: ctrl, ..Default::default() };
        if frame == 1 {
            input.events.push(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Line, delta: egui::vec2(0.0, 1.0), modifiers: ctrl,
            });
        }
        let _ = ctx.run(input, |ctx| {
            seen.push(ctx.input(|i| (wholetrack_ui::wheel_zoom_factor(i), i.raw_scroll_delta.y)));
        });
    }
    let (k, dy) = seen[1];
    assert!(dy != 0.0);
    assert_eq!(k, (-dy as f64 * 0.003).exp());
    for (k, _) in &seen[2..] {
        assert_eq!(*k, 1.0, "zoom kept arriving after the notch: {seen:?}");
    }
}
