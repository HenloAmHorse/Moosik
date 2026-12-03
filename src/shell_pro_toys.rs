//! Silly extras for the 1.6.2 tools: Practice, the blind test, Measure,
//! DSD and the headphone EQ. Each one is found by using the tool, never by
//! anything the tool itself does differently.

use super::*;

/// What these extras remember between frames.
#[derive(Default)]
pub(crate) struct ProToys {
    /// The practice setting last frame (tempo, semitones).
    practice: Option<(f32, f32)>,
    /// A snail (false) or a hare (true) crossing the window, since when.
    critter: Option<(bool, Instant)>,
    /// Blind-test answers last frame; the golden ears since when.
    abx_answers: usize,
    ears: Option<Instant>,
    /// The measurement last seen (its file and an identity), and what it set off.
    measured: Option<(PathBuf, u64)>,
    gloves: Option<Instant>,
    lens: Option<Instant>,
    /// The EQ preset AutoEq put in; the speaker wears headphones while it is on.
    pub(crate) cans: Option<crate::spectrum::eq::PresetRef>,
}

const SNAIL_SECS: f32 = 14.0;
const HARE_SECS: f32 = 2.6;
const EARS_SECS: f32 = 3.0;
const GLOVES_SECS: f32 = 2.2;
const LENS_SECS: f32 = 2.8;

impl MoosikApp {
    /// Once a frame, before anything is painted: what has just happened.
    pub(super) fn pro_toys_tick(&mut self) {
        let now = Instant::now();
        // Practice: half speed brings the snail, the top speed the hare.
        let p = self.practice_setting();
        let was = self.shell.pro.practice.replace((p.tempo, p.semitones));
        if let Some((tempo, _)) = was {
            if p.tempo <= 0.5 && tempo > 0.5 && self.toy("snail") {
                self.found("snail");
                self.shell.pro.critter = Some((false, now));
            }
            if p.tempo >= 1.5 && tempo < 1.5 && self.toy("hare") {
                self.found("hare");
                self.shell.pro.critter = Some((true, now));
            }
        }
        if !p.is_normal() && self.toy("squeak") {
            self.found("squeak");
        }
        // Eight in a row right in a blind test: golden ears.
        let answers = self.measure.abx.as_ref().map_or(0, |s| s.answers.len());
        if answers > self.shell.pro.abx_answers
            && answers == 8
            && self.measure.abx.as_ref().is_some_and(|s| s.right() == 8)
            && self.toy("golden_ears")
        {
            self.found("golden_ears");
            self.shell.pro.ears = Some(now);
        }
        self.shell.pro.abx_answers = answers;
        // A measurement just in: a squashed one gets gloves, one with a
        // problem the magnifying glass.
        if let Some((path, Ok(r))) = &self.measure.done {
            let id = r.seconds.to_bits() ^ r.sample_peak.to_bits().rotate_left(17) ^ r.crest.to_bits().rotate_left(31);
            let fresh = self.shell.pro.measured.as_ref().is_none_or(|(p, i)| p != path || *i != id);
            if fresh {
                self.shell.pro.measured = Some((path.clone(), id));
                if r.dr.is_some_and(|dr| dr.round() <= 6.0) && self.toy("gloves") {
                    self.found("gloves");
                    self.shell.pro.gloves = Some(now);
                } else if crate::measure::verdicts(r, None, None).iter().any(|(l, _)| *l == crate::measure::Level::Warn)
                    && self.toy("lens")
                {
                    self.found("lens");
                    self.shell.pro.lens = Some(now);
                }
            }
        }
        // A one-bit file is playing: the logo turns one-bit too.
        if self.one_bit_now() {
            self.found("one_bit");
        }
        // The AutoEq preset stopped being the one in use: the headphones come off.
        if self.shell.pro.cans.is_some()
            && (self.spectrum_window.active_preset != self.shell.pro.cans
                || !self.spectrum_window.eq_state.lock().is_ok_and(|e| e.enabled))
        {
            self.shell.pro.cans = None;
        }
    }

    /// The current track is DSD and playing, and the logo may show it.
    pub(super) fn one_bit_now(&self) -> bool {
        self.play_state == PlayState::Playing
            && self.current_index.and_then(|i| self.playlist.get(i)).is_some_and(|t| crate::dsd::is_dsd_path(&t.path))
            && self.toy("one_bit")
    }

    /// The logo's wave as Practice has it: more waves up the key, faster
    /// with the tempo. (1, 1) when the extra is off or Practice is normal.
    pub(super) fn logo_practice(&self) -> (f32, f32) {
        let p = self.practice_setting();
        if p.is_normal() || !self.toy("squeak") {
            return (1.0, 1.0);
        }
        (2f32.powf(p.semitones / 12.0), p.tempo)
    }

    /// AutoEq's correction went in: the speaker puts its headphones on.
    pub(super) fn cans_on(&mut self) {
        if self.toy("cans") {
            self.found("cans");
            self.shell.pro.cans = self.spectrum_window.active_preset.clone();
        }
    }

    /// The speaker is wearing headphones now.
    pub(super) fn cans_shown(&self) -> bool {
        self.shell.pro.cans.is_some() && self.toy("cans")
    }

    /// The screen-wide ones, over everything.
    pub(super) fn paint_pro_toys(&mut self, ctx: &egui::Context) {
        let painter = ctx.layer_painter(LayerId::new(egui::Order::Foreground, Id::new("shell_pro_toys")));
        let screen = ctx.screen_rect();
        let accent = self.track_accent;
        let mut busy = false;
        if let Some((hare, at)) = self.shell.pro.critter {
            let t = at.elapsed().as_secs_f32();
            let secs = if hare { HARE_SECS } else { SNAIL_SECS };
            if t >= secs {
                self.shell.pro.critter = None;
            } else {
                // Along the bottom, just above the player bar.
                let y = screen.bottom() - 112.0;
                let x = screen.left() - 40.0 + (screen.width() + 80.0) * t / secs;
                if hare {
                    paint_hare(&painter, Pos2::new(x, y), t, accent);
                } else {
                    paint_snail(&painter, Pos2::new(x, y), t, accent);
                }
                busy = true;
            }
        }
        if let Some(at) = self.shell.pro.ears {
            let t = at.elapsed().as_secs_f32();
            if t >= EARS_SECS {
                self.shell.pro.ears = None;
            } else {
                paint_golden_ears(&painter, screen.center(), t);
                busy = true;
            }
        }
        if let Some(at) = self.shell.pro.gloves {
            let t = at.elapsed().as_secs_f32();
            if t >= GLOVES_SECS {
                self.shell.pro.gloves = None;
            } else {
                paint_gloves(&painter, screen.center(), t);
                busy = true;
            }
        }
        if let Some(at) = self.shell.pro.lens {
            let t = at.elapsed().as_secs_f32();
            if t >= LENS_SECS {
                self.shell.pro.lens = None;
            } else {
                paint_lens(&painter, screen, t, accent);
                busy = true;
            }
        }
        if busy {
            self.shell.animating = true;
        }
    }
}

/// In and out over `edge` seconds at each end of `secs`.
fn fade(t: f32, secs: f32, edge: f32) -> f32 {
    (t / edge).min((secs - t) / edge).clamp(0.0, 1.0)
}

/// A snail, its shell a spiral, stretching as it goes.
fn paint_snail(p: &egui::Painter, at: Pos2, t: f32, accent: Color32) {
    let a = fade(t, SNAIL_SECS, 0.6);
    let stretch = 1.0 + 0.12 * (t * 2.2).sin().max(0.0);
    let body = Color32::from_rgba_unmultiplied(236, 204, 160, (a * 255.0) as u8);
    let shell = with_alpha(accent, a);
    // The foot, long and low; the head up at the front.
    p.add(egui::Shape::ellipse_filled(at + Vec2::new(2.0, 6.0), Vec2::new(17.0 * stretch, 4.0), body));
    let head = at + Vec2::new(15.0 * stretch, 1.0);
    p.circle_filled(head, 4.2, body);
    for (dx, lean) in [(-1.5f32, -0.3f32), (1.5, 0.3)] {
        let tip = head + Vec2::new(dx + 3.0 * lean + 0.8 * (t * 3.0 + dx).sin(), -9.0);
        p.line_segment([head + Vec2::new(dx * 0.6, -2.0), tip], Stroke::new(1.2, body));
        p.circle_filled(tip, 1.3, body);
    }
    p.circle_filled(head + Vec2::new(1.8, -0.5), 0.9, Color32::from_black_alpha((a * 200.0) as u8));
    // The shell, and its spiral.
    let c = at + Vec2::new(-2.0, -3.0);
    p.circle_filled(c, 9.0, shell);
    let spiral: Vec<Pos2> = (0..=40).map(|i| {
        let f = i as f32 / 40.0;
        let r = 7.5 * (1.0 - f);
        let ang = f * std::f32::consts::TAU * 2.2;
        c + Vec2::new(ang.cos() * r, ang.sin() * r)
    }).collect();
    p.add(egui::Shape::line(spiral, Stroke::new(1.3, Color32::from_white_alpha((a * 170.0) as u8))));
}

/// A hare in mid-hop, with puffs where it last landed.
fn paint_hare(p: &egui::Painter, at: Pos2, t: f32, accent: Color32) {
    let a = fade(t, HARE_SECS, 0.25);
    let k = 1.6;
    let hop = (t * 7.0 * std::f32::consts::PI).sin().abs();
    let fur = Color32::from_rgba_unmultiplied(214, 196, 176, (a * 255.0) as u8);
    let c = at + Vec2::new(0.0, -14.0 * k * hop);
    // Dust puffs behind, fading.
    for n in 1..4 {
        let back = n as f32 * 16.0 * k;
        let r = (2.0 + n as f32 * 1.2) * k;
        p.circle_filled(at + Vec2::new(-back, 7.0 * k), r, with_alpha(accent, a * 0.25 / n as f32));
    }
    p.add(egui::Shape::ellipse_filled(c, Vec2::new(10.0, 6.5) * k, fur));
    let head = c + Vec2::new(9.0, -5.0) * k;
    p.circle_filled(head, 4.5 * k, fur);
    // Ears swept back, more so in the air.
    for (dx, tilt) in [(-1.0f32, 0.0f32), (1.2, 0.25)] {
        let base = head + Vec2::new(dx, -3.0) * k;
        let tip = base + Vec2::new(-5.0 - 4.0 * hop + 3.0 * tilt, -8.0 + 3.0 * hop) * k;
        p.add(egui::Shape::line_segment([base, tip], Stroke::new(2.6 * k, fur)));
    }
    p.circle_filled(head + Vec2::new(2.0, -0.6) * k, 0.9 * k, Color32::from_black_alpha((a * 200.0) as u8));
    p.circle_filled(c + Vec2::new(-10.0, -1.0) * k, 2.6 * k, Color32::from_white_alpha((a * 240.0) as u8));
}

/// A golden ear, rising, with a glint going round it.
fn paint_golden_ears(p: &egui::Painter, center: Pos2, t: f32) {
    let a = fade(t, EARS_SECS, 0.3);
    let rise = 40.0 * ease_out_quart((t / 0.8).min(1.0));
    let grow = ease_out_back((t / 0.6).min(1.0));
    let c = center + Vec2::new(0.0, 40.0 - rise);
    let s = 26.0 * grow;
    let gold = Color32::from_rgba_unmultiplied(244, 196, 48, (a * 255.0) as u8);
    let deep = Color32::from_rgba_unmultiplied(196, 140, 20, (a * 255.0) as u8);
    // The outer rim, open at the lobe's front, and the inner fold.
    let rim: Vec<Pos2> = arc(c, s, -2.6, 1.9, 28).into_iter().map(|q| q + Vec2::new(0.0, (q.y - c.y).max(0.0) * 0.35)).collect();
    p.add(egui::Shape::line(rim, Stroke::new(5.0 * grow, gold)));
    p.add(egui::Shape::line(arc(c + Vec2::new(-2.0, 0.0), s * 0.5, -2.2, 1.2, 16), Stroke::new(3.0 * grow, deep)));
    // Twinkles round it.
    for k in 0..6 {
        let ang = k as f32 / 6.0 * std::f32::consts::TAU + t * 1.5;
        let q = c + Vec2::new(ang.cos(), ang.sin()) * (s + 16.0);
        let tw = ((t * 6.0 + k as f32).sin() * 0.5 + 0.5) * a;
        let r = 2.0 + 2.0 * tw;
        let col = Color32::from_rgba_unmultiplied(255, 236, 150, (tw * 255.0) as u8);
        p.line_segment([q - Vec2::new(r, 0.0), q + Vec2::new(r, 0.0)], Stroke::new(1.4, col));
        p.line_segment([q - Vec2::new(0.0, r), q + Vec2::new(0.0, r)], Stroke::new(1.4, col));
    }
}

/// Two boxing gloves meet in the middle; a star where they do.
fn paint_gloves(p: &egui::Painter, center: Pos2, t: f32) {
    let a = fade(t, GLOVES_SECS, 0.25);
    let red = Color32::from_rgba_unmultiplied(214, 48, 49, (a * 255.0) as u8);
    let cuff = Color32::from_rgba_unmultiplied(250, 250, 250, (a * 255.0) as u8);
    // Two jabs: in, back a little, in again.
    let jab = |t: f32| -> f32 {
        let u = (t * 2.2).fract();
        if u < 0.35 { ease_out_quart(u / 0.35) } else { 1.0 - 0.5 * ((u - 0.35) / 0.65) }
    };
    let reach = if t < 0.9 { jab(t) } else { 1.0 - 0.25 * ((t - 0.9) * 3.0).min(1.0) };
    for side in [-1.0f32, 1.0] {
        let g = center + Vec2::new(side * (120.0 - 102.0 * reach), 0.0);
        let cuff_c = g + Vec2::new(side * 20.0, 0.0);
        p.rect_filled(Rect::from_center_size(cuff_c, Vec2::new(10.0, 22.0)), 3, cuff);
        p.circle_filled(g, 16.0, red);
        p.circle_filled(g + Vec2::new(-side * 4.0, -12.0), 7.0, red);
        p.circle_filled(g + Vec2::new(-side * 6.0, -6.0), 3.0, Color32::from_white_alpha((a * 90.0) as u8));
    }
    // Contact: a star.
    if reach > 0.9 {
        let k = ((reach - 0.9) * 10.0).min(1.0) * a;
        let star: Vec<Pos2> = (0..10).map(|i| {
            let ang = i as f32 / 10.0 * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
            let r = if i % 2 == 0 { 14.0 } else { 6.0 };
            center + Vec2::new(ang.cos(), ang.sin()) * r * k + Vec2::new(0.0, -28.0)
        }).collect();
        p.add(egui::Shape::closed_line(star, Stroke::new(2.0, Color32::from_rgba_unmultiplied(255, 220, 80, (k * 255.0) as u8))));
    }
}

/// A magnifying glass sweeping across, a glint on its lens.
fn paint_lens(p: &egui::Painter, screen: Rect, t: f32, accent: Color32) {
    let a = fade(t, LENS_SECS, 0.35);
    let f = t / LENS_SECS;
    let c = Pos2::new(
        screen.left() + screen.width() * (0.15 + 0.7 * f),
        screen.center().y - 30.0 + 26.0 * (f * std::f32::consts::TAU * 1.5).sin(),
    );
    let r = 28.0;
    p.circle_filled(c, r, Color32::from_white_alpha((a * 28.0) as u8));
    p.circle_stroke(c, r, Stroke::new(5.0, with_alpha(accent, a)));
    let d = Vec2::new(1.0, 1.0).normalized();
    p.line_segment([c + d * (r + 2.0), c + d * (r + 30.0)], Stroke::new(8.0, Color32::from_rgba_unmultiplied(120, 84, 54, (a * 255.0) as u8)));
    p.add(egui::Shape::line(arc(c, r * 0.68, -2.7, -1.9, 8), Stroke::new(3.0, Color32::from_white_alpha((a * 200.0) as u8))));
}

/// Headphones over the speaker: a band over the top and a cup each side.
pub(super) fn paint_cans(p: &egui::Painter, c: Pos2, size: f32, ink: Color32, accent: Color32) {
    let u = size / 24.0;
    p.add(egui::Shape::line(arc(c + Vec2::new(0.0, 1.0 * u), 12.5 * u, -std::f32::consts::PI, 0.0, 18), Stroke::new(2.2 * u, ink)));
    for side in [-1.0f32, 1.0] {
        let cup = Rect::from_center_size(c + Vec2::new(side * 12.5 * u, 3.0 * u), Vec2::new(5.0 * u, 9.0 * u));
        p.rect_filled(cup, 2.0 * u, accent);
    }
}

/// The logo as a one-bit stream: a pulse train whose density follows the
/// wave it would have drawn.
pub(super) fn one_bit_logo(lr: Rect, phase: f32, amp: f32) -> Vec<Pos2> {
    let n = 26;
    let mut pts: Vec<Pos2> = Vec::with_capacity(2 * n + 2);
    let (mut acc, mut prev) = (0.0f32, -1.0f32);
    for i in 0..n {
        let f = i as f32 / n as f32;
        let x = lr.left() + f * lr.width();
        // First-order sigma-delta of the wave: what DSD does, in miniature.
        let target = (f * std::f32::consts::TAU * 1.5 - phase).sin();
        acc += target - prev;
        let bit = if acc >= 0.0 { 1.0 } else { -1.0 };
        let y = lr.center().y - bit * amp.max(2.0);
        if let Some(&last) = pts.last()
            && last.y != y
        {
            pts.push(Pos2::new(x, last.y));
        }
        pts.push(Pos2::new(x, y));
        prev = bit;
    }
    pts.push(Pos2::new(lr.right(), pts.last().map_or(lr.center().y, |q| q.y)));
    pts
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pulses take only two heights, and their mean follows the wave.
    #[test]
    fn the_one_bit_logo_is_one_bit() {
        let lr = Rect::from_min_size(Pos2::ZERO, Vec2::new(26.0, 22.0));
        let pts = one_bit_logo(lr, 0.4, 5.0);
        let mut ys: Vec<f32> = pts.iter().map(|q| q.y).collect();
        ys.dedup();
        assert!(ys.iter().all(|&y| y == 6.0 || y == 16.0), "{ys:?}");
        assert_eq!(pts.first().unwrap().x, 0.0);
        assert_eq!(pts.last().unwrap().x, 26.0);
        assert!(pts.windows(2).all(|w| w[0].x <= w[1].x), "goes backwards");
    }

    #[test]
    fn fades_in_and_out() {
        assert_eq!(fade(0.0, 2.0, 0.5), 0.0);
        assert_eq!(fade(1.0, 2.0, 0.5), 1.0);
        assert_eq!(fade(2.0, 2.0, 0.5), 0.0);
    }

    /// Each of these extras, rendered offscreen (wgpu, no window) against the
    /// test profile, never the owner's. Run by hand:
    ///   MOOSIK_SHOTS=<folder> MOOSIK_FLAC=<song> MOOSIK_DSF=<dsd file>
    ///   cargo test --release screens163_pro_toys -- --ignored
    #[test]
    #[ignore]
    fn screens163_pro_toys() {
        use egui_kittest::kittest::Queryable;
        use egui_kittest::Harness;
        use std::time::Duration;
        let dir = PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
        std::fs::create_dir_all(&dir).unwrap();
        let songs = std::env::temp_dir().join(format!("moosik-toys163-{}", std::process::id()));
        std::fs::create_dir_all(&songs).unwrap();
        let (flac, dsf) = (songs.join("song.flac"), songs.join("song.dsf"));
        std::fs::copy(std::env::var("MOOSIK_FLAC").expect("set MOOSIK_FLAC"), &flac).unwrap();
        std::fs::copy(std::env::var("MOOSIK_DSF").expect("set MOOSIK_DSF"), &dsf).unwrap();
        let m = crate::moosik_dir();
        std::fs::create_dir_all(&m).unwrap();
        std::fs::write(m.join("last_playlist.json"), serde_json::to_string(&[&flac, &dsf]).unwrap()).unwrap();
        std::fs::write(m.join("player.json"), r#"{"volume":0.0,"loop_mode":"Sequential"}"#).unwrap();
        let _ = std::fs::remove_file(m.join("appearance.json"));
        let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
        let wait = |h: &mut Harness<'_, crate::MoosikApp>, ms: u64| {
            for _ in 0..ms / 50 {
                h.step();
                std::thread::sleep(Duration::from_millis(50));
            }
        };
        let shot = |h: &mut Harness<'_, crate::MoosikApp>, name: &str| {
            h.run_steps(2);
            h.render().expect("render").save(dir.join(format!("{name}.png"))).expect("save");
        };
        let ago = |s: f32| Instant::now() - Duration::from_secs_f32(s);
        h.run_steps(5);
        h.get_by_label("Play").click();
        wait(&mut h, 1500);
        h.state_mut().shell.pro.critter = Some((false, ago(5.0)));
        shot(&mut h, "toy-snail");
        h.state_mut().shell.pro.critter = Some((true, ago(1.0)));
        shot(&mut h, "toy-hare");
        h.state_mut().shell.pro.critter = None;
        h.state_mut().shell.pro.ears = Some(ago(1.2));
        shot(&mut h, "toy-golden-ears");
        h.state_mut().shell.pro.ears = None;
        h.state_mut().shell.pro.gloves = Some(ago(0.16));
        shot(&mut h, "toy-gloves");
        h.state_mut().shell.pro.gloves = None;
        h.state_mut().shell.pro.lens = Some(ago(1.4));
        shot(&mut h, "toy-lens");
        h.state_mut().shell.pro.lens = None;
        h.state_mut().engine.as_mut().expect("an engine").set_practice(crate::practice::Setting { tempo: 1.5, semitones: 6.0 });
        shot(&mut h, "toy-squeak-up");
        h.state_mut().engine.as_mut().unwrap().set_practice(crate::practice::Setting { tempo: 0.5, semitones: -6.0 });
        shot(&mut h, "toy-squeak-down");
        h.state_mut().engine.as_mut().unwrap().set_practice(crate::practice::Setting::default());
        shot(&mut h, "toy-logo-normal");
        h.get_by_label("Next").click();
        wait(&mut h, 2500);
        assert!(h.state().one_bit_now(), "the DSD file is playing");
        shot(&mut h, "toy-one-bit");
        // Paused, so the speaker can be shown awake without a sound.
        h.get_by_label("Pause").click();
        h.run_steps(3);
        h.state_mut().volume = 0.6;
        {
            let s = h.state_mut();
            s.spectrum_window.apply_correction("HD 650 · AutoEq".into(), -4.0, vec![crate::spectrum::eq::EqBand::default_peak(200.0)]);
            s.cans_on();
        }
        wait(&mut h, 800);
        shot(&mut h, "toy-cans");
        assert!(h.state().cans_shown(), "the headphones stay on while the preset does");
        let found = &h.state().appearance.visual.toys_found;
        for k in ["squeak", "cans", "one_bit"] {
            assert!(found.contains(k), "{k} was not found");
        }
        let _ = std::fs::remove_file(m.join("appearance.json"));
        let _ = std::fs::remove_dir_all(&songs);
    }
}
