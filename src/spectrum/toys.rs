//! 1.6.3 silly extras that live on the spectrum itself. Each is off unless
//! its switch is on (the shell hands the switches in every frame, and takes
//! back the keys of the ones that showed, to record them as found).
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};

use super::{SpectrumWindow, VizStyle};

/// The switches, as the shell's Silly extras have them.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Toys {
    pub cat: bool,
    pub fish: bool,
    pub wall: bool,
    pub rope: bool,
    pub heart: bool,
    pub smile: bool,
}

/// What the extras remember from frame to frame.
#[derive(Default)]
pub struct ToyState {
    cat_lift: f32,
    cat_speed: f32,
    bass: f32,
    fish: Vec<(f32, f32, f32)>,
    next_fish: f64,
    wall_since: Option<f64>,
    heart_since: Option<f64>,
}

/// A number from 0 to 1 that looks random, from a seed.
fn hash01(x: f64) -> f32 {
    let mut s = x.to_bits() ^ 0x9E37_79B9_7F4A_7C15;
    s ^= s >> 33;
    s = s.wrapping_mul(0xff51_afd7_ed55_8ccd);
    s ^= s >> 33;
    (s >> 40) as f32 / (1u64 << 24) as f32
}

/// The heart curve, scaled to `r`, as a closed line.
pub fn heart(c: Pos2, r: f32) -> Vec<Pos2> {
    (0..=64).map(|i| {
        let t = i as f32 / 64.0 * std::f32::consts::TAU;
        let x = 16.0 * t.sin().powi(3);
        let y = 13.0 * t.cos() - 5.0 * (2.0 * t).cos() - 2.0 * (3.0 * t).cos() - (4.0 * t).cos();
        c + Vec2::new(x, -y) * (r / 17.0)
    }).collect()
}

/// A V-shaped EQ: low and high boosted at least 2 dB, nothing in the middle
/// lifted by more than half a decibel.
pub fn is_smile(bands: &[super::eq::EqBand]) -> bool {
    let on = || bands.iter().filter(|b| b.enabled && b.kind.has_gain());
    on().any(|b| b.freq <= 250.0 && b.gain_db >= 2.0)
        && on().any(|b| b.freq >= 3000.0 && b.gain_db >= 2.0)
        && !on().any(|b| (400.0..=2500.0).contains(&b.freq) && b.gain_db > 0.5)
}

impl SpectrumWindow {
    fn shown(&mut self, key: &'static str) {
        if !self.toys_found.contains(&key) {
            self.toys_found.push(key);
        }
    }

    /// The extras drawn over the live plot, after it.
    pub(super) fn draw_toys(&mut self, painter: &egui::Painter, rect: Rect, mags: &[f32], drew_channels: bool) {
        let t = painter.ctx().input(|i| i.time);
        let dt = painter.ctx().input(|i| i.stable_dt).clamp(0.001, 0.1);
        let curves = matches!(self.style, VizStyle::Bars | VizStyle::Line | VizStyle::FilledArea) && !drew_channels && !mags.is_empty();
        let n = mags.len();
        // A cat on the tallest bar; a kick in the bass throws it up.
        if self.toys.cat && curves {
            let i = (0..n).max_by(|&a, &b| mags[a].total_cmp(&mags[b])).unwrap_or(0);
            let bass = mags[..(n / 16).max(1)].iter().sum::<f32>() / (n / 16).max(1) as f32;
            let s = &mut self.toy_state;
            if bass - s.bass > 0.12 && s.cat_lift < 2.0 {
                s.cat_speed = 220.0;
            }
            s.bass = bass;
            s.cat_speed -= 900.0 * dt;
            s.cat_lift = (s.cat_lift + s.cat_speed * dt).max(0.0);
            if s.cat_lift == 0.0 {
                s.cat_speed = 0.0;
            }
            let x = rect.left() + (i as f32 + 0.5) / n as f32 * rect.width();
            let base = Pos2::new(x, (rect.bottom() - mags[i].clamp(0.0, 1.0) * rect.height() - s.cat_lift).max(rect.top() + 16.0));
            draw_cat(painter, base, t as f32);
            self.shown("cat");
        }
        // Bricks across the top when the music reaches the very top of the axis.
        if self.toys.wall && curves && self.max_freq >= 19_000.0 {
            let k = (n / 50).max(1);
            let top = mags[n - k..].iter().sum::<f32>() / k as f32;
            let s = &mut self.toy_state;
            if top > 0.25 {
                s.wall_since.get_or_insert(t);
            } else {
                s.wall_since = None;
            }
            if s.wall_since.is_some_and(|w| t - w > 1.0) {
                draw_wall(painter, rect);
                self.shown("wall");
            }
        }
        // Someone skipping on the highest peak-hold marker.
        if self.toys.rope && matches!(self.style, VizStyle::Bars) && !drew_channels && self.peak_config.enabled && !self.peak_vals.is_empty() {
            let p = &self.peak_vals;
            let i = (0..p.len()).max_by(|&a, &b| p[a].total_cmp(&p[b])).unwrap_or(0);
            if p[i] > 0.05 {
                let x = rect.left() + (i as f32 + 0.5) / p.len() as f32 * rect.width();
                let y = rect.bottom() - p[i].clamp(0.0, 1.0) * rect.height();
                draw_skipper(painter, Pos2::new(x, y.max(rect.top() + 22.0)), t as f32);
                self.shown("rope");
            }
        }
        // Fish riding the waterfall down.
        if self.toys.fish && matches!(self.style, VizStyle::Waterfall) {
            let s = &mut self.toy_state;
            if t >= s.next_fish {
                s.fish.push((hash01(t), 0.0, 30.0));
                s.next_fish = t + 12.0 + 18.0 * f64::from(hash01(t + 1.0));
            }
            for f in &mut s.fish {
                f.2 += 120.0 * dt;
                f.1 += f.2 * dt;
            }
            s.fish.retain(|f| f.1 < rect.height() + 10.0);
            let any = !s.fish.is_empty();
            for &(fx, fy, _) in &s.fish {
                draw_fish(painter, Pos2::new(rect.left() + fx * rect.width(), rect.top() + fy), t as f32);
            }
            if any {
                self.shown("fish");
            }
        }
        // A heart when Left and Right are unrelated for a while (wide stereo).
        if self.toys.heart && matches!(self.style, VizStyle::Phasescope) {
            let loud = self.phasescope_frames.iter().any(|f| f[0].abs() > 0.02 || f[1].abs() > 0.02);
            let s = &mut self.toy_state;
            if loud && self.correlation.abs() < 0.15 {
                s.heart_since.get_or_insert(t);
            } else {
                s.heart_since = None;
            }
            if s.heart_since.is_some_and(|h| t - h > 2.0) {
                let r = rect.height().min(rect.width()) * 0.22 * (1.0 + 0.05 * (t as f32 * 6.0).sin());
                let pts = heart(rect.center(), r);
                painter.add(egui::Shape::line(pts, Stroke::new(2.0, Color32::from_rgb(255, 110, 150))));
                self.shown("heart");
            }
        }
    }

    /// Eyes over a smile-curve EQ.
    pub(super) fn draw_smile(&mut self, painter: &egui::Painter, bands: &[super::eq::EqBand], rect: Rect, lo: f32, hi: f32, scale: super::freq_scale::FreqScale) {
        if !self.toys.smile || !is_smile(bands) {
            return;
        }
        let t = painter.ctx().input(|i| i.time) as f32;
        // A blink every few seconds.
        let open = (t % 4.0) > 0.15;
        for f in [400.0f32, 2500.0] {
            let probe = super::eq::EqBand { freq: f, gain_db: 9.0, ..super::eq::EqBand::default_peak(f) };
            let p = super::eq_node_pos(&probe, rect, lo, hi, scale);
            if open {
                painter.circle_filled(p, 5.0, Color32::WHITE);
                painter.circle_filled(p + Vec2::new(1.0, 1.0), 2.5, Color32::from_rgb(20, 20, 30));
            } else {
                painter.line_segment([p - Vec2::new(5.0, 0.0), p + Vec2::new(5.0, 0.0)], Stroke::new(2.0, Color32::WHITE));
            }
        }
        self.shown("smile");
    }
}

fn draw_cat(p: &egui::Painter, base: Pos2, t: f32) {
    // A pale cat with a dark outline shows on dark plots and light ones.
    let ink = Color32::from_rgb(236, 226, 210);
    p.circle_stroke(base - Vec2::new(0.0, 6.0), 6.8, Stroke::new(1.2, Color32::from_rgb(30, 28, 34)));
    p.circle_stroke(base - Vec2::new(0.0, 6.0) + Vec2::new(6.0, -6.0), 5.3, Stroke::new(1.2, Color32::from_rgb(30, 28, 34)));
    let body = base - Vec2::new(0.0, 6.0);
    p.circle_filled(body, 6.0, ink);
    let head = body + Vec2::new(6.0, -6.0);
    p.circle_filled(head, 4.5, ink);
    for dx in [-3.0f32, 2.0] {
        p.add(egui::Shape::convex_polygon(vec![head + Vec2::new(dx, -2.5), head + Vec2::new(dx + 1.0, -7.5), head + Vec2::new(dx + 3.0, -2.5)], ink, Stroke::NONE));
    }
    p.circle_filled(head + Vec2::new(1.5, -0.5), 1.0, Color32::from_rgb(30, 28, 34));
    let wag = (t * 3.0).sin() * 4.0;
    p.add(egui::Shape::line(vec![body + Vec2::new(-5.0, 2.0), body + Vec2::new(-10.0, -2.0), body + Vec2::new(-12.0 + wag * 0.3, -9.0 + wag)], Stroke::new(1.8, ink)));
}

fn draw_wall(p: &egui::Painter, r: Rect) {
    let brick = Color32::from_rgba_unmultiplied(178, 70, 52, 210);
    let mortar = Stroke::new(1.0, Color32::from_rgba_unmultiplied(230, 210, 190, 160));
    for row in 0..2 {
        let y = r.top() + row as f32 * 7.0;
        let shift = if row == 1 { 8.0 } else { 0.0 };
        let mut x = r.left() - shift;
        while x < r.right() {
            let b = Rect::from_min_size(Pos2::new(x.max(r.left()), y), Vec2::new((16.0f32).min(r.right() - x.max(r.left())), 7.0));
            p.rect(b, 0.0, brick, mortar, egui::StrokeKind::Inside);
            x += 16.0;
        }
    }
}

fn draw_skipper(p: &egui::Painter, feet: Pos2, t: f32) {
    let ink = Color32::from_rgb(235, 235, 245);
    let ph = t * 6.0;
    let hop = ph.sin().abs() * 5.0;
    let f = feet - Vec2::new(0.0, hop);
    let hip = f - Vec2::new(0.0, 6.0);
    let neck = hip - Vec2::new(0.0, 7.0);
    p.circle_filled(neck - Vec2::new(0.0, 3.0), 2.5, ink);
    let s = Stroke::new(1.3, ink);
    p.line_segment([neck, hip], s);
    p.line_segment([hip, f + Vec2::new(-2.0, 0.0)], s);
    p.line_segment([hip, f + Vec2::new(2.0, 0.0)], s);
    let (hl, hr) = (neck + Vec2::new(-5.0, 3.0), neck + Vec2::new(5.0, 3.0));
    p.line_segment([neck, hl], s);
    p.line_segment([neck, hr], s);
    // The rope: an arc from hand to hand, swinging round.
    let swing = ph.cos();
    let rope: Vec<Pos2> = (0..=16).map(|i| {
        let u = i as f32 / 16.0;
        let x = hl.x + (hr.x - hl.x) * u;
        let bow = (u * std::f32::consts::PI).sin();
        Pos2::new(x, hl.y + bow * (14.0 * swing))
    }).collect();
    p.add(egui::Shape::line(rope, Stroke::new(1.0, Color32::from_rgb(255, 200, 120))));
}

fn draw_fish(p: &egui::Painter, c: Pos2, t: f32) {
    let col = Color32::from_rgb(255, 150, 60);
    let wig = (t * 10.0 + c.x).sin() * 2.0;
    p.circle_filled(c, 4.0, col);
    p.circle_filled(c + Vec2::new(0.0, -4.0), 3.0, col);
    p.add(egui::Shape::convex_polygon(vec![c + Vec2::new(0.0, -6.0), c + Vec2::new(-4.0 + wig, -12.0), c + Vec2::new(4.0 + wig, -12.0)], col, Stroke::NONE));
    p.circle_filled(c + Vec2::new(-1.5, 2.0), 0.8, Color32::BLACK);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::eq::{BandKind, EqBand};

    fn band(freq: f32, gain_db: f32) -> EqBand {
        EqBand { freq, gain_db, q: 1.0, kind: BandKind::Peaking, enabled: true }
    }

    #[test]
    fn a_smile_is_low_and_high_up_and_the_middle_not() {
        assert!(is_smile(&[band(80.0, 4.0), band(1000.0, -2.0), band(8000.0, 3.0)]));
        assert!(!is_smile(&[band(80.0, 4.0), band(1000.0, 2.0), band(8000.0, 3.0)]), "a raised middle");
        assert!(!is_smile(&[band(80.0, 4.0)]), "only the bass");
        assert!(!is_smile(&[EqBand { enabled: false, ..band(80.0, 4.0) }, band(8000.0, 3.0)]), "a band switched off");
    }

    #[test]
    fn the_heart_is_closed_and_centred() {
        let h = heart(Pos2::new(100.0, 100.0), 20.0);
        assert!((h[0] - h[h.len() - 1]).length() < 1e-3);
        let (minx, maxx) = h.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.x), b.max(p.x)));
        assert!(((minx + maxx) / 2.0 - 100.0).abs() < 0.5);
    }
}

/// Every 1.6.3 picture on one page, from made-up music, for a look before
/// anyone runs the app: `MOOSIK_SHOTS=<dir> cargo test --release gallery_163 -- --ignored`.
#[cfg(test)]
mod gallery {
    use super::*;
    use crate::spectrum::wholetrack::{Geometry, Transform, View};
    use crate::spectrum::wholetrack_marks as m;

    fn music(rate: u32, secs: f32, delay: f32, bright: f32) -> Vec<f32> {
        let n = (rate as f32 * secs) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for i in 0..n {
            let t = i as f32 / rate as f32 - delay;
            let tau = std::f32::consts::TAU;
            let beat = if t > 0.0 && (t * 2.0).fract() < 0.1 { 1.0 } else { 0.0 };
            let x = if t < 0.0 { 0.0 } else {
                0.25 * (tau * 110.0 * t).sin() * (0.6 + 0.4 * (t * 0.3).sin())
                    + 0.12 * (tau * 440.0 * 1.0055 * t).sin() + 0.08 * (tau * 660.0 * 1.0055 * t).sin()
                    + bright * 0.05 * (tau * 7000.0 * t).sin() * (t * 0.2).sin().abs()
                    + 0.3 * beat * (tau * 55.0 * t).sin()
            };
            out.push(x);
            out.push(x * (0.9 + 0.1 * (t * 0.7).sin()) + 0.03 * (tau * 3000.0 * t).sin() * (t * 0.5).cos());
        }
        out
    }

    #[test]
    #[ignore = "pictures; set MOOSIK_SHOTS"]
    fn gallery_163() {
        let dir = std::path::PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
        std::fs::create_dir_all(&dir).unwrap();
        let rate = 48_000;
        let song = music(rate, 30.0, 0.0, 1.0);
        let mut lb = crate::lanes::Builder::new(rate, 2);
        lb.push(&song);
        let lanes = lb.finish();
        let spec = |s: &[f32]| { let mut b = crate::versions::Builder::new(rate, 2); b.push(s); b.out };
        let diff = crate::versions::diff(&spec(&song), &spec(&music(rate, 30.0, 0.4, 3.0)));
        let g = Geometry { sample_rate: rate, hop: 480, bars: 600, lo: 20.0, hi: 20_000.0, axis_hi: 20_000.0,
            scale: crate::spectrum::freq_scale::FreqScale::Log, transform: Transform::Superlet, data_bars: 600 };
        let v = View { t0: 0.0, t1: 3000.0, b0: 0.0, b1: 600.0 };
        let marks = m::Marks {
            key: Some((9, true)),
            chords: std::sync::Arc::new([(0.0, 4.0, "Am"), (4.0, 8.0, "F"), (8.0, 12.0, "C"), (12.0, 16.0, "G"), (16.0, 20.0, "Am"), (20.0, 24.0, "Dm"), (24.0, 30.0, "E7")]
                .iter().map(|&(a, b, n)| (a, b, n.to_string())).collect()),
            sections: std::sync::Arc::new(vec![(0.0, 10.0, 'A'), (10.0, 20.0, 'B'), (20.0, 30.0, 'A')]),
        };
        let notes = vec![m::Note { t: 5.0, f: 440.0, text: "the hook".into() }];
        let region = crate::audition::Region { t0: 12.0, t1: 16.0, f0: 2000.0, f1: 6000.0 };
        let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1200.0, 900.0)).wgpu().build_ui(move |ui| {
            let p = ui.painter().clone();
            let full = ui.max_rect();
            p.rect_filled(full, 0.0, Color32::from_rgb(8, 10, 16));
            let x0 = full.left() + 60.0;
            let x1 = full.right() - 20.0;
            let band = Rect::from_min_max(Pos2::new(x0, 10.0), Pos2::new(x1, 26.0));
            m::draw_band(&p, band, &v, &g, &marks);
            let plot = Rect::from_min_max(Pos2::new(x0, 32.0), Pos2::new(x1, 400.0));
            // A stand-in picture: a gradient, so the lines show over something.
            for k in 0..40 {
                let y = plot.top() + plot.height() * k as f32 / 40.0;
                p.rect_filled(Rect::from_min_max(Pos2::new(plot.left(), y), Pos2::new(plot.right(), y + plot.height() / 40.0)), 0.0,
                    Color32::from_rgb(20 + k as u8 * 2, 16, 40 + k as u8 * 3));
            }
            m::draw_key(&p, plot, &v, &g, marks.key.unwrap());
            m::draw_ruler(&p, plot, &v, &g, 110.0);
            m::draw_box(&p, plot, &v, &g, &region);
            m::draw_notes(&p, plot, &v, &g, &notes);
            let mut y = plot.bottom() + 8.0;
            for lane in m::Lane::ALL {
                let r = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + 34.0));
                m::draw_lane(&p, r, &v, &g, &lanes, lane);
                y += 37.0;
            }
            let tex = ui.ctx().load_texture("gallery_versions", m::versions_image(&diff), egui::TextureOptions::NEAREST);
            let vr = Rect::from_min_max(Pos2::new(x0, y), Pos2::new(x1, y + 72.0));
            p.image(tex.id(), vr, m::versions_uv(&v, &g, diff.cols.len()), Color32::WHITE);
            p.text(Pos2::new(x0, y + 80.0), egui::Align2::LEFT_TOP, format!("A4 ≈ {:.1} Hz · versions slid {:+.1} s, {:+.1} dB", lanes.a4.unwrap_or(0.0), diff.lag_s, diff.level_db),
                egui::FontId::proportional(13.0), Color32::WHITE);
            // The extras, in a row along the bottom.
            let row = Rect::from_min_max(Pos2::new(x0, 760.0), Pos2::new(x1, 880.0));
            p.rect_filled(row, 6.0, Color32::from_rgb(16, 18, 26));
            draw_cat(&p, Pos2::new(x0 + 40.0, 860.0), 0.3);
            draw_wall(&p, Rect::from_min_max(Pos2::new(x0 + 100.0, 770.0), Pos2::new(x0 + 300.0, 880.0)));
            draw_skipper(&p, Pos2::new(x0 + 380.0, 860.0), 0.2);
            draw_fish(&p, Pos2::new(x0 + 460.0, 830.0), 0.0);
            p.add(egui::Shape::line(heart(Pos2::new(x0 + 560.0, 820.0), 30.0), Stroke::new(2.0, Color32::from_rgb(255, 110, 150))));
        });
        h.run();
        h.render().expect("render").save(dir.join("gallery_163.png")).expect("save");
    }
}
