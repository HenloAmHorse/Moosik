//! Loading and empty states (1.6.4, visual round 7): a soft band of light
//! sweeping over grey placeholders while something loads, and a calm drawn
//! picture with one clear action where there is nothing to show.
//!
//! The shimmer asks for frames only while a placeholder is drawn: once the
//! thing it stands for has loaded, nothing calls [`phase`] and the window is
//! still again. With animations off the placeholders stay, without motion.

use std::time::Duration;

use egui::epaint::Mesh;
use egui::{Color32, Painter, Pos2, Rect, Stroke, Vec2};

/// Seconds for one sweep across the window at duration × 1.
const PERIOD: f32 = 1.6;
/// The pace of the sweep's frames: smooth enough for a soft band.
pub(crate) const TICK: Duration = Duration::from_millis(33);
/// Half the width of the band of light.
const BAND: f32 = 170.0;

/// Where the band of light is, 0–1 across the window, asking for the next
/// frame. `motion` is the duration scale when animations are on; `None`
/// draws still placeholders and asks for nothing.
///
/// A watchdog keeps a load that never ends from keeping the window busy:
/// after [`GIVE_UP`] of shimmer without a break the placeholders hold still.
pub(crate) fn phase(ctx: &egui::Context, motion: Option<f32>) -> Option<f32> {
    let scale = motion?;
    let now = ctx.input(|i| i.time);
    let id = egui::Id::new("skeleton_watch");
    // (when this stretch of shimmer began, the last time it was drawn)
    let (since, last) = ctx.data(|d| d.get_temp::<(f64, f64)>(id)).unwrap_or((now, now));
    let since = if now - last > 1.0 { now } else { since };
    ctx.data_mut(|d| d.insert_temp(id, (since, now)));
    if now - since > GIVE_UP.as_secs_f64() {
        return None;
    }
    ctx.request_repaint_after(TICK);
    Some((now as f32 / (PERIOD * scale.clamp(0.1, 4.0))).fract())
}

/// How long the shimmer may run without a break before it holds still.
pub(crate) const GIVE_UP: Duration = Duration::from_secs(30);

/// The light in the band: faint on dark, brighter on a light page.
pub(crate) fn glow(dark: bool) -> Color32 {
    if dark { Color32::from_white_alpha(22) } else { Color32::from_white_alpha(150) }
}

/// A placeholder: `rect` filled with `base`, and when `phase` is set the band
/// of light passing over it. The band is placed by the window, not the
/// rect, so a row of placeholders shimmers as one.
pub(crate) fn bar(p: &Painter, rect: Rect, radius: u8, base: Color32, glow: Color32, phase: Option<f32>) {
    p.rect_filled(rect, radius, base);
    if let Some(ph) = phase
        && let Some(m) = band(p.ctx().screen_rect(), rect, radius as f32, glow, ph)
    {
        p.add(m);
    }
}

/// The band of light over `rect` (clipped to its rounded corners), placed
/// by `screen`; `None` while it is elsewhere.
fn band(screen: Rect, rect: Rect, radius: f32, glow: Color32, ph: f32) -> Option<Mesh> {
    let cx = screen.left() - BAND + ph * (screen.width() + 2.0 * BAND);
    let (x0, x1) = ((cx - BAND).max(rect.left()), (cx + BAND).min(rect.right()));
    if x1 <= x0 || rect.height() <= 0.0 {
        return None;
    }
    let r = radius.min(rect.width() * 0.5).min(rect.height() * 0.5);
    const N: u32 = 16;
    let mut mesh = Mesh::default();
    for k in 0..=N {
        let x = x0 + (x1 - x0) * k as f32 / N as f32;
        let dx = (x - rect.left()).min(rect.right() - x);
        let inset = if dx < r { r - (r * r - (r - dx) * (r - dx)).max(0.0).sqrt() } else { 0.0 };
        let d = (x - cx) / BAND;
        let a = (1.0 - d * d).max(0.0);
        let c = glow.gamma_multiply(a * a);
        mesh.colored_vertex(Pos2::new(x, rect.top() + inset), c);
        mesh.colored_vertex(Pos2::new(x, rect.bottom() - inset), c);
        if k > 0 {
            let i = 2 * k;
            mesh.add_triangle(i - 2, i - 1, i);
            mesh.add_triangle(i - 1, i, i + 1);
        }
    }
    Some(mesh)
}

/// Lyric-shaped placeholders, centred in `r`: a few lines of different
/// lengths, the way a verse looks from far away. Returns how tall they are.
pub(crate) fn lyric_lines(p: &Painter, r: Rect, base: Color32, glow: Color32, phase: Option<f32>) -> f32 {
    const WIDTHS: [f32; 6] = [0.62, 0.78, 0.48, 0.70, 0.56, 0.40];
    let (h, gap) = (14.0, 16.0);
    let mut y = r.top();
    for (i, w) in WIDTHS.iter().enumerate() {
        let w = (r.width() * w).min(460.0 * w / 0.78);
        let line = Rect::from_center_size(Pos2::new(r.center().x, y + h * 0.5), Vec2::new(w, h));
        // The second line, the one being sung, stands out a little.
        let base = if i == 1 { base.gamma_multiply(1.35) } else { base };
        bar(p, line, 7, base, glow, phase);
        y += h + gap;
    }
    y - gap - r.top()
}

/// A row of a result list: a thumbnail and two lines of text.
pub(crate) fn result_row(p: &Painter, r: Rect, thumb: Vec2, base: Color32, glow: Color32, phase: Option<f32>, seed: usize) {
    let t = Rect::from_min_size(r.left_top() + Vec2::new(6.0, (r.height() - thumb.y) * 0.5), thumb);
    bar(p, t, 4, base, glow, phase);
    let x = t.right() + 8.0;
    let room = (r.right() - x - 12.0).max(40.0);
    let w1 = room * [0.55, 0.42, 0.63, 0.48, 0.58][seed % 5];
    let w2 = room * [0.28, 0.22, 0.33, 0.25, 0.30][seed % 5];
    bar(p, Rect::from_min_size(Pos2::new(x, r.top() + 8.0), Vec2::new(w1, 11.0)), 5, base, glow, phase);
    bar(p, Rect::from_min_size(Pos2::new(x, r.top() + 26.0), Vec2::new(w2, 9.0)), 4, base, glow, phase);
}

/// The calm pictures of an empty page.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Picture {
    /// A lyric sheet with no words on it yet.
    Lyrics,
    /// A folder with a note waiting by it.
    Folder,
    /// A magnifying glass that found nothing.
    Search,
    /// A record sleeve, nothing in it.
    Songs,
}

/// How tall a picture is, for laying out under it.
pub(crate) const PICTURE_H: f32 = 84.0;

/// One of the pictures, centred at `c`: lines in `ink`, a wash of `accent`.
pub(crate) fn picture(p: &Painter, c: Pos2, what: Picture, ink: Color32, accent: Color32) {
    let line = Stroke::new(1.6, ink);
    let wash = super::with_alpha(accent, 0.16);
    let soft = super::with_alpha(accent, 0.55);
    // A soft round shadow it all stands on.
    p.circle_filled(c + Vec2::new(0.0, 4.0), 40.0, super::with_alpha(accent, 0.06));
    match what {
        Picture::Lyrics => {
            let sheet = Rect::from_center_size(c + Vec2::new(-6.0, 0.0), Vec2::new(54.0, 68.0));
            p.rect(sheet, 6, wash, line, egui::StrokeKind::Middle);
            for (i, w) in [0.62_f32, 0.78, 0.45, 0.70].iter().enumerate() {
                let y = sheet.top() + 16.0 + i as f32 * 12.0;
                let x = sheet.left() + 9.0;
                p.line_segment([Pos2::new(x, y), Pos2::new(x + (sheet.width() - 18.0) * w, y)],
                               Stroke::new(2.4, super::with_alpha(ink, if i == 1 { 0.9 } else { 0.45 })));
            }
            super::paint_note(p, sheet.right_top() + Vec2::new(10.0, 22.0), 5.5, soft);
        }
        Picture::Folder => {
            let body = Rect::from_center_size(c + Vec2::new(0.0, 6.0), Vec2::new(78.0, 52.0));
            let tab = Rect::from_min_size(body.left_top() + Vec2::new(4.0, -9.0), Vec2::new(28.0, 14.0));
            p.rect(tab, 4, wash, line, egui::StrokeKind::Middle);
            p.rect(body, 7, wash, line, egui::StrokeKind::Middle);
            p.line_segment([body.left_top() + Vec2::new(8.0, 12.0), body.right_top() + Vec2::new(-8.0, 12.0)],
                           Stroke::new(1.2, super::with_alpha(ink, 0.35)));
            super::paint_note(p, body.center() + Vec2::new(-4.0, 10.0), 6.0, soft);
        }
        Picture::Search => {
            let lens = c + Vec2::new(-6.0, -6.0);
            p.circle(lens, 24.0, wash, Stroke::new(3.0, ink));
            let a = lens + Vec2::splat(24.0 * std::f32::consts::FRAC_1_SQRT_2);
            p.line_segment([a, a + Vec2::splat(17.0)], Stroke::new(6.0, ink));
            // Nothing found: three quiet dots in the glass.
            for k in -1..=1 {
                p.circle_filled(lens + Vec2::new(k as f32 * 8.0, 0.0), 2.2, soft);
            }
        }
        Picture::Songs => {
            let sleeve = Rect::from_center_size(c + Vec2::new(-10.0, 0.0), Vec2::new(62.0, 62.0));
            // The record half out of its sleeve.
            let disc = sleeve.center() + Vec2::new(22.0, 0.0);
            p.circle(disc, 29.0, super::with_alpha(ink, 0.18), line);
            p.circle_stroke(disc, 20.0, Stroke::new(1.0, super::with_alpha(ink, 0.3)));
            p.circle_filled(disc, 7.0, soft);
            p.rect(sleeve, 5, wash, line, egui::StrokeKind::Middle);
            super::paint_note(p, sleeve.center() + Vec2::new(-4.0, 8.0), 6.0, soft);
        }
    }
}

/// A picture, a short line under it, and room for the one action the caller
/// adds next. Centred in the space left in `ui`.
pub(crate) fn empty_state(ui: &mut egui::Ui, what: Picture, title: &str, ink: Color32, accent: Color32) {
    let top = ui.cursor().top();
    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), PICTURE_H + 12.0), egui::Sense::hover());
    picture(ui.painter(), Pos2::new(r.center().x, top + PICTURE_H * 0.5 + 6.0), what, ink, accent);
    ui.label(egui::RichText::new(title).size(17.0).color(ink));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No motion, no frames: a still placeholder never asks to be redrawn.
    #[test]
    fn still_placeholders_ask_for_no_frames() {
        let ctx = egui::Context::default();
        let mut asked = None;
        let _ = ctx.run(Default::default(), |ctx| {
            asked = phase(ctx, None);
        });
        assert!(asked.is_none());
        for _ in 0..3 {
            let _ = ctx.run(Default::default(), |ctx| asked = phase(ctx, None));
        }
        let out = ctx.run(Default::default(), |ctx| asked = phase(ctx, None));
        assert!(asked.is_none());
        assert!(out.viewport_output.values().all(|v| v.repaint_delay > Duration::from_secs(1)),
                "nothing shimmering, nothing to redraw");
    }

    /// While something loads the band moves, and asks for the next frame soon.
    #[test]
    fn shimmer_asks_for_the_next_frame() {
        let ctx = egui::Context::default();
        let mut ph = None;
        let out = ctx.run(Default::default(), |ctx| {
            ph = phase(ctx, Some(1.0));
        });
        let ph = ph.expect("motion on");
        assert!((0.0..1.0).contains(&ph));
        assert!(out.viewport_output.values().any(|v| v.repaint_delay <= TICK));
    }

    /// A load that never ends stops moving after a while, so the window
    /// goes quiet again; a new load after a pause shimmers afresh.
    #[test]
    fn endless_loading_stops_shimmering() {
        let ctx = egui::Context::default();
        let at = |t: f64| egui::RawInput { time: Some(t), ..Default::default() };
        let mut got = Vec::new();
        for k in 0..=70 {
            let _ = ctx.run(at(k as f64 * 0.5), |ctx| got.push(phase(ctx, Some(1.0))));
        }
        assert!(got[..60].iter().all(Option::is_some));
        assert!(got[62..].iter().all(Option::is_none), "still after {GIVE_UP:?}");
        let out = ctx.run(at(36.0), |ctx| { let _ = phase(ctx, Some(1.0)); });
        assert!(out.viewport_output.values().all(|v| v.repaint_delay > TICK), "no frames asked for");
        let _ = ctx.run(at(40.0), |_| {});
        let mut again = None;
        let _ = ctx.run(at(40.5 + 2.0), |ctx| again = phase(ctx, Some(1.0)));
        assert!(again.is_some(), "a new load after a break moves again");
    }

    /// The band hugs a pill's rounded ends and leaves nothing outside it,
    /// and sweeps the whole window in one period.
    #[test]
    fn band_stays_inside_the_rounded_rect() {
        let screen = Rect::from_min_size(Pos2::ZERO, Vec2::new(1200.0, 800.0));
        let r = Rect::from_min_size(Pos2::new(100.0, 10.0), Vec2::new(300.0, 14.0));
        let mut seen = 0;
        for k in 0..40 {
            let Some(m) = band(screen, r, 7.0, Color32::WHITE, k as f32 / 40.0) else { continue };
            seen += 1;
            assert_eq!(m.indices.len() % 3, 0);
            for v in &m.vertices {
                assert!(r.expand(0.01).contains(v.pos), "vertex {:?} outside {r:?}", v.pos);
                let left = v.pos.x - r.left() < r.right() - v.pos.x;
                let dx = if left { v.pos.x - r.left() } else { r.right() - v.pos.x };
                if dx < 7.0 {
                    let c = Pos2::new(if left { r.left() + 7.0 } else { r.right() - 7.0 }, r.center().y);
                    assert!(c.distance(v.pos) <= 7.01, "vertex {:?} off the rounded end", v.pos);
                }
            }
        }
        assert!(seen > 0 && seen < 40, "the band passes over, then moves on ({seen})");
        assert!(band(screen, r, 7.0, Color32::WHITE, 0.0).is_none(), "starts off the window");
    }
}
