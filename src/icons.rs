//! The shell's icon language beyond the transport: strokes on the same
//! 24-unit grid as `paint_icon`, one weight (1.9 units), round ends, centred
//! on a point and sized in points, so they follow the screen's scale with
//! everything else. One function per icon; `shapes` picks one.
//!
//! Drawn through `paint_icon`, so they share its tessellation cache.

use egui::{epaint::PathShape, Color32, Pos2, Shape, Stroke, Vec2};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

use super::Icon;

/// Where an icon's 24 units land: its centre, scale, angle and ink.
pub(super) struct Grid {
    c: Pos2,
    u: f32,
    sn: f32,
    cs: f32,
    ink: Color32,
}

impl Grid {
    pub(super) fn new(c: Pos2, size: f32, ink: Color32, ang: f32) -> Self {
        let (sn, cs) = ang.sin_cos();
        Self { c, u: size / 24.0, sn, cs, ink }
    }

    fn pt(&self, x: f32, y: f32) -> Pos2 {
        let v = Vec2::new((x - 12.0) * self.u, (y - 12.0) * self.u);
        self.c + Vec2::new(v.x * self.cs - v.y * self.sn, v.x * self.sn + v.y * self.cs)
    }

    fn stroke(&self) -> Stroke {
        Stroke::new(1.9 * self.u, self.ink)
    }

    /// An open stroke with round ends.
    fn line(&self, pts: &[(f32, f32)]) -> Shape {
        self.open(pts.iter().map(|&(x, y)| self.pt(x, y)).collect())
    }

    fn open(&self, pts: Vec<Pos2>) -> Shape {
        capped(pts, self.stroke())
    }

    fn closed(&self, pts: &[(f32, f32)]) -> Shape {
        Shape::closed_line(pts.iter().map(|&(x, y)| self.pt(x, y)).collect(), self.stroke())
    }

    fn ring(&self, x: f32, y: f32, r: f32) -> Shape {
        Shape::circle_stroke(self.pt(x, y), r * self.u, self.stroke())
    }

    fn dot(&self, x: f32, y: f32, r: f32) -> Shape {
        Shape::circle_filled(self.pt(x, y), r * self.u, self.ink)
    }

    /// Points along a circle (grid units), clockwise on screen from `a0` to `a1`.
    fn arc_pts(&self, x: f32, y: f32, r: f32, a0: f32, a1: f32) -> Vec<Pos2> {
        let n = ((a1 - a0).abs() / TAU * 32.0).ceil().max(4.0) as usize;
        (0..=n).map(|i| {
            let a = a0 + (a1 - a0) * i as f32 / n as f32;
            self.pt(x + a.cos() * r, y + a.sin() * r)
        }).collect()
    }

    /// A quadratic curve from `a` to `b` bent towards `k` (grid units).
    fn bend(&self, a: (f32, f32), k: (f32, f32), b: (f32, f32)) -> Vec<Pos2> {
        (0..=8).map(|i| {
            let t = i as f32 / 8.0;
            let (p, q, r) = ((1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t);
            self.pt(p * a.0 + q * k.0 + r * b.0, p * a.1 + q * k.1 + r * b.1)
        }).collect()
    }

    /// A rounded rectangle's outline.
    fn rrect(&self, x0: f32, y0: f32, x1: f32, y1: f32, r: f32) -> Shape {
        let mut pts = self.arc_pts(x1 - r, y0 + r, r, -FRAC_PI_2, 0.0);
        pts.extend(self.arc_pts(x1 - r, y1 - r, r, 0.0, FRAC_PI_2));
        pts.extend(self.arc_pts(x0 + r, y1 - r, r, FRAC_PI_2, PI));
        pts.extend(self.arc_pts(x0 + r, y0 + r, r, PI, PI + FRAC_PI_2));
        Shape::closed_line(pts, self.stroke())
    }
}

static ROUND_ENDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Settings → Visuals → Vector icons: also gives the transport icons'
/// strokes round ends (off: as they were).
pub(super) fn set_round_ends(on: bool) {
    ROUND_ENDS.store(on, std::sync::atomic::Ordering::Relaxed);
}

pub(super) fn round_ends() -> bool {
    ROUND_ENDS.load(std::sync::atomic::Ordering::Relaxed)
}

/// An open polyline with round ends: a dot of the stroke's width on each end.
pub(super) fn capped(pts: Vec<Pos2>, st: Stroke) -> Shape {
    let ends = match (pts.first(), pts.last()) {
        (Some(a), Some(b)) => Some((*a, *b)),
        _ => None,
    };
    let line = Shape::Path(PathShape::line(pts, st));
    match ends {
        Some((a, b)) => Shape::Vec(vec![
            line,
            Shape::circle_filled(a, st.width / 2.0, st.color),
            Shape::circle_filled(b, st.width / 2.0, st.color),
        ]),
        None => line,
    }
}

/// The shapes of one of the icons drawn here; `None` for the ones
/// `paint_icon` draws itself.
pub(super) fn shapes(icon: Icon, g: &Grid) -> Option<Vec<Shape>> {
    Some(match icon {
        Icon::Close => close(g),
        Icon::Search => search(g),
        Icon::Sparkle => sparkle(g),
        Icon::Reset => reset(g),
        Icon::Lock => lock(g),
        Icon::Chevron => chevron(g),
        Icon::Headphones => headphones(g),
        Icon::Note => note(g),
        Icon::Spectrum => spectrum(g),
        Icon::Books => books(g),
        Icon::Album => album(g),
        Icon::Artist => artist(g),
        Icon::Tag => tag(g),
        Icon::List => list(g),
        Icon::Flame => flame(g),
        Icon::Added => added(g),
        Icon::Unplayed => unplayed(g),
        Icon::History => history(g),
        Icon::Hourglass => hourglass(g),
        Icon::Calendar => calendar(g),
        Icon::Mix => mix(g),
        Icon::Star => star(g),
        _ => return None,
    })
}

pub(super) fn close(g: &Grid) -> Vec<Shape> {
    vec![g.line(&[(6.5, 6.5), (17.5, 17.5)]), g.line(&[(17.5, 6.5), (6.5, 17.5)])]
}

pub(super) fn search(g: &Grid) -> Vec<Shape> {
    vec![g.ring(10.5, 10.5, 6.0), g.line(&[(15.0, 15.0), (19.5, 19.5)])]
}

/// A four-pointed star with curved sides, and a small one beside it.
/// Drawn as four separate curved strokes so sharp 0° cusps never produce
/// huge miter spikes in epaint.
pub(super) fn sparkle(g: &Grid) -> Vec<Shape> {
    let (cx, cy, r) = (10.5, 13.0, 7.2);
    let tips = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)];
    let mut shapes = Vec::with_capacity(6);
    for i in 0..4 {
        shapes.push(g.open(g.bend(tips[i], (cx, cy), tips[(i + 1) % 4])));
    }
    shapes.push(g.line(&[(18.5, 3.0), (18.5, 7.5)]));
    shapes.push(g.line(&[(16.25, 5.25), (20.75, 5.25)]));
    shapes
}

/// Round and back: an arc nearly all the way, its arrow going anticlockwise.
fn back_arc(g: &Grid, r: f32) -> Vec<Shape> {
    let a0 = -2.35;
    let pts = g.arc_pts(12.0, 12.0, r, a0, a0 + 4.9);
    let tip = (12.0 + a0.cos() * r, 12.0 + a0.sin() * r);
    // Anticlockwise along the circle, and out from its centre.
    let (d, n) = ((a0.sin(), -a0.cos()), (a0.cos(), a0.sin()));
    let l = 3.4;
    vec![
        g.open(pts),
        g.line(&[
            (tip.0 - d.0 * l + n.0 * l, tip.1 - d.1 * l + n.1 * l),
            tip,
            (tip.0 - d.0 * l - n.0 * l, tip.1 - d.1 * l - n.1 * l),
        ]),
    ]
}

pub(super) fn reset(g: &Grid) -> Vec<Shape> {
    back_arc(g, 7.5)
}

pub(super) fn lock(g: &Grid) -> Vec<Shape> {
    let mut shackle = vec![g.pt(8.0, 11.0)];
    shackle.extend(g.arc_pts(12.0, 8.0, 4.0, PI, TAU));
    shackle.push(g.pt(16.0, 11.0));
    vec![g.open(shackle), g.rrect(5.0, 11.0, 19.0, 20.5, 2.5), g.dot(12.0, 15.75, 1.5)]
}

pub(super) fn chevron(g: &Grid) -> Vec<Shape> {
    vec![g.line(&[(6.5, 9.0), (12.0, 14.5), (17.5, 9.0)])]
}

pub(super) fn headphones(g: &Grid) -> Vec<Shape> {
    let mut band = vec![g.pt(4.0, 15.0)];
    band.extend(g.arc_pts(12.0, 13.0, 8.0, PI, TAU));
    band.push(g.pt(20.0, 15.0));
    let cup = |x0: f32, x1: f32| {
        let pts = [(x0, 14.0), (x1, 14.0), (x1, 20.5), (x0, 20.5)].map(|(x, y)| g.pt(x, y)).to_vec();
        Shape::convex_polygon(pts, g.ink, g.stroke())
    };
    vec![g.open(band), cup(3.5, 7.5), cup(16.5, 20.5)]
}

pub(super) fn note(g: &Grid) -> Vec<Shape> {
    // A tilted oval head, a stem and a flag.
    let (sn, cs) = (-0.35f32).sin_cos();
    let head: Vec<Pos2> = (0..16).map(|i| {
        let a = i as f32 / 16.0 * TAU;
        let (x, y) = (a.cos() * 3.6, a.sin() * 2.6);
        g.pt(9.0 + x * cs - y * sn, 17.5 + x * sn + y * cs)
    }).collect();
    vec![
        Shape::convex_polygon(head, g.ink, Stroke::NONE),
        g.line(&[(12.3, 16.5), (12.3, 4.0)]),
        g.open(g.bend((12.3, 4.0), (18.5, 6.0), (17.5, 12.0))),
    ]
}

/// Bars of a spectrum.
pub(super) fn spectrum(g: &Grid) -> Vec<Shape> {
    [(4.5, 10.0, 14.0), (8.25, 6.0, 18.0), (12.0, 9.0, 15.0), (15.75, 4.0, 20.0), (19.5, 8.5, 15.5)]
        .iter()
        .map(|&(x, y0, y1)| g.line(&[(x, y0), (x, y1)]))
        .collect()
}

/// Two books upright and one leaning.
pub(super) fn books(g: &Grid) -> Vec<Shape> {
    vec![
        g.closed(&[(4.0, 5.0), (8.0, 5.0), (8.0, 20.0), (4.0, 20.0)]),
        g.closed(&[(8.0, 8.0), (12.0, 8.0), (12.0, 20.0), (8.0, 20.0)]),
        g.closed(&[(13.5, 6.5), (17.3, 5.3), (21.0, 18.8), (17.2, 20.0)]),
    ]
}

/// A sleeve with its record.
pub(super) fn album(g: &Grid) -> Vec<Shape> {
    vec![g.rrect(3.5, 3.5, 20.5, 20.5, 3.0), g.ring(12.0, 12.0, 4.5), g.dot(12.0, 12.0, 1.2)]
}

pub(super) fn artist(g: &Grid) -> Vec<Shape> {
    vec![g.ring(12.0, 8.0, 4.0), g.open(g.arc_pts(12.0, 21.5, 7.5, PI + 0.2, TAU - 0.2))]
}

pub(super) fn tag(g: &Grid) -> Vec<Shape> {
    vec![
        g.closed(&[(4.0, 4.0), (12.0, 4.0), (20.5, 12.5), (12.5, 20.5), (4.0, 12.0)]),
        g.dot(8.5, 8.5, 1.5),
    ]
}

pub(super) fn list(g: &Grid) -> Vec<Shape> {
    let mut v = Vec::new();
    for y in [6.5, 12.0, 17.5] {
        v.push(g.dot(4.5, y, 1.3));
        v.push(g.line(&[(9.0, y), (20.0, y)]));
    }
    v
}

pub(super) fn flame(g: &Grid) -> Vec<Shape> {
    let mut pts = g.bend((12.0, 3.0), (18.5, 9.0), (18.0, 14.5));
    pts.extend(g.arc_pts(12.0, 14.5, 6.0, 0.0, PI).into_iter().skip(1));
    let mut up = g.bend((6.0, 14.5), (5.5, 9.0), (12.0, 3.0));
    up.remove(0);
    up.pop();
    pts.extend(up);
    let mut inner = g.bend((12.0, 20.5), (8.5, 17.0), (12.0, 12.0));
    inner.extend(g.bend((12.0, 12.0), (15.5, 17.0), (12.0, 20.5)).into_iter().skip(1));
    vec![Shape::closed_line(pts, g.stroke()), g.open(inner)]
}

pub(super) fn added(g: &Grid) -> Vec<Shape> {
    vec![g.ring(12.0, 12.0, 8.5), g.line(&[(12.0, 8.0), (12.0, 16.0)]), g.line(&[(8.0, 12.0), (16.0, 12.0)])]
}

pub(super) fn unplayed(g: &Grid) -> Vec<Shape> {
    vec![g.ring(12.0, 12.0, 8.5), g.closed(&[(10.0, 8.5), (15.5, 12.0), (10.0, 15.5)])]
}

pub(super) fn history(g: &Grid) -> Vec<Shape> {
    let mut v = back_arc(g, 8.0);
    v.push(g.line(&[(12.0, 7.5), (12.0, 12.0), (15.0, 14.0)]));
    v
}

pub(super) fn hourglass(g: &Grid) -> Vec<Shape> {
    vec![
        g.line(&[(5.5, 3.5), (18.5, 3.5)]),
        g.line(&[(5.5, 20.5), (18.5, 20.5)]),
        g.closed(&[(7.5, 3.5), (16.5, 3.5), (16.5, 5.5), (12.0, 12.0), (7.5, 5.5)]),
        g.closed(&[(12.0, 12.0), (16.5, 18.5), (16.5, 20.5), (7.5, 20.5), (7.5, 18.5)]),
    ]
}

pub(super) fn calendar(g: &Grid) -> Vec<Shape> {
    vec![
        g.rrect(3.5, 5.5, 20.5, 20.5, 2.5),
        g.line(&[(3.5, 10.0), (20.5, 10.0)]),
        g.line(&[(8.0, 3.0), (8.0, 7.5)]),
        g.line(&[(16.0, 3.0), (16.0, 7.5)]),
        g.dot(12.0, 15.0, 1.6),
    ]
}

/// Two circles that overlap: songs that go together.
pub(super) fn mix(g: &Grid) -> Vec<Shape> {
    vec![g.ring(8.75, 12.0, 6.0), g.ring(15.25, 12.0, 6.0)]
}

pub(super) fn star(g: &Grid) -> Vec<Shape> {
    let pts: Vec<(f32, f32)> = (0..10).map(|i| {
        let a = -FRAC_PI_2 + i as f32 * PI / 5.0;
        let r = if i % 2 == 0 { 9.0 } else { 3.9 };
        (12.0 + a.cos() * r, 12.8 + a.sin() * r)
    }).collect();
    vec![g.closed(&pts)]
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Icon; 22] = [
        Icon::Close, Icon::Search, Icon::Sparkle, Icon::Reset, Icon::Lock, Icon::Chevron, Icon::Headphones,
        Icon::Note, Icon::Spectrum, Icon::Books, Icon::Album, Icon::Artist, Icon::Tag, Icon::List, Icon::Flame,
        Icon::Added, Icon::Unplayed, Icon::History, Icon::Hourglass, Icon::Calendar, Icon::Mix, Icon::Star,
    ];

    fn bounds(shapes: &[Shape]) -> egui::Rect {
        shapes.iter().fold(egui::Rect::NOTHING, |r, s| r.union(s.visual_bounding_rect()))
    }

    /// Every icon draws something, stays inside its 24-unit square (round
    /// ends and all), and scales with its size: the same icon twice as big
    /// is twice as wide, so it stays crisp at any screen scale.
    #[test]
    fn every_icon_fits_its_square_and_scales() {
        let ink = Color32::WHITE;
        for icon in ALL {
            let small = shapes(icon, &Grid::new(Pos2::ZERO, 24.0, ink, 0.0)).expect("drawn here");
            assert!(!small.is_empty(), "{icon:?} draws nothing");
            let b = bounds(&small);
            assert!(b.is_finite() && b.width() > 4.0 && b.height() > 4.0, "{icon:?}: {b:?}");
            // A hair of slack for the strokes' feathering.
            assert!(egui::Rect::from_center_size(Pos2::ZERO, Vec2::splat(24.5)).contains_rect(b), "{icon:?} spills out: {b:?}");
            let big = bounds(&shapes(icon, &Grid::new(Pos2::ZERO, 48.0, ink, 0.0)).unwrap());
            assert!((big.width() / b.width() - 2.0).abs() < 0.05, "{icon:?} does not scale: {b:?} vs {big:?}");
        }
    }

    /// One weight: every stroke in every icon is 1.9 units wide.
    #[test]
    fn one_stroke_weight() {
        fn widths(s: &Shape, out: &mut Vec<f32>) {
            match s {
                Shape::Vec(v) => v.iter().for_each(|s| widths(s, out)),
                Shape::Path(p) if p.stroke.width > 0.0 => out.push(p.stroke.width),
                Shape::Circle(c) if c.stroke.width > 0.0 => out.push(c.stroke.width),
                _ => {}
            }
        }
        for icon in ALL {
            let mut w = Vec::new();
            for s in shapes(icon, &Grid::new(Pos2::ZERO, 24.0, Color32::WHITE, 0.0)).unwrap() {
                widths(&s, &mut w);
            }
            assert!(w.iter().all(|w| (w - 1.9).abs() < 1e-4), "{icon:?}: {w:?}");
        }
    }

    /// The switch: on, the header's chips are drawn icons labelled in words
    /// (no emoji anywhere in their labels); off, the glyphs come back.
    #[test]
    fn drawn_icons_switch_swaps_the_header_glyphs() {
        use egui_kittest::kittest::Queryable;
        use egui_kittest::Harness;
        let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).build_eframe(|cc| crate::MoosikApp::new(cc));
        h.state_mut().appearance.visual.modern = true;
        h.state_mut().appearance.visual.vector_icons = true;
        h.run_steps(3);
        assert!(h.query_by_label("Visuals and motion").is_some(), "the drawn sparkle chip");
        assert!(h.query_by_label("✨").is_none());
        let eq: Vec<String> = h.query_all(egui_kittest::kittest::By::new().label_contains("EQ o"))
            .filter_map(|n| n.label()).collect();
        assert!(!eq.is_empty() && eq.iter().all(|l| !l.contains('🎧') && !l.contains('▾')), "{eq:?}");
        h.state_mut().appearance.visual.vector_icons = false;
        h.run_steps(3);
        assert!(h.query_by_label("✨").is_some(), "the old glyph with the switch off");
        assert!(h.query_all(egui_kittest::kittest::By::new().label_contains("🎧")).next().is_some());
    }

    /// Before/after pictures for the owner: the header, the settings drawer
    /// and the Library's column, with the drawn icons off and on.
    #[test]
    #[ignore]
    fn r7_icons_shots() {
        use egui_kittest::Harness;
        let dir = std::path::PathBuf::from(r"C:\Users\PC\Programming\moosik-v160-home\notes-164-visual-r7\agents\icons-shots");
        std::fs::create_dir_all(&dir).unwrap();
        let mut h = Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu().build_eframe(|cc| crate::MoosikApp::new(cc));
        for (on, tag) in [(false, "before"), (true, "after")] {
            for (mode, more, name) in [(super::super::UiMode::Listen, true, "settings"), (super::super::UiMode::Library, false, "library")] {
                {
                    let app = h.state_mut();
                    app.appearance.visual.modern = true;
                    app.appearance.visual.vector_icons = on;
                    app.appearance.visual.mode = mode;
                    app.shell.more_open = more;
                }
                h.run_steps(30);
                let img = h.render().expect("render");
                img.save(dir.join(format!("{name}-{tag}.png"))).unwrap();
            }
        }
    }

    #[test]
    fn transport_icons_are_not_drawn_here() {
        let g = Grid::new(Pos2::ZERO, 24.0, Color32::WHITE, 0.0);
        for icon in [Icon::Play, Icon::Pause, Icon::Prev, Icon::Next] {
            assert!(shapes(icon, &g).is_none(), "{icon:?}");
        }
    }
}
