//! 1.6.3: what the whole-track view draws over the picture, beside it and
//! under it: the note under the pointer, a harmonic ruler, the key's notes,
//! and a band with the song's parts and chords.
//!
//! Nothing here reads or changes the analysis: these are painted lines and
//! labels placed with the view's own geometry.
use std::sync::Arc;

use eframe::egui::{self, Color32, Pos2, Rect, Stroke};

use super::wholetrack::{Geometry, View};

/// What the player knows about the song beyond its spectrum, handed in by
/// the shell for the track it belongs to.
#[derive(Clone, Default)]
pub struct Marks {
    /// The key, as (pitch class, minor).
    pub key: Option<(usize, bool)>,
    /// Chords: start, end (seconds) and name as a chart writes it.
    pub chords: Arc<Vec<(f32, f32, String)>>,
    /// The song's parts: start, end (seconds) and letter.
    pub sections: Arc<Vec<(f32, f32, char)>>,
}

impl Marks {
    pub fn has_band(&self) -> bool {
        !self.chords.is_empty() || !self.sections.is_empty()
    }
}

/// The nearest equal-tempered note to `f` (A4 = 440 Hz) and how far off it
/// is, in cents: "A4 +12¢".
pub fn note_of(f: f32) -> String {
    if !(f.is_finite() && f > 0.0) {
        return String::new();
    }
    let m = 69.0 + 12.0 * (f64::from(f) / 440.0).log2();
    let n = m.round();
    let cents = ((m - n) * 100.0).round() as i32;
    let pc = (n as i64).rem_euclid(12) as usize;
    let octave = (n as i64).div_euclid(12) - 1;
    let off = match cents {
        0 => "±0¢".to_string(),
        c if c > 0 => format!("+{c}¢"),
        c => format!("−{}¢", -c),
    };
    format!("{}{octave} {off}", super::NOTE_NAMES[pc])
}

/// The frequency at height `y` of a plane drawn in `r`.
pub fn freq_at(r: Rect, v: &View, g: &Geometry, y: f32) -> f32 {
    let b = v.b0 + f64::from((r.bottom() - y) / r.height()) * (v.b1 - v.b0);
    g.scale.freq_at((b / g.bars as f64) as f32, g.lo, g.axis_hi)
}

/// Where frequency `f` sits in a plane drawn in `r`, if inside it.
pub fn y_of(r: Rect, v: &View, g: &Geometry, f: f32) -> Option<f32> {
    if !(f >= g.lo && f <= g.axis_hi && f <= g.sample_rate as f32 / 2.0) {
        return None;
    }
    let b = g.bar_pos(f);
    let y = r.bottom() - ((b - v.b0) / (v.b1 - v.b0)) as f32 * r.height();
    (r.top()..=r.bottom()).contains(&y).then_some(y)
}

/// Where time `t` (seconds) sits across `r`.
pub fn x_of(r: Rect, v: &View, g: &Geometry, t: f64) -> f32 {
    let k = t * g.frame_rate();
    r.left() + ((k - v.t0) / (v.t1 - v.t0)) as f32 * r.width()
}

/// A label on a dark backing, readable over any picture, kept inside the
/// painter's clip.
pub fn tag(p: &egui::Painter, at: Pos2, align: egui::Align2, text: String, size: f32, ink: Color32) -> Rect {
    let galley = p.layout_no_wrap(text, egui::FontId::proportional(size), ink);
    let s = galley.size();
    let r = align.anchor_size(at, s);
    let clip = p.clip_rect().shrink(2.0);
    let min = Pos2::new(
        r.left().clamp(clip.left(), (clip.right() - s.x).max(clip.left())),
        r.top().clamp(clip.top(), (clip.bottom() - s.y).max(clip.top())),
    );
    let r = Rect::from_min_size(min, s);
    p.rect_filled(r.expand2(egui::vec2(3.0, 1.0)), 3.0, Color32::from_black_alpha(185));
    p.galley(min, galley, ink);
    r
}

/// "C4", "F#2".
pub fn note_name(midi: u8) -> String {
    format!("{}{}", super::NOTE_NAMES[usize::from(midi % 12)], i32::from(midi) / 12 - 1)
}

/// The width lane's picture for view `v` across `w` columns: per column and
/// octave, the least alike moment (a problem shows), the top row highest.
pub fn width_image(w: usize, v: &View, g: &Geometry, lanes: &crate::lanes::Lanes) -> egui::ColorImage {
    let rows = crate::lanes::WIDTH_BANDS.len();
    let mut px = vec![Color32::from_rgb(10, 12, 18); w * rows];
    let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(w as f32, 1.0));
    for (x, rg) in columns(r, v, g, lanes.width.len()) {
        let x = (x as usize).min(w - 1);
        // One walk per column: each octave's least value, folded in the same
        // order as a walk per octave would, skipping silent (NaN) steps.
        let mut least = [f32::INFINITY; crate::lanes::WIDTH_BANDS.len()];
        for step in &lanes.width[rg] {
            for b in 0..rows {
                let c = step[b];
                if !c.is_nan() {
                    least[b] = f32::min(least[b], c);
                }
            }
        }
        for (b, &c) in least.iter().enumerate() {
            if c.is_finite() {
                px[(rows - 1 - b) * w + x] = width_colour(c);
            }
        }
    }
    egui::ColorImage { size: [w, rows], pixels: px }
}

/// The harmonics of `f0` that fall in the plane: (number, height).
pub fn harmonics(r: Rect, v: &View, g: &Geometry, f0: f32) -> Vec<(u32, f32)> {
    (1..=16).filter_map(|k| y_of(r, v, g, f0 * k as f32).map(|y| (k, y))).collect()
}

/// A ruler of `f0`'s harmonics across the plane, the fundamental labelled.
pub fn draw_ruler(p: &egui::Painter, r: Rect, v: &View, g: &Geometry, f0: f32) {
    let ink = Color32::from_rgb(255, 214, 102);
    // Labels from the fundamental up, each only with room above the last.
    let mut last_label = f32::INFINITY;
    for (k, y) in harmonics(r, v, g, f0) {
        let (w, a) = if k == 1 { (1.6, 230) } else { (1.0, 150) };
        p.line_segment([Pos2::new(r.left(), y), Pos2::new(r.right(), y)],
            Stroke::new(w, Color32::from_rgba_unmultiplied(ink.r(), ink.g(), ink.b(), a)));
        if last_label - y < 18.0 {
            continue;
        }
        last_label = y;
        let label = if k == 1 { format!("f0 {} · {f0:.1} Hz", note_of(f0)) } else { format!("×{k}") };
        tag(p, Pos2::new(r.right() - 4.0, y - 1.0), egui::Align2::RIGHT_BOTTOM, label, 13.0, ink);
    }
}

/// The pitch classes of a major or minor key (natural minor).
pub fn scale_of(root: usize, minor: bool) -> [usize; 7] {
    let steps = if minor { [0, 2, 3, 5, 7, 8, 10] } else { [0, 2, 4, 5, 7, 9, 11] };
    steps.map(|s| (root + s) % 12)
}

/// Thin lines at every note of the key in the plane, the tonic brighter and
/// named. Left out where they would be closer than 3 points apart: lines
/// that dense are a texture, not a guide.
pub fn draw_key(p: &egui::Painter, r: Rect, v: &View, g: &Geometry, (root, minor): (usize, bool)) {
    let notes = scale_of(root, minor);
    let mut lines = Vec::new();
    for midi in 12..=127u8 {
        let pc = usize::from(midi) % 12;
        if !notes.contains(&pc) {
            continue;
        }
        let f = 440.0 * 2f32.powf((f32::from(midi) - 69.0) / 12.0);
        if let Some(y) = y_of(r, v, g, f) {
            lines.push((pc == root, midi, y));
        }
    }
    let close = lines.windows(2).any(|w| (w[0].2 - w[1].2).abs() < 3.0);
    let tonic = Color32::from_rgba_unmultiplied(148, 177, 255, 200);
    let other = Color32::from_rgba_unmultiplied(148, 177, 255, 90);
    for (is_tonic, midi, y) in lines {
        if close && !is_tonic {
            continue;
        }
        p.line_segment([Pos2::new(r.left(), y), Pos2::new(r.right(), y)], Stroke::new(if is_tonic { 1.0 } else { 0.6 }, if is_tonic { tonic } else { other }));
        if is_tonic {
            tag(p, Pos2::new(r.right() - 4.0, y - 1.0), egui::Align2::RIGHT_BOTTOM, note_name(midi), 13.0, Color32::from_rgb(170, 195, 255));
        }
    }
}

/// The parts and the chords in a band across `r`, for the time window of
/// `v`: parts as tinted spans with their letter, chords as names where they
/// fit.
pub fn draw_band(p: &egui::Painter, r: Rect, v: &View, g: &Geometry, m: &Marks) {
    p.rect_filled(r, 0.0, Color32::from_rgb(14, 16, 24));
    let tints = [(148, 177, 255), (255, 170, 120), (140, 220, 160), (230, 140, 220), (240, 220, 120), (120, 210, 230)];
    for &(s, e, letter) in m.sections.iter() {
        let (x0, x1) = (x_of(r, v, g, f64::from(s)).max(r.left()), x_of(r, v, g, f64::from(e)).min(r.right()));
        if x1 <= x0 {
            continue;
        }
        let (cr, cg, cb) = tints[(letter as usize).wrapping_sub('A' as usize) % tints.len()];
        p.rect_filled(Rect::from_min_max(Pos2::new(x0, r.top()), Pos2::new(x1, r.bottom())), 0.0, Color32::from_rgba_unmultiplied(cr, cg, cb, 38));
        p.line_segment([Pos2::new(x0, r.top()), Pos2::new(x0, r.bottom())], Stroke::new(1.0, Color32::from_rgba_unmultiplied(cr, cg, cb, 160)));
        if x1 - x0 > 14.0 {
            super::text_inside(p, Pos2::new(x0 + 3.0, r.center().y), egui::Align2::LEFT_CENTER, letter.to_string(),
                egui::FontId::proportional(14.0), Color32::from_rgb(cr, cg, cb));
        }
    }
    let font = egui::FontId::proportional(13.0);
    let mut last_end = f32::NEG_INFINITY;
    for (s, e, name) in m.chords.iter() {
        let (s, e) = (*s, *e);
        if name == "N.C." {
            continue;
        }
        let x0 = x_of(r, v, g, f64::from(s));
        let x1 = x_of(r, v, g, f64::from(e));
        if x1 < r.left() || x0 > r.right() {
            continue;
        }
        // Clear of the left edge's label and of a part's letter starting here.
        let mut at = x0.max(r.left() + 18.0);
        if m.sections.iter().any(|&(ss, _, _)| (x_of(r, v, g, f64::from(ss)) - at).abs() < 18.0) {
            at += 18.0;
        }
        // A name needs room: about 8 points a letter, and clear of the last.
        let need = 8.0 * name.chars().count() as f32 + 6.0;
        if x1 - at < need || at < last_end {
            continue;
        }
        super::text_inside(p, Pos2::new(at + 2.0, r.center().y), egui::Align2::LEFT_CENTER, name.clone(), font.clone(),
            Color32::from_gray(245));
        last_end = at + need;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spectrum::freq_scale::FreqScale;
    use crate::spectrum::wholetrack::Transform;

    fn geo() -> Geometry {
        Geometry {
            sample_rate: 48_000,
            hop: 480,
            bars: 1000,
            lo: 20.0,
            hi: 20_000.0,
            axis_hi: 20_000.0,
            scale: FreqScale::Log,
            transform: Transform::Superlet,
            data_bars: 1000,
        }
    }

    #[test]
    fn notes_are_named_with_their_cents() {
        assert_eq!(note_of(440.0), "A4 ±0¢");
        assert_eq!(note_of(261.63), "C4 ±0¢");
        assert_eq!(note_of(443.0), "A4 +12¢");
        assert_eq!(note_of(27.5), "A0 ±0¢");
        assert_eq!(note_of(438.0), "A4 −8¢");
        assert_eq!(note_of(0.0), "");
    }

    #[test]
    fn a_frequency_and_its_height_are_each_others_inverse() {
        let g = geo();
        let v = View { t0: 0.0, t1: 100.0, b0: 100.0, b1: 900.0 };
        let r = Rect::from_min_size(Pos2::new(10.0, 20.0), egui::vec2(400.0, 300.0));
        for f in [80.0f32, 440.0, 1000.0, 5000.0] {
            let y = y_of(r, &v, &g, f).expect("in view");
            let back = freq_at(r, &v, &g, y);
            assert!((back / f - 1.0).abs() < 1e-3, "{f} -> {y} -> {back}");
        }
        assert_eq!(y_of(r, &v, &g, 25_000.0), None, "above the axis");
    }

    #[test]
    fn the_ruler_marks_whole_multiples_upward() {
        let g = geo();
        let v = View::full(100, 1000);
        let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(400.0, 600.0));
        let h = harmonics(r, &v, &g, 110.0);
        assert_eq!(h.first().map(|x| x.0), Some(1));
        assert_eq!(h.len(), 16, "110 × 16 = 1760 Hz is on the axis");
        assert!(h.windows(2).all(|w| w[1].1 < w[0].1), "each harmonic higher up");
        // On a log axis the octaves are equally spaced.
        let gap = |a: usize, b: usize| h[a - 1].1 - h[b - 1].1;
        assert!((gap(1, 2) - gap(2, 4)).abs() < 0.5);
    }

    #[test]
    fn notes_are_named_with_their_octave() {
        assert_eq!(note_name(69), "A4");
        assert_eq!(note_name(61), "C#4");
    }

    #[test]
    fn keys_hold_their_seven_notes() {
        assert_eq!(scale_of(0, false), [0, 2, 4, 5, 7, 9, 11]);
        assert_eq!(scale_of(9, true), [9, 11, 0, 2, 4, 5, 7], "A minor has C major's notes");
    }

    #[test]
    fn times_map_across_the_view() {
        let g = geo();
        let v = View { t0: 100.0, t1: 200.0, b0: 0.0, b1: 1000.0 };
        let r = Rect::from_min_size(Pos2::new(0.0, 0.0), egui::vec2(100.0, 10.0));
        assert_eq!(x_of(r, &v, &g, 1.0), 0.0, "frame 100 at 100 frames a second");
        assert_eq!(x_of(r, &v, &g, 2.0), 100.0);
    }
}

/// The lanes under the plot (1.6.3), which of them are shown.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Lane {
    Loudness,
    Brightness,
    Width,
}

impl Lane {
    pub const ALL: [Lane; 3] = [Lane::Loudness, Lane::Brightness, Lane::Width];
    pub fn label(self) -> &'static str {
        match self {
            Lane::Loudness => "Loudness",
            Lane::Brightness => "Brightness",
            Lane::Width => "Width",
        }
    }
    pub fn tip(self) -> &'static str {
        match self {
            Lane::Loudness => "Momentary (thin) and short-term (thick) loudness, −40 to 0 LUFS; red ticks where a sample reaches −1 dBFS or more",
            Lane::Brightness => "Spectral centroid (the line, 100 Hz to 10 kHz on a log scale) and spectral flux (the shading: how much of the spectrum is new)",
            Lane::Width => "How alike Left and Right are in each octave, 50 Hz (bottom) to 12.8 kHz: blue alike (mono), pale unrelated, red opposite",
        }
    }
}

/// The value index of lanes for seconds `t` (each value covers the tenth of
/// a second before its end).
fn lane_index(t: f64) -> isize {
    (t / f64::from(crate::lanes::STEP)).floor() as isize
}

/// For each pixel column of `r`, the range of lane values it covers.
fn columns(r: Rect, v: &View, g: &Geometry, len: usize) -> Vec<(f32, std::ops::Range<usize>)> {
    let w = r.width().max(1.0) as usize;
    let (t0, t1) = (g.frame_time(v.t0), g.frame_time(v.t1));
    (0..w)
        .filter_map(|x| {
            let a = t0 + (t1 - t0) * x as f64 / w as f64;
            let b = t0 + (t1 - t0) * (x + 1) as f64 / w as f64;
            let (i0, i1) = (lane_index(a).max(0) as usize, (lane_index(b).max(0) as usize + 1).min(len));
            (i0 < i1).then(|| (r.left() + x as f32 + 0.5, i0..i1))
        })
        .collect()
}

/// `columns` for `len`, reusing `held` when it was made for that length
/// (the same view, rect and geometry within one `draw_lane`).
fn columns_held<'a>(held: &'a mut Option<(usize, Vec<(f32, std::ops::Range<usize>)>)>, r: Rect, v: &View, g: &Geometry, len: usize)
    -> &'a [(f32, std::ops::Range<usize>)] {
    if held.as_ref().is_none_or(|(n, _)| *n != len) {
        *held = Some((len, columns(r, v, g, len)));
    }
    &held.as_ref().expect("just made").1
}

pub fn draw_lane(p: &egui::Painter, r: Rect, v: &View, g: &Geometry, lanes: &crate::lanes::Lanes, lane: Lane) {
    p.rect_filled(r, 0.0, Color32::from_rgb(10, 12, 18));
    // Each lane length's columns, made once per draw: the lanes are
    // normally all one length, so a lane makes them once, not per series.
    let mut held: Option<(usize, Vec<(f32, std::ops::Range<usize>)>)> = None;
    let line = |cols: &[(f32, std::ops::Range<usize>)], vals: &[f32], lo: f32, hi: f32, f: &dyn Fn(f32) -> f32, w: f32, c: Color32| {
        let pts: Vec<Pos2> = cols.iter()
            .map(|(x, rg)| {
                let m = vals[rg.clone()].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let k = ((f(m) - f(lo)) / (f(hi) - f(lo))).clamp(0.0, 1.0);
                Pos2::new(*x, r.bottom() - k * r.height())
            })
            .collect();
        if pts.len() > 1 {
            p.add(egui::Shape::line(pts, Stroke::new(w, c)));
        }
    };
    let id = |x: f32| x;
    match lane {
        Lane::Loudness => {
            for db in [-30.0f32, -20.0, -10.0] {
                let y = r.bottom() - (db + 40.0) / 40.0 * r.height();
                p.line_segment([Pos2::new(r.left(), y), Pos2::new(r.right(), y)], Stroke::new(0.5, Color32::from_gray(40)));
            }
            line(columns_held(&mut held, r, v, g, lanes.momentary.len()), &lanes.momentary, -40.0, 0.0, &id, 1.0, Color32::from_rgba_unmultiplied(148, 177, 255, 150));
            line(columns_held(&mut held, r, v, g, lanes.short.len()), &lanes.short, -40.0, 0.0, &id, 1.8, Color32::from_rgb(200, 215, 255));
            for (x, rg) in columns_held(&mut held, r, v, g, lanes.peak.len()) {
                let x = *x;
                if lanes.peak[rg.clone()].iter().any(|&pk| pk >= -1.0) {
                    p.line_segment([Pos2::new(x, r.top()), Pos2::new(x, r.top() + 5.0)], Stroke::new(1.0, Color32::from_rgb(255, 90, 80)));
                }
            }
        }
        Lane::Brightness => {
            for (x, rg) in columns_held(&mut held, r, v, g, lanes.flux.len()) {
                let x = *x;
                let f = lanes.flux[rg.clone()].iter().copied().fold(0.0f32, f32::max);
                p.line_segment([Pos2::new(x, r.bottom()), Pos2::new(x, r.bottom() - (f * 2.0).min(1.0) * r.height())],
                    Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 200, 120, 50)));
            }
            line(columns_held(&mut held, r, v, g, lanes.centroid.len()), &lanes.centroid, 100.0, 10_000.0, &|x: f32| x.max(1.0).log10(), 1.4, Color32::from_rgb(255, 214, 102));
        }
        Lane::Width => {
            // One picture, made again only when the view or the lanes
            // change: painting a line per column and octave every frame
            // (some 13 000 shapes) is what made the lane slow.
            let w = r.width().max(1.0) as usize;
            let key = egui::Id::new(("width lane", lanes.width.as_ptr() as usize, lanes.width.len(), w,
                v.t0.to_bits(), v.t1.to_bits(), g.hop, g.sample_rate));
            let slot = egui::Id::new("width lane picture");
            let ctx = p.ctx();
            let tex = match ctx.data(|d| d.get_temp::<(egui::Id, egui::TextureHandle)>(slot)) {
                Some((k, t)) if k == key => t,
                Some((_, mut t)) => {
                    t.set(width_image(w, v, g, lanes), egui::TextureOptions::NEAREST);
                    ctx.data_mut(|d| d.insert_temp(slot, (key, t.clone())));
                    t
                }
                None => {
                    let t = ctx.load_texture("width lane", width_image(w, v, g, lanes), egui::TextureOptions::NEAREST);
                    ctx.data_mut(|d| d.insert_temp(slot, (key, t.clone())));
                    t
                }
            };
            p.image(tex.id(), r, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
    }
    tag(p, Pos2::new(r.left() + 3.0, r.top() + 1.0), egui::Align2::LEFT_TOP, lane.label().into(), 11.0, Color32::from_gray(200));
}

/// Two versions' difference as a picture, a column per tenth of a second
/// and a row per sixth of an octave (the top row the highest): red where
/// the other version is louder, blue where it is quieter, ±6 dB full.
pub fn versions_image(d: &crate::versions::Diff) -> egui::ColorImage {
    // At most 8192 columns (a texture's side): a long song's are averaged.
    let step = d.cols.len().div_ceil(8192).max(1);
    let w = d.cols.len().div_ceil(step).max(1);
    let h = crate::versions::ROWS;
    let mut px = vec![Color32::from_rgb(10, 12, 18); w * h];
    for (x, group) in d.cols.chunks(step).enumerate() {
        for r in 0..h {
            let vals: Vec<f32> = group.iter().map(|c| c[r]).filter(|v| !v.is_nan()).collect();
            if vals.is_empty() {
                continue;
            }
            let v = vals.iter().sum::<f32>() / vals.len() as f32;
            let k = (v / 6.0).clamp(-1.0, 1.0);
            let base = (24.0, 26.0, 34.0);
            let to = if k >= 0.0 { (235.0, 70.0, 60.0) } else { (70.0, 120.0, 240.0) };
            let a = k.abs();
            px[(h - 1 - r) * w + x] = Color32::from_rgb((base.0 + (to.0 - base.0) * a) as u8, (base.1 + (to.1 - base.1) * a) as u8, (base.2 + (to.2 - base.2) * a) as u8);
        }
    }
    egui::ColorImage { size: [w, h], pixels: px }
}

/// The part of the versions picture this view's time window covers.
pub fn versions_uv(v: &View, g: &Geometry, cols: usize) -> Rect {
    let span = cols.max(1) as f64 * f64::from(crate::versions::STEP);
    let u = |k: f64| (g.frame_time(k) / span) as f32;
    Rect::from_min_max(Pos2::new(u(v.t0), 0.0), Pos2::new(u(v.t1), 1.0))
}

/// 1 (alike) deep blue, 0 pale, −1 (opposite) red.
pub fn width_colour(c: f32) -> Color32 {
    let c = c.clamp(-1.0, 1.0);
    let mix = |a: (f32, f32, f32), b: (f32, f32, f32), k: f32| {
        Color32::from_rgb((a.0 + (b.0 - a.0) * k) as u8, (a.1 + (b.1 - a.1) * k) as u8, (a.2 + (b.2 - a.2) * k) as u8)
    };
    let pale = (225.0, 225.0, 210.0);
    if c >= 0.0 { mix(pale, (30.0, 60.0, 150.0), c) } else { mix(pale, (220.0, 50.0, 40.0), -c) }
}

#[cfg(test)]
mod lane_tests {
    use super::*;

    #[test]
    fn a_louder_band_is_red_a_quieter_one_blue_and_silence_dark() {
        let mut cols = vec![[f32::NAN; crate::versions::ROWS]; 2];
        cols[0][0] = 6.0;
        cols[1][0] = -6.0;
        let img = versions_image(&crate::versions::Diff { cols, lag_s: 0.0, level_db: 0.0 });
        let h = crate::versions::ROWS;
        assert_eq!(img.size, [2, h]);
        assert_eq!(img.pixels[(h - 1) * 2], Color32::from_rgb(235, 70, 60), "bottom row, first column");
        assert_eq!(img.pixels[(h - 1) * 2 + 1], Color32::from_rgb(70, 120, 240));
        assert_eq!(img.pixels[0], Color32::from_rgb(10, 12, 18));
    }

    #[test]
    fn width_colours_run_from_red_through_pale_to_blue() {
        assert_eq!(width_colour(1.0), Color32::from_rgb(30, 60, 150));
        assert_eq!(width_colour(-1.0), Color32::from_rgb(220, 50, 40));
        assert_eq!(width_colour(0.0), Color32::from_rgb(225, 225, 210));
    }

    #[test]
    fn each_column_covers_the_tenths_under_it() {
        let g = Geometry {
            sample_rate: 48_000, hop: 480, bars: 10, lo: 20.0, hi: 20_000.0, axis_hi: 20_000.0,
            scale: crate::spectrum::freq_scale::FreqScale::Log, transform: crate::spectrum::wholetrack::Transform::Superlet, data_bars: 10,
        };
        // 100 frames a second; 0–10 s across 100 columns: one tenth each.
        let v = View { t0: 0.0, t1: 1000.0, b0: 0.0, b1: 10.0 };
        let r = Rect::from_min_size(Pos2::ZERO, egui::vec2(100.0, 10.0));
        let c = columns(r, &v, &g, 100);
        assert_eq!(c.len(), 100);
        assert!(c[0].1.start == 0 && (1..=2).contains(&c[0].1.end), "{:?}", c[0].1);
        assert_eq!(c[99].1.end, 100);
        assert!(columns(r, &v, &g, 50).len() <= 51, "past the end of the song: no column");
    }
}

/// A note pinned to the spectrum (1.6.3): a time, a frequency and words.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Note {
    pub t: f64,
    pub f: f32,
    pub text: String,
}

/// Where a song's notes are kept: in Moosik's own folder, by the song's
/// path, never beside the music.
pub fn notes_file(moosik: &std::path::Path, song: &std::path::Path) -> std::path::PathBuf {
    // FNV-1a of the path: stable across runs, unlike std's hasher.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in song.to_string_lossy().as_bytes() {
        h = (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3);
    }
    moosik.join("notes").join(format!("{h:016x}.json"))
}

pub fn load_notes(file: &std::path::Path) -> Vec<Note> {
    std::fs::read_to_string(file).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

/// Write the notes (none: the file goes), by a temporary file and a rename.
pub fn save_notes(file: &std::path::Path, notes: &[Note]) -> Result<(), String> {
    if notes.is_empty() {
        return match std::fs::remove_file(file) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.to_string()),
            _ => Ok(()),
        };
    }
    let dir = file.parent().ok_or("no folder")?;
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let tmp = file.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(notes).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, file).map_err(|e| e.to_string())
}

/// Each note as a pin with its words, where it is in view.
pub fn draw_notes(p: &egui::Painter, r: Rect, v: &View, g: &Geometry, notes: &[Note]) {
    let ink = Color32::from_rgb(255, 236, 140);
    for n in notes {
        let x = x_of(r, v, g, n.t);
        let Some(y) = y_of(r, v, g, n.f) else { continue };
        if !(r.left()..=r.right()).contains(&x) {
            continue;
        }
        let c = Pos2::new(x, y);
        p.circle_filled(c, 3.5, ink);
        p.circle_stroke(c, 3.5, Stroke::new(1.0, Color32::BLACK));
        let at = c + egui::vec2(6.0, -6.0);
        let galley = p.layout_no_wrap(n.text.clone(), egui::FontId::proportional(11.0), Color32::BLACK);
        let bg = Rect::from_min_size(at - egui::vec2(2.0, galley.size().y), galley.size() + egui::vec2(4.0, 2.0));
        p.rect_filled(bg, 3.0, ink);
        p.galley(Pos2::new(at.x, bg.top() + 1.0), galley, Color32::BLACK);
    }
}

/// The selection box (1.6.3): drawn, and described.
pub fn draw_box(p: &egui::Painter, r: Rect, v: &View, g: &Geometry, b: &crate::audition::Region) {
    let (x0, x1) = (x_of(r, v, g, b.t0), x_of(r, v, g, b.t1));
    let nyq = g.sample_rate as f32 / 2.0;
    let clampf = |f: f32| f.clamp(g.lo, g.axis_hi.min(nyq));
    let y = |f: f32| {
        let b = g.bar_pos(clampf(f));
        r.bottom() - ((b - v.b0) / (v.b1 - v.b0)) as f32 * r.height()
    };
    let rect = Rect::from_two_pos(Pos2::new(x0, y(b.f0)), Pos2::new(x1, y(b.f1)));
    p.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(120, 220, 255, 28));
    p.rect_stroke(rect, 0.0, Stroke::new(1.2, Color32::from_rgb(120, 220, 255)), egui::StrokeKind::Inside);
}

#[cfg(test)]
mod note_tests {
    use super::*;

    #[test]
    fn notes_round_trip_and_an_empty_list_removes_the_file() {
        let dir = std::env::temp_dir().join(format!("moosik-notes-{}", std::process::id()));
        let file = notes_file(&dir, std::path::Path::new("C:/Music/a.flac"));
        assert_eq!(file, notes_file(&dir, std::path::Path::new("C:/Music/a.flac")), "stable");
        assert_ne!(file, notes_file(&dir, std::path::Path::new("C:/Music/b.flac")));
        let notes = vec![Note { t: 12.5, f: 440.0, text: "the high hat".into() }];
        save_notes(&file, &notes).unwrap();
        assert_eq!(load_notes(&file), notes);
        save_notes(&file, &[]).unwrap();
        assert!(!file.exists());
        assert!(load_notes(&file).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
