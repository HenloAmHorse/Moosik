//! Listen's visualizer (1.6.4): the whole window given over to the music.
//! The Visualize pill on the cover (or I) opens it; Esc or I leaves, and a
//! double-click goes full screen. Three looks, drawn only from the live
//! spectrum bars (read, never changed) and the shell's low-end energy, each
//! built straight into one mesh: Halo (bars round the cover in the middle),
//! Waves (a mirrored, flowing band with drifting sparks) and Aurora
//! (curtains of light from four ranges, under faint stars). Paused, the
//! levels and the flow clock hold, so nothing moves and nothing is redrawn.

use std::f32::consts::{FRAC_PI_2, PI};

use egui::Mesh;

use super::*;

pub(crate) const STYLES: [&str; 3] = ["Halo", "Waves", "Aurora"];
const BANDS: usize = 64;

#[derive(Default)]
pub(crate) struct State {
    pub(crate) open: bool,
    /// The spectrum folded into `BANDS`, smoothed: quick up, slow down.
    pub(crate) bands: Vec<f32>,
    peaks: Vec<f32>,
    /// The flow clock: runs while playing with animations on, faster with
    /// the low end. Everything that drifts is a function of it.
    pub(crate) flow: f32,
}

impl State {
    /// One frame of following the music. Paused (or nothing to read), the
    /// levels hold where they were.
    pub(crate) fn step(&mut self, m: &[f32], dt: f32, playing: bool, motion: bool, energy: f32) {
        if self.bands.len() != BANDS {
            self.bands = vec![0.0; BANDS];
            self.peaks = vec![0.0; BANDS];
        }
        if !playing || m.is_empty() {
            return;
        }
        let rise = 1.0 - (-dt * 28.0).exp();
        let fall = 1.0 - (-dt * 5.0).exp();
        for i in 0..BANDS {
            let a = (i * m.len() / BANDS).min(m.len() - 1);
            let b = ((i + 1) * m.len() / BANDS).clamp(a + 1, m.len());
            let v = m[a..b].iter().fold(0.0f32, |acc, x| acc.max(*x)).clamp(0.0, 1.0);
            let t = v * v;
            let s = &mut self.bands[i];
            *s += (t - *s) * if t > *s { rise } else { fall };
            let p = &mut self.peaks[i];
            *p = (*p - dt * 0.45).max(*s);
        }
        if motion {
            self.flow += dt * (0.35 + 1.6 * energy);
        }
    }

    /// The level at `u` (0 bass … 1 treble), between bands.
    fn at(&self, u: f32) -> f32 {
        let x = u.clamp(0.0, 1.0) * (BANDS - 1) as f32;
        let i = x as usize;
        lerp(self.bands[i], self.bands[(i + 1).min(BANDS - 1)], x - i as f32)
    }

    /// The mean level over `lo..hi` (fractions of the range).
    fn range(&self, lo: f32, hi: f32) -> f32 {
        let a = (lo * BANDS as f32) as usize;
        let b = ((hi * BANDS as f32) as usize).clamp(a + 1, BANDS);
        self.bands[a..b].iter().sum::<f32>() / (b - a) as f32
    }
}

/// The colour as bright and saturated as a light: the cover's hue, glowing.
fn vivid(c: Color32) -> Color32 {
    let mut h = egui::ecolor::Hsva::from(c);
    h.s = h.s.max(0.55);
    h.v = 1.0;
    h.a = 1.0;
    h.into()
}

/// Light added to what is under it (premultiplied with alpha 0).
fn add(c: Color32, a: f32) -> Color32 {
    let a = a.clamp(0.0, 1.0);
    let m = |x: u8| (x as f32 * a) as u8;
    Color32::from_rgba_premultiplied(m(c.r()), m(c.g()), m(c.b()), 0)
}

/// A fixed pseudo-random number in 0..1 for `i`.
fn hash(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    x ^= x >> 15;
    x = x.wrapping_mul(0x85EB_CA6B);
    x ^= x >> 13;
    (x & 0xFF_FFFF) as f32 / 16_777_216.0
}

/// A quad with its own corner colours (a, b on one end; c, d on the other).
fn quad(mesh: &mut Mesh, p: [Pos2; 4], c: [Color32; 4]) {
    let i = mesh.vertices.len() as u32;
    for k in 0..4 {
        mesh.colored_vertex(p[k], c[k]);
    }
    mesh.add_triangle(i, i + 1, i + 2);
    mesh.add_triangle(i + 1, i + 3, i + 2);
}

/// A soft round light: bright in the middle, nothing at `r`.
fn radial_glow(mesh: &mut Mesh, c: Pos2, r: f32, col: Color32) {
    let i = mesh.vertices.len() as u32;
    mesh.colored_vertex(c, col);
    let n = 48u32;
    for k in 0..n {
        mesh.colored_vertex(c + Vec2::angled(k as f32 / n as f32 * std::f32::consts::TAU) * r, Color32::TRANSPARENT);
    }
    for k in 0..n {
        mesh.add_triangle(i, i + 1 + k, i + 1 + (k + 1) % n);
    }
}

/// A small soft spark: a dim halo round a bright core.
fn spark(mesh: &mut Mesh, at: Pos2, size: f32, col: Color32, a: f32) {
    for (s, k) in [(size * 3.0, 0.22), (size, 1.0)] {
        let r = Rect::from_center_size(at, Vec2::splat(s));
        mesh.add_colored_rect(r, add(col, a * k));
    }
}

impl MoosikApp {
    pub(super) fn viz_set_open(&mut self, open: bool) {
        self.shell.viz.open = open;
        if open {
            let secs = self.shell_secs(420.0);
            self.shell.restart("viz", 0.0, 1.0, secs);
        } else {
            let secs = self.shell_secs(460.0);
            self.shell.restart("content", 0.0, 1.0, secs);
        }
    }

    /// On Listen: a Visualize pill on the cover's corner while the pointer
    /// is over it, and the I key.
    pub(super) fn viz_entry(&mut self, ui: &egui::Ui, cover: Rect, accent: Color32) {
        let typing = ui.ctx().wants_keyboard_input();
        let (key, over) = ui.input(|i| (i.key_pressed(egui::Key::I) && i.modifiers.is_none(),
            i.pointer.hover_pos().is_some_and(|p| cover.contains(p))));
        let r = Rect::from_min_size(cover.left_top() + Vec2::new(12.0, 12.0), Vec2::new(96.0, 30.0));
        let clicked = over && pill_button(ui.ctx(), "shell_viz", r, "Visualize", accent, None, true)
            .on_hover_text("Fill the window with the music (I). Esc leaves; double-click for full screen")
            .clicked();
        if clicked || (key && !typing) {
            self.viz_set_open(true);
        }
    }

    /// The whole window: the chosen look, the song in a corner, the lyric
    /// line as a subtitle, the progress along the bottom, and the looks and
    /// a close button top right while the pointer moves.
    pub(super) fn visualizer_ui(&mut self, ctx: &egui::Context, accent: Color32, idle: f32, dt: f32) {
        let v = &self.appearance.visual;
        let (style, lyrics_on, motion) = (v.viz_style as usize % STYLES.len(), v.viz_lyrics, v.animations);
        let playing = self.play_state == PlayState::Playing;
        let energy = if motion { self.shell.energy } else { 0.0 };
        self.shell.viz.step(&self.spectrum_window.analyzer.magnitudes, dt, playing, motion, energy);
        if playing {
            self.shell.ambient = true;
        }
        let secs = self.shell_secs(420.0);
        let a = self.shell.tween("viz", 1.0, secs, ease_out_quart);
        let typing = ctx.wants_keyboard_input();
        let (key, esc) = ctx.input(|i| (i.key_pressed(egui::Key::I) && i.modifiers.is_none(), i.key_pressed(egui::Key::Escape)));
        let track = self.current_index.and_then(|i| self.playlist.get(i)).map(|t| (t.path.clone(), t.title.clone(), t.artist.clone()));
        let art = track.as_ref().and_then(|t| self.art_cache.get_or_load(&t.0, ctx));
        let progress = match (self.current_duration(), self.current_index) {
            (Some(d), Some(_)) if d.as_secs_f32() > 0.0 => (self.elapsed_display().as_secs_f32() / d.as_secs_f32()).clamp(0.0, 1.0),
            _ => 0.0,
        };
        let mut screen = ctx.screen_rect();
        egui::CentralPanel::default().frame(egui::Frame::NONE).show(ctx, |ui| {
            screen = ui.max_rect();
            if ui.interact(screen, Id::new("viz_bg"), Sense::click()).double_clicked() {
                let f = !self.shell.full_screen;
                self.set_full_screen(ctx, f);
            }
            let p = ui.painter();
            let scrim_a = if ui.visuals().dark_mode { 150.0 } else { 228.0 };
            p.rect_filled(screen, 0, Color32::from_black_alpha((scrim_a * a) as u8));
            let s = &self.shell.viz;
            let mut mesh = Mesh::default();
            let cover = match style {
                0 => Some(halo(&mut mesh, s, screen, accent, a, energy)),
                1 => { waves(&mut mesh, s, screen, accent, a); None }
                _ => { aurora(&mut mesh, s, screen, accent, a); None }
            };
            p.add(egui::Shape::mesh(mesh));
            let white = |k: f32| Color32::from_white_alpha((255.0 * k * a) as u8);
            if let Some(c) = cover {
                p.rect_filled(c.translate(Vec2::new(0.0, 10.0)).expand(4.0), 22, Color32::from_black_alpha((90.0 * a) as u8));
                match art {
                    Some((tex, w, h)) => {
                        egui::Image::new((tex, c.size())).corner_radius(18).tint(white(1.0))
                            .paint_at(ui, crate::fit_rect_preserve(c, w, h));
                    }
                    None => { p.rect_filled(c, 18, with_alpha(accent, 0.35 * a)); }
                }
            }
            // The song, top left; with Halo the cover is already in the middle.
            if let Some((_, title, artist)) = &track {
                let mut x = screen.left() + 28.0;
                if cover.is_none() && let Some((tex, w, h)) = art {
                    let r = Rect::from_min_size(screen.left_top() + Vec2::splat(24.0), Vec2::splat(56.0));
                    egui::Image::new((tex, r.size())).corner_radius(8).tint(white(1.0))
                        .paint_at(ui, crate::fit_rect_preserve(r, w, h));
                    x = r.right() + 14.0;
                }
                p.text(Pos2::new(x, screen.top() + 28.0), egui::Align2::LEFT_TOP, title, crate::name_font(title, 20.0), white(0.95));
                p.text(Pos2::new(x, screen.top() + 56.0), egui::Align2::LEFT_TOP, artist, crate::name_font(artist, 14.0), white(0.6));
            }
            let bar = Rect::from_min_max(Pos2::new(screen.left(), screen.bottom() - 3.0), screen.max);
            p.rect_filled(bar, 0, white(0.10));
            p.rect_filled(Rect::from_min_size(bar.min, Vec2::new(bar.width() * progress, 3.0)), 0, with_alpha(vivid(accent), 0.85 * a));
        });
        if lyrics_on {
            self.paint_subtitles(ctx, Rect::from_min_max(screen.min, Pos2::new(screen.right(), screen.bottom() - 30.0)));
        }

        // The looks and close, top right, while the pointer is about.
        let shown = idle < 3.0 || self.shell.viz_hover;
        let secs = self.shell_secs(300.0);
        let k = self.shell.spring("viz_ui", if shown { 1.0 } else { 0.0 }, secs);
        if !playing && idle < 3.0 {
            ctx.request_repaint_after(std::time::Duration::from_secs_f32(3.05 - idle));
        }
        let mut close = false;
        self.shell.viz_hover = false;
        if k > 0.01 {
            let labels = [STYLES[0], STYLES[1], STYLES[2], "×"];
            let w = 78.0 * 3.0 + 36.0 + 8.0 * 3.0;
            let at = Pos2::new(screen.right() - 24.0 - w, screen.top() + 22.0);
            let mut pick = None;
            let hover = egui::Area::new(Id::new("viz_controls")).order(egui::Order::Foreground).fixed_pos(at).show(ctx, |ui| {
                ui.multiply_opacity(k);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let vector = self.appearance.visual.vector_icons;
                    for (i, l) in labels.iter().enumerate() {
                        let size = Vec2::new(if i == 3 { 36.0 } else { 78.0 }, 30.0);
                        let (r, resp) = ui.allocate_exact_size(size, Sense::click());
                        let resp = resp.on_hover_cursor(egui::CursorIcon::PointingHand);
                        resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, true, if i == 3 { "Close visualizer" } else { *l }));
                        let on = i == style;
                        let fill = if on { with_alpha(accent, 0.7) } else if resp.hovered() { with_alpha(accent, 0.4) } else { Color32::from_black_alpha(140) };
                        ui.painter().rect_filled(r, 15, fill);
                        if i == 3 && vector {
                            paint_icon(ui.painter(), r.center(), 15.0, Icon::Close, Color32::WHITE, 0.0);
                        } else {
                            ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, *l, egui::FontId::proportional(if i == 3 { 18.0 } else { 13.0 }), Color32::WHITE);
                        }
                        if resp.clicked() {
                            pick = Some(i);
                        }
                    }
                });
            }).response.contains_pointer();
            self.shell.viz_hover = hover;
            match pick {
                Some(3) => close = true,
                Some(i) => {
                    self.appearance.visual.viz_style = i as u8;
                    self.shell.appearance_dirty = true;
                }
                None => {}
            }
        } else if playing {
            ctx.set_cursor_icon(egui::CursorIcon::None);
        }

        if close || (!typing && key) {
            if self.shell.full_screen {
                self.set_full_screen(ctx, false);
            }
            self.viz_set_open(false);
        } else if esc && !typing {
            // Out of full screen first, then out of the visualizer.
            if self.shell.full_screen {
                self.set_full_screen(ctx, false);
            } else {
                self.viz_set_open(false);
            }
        }
    }
}

/// Halo: the cover in the middle, a glow behind it breathing with the low
/// end, and the spectrum as bars all round, mirrored left and right (bass at
/// the bottom, treble at the top), with falling peak caps. Returns where the
/// cover goes.
fn halo(mesh: &mut Mesh, s: &State, r: Rect, accent: Color32, a: f32, energy: f32) -> Rect {
    let c = r.center() - Vec2::new(0.0, r.height() * 0.02);
    let rad = (r.width().min(r.height()) * 0.18).clamp(56.0, 230.0);
    let (lo, hi) = (vivid(accent), vivid(hue_turn(accent, 0.18)));
    radial_glow(mesh, c, rad * (1.7 + 0.5 * energy), add(lo, (0.30 + 0.35 * energy) * a));
    let r0 = rad + 12.0;
    let reach = rad * 0.95;
    let half = PI * r0 / BANDS as f32 * 0.32;
    for i in 0..BANDS {
        let u = (i as f32 + 0.5) / BANDS as f32;
        let (v, pk) = (s.bands[i], s.peaks[i]);
        let col = lerp_color(lo, hi, u);
        for side in [1.0f32, -1.0] {
            let d = Vec2::angled(FRAC_PI_2 - side * u * PI);
            let n = d.rot90();
            let (p0, p1) = (c + d * r0, c + d * (r0 + 2.0 + v * reach));
            let inner = with_alpha(col, (0.45 + 0.5 * v) * a);
            let outer = add(col, (0.35 + 0.65 * v) * a);
            quad(mesh, [p0 - n * half, p0 + n * half, p1 - n * half * 0.8, p1 + n * half * 0.8], [inner, inner, outer, outer]);
            if pk > 0.04 {
                let q = c + d * (r0 + 6.0 + pk * reach);
                let e = add(col, 0.9 * a);
                quad(mesh, [q - n * half, q + n * half, q + d * 2.5 - n * half, q + d * 2.5 + n * half], [e; 4]);
            }
        }
    }
    Rect::from_center_size(c, Vec2::splat(rad * 1.36 * (1.0 + 0.03 * energy)))
}

/// Waves: a band across the middle, mirrored top and bottom, in four layers
/// that flow sideways at their own speeds (bass in the centre, treble out at
/// the sides), with sparks drifting along its edges.
fn waves(mesh: &mut Mesh, s: &State, r: Rect, accent: Color32, a: f32) {
    let (cx, cy) = (r.center().x, r.center().y);
    let h = r.height() * 0.30;
    let cols = 144usize;
    for (k, (sc, hue, al)) in [(1.0, 0.0, 0.50), (0.78, 0.08, 0.42), (0.56, 0.17, 0.38), (0.34, 0.27, 0.50)].into_iter().enumerate() {
        let kf = k as f32;
        let col = vivid(hue_turn(accent, hue));
        let (edge, mid) = (with_alpha(col, al * 0.55 * a), add(lerp_color(col, Color32::WHITE, 0.25), al * a));
        let base = mesh.vertices.len() as u32;
        for j in 0..=cols {
            let x = r.left() + r.width() * j as f32 / cols as f32;
            let u = (x - cx).abs() / (r.width() * 0.5);
            let wob = 0.6 + 0.4 * (u * 9.0 - s.flow * (1.1 + 0.4 * kf) + kf * 1.7).sin();
            let taper = ((1.0 - u) / 0.08).clamp(0.0, 1.0);
            let y = (3.0 + s.at(u) * h * wob) * sc * taper;
            mesh.colored_vertex(Pos2::new(x, cy - y), edge);
            mesh.colored_vertex(Pos2::new(x, cy), mid);
            mesh.colored_vertex(Pos2::new(x, cy + y), edge);
        }
        for j in 0..cols as u32 {
            let (t, n) = (base + 3 * j, base + 3 * (j + 1));
            mesh.add_triangle(t, t + 1, n);
            mesh.add_triangle(t + 1, n + 1, n);
            mesh.add_triangle(t + 1, t + 2, n + 1);
            mesh.add_triangle(t + 2, n + 2, n + 1);
        }
    }
    let spark_col = lerp_color(vivid(accent), Color32::WHITE, 0.5);
    for j in 0..96u32 {
        let (h1, h2, h3) = (hash(3 * j), hash(3 * j + 1), hash(3 * j + 2));
        let x = r.left() + (h1 + s.flow * 0.04 * (0.25 + 0.75 * h2)).fract() * r.width();
        let u = (x - cx).abs() / (r.width() * 0.5);
        let side = if h3 < 0.5 { -1.0 } else { 1.0 };
        let off = s.at(u) * h * (0.6 + 0.9 * h2) + 10.0 + 40.0 * h3 + 6.0 * (s.flow * 1.3 + j as f32).sin();
        let fade = ((1.0 - u) / 0.1).clamp(0.0, 1.0);
        spark(mesh, Pos2::new(x, cy + side * off), 1.2 + 2.0 * h2, spark_col, (0.25 + 0.75 * s.at(u)) * fade * a);
    }
}

/// Aurora: four curtains of light, from the lows (lowest) to the highs,
/// each rising with its range and rippling slowly, with streaks up them,
/// under a sky of faint stars that twinkle with the treble.
fn aurora(mesh: &mut Mesh, s: &State, r: Rect, accent: Color32, a: f32) {
    let highs = s.range(0.55, 1.0);
    for j in 0..70u32 {
        let p = Pos2::new(r.left() + hash(7 * j) * r.width(), r.top() + hash(7 * j + 1) * r.height() * 0.6);
        let tw = 0.5 + 0.5 * (s.flow * (1.0 + hash(7 * j + 2) * 2.0) + j as f32).sin();
        spark(mesh, p, 1.0 + 1.2 * hash(7 * j + 3), Color32::WHITE, (0.15 + 0.5 * tw * (0.3 + highs)) * a);
    }
    let cols = 120usize;
    let ranges = [(0.0, 0.12, -0.06), (0.12, 0.3, 0.06), (0.3, 0.55, 0.18), (0.55, 1.0, 0.32)];
    for (k, (lo, hi, hue)) in ranges.into_iter().enumerate() {
        let kf = k as f32;
        let lvl = s.range(lo, hi);
        let col = vivid(hue_turn(accent, hue));
        let top_col = vivid(hue_turn(accent, hue + 0.08));
        let base_y = r.top() + r.height() * (0.72 - 0.08 * kf);
        let tall = r.height() * (0.14 + 0.34 * lvl);
        let bright = (0.30 + 0.70 * lvl) * a;
        let base = mesh.vertices.len() as u32;
        for j in 0..=cols {
            let u = j as f32 / cols as f32;
            let x = r.left() + r.width() * u;
            let wave = 0.6 * (u * 5.0 + s.flow * 0.6 * (1.0 + 0.3 * kf) + kf * 2.1).sin()
                + 0.4 * (u * 11.0 - s.flow * 0.9 + kf).sin();
            let y = base_y + wave * r.height() * 0.05 * (1.0 + lvl);
            let ray = 0.55 + 0.45 * (u * 47.0 + kf * 5.0 + s.flow * 0.25).sin();
            let fade = (u.min(1.0 - u) / 0.12).clamp(0.0, 1.0);
            mesh.colored_vertex(Pos2::new(x, y + 12.0), Color32::TRANSPARENT);
            mesh.colored_vertex(Pos2::new(x, y), add(col, bright * fade));
            mesh.colored_vertex(Pos2::new(x, y - tall * ray), add(top_col, 0.0));
        }
        for j in 0..cols as u32 {
            let (t, n) = (base + 3 * j, base + 3 * (j + 1));
            mesh.add_triangle(t, t + 1, n);
            mesh.add_triangle(t + 1, n + 1, n);
            mesh.add_triangle(t + 1, t + 2, n + 1);
            mesh.add_triangle(t + 2, n + 2, n + 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_follow_playing_and_hold_when_paused() {
        let mut s = State::default();
        let m = vec![0.9f32; 128];
        s.step(&m, 1.0 / 60.0, false, true, 0.5);
        assert!(s.bands.iter().all(|&b| b == 0.0), "paused: nothing follows");
        assert_eq!(s.flow, 0.0);
        for _ in 0..30 {
            s.step(&m, 1.0 / 60.0, true, true, 0.5);
        }
        assert!(s.bands.iter().all(|&b| (b - 0.81).abs() < 0.02), "playing: rises to the level, {:?}", &s.bands[..4]);
        assert!(s.flow > 0.0);
        let (held, flow) = (s.bands.clone(), s.flow);
        s.step(&vec![0.0; 128], 1.0 / 60.0, false, true, 0.5);
        assert_eq!((s.bands.clone(), s.flow), (held, flow), "paused: still");
        // Animations off: the levels still follow, nothing drifts.
        s.step(&vec![0.0; 128], 0.5, true, false, 0.5);
        assert_eq!(s.flow, flow);
        assert!(s.bands[0] < 0.2, "falls when the music does");
        // Fewer bars than bands, and none at all, are fine.
        s.step(&[0.5; 5], 1.0 / 60.0, true, true, 0.0);
        s.step(&[], 1.0 / 60.0, true, true, 0.0);
    }

    #[test]
    fn every_look_builds_a_sound_mesh() {
        let mut s = State::default();
        s.step(&(0..96).map(|i| i as f32 / 96.0).collect::<Vec<_>>(), 0.1, true, true, 0.4);
        let r = Rect::from_min_size(Pos2::ZERO, Vec2::new(1300.0, 860.0));
        let accent = Color32::from_rgb(200, 80, 60);
        for style in 0..3 {
            let mut mesh = Mesh::default();
            match style {
                0 => { halo(&mut mesh, &s, r, accent, 1.0, 0.4); }
                1 => waves(&mut mesh, &s, r, accent, 1.0),
                _ => aurora(&mut mesh, &s, r, accent, 1.0),
            }
            assert!(mesh.is_valid(), "{}", STYLES[style]);
            assert!(mesh.vertices.len() > 500 && mesh.vertices.len() < 6000, "{}: {}", STYLES[style], mesh.vertices.len());
            assert!(mesh.vertices.iter().all(|v| v.pos.x.is_finite() && v.pos.y.is_finite()));
        }
    }

    /// Screenshots of each look for the owner, with a made-up spectrum:
    /// `--exact --ignored shell::visualizer::tests::viz_shots`.
    #[test]
    #[ignore = "writes PNGs to the r7 notes"]
    fn viz_shots() {
        use egui_kittest::Harness;
        let dir = std::path::Path::new("C:/Users/PC/Programming/moosik-v160-home/notes-164-visual-r7/agents/viz-modes-shots");
        std::fs::create_dir_all(dir).unwrap();
        for style in 0..3u8 {
            let mut h = Harness::builder()
                .with_size(egui::vec2(1300.0, 860.0))
                .with_step_dt(1.0 / 60.0)
                .wgpu()
                .build_eframe(|cc| MoosikApp::new(cc));
            {
                let app = h.state_mut();
                let v = &mut app.appearance.visual;
                v.modern = true;
                v.mode = UiMode::Listen;
                v.toys = false;
                v.viz_style = style;
                app.shell.zoomies = None;
                app.shell.found_toast = None;
                app.spectrum_window.open = false;
                app.current_index = None;
                app.track_accent = Color32::from_rgb(230, 120, 70);
                app.play_state = PlayState::Playing;
                app.viz_set_open(true);
            }
            for step in 0..40 {
                let t = step as f32 * 0.21;
                h.state_mut().spectrum_window.analyzer.magnitudes = (0..96)
                    .map(|i| {
                        let u = i as f32 / 96.0;
                        (0.95 - 0.55 * u + 0.18 * (u * 23.0 + t).sin()).clamp(0.0, 1.0)
                    })
                    .collect();
                h.input_mut().time = Some(1.0 + step as f64 / 60.0);
                h.step();
            }
            let img = h.render().expect("render");
            img.save(dir.join(format!("{}.png", STYLES[style as usize].to_lowercase()))).unwrap();
            h.state_mut().play_state = PlayState::Stopped;
        }
    }

    /// Open while paused: drawn once, then no frames asked for (beyond the
    /// controls' hide); Esc leaves; a mode switch closes it.
    #[test]
    fn paused_visualizer_is_still_and_esc_leaves() {
        use egui_kittest::Harness;
        use std::time::Duration;
        let mut h = Harness::builder()
            .with_size(egui::vec2(1300.0, 860.0))
            .with_step_dt(1.0 / 60.0)
            .build_eframe(|cc| MoosikApp::new(cc));
        {
            let app = h.state_mut();
            let v = &mut app.appearance.visual;
            v.modern = true;
            v.mode = UiMode::Listen;
            v.toys = false;
            v.visualizer = true;
            app.shell.zoomies = None;
            app.shell.found_toast = None;
            app.spectrum_window.open = false;
            app.current_index = None;
            app.play_state = PlayState::Paused;
            app.viz_set_open(true);
        }
        for step in 0..90 {
            h.input_mut().time = Some(1.0 + step as f64 / 60.0);
            h.step();
        }
        assert!(h.state().shell.viz.open);
        let flow = h.state().shell.viz.flow;
        assert_eq!(flow, 0.0, "paused: the flow clock holds");
        let delay = h.output().viewport_output.get(&egui::ViewportId::ROOT).map_or(Duration::MAX, |v| v.repaint_delay);
        assert!(delay >= Duration::from_millis(100), "paused visualizer must not draw every frame, got {delay:?}");
        h.input_mut().events.push(egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        });
        h.step();
        assert!(!h.state().shell.viz.open, "Esc leaves");
        h.state_mut().viz_set_open(true);
        h.step();
        h.state_mut().appearance.visual.mode = UiMode::Library;
        h.step();
        assert!(!h.state().shell.viz.open, "another mode closes it");
    }
}
