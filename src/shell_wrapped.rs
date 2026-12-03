//! Library → Your year (1.6.3): what the listen log adds up to.

use super::*;
use crate::wrapped::{self, Summary};

#[derive(Default)]
pub(super) struct State {
    /// The year chosen (`Some(None)` = all time); unset = this year.
    year: Option<Option<u16>>,
    /// The summary shown, for which year, and the years there are.
    cache: Option<(Option<u16>, Summary, Vec<u16>)>,
    /// When the page was opened (the gift unwraps), and whether it has popped.
    opened: Option<Instant>,
    popped: bool,
}

const UNWRAP: f32 = 1.4;

impl MoosikApp {
    /// Leaving the page: read the log afresh, and unwrap again, next time.
    pub(super) fn wrapped_leave(&mut self) {
        self.shell.wrapped = State { year: self.shell.wrapped.year, ..Default::default() };
    }

    pub(super) fn wrapped_ui(&mut self, ui: &mut egui::Ui, tok: &Tokens, accent: Color32) {
        let this_year = wrapped::local_now().0;
        let year = self.shell.wrapped.year.unwrap_or(Some(this_year));
        if self.shell.wrapped.cache.as_ref().is_none_or(|c| c.0 != year) {
            let all = wrapped::read(&moosik_dir());
            let mut years: Vec<u16> = all.iter().map(|l| l.at.0).collect();
            years.push(this_year);
            years.sort_unstable_by(|a, b| b.cmp(a));
            years.dedup();
            self.shell.wrapped.opened.get_or_insert_with(Instant::now);
            self.shell.wrapped.cache = Some((year, wrapped::summarize(&all, year), years));
        }
        let Some((key, s, years)) = self.shell.wrapped.cache.take() else { return };
        // The gift: the page shows once its lid is off.
        let k = self.shell.wrapped.opened.map_or(1.0, |t| t.elapsed().as_secs_f32() / UNWRAP);
        let gift = k < 1.0 && self.toy("gift");
        if gift {
            self.shell.animating = true;
            paint_gift(ui.painter(), ui.max_rect().center(), k, accent, tok.ink);
            ui.multiply_opacity(((k - 0.7) / 0.3).clamp(0.0, 1.0));
        } else if !self.shell.wrapped.popped && self.toy("gift") && k < 2.0 {
            self.shell.wrapped.popped = true;
            self.found("gift");
            self.burst(ui.max_rect().center(), accent, 30, 1.0, None);
        }
        ui.horizontal_wrapped(|ui| {
            for y in &years {
                if ui.selectable_label(year == Some(*y), y.to_string()).clicked() {
                    self.shell.wrapped.year = Some(Some(*y));
                }
            }
            if ui.selectable_label(year.is_none(), "All time").clicked() {
                self.shell.wrapped.year = Some(None);
            }
        });
        ui.add_space(6.0);
        egui::ScrollArea::vertical().id_salt("wrapped").auto_shrink([false, false]).show(ui, |ui| {
            let title = year.map_or("All your listening".to_string(), |y| format!("Your {y} in music"));
            ui.label(RichText::new(title).size(22.0).strong().color(tok.ink));
            ui.add_space(8.0);
            if s.listens == 0 {
                ui.label(RichText::new("Nothing yet. A song counts once half of it (or four minutes) has played; the log stays on this computer.")
                    .size(12.5).color(tok.dim));
                return;
            }
            let tiles = [
                (s.listens.to_string(), "songs played"),
                (format!("{:.1}", s.hours), "hours of music"),
                (s.days.to_string(), "days with music"),
                (s.streak.to_string(), "days in a row, at most"),
                (s.artist_count.to_string(), "artists"),
            ];
            // Frames do not wrap on their own: as many to a row as fit.
            let per_row = ((ui.available_width() + 10.0) / 152.0).floor().max(1.0) as usize;
            for row in tiles.chunks(per_row) {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing = Vec2::splat(10.0);
                    for (n, what) in row {
                        stat_tile(ui, tok, accent, n, what);
                    }
                });
                ui.add_space(10.0);
            }
            ui.add_space(4.0);
            ranked(ui, tok, accent, "TOP ARTISTS", s.artists.iter().map(|(a, n)| (a.clone(), String::new(), *n)).collect());
            ranked(ui, tok, accent, "TOP SONGS", s.songs.clone());
            ranked(ui, tok, accent, "TOP ALBUMS", s.albums.clone());
            let owl = self.toy("owl");
            if hours_chart(ui, tok, accent, &s.by_hour, owl) {
                self.found("owl");
                #[cfg(test)]
                if crate::v163r2_piece3_legacy() {
                    self.shell.animating = true;
                }
            }
        });
        self.shell.wrapped.cache = Some((key, s, years));
    }
}

fn stat_tile(ui: &mut egui::Ui, tok: &Tokens, accent: Color32, n: &str, what: &str) {
    egui::Frame::NONE.fill(tok.scrim).stroke(Stroke::new(1.0, tok.line)).corner_radius(14)
        .inner_margin(Margin::symmetric(16, 12)).show(ui, |ui| {
            ui.vertical(|ui| {
                ui.set_width(110.0);
                ui.label(RichText::new(n).size(28.0).strong().color(accent));
                ui.label(RichText::new(what).size(11.0).color(tok.dim));
            });
        });
}

/// A heading and up to five rows, each with a bar for its share of the first.
fn ranked(ui: &mut egui::Ui, tok: &Tokens, accent: Color32, heading: &str, rows: Vec<(String, String, usize)>) {
    if rows.is_empty() {
        return;
    }
    ui.label(RichText::new(heading).size(11.0).strong().color(tok.dim).extra_letter_spacing(0.8));
    ui.add_space(4.0);
    let most = rows[0].2.max(1) as f32;
    for (i, (name, by, n)) in rows.iter().enumerate() {
        let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(560.0), 28.0), Sense::hover());
        let p = ui.painter_at(r);
        let bar = Rect::from_min_size(r.min + Vec2::new(28.0, 3.0), Vec2::new((r.width() - 28.0) * *n as f32 / most, 22.0));
        p.rect_filled(bar, 6, with_alpha(accent, if i == 0 { 0.35 } else { 0.18 }));
        p.text(Pos2::new(r.left() + 6.0, r.center().y), egui::Align2::LEFT_CENTER, (i + 1).to_string(),
            egui::FontId::proportional(13.0), tok.dim);
        let label = if by.is_empty() { name.clone() } else { format!("{name} · {by}") };
        let mut job = egui::text::LayoutJob::simple_singleline(label.clone(), crate::name_font(&label, 13.0), tok.ink);
        job.wrap = egui::text::TextWrapping::truncate_at_width((r.width() - 90.0).max(0.0));
        p.galley(Pos2::new(bar.left() + 8.0, r.center().y - 8.0), ui.fonts(|f| f.layout_job(job)), tok.ink);
        p.text(Pos2::new(r.right() - 6.0, r.center().y), egui::Align2::RIGHT_CENTER, n.to_string(),
            egui::FontId::proportional(12.0), tok.dim);
    }
    ui.add_space(14.0);
}

/// When the music plays, hour by hour, and what that makes you. True when a
/// night owl's owl was drawn.
fn hours_chart(ui: &mut egui::Ui, tok: &Tokens, accent: Color32, by_hour: &[usize; 24], owl: bool) -> bool {
    let peak = (0..24).max_by_key(|&h| (by_hour[h], std::cmp::Reverse(h))).unwrap_or(0);
    let who = match peak {
        22 | 23 | 0..=3 => "a night owl",
        4..=9 => "an early bird",
        10..=17 => "a daytime listener",
        _ => "an evening listener",
    };
    ui.label(RichText::new("WHEN YOU LISTEN").size(11.0).strong().color(tok.dim).extra_letter_spacing(0.8));
    let line = ui.label(RichText::new(format!("Most around {peak}:00, which makes you {who}.")).size(12.5).color(tok.ink));
    let owl = owl && who == "a night owl";
    if owl {
        // A little owl, blinking now and then.
        let c = line.rect.right_center() + Vec2::new(16.0, -2.0);
        let p = ui.painter();
        let brown = Color32::from_rgb(150, 110, 80);
        p.circle_filled(c + Vec2::new(0.0, 3.0), 9.0, brown);
        p.add(egui::Shape::convex_polygon(vec![c + Vec2::new(-8.0, -3.0), c + Vec2::new(-6.0, -11.0), c + Vec2::new(-3.0, -5.0)], brown, Stroke::NONE));
        p.add(egui::Shape::convex_polygon(vec![c + Vec2::new(3.0, -5.0), c + Vec2::new(6.0, -11.0), c + Vec2::new(8.0, -3.0)], brown, Stroke::NONE));
        let phase = ui.input(|i| i.time).rem_euclid(3.0);
        let blink = phase < 0.15;
        #[cfg(test)]
        let schedule_timer = !crate::v163r2_piece3_legacy();
        #[cfg(not(test))]
        let schedule_timer = true;
        if schedule_timer {
            // Compensate for egui's `delay.saturating_sub(predicted_dt)` so the
            // timer lands just past the blink edge in a single wakeup.
            let next_edge = (if blink { 0.15 - phase } else { 3.0 - phase })
                + ui.input(|i| i.predicted_dt).clamp(0.0, 0.05) as f64
                + 0.002;
            ui.ctx().request_repaint_after(std::time::Duration::from_secs_f64(next_edge));
        }
        for dx in [-3.6f32, 3.6] {
            let e = c + Vec2::new(dx, 0.0);
            if blink {
                p.line_segment([e - Vec2::new(2.6, 0.0), e + Vec2::new(2.6, 0.0)], Stroke::new(1.4, Color32::from_gray(30)));
            } else {
                p.circle_filled(e, 3.0, Color32::WHITE);
                p.circle_filled(e, 1.5, Color32::from_gray(30));
            }
        }
        p.add(egui::Shape::convex_polygon(vec![c + Vec2::new(-1.4, 3.0), c + Vec2::new(1.4, 3.0), c + Vec2::new(0.0, 5.5)], Color32::from_rgb(240, 180, 60), Stroke::NONE));
    }
    ui.add_space(6.0);
    let (r, _) = ui.allocate_exact_size(Vec2::new(ui.available_width().min(560.0), 90.0), Sense::hover());
    let p = ui.painter_at(r);
    let most = by_hour.iter().copied().max().unwrap_or(1).max(1) as f32;
    let w = r.width() / 24.0;
    for (h, &n) in by_hour.iter().enumerate() {
        let x = r.left() + h as f32 * w;
        let height = (r.height() - 18.0) * n as f32 / most;
        let bar = Rect::from_min_max(Pos2::new(x + 2.0, r.bottom() - 18.0 - height.max(1.0)), Pos2::new(x + w - 2.0, r.bottom() - 18.0));
        p.rect_filled(bar, 3, if h == peak { accent } else { with_alpha(accent, 0.35) });
        if h % 6 == 0 {
            p.text(Pos2::new(x + 2.0, r.bottom()), egui::Align2::LEFT_BOTTOM, format!("{h}:00"), egui::FontId::proportional(10.0), tok.faint);
        }
    }
    ui.add_space(14.0);
    owl
}

/// A present at `c`: it wobbles, the lid lifts off and spins away (`k` 0–1).
fn paint_gift(p: &egui::Painter, c: Pos2, k: f32, accent: Color32, ink: Color32) {
    let fade = 1.0 - ((k - 0.75) / 0.25).clamp(0.0, 1.0);
    let (accent, ink) = (with_alpha(accent, fade), with_alpha(ink, fade));
    let wob = if k < 0.45 { (k * 40.0).sin() * 0.08 * (1.0 - k / 0.45) } else { 0.0 };
    let body = Rect::from_center_size(c + Vec2::new(0.0, 20.0), Vec2::new(110.0, 80.0));
    let tilt = |q: Pos2| c + (q - c).rot(wob);
    let quad = |r: Rect| vec![tilt(r.left_top()), tilt(r.right_top()), tilt(r.right_bottom()), tilt(r.left_bottom())];
    p.add(egui::Shape::convex_polygon(quad(body), accent, Stroke::new(2.0, ink)));
    p.add(egui::Shape::convex_polygon(quad(Rect::from_center_size(body.center(), Vec2::new(14.0, body.height()))), ink, Stroke::NONE));
    // The lid: on, then up and away, turning.
    let lift = ((k - 0.45) / 0.4).clamp(0.0, 1.0);
    let lid_c = Pos2::new(body.center().x + 60.0 * lift, body.top() - 8.0 - 140.0 * lift);
    let lid = Rect::from_center_size(lid_c, Vec2::new(124.0, 22.0));
    let turn = wob + lift * 1.6;
    let lid_pts: Vec<Pos2> = [lid.left_top(), lid.right_top(), lid.right_bottom(), lid.left_bottom()].iter()
        .map(|q| lid_c + (*q - lid_c).rot(turn)).collect();
    p.add(egui::Shape::convex_polygon(lid_pts, accent, Stroke::new(2.0, ink)));
    // The bow on the lid.
    let bow = lid_c + Vec2::new(0.0, -12.0).rot(turn);
    for side in [-1.0f32, 1.0] {
        p.circle_stroke(bow + Vec2::new(side * 10.0, 0.0).rot(turn), 8.0, Stroke::new(3.0, ink));
    }
}

trait Rot {
    fn rot(self, a: f32) -> Vec2;
}

impl Rot for Vec2 {
    fn rot(self, a: f32) -> Vec2 {
        let (s, c) = a.sin_cos();
        Vec2::new(self.x * c - self.y * s, self.x * s + self.y * c)
    }
}
