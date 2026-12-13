//! Frosted panels (1.6.4 visual round 7): the switch that stands in for a
//! checkbox in the settings drawer and the menus, and the tinted, softly
//! shadowed look of egui's windows, menus, popups and tooltips.
//!
//! Both follow Settings → Visuals → "Frosted panels and switches"; the app
//! hands the choice over once per frame (`set_look`). Off, or in a frame
//! where nobody said, everything is drawn as before: `toggle` is a plain
//! checkbox and the style is `apply_theme`'s.

use egui::epaint::Shadow;
use egui::{Color32, CornerRadius, Id, Response, Sense, Stroke, TextStyle, Ui, Vec2, WidgetInfo, WidgetText, WidgetType};

/// Windows and menus round this much when frosted. `apply_theme` uses 9, so
/// the radius also tells whether the frosted style is in.
const WINDOW_R: u8 = 14;
const MENU_R: u8 = 10;

/// What this frame asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PanelLook {
    /// Switches instead of checkboxes.
    pub switches: bool,
    /// How long a switch's knob takes to cross, in seconds (0 = at once).
    pub secs: f32,
    /// The lit track's colour.
    pub accent: Color32,
}

fn look_id() -> Id {
    Id::new("moosik_panel_look")
}

/// Tell the widgets drawn this frame how to look.
pub(crate) fn set_look(ctx: &egui::Context, look: PanelLook) {
    let pass = ctx.cumulative_pass_nr();
    ctx.data_mut(|d| d.insert_temp(look_id(), (pass, look)));
}

/// This frame's look; `None` when it was not set this frame (the classic
/// window, a test harness that skips the shell).
pub(crate) fn look(ctx: &egui::Context) -> Option<PanelLook> {
    let pass = ctx.cumulative_pass_nr();
    ctx.data(|d| d.get_temp::<(u64, PanelLook)>(look_id()))
        .and_then(|(p, l)| (p == pass && l.switches).then_some(l))
}

/// A checkbox, drawn as a switch when the frame asks for it. Same label,
/// same accessibility (a checkbox, toggled or not), same `changed()`.
pub(crate) fn toggle(ui: &mut Ui, on: &mut bool, text: impl Into<WidgetText>) -> Response {
    match look(ui.ctx()) {
        Some(l) => ui.add(Switch { on, text: text.into(), look: l }),
        None => ui.checkbox(on, text),
    }
}

/// A pill track with a round knob that slides across and lights the track.
pub(crate) struct Switch<'a> {
    pub on: &'a mut bool,
    pub text: WidgetText,
    pub look: PanelLook,
}

/// Track size, in points.
const TRACK: Vec2 = Vec2::new(30.0, 17.0);

impl egui::Widget for Switch<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        let Switch { on, text, look } = self;
        let gap = ui.spacing().icon_spacing + 2.0;
        let galley = (!text.is_empty()).then(|| {
            text.into_galley(ui, None, (ui.available_width() - TRACK.x - gap).max(0.0), TextStyle::Button)
        });
        let mut size = Vec2::new(TRACK.x + galley.as_ref().map_or(0.0, |g| gap + g.size().x),
            galley.as_ref().map_or(0.0, |g| g.size().y));
        size = size.max(Vec2::new(TRACK.x, ui.spacing().interact_size.y));
        let (rect, mut resp) = ui.allocate_exact_size(size, Sense::click());
        if resp.clicked() {
            *on = !*on;
            resp.mark_changed();
        }
        resp.widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, ui.is_enabled(), *on,
            galley.as_ref().map_or("", |g| g.text())));
        if !ui.is_rect_visible(rect) {
            return resp;
        }
        let t = ui.ctx().animate_bool_with_time_and_easing(resp.id, *on, look.secs, ease_out_back);
        let vis = ui.style().interact(&resp);
        let dark = ui.visuals().dark_mode;
        let ink = ui.visuals().text_color();
        let track = egui::Rect::from_min_size(egui::pos2(rect.left(), rect.center().y - TRACK.y / 2.0), TRACK);
        let hot = if resp.hovered() { 1.0 } else { 0.0 };
        let off_fill = ink.gamma_multiply(if dark { 0.16 + 0.08 * hot } else { 0.24 + 0.10 * hot });
        let on_fill = look.accent.gamma_multiply(0.85 + 0.15 * hot);
        let p = ui.painter();
        p.rect(track, CornerRadius::same(9), lerp_color(off_fill, on_fill, t.clamp(0.0, 1.0)),
            Stroke::new(1.0, ink.gamma_multiply(if dark { 0.12 } else { 0.18 })), egui::StrokeKind::Inside);
        let r = TRACK.y / 2.0 - 2.5;
        let x = egui::lerp(track.left() + 2.5 + r..=track.right() - 2.5 - r, t);
        let c = egui::pos2(x, track.center().y);
        p.circle_filled(c + Vec2::new(0.0, 1.0), r + 0.5, Color32::from_black_alpha(50));
        let knob = if dark { Color32::from_gray(245) } else { Color32::WHITE };
        // Pressed: the knob widens a little, like a thumb on it.
        let press = if resp.is_pointer_button_down_on() { 2.0 } else { 0.0 };
        p.rect_filled(egui::Rect::from_center_size(c, Vec2::new(2.0 * r + press, 2.0 * r)), CornerRadius::same(9), knob);
        if let Some(g) = galley {
            let pos = egui::pos2(track.right() + gap, rect.center().y - g.size().y / 2.0);
            p.galley(pos, g, vis.text_color());
        }
        resp
    }
}

/// A little overshoot as the knob lands (the shell's mode pill curve).
fn ease_out_back(t: f32) -> f32 {
    let (c1, c3) = (1.2, 2.2);
    1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let (a, b) = (a.to_array(), b.to_array());
    let m = |i: usize| (a[i] as f32 + (b[i] as f32 - a[i] as f32) * t).round() as u8;
    Color32::from_rgba_premultiplied(m(0), m(1), m(2), m(3))
}

/// Frosted windows, menus, popups and tooltips: a tinted see-through fill
/// over the backdrop, a light hairline edge, soft deep shadows and rounder
/// corners. Puts the frosted style in when `on` and it is not; returns true
/// when it is in and `on` is false, so the caller puts `apply_theme` back.
pub(crate) fn sync_style(ctx: &egui::Context, on: bool) -> bool {
    let frosted = ctx.style().visuals.window_corner_radius == CornerRadius::same(WINDOW_R);
    if on && !frosted {
        ctx.all_styles_mut(|s| frost(&mut s.visuals));
    }
    !on && frosted
}

/// The frosted surfaces, from the theme's own (`apply_theme`'s) visuals.
fn frost(v: &mut egui::Visuals) {
    let dark = v.dark_mode;
    let [r, g, b, _] = v.window_fill.to_array();
    let a = if dark { 0.86 } else { 0.84 };
    let m = |c: u8| (c as f32 * a).round() as u8;
    v.window_fill = Color32::from_rgba_premultiplied(m(r), m(g), m(b), (a * 255.0) as u8);
    v.window_stroke = Stroke::new(1.0, if dark { Color32::from_white_alpha(26) } else { Color32::from_black_alpha(20) });
    v.window_corner_radius = CornerRadius::same(WINDOW_R);
    v.menu_corner_radius = CornerRadius::same(MENU_R);
    v.window_shadow = Shadow { offset: [0, 14], blur: 40, spread: 0, color: Color32::from_black_alpha(if dark { 120 } else { 48 }) };
    v.popup_shadow = Shadow { offset: [0, 6], blur: 22, spread: 0, color: Color32::from_black_alpha(if dark { 96 } else { 38 }) };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look_on() -> PanelLook {
        PanelLook { switches: true, secs: 0.0, accent: Color32::from_rgb(0x94, 0xb1, 0xff) }
    }

    /// Draws one `toggle` labelled "Thing" in a frame and returns its response.
    fn frame(ctx: &egui::Context, look: Option<PanelLook>, on: &mut bool, click: bool) -> (Response, egui::FullOutput) {
        let mut input = egui::RawInput::default();
        if click {
            let at = egui::pos2(14.0, 14.0);
            input.events = vec![
                egui::Event::PointerMoved(at),
                egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: true, modifiers: Default::default() },
                egui::Event::PointerButton { pos: at, button: egui::PointerButton::Primary, pressed: false, modifiers: Default::default() },
            ];
        }
        let mut out = None;
        let full = ctx.run(input, |ctx| {
            if let Some(l) = look {
                set_look(ctx, l);
            }
            egui::CentralPanel::default().show(ctx, |ui| out = Some(toggle(ui, on, "Thing")));
        });
        (out.unwrap(), full)
    }

    #[test]
    fn switch_toggles_and_reads_as_a_checkbox() {
        let ctx = egui::Context::default();
        let mut on = false;
        frame(&ctx, Some(look_on()), &mut on, false);
        let (r, _) = frame(&ctx, Some(look_on()), &mut on, true);
        assert!(on, "a click turns it on");
        assert!(r.changed());
        // Wider than a checkbox: the track is 30 points, a checkbox's box is less.
        assert!(r.rect.width() > TRACK.x);
    }

    #[test]
    fn the_look_lasts_one_frame() {
        let ctx = egui::Context::default();
        let mut on = false;
        let _ = ctx.run(Default::default(), |ctx| {
            set_look(ctx, look_on());
            assert!(look(ctx).is_some());
        });
        let _ = ctx.run(Default::default(), |ctx| assert!(look(ctx).is_none(), "a stale look must not carry over"));
        // Not asked for: a plain checkbox, still toggled by a click.
        let (_, _) = frame(&ctx, None, &mut on, false);
        let (r, _) = frame(&ctx, None, &mut on, true);
        assert!(on && r.changed());
        let off = PanelLook { switches: false, ..look_on() };
        let _ = ctx.run(Default::default(), |ctx| {
            set_look(ctx, off);
            assert!(look(ctx).is_none(), "switches off = checkboxes");
        });
    }

    #[test]
    fn frosted_style_goes_in_and_comes_back_out() {
        let ctx = egui::Context::default();
        let before = ctx.style().visuals.clone();
        assert!(!sync_style(&ctx, true));
        let v = ctx.style().visuals.clone();
        assert_eq!(v.window_corner_radius, CornerRadius::same(WINDOW_R));
        assert!(v.window_fill.a() < 255, "see-through");
        assert!(v.window_shadow.blur > before.window_shadow.blur);
        // Once in, asking again changes nothing.
        assert!(!sync_style(&ctx, true));
        assert_eq!(ctx.style().visuals.window_fill, v.window_fill);
        // Off: the caller is told to put the theme back.
        assert!(sync_style(&ctx, false));
    }

    /// The real app offscreen (wgpu, test profile): the drawer's Look tab,
    /// then a toast mid-spring and settled, with frosted panels on and off.
    ///   MOOSIK_SHOTS=<folder> cargo test --release panels_screens -- --exact --ignored
    #[test]
    #[ignore]
    fn panels_screens() {
        use egui_kittest::kittest::Queryable;
        let dir = std::path::PathBuf::from(std::env::var("MOOSIK_SHOTS").expect("set MOOSIK_SHOTS"));
        std::fs::create_dir_all(&dir).unwrap();
        let mut h = egui_kittest::Harness::builder().with_size(egui::vec2(1300.0, 860.0)).wgpu()
            .build_eframe(|cc| crate::MoosikApp::new(cc));
        h.state_mut().appearance.visual.settings_w = 0.0;
        h.state_mut().appearance.visual.settings_tab = 1;
        h.run_steps(10);
        if let Some(n) = h.query_by_label("All controls") {
            n.click();
        }
        let settle = |h: &mut egui_kittest::Harness<'_, crate::MoosikApp>, n: usize| {
            for _ in 0..n {
                h.step();
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
        };
        for (on, name) in [(false, "off"), (true, "on")] {
            h.state_mut().appearance.visual.frosted_panels = on;
            h.state_mut().appearance.visual.toast_spring = on;
            settle(&mut h, 30);
            let img = h.render().expect("render");
            img.save(dir.join(format!("panels-{name}-drawer.png"))).unwrap();
            let now = h.ctx.input(|i| i.time);
            h.state_mut().toasts.push(crate::toast::Toast::success("Saved the playlist"), now);
            h.step();
            std::thread::sleep(std::time::Duration::from_millis(150));
            h.step();
            h.render().expect("render").save(dir.join(format!("panels-{name}-toast-mid.png"))).unwrap();
            settle(&mut h, 30);
            h.render().expect("render").save(dir.join(format!("panels-{name}-toast.png"))).unwrap();
            let now = h.ctx.input(|i| i.time);
            h.state_mut().toasts.clear(now);
            settle(&mut h, 20);
        }
        let v = &mut h.state_mut().appearance.visual;
        v.settings_tab = 0;
        crate::save_appearance(&crate::moosik_dir(), &h.state().appearance);
    }
}
