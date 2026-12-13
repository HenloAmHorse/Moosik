//! Toasts: short notes that rise above the player bar and leave on their own.
//!
//! The queue, the timers and the layout are plain data driven by a clock the
//! caller passes in (seconds, as `egui::InputState::time`), so tests run
//! without a window. `Toasts::show` paints the cards and handles hover
//! (pauses), click (dismiss with a squish) and swipe right (dismiss). A card
//! may carry one action button (Undo); `show` reports its click.
//!
//! Motion follows the Modern shell: `anim_scale` is the duration scale, and 0
//! means animations are off (cards appear and vanish at their final place);
//! `intensity` is the effects knob (0 = no sparkles).

use std::time::Duration;

use egui::text::{LayoutJob, TextFormat, TextWrapping};
use egui::{Color32, FontId, Id, Order, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};

/// At most this many cards on screen; the oldest leaves when a fifth arrives.
// ponytail: extra toasts are not held back for later, an old status note is stale anyway.
pub const MAX_VISIBLE: usize = 4;
/// The same text pushed again within this long bumps a "×2" badge instead.
const DEDUPE_SECS: f64 = 1.0;

/// Card geometry. One line of text, so every card is the same height.
// ponytail: single-line cards, long text is cut with "…".
const ROW_H: f32 = 40.0;
const GAP: f32 = 8.0;
/// Space between the bottom card and the bottom of the anchor.
const MARGIN: f32 = 14.0;
const MAX_W: f32 = 440.0;
const RADIUS: u8 = 14;

/// Durations at an `anim_scale` of 1, in seconds.
const ENTER: f32 = 0.42;
const FADE: f32 = 0.22;
const SQUISH: f32 = 0.16;
const SWIPE: f32 = 0.18;
const SLIDE: f32 = 0.30;
const SPRING: f32 = 0.28;
const PULSE: f32 = 0.25;
const SPARKLE: f32 = 0.70;
/// How far a card rises as it comes in, in points.
const RISE: f32 = 12.0;
/// Springy toasts (`Toasts::springy`): a longer, bouncier way in from
/// further down, a sink on the way out, and a smooth lifetime line.
const SPRING_ENTER: f32 = 0.62;
const SPRING_RISE: f32 = 30.0;
const SPRING_SINK: f32 = 22.0;
/// How often the lifetime line moves on while nothing else does.
const LINE_TICK: f32 = 0.05;
/// A drag past this many points to the right dismisses on release.
const SWIPE_DISMISS: f32 = 80.0;
/// A card under the pointer holds the timers only this long after the
/// pointer last moved, so a mouse left resting where cards appear does not
/// keep them up for ever.
const HOVER_HOLD: f64 = 1.0;
/// Repaint interval while something moves (about 30 fps; toasts are small).
pub const MOTION_TICK: f32 = 0.033;

fn ease_out_quart(t: f32) -> f32 {
    1.0 - (1.0 - t).powi(4)
}

/// A little overshoot, the same curve as the shell's mode pill.
fn ease_out_back(t: f32) -> f32 {
    let c1 = 1.20;
    let c3 = c1 + 1.0;
    1.0 + c3 * (t - 1.0).powi(3) + c1 * (t - 1.0).powi(2)
}

/// A damped spring from 0 to 1: about 13 % past the end at a third of the
/// way, settled by the end.
fn spring(t: f32) -> f32 {
    if t >= 1.0 {
        return 1.0;
    }
    1.0 - (-6.0 * t).exp() * (3.0 * std::f32::consts::PI * t).cos()
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// 0..=1 progress of a span that started at `start` and lasts `secs`; 1 when `secs` is 0.
fn progress(now: f64, start: f64, secs: f32) -> f32 {
    if secs <= 0.0 {
        return 1.0;
    }
    (((now - start) as f32) / secs).clamp(0.0, 1.0)
}

fn running(now: f64, start: f64, secs: f32) -> bool {
    secs > 0.0 && now < start + secs as f64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToastKind {
    Info,
    Success,
    Warning,
    Error,
}

impl ToastKind {
    fn icon(self) -> &'static str {
        match self {
            ToastKind::Info => "ℹ",
            ToastKind::Success => "✔",
            ToastKind::Warning => "⚠",
            ToastKind::Error => "✖",
        }
    }

    /// Seconds on screen: problems stay longer so they can be read.
    fn ttl(self) -> f32 {
        match self {
            ToastKind::Info => 3.5,
            ToastKind::Success => 3.0,
            ToastKind::Warning => 5.0,
            ToastKind::Error => 7.0,
        }
    }
}

/// One note to show.
#[derive(Clone, Debug, PartialEq)]
pub struct Toast {
    pub text: String,
    /// A glyph or short string drawn in the round badge on the left.
    pub icon: String,
    pub kind: ToastKind,
    /// Seconds of visible (unhovered) time before it leaves.
    pub ttl: f32,
    /// The label of a button on the right of the card ("Undo"), if any.
    pub action: Option<String>,
}

impl Toast {
    /// A toast with the kind's own icon and time on screen.
    pub fn new(kind: ToastKind, text: impl Into<String>) -> Self {
        Toast { text: text.into(), icon: kind.icon().to_owned(), kind, ttl: kind.ttl(), action: None }
    }
    pub fn info(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Info, text)
    }
    pub fn success(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Success, text)
    }
    pub fn warning(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Warning, text)
    }
    pub fn error(text: impl Into<String>) -> Self {
        Self::new(ToastKind::Error, text)
    }
    /// Another icon (a `char` or a `&str`).
    pub fn with_icon(mut self, icon: impl Into<String>) -> Self {
        self.icon = icon.into();
        self
    }
    pub fn with_ttl(mut self, secs: f32) -> Self {
        self.ttl = secs.max(0.1);
        self
    }
    /// A button on the card; `Toasts::show` returns the card's id when it is clicked.
    pub fn with_action(mut self, label: impl Into<String>) -> Self {
        self.action = Some(label.into());
        self
    }
}

/// Colours for the cards. Text is always `ink` on `bg`; the kind colours only
/// tint the icon, the outline and the progress bar.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ToastStyle {
    pub bg: Color32,
    pub ink: Color32,
    pub accent: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub err: Color32,
    /// The font for a card's message at a size. The app passes its
    /// `name_font`, so a Chinese song name in "Deleted …" is drawn in Chinese
    /// forms; the default is plain proportional.
    pub font: fn(&str, f32) -> FontId,
    /// Draw the kind badge as crisp geometric strokes instead of Unicode glyphs.
    pub vector_icons: bool,
}

impl ToastStyle {
    /// The shell's glass and ink, made nearly opaque so the text keeps its
    /// contrast over any backdrop (cover art, the spectrum).
    pub fn from_theme(dark: bool, accent: Color32) -> Self {
        if dark {
            ToastStyle {
                bg: premul(14, 17, 22, 0.94),
                ink: Color32::from_rgb(0xee, 0xf0, 0xf4),
                accent,
                ok: Color32::from_rgb(0x7f, 0xd7, 0x9c),
                warn: Color32::from_rgb(0xf0, 0xb8, 0x5a),
                err: Color32::from_rgb(0xff, 0x7a, 0x7a),
                font: plain_font,
                vector_icons: false,
            }
        } else {
            ToastStyle {
                bg: premul(255, 255, 255, 0.96),
                ink: Color32::from_rgb(0x12, 0x14, 0x19),
                accent,
                ok: Color32::from_rgb(0x1d, 0x6b, 0x45),
                warn: Color32::from_rgb(0x8a, 0x5a, 0x00),
                err: Color32::from_rgb(0xb3, 0x26, 0x1e),
                font: plain_font,
                vector_icons: false,
            }
        }
    }

    fn kind(&self, kind: ToastKind) -> Color32 {
        match kind {
            ToastKind::Info => self.accent,
            ToastKind::Success => self.ok,
            ToastKind::Warning => self.warn,
            ToastKind::Error => self.err,
        }
    }

    /// The worst contrast of `ink` on `bg`, with `bg` laid over pure black
    /// and over pure white. Should be at least 4.5.
    pub fn min_text_contrast(&self) -> f32 {
        let on_black = over(self.bg, Color32::BLACK);
        let on_white = over(self.bg, Color32::WHITE);
        contrast(self.ink, on_black).min(contrast(self.ink, on_white))
    }
}

fn plain_font(_: &str, size: f32) -> FontId {
    FontId::proportional(size)
}

/// Premultiplied in gamma space, as the shell does it.
fn premul(r: u8, g: u8, b: u8, a: f32) -> Color32 {
    let a = a.clamp(0.0, 1.0);
    let m = |c: u8| (c as f32 * a).round() as u8;
    Color32::from_rgba_premultiplied(m(r), m(g), m(b), (a * 255.0).round() as u8)
}

/// A premultiplied `top` laid over an opaque `under`.
fn over(top: Color32, under: Color32) -> Color32 {
    let k = 1.0 - top.a() as f32 / 255.0;
    let c = |t: u8, u: u8| (t as f32 + u as f32 * k).round().min(255.0) as u8;
    Color32::from_rgb(c(top.r(), under.r()), c(top.g(), under.g()), c(top.b(), under.b()))
}

/// WCAG contrast ratio of two opaque colours.
fn contrast(a: Color32, b: Color32) -> f32 {
    fn lum(c: Color32) -> f32 {
        let ch = |v: u8| {
            let s = v as f32 / 255.0;
            if s <= 0.04045 { s / 12.92 } else { ((s + 0.055) / 1.055).powf(2.4) }
        };
        0.2126 * ch(c.r()) + 0.7152 * ch(c.g()) + 0.0722 * ch(c.b())
    }
    let (x, y) = (lum(a), lum(b));
    (x.max(y) + 0.05) / (x.min(y) + 0.05)
}

/// How a card goes away.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leave {
    /// Its time ran out (or a newer card pushed it out): fade and sink.
    Fade,
    /// Clicked: a quick squish.
    Squish,
    /// Swiped right: flies off to the right.
    Swipe,
}

/// A slot position (0 = bottom row) easing between two rows.
#[derive(Clone, Copy, Debug)]
struct Slide {
    from: f32,
    to: f32,
    start: f64,
    secs: f32,
}

impl Slide {
    fn still(at: f32, now: f64) -> Self {
        Slide { from: at, to: at, start: now, secs: 0.0 }
    }
    fn at(&self, now: f64) -> f32 {
        lerp(self.from, self.to, ease_out_quart(progress(now, self.start, self.secs)))
    }
}

#[derive(Clone, Debug)]
struct Live {
    id: u64,
    toast: Toast,
    /// How many times this text was pushed in quick succession.
    count: u32,
    born: f64,
    last_push: f64,
    /// Seconds counted towards the ttl (not counted while paused).
    shown: f32,
    hovered: bool,
    dragging: bool,
    slot: Slide,
    /// Horizontal offset from a drag, in points.
    drag_x: f32,
    /// Springing back from a short drag: (from x, start).
    spring: Option<(f32, f64)>,
    pulse_at: Option<f64>,
    /// (how, start, seconds, x when it started).
    leave: Option<(Leave, f64, f32, f32)>,
    /// Durations fixed when the card was made, so a settings change mid-flight
    /// does not jump.
    enter_secs: f32,
    sparkle_secs: f32,
}

/// Where a card is at a moment: what `Toasts::layout` returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placed {
    pub id: u64,
    /// Centre of the card.
    pub center: Pos2,
    /// Size factor per axis (the squish is wider than tall).
    pub scale: Vec2,
    pub alpha: f32,
    /// Remaining ttl, 1 = full, 0 = about to leave.
    pub remaining: f32,
    pub leaving: bool,
}

/// The toast queue. Keep one in the app and call `show` once per frame.
#[derive(Debug)]
pub struct Toasts {
    /// Oldest first, so the newest paints on top.
    live: Vec<Live>,
    next_id: u64,
    last_tick: Option<f64>,
    /// When the pointer last moved (see `HOVER_HOLD`).
    moved_at: f64,
    scale: f32,
    intensity: f32,
    /// Spring in and out, with a smooth lifetime line (Settings → Visuals).
    pub springy: bool,
}

impl Default for Toasts {
    fn default() -> Self {
        Self::new()
    }
}

impl Toasts {
    pub fn new() -> Self {
        Toasts { live: Vec::new(), next_id: 1, last_tick: None, moved_at: f64::NEG_INFINITY, scale: 1.0, intensity: 1.0, springy: false }
    }

    /// Duration scale (0 = animations off) and effects intensity (0 = no
    /// sparkles). `show` sets these every frame; pushes use the latest.
    pub fn set_motion(&mut self, anim_scale: f32, intensity: f32) {
        self.scale = if anim_scale > 0.0 { anim_scale.clamp(0.1, 4.0) } else { 0.0 };
        self.intensity = intensity.clamp(0.0, 2.0);
        // A card pushed before the first `show` (at start-up) took the
        // default motion: with animations off it must not still grow in or
        // sparkle.
        if self.scale == 0.0 {
            for l in &mut self.live {
                l.enter_secs = 0.0;
                l.sparkle_secs = 0.0;
            }
        }
    }

    fn secs(&self, base: f32) -> f32 {
        base * self.scale
    }

    /// Cards on screen that are not on their way out.
    pub fn visible(&self) -> usize {
        self.live.iter().filter(|l| l.leave.is_none()).count()
    }

    pub fn is_empty(&self) -> bool {
        self.live.is_empty()
    }

    /// Whether card `id` is still up and not on its way out.
    pub fn alive(&self, id: u64) -> bool {
        self.live.iter().any(|l| l.id == id && l.leave.is_none())
    }

    /// The repeat count of a card (1 = shown once), if it is still up.
    pub fn count(&self, id: u64) -> Option<u32> {
        self.live.iter().find(|l| l.id == id).map(|l| l.count)
    }

    /// Show a toast at time `now`. The same text again within a second bumps
    /// the existing card's counter and restarts its timer. Returns the card's id.
    pub fn push(&mut self, toast: Toast, now: f64) -> u64 {
        let pulse = self.scale > 0.0;
        if let Some(l) = self
            .live
            .iter_mut()
            .find(|l| l.leave.is_none() && l.toast.text == toast.text && now - l.last_push <= DEDUPE_SECS)
        {
            l.count += 1;
            l.last_push = now;
            l.shown = 0.0;
            l.toast.ttl = l.toast.ttl.max(toast.ttl);
            l.pulse_at = pulse.then_some(now);
            return l.id;
        }
        let id = self.next_id;
        self.next_id += 1;
        let slot = self.visible() as f32;
        self.live.push(Live {
            id,
            toast,
            count: 1,
            born: now,
            last_push: now,
            shown: 0.0,
            hovered: false,
            dragging: false,
            slot: Slide::still(slot, now),
            drag_x: 0.0,
            spring: None,
            pulse_at: None,
            leave: None,
            enter_secs: self.secs(if self.springy { SPRING_ENTER } else { ENTER }),
            sparkle_secs: if self.intensity > 0.0 { self.secs(SPARKLE) } else { 0.0 },
        });
        while self.visible() > MAX_VISIBLE {
            let oldest = self.live.iter().find(|l| l.leave.is_none()).map(|l| l.id);
            if let Some(oldest) = oldest {
                self.dismiss(oldest, Leave::Fade, now);
            }
        }
        self.relayout(now);
        self.prune(now);
        id
    }

    /// Send a card away. Does nothing if it is already leaving or gone.
    pub fn dismiss(&mut self, id: u64, how: Leave, now: f64) {
        let secs = self.secs(match how {
            Leave::Fade => FADE,
            Leave::Squish => SQUISH,
            Leave::Swipe => SWIPE,
        });
        if let Some(l) = self.live.iter_mut().find(|l| l.id == id && l.leave.is_none()) {
            let x = l.drag_x;
            l.leave = Some((how, now, secs, x));
            l.dragging = false;
            l.spring = None;
        }
        self.relayout(now);
    }

    /// Send every card away.
    pub fn clear(&mut self, now: f64) {
        let ids: Vec<u64> = self.live.iter().map(|l| l.id).collect();
        for id in ids {
            self.dismiss(id, Leave::Fade, now);
        }
        self.prune(now);
    }

    /// Tell the queue the pointer is over (or dragging) a card. While any card
    /// is held this way, no timer runs.
    pub fn set_hovered(&mut self, id: u64, hovered: bool) {
        if let Some(l) = self.live.iter_mut().find(|l| l.id == id) {
            l.hovered = hovered;
        }
    }

    /// The pointer moved at `now`.
    pub fn pointer_moved(&mut self, now: f64) {
        self.moved_at = now;
    }

    /// Whether the timers are held at `now`: a card being dragged, or one
    /// under a pointer that moved within the last `HOVER_HOLD`.
    fn held(&self, now: f64) -> bool {
        let fresh = now - self.moved_at < HOVER_HOLD;
        self.live.iter().any(|l| l.leave.is_none() && (l.dragging || (l.hovered && fresh)))
    }

    /// Keep the cards as they are while they are not shown (the mini player):
    /// no time passes for them, so they come back with their time left.
    pub fn hold(&mut self, now: f64) {
        self.last_tick = Some(now);
    }

    /// Advance timers to `now`: expire cards, drop finished ones, slide the rest.
    pub fn tick(&mut self, now: f64) {
        let dt = self.last_tick.map_or(0.0, |t| (now - t).max(0.0) as f32);
        self.last_tick = Some(now);
        let paused = self.held(now);
        let mut expired = Vec::new();
        for l in &mut self.live {
            if let Some((_, start)) = l.spring
                && !running(now, start, self.scale * SPRING)
            {
                l.spring = None;
                l.drag_x = 0.0;
            }
            if l.leave.is_none() && !paused {
                l.shown += dt;
                if l.shown >= l.toast.ttl {
                    expired.push(l.id);
                }
            }
        }
        for id in expired {
            self.dismiss(id, Leave::Fade, now);
        }
        self.prune(now);
    }

    /// Drop cards whose leaving is over.
    fn prune(&mut self, now: f64) {
        self.live.retain(|l| match l.leave {
            Some((_, start, secs, _)) => running(now, start, secs),
            None => true,
        });
    }

    /// Give each staying card its row: oldest at the bottom, newest on top.
    /// Leaving cards keep their row while they fade.
    fn relayout(&mut self, now: f64) {
        let secs = self.secs(SLIDE);
        let mut row = 0.0;
        for l in self.live.iter_mut().filter(|l| l.leave.is_none()) {
            if (l.slot.to - row).abs() > f32::EPSILON {
                l.slot = Slide { from: l.slot.at(now), to: row, start: now, secs };
            }
            row += 1.0;
        }
    }

    /// Where every card is at `now`, oldest first (paint in this order).
    /// `anchor` is the safe area; cards stack up from its bottom edge, centred.
    pub fn layout(&self, anchor: Rect, now: f64) -> Vec<Placed> {
        self.live
            .iter()
            .map(|l| {
                let t = progress(now, l.born, l.enter_secs);
                let e = if self.springy { spring(t) } else { ease_out_back(t) };
                // Exactly 1 once settled (0.9 + 0.1 is not, in f32).
                let mut s = 1.0 - 0.1 * (1.0 - e);
                let mut scale = Vec2::splat(1.0);
                let mut rise = if self.springy { SPRING_RISE } else { RISE } * (1.0 - e);
                let mut alpha = (t * 2.5).min(1.0);
                let mut x = l.drag_x;
                if let Some((from, start)) = l.spring {
                    let k = progress(now, start, self.scale * SPRING);
                    x = from * (1.0 - ease_out_back(k));
                }
                if let Some(at) = l.pulse_at {
                    let k = progress(now, at, self.secs(PULSE));
                    if k < 1.0 {
                        s *= 1.0 + 0.06 * (k * std::f32::consts::PI).sin();
                    }
                }
                if let Some((how, start, secs, from_x)) = l.leave {
                    let k = progress(now, start, secs);
                    alpha *= 1.0 - k;
                    match how {
                        Leave::Fade if self.springy => {
                            // Gathers speed as it sinks away.
                            rise += SPRING_SINK * k * k;
                            s *= 1.0 - 0.08 * k;
                        }
                        Leave::Fade => {
                            rise += 6.0 * k;
                            s *= 1.0 - 0.04 * k;
                        }
                        Leave::Squish => scale = Vec2::new(1.0 + 0.06 * k, 1.0 - 0.3 * k),
                        Leave::Swipe => x = from_x + 0.8 * MAX_W * ease_out_quart(k),
                    }
                }
                let row = l.slot.at(now);
                let center = Pos2::new(
                    anchor.center().x + x,
                    anchor.bottom() - MARGIN - ROW_H / 2.0 - row * (ROW_H + GAP) + rise,
                );
                Placed {
                    id: l.id,
                    center,
                    scale: scale * s,
                    alpha: alpha.clamp(0.0, 1.0),
                    remaining: (1.0 - l.shown / l.toast.ttl).clamp(0.0, 1.0),
                    leaving: l.leave.is_some(),
                }
            })
            .collect()
    }

    /// Whether anything is in motion at `now`.
    pub fn moving(&self, now: f64) -> bool {
        self.live.iter().any(|l| {
            running(now, l.born, l.enter_secs)
                || running(now, l.slot.start, l.slot.secs)
                || l.leave.is_some()
                || l.dragging
                || l.spring.is_some()
                || l.pulse_at.is_some_and(|at| running(now, at, self.secs(PULSE)))
                || (l.toast.kind == ToastKind::Success && running(now, l.born, l.sparkle_secs))
        })
    }

    /// When the next frame is needed, in seconds from `now`: a short tick while
    /// something moves, the next expiry when all is still, nothing when there
    /// are no cards or the timers are paused (the pointer moving repaints).
    // ponytail: the progress bar only steps when something else repaints; a smooth bar would cost every frame.
    pub fn next_repaint(&self, now: f64) -> Option<f32> {
        if self.live.is_empty() {
            return None;
        }
        if self.moving(now) {
            return Some(MOTION_TICK);
        }
        if self.live.iter().any(|l| l.dragging) {
            return None;
        }
        if self.held(now) {
            // Wake when the hold of a resting pointer runs out.
            return Some((HOVER_HOLD - (now - self.moved_at)).max(0.0) as f32);
        }
        // The lifetime line glides (only while its time runs, with motion on).
        if self.springy && self.scale > 0.0 && self.live.iter().any(|l| l.leave.is_none()) {
            return Some(LINE_TICK);
        }
        self.live
            .iter()
            .filter(|l| l.leave.is_none())
            .map(|l| (l.toast.ttl - l.shown).max(0.0))
            .min_by(f32::total_cmp)
    }

    /// Paint the cards and handle the pointer. Call once per frame, after the
    /// panels, with the area cards may use (above the player bar). Returns
    /// the id of a card whose action button was clicked this frame.
    pub fn show(&mut self, ctx: &egui::Context, anchor: Rect, style: &ToastStyle, anim_scale: f32, intensity: f32) -> Option<u64> {
        self.set_motion(anim_scale, intensity);
        let (now, moved) = ctx.input(|i| (i.time, i.pointer.delta() != Vec2::ZERO));
        if moved {
            self.pointer_moved(now);
        }
        self.tick(now);
        if self.live.is_empty() {
            return None;
        }
        let mut acted = None;
        for l in &mut self.live {
            l.hovered = false;
        }
        // Never wider than the space given (a small window), less the margins.
        let max_w = MAX_W.min(anchor.width() - 2.0 * MARGIN).max(120.0);
        let placed = self.layout(anchor, now);
        // Pre-layout galleys so 2-line Warning/Error cards compute exact height
        // and stack upward cleanly without overlapping neighbors above them.
        struct Prepared {
            idx: usize,
            action: Option<std::sync::Arc<egui::Galley>>,
            auto_copy: bool,
            action_w: f32,
            galley: std::sync::Arc<egui::Galley>,
            badge: Option<std::sync::Arc<egui::Galley>>,
            w: f32,
            h: f32,
        }
        let mut prepped: Vec<Option<Prepared>> = Vec::with_capacity(placed.len());
        let mut extra_by_slot: Vec<(f32, f32)> = Vec::with_capacity(placed.len());
        for p in &placed {
            let Some(idx) = self.live.iter().position(|l| l.id == p.id) else {
                prepped.push(None);
                continue;
            };
            let card = &self.live[idx];
            let max_rows = if matches!(card.toast.kind, ToastKind::Warning | ToastKind::Error) { 2 } else { 1 };
            let custom_action = card.toast.action.as_ref().map(|a| {
                let j = text_job(a, Color32::PLACEHOLDER, (style.font)(a, 12.5), 100.0);
                ctx.fonts(|f| f.layout_job(j))
            });
            let mut action = custom_action;
            let mut auto_copy = false;
            let mut action_w = action.as_ref().map_or(0.0, |a| a.size().x + 20.0 + 10.0);
            let badge = (card.count > 1).then(|| {
                let j = text_job(&format!("×{}", card.count), Color32::PLACEHOLDER, FontId::proportional(11.0), 60.0);
                ctx.fonts(|f| f.layout_job(j))
            });
            let badge_w = badge.as_ref().map_or(0.0, |b| b.size().x + 14.0);
            let mut galley = {
                let text_max = (max_w - 62.0 - badge_w - action_w).max(60.0);
                let job = text_job_rows(&card.toast.text, Color32::PLACEHOLDER, (style.font)(&card.toast.text, 13.0), text_max, max_rows);
                ctx.fonts(|f| f.layout_job(job))
            };
            // Long errors without a custom action get a Copy button so full details are one click away.
            if card.toast.kind == ToastKind::Error && action.is_none() && (galley.elided || galley.rows.len() >= 2) {
                let copy_g = ctx.fonts(|f| f.layout_job(text_job("Copy", Color32::PLACEHOLDER, (style.font)("Copy", 12.0), 80.0)));
                action_w = copy_g.size().x + 20.0 + 10.0;
                action = Some(copy_g);
                auto_copy = true;
                let text_max = (max_w - 62.0 - badge_w - action_w).max(60.0);
                let job = text_job_rows(&card.toast.text, Color32::PLACEHOLDER, (style.font)(&card.toast.text, 13.0), text_max, max_rows);
                galley = ctx.fonts(|f| f.layout_job(job));
            }
            let w = (14.0 + 22.0 + 10.0 + galley.size().x + badge_w + action_w + 16.0).min(max_w);
            let h = ROW_H.max((galley.size().y + 18.0).ceil());
            if !p.leaving && h > ROW_H {
                extra_by_slot.push((p.center.y, h - ROW_H));
            }
            prepped.push(Some(Prepared { idx, action, auto_copy, action_w, galley, badge, w, h }));
        }
        let mut dismissals = Vec::new();
        for (p, prep) in placed.into_iter().zip(prepped) {
            let Some(prep) = prep else { continue };
            let Prepared { idx, action, auto_copy, action_w, galley, badge, w, h } = prep;
            // Shift upward by own half-growth plus full growth of any non-leaving cards below this one.
            let below_extra: f32 = extra_by_slot.iter()
                .filter(|&&(y, _)| y > p.center.y + 0.5)
                .map(|&(_, ex)| ex)
                .sum();
            let center = Pos2::new(p.center.x, p.center.y - (h - ROW_H) * 0.5 - below_extra);
            let card = &self.live[idx];
            let accent = style.kind(card.toast.kind);
            // Laid out colourless, so a fade leaves the galley cache alone: the
            // colour (with the fade) comes at paint time as the fallback.
            let ink = style.ink.gamma_multiply(p.alpha);
            // Where the button sits, relative to the card's right edge and centre.
            let action_rect = |r: Rect| {
                action.as_ref().map(|a| {
                    let size = a.size() + Vec2::new(20.0, 8.0);
                    Rect::from_min_size(Pos2::new(r.right() - 12.0 - size.x, r.center().y - size.y / 2.0), size)
                })
            };
            let rect = Rect::from_center_size(center, Vec2::new(w, h) * p.scale);
            // No focusable flag: toasts never take keyboard focus or join the Tab order.
            let sense = if p.leaving { Sense::hover() } else { Sense::CLICK | Sense::DRAG };
            let resp = egui::Area::new(Id::new(("moosik_toast", p.id)))
                .order(Order::Foreground)
                .fixed_pos(rect.min)
                .constrain(false)
                .movable(false)
                .sense(Sense::hover())
                .show(ctx, |ui| {
                    let (r, resp) = ui.allocate_exact_size(rect.size(), sense);
                    let painter = ui.painter();
                    let a = p.alpha;
                    let shadow = egui::epaint::Shadow {
                        offset: [0, 6],
                        blur: 18,
                        spread: 0,
                        color: Color32::from_black_alpha((70.0 * a) as u8),
                    };
                    painter.add(shadow.as_shape(r, RADIUS));
                    painter.rect(r, RADIUS, style.bg.gamma_multiply(a), Stroke::new(1.0, accent.gamma_multiply(0.45 * a)), StrokeKind::Inside);
                    let icon_c = Pos2::new(r.left() + 14.0 + 11.0, r.center().y);
                    painter.circle_filled(icon_c, 11.0, accent.gamma_multiply(0.18 * a));
                    if style.vector_icons && card.toast.icon == card.toast.kind.icon() {
                        paint_toast_icon(painter, icon_c, card.toast.kind, accent.gamma_multiply(a));
                    } else {
                        painter.text(icon_c, egui::Align2::CENTER_CENTER, &card.toast.icon, FontId::proportional(12.0), accent.gamma_multiply(a));
                    }
                    let text_x = r.left() + 14.0 + 22.0 + 10.0;
                    painter.galley(Pos2::new(text_x, r.center().y - galley.size().y / 2.0), galley.clone(), ink);
                    if let (Some(label), Some(ar)) = (&action, action_rect(r)) {
                        let hot = !p.leaving && resp.hover_pos().is_some_and(|h| ar.contains(h));
                        if hot {
                            ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        let fill = accent.gamma_multiply(if hot { 0.34 } else { 0.20 } * a);
                        painter.rect(ar, 6, fill, Stroke::new(1.0, accent.gamma_multiply(0.7 * a)), StrokeKind::Inside);
                        painter.galley(ar.min + Vec2::new(10.0, 4.0), label.clone(), ink);
                    }
                    if let Some(b) = &badge {
                        let br = Rect::from_min_size(
                            Pos2::new(r.right() - 16.0 - action_w - b.size().x - 10.0, r.center().y - b.size().y / 2.0 - 2.0),
                            b.size() + Vec2::new(10.0, 4.0),
                        );
                        painter.rect(br, 6, accent.gamma_multiply(0.20 * a), Stroke::new(1.0, accent.gamma_multiply(0.6 * a)), StrokeKind::Inside);
                        painter.galley(br.min + Vec2::new(5.0, 2.0), b.clone(), ink);
                    }
                    let bar_l = r.left() + RADIUS as f32;
                    let bar_w = (r.width() - 2.0 * RADIUS as f32).max(0.0) * p.remaining;
                    if self.springy {
                        // A hairline along the bottom edge: a faint track and the
                        // time left lit over it, with a bright head.
                        let full = (r.width() - 2.0 * RADIUS as f32).max(0.0);
                        let y = r.bottom() - 3.0;
                        painter.hline(bar_l..=bar_l + full, y, Stroke::new(1.5, accent.gamma_multiply(0.14 * a)));
                        if bar_w > 0.5 {
                            painter.hline(bar_l..=bar_l + bar_w, y, Stroke::new(1.5, accent.gamma_multiply(0.75 * a)));
                            painter.circle_filled(Pos2::new(bar_l + bar_w, y), 1.8, accent.gamma_multiply(a));
                        }
                    } else if bar_w > 0.5 {
                        let bar = Rect::from_min_size(Pos2::new(bar_l, r.bottom() - 5.0), Vec2::new(bar_w, 2.0));
                        painter.rect_filled(bar, 1, accent.gamma_multiply(0.55 * a));
                    }
                    if card.toast.kind == ToastKind::Success && card.sparkle_secs > 0.0 {
                        let t = progress(now, card.born, card.sparkle_secs);
                        if t < 1.0 {
                            let n = (6.0 * self.intensity).round() as usize;
                            for (off, radius, da) in sparkle_dots(card.id, t, n) {
                                painter.circle_filled(icon_c + off, radius, style.ok.gamma_multiply(da * a));
                            }
                        }
                    }
                    (resp, action_rect(r))
                })
                .inner;
            let (resp, action_at) = resp;
            if p.leaving {
                continue;
            }
            // A cut warning or error keeps its whole reason one hover away.
            let resp = if galley.elided && matches!(card.toast.kind, ToastKind::Warning | ToastKind::Error) {
                resp.on_hover_text(&card.toast.text)
            } else {
                resp
            };
            let l = &mut self.live[idx];
            l.hovered = resp.hovered() || resp.dragged();
            if resp.drag_started() {
                l.dragging = true;
                l.spring = None;
            }
            if resp.dragged() {
                let dx = resp.drag_delta().x;
                // Rightwards is free; leftwards resists, so the card only budges.
                l.drag_x = if l.drag_x + dx < 0.0 { (l.drag_x + dx * 0.3).max(-24.0) } else { l.drag_x + dx };
            }
            if resp.drag_stopped() {
                l.dragging = false;
                let fling = ctx.input(|i| i.pointer.velocity().x) > 800.0;
                if l.drag_x > SWIPE_DISMISS || (fling && l.drag_x > 0.0) {
                    dismissals.push((l.id, Leave::Swipe));
                } else if self.scale > 0.0 {
                    l.spring = Some((l.drag_x, now));
                } else {
                    l.drag_x = 0.0;
                }
            } else if resp.clicked() {
                if action_at.zip(resp.interact_pointer_pos()).is_some_and(|(ar, pos)| ar.contains(pos)) {
                    if auto_copy {
                        ctx.copy_text(l.toast.text.clone());
                    } else {
                        acted = Some(l.id);
                    }
                }
                dismissals.push((l.id, Leave::Squish));
            }
        }
        for (id, how) in dismissals {
            self.dismiss(id, how, now);
        }
        self.prune(now);
        if let Some(s) = self.next_repaint(now) {
            ctx.request_repaint_after(Duration::from_secs_f32(s));
        }
        acted
    }
}

/// One line of text, cut with "…" past `max_w`.
fn text_job(text: &str, color: Color32, font: FontId, max_w: f32) -> LayoutJob {
    text_job_rows(text, color, font, max_w, 1)
}

/// Up to `max_rows` lines of text, cut with "…" past `max_w`.
fn text_job_rows(text: &str, color: Color32, font: FontId, max_w: f32, max_rows: usize) -> LayoutJob {
    let mut job = LayoutJob::single_section(text.to_owned(), TextFormat::simple(font, color));
    job.wrap = TextWrapping { max_width: max_w, max_rows, break_anywhere: true, overflow_character: Some('…') };
    job
}

/// Crisp geometric stroke icon inside the toast's 22 px left badge.
fn paint_toast_icon(p: &egui::Painter, c: Pos2, kind: ToastKind, col: Color32) {
    let st = Stroke::new(1.75, col);
    match kind {
        ToastKind::Info => {
            p.circle_filled(c + Vec2::new(0.0, -3.5), 1.15, col);
            p.line_segment([c + Vec2::new(0.0, -0.5), c + Vec2::new(0.0, 4.2)], st);
        }
        ToastKind::Success => {
            p.add(egui::Shape::line(
                vec![c + Vec2::new(-4.0, 0.4), c + Vec2::new(-1.1, 3.3), c + Vec2::new(4.3, -3.1)],
                st,
            ));
        }
        ToastKind::Warning => {
            p.line_segment([c + Vec2::new(0.0, -4.0), c + Vec2::new(0.0, 1.0)], st);
            p.circle_filled(c + Vec2::new(0.0, 3.8), 1.15, col);
        }
        ToastKind::Error => {
            p.line_segment([c + Vec2::new(-3.4, -3.4), c + Vec2::new(3.4, 3.4)], st);
            p.line_segment([c + Vec2::new(3.4, -3.4), c + Vec2::new(-3.4, 3.4)], st);
        }
    }
}

/// Sparkle dots around the icon at progress `t` (0..1): offset, radius, alpha.
/// Placed by a hash of the card id, so a card's sparkle is stable between frames.
// ponytail: a dozen dots at most, no physics; the shell's confetti is the big show.
fn sparkle_dots(id: u64, t: f32, n: usize) -> Vec<(Vec2, f32, f32)> {
    let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1u64 << 24) as f32
    };
    let out = ease_out_quart(t);
    (0..n.min(12))
        .map(|i| {
            let ang = (i as f32 + rnd() * 0.6) / n.max(1) as f32 * std::f32::consts::TAU;
            let dist = (12.0 + 14.0 * rnd()) * out;
            let off = Vec2::angled(ang) * dist;
            (off, 0.6 + 1.4 * (1.0 - t), (1.0 - t).powi(2))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anchor() -> Rect {
        Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 700.0))
    }

    fn ys(q: &Toasts, now: f64) -> Vec<f32> {
        q.layout(anchor(), now).iter().filter(|p| !p.leaving).map(|p| p.center.y).collect()
    }

    #[test]
    fn dedupe_bumps_the_counter() {
        let mut q = Toasts::new();
        let a = q.push(Toast::info("Saved"), 0.0);
        let b = q.push(Toast::info("Saved"), 0.5);
        assert_eq!(a, b);
        assert_eq!(q.count(a), Some(2));
        assert_eq!(q.visible(), 1);
        // Past the window, the same text makes a new card.
        let c = q.push(Toast::info("Saved"), 1.6);
        assert_ne!(a, c);
        assert_eq!(q.visible(), 2);
        // Different text never merges.
        q.push(Toast::info("Other"), 1.7);
        assert_eq!(q.visible(), 3);
    }

    #[test]
    fn dedupe_restarts_the_timer() {
        let mut q = Toasts::new();
        let id = q.push(Toast::info("x").with_ttl(2.0), 0.0);
        q.tick(0.0);
        q.tick(0.9);
        q.push(Toast::info("x"), 0.9);
        q.tick(2.5);
        assert_eq!(q.visible(), 1, "bump at 0.9 s should carry it past 2 s");
        assert_eq!(q.count(id), Some(2));
    }

    #[test]
    fn at_most_four_visible() {
        let mut q = Toasts::new();
        for i in 0..7 {
            q.push(Toast::info(format!("n{i}")), i as f64 * 0.1);
            assert!(q.visible() <= MAX_VISIBLE);
        }
        assert_eq!(q.visible(), MAX_VISIBLE);
        // The ones left are the newest.
        let texts: Vec<_> = q.live.iter().filter(|l| l.leave.is_none()).map(|l| l.toast.text.clone()).collect();
        assert_eq!(texts, ["n3", "n4", "n5", "n6"]);
    }

    #[test]
    fn expiry_waits_while_hovered() {
        let mut q = Toasts::new();
        q.set_motion(0.0, 1.0);
        let id = q.push(Toast::info("hello").with_ttl(2.0), 0.0);
        q.tick(0.0);
        q.tick(1.0);
        q.set_hovered(id, true);
        q.pointer_moved(4.5);
        q.tick(5.0);
        assert_eq!(q.visible(), 1, "hovered card must not expire");
        q.set_hovered(id, false);
        q.tick(5.5);
        assert_eq!(q.visible(), 1, "1.5 s shown of 2");
        q.tick(6.1);
        assert!(q.is_empty(), "animations off: gone at once");
    }

    #[test]
    fn rows_rise_with_age() {
        let mut q = Toasts::new();
        for i in 0..4 {
            q.push(Toast::info(format!("n{i}")), i as f64);
        }
        // Newer cards sit higher (smaller y), at every moment of a slide.
        q.dismiss(q.live[0].id, Leave::Fade, 4.0);
        for k in 0..20 {
            let now = 4.0 + k as f64 * 0.03;
            let y = ys(&q, now);
            assert!(y.windows(2).all(|w| w[1] < w[0]), "not monotonic at {now}: {y:?}");
        }
        // Settled: one row apart.
        let y = ys(&q, 10.0);
        for w in y.windows(2) {
            assert!((w[0] - w[1] - (ROW_H + GAP)).abs() < 1e-3);
        }
        assert!((y[0] - (700.0 - MARGIN - ROW_H / 2.0)).abs() < 1e-3);
    }

    #[test]
    fn animations_off_is_final_at_once() {
        let mut q = Toasts::new();
        q.set_motion(0.0, 1.0);
        q.push(Toast::success("a"), 0.0);
        q.push(Toast::info("b"), 0.0);
        let p = q.layout(anchor(), 0.0);
        for c in &p {
            assert_eq!(c.alpha, 1.0);
            assert_eq!(c.scale, Vec2::splat(1.0));
            assert_eq!(c.center.x, 500.0);
        }
        assert_eq!(p[0].center.y, 700.0 - MARGIN - ROW_H / 2.0);
        assert!(!q.moving(0.0));
        q.dismiss(p[0].id, Leave::Squish, 0.0);
        q.tick(0.0);
        assert_eq!(q.live.len(), 1, "a dismissed card leaves at once");
        assert_eq!(ys(&q, 0.0), [700.0 - MARGIN - ROW_H / 2.0], "and the rest drop into place at once");
    }

    /// A card pushed before the first `show` (default motion) is final at
    /// once when that show turns out to have animations off.
    #[test]
    fn a_card_pushed_before_animations_off_is_final_at_once() {
        let mut q = Toasts::new();
        q.push(Toast::success("early"), 0.0);
        q.set_motion(0.0, 1.0);
        let p = q.layout(anchor(), 0.0)[0];
        assert_eq!(p.alpha, 1.0);
        assert_eq!(p.scale, Vec2::splat(1.0));
        assert!(!q.moving(0.0));
    }

    #[test]
    fn enter_overshoots_then_settles() {
        let mut q = Toasts::new();
        q.set_motion(1.0, 0.0);
        q.push(Toast::info("a"), 0.0);
        let start = q.layout(anchor(), 0.0)[0];
        assert!(start.scale.x < 0.95 && start.alpha == 0.0);
        let peak = (1..40).map(|k| q.layout(anchor(), k as f64 * 0.01)[0].scale.x).fold(0.0, f32::max);
        assert!(peak > 1.0, "should overshoot");
        let end = q.layout(anchor(), 1.0)[0];
        assert_eq!(end.scale, Vec2::splat(1.0));
        assert_eq!(end.alpha, 1.0);
    }

    /// A pointer resting where a card appears does not hold it for ever.
    #[test]
    fn a_resting_pointer_does_not_hold_cards() {
        let mut q = Toasts::new();
        q.set_motion(0.0, 1.0);
        let id = q.push(Toast::info("hello").with_ttl(2.0), 0.0);
        q.tick(0.0);
        q.set_hovered(id, true);
        // Never moved: the timer runs as if nothing were over it.
        q.tick(2.1);
        assert!(q.is_empty(), "an idle pointer must not freeze the card");
        // Moved just now: held, then let go a second after it stopped.
        let id = q.push(Toast::info("again").with_ttl(2.0), 3.0);
        q.tick(3.0);
        q.set_hovered(id, true);
        q.pointer_moved(3.0);
        q.tick(3.9);
        assert_eq!(q.visible(), 1);
        q.tick(4.5);
        q.tick(6.6);
        assert!(q.is_empty(), "the hold ends a second after the pointer stops");
    }

    #[test]
    fn repaint_schedule() {
        let mut q = Toasts::new();
        assert_eq!(q.next_repaint(0.0), None);
        q.set_motion(1.0, 1.0);
        q.push(Toast::info("a").with_ttl(3.0), 0.0);
        q.tick(0.0);
        assert!(q.next_repaint(0.1).unwrap() <= MOTION_TICK, "entering");
        q.tick(1.0);
        let s = q.next_repaint(1.0).unwrap();
        assert!((s - 2.0).abs() < 1e-4, "still: wait for expiry, got {s}");
        q.set_hovered(q.live[0].id, true);
        q.pointer_moved(1.0);
        assert_eq!(q.next_repaint(1.0), Some(1.0), "paused: wake when the resting hold ends");
        q.set_hovered(q.live[0].id, false);
        q.tick(3.0);
        assert!(q.next_repaint(3.0).unwrap() <= MOTION_TICK, "leaving");
        q.tick(4.0);
        assert_eq!(q.next_repaint(4.0), None);
    }

    #[test]
    fn success_sparkles_only_with_intensity() {
        let mut q = Toasts::new();
        q.set_motion(1.0, 0.0);
        q.push(Toast::success("done"), 0.0);
        assert!(!q.moving(0.6));
        let mut q = Toasts::new();
        q.set_motion(1.0, 1.0);
        q.push(Toast::success("done"), 0.0);
        assert!(q.moving(0.6));
        let dots = sparkle_dots(7, 0.5, 6);
        assert_eq!(dots, sparkle_dots(7, 0.5, 6), "stable between frames");
        assert_eq!(dots.len(), 6);
    }

    #[test]
    fn text_contrast_both_themes() {
        let accent = Color32::from_rgb(0xff, 0x40, 0x80);
        for dark in [false, true] {
            let c = ToastStyle::from_theme(dark, accent).min_text_contrast();
            assert!(c >= 4.5, "dark={dark}: {c}");
        }
    }

    #[test]
    fn offscreen_smoke() {
        // Runs frames headless (no window, no GPU) through the egui path.
        let mut q = Toasts::new();
        q.push(Toast::success("Saved").with_icon('★'), 0.0);
        q.push(Toast::error("Could not open the file"), 0.0);
        let mut h = egui_kittest::Harness::new_state(
            |ctx, q: &mut Toasts| {
                q.show(ctx, ctx.screen_rect(), &ToastStyle::from_theme(true, Color32::LIGHT_BLUE), 1.0, 1.0);
            },
            q,
        );
        for _ in 0..4 {
            h.step();
        }
        assert_eq!(h.state().visible(), 2);
    }

    /// Springy: comes up from further down past its place and back, sinks
    /// faster and further on its way out, and keeps its line moving while
    /// its time runs (not while held, not with animations off).
    #[test]
    fn springy_cards_bounce_in_sink_out_and_tick_their_line() {
        let mut q = Toasts::new();
        q.springy = true;
        q.set_motion(1.0, 0.0);
        q.push(Toast::info("a"), 0.0);
        let rest = q.layout(anchor(), 5.0)[0].center.y;
        let start = q.layout(anchor(), 0.0)[0].center.y;
        assert!(start - rest > 25.0, "starts well below its place: {}", start - rest);
        let highest = (1..60).map(|k| q.layout(anchor(), k as f64 * 0.01)[0].center.y).fold(f32::MAX, f32::min);
        assert!(highest < rest - 2.0, "springs past its place");
        let settled = q.layout(anchor(), SPRING_ENTER as f64 + 0.01)[0];
        assert_eq!(settled.center.y, rest);
        assert_eq!(settled.scale, Vec2::splat(1.0));
        q.tick(1.0);
        assert_eq!(q.next_repaint(1.0), Some(LINE_TICK), "the line keeps moving");
        // Leaving: sinks further than a plain fade does.
        let id = q.live[0].id;
        q.dismiss(id, Leave::Fade, 1.0);
        let late = q.layout(anchor(), 1.0 + FADE as f64 * 0.95)[0].center.y;
        assert!(late - rest > 15.0, "sinks away: {}", late - rest);
        // Animations off: no line ticking, the old expiry wake-up.
        let mut q = Toasts::new();
        q.springy = true;
        q.set_motion(0.0, 0.0);
        q.push(Toast::info("b"), 0.0);
        q.tick(0.5);
        let next = q.next_repaint(0.5).unwrap();
        assert!(next > 1.0, "wakes only for the expiry: {next}");
    }

    #[test]
    fn spring_curve_overshoots_and_lands() {
        assert_eq!(spring(0.0), 0.0);
        assert!(spring(1.0 / 3.0) > 1.1);
        assert_eq!(spring(1.0), 1.0);
        assert!((spring(0.99) - 1.0).abs() < 0.01, "no jump at the end");
    }

    #[test]
    fn two_line_error_and_vector_icons_smoke() {
        let mut q = Toasts::new();
        q.push(
            Toast::error("Exclusive WASAPI device rejected 192 kHz / 24-bit PCM because another application currently holds the stream open"),
            0.0,
        );
        q.push(Toast::info("Saved"), 0.0);
        let mut style = ToastStyle::from_theme(true, Color32::LIGHT_BLUE);
        style.vector_icons = true;
        let mut h = egui_kittest::Harness::new_state(
            move |ctx, q: &mut Toasts| {
                q.show(ctx, ctx.screen_rect(), &style, 0.0, 1.0);
            },
            q,
        );
        h.run_steps(2);
        assert_eq!(h.state().visible(), 2);
    }
}
