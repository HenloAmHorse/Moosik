//! Every keyboard shortcut, in one table.
//!
//! The handler (`MoosikApp::shortcut_keys` in the shell) asks [`pressed`]
//! which actions fired and runs them with one exhaustive `match`; the
//! shortcuts sheet draws [`SHORTCUTS`]. Both read the same rows, so the list
//! cannot say a key does something the app does not do.
//!
//! Keys that only mean something in one place (V over a music video, Esc to
//! close or clear, the lyrics editor's stamping) stay with their widgets.

use egui::{InputState, Key, Modifiers};

/// What a shortcut does. The handler matches every variant.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Action {
    PlayPause,
    Previous,
    Next,
    Back5,
    Ahead5,
    Back30,
    Ahead30,
    VolumeUp,
    VolumeDown,
    Mute,
    Find,
    Shuffle,
    Loop,
    Undo,
    Listen,
    Library,
    Analyze,
    Mini,
    FullScreen,
    Settings,
    Help,
}

/// The heading a shortcut is listed under.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Area {
    Playback,
    Queue,
    Window,
}

impl Area {
    pub(crate) const ALL: [Area; 3] = [Area::Playback, Area::Queue, Area::Window];
    pub(crate) fn label(self) -> &'static str {
        match self {
            Area::Playback => "Playback",
            Area::Queue => "Queue and search",
            Area::Window => "Window",
        }
    }
}

/// The modifiers a chord wants held, exactly: Shift+← is not ←.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mods {
    None,
    /// Ctrl, or Cmd on a Mac (egui's `command`).
    Ctrl,
    Shift,
    /// Whatever is held: `?` needs Shift on most layouts, and not on others.
    Any,
}

impl Mods {
    fn held(self, m: Modifiers) -> bool {
        let ctrl = m.ctrl || m.command;
        match self {
            Mods::None => !ctrl && !m.shift && !m.alt,
            Mods::Ctrl => ctrl && !m.shift && !m.alt,
            Mods::Shift => m.shift && !ctrl && !m.alt,
            Mods::Any => true,
        }
    }

    /// The keycap shown before the key, if any.
    pub(crate) fn cap(self) -> Option<&'static str> {
        match self {
            Mods::Ctrl => Some("Ctrl"),
            Mods::Shift => Some("Shift"),
            Mods::None | Mods::Any => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Chord {
    pub mods: Mods,
    pub key: Key,
}

const fn c(mods: Mods, key: Key) -> Chord {
    Chord { mods, key }
}

pub(crate) struct Shortcut {
    pub action: Action,
    pub area: Area,
    /// Any of these fires it; the first is the one the sheet shows.
    pub chords: &'static [Chord],
    pub what: &'static str,
    /// Fires even while a text box (or any widget) has the keyboard.
    pub while_typing: bool,
    /// Only in the 1.6 layout (modes, the mini player, the settings drawer).
    pub modern_only: bool,
}

const fn row(action: Action, area: Area, chords: &'static [Chord], what: &'static str) -> Shortcut {
    Shortcut { action, area, chords, what, while_typing: false, modern_only: false }
}

const fn modern(s: Shortcut) -> Shortcut {
    Shortcut { modern_only: true, ..s }
}

/// The one list. Add a row here and a match arm in the handler.
pub(crate) const SHORTCUTS: &[Shortcut] = &[
    row(Action::PlayPause, Area::Playback, &[c(Mods::None, Key::Space)], "Play or pause"),
    row(Action::Previous, Area::Playback, &[c(Mods::Ctrl, Key::ArrowLeft)], "Previous song"),
    row(Action::Next, Area::Playback, &[c(Mods::Ctrl, Key::ArrowRight)], "Next song"),
    row(Action::Back5, Area::Playback, &[c(Mods::None, Key::ArrowLeft)], "Back 5 seconds"),
    row(Action::Ahead5, Area::Playback, &[c(Mods::None, Key::ArrowRight)], "Ahead 5 seconds"),
    row(Action::Back30, Area::Playback, &[c(Mods::Shift, Key::ArrowLeft)], "Back 30 seconds"),
    row(Action::Ahead30, Area::Playback, &[c(Mods::Shift, Key::ArrowRight)], "Ahead 30 seconds"),
    row(Action::VolumeUp, Area::Playback, &[c(Mods::None, Key::ArrowUp)], "Volume up"),
    row(Action::VolumeDown, Area::Playback, &[c(Mods::None, Key::ArrowDown)], "Volume down"),
    row(Action::Mute, Area::Playback, &[c(Mods::None, Key::M)], "Mute or unmute"),
    Shortcut { while_typing: true, ..row(Action::Find, Area::Queue, &[c(Mods::Ctrl, Key::F)], "Find in the queue, the library, or Settings when open") },
    modern(row(Action::Shuffle, Area::Queue, &[c(Mods::None, Key::S)], "Shuffle the queue")),
    modern(row(Action::Loop, Area::Queue, &[c(Mods::None, Key::L)], "Loop mode")),
    modern(row(Action::Undo, Area::Queue, &[c(Mods::Ctrl, Key::Z)], "Undo the last Clear All, removal or delete")),
    modern(row(Action::Listen, Area::Window, &[c(Mods::None, Key::Num1)], "Listen")),
    modern(row(Action::Library, Area::Window, &[c(Mods::None, Key::Num2)], "Library")),
    modern(row(Action::Analyze, Area::Window, &[c(Mods::None, Key::Num3)], "Analyze")),
    modern(row(Action::Mini, Area::Window, &[c(Mods::Ctrl, Key::M)], "Mini player")),
    modern(row(Action::FullScreen, Area::Window, &[c(Mods::None, Key::F11)], "Full screen")),
    modern(row(Action::Settings, Area::Window, &[c(Mods::Ctrl, Key::Comma)], "Settings")),
    modern(row(Action::Help, Area::Window, &[c(Mods::Any, Key::Questionmark), c(Mods::Shift, Key::Slash)], "This list")),
];

/// The actions whose keys went down this frame, in table order, each once.
/// `focused`: a widget has the keyboard, so only `while_typing` rows fire.
pub(crate) fn pressed(i: &InputState, focused: bool, modern: bool) -> Vec<Action> {
    if !i.events.iter().any(|e| matches!(e, egui::Event::Key { pressed: true, .. })) {
        return Vec::new();
    }
    SHORTCUTS.iter()
        .filter(|s| (s.while_typing || !focused) && (modern || !s.modern_only))
        .filter(|s| s.chords.iter().any(|ch| ch.mods.held(i.modifiers) && i.key_pressed(ch.key)))
        .map(|s| s.action)
        .collect()
}

/// A key's face on its keycap.
pub(crate) fn key_cap(key: Key) -> &'static str {
    match key {
        Key::ArrowLeft => "←",
        Key::ArrowRight => "→",
        Key::ArrowUp => "↑",
        Key::ArrowDown => "↓",
        Key::Space => "Space",
        Key::Questionmark => "?",
        k => k.symbol_or_name(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Action; 21] = [
        Action::PlayPause, Action::Previous, Action::Next, Action::Back5, Action::Ahead5,
        Action::Back30, Action::Ahead30, Action::VolumeUp, Action::VolumeDown, Action::Mute,
        Action::Find, Action::Shuffle, Action::Loop, Action::Undo, Action::Listen,
        Action::Library, Action::Analyze, Action::Mini, Action::FullScreen, Action::Settings,
        Action::Help,
    ];

    /// Fails to compile when a variant is added and `ALL` is not told.
    #[allow(dead_code)]
    fn listed(a: Action) -> usize {
        match a {
            Action::PlayPause => 0, Action::Previous => 1, Action::Next => 2, Action::Back5 => 3,
            Action::Ahead5 => 4, Action::Back30 => 5, Action::Ahead30 => 6, Action::VolumeUp => 7,
            Action::VolumeDown => 8, Action::Mute => 9, Action::Find => 10, Action::Shuffle => 11,
            Action::Loop => 12, Action::Undo => 13, Action::Listen => 14, Action::Library => 15,
            Action::Analyze => 16, Action::Mini => 17, Action::FullScreen => 18, Action::Settings => 19,
            Action::Help => 20,
        }
    }

    /// One frame with `chord` pressed; what `pressed` reports.
    fn press(chord: Chord, focused: bool, modern: bool) -> Vec<Action> {
        let modifiers = match chord.mods {
            Mods::None | Mods::Any => Modifiers::NONE,
            Mods::Ctrl => Modifiers::COMMAND,
            Mods::Shift => Modifiers::SHIFT,
        };
        let raw = egui::RawInput {
            modifiers,
            events: vec![egui::Event::Key { key: chord.key, physical_key: None, pressed: true, repeat: false, modifiers }],
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let mut got = Vec::new();
        let _ = ctx.run(raw, |ctx| got = ctx.input(|i| pressed(i, focused, modern)));
        got
    }

    #[test]
    fn every_action_has_exactly_one_row() {
        for a in ALL {
            assert_eq!(listed(a), ALL.iter().position(|x| *x == a).unwrap());
            assert_eq!(SHORTCUTS.iter().filter(|s| s.action == a).count(), 1, "{a:?}");
        }
        assert_eq!(SHORTCUTS.len(), ALL.len());
    }

    #[test]
    fn no_two_rows_share_a_chord() {
        let chords: Vec<(Chord, Action)> = SHORTCUTS.iter().flat_map(|s| s.chords.iter().map(move |c| (*c, s.action))).collect();
        for (i, (a, x)) in chords.iter().enumerate() {
            for (b, y) in &chords[i + 1..] {
                if x == y {
                    continue;
                }
                let overlap = a.key == b.key && (a.mods == b.mods || a.mods == Mods::Any || b.mods == Mods::Any);
                assert!(!overlap, "{x:?} and {y:?} share {a:?}");
            }
        }
    }

    #[test]
    fn every_listed_chord_fires_its_action_and_only_it() {
        for s in SHORTCUTS {
            for ch in s.chords {
                assert_eq!(press(*ch, false, true), vec![s.action], "{ch:?}");
            }
        }
    }

    #[test]
    fn typing_keeps_all_but_find() {
        for s in SHORTCUTS {
            let got = press(s.chords[0], true, true);
            assert_eq!(!got.is_empty(), s.while_typing, "{:?}", s.action);
        }
    }

    #[test]
    fn classic_layout_skips_the_shell_keys() {
        for s in SHORTCUTS {
            let got = press(s.chords[0], false, false);
            assert_eq!(got.is_empty(), s.modern_only, "{:?}", s.action);
        }
    }

    #[test]
    fn modifiers_are_exact() {
        // Ctrl+Shift+← is neither a song skip nor a 30 second seek.
        let raw = egui::RawInput {
            modifiers: Modifiers::COMMAND | Modifiers::SHIFT,
            events: vec![egui::Event::Key { key: Key::ArrowLeft, physical_key: None, pressed: true, repeat: false, modifiers: Modifiers::COMMAND | Modifiers::SHIFT }],
            ..Default::default()
        };
        let ctx = egui::Context::default();
        let mut got = vec![Action::Help];
        let _ = ctx.run(raw, |ctx| got = ctx.input(|i| pressed(i, false, true)));
        assert!(got.is_empty(), "{got:?}");
    }
}
