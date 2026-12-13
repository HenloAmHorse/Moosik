//! Moosik local patch: counts of window events, passes and presents, by
//! viewport kind (the root window, or any other). Read by Moosik's
//! measurement log; nothing here changes behaviour. See `PATCH.md`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// What is counted.
#[derive(Clone, Copy, Debug)]
pub enum Counter {
    /// `WindowEvent::Moved`.
    Moved,
    /// `WindowEvent::Resized`.
    Resized,
    /// `WindowEvent::ScaleFactorChanged`.
    ScaleFactor,
    /// `run_ui_and_paint` entered for this viewport (a redraw).
    Redraw,
    /// A redraw of an immediate child, handed to its parent instead.
    RedirectedToParent,
    /// A buffer swap: a frame actually presented in this viewport's window.
    Present,
}

/// How many [`Counter`]s there are.
pub const COUNTERS: usize = 6;

static COUNTS: [[AtomicU64; 2]; COUNTERS] = [const { [const { AtomicU64::new(0) }; 2] }; COUNTERS];

pub(crate) fn bump(c: Counter, root: bool) {
    COUNTS[c as usize][usize::from(!root)].fetch_add(1, Ordering::Relaxed);
}

/// Every counter so far: `[counter][0 = root, 1 = other viewports]`, in the
/// order of [`Counter`].
pub fn snapshot() -> [[u64; 2]; COUNTERS] {
    std::array::from_fn(|c| std::array::from_fn(|k| COUNTS[c][k].load(Ordering::Relaxed)))
}

static ROOT_SKIP_PAINT: AtomicBool = AtomicBool::new(false);
static ROOT_SCREENSHOT_PENDING: AtomicBool = AtomicBool::new(false);

/// Request that the glow backend skip tessellating, clearing, painting, and
/// swapping the root viewport for the pass currently in progress (used when the
/// root window is fully occluded and skipped building UI, leaving the OS front
/// buffer intact). Cleared before each root pass and consumed after `update()`.
pub fn set_root_skip_paint(skip: bool) {
    ROOT_SKIP_PAINT.store(skip, Ordering::Relaxed);
}

/// Consume and reset the root skip-paint request set during `update()`.
pub fn take_root_skip_paint() -> bool {
    ROOT_SKIP_PAINT.swap(false, Ordering::Relaxed)
}

/// Record whether the root viewport has a pending screenshot request for the
/// pass about to run.
pub fn set_root_screenshot_pending(pending: bool) {
    ROOT_SCREENSHOT_PENDING.store(pending, Ordering::Relaxed);
}

/// Whether the root viewport has a pending screenshot request this pass (so an
/// occluded app must still build its UI instead of skipping paint).
pub fn root_screenshot_pending() -> bool {
    ROOT_SCREENSHOT_PENDING.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_by_kind() {
        let a = snapshot();
        bump(Counter::Present, true);
        bump(Counter::Present, false);
        bump(Counter::Present, false);
        let b = snapshot();
        assert!(b[Counter::Present as usize][0] >= a[Counter::Present as usize][0] + 1);
        assert!(b[Counter::Present as usize][1] >= a[Counter::Present as usize][1] + 2);
    }

    #[test]
    fn root_skip_paint_and_screenshot_flags_roundtrip() {
        set_root_skip_paint(false);
        assert!(!take_root_skip_paint());
        set_root_skip_paint(true);
        assert!(take_root_skip_paint());
        // Consuming once resets it to false.
        assert!(!take_root_skip_paint());

        set_root_screenshot_pending(true);
        assert!(root_screenshot_pending());
        set_root_screenshot_pending(false);
        assert!(!root_screenshot_pending());
    }
}
