//! Frame-published mouse hit-testing, hover state, drag resizing, scrollbar
//! dragging, and clipboard copy (OSC 52 + `pbcopy`).
//!
//! Widgets call [`publish`] during rendering to record the exact screen rects
//! they drew. Later-published targets win when rects overlap, so modals,
//! buttons, and rows naturally take precedence over their enclosing panes or
//! backdrops.

use std::cell::RefCell;
use std::io::Write;
use std::time::{Duration, Instant};

use ratatui::layout::Rect;

use crate::tui::tabs::{Tab, TabCategory};

/// Maximum interval between two clicks on the same target to count as a double-click.
pub const DOUBLE_CLICK_WINDOW: Duration = Duration::from_millis(400);

/// Logical pane identifiers for wheel-under-cursor scrolling and focus routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PaneId {
    ModelsTable,
    ModelsDetail,
    DatasetsTable,
    DatasetsDetail,
    JobsTable,
    JobsDetail,
    FormList,
    FormLog,
    ChatMessages,
    ChatSettings,
    ChatInput,
    ClusterStatus,
    ClusterPreview,
    PluginsConfig,
    PluginsList,
    PluginsDetail,
    ModalBody,
}

/// Resizable split dividers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DividerId {
    FormSplit,
    ModelsSplit,
    DatasetsSplit,
    JobsSplit,
    ChatSidebar,
}

/// Scrollbar drag targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScrollTarget {
    ModalList,
    Report(PaneId),
    Log(PaneId),
    ModelsTable,
    DatasetsTable,
    JobsTable,
    FormList,
    ChatMessages,
    ChatSettings,
}

/// Tables supporting row click and double-click.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TableTarget {
    Models,
    Datasets,
    Jobs,
}

/// Buttons inside modal dialogs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ModalBtn {
    Yes,
    No,
    Close,
}

/// Every clickable / hoverable / draggable target published by a frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HitTarget {
    Trace(Rect),
    FollowLog(PaneId),
    Key(crossterm::event::KeyEvent),
    ModalKey(crossterm::event::KeyEvent),
    Category(TabCategory),
    Tab(Tab),
    PaletteButton,
    ThemeButton,
    RunningBadge,
    Pane(PaneId),
    Divider {
        id: DividerId,
        vertical: bool,
    },
    Scrollbar {
        target: ScrollTarget,
        area: Rect,
        max_scroll: usize,
    },
    FormRow(usize),
    TableRow {
        table: TableTarget,
        row: usize,
    },
    ModalRow(usize),
    ModalButton(ModalBtn),
    ModalBackdrop,
    Help,
    ChatSetting(usize),
    ChatInput,
    Caret(usize),
    ChatMessage(usize),
}

/// Active pointer drag operation.
#[derive(Debug, Clone)]
pub enum DragState {
    Trace {
        area: Rect,
        range: std::ops::Range<usize>,
    },
    Divider {
        id: DividerId,
        vertical: bool,
        bounds: Rect,
    },
    Scrollbar {
        target: ScrollTarget,
        area: Rect,
        max_scroll: usize,
    },
}

/// Per-frame hit-target registry plus cross-frame hover, drag, and click memory.
#[derive(Debug, Default)]
pub struct HitRegistry {
    regions: Vec<(Rect, HitTarget)>,
    pub hovered: Option<(u16, u16)>,
    pub active_drag: Option<DragState>,
    last_click: Option<(Instant, u16, u16, HitTarget)>,
}

impl HitRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Clear published rects before drawing a new frame (preserving hover/drag).
    pub fn clear_frame(&mut self) {
        self.regions.clear();
    }

    /// Record a hit target for `rect`. Ignored when `rect` has zero area.
    pub fn publish(&mut self, rect: Rect, target: HitTarget) {
        if rect.width == 0 || rect.height == 0 {
            return;
        }
        self.regions.push((rect, target));
    }

    /// Number of targets published in the last frame.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.regions.is_empty()
    }

    /// Update the hovered pointer coordinates.
    pub fn set_hover(&mut self, col: u16, row: u16) {
        self.hovered = Some((col, row));
    }

    /// Whether the pointer is currently hovering inside `rect`.
    pub fn is_hovered(&self, rect: Rect) -> bool {
        self.hovered
            .is_some_and(|(col, row)| rect_contains(rect, col, row))
    }

    /// Topmost target covering `(col, row)`.
    pub fn target_at(&self, col: u16, row: u16) -> Option<&HitTarget> {
        self.regions
            .iter()
            .rev()
            .find(|(rect, _)| rect_contains(*rect, col, row))
            .map(|(_, target)| target)
    }

    /// Topmost pane covering `(col, row)` (used for wheel-under-cursor).
    pub fn pane_at(&self, col: u16, row: u16) -> Option<PaneId> {
        self.regions.iter().rev().find_map(|(rect, target)| {
            if !rect_contains(*rect, col, row) {
                return None;
            }
            match target {
                HitTarget::Pane(id) => Some(*id),
                _ => None,
            }
        })
    }

    /// Register a left click at `(col, row)` and return `(target, is_double_click)`.
    pub fn register_click(
        &mut self,
        col: u16,
        row: u16,
        now: Instant,
    ) -> Option<(HitTarget, bool)> {
        let target = self.target_at(col, row)?.clone();
        let is_double =
            self.last_click
                .as_ref()
                .is_some_and(|(prev_t, prev_c, prev_r, prev_target)| {
                    now.duration_since(*prev_t) <= DOUBLE_CLICK_WINDOW
                        && *prev_c == col
                        && *prev_r == row
                        && *prev_target == target
                });
        self.last_click = if is_double {
            None
        } else {
            Some((now, col, row, target.clone()))
        };
        Some((target, is_double))
    }

    /// Begin dragging if `(col, row)` hits a divider or scrollbar.
    pub fn start_drag(&mut self, col: u16, row: u16, bounds: Rect) -> bool {
        let Some(target) = self.target_at(col, row).cloned() else {
            return false;
        };
        match target {
            HitTarget::Divider { id, vertical } => {
                self.active_drag = Some(DragState::Divider {
                    id,
                    vertical,
                    bounds,
                });
                true
            }
            HitTarget::Scrollbar {
                target,
                area,
                max_scroll,
            } => {
                self.active_drag = Some(DragState::Scrollbar {
                    target,
                    area,
                    max_scroll,
                });
                true
            }
            _ => false,
        }
    }

    /// End any active drag.
    pub fn end_drag(&mut self) {
        self.active_drag = None;
    }
}

/// Whether `(col, row)` lies inside `rect`.
pub fn rect_contains(rect: Rect, col: u16, row: u16) -> bool {
    col >= rect.x
        && col < rect.x.saturating_add(rect.width)
        && row >= rect.y
        && row < rect.y.saturating_add(rect.height)
}

/// Map a pointer coordinate along a vertical scrollbar track to a scroll offset.
pub fn scroll_offset_from_pointer(area: Rect, row: u16, max_scroll: usize) -> usize {
    if max_scroll == 0 || area.height <= 1 {
        return 0;
    }
    let rel = row.saturating_sub(area.y).min(area.height - 1) as f64;
    let frac = (rel / (area.height - 1) as f64).clamp(0.0, 1.0);
    (frac * max_scroll as f64).round() as usize
}

/// Map a pointer coordinate along a split layout to a clamped percentage `[25, 75]`.
pub fn split_percent_from_pointer(bounds: Rect, col: u16, row: u16, vertical: bool) -> u16 {
    let (origin, span, pos) = if vertical {
        (bounds.x, bounds.width, col)
    } else {
        (bounds.y, bounds.height, row)
    };
    if span == 0 {
        return 55;
    }
    let rel = pos.saturating_sub(origin) as f64 / span as f64;
    ((rel * 100.0).round() as u16).clamp(25, 75)
}

/// Adjustable split percentages persisted for the session.
#[derive(Debug, Clone, Copy)]
pub struct SplitRatios {
    pub form: u16,
    pub models: u16,
    pub datasets: u16,
    pub jobs: u16,
    pub chat_sidebar: u16,
}

impl Default for SplitRatios {
    fn default() -> Self {
        Self {
            form: 55,
            models: 55,
            datasets: 50,
            jobs: 40,
            chat_sidebar: 30,
        }
    }
}

impl SplitRatios {
    pub fn apply_drag(&mut self, id: DividerId, bounds: Rect, col: u16, row: u16, vertical: bool) {
        match id {
            DividerId::FormSplit => {
                self.form = split_percent_from_pointer(bounds, col, row, vertical)
            }
            DividerId::ModelsSplit => {
                self.models = split_percent_from_pointer(bounds, col, row, vertical);
            }
            DividerId::DatasetsSplit => {
                self.datasets = split_percent_from_pointer(bounds, col, row, vertical);
            }
            DividerId::JobsSplit => {
                self.jobs = split_percent_from_pointer(bounds, col, row, vertical)
            }
            DividerId::ChatSidebar => {
                let width = bounds.right().saturating_sub(col);
                self.chat_sidebar = width.clamp(22, bounds.width.saturating_sub(24).max(22));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Thread-local frame hit-publishing context
// ---------------------------------------------------------------------------

thread_local! {
    static FRAME_HITS: RefCell<Option<HitRegistry>> = const { RefCell::new(None) };
}

/// Run `draw` while collecting published hit rects into `registry`.
pub fn with_hits<R>(registry: &mut HitRegistry, draw: impl FnOnce() -> R) -> R {
    registry.clear_frame();
    let taken = std::mem::take(registry);
    FRAME_HITS.with(|slot| {
        let prev = slot.replace(Some(taken));
        let out = draw();
        let updated = slot.replace(prev);
        if let Some(updated) = updated {
            *registry = updated;
        }
        out
    })
}

/// Publish a hit target for the current frame (no-op outside [`with_hits`]).
pub fn publish(rect: Rect, target: HitTarget) {
    FRAME_HITS.with(|slot| {
        if let Ok(mut guard) = slot.try_borrow_mut()
            && let Some(reg) = guard.as_mut()
        {
            reg.publish(rect, target);
        }
    });
}

/// Whether the pointer is hovering inside `rect` in the current frame.
pub fn is_hovered(rect: Rect) -> bool {
    FRAME_HITS.with(|slot| {
        slot.try_borrow()
            .ok()
            .and_then(|g| g.as_ref().map(|r| r.is_hovered(rect)))
            .unwrap_or(false)
    })
}

// ---------------------------------------------------------------------------
// Clipboard: OSC 52 escape sequence + macOS `pbcopy`
// ---------------------------------------------------------------------------

/// Format an OSC 52 clipboard sequence using standard RFC 4648 base64.
pub fn osc52_sequence(text: &str) -> String {
    format!("\x1b]52;c;{}\x07", encode_base64(text.as_bytes()))
}

/// Write an OSC 52 clipboard sequence to `out`.
pub fn write_osc52(out: &mut impl Write, text: &str) -> std::io::Result<()> {
    out.write_all(osc52_sequence(text).as_bytes())?;
    out.flush()
}

/// Copy `text` via OSC 52 (for remote/modern terminals) and `pbcopy` on macOS.
pub fn copy_clipboard(text: &str) {
    let _ = write_osc52(&mut std::io::stdout(), text);
    use std::process::{Command, Stdio};
    if let Ok(mut child) = Command::new("pbcopy").stdin(Stdio::piped()).spawn() {
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        let _ = child.wait();
    }
}

fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3f) as usize] as char);
        out.push(if chunk.len() > 1 {
            TABLE[((triple >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[(triple & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

pub fn hover_column(rect: Rect) -> Option<u16> {
    FRAME_HITS.with(|slot| {
        let (x, y) = slot.borrow().as_ref()?.hovered?;
        rect_contains(rect, x, y).then_some(x)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topmost_published_target_wins_and_zero_area_is_ignored() {
        let mut reg = HitRegistry::new();
        reg.publish(Rect::new(0, 0, 0, 10), HitTarget::PaletteButton);
        assert!(reg.is_empty());
        reg.publish(Rect::new(0, 0, 80, 24), HitTarget::ModalBackdrop);
        reg.publish(Rect::new(10, 5, 20, 1), HitTarget::ModalRow(3));
        assert_eq!(reg.target_at(12, 5), Some(&HitTarget::ModalRow(3)));
        assert_eq!(reg.target_at(1, 1), Some(&HitTarget::ModalBackdrop));
        assert_eq!(reg.target_at(90, 30), None);
    }

    #[test]
    fn double_click_requires_same_target_within_window() {
        let mut reg = HitRegistry::new();
        reg.publish(Rect::new(2, 2, 10, 1), HitTarget::FormRow(0));
        let t0 = Instant::now();
        assert_eq!(
            reg.register_click(3, 2, t0),
            Some((HitTarget::FormRow(0), false))
        );
        assert_eq!(
            reg.register_click(3, 2, t0 + Duration::from_millis(120)),
            Some((HitTarget::FormRow(0), true))
        );
        // Third click starts a fresh single-click sequence.
        assert_eq!(
            reg.register_click(3, 2, t0 + Duration::from_millis(180)),
            Some((HitTarget::FormRow(0), false))
        );
        // Past the window is a single click.
        assert_eq!(
            reg.register_click(3, 2, t0 + Duration::from_millis(900)),
            Some((HitTarget::FormRow(0), false))
        );
    }

    #[test]
    fn hover_and_pane_lookup_work_through_with_hits() {
        let mut reg = HitRegistry::new();
        reg.set_hover(15, 6);
        with_hits(&mut reg, || {
            publish(Rect::new(10, 4, 30, 10), HitTarget::Pane(PaneId::FormLog));
            assert!(is_hovered(Rect::new(10, 4, 30, 10)));
            assert!(!is_hovered(Rect::new(0, 0, 5, 5)));
        });
        assert_eq!(reg.pane_at(15, 6), Some(PaneId::FormLog));
        assert_eq!(reg.pane_at(2, 2), None);
    }

    #[test]
    fn divider_and_scrollbar_drag_math_clamp_cleanly() {
        let area = Rect::new(0, 2, 100, 20);
        assert_eq!(split_percent_from_pointer(area, 55, 10, true), 55);
        assert_eq!(split_percent_from_pointer(area, 2, 10, true), 25);
        assert_eq!(split_percent_from_pointer(area, 99, 10, true), 75);
        assert_eq!(
            scroll_offset_from_pointer(Rect::new(0, 5, 1, 11), 5, 100),
            0
        );
        assert_eq!(
            scroll_offset_from_pointer(Rect::new(0, 5, 1, 11), 10, 100),
            50
        );
        assert_eq!(
            scroll_offset_from_pointer(Rect::new(0, 5, 1, 11), 15, 100),
            100
        );

        let mut reg = HitRegistry::new();
        reg.publish(
            Rect::new(54, 2, 2, 20),
            HitTarget::Divider {
                id: DividerId::FormSplit,
                vertical: true,
            },
        );
        assert!(reg.start_drag(54, 10, area));
        assert!(matches!(
            reg.active_drag,
            Some(DragState::Divider {
                id: DividerId::FormSplit,
                ..
            })
        ));
        reg.end_drag();
        assert!(reg.active_drag.is_none());
    }

    #[test]
    fn osc52_encodes_rfc4648_base64_accurately() {
        assert_eq!(osc52_sequence("hi"), "\x1b]52;c;aGk=\x07");
        assert_eq!(osc52_sequence("pmetal"), "\x1b]52;c;cG1ldGFs\x07");
        assert_eq!(osc52_sequence(""), "\x1b]52;c;\x07");
    }
}
