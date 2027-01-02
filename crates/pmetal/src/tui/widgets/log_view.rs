//! A job's log: bounded, scrollable, wrapped to the panel it is drawn in.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Widget};

use super::log_wrap::LogBuffer;
pub use super::log_wrap::LogEntry;
use crate::tui::mouse::{HitTarget, PaneId, publish};
use crate::tui::theme::theme;

/// Lines kept when no other cap is given.
pub const DEFAULT_CAP: usize = 5_000;

/// A capped log with a scroll position.
///
/// The newest lines are shown by default and follow the log as it grows. Once
/// the reader scrolls back the view stays on what they are reading until they
/// return to the end, however much is printed in the meantime. Lines longer
/// than the panel are wrapped, not cut.
#[derive(Debug)]
pub struct LogView {
    buf: LogBuffer,
}

impl LogView {
    /// A log that keeps at most `cap` lines.
    pub fn new(cap: usize) -> Self {
        Self {
            buf: LogBuffer::new(cap),
        }
    }

    /// A log that keeps at most `cap` lines and `max_bytes` bytes of text.
    pub fn with_max_bytes(cap: usize, max_bytes: usize) -> Self {
        Self {
            buf: LogBuffer::with_max_bytes(cap, max_bytes),
        }
    }

    pub fn push(&mut self, text: impl Into<String>, stderr: bool) {
        self.buf.push(text, stderr);
    }

    pub fn clear(&mut self) {
        self.buf.clear();
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    /// The lines, oldest first.
    pub fn lines(&self) -> impl Iterator<Item = &LogEntry> {
        self.buf.lines()
    }

    /// The last `n` lines' text, oldest first.
    pub fn tail_text(&self, n: usize) -> Vec<&str> {
        self.buf.tail_text(n)
    }

    pub fn scroll_up(&mut self, rows: usize) {
        self.buf.scroll_up(rows);
    }

    pub fn scroll_down(&mut self, rows: usize) {
        self.buf.scroll_down(rows);
    }

    /// Back to the newest line, following the log again.
    pub fn follow(&mut self) {
        self.buf.follow();
    }

    pub fn is_following(&self) -> bool {
        self.buf.is_following()
    }

    /// Draw the log in a bordered panel titled `title`, publishing `FormLog` hit target.
    pub fn render(&mut self, area: Rect, buf: &mut Buffer, title: &str) {
        self.render_in_pane(area, buf, title, PaneId::FormLog);
    }

    /// Draw the log in a bordered panel titled `title`, publishing `pane`.
    pub fn render_in_pane(&mut self, area: Rect, buf: &mut Buffer, title: &str, pane: PaneId) {
        let t = theme();
        let title = if self.buf.is_scrolled_back() {
            format!(" {title} (scrolled back; End: latest) ")
        } else if self.buf.dropped() > 0 {
            format!(" {title} ({} older lines dropped) ", self.buf.dropped())
        } else {
            format!(" {title} ")
        };
        let block = Block::default()
            .title(title)
            .title_style(t.block_title)
            .borders(Borders::ALL)
            .border_type(ratatui::widgets::BorderType::Rounded)
            .border_style(t.block);
        let inner = block.inner(area);
        block.render(area, buf);
        publish(area, HitTarget::Pane(pane));
        if inner.width < 3 || inner.height == 0 {
            return;
        }
        let width = inner.width.saturating_sub(1) as usize;
        self.buf.set_width(width);
        let rows = self.rows_for(width, inner.height as usize);
        let lines: Vec<Line<'_>> = rows
            .into_iter()
            .map(|(text, stderr)| {
                let style = if stderr { t.text_dim } else { t.text };
                Line::from(Span::styled(format!(" {text}"), style))
            })
            .collect();
        Paragraph::new(lines).render(inner, buf);
        let (offset, max) = self.buf.scroll_state(inner.height as usize);
        if max > 0 {
            use ratatui::widgets::{
                Scrollbar, ScrollbarOrientation, ScrollbarState, StatefulWidget,
            };
            let track = Rect::new(area.right() - 1, inner.y, 1, inner.height);
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .render(
                    track,
                    buf,
                    &mut ScrollbarState::new(max + 1).position(offset),
                );
            publish(
                track,
                HitTarget::Scrollbar {
                    target: crate::tui::mouse::ScrollTarget::Log(pane),
                    area: track,
                    max_scroll: max,
                },
            );
            let button = Rect::new(
                area.right() - 10.min(area.width),
                area.y,
                9.min(area.width),
                1,
            );
            if area.width >= 24 {
                Line::styled(
                    if offset == max {
                        " ● Tail  "
                    } else {
                        " ↓ Follow"
                    },
                    if crate::tui::mouse::is_hovered(button) {
                        t.hover
                    } else {
                        t.chip
                    },
                )
                .render(button, buf);
                publish(button, HitTarget::FollowLog(pane));
            }
        }
    }

    /// The `height` rows to show, each line wrapped to `width` columns, with
    /// the scroll position applied and clamped to what exists.
    fn rows_for(&mut self, width: usize, height: usize) -> Vec<(String, bool)> {
        self.buf.rows_for(width, height)
    }
}

#[cfg(test)]
mod tests {
    use super::super::log_wrap::wrap;
    use super::*;

    fn log_of(lines: &[&str]) -> LogView {
        let mut log = LogView::new(100);
        for line in lines {
            log.push(*line, false);
        }
        log
    }

    fn text(rows: Vec<(String, bool)>) -> Vec<String> {
        rows.into_iter().map(|(t, _)| t).collect()
    }

    #[test]
    fn the_newest_lines_fill_the_panel_and_the_log_is_capped() {
        let mut log = LogView::new(3);
        for i in 0..5 {
            log.push(format!("l{i}"), false);
        }
        assert_eq!(log.len(), 3);
        assert_eq!(log.tail_text(10), ["l2", "l3", "l4"]);
        assert_eq!(text(log.rows_for(20, 2)), ["l3", "l4"]);
    }

    #[test]
    fn long_lines_wrap_instead_of_disappearing() {
        let mut log = log_of(&["abcdefghij", "tail"]);
        assert_eq!(text(log.rows_for(4, 10)), ["abcd", "efgh", "ij", "tail"]);
        // Only the bottom of a tall line shows when the panel is short.
        assert_eq!(text(log.rows_for(4, 2)), ["ij", "tail"]);
    }

    #[test]
    fn wide_characters_count_for_their_width() {
        let rows = wrap("日本語日本語", 6);
        assert_eq!(rows, ["日本語", "日本語"]);
        assert_eq!(wrap("", 5), [""]);
    }

    #[test]
    fn scrolling_back_holds_the_view_while_the_log_grows() {
        let mut log = log_of(&["a", "b", "c", "d", "e"]);
        log.scroll_up(2);
        assert_eq!(text(log.rows_for(10, 2)), ["b", "c"]);
        // New output arrives; the reader's place does not move.
        log.push("f", false);
        assert_eq!(text(log.rows_for(10, 2)), ["b", "c"]);
        log.follow();
        assert_eq!(text(log.rows_for(10, 2)), ["e", "f"]);
        assert!(log.is_following());
    }

    #[test]
    fn scrolling_stops_at_the_start_of_the_log() {
        let mut log = log_of(&["a", "b", "c"]);
        log.scroll_up(1000);
        assert_eq!(text(log.rows_for(10, 2)), ["a", "b"]);
        // The stored position was clamped, so one step down moves.
        log.scroll_down(1);
        assert_eq!(text(log.rows_for(10, 2)), ["b", "c"]);
    }

    #[test]
    fn a_log_longer_than_the_panel_is_not_wrapped_in_full_to_draw_it() {
        // 20k lines of 1k characters: drawing a 10-row panel must not wrap all.
        let mut log = LogView::new(25_000);
        for _ in 0..20_000 {
            log.push("x".repeat(1000), false);
        }
        // Wrapping every line would take seconds; drawing the panel takes
        // microseconds. A different width each time so nothing is reused, and
        // the fastest of five, so a descheduled process on a loaded machine
        // cannot fail the bound that a log which wrapped everything misses
        // every time.
        let fastest = (40..45)
            .map(|width| {
                let started = std::time::Instant::now();
                let rows = log.rows_for(width, 10);
                let took = started.elapsed();
                assert_eq!(rows.len(), 10);
                took
            })
            .min()
            .unwrap();
        assert!(
            fastest < std::time::Duration::from_millis(250),
            "{fastest:?}"
        );
    }

    #[test]
    fn rendering_never_panics_in_a_tiny_area() {
        let mut log = log_of(&["hello"]);
        for (w, h) in [(0, 0), (1, 1), (2, 2), (3, 3), (10, 1)] {
            let area = Rect::new(0, 0, w, h);
            let mut buf = Buffer::empty(area);
            log.render(area, &mut buf, "Log");
        }
    }

    #[test]
    fn stderr_lines_are_marked_and_the_title_says_when_the_view_is_behind() {
        let mut log = LogView::new(10);
        log.push("out", false);
        log.push("err", true);
        let rows = log.rows_for(10, 2);
        assert_eq!(
            rows,
            [("out".to_string(), false), ("err".to_string(), true)]
        );
        log.scroll_up(1);
        let area = Rect::new(0, 0, 50, 5);
        let mut buf = Buffer::empty(area);
        log.render(area, &mut buf, "Log");
        let top: String = (0..50).map(|x| buf[(x, 0)].symbol()).collect();
        assert!(top.contains("scrolled back"), "{top}");
    }
}
