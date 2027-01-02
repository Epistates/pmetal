//! A wrapped report with an independent viewport for each pane. Measure with
//! the same Paragraph that draws the text, including long paths and Unicode.
use crate::tui::mouse::{HitTarget, PaneId, ScrollTarget, publish};
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    text::Line,
    widgets::{
        Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState, StatefulWidget, Widget, Wrap,
    },
};
use std::cell::Cell;

#[derive(Default, Debug)]
pub struct Report {
    offset: Cell<usize>,
    limit: Cell<usize>,
}

impl Report {
    pub fn reset(&self) {
        self.offset.set(0);
    }
    pub fn set(&self, n: usize) {
        self.offset.set(n.min(self.limit.get()));
    }
    pub fn scroll(&self, n: isize) {
        self.set(self.offset.get().saturating_add_signed(n));
    }
    pub fn draw(&self, lines: Vec<Line<'_>>, area: Rect, buf: &mut Buffer, id: PaneId) {
        if area.is_empty() {
            return;
        }
        publish(area, HitTarget::Pane(id));
        let text = Paragraph::new(lines).wrap(Wrap { trim: false });
        let mut body = area;
        if area.width > 2 && text.line_count(area.width) > area.height as usize {
            body.width -= 1;
        }
        let max = text
            .line_count(body.width)
            .saturating_sub(body.height as usize)
            .min(u16::MAX as usize);
        self.limit.set(max);
        self.set(self.offset.get());
        let offset = self.offset.get();
        text.scroll((offset as u16, 0)).render(body, buf);
        if body.width < area.width {
            let track = Rect::new(body.right(), area.y, 1, area.height);
            let mut state = ScrollbarState::new(max + 1)
                .position(offset)
                .viewport_content_length(body.height as usize);
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .render(track, buf, &mut state);
            publish(
                track,
                HitTarget::Scrollbar {
                    target: ScrollTarget::Report(id),
                    area: track,
                    max_scroll: max,
                },
            );
        }
    }
}
