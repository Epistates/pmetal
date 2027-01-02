//! Action strips use the same dispatch path as keyboard shortcuts.
use crate::tui::{
    keys::pointer_key,
    mouse::{HitTarget, is_hovered, publish},
    tabs::Tab,
    theme::theme,
};
use ratatui::{buffer::Buffer, layout::Rect, text::Line, widgets::Widget};

pub fn key(label: &str) -> HitTarget {
    HitTarget::Key(pointer_key(label).expect("known button shortcut"))
}

pub fn strip(area: Rect, buf: &mut Buffer, actions: &[(&str, HitTarget)]) {
    if area.is_empty() {
        return;
    }
    let t = theme();
    let mut x = area.x + 1;
    for (i, (label, target)) in actions.iter().enumerate() {
        let w = label.chars().count() as u16 + 2;
        if x + w > area.right() {
            break;
        }
        let rect = Rect::new(x, area.y, w, 1);
        let style = if is_hovered(rect) {
            t.hover
        } else if i == 0 {
            t.chip_active
        } else {
            t.chip
        };
        Line::styled(format!(" {label} "), style).render(rect, buf);
        publish(rect, target.clone());
        x += w + 1;
    }
}

pub fn workspace(area: Rect, buf: &mut Buffer) {
    use HitTarget::Tab as Open;
    strip(
        area,
        buf,
        &[
            ("Train your models", Open(Tab::Training)),
            ("Inference", Open(Tab::Inference)),
            ("Serve", Open(Tab::Serve)),
            ("Monitor", Open(Tab::Dashboard)),
            ("Benchmark", Open(Tab::Bench)),
            ("Cluster", Open(Tab::Cluster)),
            ("All commands", HitTarget::PaletteButton),
        ],
    );
}

/// Render one line around a UTF-8 byte cursor. Each visible character
/// publishes its own byte boundary, including both cells of wide glyphs.
pub fn editor(area: Rect, buf: &mut Buffer, value: &str, cursor: usize) {
    use super::log_wrap::char_display_width;
    if area.is_empty() || !value.is_char_boundary(cursor) {
        return;
    }
    let t = theme();
    let mut start = cursor;
    let mut used = 1;
    for (i, c) in value[..cursor].char_indices().rev() {
        used += char_display_width(c);
        if used > area.width as usize {
            break;
        }
        start = i;
    }
    Line::styled(" ".repeat(area.width as usize), t.text).render(area, buf);
    let mut x = area.x;
    let mut display = String::new();
    for (i, c) in value[start..]
        .char_indices()
        .map(|(i, c)| (start + i, Some(c)))
        .chain(std::iter::once((value.len(), None)))
    {
        if x >= area.right() {
            break;
        }
        if i == cursor {
            display.push('▏');
            publish(Rect::new(x, area.y, 1, 1), HitTarget::Caret(i));
            x += 1;
        }
        let Some(c) = c else {
            publish(
                Rect::new(x, area.y, area.right() - x, 1),
                HitTarget::Caret(i),
            );
            break;
        };
        let c = if c.is_control() { ' ' } else { c };
        let w = char_display_width(c) as u16;
        if x.saturating_add(w) > area.right() {
            break;
        }
        display.push(c);
        publish(Rect::new(x, area.y, w, 1), HitTarget::Caret(i));
        x += w;
    }
    Line::styled(display, t.text_bright).render(area, buf);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::mouse::{HitRegistry, with_hits};

    #[test]
    fn caret_positions_match_wide_character_boundaries() {
        let area = Rect::new(2, 1, 10, 1);
        let mut buf = Buffer::empty(area);
        let mut hits = HitRegistry::new();
        with_hits(&mut hits, || editor(area, &mut buf, "a界z", 5));
        assert_eq!(hits.target_at(3, 1), Some(&HitTarget::Caret(1)));
        assert_eq!(hits.target_at(4, 1), Some(&HitTarget::Caret(1)));
        assert_eq!(hits.target_at(5, 1), Some(&HitTarget::Caret(4)));
        assert_eq!(hits.target_at(11, 1), Some(&HitTarget::Caret(5)));
    }
}
