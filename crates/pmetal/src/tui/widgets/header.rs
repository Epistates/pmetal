//! Two-tier grouped application header with category pills, active-category
//! tab strip, running jobs badge, Command Palette button, and Theme button.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Widget;

use crate::tui::mouse::{HitTarget, is_hovered, publish};
use crate::tui::tabs::{Tab, TabCategory};
use crate::tui::theme::theme;

/// Columns reserved for the `PMetal` brand mark on row 0.
pub const LOGO_WIDTH: u16 = 10;

/// Compute the visible horizontal window of `tabs` inside `bar_width`, always
/// containing `active`. Both drawing and hit-testing share this geometry.
pub fn tab_slots(bar_width: u16, tabs: &[Tab], active: Tab) -> Vec<(Tab, u16, u16)> {
    if tabs.is_empty() || bar_width == 0 {
        return Vec::new();
    }
    let width = |tab: Tab| tab.to_string().chars().count() as u16 + 4;
    let bar = bar_width as usize;
    let active_idx = tabs.iter().position(|t| *t == active).unwrap_or(0);

    let usable = bar.saturating_sub(2);
    let (mut lo, mut hi) = (active_idx, active_idx + 1);
    let mut used = (width(tabs[active_idx]) as usize + 1).min(usable.max(1));
    let mut grow_right = true;
    loop {
        let candidate = if grow_right && hi < tabs.len() {
            Some((hi, true))
        } else if lo > 0 {
            Some((lo - 1, false))
        } else if hi < tabs.len() {
            Some((hi, true))
        } else {
            None
        };
        let Some((idx, right)) = candidate else { break };
        let cost = width(tabs[idx]) as usize + 1;
        if used + cost > usable {
            break;
        }
        used += cost;
        if right {
            hi += 1;
        } else {
            lo -= 1;
        }
        grow_right = !grow_right;
    }

    let all_shown = lo == 0 && hi == tabs.len();
    let mut x: u16 = if all_shown || lo == 0 { 0 } else { 1 };
    let mut slots = Vec::new();
    for &tab in &tabs[lo..hi] {
        let w = width(tab).min(bar_width.saturating_sub(x));
        if w == 0 {
            break;
        }
        slots.push((tab, x, x + w));
        x += w + 1;
    }
    slots
}

/// Two-row header widget: category bar (row 0) and active-category tabs (row 1).
pub struct Header {
    pub active_tab: Tab,
    pub active_jobs: usize,
}

impl Widget for Header {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let t = theme();
        buf.set_style(area, t.header);
        if area.height == 0 || area.width == 0 {
            return;
        }
        let active_cat = self.active_tab.category();

        // ── Row 0: Brand | Categories | RunningBadge | Palette | Theme ──
        let row0 = Rect::new(area.x, area.y, area.width, 1);
        if area.width > LOGO_WIDTH {
            Line::from(vec![
                Span::styled(" P", t.logo),
                Span::styled("Metal", t.header_title),
            ])
            .render(Rect::new(row0.x, row0.y, LOGO_WIDTH, 1), buf);

            // Right-aligned utility controls.
            let mut right_edge = row0.right();

            let theme_label = if row0.width < 85 { " T " } else { " T Theme " };
            let theme_w = theme_label.chars().count() as u16;
            if right_edge.saturating_sub(theme_w) > row0.x + LOGO_WIDTH {
                let rect = Rect::new(right_edge - theme_w, row0.y, theme_w, 1);
                let style = if is_hovered(rect) {
                    t.hover
                } else {
                    t.header_button
                };
                Line::from(Span::styled(theme_label, style)).render(rect, buf);
                publish(rect, HitTarget::ThemeButton);
                right_edge = rect.x.saturating_sub(1);
            }

            let pal_label = if row0.width < 85 {
                " ^P "
            } else {
                " ^P Palette "
            };
            let pal_w = pal_label.chars().count() as u16;
            if right_edge.saturating_sub(pal_w) > row0.x + LOGO_WIDTH {
                let rect = Rect::new(right_edge - pal_w, row0.y, pal_w, 1);
                let style = if is_hovered(rect) {
                    t.hover
                } else {
                    t.header_button
                };
                Line::from(Span::styled(pal_label, style)).render(rect, buf);
                publish(rect, HitTarget::PaletteButton);
                right_edge = rect.x.saturating_sub(1);
            }

            if self.active_jobs > 0 && row0.width >= 97 {
                let badge = format!(" ● {} running ", self.active_jobs);
                let bw = badge.chars().count() as u16;
                if right_edge.saturating_sub(bw) > row0.x + LOGO_WIDTH {
                    let rect = Rect::new(right_edge - bw, row0.y, bw, 1);
                    let style = if is_hovered(rect) {
                        t.hover
                    } else {
                        t.status_running
                    };
                    Line::from(Span::styled(badge, style)).render(rect, buf);
                    publish(rect, HitTarget::RunningBadge);
                    right_edge = rect.x.saturating_sub(1);
                }
            }

            // Category pills between logo and right-side buttons.
            let mut x = row0.x + LOGO_WIDTH;
            for &cat in TabCategory::ALL {
                let label = if row0.width < 70 {
                    format!(" {:.3} ", cat.label())
                } else {
                    format!(" {} ", cat.label())
                };
                let w = label.chars().count() as u16;
                if x + w > right_edge {
                    break;
                }
                let rect = Rect::new(x, row0.y, w, 1);
                let style = if cat == active_cat {
                    t.category_active
                } else if is_hovered(rect) {
                    t.hover
                } else {
                    t.category_inactive
                };
                Line::from(Span::styled(label, style)).render(rect, buf);
                publish(rect, HitTarget::Category(cat));
                x += w + 1;
            }
        }

        // ── Row 1: Tabs inside active category ──
        if area.height < 2 {
            return;
        }
        let row1 = Rect::new(area.x, area.y + 1, area.width, 1);
        buf.set_style(row1, t.root);
        let cat_tabs = active_cat.tabs();
        let bar_x = row1.x + 1;
        let bar_w = row1.width.saturating_sub(2);
        let slots = tab_slots(bar_w, &cat_tabs, self.active_tab);
        for &(tab, from, to) in &slots {
            let unavailable = !tab.is_available();
            let icon = if unavailable {
                "×"
            } else if tab == self.active_tab {
                "▸"
            } else {
                " "
            };
            let label = format!(" {icon} {tab} ");
            let width = to - from;
            let rect = Rect::new(bar_x + from, row1.y, width, 1);
            let style = if tab == self.active_tab {
                t.tab_active
            } else if is_hovered(rect) {
                t.hover
            } else if unavailable {
                t.status_idle
            } else {
                t.tab_inactive
            };
            let text: String = label.chars().take(width as usize).collect();
            Line::from(Span::styled(text, style)).render(rect, buf);
            publish(rect, HitTarget::Tab(tab));
        }
        if let (Some(&(first, from, _)), Some(&(last, _, to))) = (slots.first(), slots.last()) {
            if cat_tabs.first() != Some(&first) && from > 0 {
                publish(Rect::new(bar_x, row1.y, 1, 1), HitTarget::Tab(first.prev()));
                Line::from(Span::styled("‹", t.footer_key))
                    .render(Rect::new(bar_x, row1.y, 1, 1), buf);
            }
            if cat_tabs.last() != Some(&last) && to < bar_w {
                publish(
                    Rect::new(bar_x + bar_w - 1, row1.y, 1, 1),
                    HitTarget::Tab(last.next()),
                );
                Line::from(Span::styled("›", t.footer_key)).render(
                    Rect::new(bar_x + bar_w.saturating_sub(1), row1.y, 1, 1),
                    buf,
                );
            }
        }
    }
}

/// The tab drawn under column `x` of the active category's tab row.
#[cfg(test)]
pub fn tab_at(x: u16, width: u16, tabs: &[Tab], active: Tab) -> Option<Tab> {
    let x = x.checked_sub(1)?;
    let bar = width.saturating_sub(2);
    tab_slots(bar, tabs, active)
        .into_iter()
        .find(|&(_, from, to)| x >= from && x < to)
        .map(|(tab, _, _)| tab)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::mouse::{HitRegistry, with_hits};

    fn drawn_rows(width: u16, active: Tab, active_jobs: usize) -> (String, String, HitRegistry) {
        let area = Rect::new(0, 0, width, 2);
        let mut buf = Buffer::empty(area);
        let mut hits = HitRegistry::new();
        with_hits(&mut hits, || {
            Header {
                active_tab: active,
                active_jobs,
            }
            .render(area, &mut buf);
        });
        let r0 = (0..width).map(|x| buf[(x, 0)].symbol()).collect();
        let r1 = (0..width).map(|x| buf[(x, 1)].symbol()).collect();
        (r0, r1, hits)
    }

    #[test]
    fn header_renders_categories_tabs_and_utility_buttons() {
        let (r0, r1, hits) = drawn_rows(120, Tab::Training, 2);
        for cat in TabCategory::ALL {
            assert!(r0.contains(cat.label()), "{cat:?} missing in {r0:?}");
        }
        assert!(r0.contains("Palette") && r0.contains("Theme"), "{r0:?}");
        assert!(r0.contains("2 running"), "{r0:?}");
        assert!(r1.contains("Training") && r1.contains("GRPO"), "{r1:?}");
        assert!(
            !r1.contains("Models"),
            "Models belongs to Workspace: {r1:?}"
        );
        // Hit targets published for Theme, Palette, RunningBadge, Category, Tab.
        let theme_col = r0.find("Theme").unwrap() as u16;
        assert_eq!(hits.target_at(theme_col, 0), Some(&HitTarget::ThemeButton));
        let pal_col = r0.find("Palette").unwrap() as u16;
        assert_eq!(hits.target_at(pal_col, 0), Some(&HitTarget::PaletteButton));
        let run_col = r0.find("running").unwrap() as u16;
        assert_eq!(hits.target_at(run_col, 0), Some(&HitTarget::RunningBadge));
        let train_cat_col = r0.find("Train").unwrap() as u16;
        assert_eq!(
            hits.target_at(train_cat_col, 0),
            Some(&HitTarget::Category(TabCategory::Train))
        );
        let grpo_col = r1.find("GRPO").unwrap() as u16;
        assert_eq!(
            hits.target_at(grpo_col, 1),
            Some(&HitTarget::Tab(Tab::Grpo))
        );
    }

    #[test]
    fn active_tab_is_always_in_window_and_narrow_headers_do_not_panic() {
        for width in [0, 1, 8, 12, 30, 50, 80, 140] {
            for tab in [Tab::Device, Tab::Training, Tab::Merge, Tab::Cluster] {
                let (_, r1, _) = drawn_rows(width, tab, 1);
                if width >= 40 {
                    assert!(
                        r1.contains(&tab.to_string()),
                        "{tab} missing at {width}: {r1:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn tab_at_matches_drawn_slots() {
        let cat_tabs = TabCategory::Train.tabs();
        let slots = tab_slots(80, &cat_tabs, Tab::Grpo);
        for (tab, from, to) in slots {
            for x in from..to {
                assert_eq!(tab_at(x + 1, 82, &cat_tabs, Tab::Grpo), Some(tab));
            }
        }
        assert_eq!(tab_at(0, 82, &cat_tabs, Tab::Grpo), None);
    }
}
