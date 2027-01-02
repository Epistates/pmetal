//! Context-sensitive footer/help bar with clickable key hints and running badge.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Widget;

use crate::tui::keys::footer_items;
use crate::tui::mouse::{FooterAction, HitTarget, is_hovered, publish};
use crate::tui::tabs::Tab;
use crate::tui::theme::theme;

/// Map a footer binding label to a mouse-clickable [`FooterAction`].
fn action_for_hint(key: &str, label: &str) -> Option<FooterAction> {
    match (key, label) {
        ("?", _) | (_, "help") => Some(FooterAction::Help),
        ("Ctrl+P", "palette") | ("Ctrl+P", "tabs") => Some(FooterAction::Palette),
        ("T", _) | (_, "theme") => Some(FooterAction::Theme),
        ("S", "start") => Some(FooterAction::Start),
        ("x", "stop") => Some(FooterAction::Stop),
        ("R", "rescan") => Some(FooterAction::Rescan),
        ("/", "filter") => Some(FooterAction::Filter),
        ("Ctrl+L", "clear") => Some(FooterAction::Clear),
        ("q", "quit") | ("Ctrl+Q", "quit") => Some(FooterAction::Quit),
        _ => None,
    }
}

/// Footer widget showing the active tab's key hints and a clickable running badge.
pub struct Footer {
    pub tab: Tab,
    pub active_jobs: usize,
    pub notice: Option<String>,
}

impl Widget for Footer {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let t = theme();
        buf.set_style(area, t.footer);
        if area.width == 0 || area.height == 0 {
            return;
        }
        let width = area.width as usize;

        let badge = (self.active_jobs > 0).then(|| format!(" ● {} running ", self.active_jobs));
        let badge_width = badge.as_ref().map_or(0, |b| b.chars().count());
        let room = width.saturating_sub(badge_width);

        if let Some(notice) = &self.notice {
            let text: String = format!(" {notice}").chars().take(room).collect();
            Line::from(Span::styled(text, t.text_warning)).render(area, buf);
        } else {
            let mut x = area.x + 1;
            let max_x = area.x + room as u16;
            for (key, label) in footer_items(self.tab) {
                let seg_w = (key.chars().count() + 1 + label.chars().count()) as u16;
                if x.saturating_add(seg_w) > max_x {
                    break;
                }
                let rect = Rect::new(x, area.y, seg_w, 1);
                let action = action_for_hint(key, label);
                let hovered = action.is_some() && is_hovered(rect);
                let key_style = if hovered { t.hover } else { t.footer_key };
                let desc_style = if hovered { t.hover } else { t.footer_desc };
                Line::from(vec![
                    Span::styled(key, key_style),
                    Span::styled(format!(" {label}"), desc_style),
                ])
                .render(rect, buf);
                if let Some(act) = action {
                    publish(rect, HitTarget::FooterHint(act));
                }
                x = x.saturating_add(seg_w + 2);
            }
        }

        if let Some(badge) = badge {
            let bw = badge_width as u16;
            let bx = area.right().saturating_sub(bw);
            if bx >= area.x {
                let rect = Rect::new(bx, area.y, bw, 1);
                let style = if is_hovered(rect) {
                    t.hover
                } else {
                    t.status_running
                };
                Line::from(Span::styled(badge, style)).render(rect, buf);
                publish(rect, HitTarget::RunningBadge);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::mouse::{HitRegistry, with_hits};

    fn row(footer: Footer, width: u16) -> (String, HitRegistry) {
        let area = Rect::new(0, 0, width, 1);
        let mut buf = Buffer::empty(area);
        let mut hits = HitRegistry::new();
        with_hits(&mut hits, || footer.render(area, &mut buf));
        let text = (0..width).map(|x| buf[(x, 0)].symbol()).collect();
        (text, hits)
    }

    #[test]
    fn the_footer_lists_hints_and_publishes_click_targets() {
        let (wide, hits) = row(
            Footer {
                tab: Tab::Training,
                active_jobs: 2,
                notice: None,
            },
            200,
        );
        for hint in ["navigate", "start", "stop", "set LR", "help", "quit"] {
            assert!(wide.contains(hint), "{hint} in {wide:?}");
        }
        let help_x = wide.find("help").unwrap() as u16;
        assert_eq!(
            hits.target_at(help_x, 0),
            Some(&HitTarget::FooterHint(FooterAction::Help))
        );
        let run_x = wide.find("running").unwrap() as u16;
        assert_eq!(hits.target_at(run_x, 0), Some(&HitTarget::RunningBadge));
    }

    #[test]
    fn a_notice_replaces_the_hints_and_zero_width_does_not_panic() {
        let (line, _) = row(
            Footer {
                tab: Tab::Serve,
                active_jobs: 0,
                notice: Some("Model is required".into()),
            },
            80,
        );
        assert!(line.contains("Model is required"));
        assert!(!line.contains("navigate"));
        for width in [0, 1, 2] {
            row(
                Footer {
                    tab: Tab::Jobs,
                    active_jobs: 1,
                    notice: Some("x".into()),
                },
                width,
            );
        }
    }

    #[test]
    fn the_inference_tab_does_not_offer_q_to_quit() {
        let (line, _) = row(
            Footer {
                tab: Tab::Inference,
                active_jobs: 0,
                notice: None,
            },
            200,
        );
        assert!(!line.contains(" quit"), "{line:?}");
    }
}
