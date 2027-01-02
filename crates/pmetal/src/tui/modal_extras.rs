//! Render and navigation helpers for Command Palette, Theme Picker, and Recipe Picker modals.

use pmetal_core::recipes::JobRecipe;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, List, ListItem, ListState, Paragraph, StatefulWidget, Widget,
};

use crate::tui::mouse::{HitTarget, is_hovered, publish};
use crate::tui::palette::{PaletteItem, filter_palette_items};
use crate::tui::tabs::Tab;
use crate::tui::theme::{Theme, ThemeId, theme};

pub fn publish_list_rows(
    list_area: Rect,
    buf: &mut Buffer,
    selected: Option<usize>,
    offset: usize,
    total: usize,
) {
    let vh = list_area.height as usize;
    for vis in 0..vh {
        let idx = offset + vis;
        if idx >= total {
            break;
        }
        let rect = Rect::new(list_area.x, list_area.y + vis as u16, list_area.width, 1);
        if is_hovered(rect) && selected != Some(idx) {
            buf.set_style(rect, theme().hover);
        }
        publish(rect, HitTarget::ModalRow(idx));
    }
    if total > vh && !list_area.is_empty() {
        use ratatui::widgets::{Scrollbar, ScrollbarOrientation, ScrollbarState};
        let track = Rect::new(list_area.right() - 1, list_area.y, 1, list_area.height);
        Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .render(
                track,
                buf,
                &mut ScrollbarState::new(total).position(selected.unwrap_or(offset)),
            );
        publish(
            track,
            HitTarget::Scrollbar {
                target: crate::tui::mouse::ScrollTarget::ModalList,
                area: track,
                max_scroll: total - 1,
            },
        );
    }
}

pub fn render_command_palette(
    area: Rect,
    buf: &mut Buffer,
    items: &[PaletteItem],
    list_state: &mut ListState,
    search: &str,
) {
    let t = theme();
    let title = if search.is_empty() {
        " Command Palette · Ctrl+P ".to_string()
    } else {
        format!(" Command Palette [{search}] ")
    };
    let block = Block::default()
        .title(title)
        .title_style(t.block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(t.block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    let [input_area, list_area, help_area] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Fill(1),
        Constraint::Length(1),
    ])
    .areas(inner);

    Line::from(vec![
        Span::styled(" > ", t.footer_key),
        Span::styled(
            if search.is_empty() {
                "Type to search tabs, models, recipes, actions…"
            } else {
                search
            },
            if search.is_empty() {
                t.text_muted
            } else {
                t.text_bright
            },
        ),
    ])
    .render(input_area, buf);

    let filtered = filter_palette_items(items, search);
    if filtered.is_empty() {
        Paragraph::new("\n  No matching commands.")
            .style(t.text_muted)
            .render(list_area, buf);
    } else {
        let sel = list_state.selected().unwrap_or(0).min(filtered.len() - 1);
        list_state.select(Some(sel));
        let rows: Vec<ListItem<'_>> = filtered
            .iter()
            .map(|item| {
                let tag_style = match item.kind_tag {
                    "PRE" => t.text_warning,
                    "ACT" => t.footer_key,
                    "MDL" => t.text_success,
                    _ => t.text_dim,
                };
                let line = Line::from(vec![
                    Span::styled(format!(" {} ", item.kind_tag), tag_style),
                    Span::styled(format!("{:<26} ", item.title), t.kv_value),
                    Span::styled(item.detail.clone(), t.text_dim),
                ]);
                ListItem::new(line)
            })
            .collect();
        let list = List::new(rows)
            .highlight_style(t.table_selected)
            .highlight_symbol("▸");
        StatefulWidget::render(list, list_area, buf, list_state);
        publish_list_rows(
            list_area,
            buf,
            list_state.selected(),
            list_state.offset(),
            filtered.len(),
        );
    }

    Paragraph::new(Line::from(Span::styled(
        " Type to filter · Up/Down: move · Enter: run · Esc: close",
        t.text_muted,
    )))
    .render(help_area, buf);
}

pub fn render_theme_picker(
    area: Rect,
    buf: &mut Buffer,
    selected: ThemeId,
    list_state: &mut ListState,
) {
    let t = theme();
    let block = Block::default()
        .title(" Themes (live preview) ")
        .title_style(t.block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(t.block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    let [list_area, preview_area, help_area] = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(3),
        Constraint::Length(1),
    ])
    .areas(inner);

    let items: Vec<ListItem<'_>> = ThemeId::ALL
        .iter()
        .map(|&id| {
            let polarity = if id.is_light() { "light" } else { "dark " };
            let mark = if id == selected { "●" } else { " " };
            let preview_t = Theme::for_id(id, t.depth);
            ListItem::new(Line::from(vec![
                Span::styled(format!(" {mark} "), t.footer_key),
                Span::styled(format!("{:<18}", id.name()), t.kv_value),
                Span::styled(format!(" {polarity} "), t.text_muted),
                Span::styled("██", ratatui::style::Style::new().fg(preview_t.charts[0])),
                Span::styled("██", ratatui::style::Style::new().fg(preview_t.charts[1])),
                Span::styled("██", ratatui::style::Style::new().fg(preview_t.charts[3])),
            ]))
        })
        .collect();

    let list = List::new(items)
        .highlight_style(t.table_selected)
        .highlight_symbol("▸");
    StatefulWidget::render(list, list_area, buf, list_state);
    publish_list_rows(
        list_area,
        buf,
        list_state.selected(),
        list_state.offset(),
        ThemeId::ALL.len(),
    );

    Paragraph::new(vec![
        Line::from(vec![
            Span::styled(format!(" {} ", selected.name()), t.chip_active),
            Span::styled(format!(" {}", selected.description()), t.text_dim),
        ]),
        Line::from(vec![
            Span::styled(" OK ", t.text_success),
            Span::styled("WARN ", t.text_warning),
            Span::styled("ERR ", t.text_error),
            Span::styled("RUN ", t.status_running),
            Span::styled("MUTED", t.text_muted),
        ]),
    ])
    .block(Block::default().borders(Borders::TOP).border_style(t.block))
    .render(preview_area, buf);

    Paragraph::new(Line::from(Span::styled(
        " j/k: preview · Enter: save theme · Esc: revert",
        t.text_muted,
    )))
    .render(help_area, buf);
}

pub fn render_recipe_picker(
    area: Rect,
    buf: &mut Buffer,
    tab: Tab,
    recipes: &[JobRecipe],
    list_state: &mut ListState,
) {
    let t = theme();
    let block = Block::default()
        .title(format!(" {tab} Recipes "))
        .title_style(t.block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(t.block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    if recipes.is_empty() {
        Paragraph::new("\n  No recipes match this model profile.")
            .style(t.text_muted)
            .render(inner, buf);
        return;
    }

    let [list_area, detail_area, help_area] = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(3),
        Constraint::Length(1),
    ])
    .areas(inner);

    let sel = list_state.selected().unwrap_or(0).min(recipes.len() - 1);
    list_state.select(Some(sel));
    let items: Vec<ListItem<'_>> = recipes
        .iter()
        .map(|r| {
            let mut spans = vec![Span::styled(format!(" {} ", r.name), t.kv_value)];
            if let Some(badge) = &r.badge {
                spans.push(Span::styled(format!("[{badge}] "), t.text_warning));
            }
            if !r.tags.is_empty() {
                spans.push(Span::styled(r.tags.join(", "), t.text_muted));
            }
            ListItem::new(Line::from(spans))
        })
        .collect();
    let list = List::new(items)
        .highlight_style(t.table_selected)
        .highlight_symbol("▸");
    StatefulWidget::render(list, list_area, buf, list_state);
    publish_list_rows(
        list_area,
        buf,
        list_state.selected(),
        list_state.offset(),
        recipes.len(),
    );

    let current = &recipes[sel];
    Paragraph::new(vec![
        Line::from(Span::styled(format!(" {}", current.description), t.text)),
        Line::from(Span::styled(
            format!(" {} field overrides", current.overrides.len()),
            t.text_dim,
        )),
    ])
    .block(Block::default().borders(Borders::TOP).border_style(t.block))
    .render(detail_area, buf);

    Paragraph::new(Line::from(Span::styled(
        " j/k: move · Enter: apply preset · Esc: cancel",
        t.text_muted,
    )))
    .render(help_area, buf);
}
