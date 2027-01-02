//! Spec-driven job form widget.
//!
//! Every tab that launches a `pmetal` subcommand builds its form from the
//! spec's descriptors in `pmetal-core`:
//! - [`for_spec`](FormTabState::for_spec) creates fields from `S::field_descriptors()`
//!   initialized to `S::default()`.
//! - [`to_spec`](FormTabState::to_spec) omits fields hidden by `visible_when`
//!   before calling `pmetal_core::spec_from_text`, preventing stale values in
//!   hidden fields from leaking into launched commands.
//! - Supports inline `/` option filtering (view-only, never strips fields from
//!   `to_spec`), live [`ModelProfile`] capability chip strip, recipe preset
//!   application, and mouse hit-target publishing.

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use pmetal_core::jobs::Spec;
use pmetal_core::recipes::JobRecipe;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, List, ListItem, ListState, Paragraph, Scrollbar, ScrollbarOrientation,
    ScrollbarState, StatefulWidget, Widget, Wrap,
};

use crate::tui::mouse::{HitTarget, PaneId, ScrollTarget, is_hovered, publish};
use crate::tui::theme::theme;
use crate::tui::widgets::profile_strip::render_profile_strip;
use crate::tui::widgets::{FieldKind, FormField};

/// Result of dispatching `Enter` to the current field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormAction {
    /// A `ModelPicker` field was activated: open the model picker modal.
    OpenModelPicker { field_label: String },
    /// A `DatasetPicker` field was activated: open the dataset picker.
    OpenDatasetPicker { field_label: String },
    /// An inline-editable field entered edit mode.
    StartEdit,
}

/// A problem with a form's values, naming the field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormIssue {
    pub field: String,
    pub message: String,
}

impl std::fmt::Display for FormIssue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.field, self.message)
    }
}

/// Owned state shared by every form-driven tab.
pub struct FormTabState {
    pub fields: Vec<FormField>,
    pub list_state: ListState,
    pub split_pct: u16,
    field_idx: usize,
    initial: Vec<String>,
    /// Resolved profile of the active primary model, used by `visible_when`
    /// and displayed as a live capability chip strip.
    model_profile: Option<pmetal_core::ModelProfile>,
    /// Inline `/` option filter query (view-only; never strips `to_spec`).
    pub filter_query: String,
    /// Whether `/` filter input currently owns the keyboard.
    pub filtering: bool,
    /// Mapping from rendered flat row index -> field index (None for headers).
    last_row_map: Vec<Option<usize>>,
}

impl std::fmt::Debug for FormTabState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FormTabState")
            .field("fields", &self.fields.len())
            .field("field_idx", &self.field_idx)
            .field("filter_query", &self.filter_query)
            .finish_non_exhaustive()
    }
}

impl FormTabState {
    /// A form with a field for every descriptor of `S`, holding `S::default()`.
    pub fn for_spec<S: Spec>() -> Self {
        let defaults = pmetal_core::default_text::<S>();
        let fields = S::field_descriptors()
            .iter()
            .map(|d| {
                let text = defaults
                    .iter()
                    .find(|(name, _)| *name == d.name)
                    .map_or("", |(_, text)| text.as_str());
                FormField::from_descriptor(d, text)
            })
            .collect();
        Self::new(fields)
    }

    /// Create a form-tab state from a pre-built field list.
    pub fn new(mut fields: Vec<FormField>) -> Self {
        // Keep the spec's section order and the field order within each
        // section. Repeated sections become one keyboard/mouse destination.
        let mut order = std::collections::HashMap::new();
        for f in &fields {
            let next = order.len();
            order.entry(f.section.clone()).or_insert(next);
        }
        fields.sort_by_key(|f| order[&f.section]);
        let initial = fields.iter().map(|f| f.value.clone()).collect();
        Self {
            fields,
            list_state: ListState::default().with_selected(Some(1)),
            field_idx: 0,
            split_pct: 55,
            initial,
            model_profile: None,
            filter_query: String::new(),
            filtering: false,
            last_row_map: Vec::new(),
        }
    }

    /// Update the active model profile evaluated by `visible_when` predicates.
    pub fn set_model_profile(&mut self, profile: Option<pmetal_core::ModelProfile>) {
        self.model_profile = profile;
        self.ensure_cursor_visible();
    }

    /// The resolved profile of the active primary model, if known.
    pub fn model_profile(&self) -> Option<&pmetal_core::ModelProfile> {
        self.model_profile.as_ref()
    }

    /// Apply a canonical [`JobRecipe`]'s overrides to matching spec fields.
    pub fn apply_recipe(&mut self, recipe: &JobRecipe) {
        for (field_name, raw_val) in &recipe.overrides {
            if let Some(field) = self
                .fields
                .iter_mut()
                .find(|f| f.name == Some(field_name.as_str()))
            {
                let next = if matches!(field.kind, FieldKind::Toggle) {
                    match raw_val.as_str() {
                        "true" => super::input_field::ENABLED.to_string(),
                        "false" => super::input_field::DISABLED.to_string(),
                        other => other.to_string(),
                    }
                } else {
                    raw_val.clone()
                };
                field.set(next);
            }
        }
        self.ensure_cursor_visible();
    }

    /// Put a read-only field right after the one labelled `after`.
    pub fn insert_after(&mut self, after: &str, field: FormField) {
        if let Some(pos) = self.fields.iter().position(|f| f.label == after) {
            self.initial.insert(pos + 1, field.value.clone());
            self.fields.insert(pos + 1, field);
        }
    }

    // ── Field lookup / mutation ─────────────────────────────────────────

    pub fn value(&self, label: &str) -> String {
        self.fields
            .iter()
            .find(|f| f.label == label)
            .map(|f| f.value.clone())
            .unwrap_or_default()
    }

    pub fn set_value(&mut self, label: &str, value: impl Into<String>) {
        if let Some(f) = self.fields.iter_mut().find(|f| f.label == label) {
            f.set(value);
        }
    }

    pub fn initial_of(&self, label: &str) -> Option<&str> {
        let idx = self.fields.iter().position(|f| f.label == label)?;
        self.initial.get(idx).map(String::as_str)
    }

    pub fn current(&self) -> Option<&FormField> {
        self.fields.get(self.field_idx)
    }

    pub fn current_index(&self) -> usize {
        self.field_idx
    }

    // ── Inline `/` option filter ────────────────────────────────────────

    pub fn start_filter(&mut self) {
        self.filtering = true;
    }

    pub fn clear_filter(&mut self) {
        self.filtering = false;
        self.filter_query.clear();
        self.ensure_cursor_visible();
    }

    pub fn handle_filter_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Esc => self.clear_filter(),
            KeyCode::Enter => {
                self.filtering = false;
                self.ensure_cursor_visible();
            }
            KeyCode::Backspace => {
                self.filter_query.pop();
                self.ensure_cursor_visible();
            }
            KeyCode::Down => self.next_param(),
            KeyCode::Up => self.prev_param(),
            KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.filter_query.push(c);
                self.ensure_cursor_visible();
            }
            _ => {}
        }
    }

    // ── The spec ────────────────────────────────────────────────────────

    /// Build `S` from the form values, omitting any field hidden by
    /// `visible_when` so stale hidden values never leak into launched commands.
    ///
    /// Note: the inline `/` filter is purely a visual filter and does NOT hide
    /// fields from `to_spec`.
    pub fn to_spec<S: Spec>(&self) -> Result<S, Vec<FormIssue>> {
        let label_of = |name: &str| {
            S::field_descriptors()
                .iter()
                .find(|d| d.name == name)
                .map_or_else(|| name.to_string(), |d| d.label.to_string())
        };
        let issues = |errors: Vec<pmetal_core::FieldError>| {
            errors
                .into_iter()
                .map(|e| FormIssue {
                    field: label_of(&e.field),
                    message: e.message,
                })
                .collect::<Vec<_>>()
        };
        let visible = self.visibility_mask();
        let mut spec: S = pmetal_core::spec_from_text(|d| {
            self.fields
                .iter()
                .enumerate()
                .find(|(i, f)| visible[*i] && f.name == Some(d.name))
                .map(|(_, f)| f.value.clone())
        })
        .map_err(issues)?;
        spec.normalize_spec().map_err(issues)?;
        Ok(spec)
    }

    /// Required and modified visible fields for the launch confirmation prompt.
    pub fn summary(&self) -> Vec<String> {
        let mask = self.visibility_mask();
        let changed = |i: usize| {
            self.initial
                .get(i)
                .is_some_and(|v| v != &self.fields[i].value)
        };
        let shown: Vec<usize> = (0..self.fields.len())
            .filter(|&i| {
                mask[i]
                    && !matches!(self.fields[i].kind, FieldKind::ReadOnly)
                    && (self.fields[i].required || changed(i))
            })
            .collect();
        let width = shown
            .iter()
            .map(|&i| self.fields[i].label.chars().count())
            .max()
            .unwrap_or(0);
        let row = |i: usize| {
            let f = &self.fields[i];
            let value = if f.value.is_empty() {
                "(not set)"
            } else {
                f.value.as_str()
            };
            format!("{:<width$}  {value}", f.label)
        };
        let required = shown.iter().copied().filter(|&i| self.fields[i].required);
        let others = shown.iter().copied().filter(|&i| !self.fields[i].required);
        required.chain(others).map(row).collect()
    }

    // ── Edit state ──────────────────────────────────────────────────────

    pub fn is_editing(&self) -> bool {
        self.fields.get(self.field_idx).is_some_and(|f| f.editing)
    }

    pub fn move_to(&mut self, index: usize) {
        if let Some(field) = self.fields.get_mut(self.field_idx) {
            field.move_to(index);
        }
    }
    pub fn handle_edit_key(&mut self, key: KeyEvent) {
        if let Some(field) = self.fields.get_mut(self.field_idx) {
            field.handle_edit_key(key);
        }
    }

    pub fn paste(&mut self, text: &str) {
        if self.filtering {
            self.filter_query
                .extend(text.chars().filter(|c| !c.is_control()));
            self.ensure_cursor_visible();
            return;
        }
        if let Some(field) = self.fields.get_mut(self.field_idx)
            && field.editing
        {
            field.paste(text);
        }
    }

    pub fn confirm_edit(&mut self) -> bool {
        self.fields
            .get_mut(self.field_idx)
            .is_some_and(FormField::confirm_edit)
    }

    pub fn cancel_edit(&mut self) {
        for field in &mut self.fields {
            if field.editing {
                field.cancel_edit();
            }
        }
    }

    pub fn handle_enter(&mut self) -> Option<FormAction> {
        let field = self.fields.get_mut(self.field_idx)?;

        if field.is_picker() {
            let label = field.label.clone();
            return match field.kind {
                FieldKind::ModelPicker => Some(FormAction::OpenModelPicker { field_label: label }),
                FieldKind::DatasetPicker => {
                    Some(FormAction::OpenDatasetPicker { field_label: label })
                }
                _ => None,
            };
        }
        if field.is_cycleable() {
            field.cycle();
            return None;
        }
        if field.is_inline_editable() {
            field.start_edit();
            return Some(FormAction::StartEdit);
        }
        None
    }

    pub fn cycle_back(&mut self) {
        if let Some(field) = self.fields.get_mut(self.field_idx) {
            field.cycle_back();
        }
    }

    // ── Visibility & Navigation ─────────────────────────────────────────

    /// Fields visible according to `visible_when` predicates ONLY (used by
    /// `to_spec`, `summary`, and as the base of [`render_mask`]).
    pub(crate) fn visibility_mask(&self) -> Vec<bool> {
        let values: std::collections::HashMap<String, String> = self
            .fields
            .iter()
            .filter_map(|f| {
                let name = f.name?;
                let val = if matches!(f.kind, FieldKind::Toggle) {
                    if f.value == super::input_field::ENABLED {
                        "true".to_string()
                    } else {
                        "false".to_string()
                    }
                } else {
                    f.value.clone()
                };
                Some((name.to_string(), val))
            })
            .collect();
        let profile = self.model_profile.as_ref();
        self.fields
            .iter()
            .map(|f| pmetal_core::evaluate_visible_when(f.visible_when, &values, profile))
            .collect()
    }

    /// Fields shown on screen (`visibility_mask` intersected with inline `/` filter).
    fn render_mask(&self) -> Vec<bool> {
        let base = self.visibility_mask();
        if self.filter_query.is_empty() {
            return base;
        }
        let needle = self.filter_query.to_lowercase();
        self.fields
            .iter()
            .zip(base)
            .map(|(f, shown)| {
                shown
                    && (f.label.to_lowercase().contains(&needle)
                        || f.section.to_lowercase().contains(&needle)
                        || f.name.is_some_and(|n| n.to_lowercase().contains(&needle))
                        || f.help.is_some_and(|h| h.to_lowercase().contains(&needle)))
            })
            .collect()
    }

    fn is_navigable(&self, mask: &[bool], idx: usize) -> bool {
        mask.get(idx).copied().unwrap_or(false)
            && !matches!(self.fields[idx].kind, FieldKind::ReadOnly)
    }

    pub fn next_param(&mut self) {
        self.step_param(1);
    }

    pub fn prev_param(&mut self) {
        self.step_param(-1);
    }

    fn step_param(&mut self, step: i32) {
        if self.is_editing() {
            return;
        }
        let count = self.fields.len();
        if count == 0 {
            return;
        }
        let mask = self.render_mask();
        let mut idx = self.field_idx;
        for _ in 0..count {
            idx = if step >= 0 {
                (idx + 1) % count
            } else {
                (idx + count - 1) % count
            };
            if self.is_navigable(&mask, idx) {
                self.field_idx = idx;
                self.sync_list_selection();
                return;
            }
        }
    }

    /// Select a field by index (for mouse clicks), if navigable.
    pub fn select_field_index(&mut self, idx: usize) -> bool {
        if self.is_editing() {
            return false;
        }
        let mask = self.render_mask();
        if idx < self.fields.len() && self.is_navigable(&mask, idx) {
            self.field_idx = idx;
            self.sync_list_selection();
            true
        } else {
            false
        }
    }

    pub fn focus_field(&mut self, label: &str) {
        if self.is_editing() {
            return;
        }
        let mask = self.render_mask();
        if let Some(idx) = self
            .fields
            .iter()
            .position(|f| f.label == label)
            .filter(|&i| self.is_navigable(&mask, i))
        {
            self.field_idx = idx;
            self.sync_list_selection();
        }
    }

    pub fn ensure_cursor_visible(&mut self) {
        if self.is_editing() {
            self.sync_list_selection();
            return;
        }
        let mask = self.render_mask();
        if !self.is_navigable(&mask, self.field_idx)
            && let Some(idx) = (0..self.fields.len()).find(|&i| self.is_navigable(&mask, i))
        {
            self.field_idx = idx;
        }
        self.sync_list_selection();
    }

    /// Jump scrollbar offset to `offset` (used during scrollbar drag).
    pub fn set_scroll_offset(&mut self, offset: usize) {
        let max = self.last_row_map.len().saturating_sub(1);
        if self.is_editing() || self.filtering {
            return;
        }
        let start = offset.min(max);
        let mask = self.render_mask();
        let field = (start..self.last_row_map.len())
            .chain((0..start).rev())
            .filter_map(|i| self.last_row_map[i])
            .find(|&i| self.is_navigable(&mask, i));
        if let Some(idx) = field {
            self.field_idx = idx;
            self.sync_list_selection();
        }
        *self.list_state.offset_mut() = start;
    }

    fn sync_list_selection(&mut self) {
        let flat = self.flat_index_for_field(self.field_idx);
        self.list_state.select(Some(flat));
    }

    fn flat_index_for_field(&self, field_idx: usize) -> usize {
        let mask = self.render_mask();
        let mut flat = 0;
        let mut current_section: Option<&str> = None;
        for (i, field) in self.fields.iter().enumerate() {
            if !mask[i] {
                continue;
            }
            if current_section != Some(&field.section) {
                current_section = Some(&field.section);
                flat += 1;
            }
            if i == field_idx {
                return flat;
            }
            flat += 1;
        }
        flat
    }

    // ── Rendering ───────────────────────────────────────────────────────

    pub fn render_list(&mut self, area: Rect, buf: &mut Buffer, title: &str) {
        self.ensure_cursor_visible();
        let t = theme();
        let block = Block::default()
            .title(format!(" {title} "))
            .title_style(t.block_title)
            .borders(Borders::ALL)
            .border_type(ratatui::widgets::BorderType::Rounded)
            .border_style(t.block);
        let inner = block.inner(area);
        block.render(area, buf);
        publish(area, HitTarget::Pane(PaneId::FormList));
        if inner.width == 0 || inner.height == 0 {
            return;
        }

        let show_profile = self.model_profile.is_some() && inner.height >= 4;
        let show_filter = self.filtering || !self.filter_query.is_empty();
        let help = self
            .current()
            .and_then(|f| f.error.as_deref().or(f.help))
            .filter(|_| inner.height >= 12)
            .map(str::to_owned);

        let mut constraints = Vec::with_capacity(4);
        if show_profile {
            constraints.push(Constraint::Length(1));
        }
        if show_filter {
            constraints.push(Constraint::Length(1));
        }
        constraints.push(Constraint::Fill(1));
        if help.is_some() {
            constraints.push(Constraint::Length(3));
        }
        let chunks = Layout::vertical(constraints).split(inner);
        let mut idx = 0;
        if show_profile {
            if let Some(profile) = &self.model_profile {
                render_profile_strip(profile, chunks[idx], buf);
            }
            idx += 1;
        }
        if show_filter {
            let prompt = if self.filtering {
                format!(" Filter: /{}▏  (Enter keep, Esc clear)", self.filter_query)
            } else {
                format!(" Filter: /{}  (/ edit, Esc clear)", self.filter_query)
            };
            Paragraph::new(Line::from(Span::styled(prompt, t.text_warning)))
                .render(chunks[idx], buf);
            idx += 1;
        }
        let list_area = chunks[idx];
        let help_area = help.as_ref().map(|_| chunks[idx + 1]);

        let mask = self.render_mask();
        let key_width = self
            .fields
            .iter()
            .zip(&mask)
            .filter(|(_, shown)| **shown)
            .map(|(f, _)| f.label.chars().count())
            .max()
            .unwrap_or(10)
            .min((list_area.width as usize * 47 / 100).max(8));

        let mut current_section: Option<&str> = None;
        let mut items: Vec<ListItem<'_>> = Vec::new();
        let mut row_map: Vec<Option<usize>> = Vec::new();
        for (i, field) in self.fields.iter().enumerate() {
            if !mask[i] {
                continue;
            }
            if current_section != Some(&field.section) {
                current_section = Some(&field.section);
                items.push(
                    ListItem::new(Line::from(Span::styled(
                        format!("  {}", field.section),
                        t.block_title,
                    )))
                    .style(t.table_header),
                );
                row_map.push(None);
            }
            let selected = i == self.field_idx;
            let mut line = field.render_line(key_width, selected);
            if !selected && self.initial.get(i).is_some_and(|v| *v != field.value) {
                line.spans[0].content = " •".into();
                line.spans[0].style = t.text_success;
            }
            items.push(ListItem::new(line));
            row_map.push(Some(i));
        }

        if items.is_empty() {
            Paragraph::new("  No fields match the filter.")
                .style(t.text_muted)
                .render(list_area, buf);
            self.last_row_map = row_map;
            return;
        }

        let total_rows = items.len();
        let vh = list_area.height as usize;
        let needs_scrollbar = total_rows > vh && list_area.width > 1;
        let body_area = if needs_scrollbar {
            Rect::new(
                list_area.x,
                list_area.y,
                list_area.width - 1,
                list_area.height,
            )
        } else {
            list_area
        };
        let list = List::new(items).highlight_style(t.table_selected);
        StatefulWidget::render(list, body_area, buf, &mut self.list_state);

        // Publish per-row mouse hit targets and hover highlights.
        let offset = self.list_state.offset();
        for vis in 0..vh {
            let flat_idx = offset + vis;
            let Some(Some(field_idx)) = row_map.get(flat_idx) else {
                continue;
            };
            let row_rect = Rect::new(body_area.x, body_area.y + vis as u16, body_area.width, 1);
            if *field_idx != self.field_idx && is_hovered(row_rect) {
                buf.set_style(row_rect, t.hover);
            }
            publish(row_rect, HitTarget::FormRow(*field_idx));
            if *field_idx == self.field_idx && self.is_editing() {
                let reserve = if row_rect.width >= 26 { 8 } else { 0 };
                let label_width =
                    (key_width as u16 + 4).min(row_rect.width.saturating_sub(reserve + 5));
                let r = Rect::new(
                    row_rect.x + label_width,
                    row_rect.y,
                    row_rect.width.saturating_sub(label_width + reserve),
                    1,
                );
                let (text, cursor) = self.fields[*field_idx].editor();
                super::controls::editor(r, buf, text, cursor);
            }
            if *field_idx == self.field_idx && !self.filtering && row_rect.width >= 26 {
                let field = &self.fields[*field_idx];
                use super::controls::key as buttons;
                let options: &[(&str, HitTarget)] = if field.editing {
                    &[("✓", buttons("Enter")), ("×", buttons("Esc"))]
                } else if field.is_cycleable() {
                    &[("‹", buttons("Left")), ("›", buttons("Right"))]
                } else if field.is_picker() || field.is_inline_editable() {
                    &[(
                        if field.is_picker() { "Pick" } else { "Edit" },
                        buttons("Enter"),
                    )]
                } else {
                    &[]
                };
                let controls = Rect::new(row_rect.right() - 8, row_rect.y, 8, 1);
                if !options.is_empty() {
                    Line::styled("        ", t.table_selected).render(controls, buf);
                    crate::tui::widgets::controls::strip(controls, buf, options);
                }
            }
        }

        if needs_scrollbar {
            let max_scroll = total_rows.saturating_sub(vh);
            let mut sb = ScrollbarState::new(max_scroll + 1).position(offset.min(max_scroll));
            Scrollbar::new(ScrollbarOrientation::VerticalRight)
                .begin_symbol(None)
                .end_symbol(None)
                .render(list_area, buf, &mut sb);
            let sb_rect = Rect::new(
                list_area.right().saturating_sub(1),
                list_area.y,
                1,
                list_area.height,
            );
            publish(
                sb_rect,
                HitTarget::Scrollbar {
                    target: ScrollTarget::FormList,
                    area: sb_rect,
                    max_scroll,
                },
            );
        }
        self.last_row_map = row_map;

        if let (Some(help_text), Some(area)) = (help, help_area) {
            Paragraph::new(Line::from(Span::styled(help_text, t.text_dim)))
                .wrap(Wrap { trim: true })
                .block(Block::default().borders(Borders::TOP).border_style(t.block))
                .render(area, buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_core::JobFields;
    use pmetal_core::jobs::{GrpoSpec, InferSpec, QuantizeSpec, TrainSpec};
    use pmetal_core::recipes::recipes_for;

    fn type_text(form: &mut FormTabState, text: &str) {
        for c in text.chars() {
            form.handle_edit_key(KeyEvent::new(KeyCode::Char(c), KeyModifiers::NONE));
        }
    }

    fn enter_value(form: &mut FormTabState, label: &str, text: &str) {
        form.focus_field(label);
        form.handle_enter();
        if form.is_editing() {
            let len = form.current().unwrap().value.len();
            for _ in 0..len {
                form.handle_edit_key(KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE));
            }
            type_text(form, text);
            assert!(
                form.confirm_edit(),
                "{label}: {:?}",
                form.current().unwrap().error
            );
        } else {
            form.set_value(label, text);
        }
    }

    #[test]
    fn form_starts_from_default_spec() {
        let form = FormTabState::for_spec::<TrainSpec>();
        assert_eq!(form.fields.len(), TrainSpec::field_descriptors().len());
        let issues = form.to_spec::<TrainSpec>().unwrap_err();
        let names: Vec<&str> = issues.iter().map(|i| i.field.as_str()).collect();
        assert_eq!(names, ["Model", "Dataset"], "{issues:?}");
    }

    #[test]
    fn to_spec_strips_hidden_fields_so_stale_values_never_leak() {
        // Quantize: set GGUF-only KL calibration, then switch to MLX.
        let mut q = FormTabState::for_spec::<QuantizeSpec>();
        enter_value(&mut q, "Model", "m");
        enter_value(&mut q, "Output Path", "out");
        q.set_value("Format", "gguf");
        q.set_value("KL Calibration", super::super::input_field::ENABLED);
        q.set_value("KL Threshold", "0.25");
        q.set_value("Format", "mlx");
        let spec = q.to_spec::<QuantizeSpec>().unwrap();
        assert_eq!(spec.format, "mlx");
        assert!(!spec.kl_calibrate, "stale hidden kl_calibrate leaked");
        assert!(
            (spec.kl_threshold - 0.01).abs() < 1e-6,
            "stale hidden kl_threshold leaked"
        );

        // Infer: set KV quant bits, then disable KV quant (hiding kv_quant).
        let mut inf = FormTabState::for_spec::<InferSpec>();
        enter_value(&mut inf, "Model", "m");
        enter_value(&mut inf, "Prompt", "hi");
        inf.set_value("KV Quant Bits", "4");
        inf.set_value("Disable KV Quant", super::super::input_field::ENABLED);
        let spec = inf.to_spec::<InferSpec>().unwrap();
        assert!(spec.no_kv_quant);
        assert_eq!(
            spec.kv_quant, None,
            "stale hidden kv_quant leaked into InferSpec"
        );
    }

    #[test]
    fn inline_filter_narrows_view_without_stripping_to_spec() {
        let mut form = FormTabState::for_spec::<TrainSpec>();
        enter_value(&mut form, "Model", "m");
        enter_value(&mut form, "Dataset", "d.jsonl");
        enter_value(&mut form, "Epochs", "5");
        form.start_filter();
        form.handle_filter_key(KeyEvent::new(KeyCode::Char('l'), KeyModifiers::NONE));
        form.handle_filter_key(KeyEvent::new(KeyCode::Char('o'), KeyModifiers::NONE));
        form.handle_filter_key(KeyEvent::new(KeyCode::Char('r'), KeyModifiers::NONE));
        form.handle_filter_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        // View filter hides Epochs, but to_spec MUST still preserve it.
        let spec = form.to_spec::<TrainSpec>().unwrap();
        assert_eq!(spec.epochs, 5);
    }

    #[test]
    fn apply_recipe_populates_matching_fields_and_toggles() {
        let mut form = FormTabState::for_spec::<TrainSpec>();
        enter_value(&mut form, "Model", "m");
        enter_value(&mut form, "Dataset", "d.jsonl");
        let qlora = recipes_for(pmetal_core::events::JobKind::Train)
            .into_iter()
            .find(|r| r.id == "low-vram-qlora")
            .unwrap();
        form.apply_recipe(&qlora);
        let spec = form.to_spec::<TrainSpec>().unwrap();
        assert_eq!(spec.quantization.as_deref(), Some("nf4"));
        assert!(spec.double_quant);
        assert_eq!(spec.optimizer, "adamw_8bit");
    }

    #[test]
    fn grpo_form_matches_cli_argv() {
        let mut form = FormTabState::for_spec::<GrpoSpec>();
        enter_value(&mut form, "Model", "m");
        enter_value(&mut form, "Dataset", "d.jsonl");
        enter_value(&mut form, "Loss Type", "gspo");
        enter_value(&mut form, "Updates per Batch", "2");
        let spec = form.to_spec::<GrpoSpec>().unwrap();
        assert_eq!(spec.loss_type, "gspo");
        assert_eq!(spec.num_iterations, 2);
        let argv = spec.to_argv();
        assert!(argv.contains(&"--loss-type".to_string()));
    }

    #[test]
    fn summary_lists_required_and_changed_fields() {
        let mut form = FormTabState::for_spec::<TrainSpec>();
        enter_value(&mut form, "Model", "Qwen/Qwen3-0.6B");
        enter_value(&mut form, "Dataset", "data.jsonl");
        enter_value(&mut form, "Epochs", "3");
        let summary = form.summary();
        assert_eq!(summary.len(), 3, "{summary:?}");
    }
}
