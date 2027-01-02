//! Modal dialog system for the PMetal TUI.
//!
//! Provides overlay dialogs for confirmations, text input, model/dataset
//! selection, and error display. Modals are rendered on top of the active
//! tab content and capture all key events while open.

use crossterm::event::{KeyCode, KeyEvent};
use pmetal_core::recipes::JobRecipe;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Cell, Clear, HighlightSpacing, List, ListItem, ListState, Paragraph, Row,
    StatefulWidget, Table, TableState, Widget, Wrap,
};

use crate::tui::modal_extras::{
    publish_list_rows, render_command_palette, render_recipe_picker, render_theme_picker,
};
use crate::tui::mouse::{HitTarget, ModalBtn, PaneId, publish};
use crate::tui::palette::{PaletteItem, PaletteTarget, filter_palette_items};
use crate::tui::tabs::Tab;
use crate::tui::theme::{ThemeId, theme};
use crate::tui::widgets::report::Report;

/// Actions that a modal can produce when dismissed.
#[derive(Debug, Clone)]
pub enum ModalAction {
    /// No action (cancelled/closed).
    None,
    /// User confirmed (for Confirm dialogs).
    Confirmed,
    /// User selected a model by ID.
    SelectModel(String),
    /// User selected a dataset by path.
    SelectDataset(String),
    /// User submitted text input.
    TextSubmitted(String),
    /// User wants to download a model from HF search results.
    HfDownload(String),
    /// User picked a Command Palette item.
    PaletteSelected(PaletteTarget),
    /// User confirmed a theme in the live-preview theme picker.
    SelectTheme(ThemeId),
    /// User applied a canonical recipe preset to a form tab.
    ApplyRecipe { tab: Tab, recipe_id: String },
}

/// A modal dialog.
pub enum Modal {
    /// Confirmation dialog with yes/no.
    Confirm {
        title: String,
        lines: Vec<String>,
        selected: bool, // true = Yes, false = No
        report: Report,
    },
    /// Text input dialog.
    TextInput {
        title: String,
        prompt: String,
        value: String,
        cursor: usize,
    },
    /// Model picker (list of cached models).
    ModelPicker {
        models: Vec<PickerEntry>,
        table_state: TableState,
        search: String,
        searching: bool,
    },
    /// Dataset picker (list of local datasets) with optional `/` search filter.
    DatasetPicker {
        datasets: Vec<PickerEntry>,
        list_state: ListState,
        /// Current search string (filtered on every key while `searching`).
        search: String,
        /// Whether the user has activated search mode with `/`.
        searching: bool,
    },
    /// Error display.
    Error {
        title: String,
        message: String,
        report: Report,
    },
    /// Informational report display.
    Info {
        title: String,
        message: String,
        report: Report,
    },
    /// Progress indicator for ongoing operations.
    Progress {
        title: String,
        message: String,
        progress: f64,
    },
    /// HuggingFace Hub search results.
    HfSearch {
        entries: Vec<HfSearchEntry>,
        table_state: TableState,
    },
    /// Contextual help overlay showing global + per-tab keybindings.
    Help { tab: Tab, scroll: usize },
    /// Fuzzy Command Palette: tabs, smart-routed models, global actions, and recipes.
    CommandPalette {
        items: Vec<PaletteItem>,
        list_state: ListState,
        search: String,
    },
    /// Live-preview Theme Picker (`T` or header Theme button).
    ThemePicker {
        selected: ThemeId,
        original: ThemeId,
        list_state: ListState,
    },
    /// Active-form recipe/preset picker (`P`).
    RecipePicker {
        tab: Tab,
        recipes: Vec<JobRecipe>,
        list_state: ListState,
    },
}

/// An entry in the HF search results modal.
#[derive(Debug, Clone)]
pub struct HfSearchEntry {
    /// Model ID (e.g., "Qwen/Qwen3-0.6B").
    pub model_id: String,
    /// Formatted parameter count (e.g., "0.6B").
    pub params: String,
    /// Formatted download count (e.g., "1.2M").
    pub downloads: String,
    /// Formatted memory requirement (e.g., "1.8 GB").
    pub memory: String,
    /// Fit level on this device.
    pub fit_level: pmetal_hub::FitLevel,
    /// Estimated tokens per second.
    pub estimated_tps: String,
}

/// A simple entry for picker modals.
#[derive(Debug, Clone)]
pub struct PickerEntry {
    pub id: String,
    pub detail: String,
    pub path: String,
}

impl Modal {
    // --- Constructors ---

    /// A yes/no question whose Enter means yes.
    pub fn confirm(title: impl Into<String>, lines: Vec<String>) -> Self {
        Modal::Confirm {
            report: Report::default(),
            title: title.into(),
            lines,
            selected: true,
        }
    }

    /// A yes/no question whose Enter means no: for what stops work.
    pub fn confirm_no(title: impl Into<String>, lines: Vec<String>) -> Self {
        Modal::Confirm {
            report: Report::default(),
            title: title.into(),
            lines,
            selected: false,
        }
    }

    pub fn text_input(title: impl Into<String>, prompt: impl Into<String>) -> Self {
        Modal::TextInput {
            title: title.into(),
            prompt: prompt.into(),
            value: String::new(),
            cursor: 0,
        }
    }

    pub fn model_picker(models: Vec<PickerEntry>) -> Self {
        let mut state = TableState::default();
        if !models.is_empty() {
            state.select(Some(0));
        }
        Modal::ModelPicker {
            models,
            table_state: state,
            search: String::new(),
            searching: false,
        }
    }

    pub fn dataset_picker(datasets: Vec<PickerEntry>) -> Self {
        let mut state = ListState::default();
        if !datasets.is_empty() {
            state.select(Some(0));
        }
        Modal::DatasetPicker {
            datasets,
            list_state: state,
            search: String::new(),
            searching: false,
        }
    }

    pub fn help(tab: Tab) -> Self {
        Modal::Help { tab, scroll: 0 }
    }

    pub fn command_palette(items: Vec<PaletteItem>) -> Self {
        let mut state = ListState::default();
        if !items.is_empty() {
            state.select(Some(0));
        }
        Modal::CommandPalette {
            items,
            list_state: state,
            search: String::new(),
        }
    }

    pub fn theme_picker(current: ThemeId) -> Self {
        let idx = ThemeId::ALL.iter().position(|&t| t == current).unwrap_or(0);
        let mut state = ListState::default();
        state.select(Some(idx));
        Modal::ThemePicker {
            selected: current,
            original: current,
            list_state: state,
        }
    }

    pub fn recipe_picker(tab: Tab, recipes: Vec<JobRecipe>) -> Self {
        let mut state = ListState::default();
        if !recipes.is_empty() {
            state.select(Some(0));
        }
        Modal::RecipePicker {
            tab,
            recipes,
            list_state: state,
        }
    }

    /// Theme currently highlighted in a live-preview `ThemePicker`, if open.
    pub fn preview_theme(&self) -> Option<ThemeId> {
        match self {
            Modal::ThemePicker { selected, .. } => Some(*selected),
            _ => None,
        }
    }

    /// Handle a mouse click on a rendered `ModalRow(row)`.
    pub fn handle_mouse_row(&mut self, row: usize, double: bool) -> Option<ModalAction> {
        match self {
            Modal::ModelPicker {
                models,
                table_state,
                search,
                ..
            } => {
                let filtered = filtered_models(models, search);
                if row < filtered.len() {
                    table_state.select(Some(row));
                    if double {
                        return Some(ModalAction::SelectModel(filtered[row].id.clone()));
                    }
                }
                None
            }
            Modal::DatasetPicker {
                datasets,
                list_state,
                search,
                ..
            } => {
                let filtered = filtered_datasets(datasets, search);
                if row < filtered.len() {
                    list_state.select(Some(row));
                    if double {
                        return Some(ModalAction::SelectDataset(filtered[row].path.clone()));
                    }
                }
                None
            }
            Modal::CommandPalette {
                items,
                list_state,
                search,
            } => {
                let filtered = filter_palette_items(items, search);
                if row < filtered.len() {
                    list_state.select(Some(row));
                    if double {
                        return Some(ModalAction::PaletteSelected(filtered[row].target.clone()));
                    }
                }
                None
            }
            Modal::ThemePicker {
                selected,
                list_state,
                ..
            } => {
                if let Some(&id) = ThemeId::ALL.get(row) {
                    *selected = id;
                    list_state.select(Some(row));
                    if double {
                        return Some(ModalAction::SelectTheme(id));
                    }
                }
                None
            }
            Modal::RecipePicker {
                tab,
                recipes,
                list_state,
            } => {
                if let Some(r) = recipes.get(row) {
                    list_state.select(Some(row));
                    if double {
                        return Some(ModalAction::ApplyRecipe {
                            tab: *tab,
                            recipe_id: r.id.clone(),
                        });
                    }
                }
                None
            }
            Modal::HfSearch {
                entries,
                table_state,
            } => {
                if let Some(e) = entries.get(row) {
                    table_state.select(Some(row));
                    if double {
                        return Some(ModalAction::HfDownload(e.model_id.clone()));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// Scroll the active modal's list/body via mouse wheel.
    pub fn handle_mouse_scroll(&mut self, down: bool) {
        let step_key = if down { KeyCode::Down } else { KeyCode::Up };
        let _ = self.handle_key(KeyEvent::new(
            step_key,
            crossterm::event::KeyModifiers::NONE,
        ));
    }

    pub fn error(title: impl Into<String>, message: impl Into<String>) -> Self {
        Modal::Error {
            report: Report::default(),
            title: title.into(),
            message: message.into(),
        }
    }

    pub fn info(title: impl Into<String>, message: impl Into<String>) -> Self {
        Modal::Info {
            report: Report::default(),
            title: title.into(),
            message: message.into(),
        }
    }

    pub fn progress(title: impl Into<String>, message: impl Into<String>) -> Self {
        Modal::Progress {
            title: title.into(),
            message: message.into(),
            progress: 0.0,
        }
    }

    pub fn hf_search(entries: Vec<HfSearchEntry>) -> Self {
        let mut state = TableState::default();
        if !entries.is_empty() {
            state.select(Some(0));
        }
        Modal::HfSearch {
            entries,
            table_state: state,
        }
    }

    pub fn report(&self) -> Option<&Report> {
        match self {
            Self::Confirm { report, .. }
            | Self::Error { report, .. }
            | Self::Info { report, .. } => Some(report),
            _ => None,
        }
    }
    // --- Event Handling ---

    /// Handle a key event. Returns `Some(action)` if the modal should be dismissed.
    pub fn handle_key(&mut self, key: KeyEvent) -> Option<ModalAction> {
        if let Some(report) = self.report() {
            match key.code {
                KeyCode::Up | KeyCode::Char('k') => report.scroll(-1),
                KeyCode::Down | KeyCode::Char('j') => report.scroll(1),
                KeyCode::PageDown => report.scroll(8),
                KeyCode::PageUp => report.scroll(-8),
                KeyCode::Home => report.reset(),
                KeyCode::End => report.set(usize::MAX),
                _ => return self.handle_dialog_key(key),
            }
            return None;
        }
        self.handle_dialog_key(key)
    }
    fn handle_dialog_key(&mut self, key: KeyEvent) -> Option<ModalAction> {
        match self {
            Modal::Confirm { selected, .. } => match key.code {
                KeyCode::Left | KeyCode::Char('h') => {
                    *selected = true;
                    None
                }
                KeyCode::Right | KeyCode::Char('l') => {
                    *selected = false;
                    None
                }
                KeyCode::Char('y') | KeyCode::Char('Y') => Some(ModalAction::Confirmed),
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => Some(ModalAction::None),
                KeyCode::Enter => {
                    if *selected {
                        Some(ModalAction::Confirmed)
                    } else {
                        Some(ModalAction::None)
                    }
                }
                _ => None,
            },

            Modal::TextInput { value, cursor, .. } => match key.code {
                KeyCode::Char('c')
                    if key
                        .modifiers
                        .contains(crossterm::event::KeyModifiers::CONTROL) =>
                {
                    Some(ModalAction::None)
                }
                KeyCode::Char(c)
                    if !key.modifiers.intersects(
                        crossterm::event::KeyModifiers::CONTROL
                            | crossterm::event::KeyModifiers::ALT,
                    ) =>
                {
                    value.insert(*cursor, c);
                    *cursor += c.len_utf8();
                    None
                }
                KeyCode::Backspace => {
                    if *cursor > 0 {
                        let prev = value[..*cursor]
                            .chars()
                            .last()
                            .map(|c| c.len_utf8())
                            .unwrap_or(0);
                        *cursor -= prev;
                        value.remove(*cursor);
                    }
                    None
                }
                KeyCode::Left => {
                    if *cursor > 0 {
                        let prev = value[..*cursor]
                            .chars()
                            .last()
                            .map(|c| c.len_utf8())
                            .unwrap_or(0);
                        *cursor -= prev;
                    }
                    None
                }
                KeyCode::Right => {
                    if *cursor < value.len() {
                        let next = value[*cursor..]
                            .chars()
                            .next()
                            .map(|c| c.len_utf8())
                            .unwrap_or(0);
                        *cursor += next;
                    }
                    None
                }
                KeyCode::Enter => {
                    if !value.trim().is_empty() {
                        Some(ModalAction::TextSubmitted(value.clone()))
                    } else {
                        None
                    }
                }
                KeyCode::Esc => Some(ModalAction::None),
                _ => None,
            },

            Modal::ModelPicker {
                models,
                table_state,
                search,
                searching,
            } => match key.code {
                KeyCode::Char('/') if !*searching => {
                    *searching = true;
                    None
                }
                KeyCode::Char(c) if *searching => {
                    search.push(c);
                    // Always reset to 0 on new character — the filtered set
                    // may have shrunk and the previous index could be past the end.
                    table_state.select(Some(0));
                    None
                }
                KeyCode::Backspace if *searching => {
                    search.pop();
                    // After removing a character the filtered list may grow;
                    // clamp the selection to the new last item if it overshot.
                    let filtered = filtered_models(models, search);
                    let max_idx = filtered.len().saturating_sub(1);
                    if let Some(i) = table_state.selected() {
                        if i > max_idx {
                            table_state.select(Some(max_idx));
                        }
                    }
                    None
                }
                KeyCode::Esc if *searching => {
                    *searching = false;
                    search.clear();
                    // Restore selection to 0 (the full list is restored).
                    if !models.is_empty() {
                        table_state.select(Some(0));
                    }
                    None
                }
                KeyCode::Esc => Some(ModalAction::None),
                KeyCode::Down | KeyCode::Char('j') => {
                    let filtered = filtered_models(models, search);
                    let count = filtered.len();
                    if count > 0 {
                        let i = table_state.selected().map_or(0, |i| (i + 1) % count);
                        table_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    let filtered = filtered_models(models, search);
                    let count = filtered.len();
                    if count > 0 {
                        let i = table_state
                            .selected()
                            .map_or(0, |i| (i + count - 1) % count);
                        table_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Enter => {
                    let filtered = filtered_models(models, search);
                    if let Some(idx) = table_state.selected() {
                        if let Some(entry) = filtered.get(idx) {
                            return Some(ModalAction::SelectModel(entry.id.clone()));
                        }
                    }
                    None
                }
                _ => None,
            },

            Modal::DatasetPicker {
                datasets,
                list_state,
                search,
                searching,
            } => match key.code {
                KeyCode::Char('/') if !*searching => {
                    *searching = true;
                    None
                }
                KeyCode::Char(c) if *searching => {
                    search.push(c);
                    // Filtered list may shrink — reset to first visible item.
                    list_state.select(Some(0));
                    None
                }
                KeyCode::Backspace if *searching => {
                    search.pop();
                    // Filtered list may grow — clamp to last item if overshot.
                    let filtered = filtered_datasets(datasets, search);
                    let max_idx = filtered.len().saturating_sub(1);
                    if let Some(i) = list_state.selected() {
                        if i > max_idx {
                            list_state.select(Some(max_idx));
                        }
                    }
                    None
                }
                KeyCode::Esc if *searching => {
                    *searching = false;
                    search.clear();
                    // Restore selection to 0 (full list restored).
                    if !datasets.is_empty() {
                        list_state.select(Some(0));
                    }
                    None
                }
                KeyCode::Esc => Some(ModalAction::None),
                KeyCode::Down | KeyCode::Char('j') => {
                    let filtered = filtered_datasets(datasets, search);
                    let count = filtered.len();
                    if count > 0 {
                        let i = list_state.selected().map_or(0, |i| (i + 1) % count);
                        list_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    let filtered = filtered_datasets(datasets, search);
                    let count = filtered.len();
                    if count > 0 {
                        let i = list_state.selected().map_or(0, |i| (i + count - 1) % count);
                        list_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Enter => {
                    let filtered = filtered_datasets(datasets, search);
                    if let Some(idx) = list_state.selected() {
                        if let Some(entry) = filtered.get(idx) {
                            return Some(ModalAction::SelectDataset(entry.path.clone()));
                        }
                    }
                    None
                }
                _ => None,
            },

            Modal::Error { .. } | Modal::Info { .. } => match key.code {
                KeyCode::Enter | KeyCode::Esc | KeyCode::Char('q') => Some(ModalAction::None),
                _ => None,
            },

            Modal::Progress { .. } => match key.code {
                KeyCode::Esc => Some(ModalAction::None),
                _ => None,
            },

            Modal::HfSearch {
                entries,
                table_state,
            } => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => Some(ModalAction::None),
                KeyCode::Down | KeyCode::Char('j') => {
                    let count = entries.len();
                    if count > 0 {
                        let i = table_state.selected().map_or(0, |i| (i + 1) % count);
                        table_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    let count = entries.len();
                    if count > 0 {
                        let i = table_state
                            .selected()
                            .map_or(0, |i| (i + count - 1) % count);
                        table_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Enter | KeyCode::Char('d') => {
                    // Download selected model
                    if let Some(idx) = table_state.selected() {
                        if let Some(entry) = entries.get(idx) {
                            return Some(ModalAction::HfDownload(entry.model_id.clone()));
                        }
                    }
                    None
                }
                _ => None,
            },

            Modal::CommandPalette {
                items,
                list_state,
                search,
            } => match key.code {
                KeyCode::Esc => Some(ModalAction::None),
                KeyCode::Backspace => {
                    search.pop();
                    let max_idx = filter_palette_items(items, search).len().saturating_sub(1);
                    if let Some(i) = list_state.selected()
                        && i > max_idx
                    {
                        list_state.select(Some(max_idx));
                    }
                    None
                }
                KeyCode::Down => {
                    let count = filter_palette_items(items, search).len();
                    if count > 0 {
                        let i = list_state.selected().map_or(0, |i| (i + 1) % count);
                        list_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Up => {
                    let count = filter_palette_items(items, search).len();
                    if count > 0 {
                        let i = list_state.selected().map_or(0, |i| (i + count - 1) % count);
                        list_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Enter => {
                    let filtered = filter_palette_items(items, search);
                    list_state
                        .selected()
                        .and_then(|i| filtered.get(i))
                        .map(|item| ModalAction::PaletteSelected(item.target.clone()))
                }
                KeyCode::Char(c)
                    if !key
                        .modifiers
                        .intersects(crossterm::event::KeyModifiers::CONTROL) =>
                {
                    search.push(c);
                    list_state.select(Some(0));
                    None
                }
                _ => None,
            },

            Modal::ThemePicker {
                selected,
                original,
                list_state,
            } => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => {
                    *selected = *original;
                    Some(ModalAction::None)
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    *selected = selected.next();
                    let idx = ThemeId::ALL
                        .iter()
                        .position(|&t| t == *selected)
                        .unwrap_or(0);
                    list_state.select(Some(idx));
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    *selected = selected.prev();
                    let idx = ThemeId::ALL
                        .iter()
                        .position(|&t| t == *selected)
                        .unwrap_or(0);
                    list_state.select(Some(idx));
                    None
                }
                KeyCode::Enter => Some(ModalAction::SelectTheme(*selected)),
                _ => None,
            },

            Modal::RecipePicker {
                tab,
                recipes,
                list_state,
            } => match key.code {
                KeyCode::Esc | KeyCode::Char('q') => Some(ModalAction::None),
                KeyCode::Down | KeyCode::Char('j') => {
                    if !recipes.is_empty() {
                        let i = list_state.selected().map_or(0, |i| (i + 1) % recipes.len());
                        list_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    if !recipes.is_empty() {
                        let i = list_state
                            .selected()
                            .map_or(0, |i| (i + recipes.len() - 1) % recipes.len());
                        list_state.select(Some(i));
                    }
                    None
                }
                KeyCode::Enter => list_state.selected().and_then(|i| recipes.get(i)).map(|r| {
                    ModalAction::ApplyRecipe {
                        tab: *tab,
                        recipe_id: r.id.clone(),
                    }
                }),
                _ => None,
            },

            Modal::Help { scroll, .. } => match key.code {
                KeyCode::Esc | KeyCode::Enter | KeyCode::Char('q') | KeyCode::Char('?') => {
                    Some(ModalAction::None)
                }
                KeyCode::Down | KeyCode::Char('j') => {
                    *scroll = scroll.saturating_add(1);
                    None
                }
                KeyCode::Up | KeyCode::Char('k') => {
                    *scroll = scroll.saturating_sub(1);
                    None
                }
                KeyCode::PageDown => {
                    *scroll = scroll.saturating_add(8);
                    None
                }
                KeyCode::PageUp => {
                    *scroll = scroll.saturating_sub(8);
                    None
                }
                _ => None,
            },
        }
    }

    /// Pasted text goes into text input or active modal search filters.
    pub fn paste(&mut self, text: &str) {
        let append_clean = |target: &mut String, mut cursor: Option<&mut usize>| {
            for c in text.chars().filter(|c| !c.is_control()) {
                match cursor.as_deref_mut() {
                    Some(pos) => {
                        target.insert(*pos, c);
                        *pos += c.len_utf8();
                    }
                    None => target.push(c),
                }
            }
        };
        match self {
            Modal::TextInput { value, cursor, .. } => {
                append_clean(value, Some(cursor));
            }
            Modal::ModelPicker {
                table_state,
                search,
                searching,
                ..
            } => {
                *searching = true;
                append_clean(search, None);
                table_state.select(Some(0));
            }
            Modal::DatasetPicker {
                list_state,
                search,
                searching,
                ..
            } => {
                *searching = true;
                append_clean(search, None);
                list_state.select(Some(0));
            }
            Modal::CommandPalette {
                list_state, search, ..
            } => {
                append_clean(search, None);
                list_state.select(Some(0));
            }
            _ => {}
        }
    }

    // --- Rendering ---

    /// Render the modal as an overlay on the given area.
    pub fn render(&mut self, area: Rect, buf: &mut Buffer) {
        let t = theme();
        buf.set_style(area, t.modal_backdrop);
        publish(area, HitTarget::ModalBackdrop);
        let mut popup_area = centered_rect(area, self.width_pct(), self.height_pct());
        let min_height = if matches!(self, Modal::Confirm { .. }) {
            10
        } else {
            7
        };
        if popup_area.height < min_height {
            popup_area.height = min_height.min(area.height);
            popup_area.y = area.y + (area.height - popup_area.height) / 2;
        }

        Clear.render(popup_area, buf);
        publish(
            popup_area,
            HitTarget::Pane(crate::tui::mouse::PaneId::ModalBody),
        );

        match self {
            Modal::Confirm {
                title,
                lines,
                selected,
                report,
            } => render_confirm(popup_area, buf, title, lines, *selected, report),
            Modal::TextInput {
                title,
                prompt,
                value,
                cursor,
            } => render_text_input(popup_area, buf, title, prompt, value, *cursor),
            Modal::ModelPicker {
                models,
                table_state,
                search,
                searching,
            } => render_model_picker(popup_area, buf, models, table_state, search, *searching),
            Modal::DatasetPicker {
                datasets,
                list_state,
                search,
                searching,
            } => render_dataset_picker(popup_area, buf, datasets, list_state, search, *searching),
            Modal::Error {
                title,
                message,
                report,
            } => render_message_modal(popup_area, buf, title, message, report, t.text_error),
            Modal::Info {
                title,
                message,
                report,
            } => render_message_modal(popup_area, buf, title, message, report, t.block_focused),
            Modal::Progress {
                title,
                message,
                progress,
            } => render_progress(popup_area, buf, title, message, *progress),
            Modal::HfSearch {
                entries,
                table_state,
            } => render_hf_search(popup_area, buf, entries, table_state),
            Modal::Help { tab, scroll } => render_help(popup_area, buf, *tab, scroll),
            Modal::CommandPalette {
                items,
                list_state,
                search,
            } => render_command_palette(popup_area, buf, items, list_state, search),
            Modal::ThemePicker {
                selected,
                list_state,
                ..
            } => render_theme_picker(popup_area, buf, *selected, list_state),
            Modal::RecipePicker {
                tab,
                recipes,
                list_state,
            } => render_recipe_picker(popup_area, buf, *tab, recipes, list_state),
        }
        if popup_area.width >= 8 && popup_area.height >= 3 {
            let close = Rect::new(popup_area.right() - 5, popup_area.y, 3, 1);
            Line::styled(
                " × ",
                if crate::tui::mouse::is_hovered(close) {
                    t.hover
                } else {
                    t.chip
                },
            )
            .render(close, buf);
            publish(close, HitTarget::ModalButton(ModalBtn::Close));
            use crate::tui::widgets::controls::strip;
            let key = |label| {
                HitTarget::ModalKey(crate::tui::keys::pointer_key(label).expect("dialog shortcut"))
            };
            let actions: &[(&str, HitTarget)] = match self {
                Modal::TextInput { .. } => {
                    &[("Enter Apply", key("Enter")), ("Esc Cancel", key("Esc"))]
                }
                Modal::ModelPicker {
                    searching: false, ..
                }
                | Modal::DatasetPicker {
                    searching: false, ..
                } => &[
                    ("Enter Select", key("Enter")),
                    ("/ Filter", key("/")),
                    ("Esc Cancel", key("Esc")),
                ],
                Modal::HfSearch { .. } => {
                    &[("Enter Download", key("Enter")), ("Esc Cancel", key("Esc"))]
                }
                Modal::CommandPalette { .. }
                | Modal::ThemePicker { .. }
                | Modal::RecipePicker { .. }
                | Modal::ModelPicker { .. }
                | Modal::DatasetPicker { .. } => {
                    &[("Enter Select", key("Enter")), ("Esc Back", key("Esc"))]
                }
                _ => &[],
            };
            if !actions.is_empty() {
                let bottom = Rect::new(
                    popup_area.x + 1,
                    popup_area.bottom() - 2,
                    popup_area.width - 2,
                    1,
                );
                Clear.render(bottom, buf);
                strip(bottom, buf, actions);
            }
        }
    }

    fn width_pct(&self) -> u16 {
        match self {
            Modal::Confirm { .. } => 78,
            Modal::Error { .. } | Modal::Info { .. } | Modal::Progress { .. } => 50,
            Modal::TextInput { .. } => 60,
            Modal::ModelPicker { .. }
            | Modal::DatasetPicker { .. }
            | Modal::RecipePicker { .. } => 70,
            Modal::CommandPalette { .. } => 76,
            Modal::ThemePicker { .. } => 62,
            Modal::HfSearch { .. } => 85,
            Modal::Help { .. } => 65,
        }
    }

    fn height_pct(&self) -> u16 {
        match self {
            Modal::Confirm { lines, .. } if lines.len() > 3 => 70,
            Modal::Confirm { .. } => 40,
            Modal::TextInput { .. } => 20,
            Modal::Error { .. } | Modal::Info { .. } | Modal::Progress { .. } => 25,
            Modal::ModelPicker { .. }
            | Modal::DatasetPicker { .. }
            | Modal::RecipePicker { .. } => 60,
            Modal::CommandPalette { .. } => 72,
            Modal::ThemePicker { .. } => 72,
            Modal::HfSearch { .. } => 70,
            Modal::Help { .. } => 75,
        }
    }
}

// --- Render helpers ---

fn render_confirm(
    area: Rect,
    buf: &mut Buffer,
    title: &str,
    lines: &[String],
    selected: bool,
    report: &Report,
) {
    let block = Block::default()
        .title(format!(" {title} "))
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    let [content_area, _, button_area] = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(inner);

    // Message lines
    let msg_lines: Vec<Line<'_>> = lines
        .iter()
        .map(|l| Line::from(Span::styled(l.as_str(), theme().text)))
        .collect();
    report.draw(msg_lines, content_area, buf, PaneId::ModalBody);

    // Buttons
    let yes_style = if selected {
        theme().table_selected
    } else {
        theme().text_dim
    };
    let no_style = if !selected {
        theme().table_selected
    } else {
        theme().text_dim
    };

    let yes_rect = Rect::new(button_area.x.saturating_add(6), button_area.y, 9, 1);
    let no_rect = Rect::new(yes_rect.right().saturating_add(4), button_area.y, 8, 1);
    Line::from(Span::styled("  [Y]es  ", yes_style)).render(yes_rect, buf);
    Line::from(Span::styled("  [N]o  ", no_style)).render(no_rect, buf);
    publish(yes_rect, HitTarget::ModalButton(ModalBtn::Yes));
    publish(no_rect, HitTarget::ModalButton(ModalBtn::No));
}

fn render_text_input(
    area: Rect,
    buf: &mut Buffer,
    title: &str,
    prompt: &str,
    value: &str,
    cursor: usize,
) {
    let block = Block::default()
        .title(format!(" {title} "))
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    let [prompt_area, input_area, help_area] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(3),
        Constraint::Fill(1),
    ])
    .areas(inner);

    Line::from(Span::styled(prompt, theme().text_dim)).render(prompt_area, buf);

    let input_block = Block::default()
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);
    let entry = input_block.inner(input_area);
    input_block.render(input_area, buf);
    crate::tui::widgets::controls::editor(entry, buf, value, cursor);

    Line::from(Span::styled(
        "Enter to confirm, Esc to cancel",
        theme().text_muted,
    ))
    .render(help_area, buf);
}

fn render_model_picker(
    area: Rect,
    buf: &mut Buffer,
    models: &[PickerEntry],
    table_state: &mut TableState,
    search: &str,
    searching: bool,
) {
    let title = if searching {
        format!(" Select Model [/{search}] ")
    } else {
        " Select Model ".to_string()
    };
    let block = Block::default()
        .title(title)
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);

    let filtered = filtered_models(models, search);

    if filtered.is_empty() {
        Paragraph::new(if models.is_empty() {
            "\n  No cached models. Download one first."
        } else {
            "\n  No models match search."
        })
        .style(theme().text_muted)
        .block(block)
        .render(area, buf);
        return;
    }

    let inner = block.inner(area);
    block.render(area, buf);

    let [table_area, help_area] =
        Layout::vertical([Constraint::Fill(1), Constraint::Length(1)]).areas(inner);

    let header = Row::new(vec!["Model ID", "Details"]).style(theme().table_header);
    let rows: Vec<Row<'_>> = filtered
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let style = if i % 2 == 0 {
                theme().table_row
            } else {
                theme().table_row_alt
            };
            Row::new(vec![
                Cell::new(entry.id.clone()),
                Cell::new(entry.detail.clone()),
            ])
            .style(style)
        })
        .collect();

    let table = Table::new(
        rows,
        [Constraint::Percentage(60), Constraint::Percentage(40)],
    )
    .header(header)
    .row_highlight_style(theme().table_selected)
    .highlight_spacing(HighlightSpacing::Always);

    StatefulWidget::render(table, table_area, buf, table_state);
    let body_area = Rect::new(
        table_area.x,
        table_area.y.saturating_add(1),
        table_area.width,
        table_area.height.saturating_sub(1),
    );
    publish_list_rows(
        body_area,
        buf,
        table_state.selected(),
        table_state.offset(),
        filtered.len(),
    );
    Paragraph::new(Line::from(Span::styled(
        " /: filter  j/k: move  Enter: select  Esc: cancel",
        theme().text_muted,
    )))
    .render(help_area, buf);
}

fn filtered_datasets<'a>(datasets: &'a [PickerEntry], search: &str) -> Vec<&'a PickerEntry> {
    if search.is_empty() {
        datasets.iter().collect()
    } else {
        let lower = search.to_lowercase();
        datasets
            .iter()
            .filter(|e| {
                e.id.to_lowercase().contains(&lower) || e.path.to_lowercase().contains(&lower)
            })
            .collect()
    }
}

fn render_dataset_picker(
    area: Rect,
    buf: &mut Buffer,
    datasets: &[PickerEntry],
    list_state: &mut ListState,
    search: &str,
    searching: bool,
) {
    let title = if searching {
        format!(" Select Dataset [/{search}] ")
    } else {
        " Select Dataset ".to_string()
    };
    let block = Block::default()
        .title(title)
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);

    let filtered = filtered_datasets(datasets, search);

    if filtered.is_empty() {
        Paragraph::new(if datasets.is_empty() {
            "\n  No datasets found in ./, ./data/, ./datasets/"
        } else {
            "\n  No datasets match search."
        })
        .style(theme().text_muted)
        .block(block)
        .render(area, buf);
        return;
    }

    let inner = block.inner(area);
    block.render(area, buf);

    let [list_area, help_area] =
        Layout::vertical([Constraint::Fill(1), Constraint::Length(1)]).areas(inner);

    let items: Vec<ListItem<'_>> = filtered
        .iter()
        .map(|ds| {
            ListItem::new(Line::from(vec![
                Span::styled(ds.id.as_str(), theme().kv_value),
                Span::raw("  "),
                Span::styled(ds.detail.as_str(), theme().text_dim),
            ]))
        })
        .collect();

    let list = List::new(items).highlight_style(theme().table_selected);

    StatefulWidget::render(list, list_area, buf, list_state);
    publish_list_rows(
        list_area,
        buf,
        list_state.selected(),
        list_state.offset(),
        filtered.len(),
    );
    Paragraph::new(Line::from(Span::styled(
        " /: filter  j/k: move  Enter: select  Esc: cancel",
        theme().text_muted,
    )))
    .render(help_area, buf);
}

fn render_message_modal(
    area: Rect,
    buf: &mut Buffer,
    title: &str,
    message: &str,
    report: &Report,
    border_style: ratatui::style::Style,
) {
    let block = Block::default()
        .title(format!(" {title} "))
        .title_style(border_style)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(border_style);
    let inner = block.inner(area);
    block.render(area, buf);

    let [msg_area, _, help_area] = Layout::vertical([
        Constraint::Fill(1),
        Constraint::Length(1),
        Constraint::Length(1),
    ])
    .areas(inner);

    report.draw(
        message
            .lines()
            .map(|line| Line::styled(line, theme().text))
            .collect(),
        msg_area,
        buf,
        PaneId::ModalBody,
    );

    Line::from(Span::styled(
        "Press Enter or Esc to close",
        theme().text_muted,
    ))
    .render(help_area, buf);
    publish(help_area, HitTarget::ModalButton(ModalBtn::Close));
}

fn render_progress(area: Rect, buf: &mut Buffer, title: &str, message: &str, progress: f64) {
    let block = Block::default()
        .title(format!(" {title} "))
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    let [msg_area, gauge_area] =
        Layout::vertical([Constraint::Fill(1), Constraint::Length(1)]).areas(inner);

    Paragraph::new(message)
        .style(theme().text)
        .wrap(Wrap { trim: false })
        .render(msg_area, buf);

    if progress > 0.0 {
        let pct = (progress * 100.0) as u16;
        ratatui::widgets::Gauge::default()
            .gauge_style(theme().status_running)
            .ratio(progress.clamp(0.0, 1.0))
            .label(format!("{pct}%"))
            .render(gauge_area, buf);
    } else {
        // Indeterminate activity indicator when the operation does not report
        // byte-level completion ratios (avoids showing a permanently stuck 0%).
        const FRAMES: [&str; 8] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧"];
        let tick = (std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() / 120)
            .unwrap_or(0) as usize)
            % FRAMES.len();
        Line::from(vec![
            Span::styled(format!("{} ", FRAMES[tick]), theme().status_running),
            Span::styled("Working…", theme().text_muted),
        ])
        .render(gauge_area, buf);
    }
}

fn render_hf_search(
    area: Rect,
    buf: &mut Buffer,
    entries: &[HfSearchEntry],
    table_state: &mut TableState,
) {
    let block = Block::default()
        .title(" HuggingFace Hub Search ")
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);

    if entries.is_empty() {
        Paragraph::new("\n  No results found.")
            .style(theme().text_muted)
            .block(block)
            .render(area, buf);
        return;
    }

    let inner = block.inner(area);
    block.render(area, buf);

    let [table_area, help_area] =
        Layout::vertical([Constraint::Fill(1), Constraint::Length(1)]).areas(inner);

    let header = Row::new(vec![
        "Model",
        "Params",
        "Downloads",
        "Memory",
        "Fit",
        "tok/s",
    ])
    .style(theme().table_header)
    .height(1);

    let rows: Vec<Row<'_>> = entries
        .iter()
        .enumerate()
        .map(|(i, entry)| {
            let base_style = if i % 2 == 0 {
                theme().table_row
            } else {
                theme().table_row_alt
            };
            let fit_style = crate::tui::tabs::fit_style(entry.fit_level);
            Row::new(vec![
                Cell::new(entry.model_id.clone()),
                Cell::new(entry.params.clone()),
                Cell::new(entry.downloads.clone()),
                Cell::new(entry.memory.clone()),
                Cell::new(entry.fit_level.label()).style(fit_style),
                Cell::new(entry.estimated_tps.clone()),
            ])
            .style(base_style)
        })
        .collect();

    let table = Table::new(
        rows,
        [
            Constraint::Fill(1),
            Constraint::Length(8),
            Constraint::Length(10),
            Constraint::Length(9),
            Constraint::Length(10),
            Constraint::Length(8),
        ],
    )
    .header(header)
    .row_highlight_style(theme().table_selected)
    .highlight_spacing(HighlightSpacing::Always);

    StatefulWidget::render(table, table_area, buf, table_state);
    let body_area = Rect::new(
        table_area.x,
        table_area.y.saturating_add(1),
        table_area.width,
        table_area.height.saturating_sub(1),
    );
    publish_list_rows(
        body_area,
        buf,
        table_state.selected(),
        table_state.offset(),
        entries.len(),
    );

    Line::from(vec![
        Span::styled("j/k", theme().footer_key),
        Span::styled(" navigate  ", theme().text_muted),
        Span::styled("Enter/d", theme().footer_key),
        Span::styled(" download  ", theme().text_muted),
        Span::styled("Esc", theme().footer_key),
        Span::styled(" close", theme().text_muted),
    ])
    .render(help_area, buf);
}

// --- Helpers ---

fn filtered_models<'a>(models: &'a [PickerEntry], search: &str) -> Vec<&'a PickerEntry> {
    if search.is_empty() {
        models.iter().collect()
    } else {
        let q = search.to_lowercase();
        models
            .iter()
            .filter(|m| m.id.to_lowercase().contains(&q))
            .collect()
    }
}

/// Render the contextual help overlay: the global bindings and the active
/// tab's, from the tables the footer reads too.
fn render_help(area: Rect, buf: &mut Buffer, tab: Tab, scroll: &mut usize) {
    let block = Block::default()
        .title(format!(" Help — {tab} "))
        .title_style(theme().block_title_focused)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block_focused);
    let inner = block.inner(area);
    block.render(area, buf);

    let [body_area, footer_area] =
        Layout::vertical([Constraint::Fill(1), Constraint::Length(1)]).areas(inner);

    let mut lines: Vec<Line<'_>> = Vec::new();
    let section = |title: String| Line::from(Span::styled(title, theme().kv_key));
    let row = |b: &crate::tui::keys::Binding| {
        Line::from(vec![
            Span::styled(format!("  {:<18}", b.keys), theme().footer_key),
            Span::styled(b.help, theme().text),
        ])
    };
    let own = crate::tui::keys::tab_bindings(tab);
    lines.push(section(format!(" {tab} actions")));
    lines.extend(own.iter().map(row));
    lines.push(Line::from(""));
    lines.push(section(" Global".to_string()));
    lines.extend(
        crate::tui::keys::GLOBAL
            .iter()
            .filter(|b| {
                !(tab == Tab::Inference && matches!(b.keys, "q" | "Ctrl+P" | "T" | "[ / ]"))
            })
            .map(row),
    );
    if tab.is_form() {
        lines.push(Line::from(""));
        lines.push(Line::from(Span::styled(
            "  While a field is being edited every key is typed into it: Enter applies,",
            theme().text_dim,
        )));
        lines.push(Line::from(Span::styled(
            "  Esc cancels, Ctrl+U clears, and pasting works.",
            theme().text_dim,
        )));
    }

    let max_scroll = lines.len().saturating_sub(body_area.height as usize);
    *scroll = (*scroll).min(max_scroll);
    let visible: Vec<Line<'_>> = lines
        .into_iter()
        .skip(*scroll)
        .take(body_area.height as usize)
        .collect();
    Paragraph::new(visible).render(body_area, buf);

    for (i, binding) in own.iter().enumerate() {
        let Some(y) = (i + 1).checked_sub(*scroll) else {
            continue;
        };
        if y >= body_area.height as usize {
            continue;
        }
        let rect = Rect::new(body_area.x, body_area.y + y as u16, body_area.width, 1);
        if let Some(key) = crate::tui::keys::pointer_key(binding.keys) {
            if crate::tui::mouse::is_hovered(rect) {
                buf.set_style(rect, theme().hover);
            }
            publish(rect, HitTarget::ModalKey(key));
        } else if let Some((left, right)) = binding.keys.split_once(" / ") {
            for (x, key) in [(2, left), (5 + left.len() as u16, right)] {
                if let Some(event) = crate::tui::keys::pointer_key(key) {
                    let hit = Rect::new(rect.x + x, rect.y, key.len() as u16, 1);
                    if crate::tui::mouse::is_hovered(hit) {
                        buf.set_style(hit, theme().hover);
                    }
                    publish(hit, HitTarget::ModalKey(event));
                }
            }
        }
    }
    publish(footer_area, HitTarget::ModalButton(ModalBtn::Close));
    let hint = if max_scroll > 0 {
        " Click an action · j/k scroll · Esc close"
    } else {
        " Click an action · Esc close"
    };
    Paragraph::new(Line::from(Span::styled(hint, theme().text_muted))).render(footer_area, buf);
}

/// Compute a centered rectangle within `area` at the given percentage.
fn centered_rect(area: Rect, width_pct: u16, height_pct: u16) -> Rect {
    let [_, v_center, _] = Layout::vertical([
        Constraint::Percentage((100 - height_pct) / 2),
        Constraint::Percentage(height_pct),
        Constraint::Percentage((100 - height_pct) / 2),
    ])
    .areas(area);
    let [_, h_center, _] = Layout::horizontal([
        Constraint::Percentage((100 - width_pct) / 2),
        Constraint::Percentage(width_pct),
        Constraint::Percentage((100 - width_pct) / 2),
    ])
    .areas(v_center);
    h_center
}
