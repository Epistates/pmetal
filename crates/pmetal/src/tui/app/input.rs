//! Keyboard, mouse, and paste dispatch for the PMetal TUI.

use std::time::Instant;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};

use super::{App, Pending};
use crate::tui::modal::{Modal, ModalAction};
use crate::tui::mouse::{
    DragState, HitTarget, ModalBtn, PaneId, ScrollTarget, TableTarget, copy_clipboard,
    scroll_offset_from_pointer,
};
use crate::tui::palette::build_palette_items;
use crate::tui::tabs::{DatasetOp, InferenceFocus, JobSelection, Tab};
use crate::tui::widgets::FormAction;

fn ctrl(key: &KeyEvent, c: char) -> bool {
    key.code == KeyCode::Char(c) && key.modifiers.contains(KeyModifiers::CONTROL)
}

const PAGE: usize = 10;

impl App {
    /// Whether the keyboard is typing into something (suppressing single-letter globals).
    pub(crate) fn captures_text(&self) -> bool {
        match self.active_tab {
            Tab::Models => self.models.searching,
            Tab::Datasets => self
                .datasets
                .op_form
                .as_ref()
                .is_some_and(|(_, form)| form.is_editing() || form.filtering),
            Tab::Inference => self.inference.input_focused(),
            tab => self
                .forms
                .get(tab)
                .is_some_and(|form| form.panel().form.is_editing() || form.panel().form.filtering),
        }
    }

    /// Whether a form field (on a form tab or Datasets operation form) has an
    /// unfinished inline edit open.
    pub(crate) fn has_active_field_edit(&self) -> bool {
        match self.active_tab {
            Tab::Datasets => self
                .datasets
                .op_form
                .as_ref()
                .is_some_and(|(_, form)| form.is_editing()),
            tab => self
                .forms
                .get(tab)
                .is_some_and(|form| form.panel().form.is_editing()),
        }
    }

    /// Move to another tab, cancelling any half-open edit cleanly.
    pub(crate) fn switch_tab(&mut self, tab: Tab) {
        if tab == self.active_tab {
            return;
        }
        if let Some(form) = self.forms.get_mut(self.active_tab) {
            form.panel_mut().form.cancel_edit();
        }
        if self.active_tab == Tab::Datasets
            && let Some((_, form)) = self.datasets.op_form.as_mut()
        {
            form.cancel_edit();
        }
        self.hits.end_drag();
        self.models.searching = false;
        self.active_tab = tab;
    }

    fn open_command_palette(&mut self) {
        let active_profile = self
            .forms
            .get(self.active_tab)
            .and_then(|f| f.panel().form.model_profile().cloned());
        let has_running = self
            .forms
            .get(self.active_tab)
            .is_some_and(|f| f.panel().is_running());
        let items = build_palette_items(
            self.active_tab,
            active_profile.as_ref(),
            &self.models.models,
            has_running,
        );
        self.push_overlay(Modal::command_palette(items));
    }

    fn open_recipe_picker(&mut self, tab: Tab) {
        let Some(kind) = tab.job_kind() else {
            self.notify("No built-in recipes for this tab");
            return;
        };
        let profile = self
            .forms
            .get(tab)
            .and_then(|f| f.panel().form.model_profile());
        let recipes = pmetal_core::recipes::recipes_for_profile(kind, profile);
        self.push_overlay(Modal::recipe_picker(tab, recipes));
    }

    /// Handle a key press.
    pub(crate) fn handle_key(&mut self, key: KeyEvent) {
        if self.stopping {
            return;
        }

        if let Some(modal) = self.modal_stack.last_mut() {
            let is_progress = matches!(modal, Modal::Progress { .. });
            if let Some(action) = modal.handle_key(key) {
                self.modal_stack.pop();
                if is_progress && matches!(action, ModalAction::None) {
                    self.cancel_hf_search();
                }
                self.handle_modal_action(action);
            }
            return;
        }

        if ctrl(&key, 'c') {
            self.interrupt();
            return;
        }

        match key.code {
            KeyCode::Tab => {
                self.switch_tab(self.active_tab.next());
                return;
            }
            KeyCode::BackTab => {
                self.switch_tab(self.active_tab.prev());
                return;
            }
            KeyCode::Right | KeyCode::Left if key.modifiers.contains(KeyModifiers::SHIFT) => {
                let to = if key.code == KeyCode::Right {
                    self.active_tab.next()
                } else {
                    self.active_tab.prev()
                };
                self.switch_tab(to);
                return;
            }
            KeyCode::F(2) => {
                self.mouse_wanted = !self.mouse_wanted;
                self.notify(if self.mouse_wanted {
                    "Mouse capture on"
                } else {
                    "Mouse capture off: select text with the mouse"
                });
                return;
            }
            KeyCode::Char(c @ '1'..='9')
                if key
                    .modifiers
                    .intersects(KeyModifiers::ALT | KeyModifiers::CONTROL) =>
            {
                if let Some(&tab) = Tab::ALL.get((c as u8 - b'1') as usize) {
                    self.switch_tab(tab);
                }
                return;
            }
            KeyCode::Char('p')
                if key.modifiers.contains(KeyModifiers::CONTROL)
                    && self.active_tab != Tab::Inference =>
            {
                self.open_command_palette();
                return;
            }
            _ => {}
        }

        if !self.captures_text() {
            match key.code {
                KeyCode::Char('q') if self.active_tab != Tab::Inference => {
                    self.request_quit();
                    return;
                }
                KeyCode::Char('?') => {
                    self.modal_stack.push(Modal::help(self.active_tab));
                    return;
                }
                KeyCode::Char('T') if self.active_tab != Tab::Inference => {
                    self.push_overlay(Modal::theme_picker(self.theme_id));
                    return;
                }
                KeyCode::Char('[') if self.active_tab != Tab::Inference => {
                    let prev_cat = self.active_tab.category().prev();
                    if let Some(&tab) = prev_cat.tabs().first() {
                        self.switch_tab(tab);
                    }
                    return;
                }
                KeyCode::Char(']') if self.active_tab != Tab::Inference => {
                    let next_cat = self.active_tab.category().next();
                    if let Some(&tab) = next_cat.tabs().first() {
                        self.switch_tab(tab);
                    }
                    return;
                }
                _ => {}
            }
        }

        match self.active_tab {
            Tab::Dashboard => self.dashboard_key(key),
            Tab::Device => {}
            Tab::Models => self.models_key(key),
            Tab::Datasets => self.datasets_key(key),
            Tab::Inference => self.inference_key(key),
            Tab::Jobs => self.jobs_key(key),
            Tab::Cluster => self.cluster_key(key),
            Tab::Plugins => self.plugins_key(key),
            tab => self.form_key(tab, key),
        }
    }

    pub(crate) fn interrupt(&mut self) {
        let tab = self.active_tab;
        if tab == Tab::Datasets
            && let Some((_, form)) = self.datasets.op_form.as_mut()
            && form.is_editing()
        {
            form.cancel_edit();
            return;
        }
        if let Some(form) = self.forms.get_mut(tab) {
            if form.panel().form.is_editing() {
                form.panel_mut().form.cancel_edit();
                return;
            }
            if form.panel().is_running() {
                let title = form.panel().title;
                self.stop_tab_job(tab);
                self.notify(format!("Stopping {title}..."));
                return;
            }
        }
        if tab == Tab::Inference && self.inference.generating {
            self.stop_generation();
            return;
        }
        if tab == Tab::Dashboard
            && let Some(job) = self.dashboard.following().map(str::to_string)
        {
            self.stop_job(&job);
            self.notify("Stopping the run on the monitor...");
            return;
        }
        if tab == Tab::Jobs
            && let Some(job) = self.jobs.selected_live()
            && job.status.is_active()
        {
            let id = job.id.clone();
            self.stop_job(&id);
            self.notify("Stopping the selected job...");
            return;
        }
        self.request_quit();
    }

    fn dashboard_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Left => self.dashboard.move_cursor(-1),
            KeyCode::Right => self.dashboard.move_cursor(1),
            KeyCode::End | KeyCode::Esc => self.dashboard.live(),
            KeyCode::Char('+' | '=') => self.dashboard.zoom(false),
            KeyCode::Char('-') => self.dashboard.zoom(true),
            KeyCode::Char('g') => self.dashboard.diagnostics = !self.dashboard.diagnostics,
            KeyCode::Char('p') => self.dashboard.toggle_pause(),
            KeyCode::Char('r') => self.dashboard.reset(),
            _ => {}
        }
    }

    fn models_key(&mut self, key: KeyEvent) {
        if self.models.searching {
            match key.code {
                KeyCode::Esc => {
                    self.models.searching = false;
                    self.models.search_query.clear();
                    self.models.search_changed();
                }
                KeyCode::Enter => self.models.searching = false,
                KeyCode::Backspace => {
                    self.models.search_query.pop();
                    self.models.search_changed();
                }
                KeyCode::Down => self.models.next_row(),
                KeyCode::Up => self.models.prev_row(),
                KeyCode::Char(c) if !key.modifiers.contains(KeyModifiers::CONTROL) => {
                    self.models.search_query.push(c);
                    self.models.search_changed();
                }
                _ => {}
            }
            return;
        }
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => self.models.next_row(),
            KeyCode::Up | KeyCode::Char('k') => self.models.prev_row(),
            KeyCode::Char('/') => self.models.searching = true,
            KeyCode::Esc if !self.models.search_query.is_empty() => {
                self.models.search_query.clear();
                self.models.search_changed();
            }
            KeyCode::Char('R') => self.rescan_models(),
            KeyCode::Char('d') => {
                self.pending = Some(Pending::DownloadModel);
                self.modal_stack.push(Modal::text_input(
                    "Download Model",
                    "Model ID (e.g. Qwen/Qwen3-0.6B):",
                ));
            }
            KeyCode::Char('a') => {
                self.pending = Some(Pending::AddModelDir);
                self.modal_stack.push(Modal::text_input(
                    "Add Model Directory",
                    "Path to directory containing models:",
                ));
            }
            KeyCode::Char('S') => {
                self.pending = Some(Pending::HfSearch);
                self.modal_stack.push(Modal::text_input(
                    "Search HuggingFace Hub",
                    "Search query (e.g. 'qwen3 0.6B', 'llama 8b'):",
                ));
            }
            KeyCode::Char('t') => self.train_selected_model(),
            KeyCode::Char('s') => self.distill_selected_model(),
            KeyCode::Char('i') => self.chat_with_selected_model(),
            KeyCode::Char('f') => self.fuse_selected_model(),
            KeyCode::Char('v') => self.verify_selected_model(),
            _ => {}
        }
    }

    fn datasets_key(&mut self, key: KeyEvent) {
        if let Some((_, form)) = self.datasets.op_form.as_mut() {
            if form.is_editing() {
                match key.code {
                    KeyCode::Enter => {
                        form.confirm_edit();
                    }
                    KeyCode::Esc => form.cancel_edit(),
                    _ => form.handle_edit_key(key),
                }
                return;
            }
            if form.filtering {
                form.handle_filter_key(key);
                return;
            }
            match key.code {
                KeyCode::Esc => {
                    if !form.filter_query.is_empty() {
                        form.clear_filter();
                    } else {
                        self.datasets.close_op();
                    }
                }
                KeyCode::Down | KeyCode::Char('j') => form.next_param(),
                KeyCode::Up | KeyCode::Char('k') => form.prev_param(),
                KeyCode::Left => form.cycle_back(),
                KeyCode::Right => {
                    if form.current().is_some_and(|f| f.is_cycleable()) {
                        form.handle_enter();
                    }
                }
                KeyCode::Char('/') => form.start_filter(),
                KeyCode::Enter => {
                    form.handle_enter();
                }
                KeyCode::Char('S') => self.run_active_dataset_op(),
                _ => {}
            }
            return;
        }
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => self.datasets.next_row(),
            KeyCode::Up | KeyCode::Char('k') => self.datasets.prev_row(),
            KeyCode::Char('R') => self.rescan_datasets(),
            KeyCode::Char('a') => {
                self.pending = Some(Pending::AddDatasetDir);
                self.modal_stack.push(Modal::text_input(
                    "Add Dataset Directory",
                    "Path to directory containing datasets:",
                ));
            }
            KeyCode::Char('p') => {
                if !self.datasets.open_op(DatasetOp::Preview) {
                    self.notify("Select a dataset first");
                }
            }
            KeyCode::Char('f') => {
                if !self.datasets.open_op(DatasetOp::Filter) {
                    self.notify("Select a dataset first");
                }
            }
            KeyCode::Char('s') => {
                if !self.datasets.open_op(DatasetOp::Split) {
                    self.notify("Select a dataset first");
                }
            }
            KeyCode::Char('t') => {
                if !self.datasets.open_op(DatasetOp::Template) {
                    self.notify("Select a dataset first");
                }
            }
            KeyCode::Char('F') => self.run_dataset_formats(),
            KeyCode::Char('c') => self.convert_selected_dataset(),
            KeyCode::Char('I') => self.analyze_selected_dataset(),
            KeyCode::Char('V') => self.validate_selected_dataset(),
            _ => {}
        }
    }

    fn jobs_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Down | KeyCode::Char('j') => self.jobs.next_row(),
            KeyCode::Up | KeyCode::Char('k') => self.jobs.prev_row(),
            KeyCode::Char('R') => self.rescan_history(),
            KeyCode::PageDown => self.jobs.scroll_log_down(PAGE),
            KeyCode::PageUp => self.jobs.scroll_log_up(PAGE),
            KeyCode::End => self.jobs.follow_log(),
            KeyCode::Char('x') => {
                if let Some(JobSelection::Live(id)) = self.jobs.selection() {
                    let id = id.to_string();
                    self.stop_job(&id);
                    self.notify("Stopping the selected job...");
                }
            }
            _ => {}
        }
    }

    fn cluster_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('r') => {
                self.cluster.probe_rdma();
                self.notify("RDMA capabilities probed");
            }
            KeyCode::Char('s') => {
                self.run_cluster_report(
                    vec!["status".into(), "--no-discovery".into()],
                    "Cluster Status",
                );
            }
            KeyCode::Char('p') => {
                let entries = self.model_picker_entries(|m| !m.is_adapter());
                if entries.is_empty() {
                    self.run_cluster_report(
                        vec![
                            "preview".into(),
                            "--layers".into(),
                            "32".into(),
                            "--weight-gb".into(),
                            "16".into(),
                        ],
                        "Cluster Preview (32L · 16 GiB ref)",
                    );
                } else {
                    self.pending = Some(Pending::ClusterPreviewModel);
                    self.modal_stack.push(Modal::model_picker(entries));
                }
            }
            KeyCode::Char('u') => self.switch_tab(Tab::ClusterUp),
            KeyCode::PageDown | KeyCode::Char('j') => self.cluster.scroll_down(3),
            KeyCode::PageUp | KeyCode::Char('k') => self.cluster.scroll_up(3),
            _ => {}
        }
    }

    fn plugins_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('d') => self.run_doctor_report(),
            KeyCode::Char('y') => {
                let snippet = crate::tui::tabs::MCP_SNIPPET.to_string();
                tokio::task::spawn_blocking(move || copy_clipboard(&snippet));
                self.notify("Copied MCP JSON snippet");
            }
            KeyCode::Char('R') => {
                self.plugins.refresh();
                self.notify("Refreshed plugins & MCP configs");
            }
            KeyCode::PageDown | KeyCode::Char('j') => self.plugins.scroll_down(3),
            KeyCode::PageUp | KeyCode::Char('k') => self.plugins.scroll_up(3),
            _ => {}
        }
    }

    fn open_chat_setting_modal(&mut self, setting: crate::tui::tabs::InferenceSetting) {
        use crate::tui::tabs::InferenceSetting as S;
        let (title, prompt, prefill) = match setting {
            S::StopTokens => (
                "Extra Stop Tokens",
                "Comma-separated token IDs (empty to clear):",
                self.inference.spec.stop_token.join(","),
            ),
            S::IsqImatrix => (
                "ISQ Calibration IMatrix",
                "Path to GGUF imatrix file (empty to clear):",
                self.inference.spec.isq_imatrix.clone().unwrap_or_default(),
            ),
            S::LoopLayers => (
                "Looped Depth Layers",
                "START-END:PASSES[@THRESHOLD] or adapter path (empty to clear):",
                self.inference.spec.loop_layers.clone().unwrap_or_default(),
            ),
            _ => return,
        };
        let mut modal = Modal::text_input(title, prompt);
        if !prefill.is_empty() {
            modal.paste(&prefill);
        }
        self.push_prompt(modal, Pending::EditChatSetting(setting));
    }

    fn inference_key(&mut self, key: KeyEvent) {
        match key.code {
            KeyCode::Char('q') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.request_quit();
            }
            KeyCode::Char('p') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.pending = Some(Pending::InferenceModel);
                let entries = self.model_picker_entries(|m| {
                    pmetal_core::profile_matches_accepts(&m.profile, Some("any_chat"))
                });
                self.modal_stack.push(Modal::model_picker(entries));
            }
            KeyCode::Char('s') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.inference.toggle_settings_focus();
            }
            KeyCode::Char('h') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.inference.toggle_sidebar();
            }
            KeyCode::Char('b') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                if self.inference.focus == InferenceFocus::Browse {
                    self.inference.exit_browse_mode();
                } else {
                    self.inference.enter_browse_mode();
                }
            }
            KeyCode::Char('l') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                self.inference.clear_chat();
                self.notify("Chat cleared");
            }
            KeyCode::Char('e') if key.modifiers.contains(KeyModifiers::CONTROL) => {
                let mut modal =
                    Modal::text_input("System Prompt", "Enter system prompt (empty to clear):");
                if let Some(sys) = self.inference.spec.system.as_deref() {
                    modal.paste(sys);
                }
                self.push_prompt(modal, Pending::EditSystemPrompt);
            }
            KeyCode::PageUp => self.inference.scroll_up(),
            KeyCode::PageDown => self.inference.scroll_down(),

            KeyCode::Up | KeyCode::Char('k') if self.inference.focus == InferenceFocus::Browse => {
                self.inference.prev_message();
            }
            KeyCode::Down | KeyCode::Char('j')
                if self.inference.focus == InferenceFocus::Browse =>
            {
                self.inference.next_message();
            }
            KeyCode::Char('y') if self.inference.focus == InferenceFocus::Browse => {
                if let Some(text) = self.inference.yank_selected() {
                    tokio::task::spawn_blocking(move || copy_clipboard(&text));
                    self.notify("Copied");
                }
            }
            KeyCode::Esc if self.inference.focus == InferenceFocus::Browse => {
                self.inference.exit_browse_mode();
            }

            KeyCode::Up if self.inference.settings_focused() => self.inference.prev_setting(),
            KeyCode::Down if self.inference.settings_focused() => self.inference.next_setting(),
            KeyCode::Enter
                if self.inference.settings_focused()
                    && self.inference.selected_setting().is_text_modal() =>
            {
                let setting = self.inference.selected_setting();
                self.open_chat_setting_modal(setting);
            }
            KeyCode::Char('+') | KeyCode::Char('=') | KeyCode::Right
                if self.inference.settings_focused() =>
            {
                self.inference.increment_setting();
            }
            KeyCode::Char('-') | KeyCode::Left if self.inference.settings_focused() => {
                self.inference.decrement_setting();
            }
            KeyCode::Char('d') | KeyCode::Delete if self.inference.settings_focused() => {
                self.inference.reset_setting();
            }
            KeyCode::Esc if self.inference.settings_focused() => {
                self.inference.toggle_settings_focus();
            }

            KeyCode::Esc if self.inference.generating => self.stop_generation(),
            KeyCode::Enter if self.inference.input_focused() => self.submit_inference(),
            KeyCode::Backspace if self.inference.input_focused() => self.inference.delete_char(),
            KeyCode::Left if self.inference.input_focused() => self.inference.move_cursor_left(),
            KeyCode::Right if self.inference.input_focused() => self.inference.move_cursor_right(),
            KeyCode::Up if self.inference.input_focused() => self.inference.scroll_up(),
            KeyCode::Down if self.inference.input_focused() => self.inference.scroll_down(),
            KeyCode::Char(c)
                if self.inference.input_focused()
                    && !key
                        .modifiers
                        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT) =>
            {
                self.inference.insert_char(c);
            }
            _ => {}
        }
    }

    fn sync_manual_model_profile(&mut self, tab: Tab, label: &str) {
        if !Self::is_primary_field(tab, label) {
            return;
        }
        let value = self
            .forms
            .get(tab)
            .map(|f| f.panel().form.value(label))
            .unwrap_or_default();
        let profile = self.resolve_profile_for_value(&value);
        if let Some(form) = self.forms.get_mut(tab) {
            form.panel_mut().form.set_model_profile(profile);
        }
    }

    fn activate_form_enter(&mut self, tab: Tab) {
        let Some(form) = self.forms.get_mut(tab) else {
            return;
        };
        let label = form
            .panel()
            .form
            .current()
            .map(|f| f.label.clone())
            .unwrap_or_default();
        match form.panel_mut().form.handle_enter() {
            Some(FormAction::OpenModelPicker { field_label }) => {
                self.open_model_picker(tab, field_label);
            }
            Some(FormAction::OpenDatasetPicker { field_label }) => {
                self.open_dataset_picker(tab, field_label);
            }
            Some(FormAction::StartEdit) => {}
            None => form.field_changed(&label),
        }
    }

    fn form_key(&mut self, tab: Tab, key: KeyEvent) {
        let (is_editing, is_filtering) = match self.forms.get(tab) {
            Some(f) => (f.panel().form.is_editing(), f.panel().form.filtering),
            None => return,
        };

        if is_editing {
            let mut confirmed_label = None;
            if let Some(form) = self.forms.get_mut(tab) {
                match key.code {
                    KeyCode::Enter => {
                        let label = form
                            .panel()
                            .form
                            .current()
                            .map(|f| f.label.clone())
                            .unwrap_or_default();
                        if form.panel_mut().form.confirm_edit() {
                            form.field_changed(&label);
                            confirmed_label = Some(label);
                        }
                    }
                    KeyCode::Esc => form.panel_mut().form.cancel_edit(),
                    _ => form.panel_mut().form.handle_edit_key(key),
                }
            }
            if let Some(label) = confirmed_label {
                self.sync_manual_model_profile(tab, &label);
            }
            return;
        }

        if is_filtering {
            if let Some(form) = self.forms.get_mut(tab) {
                form.panel_mut().form.handle_filter_key(key);
            }
            return;
        }

        match key.code {
            KeyCode::Down | KeyCode::Char('j') => {
                if let Some(f) = self.forms.get_mut(tab) {
                    f.panel_mut().form.next_param();
                }
            }
            KeyCode::Up | KeyCode::Char('k') => {
                if let Some(f) = self.forms.get_mut(tab) {
                    f.panel_mut().form.prev_param();
                }
            }
            KeyCode::Char('/') => {
                if let Some(f) = self.forms.get_mut(tab) {
                    f.panel_mut().form.start_filter();
                }
            }
            KeyCode::Esc => {
                if let Some(f) = self.forms.get_mut(tab)
                    && !f.panel().form.filter_query.is_empty()
                {
                    f.panel_mut().form.clear_filter();
                }
            }
            KeyCode::Char('P') => self.open_recipe_picker(tab),
            KeyCode::Left => {
                if let Some(form) = self.forms.get_mut(tab) {
                    let label = form.panel().form.current().map(|f| f.label.clone());
                    form.panel_mut().form.cycle_back();
                    if let Some(label) = label {
                        form.field_changed(&label);
                    }
                }
            }
            KeyCode::Right => {
                if let Some(form) = self.forms.get_mut(tab)
                    && let Some(field) = form.panel().form.current().filter(|f| f.is_cycleable())
                {
                    let label = field.label.clone();
                    form.panel_mut().form.handle_enter();
                    form.field_changed(&label);
                }
            }
            KeyCode::Enter => self.activate_form_enter(tab),
            KeyCode::Char('S') => self.start_prompt(tab),
            KeyCode::Char('x') => {
                if let Some(form) = self.forms.get(tab) {
                    if form.panel().is_running() {
                        let title = form.panel().title;
                        self.stop_tab_job(tab);
                        self.notify(format!("Stopping {title}..."));
                    } else {
                        self.notify("Nothing is running here");
                    }
                }
            }
            KeyCode::Char('L') if is_training_tab(tab) => self.open_learning_rate_modal(tab),
            KeyCode::Char('C') if is_training_tab(tab) => self.save_checkpoint(tab),
            KeyCode::PageUp => {
                if let Some(f) = self.forms.get_mut(tab) {
                    f.panel_mut().log.scroll_up(PAGE);
                }
            }
            KeyCode::PageDown => {
                if let Some(f) = self.forms.get_mut(tab) {
                    f.panel_mut().log.scroll_down(PAGE);
                }
            }
            KeyCode::End => {
                if let Some(f) = self.forms.get_mut(tab) {
                    f.panel_mut().log.follow();
                }
            }
            _ => {}
        }
    }

    pub(crate) fn open_model_picker(&mut self, tab: Tab, field: String) {
        let accepts = self.forms.get(tab).and_then(|f| {
            f.panel()
                .form
                .fields
                .iter()
                .find(|item| item.label == field)
                .and_then(|item| item.accepts)
        });
        self.pending = Some(Pending::PickModel { tab, field });
        let entries = self
            .model_picker_entries(|m| pmetal_core::profile_matches_accepts(&m.profile, accepts));
        self.modal_stack.push(Modal::model_picker(entries));
    }

    pub(crate) fn open_dataset_picker(&mut self, tab: Tab, field: String) {
        self.pending = Some(Pending::PickDataset { tab, field });
        let entries = self.dataset_picker_entries();
        self.modal_stack.push(Modal::dataset_picker(entries));
    }

    fn train_selected_model(&mut self) {
        let Some(model) = self.models.selected_model().cloned() else {
            return;
        };
        if model.profile.category == pmetal_core::ModelCategory::Refused
            || model.profile.unsupported_reason.is_some()
        {
            let reason = model
                .profile
                .unsupported_reason
                .unwrap_or_else(|| format!("{} is not supported in PMetal.", model.profile.family));
            self.modal_stack
                .push(Modal::error("Unsupported Model", reason));
            return;
        }
        match model.profile.category {
            pmetal_core::ModelCategory::Tts
                if matches!(
                    model.profile.capabilities.tts_variant,
                    Some(pmetal_core::TtsVariant::Qwen3Base)
                ) =>
            {
                self.route_model_to_tab(Tab::TrainTts, "Base Model", &model);
                self.open_dataset_picker(Tab::TrainTts, "Dataset".to_string());
            }
            pmetal_core::ModelCategory::Asr
                if matches!(
                    model.profile.capabilities.asr_variant,
                    Some(pmetal_core::AsrVariant::Qwen3Asr)
                ) =>
            {
                self.route_model_to_tab(Tab::TrainAsr, "Transcription Model", &model);
                self.open_dataset_picker(Tab::TrainAsr, "Dataset".to_string());
            }
            pmetal_core::ModelCategory::Embedding => {
                self.route_model_to_tab(Tab::EmbedTrain, "Model", &model);
                self.open_dataset_picker(Tab::EmbedTrain, "Dataset".to_string());
            }
            pmetal_core::ModelCategory::DiffusionLm => {
                self.route_model_to_tab(Tab::TrainDiffusion, "Model", &model);
                self.open_dataset_picker(Tab::TrainDiffusion, "Dataset".to_string());
            }
            _ if pmetal_core::profile_matches_accepts(&model.profile, Some("causal_or_vlm")) => {
                self.route_model_to_tab(Tab::Training, "Model", &model);
                self.open_dataset_picker(Tab::Training, "Dataset".to_string());
            }
            _ => {
                self.modal_stack.push(Modal::error(
                    "Training Not Available",
                    format!(
                        "{} ({}) is a {} model without a fine-tuning trainer.",
                        model.id, model.profile.family, model.profile.family
                    ),
                ));
            }
        }
    }

    fn distill_selected_model(&mut self) {
        let Some(model) = self.models.selected_model().cloned() else {
            return;
        };
        if !pmetal_core::profile_matches_accepts(&model.profile, Some("causal_or_vlm")) {
            let reason = model.profile.unsupported_reason.unwrap_or_else(|| {
                format!(
                    "{} ({}) is not a causal LLM/VLM suitable for distillation.",
                    model.id, model.profile.family
                )
            });
            self.modal_stack
                .push(Modal::error("Not Distillable", reason));
            return;
        }
        self.route_model_to_tab(Tab::Distillation, "Student", &model);
        self.open_dataset_picker(Tab::Distillation, "Dataset".to_string());
    }

    pub(crate) fn handle_mouse(&mut self, mouse: MouseEvent) {
        if self.stopping {
            return;
        }
        match mouse.kind {
            MouseEventKind::Down(MouseButton::Right) => {
                self.hits.end_drag();
                if self.modal_stack.is_empty() {
                    if self.captures_text() && self.active_tab != Tab::Inference {
                        return;
                    }
                    self.modal_stack.push(Modal::help(self.active_tab));
                } else {
                    self.handle_key(KeyEvent::from(KeyCode::Esc));
                }
            }
            MouseEventKind::ScrollLeft | MouseEventKind::ScrollRight
                if self.modal_stack.is_empty() && mouse.row < 2 =>
            {
                self.handle_mouse_wheel(
                    mouse.column,
                    mouse.row,
                    mouse.kind == MouseEventKind::ScrollRight,
                );
            }
            MouseEventKind::Moved => self.hits.set_hover(mouse.column, mouse.row),
            MouseEventKind::Up(MouseButton::Left) => self.hits.end_drag(),
            MouseEventKind::Drag(MouseButton::Left) => {
                self.handle_mouse_drag(mouse.column, mouse.row);
            }
            MouseEventKind::Down(MouseButton::Left) => {
                self.handle_mouse_click(mouse.column, mouse.row);
            }
            MouseEventKind::ScrollUp => self.handle_mouse_wheel(mouse.column, mouse.row, false),
            MouseEventKind::ScrollDown => self.handle_mouse_wheel(mouse.column, mouse.row, true),
            _ => {}
        }
    }

    fn handle_mouse_drag(&mut self, col: u16, row: u16) {
        if !self.modal_stack.is_empty()
            && !matches!(
                self.hits.active_drag,
                Some(DragState::Scrollbar {
                    target: ScrollTarget::Report(PaneId::ModalBody) | ScrollTarget::ModalList,
                    ..
                })
            )
        {
            self.hits.end_drag();
            return;
        }
        let Some(drag) = self.hits.active_drag.clone() else {
            return;
        };
        match drag {
            DragState::Trace { area, range } => {
                let i = crate::tui::widgets::trace::sample_at(area, col, range.len());
                self.dashboard.pin(range.start + i);
            }
            DragState::Divider {
                id,
                vertical,
                bounds,
            } => {
                self.splits.apply_drag(id, bounds, col, row, vertical);
            }
            DragState::Scrollbar {
                target,
                area,
                max_scroll,
                ..
            } => {
                let offset = scroll_offset_from_pointer(area, row, max_scroll);
                self.apply_scrollbar_offset(target, offset, max_scroll);
            }
        }
    }

    fn report_for(&self, id: PaneId) -> Option<&crate::tui::widgets::report::Report> {
        Some(match id {
            PaneId::ModalBody => self.modal_stack.last()?.report()?,
            PaneId::ModelsDetail => &self.models.detail,
            PaneId::DatasetsDetail => &self.datasets.detail,
            PaneId::ClusterStatus => &self.cluster.status,
            PaneId::ClusterPreview => &self.cluster.report,
            PaneId::PluginsList => &self.plugins.list,
            PaneId::PluginsConfig => &self.plugins.configs,
            PaneId::PluginsDetail => &self.plugins.report,
            _ => return None,
        })
    }

    fn log_offset(&mut self, pane: PaneId, back: usize) {
        if pane == PaneId::JobsDetail {
            self.jobs.follow_log();
            self.jobs.scroll_log_up(back);
        } else if let Some(form) = self.forms.get_mut(self.active_tab) {
            let log = &mut form.panel_mut().log;
            log.follow();
            log.scroll_up(back);
        }
    }

    fn apply_scrollbar_offset(&mut self, target: ScrollTarget, offset: usize, max: usize) {
        match target {
            ScrollTarget::ModalList => {
                if let Some(dialog) = self.modal_stack.last_mut() {
                    dialog.handle_mouse_row(offset, false);
                }
            }
            ScrollTarget::Log(pane) => self.log_offset(pane, max.saturating_sub(offset)),
            ScrollTarget::Report(id) => {
                if let Some(report) = self.report_for(id) {
                    report.set(offset)
                }
            }
            ScrollTarget::ModelsTable => self.models.scroll_to_offset(offset),
            ScrollTarget::DatasetsTable => {
                if self.datasets.op_form.is_none() {
                    self.datasets.scroll_to_offset(offset)
                }
            }
            ScrollTarget::JobsTable => self.jobs.scroll_to_offset(offset),
            ScrollTarget::FormList => {
                if self.active_tab == Tab::Datasets
                    && let Some((_, form)) = self.datasets.op_form.as_mut()
                {
                    form.set_scroll_offset(offset);
                } else if let Some(form) = self.forms.get_mut(self.active_tab) {
                    form.panel_mut().form.set_scroll_offset(offset);
                }
            }
            ScrollTarget::ChatMessages => self.inference.set_scroll_offset(offset),
            ScrollTarget::ChatSettings => self.inference.set_settings_scroll(offset),
        }
    }

    fn handle_mouse_click(&mut self, col: u16, row: u16) {
        self.hits.set_hover(col, row);
        let editing_field = self.modal_stack.is_empty() && self.has_active_field_edit();
        let modal_scroll = matches!(
            self.hits.target_at(col, row),
            Some(HitTarget::Scrollbar {
                target: ScrollTarget::Report(PaneId::ModalBody) | ScrollTarget::ModalList,
                ..
            })
        );
        let blocked_drag = editing_field
            && matches!(
                self.hits.target_at(col, row),
                Some(HitTarget::Scrollbar {
                    target: ScrollTarget::FormList | ScrollTarget::DatasetsTable,
                    ..
                })
            );
        if !blocked_drag
            && (self.modal_stack.is_empty() || modal_scroll)
            && self.hits.start_drag(col, row, self.content_area)
        {
            if let Some(DragState::Scrollbar {
                target,
                area,
                max_scroll,
                ..
            }) = self.hits.active_drag.clone()
            {
                let offset = scroll_offset_from_pointer(area, row, max_scroll);
                self.apply_scrollbar_offset(target, offset, max_scroll);
            }
            return;
        }
        let Some((target, is_double)) = self.hits.register_click(col, row, Instant::now()) else {
            return;
        };

        if !self.modal_stack.is_empty() {
            match target {
                HitTarget::Caret(i) => {
                    if let Some(Modal::TextInput { value, cursor, .. }) =
                        self.modal_stack.last_mut()
                        && value.is_char_boundary(i)
                    {
                        *cursor = i;
                    }
                }
                HitTarget::ModalKey(key) => {
                    if matches!(self.modal_stack.last(), Some(Modal::Help { .. })) {
                        self.modal_stack.pop();
                    }
                    self.handle_key(key);
                }
                HitTarget::ModalBackdrop | HitTarget::ModalButton(ModalBtn::Close) => {
                    let is_progress =
                        matches!(self.modal_stack.last(), Some(Modal::Progress { .. }));
                    self.modal_stack.pop();
                    if is_progress {
                        self.cancel_hf_search();
                    }
                    self.handle_modal_action(ModalAction::None);
                }
                HitTarget::ModalButton(ModalBtn::Yes) => {
                    self.modal_stack.pop();
                    self.handle_modal_action(ModalAction::Confirmed);
                }
                HitTarget::ModalButton(ModalBtn::No) => {
                    self.modal_stack.pop();
                    self.handle_modal_action(ModalAction::None);
                }
                HitTarget::ModalRow(idx) => {
                    let action = self
                        .modal_stack
                        .last_mut()
                        .and_then(|m| m.handle_mouse_row(idx, is_double));
                    if let Some(act) = action {
                        self.modal_stack.pop();
                        self.handle_modal_action(act);
                    }
                }
                _ => {}
            }
            return;
        }

        if editing_field {
            match target {
                HitTarget::Caret(i) => match self.active_tab {
                    Tab::Datasets => {
                        if let Some((_, form)) = self.datasets.op_form.as_mut() {
                            form.move_to(i);
                        }
                    }
                    tab => {
                        if let Some(form) = self.forms.get_mut(tab) {
                            form.panel_mut().form.move_to(i);
                        }
                    }
                },
                HitTarget::Key(key) if matches!(key.code, KeyCode::Enter | KeyCode::Esc) => {
                    self.handle_key(key);
                }
                _ => {}
            }
            return;
        }

        match target {
            HitTarget::FollowLog(pane) => self.log_offset(pane, 0),
            HitTarget::Trace(area) => {
                if is_double {
                    self.dashboard.live();
                } else {
                    self.hits.active_drag = Some(DragState::Trace {
                        area,
                        range: self.dashboard.visible(),
                    });
                    self.handle_mouse_drag(col, row);
                }
            }
            HitTarget::Key(key) => self.handle_key(key),
            HitTarget::Category(cat) => {
                if self.active_tab.category() != cat
                    && let Some(&first) = cat.tabs().first()
                {
                    self.switch_tab(first);
                }
            }
            HitTarget::Tab(tab) => self.switch_tab(tab),
            HitTarget::PaletteButton => self.open_command_palette(),
            HitTarget::ThemeButton => self.push_overlay(Modal::theme_picker(self.theme_id)),
            HitTarget::RunningBadge => self.switch_tab(Tab::Jobs),
            HitTarget::Help => self.modal_stack.push(Modal::help(self.active_tab)),
            HitTarget::FormRow(idx) => {
                if self.captures_text() {
                    return;
                }
                if self.active_tab == Tab::Datasets
                    && let Some((_, form)) = self.datasets.op_form.as_mut()
                {
                    if form.select_field_index(idx) && is_double {
                        form.handle_enter();
                    }
                } else if let Some(form) = self.forms.get_mut(self.active_tab)
                    && form.panel_mut().form.select_field_index(idx)
                    && is_double
                {
                    self.activate_form_enter(self.active_tab);
                }
            }
            HitTarget::TableRow { table, row } => match table {
                TableTarget::Models => {
                    self.models.select_row(row);
                    if is_double {
                        self.chat_with_selected_model();
                    }
                }
                TableTarget::Datasets => {
                    if self.datasets.op_form.is_none() {
                        self.datasets.select_row(row);
                        if is_double {
                            self.datasets.open_op(DatasetOp::Preview);
                        }
                    }
                }
                TableTarget::Jobs => self.jobs.select_row(row),
            },
            HitTarget::ChatSetting(idx) => {
                self.inference.select_setting(idx);
                if is_double {
                    let s = self.inference.selected_setting();
                    if s.is_text_modal() {
                        self.open_chat_setting_modal(s);
                    } else {
                        self.inference.increment_setting();
                    }
                }
            }
            HitTarget::Caret(i) => match self.active_tab {
                Tab::Inference => self.inference.move_to(i),
                Tab::Datasets => {
                    if let Some((_, form)) = self.datasets.op_form.as_mut() {
                        form.move_to(i)
                    }
                }
                tab => {
                    if let Some(form) = self.forms.get_mut(tab) {
                        form.panel_mut().form.move_to(i)
                    }
                }
            },
            HitTarget::ChatInput => {
                self.inference.focus = InferenceFocus::Input;
                self.inference.selected_message = None;
            }
            HitTarget::ChatMessage(idx) => {
                self.inference.focus = InferenceFocus::Browse;
                self.inference.selected_message = Some(idx);
                if is_double && let Some(text) = self.inference.yank_selected() {
                    tokio::task::spawn_blocking(move || copy_clipboard(&text));
                    self.notify("Copied message");
                }
            }
            HitTarget::Pane(_)
            | HitTarget::Divider { .. }
            | HitTarget::Scrollbar { .. }
            | HitTarget::ModalKey(_)
            | HitTarget::ModalRow(_)
            | HitTarget::ModalButton(_)
            | HitTarget::ModalBackdrop => {}
        }
    }

    fn handle_mouse_wheel(&mut self, col: u16, row: u16, down: bool) {
        if let Some(modal) = self.modal_stack.last_mut() {
            modal.handle_mouse_scroll(down);
            return;
        }
        if self.has_active_field_edit() {
            if matches!(self.hits.pane_at(col, row), Some(PaneId::FormLog))
                && let Some(form) = self.forms.get_mut(self.active_tab)
            {
                if down {
                    form.panel_mut().log.scroll_down(3);
                } else {
                    form.panel_mut().log.scroll_up(3);
                }
            }
            return;
        }
        if row < 2 {
            let tab = if row == 0 {
                let cat = self.active_tab.category();
                if down { cat.next() } else { cat.prev() }.tabs()[0]
            } else if down {
                self.active_tab.next()
            } else {
                self.active_tab.prev()
            };
            self.switch_tab(tab);
            return;
        }
        if let Some(HitTarget::Trace(area)) = self.hits.target_at(col, row) {
            self.dashboard.zoom_at(*area, col, down);
            return;
        }
        let pane = self.hits.pane_at(col, row);
        if let Some(report) = pane.and_then(|id| self.report_for(id)) {
            report.scroll(if down { 3 } else { -3 });
            return;
        }
        match pane {
            Some(PaneId::FormList) if self.captures_text() => {}
            Some(PaneId::ModelsTable) if down => self.models.next_row(),
            Some(PaneId::ModelsTable) => self.models.prev_row(),
            Some(PaneId::DatasetsTable) if self.datasets.op_form.is_some() => {}
            Some(PaneId::DatasetsTable) if down => self.datasets.next_row(),
            Some(PaneId::DatasetsTable) => self.datasets.prev_row(),
            Some(PaneId::JobsTable) if down => self.jobs.next_row(),
            Some(PaneId::JobsTable) => self.jobs.prev_row(),
            Some(PaneId::JobsDetail) if down => self.jobs.scroll_log_down(3),
            Some(PaneId::JobsDetail) => self.jobs.scroll_log_up(3),
            Some(PaneId::FormLog) => {
                if let Some(form) = self.forms.get_mut(self.active_tab) {
                    if down {
                        form.panel_mut().log.scroll_down(3);
                    } else {
                        form.panel_mut().log.scroll_up(3);
                    }
                }
            }
            Some(PaneId::FormList) => {
                if self.active_tab == Tab::Datasets
                    && let Some((_, form)) = self.datasets.op_form.as_mut()
                {
                    if down {
                        form.next_param();
                    } else {
                        form.prev_param();
                    }
                } else if let Some(form) = self.forms.get_mut(self.active_tab) {
                    if down {
                        form.panel_mut().form.next_param();
                    } else {
                        form.panel_mut().form.prev_param();
                    }
                }
            }
            Some(PaneId::ChatSettings) if down => self.inference.next_setting(),
            Some(PaneId::ChatSettings) => self.inference.prev_setting(),
            Some(PaneId::ChatMessages) if down => self.inference.scroll_down(),
            Some(PaneId::ChatMessages) => self.inference.scroll_up(),
            _ => self.scroll_active(down),
        }
    }

    fn scroll_active(&mut self, down: bool) {
        if self.captures_text() && self.active_tab != Tab::Inference {
            return;
        }
        match self.active_tab {
            Tab::Models if down => self.models.next_row(),
            Tab::Models => self.models.prev_row(),
            Tab::Datasets if self.datasets.op_form.is_some() => {}
            Tab::Datasets if down => self.datasets.next_row(),
            Tab::Datasets => self.datasets.prev_row(),
            Tab::Jobs if down => self.jobs.next_row(),
            Tab::Jobs => self.jobs.prev_row(),
            Tab::Inference if down => self.inference.scroll_down(),
            Tab::Inference => self.inference.scroll_up(),
            Tab::Cluster if down => self.cluster.scroll_down(3),
            Tab::Cluster => self.cluster.scroll_up(3),
            Tab::Plugins if down => self.plugins.scroll_down(3),
            Tab::Plugins => self.plugins.scroll_up(3),
            tab => {
                if let Some(form) = self.forms.get_mut(tab) {
                    if down {
                        form.panel_mut().form.next_param();
                    } else {
                        form.panel_mut().form.prev_param();
                    }
                }
            }
        }
    }

    pub(crate) fn handle_paste(&mut self, text: &str) {
        if let Some(modal) = self.modal_stack.last_mut() {
            modal.paste(text);
            return;
        }
        match self.active_tab {
            Tab::Models if self.models.searching => {
                self.models
                    .search_query
                    .extend(text.chars().filter(|c| !c.is_control()));
                self.models.search_changed();
            }
            Tab::Datasets => {
                if let Some((_, form)) = self.datasets.op_form.as_mut() {
                    form.paste(text);
                }
            }
            Tab::Inference if self.inference.input_focused() => self.inference.paste(text),
            tab => {
                if let Some(form) = self.forms.get_mut(tab) {
                    form.panel_mut().form.paste(text);
                }
            }
        }
    }
}

fn is_training_tab(tab: Tab) -> bool {
    matches!(
        tab,
        Tab::Training
            | Tab::Distillation
            | Tab::Grpo
            | Tab::Rlkd
            | Tab::Pretrain
            | Tab::Preference
            | Tab::EmbedTrain
            | Tab::TrainMtp
            | Tab::TrainDraft
            | Tab::TrainDiffusion
            | Tab::TrainTts
            | Tab::TrainAsr
    )
}
