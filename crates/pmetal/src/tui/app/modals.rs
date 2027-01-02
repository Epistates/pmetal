//! What the dialogs answer, and the dialogs the app opens for itself.

use super::{App, Pending};
use crate::tui::event::AppMsg;
use crate::tui::modal::{HfSearchEntry, Modal, ModalAction, PickerEntry};
use crate::tui::tabs::{ModelEntry, ModelSource, Pick, Tab};

/// The most a training spec allows a learning rate to be.
fn learning_rate_max() -> f64 {
    use pmetal_core::JobFields;
    pmetal_core::jobs::TrainSpec::field_descriptors()
        .iter()
        .find(|d| d.name == "learning_rate")
        .and_then(|d| match d.kind {
            pmetal_core::FieldKind::Number { max, .. } => Some(max),
            _ => None,
        })
        .unwrap_or(1.0)
}

impl App {
    // ── Quitting ────────────────────────────────────────────────────────

    /// `q` / Ctrl+C with nothing to stop: leave, asking first if jobs are
    /// running, since leaving stops them.
    pub(crate) fn request_quit(&mut self) {
        let running = self.running_jobs();
        if running == 0 {
            self.should_quit = true;
            return;
        }
        self.pending = Some(Pending::Quit);
        let what = if running == 1 {
            "1 job is running.".to_string()
        } else {
            format!("{running} jobs are running.")
        };
        self.modal_stack.push(Modal::confirm_no(
            "Quit?",
            vec![
                what,
                "Quitting stops them (training in progress is lost unless it has".to_string(),
                "saved a checkpoint).".to_string(),
                String::new(),
                "Quit and stop them?".to_string(),
            ],
        ));
    }

    /// Leave without asking: a termination signal has already decided.
    pub(crate) fn begin_quit(&mut self) {
        self.should_quit = true;
    }

    // ── Pickers ─────────────────────────────────────────────────────────

    pub(crate) fn model_picker_entries(
        &self,
        keep: impl Fn(&ModelEntry) -> bool,
    ) -> Vec<PickerEntry> {
        self.models
            .models
            .iter()
            .filter(|m| keep(m))
            .map(|m| {
                let tag = if matches!(m.source, ModelSource::Trained) {
                    " [trained]"
                } else {
                    ""
                };
                let status = if m.profile.category == pmetal_core::ModelCategory::Refused
                    || m.profile.unsupported_reason.is_some()
                {
                    " [UNSUPPORTED]"
                } else {
                    ""
                };
                let family = &m.profile.family;
                let base = m
                    .base_model
                    .as_deref()
                    .map(|b| format!(" (base: {b})"))
                    .unwrap_or_default();
                PickerEntry {
                    id: m.id.clone(),
                    detail: format!("{} | {family}{status}{tag}{base}", m.size_display(),),
                    path: m.path.display().to_string(),
                }
            })
            .collect()
    }

    pub(crate) fn dataset_picker_entries(&self) -> Vec<PickerEntry> {
        self.datasets
            .datasets
            .iter()
            .map(|d| PickerEntry {
                id: d.name.clone(),
                detail: format!(
                    "{} | {}",
                    d.format,
                    d.sample_count
                        .map(|c| format!(
                            "{}{c} samples",
                            if d.sample_count_estimated { "~" } else { "" }
                        ))
                        .unwrap_or_else(|| d.size_display())
                ),
                path: d.path.display().to_string(),
            })
            .collect()
    }

    pub(crate) fn confirm_fuse(&mut self, model: &ModelEntry, base: String) {
        let name = model.path.file_name().unwrap_or_default().to_string_lossy();
        self.pending = Some(Pending::FuseStart);
        self.modal_stack.push(Modal::confirm(
            "Fuse LoRA Adapter",
            vec![
                format!("Adapter:  {}", model.id),
                format!("Base:     {base}"),
                format!("Output:   ./output/{name}--fused"),
                String::new(),
                "This merges the LoRA weights into the base model".to_string(),
                "and saves a complete fused model.".to_string(),
                String::new(),
                "Proceed?".to_string(),
            ],
        ));
    }

    /// Remember the base model of an adapter, here and on disk.
    fn set_base_model(&mut self, adapter_id: &str, base: &str) {
        let base_path = self.models.resolve_path(base);
        if let Some(entry) = self.models.models.iter_mut().find(|m| m.id == adapter_id) {
            entry.base_model = Some(base.to_string());
            crate::tui::tabs::record_base_model(&entry.path, base, &base_path);
        }
    }

    // ── Answers ─────────────────────────────────────────────────────────

    /// Handle a dialog's answer.
    pub(crate) fn handle_modal_action(&mut self, action: ModalAction) {
        let target = self.pending.take();
        let restored = self.pending_backup.pop().flatten();
        match action {
            ModalAction::None => {}
            ModalAction::Confirmed => match target {
                Some(Pending::Start(tab)) => self.start(tab),
                Some(Pending::FuseStart) => self.start_fuse(),
                Some(Pending::Quit) => self.should_quit = true,
                Some(Pending::TestInference(dir)) => self.chat_with_output(&dir),
                _ => {}
            },
            ModalAction::SelectModel(id) => self.model_chosen(target, id),
            ModalAction::SelectDataset(path) => {
                if let Some(Pending::PickDataset { tab, field }) = target {
                    let wants_peek = self
                        .forms
                        .get_mut(tab)
                        .map(|form| {
                            form.on_pick(&field, Pick::Dataset(&path));
                            form.wants_dataset_peek() && field == "Dataset"
                        })
                        .unwrap_or(false);
                    if wants_peek {
                        self.peek_dataset(path);
                    }
                }
            }
            ModalAction::SelectTheme(id) => {
                self.theme_id = id;
                if self.persist_theme {
                    let _ = crate::tui::theme::save_theme_id(id);
                }
                self.notify(format!("Theme: {}", id.name()));
            }
            ModalAction::PaletteSelected(target) => self.execute_palette_target(target),
            ModalAction::ApplyRecipe { tab, recipe_id } => {
                if let Some(kind) = tab.job_kind()
                    && let Some(recipe) = crate::tui::palette::find_recipe(kind, &recipe_id)
                    && let Some(form) = self.forms.get_mut(tab)
                {
                    form.panel_mut().form.apply_recipe(&recipe);
                    self.notify(format!("Applied preset: {}", recipe.name));
                }
            }
            ModalAction::HfDownload(model_id) => self.download_model(&model_id),
            ModalAction::TextSubmitted(text) => self.text_submitted(target, text),
        }
        if self.modal_stack.is_empty() {
            self.pending_backup.clear();
        } else if self.pending.is_none() {
            self.pending = restored;
        }
    }

    fn model_chosen(&mut self, target: Option<Pending>, id: String) {
        match target {
            Some(Pending::PickModel { tab, field }) => {
                let entry = self.models.find(&id).cloned();
                let architecture = entry.as_ref().and_then(|m| m.architecture.clone());
                if let Some(form) = self.forms.get_mut(tab) {
                    form.on_pick(
                        &field,
                        Pick::Model {
                            id: &id,
                            architecture: architecture.as_deref(),
                        },
                    );
                    if is_primary_model_field(tab, &field) {
                        form.panel_mut()
                            .form
                            .set_model_profile(entry.map(|m| m.profile));
                    }
                }
            }
            Some(Pending::InferenceModel) => {
                let model = self.models.find(&id).cloned();
                if let Some(m) = &model {
                    self.inference.load_model_settings(&m.path);
                    self.inference.set_model_profile(Some(m.profile.clone()));
                } else {
                    self.inference.set_model_profile(None);
                }
                let needs_base = model
                    .as_ref()
                    .is_some_and(|m| m.is_adapter() && m.base_model.is_none());
                if needs_base {
                    self.pending = Some(Pending::InferenceBase(id));
                    let entries = self.model_picker_entries(|m| {
                        !m.id.starts_with("trained/")
                            && pmetal_core::profile_matches_accepts(
                                &m.profile,
                                Some("causal_or_vlm"),
                            )
                    });
                    self.modal_stack.push(Modal::model_picker(entries));
                } else {
                    self.inference.model_id = Some(id);
                }
            }
            Some(Pending::InferenceBase(adapter)) => {
                self.set_base_model(&adapter, &id);
                self.inference.model_id = Some(adapter);
            }
            Some(Pending::FuseBase(adapter)) => {
                self.set_base_model(&adapter, &id);
                if let Some(model) = self.models.find(&adapter).cloned() {
                    self.confirm_fuse(&model, id);
                }
            }
            Some(Pending::ClusterPreviewModel) => {
                let target = self
                    .models
                    .find(&id)
                    .map(|m| m.path.display().to_string())
                    .unwrap_or_else(|| id.clone());
                let short = crate::tui::tabs::model_short_name(&id);
                self.run_cluster_report(
                    vec!["preview".into(), "--model".into(), target],
                    &format!("Cluster Preview ({short})"),
                );
            }
            _ => {}
        }
    }

    fn text_submitted(&mut self, target: Option<Pending>, text: String) {
        match target {
            Some(Pending::HfSearch) => self.search_hf(&text),
            Some(Pending::DownloadModel) => self.download_model(text.trim()),
            Some(Pending::AddModelDir) => {
                let path = pmetal_core::paths::expand_home(text.trim());
                if path.is_dir() {
                    if self.models.add_custom_dir(path) {
                        self.rescan_models();
                    }
                } else {
                    self.modal_stack.push(Modal::error(
                        "Invalid Path",
                        format!("'{}' is not a directory.", text.trim()),
                    ));
                }
            }
            Some(Pending::AddDatasetDir) => {
                let path = pmetal_core::paths::expand_home(text.trim());
                if path.is_dir() {
                    if self.datasets.add_custom_dir(path) {
                        self.rescan_datasets();
                    }
                } else {
                    self.modal_stack.push(Modal::error(
                        "Invalid Path",
                        format!("'{}' is not a directory.", text.trim()),
                    ));
                }
            }
            Some(Pending::ConvertDataset) => self.convert_dataset(text.trim()),
            Some(Pending::EditSystemPrompt) => {
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    self.inference.spec.system = None;
                    self.notify("System prompt cleared");
                } else {
                    self.inference.spec.system = Some(trimmed.to_string());
                    self.notify("System prompt updated");
                }
            }
            Some(Pending::EditChatSetting(setting)) => {
                use crate::tui::tabs::InferenceSetting as Setting;
                let trimmed = text.trim();
                match setting {
                    Setting::StopTokens => {
                        self.inference.spec.stop_token = trimmed
                            .split(',')
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string)
                            .collect();
                        self.notify("Stop tokens updated");
                    }
                    Setting::IsqImatrix => {
                        self.inference.spec.isq_imatrix =
                            (!trimmed.is_empty()).then(|| trimmed.to_string());
                        self.notify("ISQ imatrix updated");
                    }
                    Setting::LoopLayers => {
                        self.inference.spec.loop_layers =
                            (!trimmed.is_empty()).then(|| trimmed.to_string());
                        self.notify("Loop layers updated");
                    }
                    _ => {}
                }
            }
            Some(Pending::SetLearningRate(dir)) => {
                let max = learning_rate_max();
                match text.trim().parse::<f64>() {
                    Ok(lr) if lr > 0.0 && lr <= max => self.write_learning_rate(&dir, lr),
                    _ => self.modal_stack.push(Modal::error(
                        "Invalid Learning Rate",
                        format!(
                            "'{}' is not a learning rate: it must be above 0 and at most {max}. Use e.g. 1e-5 or 0.0001.",
                            text.trim(),
                        ),
                    )),
                }
            }
            _ => {}
        }
    }

    /// Chat with what a finished run wrote to `dir`.
    fn chat_with_output(&mut self, dir: &std::path::Path) {
        let found = self.models.models.iter().find(|m| m.path == dir).cloned();
        let id = found.as_ref().map(|m| m.id.clone()).unwrap_or_else(|| {
            format!(
                "trained/{}",
                dir.file_name().unwrap_or_default().to_string_lossy()
            )
        });
        self.inference.load_model_settings(dir);
        self.inference.set_model_profile(found.map(|m| m.profile));
        self.inference.model_id = Some(id);
        self.switch_tab(Tab::Inference);
    }

    // ── Hugging Face search ─────────────────────────────────────────────

    pub(crate) fn search_hf(&mut self, query: &str) {
        let Some(tx) = self.tx.clone() else { return };
        let query = query.trim().to_string();
        // A newer search replaces the one in flight.
        self.cancel_hf_search();
        let cancel = tokio_util::sync::CancellationToken::new();
        self.hf_search_cancel = Some(cancel.clone());
        self.modal_stack.push(Modal::progress(
            "Searching",
            format!("Searching HuggingFace for '{query}'..."),
        ));
        tokio::spawn(async move {
            tokio::select! {
                result = pmetal_hub::search_models(&query, 20, None) => {
                    let msg = match result {
                        Ok(results) => AppMsg::HfSearchResults { results },
                        Err(e) => AppMsg::HfSearchError { message: e.to_string() },
                    };
                    let _ = tx.send(msg).await;
                }
                // Esc closed the dialog: the results are no longer wanted.
                _ = cancel.cancelled() => {}
            }
        });
    }

    pub(crate) fn cancel_hf_search(&mut self) {
        if let Some(cancel) = self.hf_search_cancel.take() {
            cancel.cancel();
        }
    }

    pub(crate) fn show_hf_results(&mut self, results: Vec<pmetal_hub::HfSearchResult>) {
        self.pop_progress();
        // Fit comes from the device's own report, never from a guess at RAM.
        let device = self.models.device_spec.as_ref();
        let entries: Vec<HfSearchEntry> = results
            .iter()
            .map(|r| {
                let params = pmetal_hub::fit::format_params(r.estimated_params_b.unwrap_or(0.0));
                let fit = device.and_then(|dev| r.fit(dev, pmetal_hub::fit::DEFAULT_FIT_CONTEXT));
                let (memory, fit_level, tps) = match fit {
                    Some(fit) => (
                        format!("{:.1}GB", fit.total_required_gb),
                        fit.fit_level,
                        format!("{:.0}", fit.estimated_tps),
                    ),
                    None => (
                        r.safetensors_bytes
                            .map(pmetal_core::format::human_size)
                            .unwrap_or_else(|| "?".to_string()),
                        pmetal_hub::FitLevel::Fits,
                        "-".to_string(),
                    ),
                };
                HfSearchEntry {
                    model_id: r.model_id.clone(),
                    params,
                    downloads: pmetal_hub::search::format_downloads(r.downloads),
                    memory,
                    fit_level,
                    estimated_tps: tps,
                }
            })
            .collect();
        if entries.is_empty() {
            self.modal_stack
                .push(Modal::error("No Results", "No models found."));
        } else {
            self.modal_stack.push(Modal::hf_search(entries));
        }
    }
}

fn is_primary_model_field(tab: Tab, field: &str) -> bool {
    match field {
        "Model"
        | "Speech Model"
        | "Transcription Model"
        | "Target Model"
        | "Policy Model"
        | "Student"
        | "Vocoder"
        | "Tokenizer Model" => true,
        "Base Model" => tab != Tab::Merge,
        _ => false,
    }
}

impl App {
    pub(crate) fn execute_palette_target(&mut self, target: crate::tui::palette::PaletteTarget) {
        use crate::tui::palette::{GlobalAction, PaletteTarget};
        match target {
            PaletteTarget::Tab(tab) => self.switch_tab(tab),
            PaletteTarget::Model { id, tab, field } => {
                if let Some(model) = self.models.find(&id).cloned() {
                    if tab == Tab::Inference {
                        self.inference.load_model_settings(&model.path);
                        self.inference.set_model_profile(Some(model.profile));
                        self.inference.model_id = Some(id);
                        self.switch_tab(Tab::Inference);
                    } else {
                        self.route_model_to_tab(tab, field, &model);
                    }
                }
            }
            PaletteTarget::Action(action) => match action {
                GlobalAction::OpenThemePicker => {
                    self.push_overlay(Modal::theme_picker(self.theme_id));
                }
                GlobalAction::RunDoctor => {
                    self.switch_tab(Tab::Plugins);
                    self.run_doctor_report();
                }
                GlobalAction::RefreshAll => {
                    self.rescan_models();
                    self.rescan_datasets();
                    self.rescan_history();
                    self.plugins.refresh();
                    self.notify("Refreshing caches & jobs...");
                }
                GlobalAction::CancelActiveJob => self.interrupt(),
            },
            PaletteTarget::Recipe { tab, recipe_id } => {
                self.switch_tab(tab);
                if let Some(kind) = tab.job_kind()
                    && let Some(recipe) = crate::tui::palette::find_recipe(kind, &recipe_id)
                    && let Some(form) = self.forms.get_mut(tab)
                {
                    form.panel_mut().form.apply_recipe(&recipe);
                    self.notify(format!("Applied preset: {}", recipe.name));
                }
            }
        }
    }

    pub(crate) fn resolve_profile_for_value(
        &self,
        value: &str,
    ) -> Option<pmetal_core::ModelProfile> {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            return None;
        }
        if let Some(entry) = self.models.find(trimmed) {
            return Some(entry.profile.clone());
        }
        let path = pmetal_core::paths::expand_home(trimmed);
        if path.is_dir() {
            let is_adapter = crate::tui::tabs::is_lora_adapter(&path);
            let profile = pmetal_core::inspect_model_dir(&path, false, None, is_adapter, None);
            if profile.category != pmetal_core::ModelCategory::Unknown {
                return Some(profile);
            }
        }
        let profile = pmetal_core::inspect_model_id(trimmed);
        (profile.category != pmetal_core::ModelCategory::Unknown).then_some(profile)
    }

    pub(crate) fn is_primary_field(tab: Tab, field: &str) -> bool {
        is_primary_model_field(tab, field)
    }
}
