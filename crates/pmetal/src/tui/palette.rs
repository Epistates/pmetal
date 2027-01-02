//! Fuzzy Command Palette (`Ctrl+P`): search tabs, smart-routed local models,
//! global actions, and active-form job recipes.

use pmetal_core::events::JobKind;
use pmetal_core::recipes::{JobRecipe, recipes_for_profile};
use pmetal_core::{ModelCategory, ModelProfile, profile_matches_accepts};

use crate::tui::tabs::{ModelEntry, Tab};

/// Global actions surfaced inside the Command Palette.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlobalAction {
    OpenThemePicker,
    RunDoctor,
    RefreshAll,
    CancelActiveJob,
}

impl GlobalAction {
    pub const fn label(self) -> &'static str {
        match self {
            GlobalAction::OpenThemePicker => "Switch Theme",
            GlobalAction::RunDoctor => "Run Doctor Checks",
            GlobalAction::RefreshAll => "Refresh Models, Datasets & Jobs",
            GlobalAction::CancelActiveJob => "Cancel Active Job",
        }
    }

    pub const fn detail(self) -> &'static str {
        match self {
            GlobalAction::OpenThemePicker => "T · live preview 15 themes",
            GlobalAction::RunDoctor => "Environment & Metal diagnostics",
            GlobalAction::RefreshAll => "Rescan local caches and output runs",
            GlobalAction::CancelActiveJob => "Stop the running job on this tab",
        }
    }
}

/// Payload executed when a Command Palette item is chosen.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PaletteTarget {
    Tab(Tab),
    Model {
        id: String,
        tab: Tab,
        field: &'static str,
    },
    Action(GlobalAction),
    Recipe {
        recipe_id: String,
        tab: Tab,
    },
}

/// One row displayed in the Command Palette modal.
#[derive(Debug, Clone)]
pub struct PaletteItem {
    pub kind_tag: &'static str,
    pub title: String,
    pub detail: String,
    pub target: PaletteTarget,
}

/// Choose the most compatible workflow tab and primary field for a model profile.
pub fn smart_route_for_model(profile: &ModelProfile) -> (Tab, &'static str) {
    match profile.category {
        ModelCategory::Tts => (Tab::Speak, "Speech Model"),
        ModelCategory::Asr => (Tab::Transcribe, "Transcription Model"),
        ModelCategory::Vocoder => (Tab::Vocode, "Vocoder"),
        ModelCategory::Music => (Tab::Compose, "Model"),
        ModelCategory::ImageGen => (Tab::Image, "Model"),
        ModelCategory::ImageSr => (Tab::Upscale, "Model"),
        ModelCategory::Video => (Tab::Video, "Model"),
        ModelCategory::Decision => (Tab::Decide, "Model"),
        ModelCategory::Embedding => (Tab::EmbedTrain, "Model"),
        ModelCategory::DiffusionLm => (Tab::TrainDiffusion, "Model"),
        ModelCategory::Drafter => (Tab::Dflash, "Draft Model"),
        _ if profile_matches_accepts(profile, Some("any_chat")) => (Tab::Inference, "Model"),
        _ => (Tab::Training, "Model"),
    }
}

/// Build the full palette catalog for the current app context.
pub fn build_palette_items(
    active_tab: Tab,
    active_profile: Option<&ModelProfile>,
    models: &[ModelEntry],
    has_running_job: bool,
) -> Vec<PaletteItem> {
    let mut items = Vec::new();

    // Active-form recipes first so pressing Ctrl+P on a trainer shows presets right away.
    if let Some(kind) = active_tab.job_kind() {
        for r in recipes_for_profile(kind, active_profile) {
            items.push(recipe_item(active_tab, r));
        }
    }

    // Global actions.
    for action in [
        GlobalAction::OpenThemePicker,
        GlobalAction::RunDoctor,
        GlobalAction::RefreshAll,
    ] {
        items.push(PaletteItem {
            kind_tag: "ACT",
            title: action.label().to_string(),
            detail: action.detail().to_string(),
            target: PaletteTarget::Action(action),
        });
    }
    if has_running_job {
        items.push(PaletteItem {
            kind_tag: "ACT",
            title: GlobalAction::CancelActiveJob.label().to_string(),
            detail: GlobalAction::CancelActiveJob.detail().to_string(),
            target: PaletteTarget::Action(GlobalAction::CancelActiveJob),
        });
    }

    // All tabs.
    for &tab in Tab::ALL {
        items.push(PaletteItem {
            kind_tag: "TAB",
            title: tab.to_string(),
            detail: format!("{} · {}", tab.category().label(), tab.icon()),
            target: PaletteTarget::Tab(tab),
        });
    }

    // Smart-routed local models.
    for model in models {
        if model.profile.category == ModelCategory::Refused {
            continue;
        }
        let (tab, field) = smart_route_for_model(&model.profile);
        items.push(PaletteItem {
            kind_tag: "MDL",
            title: model.id.clone(),
            detail: format!("{} → {tab}", model.profile.family),
            target: PaletteTarget::Model {
                id: model.id.clone(),
                tab,
                field,
            },
        });
    }

    items
}

fn recipe_item(tab: Tab, recipe: JobRecipe) -> PaletteItem {
    let detail = match recipe.badge {
        Some(badge) => format!("[{badge}] {}", recipe.description),
        None => recipe.description,
    };
    PaletteItem {
        kind_tag: "PRE",
        title: recipe.name,
        detail,
        target: PaletteTarget::Recipe {
            recipe_id: recipe.id,
            tab,
        },
    }
}

/// Find a recipe by ID for `kind`.
pub fn find_recipe(kind: JobKind, recipe_id: &str) -> Option<JobRecipe> {
    pmetal_core::recipes::recipes_for(kind)
        .into_iter()
        .find(|r| r.id == recipe_id)
}

/// Subsequence fuzzy score (`Some(score)` if every query char appears in order).
/// Higher scores indicate tighter matches, prefix hits, and word-boundary hits.
pub fn fuzzy_score(query: &str, candidate: &str) -> Option<i32> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Some(0);
    }
    let hay: Vec<char> = candidate.to_lowercase().chars().collect();
    let mut score = 0i32;
    let mut pos = 0usize;
    let mut prev_match: Option<usize> = None;

    for qc in q.chars() {
        let found = (pos..hay.len()).find(|&i| hay[i] == qc)?;
        score += 10;
        if found == 0 {
            score += 18;
        } else if matches!(hay[found - 1], ' ' | '-' | '_' | '/' | '·') {
            score += 12;
        }
        if prev_match == Some(found.saturating_sub(1)) {
            score += 8;
        }
        score -= (found.saturating_sub(pos)) as i32;
        prev_match = Some(found);
        pos = found + 1;
    }
    Some(score)
}

/// Filter and rank palette items by fuzzy query across title, kind, and detail.
pub fn filter_palette_items<'a>(items: &'a [PaletteItem], query: &str) -> Vec<&'a PaletteItem> {
    if query.trim().is_empty() {
        return items.iter().collect();
    }
    let mut scored: Vec<(i32, usize, &PaletteItem)> = items
        .iter()
        .enumerate()
        .filter_map(|(idx, item)| {
            let title_score = fuzzy_score(query, &item.title).map(|s| s + 20);
            let combined = format!("{} {} {}", item.kind_tag, item.title, item.detail);
            let score = title_score.or_else(|| fuzzy_score(query, &combined))?;
            Some((score, idx, item))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().map(|(_, _, item)| item).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_core::ModelCapabilities;
    use std::path::PathBuf;

    fn sample_model(id: &str, category: ModelCategory) -> ModelEntry {
        ModelEntry {
            id: id.into(),
            path: PathBuf::from(id),
            size_bytes: 0,
            architecture: None,
            params: None,
            quantization: None,
            modified: String::new(),
            source: crate::tui::tabs::ModelSource::HfCache,
            base_model: None,
            fit_estimate: None,
            profile: ModelProfile {
                category,
                family: format!("{category:?}"),
                capabilities: ModelCapabilities {
                    chat: matches!(category, ModelCategory::Llm | ModelCategory::Vlm),
                    ..ModelCapabilities::default()
                },
                ..ModelProfile::default()
            },
        }
    }

    #[test]
    fn fuzzy_matcher_prefers_prefixes_and_rejects_missing_chars() {
        let prefix = fuzzy_score("tr", "Training").unwrap();
        let scattered = fuzzy_score("tr", "Data Filter").unwrap();
        assert!(prefix > scattered, "{prefix} vs {scattered}");
        assert!(fuzzy_score("zzz", "Training").is_none());
    }

    #[test]
    fn palette_includes_recipes_actions_tabs_and_smart_routed_models() {
        let models = vec![
            sample_model("Qwen/Qwen3-0.6B", ModelCategory::Llm),
            sample_model("Kokoro/Kokoro-82M", ModelCategory::Tts),
            sample_model("org/Embedder", ModelCategory::Embedding),
        ];
        let items = build_palette_items(Tab::Training, None, &models, true);
        assert!(items.iter().any(|i| i.kind_tag == "PRE"));
        assert!(items.iter().any(|i| i.title == "Switch Theme"));
        assert!(items.iter().any(|i| i.title == "Cancel Active Job"));
        let tts = items
            .iter()
            .find(|i| i.title == "Kokoro/Kokoro-82M")
            .unwrap();
        assert_eq!(
            tts.target,
            PaletteTarget::Model {
                id: "Kokoro/Kokoro-82M".into(),
                tab: Tab::Speak,
                field: "Speech Model",
            }
        );
        let hits = filter_palette_items(&items, "qlora");
        assert!(hits.iter().any(|i| i.title.contains("QLoRA")));
    }

    #[test]
    fn palette_filters_recipes_by_model_profile() {
        let quant = ModelProfile {
            category: ModelCategory::Llm,
            quantized: true,
            capabilities: ModelCapabilities {
                full_finetune: false,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
        let items = build_palette_items(Tab::Training, Some(&quant), &[], false);
        assert!(!items.iter().any(|i| i.title == "Full Fine-Tune"));
        assert!(items.iter().any(|i| i.title == "Low-Memory 4-bit QLoRA"));
    }
}
