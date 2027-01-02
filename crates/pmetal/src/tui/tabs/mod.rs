//! Tab definitions, category grouping, and shared table/panel helpers for the PMetal TUI.

mod bench;
mod cluster;
mod custom_dirs;
pub mod dashboard;
mod datasets;
mod datasets_ops;
mod device;
mod inference;
mod jobs;
mod models;
pub mod panel;
mod plugins;
mod serve;
mod status_panel;
mod tools;
mod trainers;

pub use bench::BenchTab;
pub use cluster::ClusterTab;
pub use dashboard::DashboardTab;
pub use datasets::scan as scan_datasets;
pub use datasets::{DatasetEntry, DatasetPeek, DatasetsTab};
#[cfg(test)]
pub use datasets::{DatasetSource, Readiness as DatasetReadiness};
pub use datasets_ops::DatasetOp;
pub use device::{DeviceInfo, DeviceTab, read_memory_in_use};
pub use inference::{
    ChatMessage, ChatRole, InferenceFocus, InferenceTab, Setting as InferenceSetting,
};
pub use jobs::{JobEntry, JobsTab, Selection as JobSelection, history_roots, scan_history};
pub use models::{
    ModelEntry, ModelSource, ModelsTab, fit_style, is_lora_adapter, query_device_spec,
    record_base_model, scan as scan_models,
};
pub use panel::{Applied, FormTab, Pick, RunState};
pub use plugins::{MCP_SNIPPET, PluginsTab};
pub use serve::ServeTab;
pub use tools::ToolTab;
pub use trainers::TrainerTab;

use pmetal_core::events::JobKind;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, HighlightSpacing, Row, Scrollbar, ScrollbarOrientation, ScrollbarState,
    StatefulWidget, Table, TableState, Widget,
};

use crate::tui::mouse::{HitTarget, ScrollTarget, TableTarget, is_hovered, publish};
use crate::tui::theme::theme;

/// Extract a short model name from a model ID.
/// e.g. "Qwen/Qwen3-0.6B" → "Qwen3-0.6B", "trained/foo" → "foo"
pub fn model_short_name(model_id: &str) -> String {
    model_id.rsplit('/').next().unwrap_or(model_id).to_string()
}

pub(super) fn panel_block<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    let t = theme();
    Block::default()
        .title(title)
        .title_style(t.block_title)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(t.block)
}

pub(super) fn focusable_block<'a>(title: impl Into<Line<'a>>, focused: bool) -> Block<'a> {
    let t = theme();
    Block::default()
        .title(title)
        .title_style(if focused {
            t.block_title_focused
        } else {
            t.block_title
        })
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(if focused { t.block_focused } else { t.block })
}

pub(super) fn render_panel<'a>(title: impl Into<Line<'a>>, area: Rect, buf: &mut Buffer) -> Rect {
    let block = panel_block(title);
    let inner = block.inner(area);
    block.render(area, buf);
    inner
}

pub(super) fn kv_line(
    key: &str,
    width: usize,
    value: impl Into<String>,
    value_style: Style,
) -> Line<'static> {
    let t = theme();
    Line::from(vec![
        Span::styled(format!("{key:<width$}"), t.kv_key),
        Span::styled(value.into(), value_style),
    ])
}

pub(super) fn table_select(
    table_state: &mut TableState,
    scrollbar_state: &mut ScrollbarState,
    count: usize,
    index: Option<usize>,
) {
    table_state.select(index);
    *scrollbar_state = ScrollbarState::new(count).position(index.unwrap_or(0));
}

pub(super) fn table_next(
    table_state: &mut TableState,
    scrollbar_state: &mut ScrollbarState,
    count: usize,
) {
    if count == 0 {
        return;
    }
    let next = table_state.selected().map_or(0, |i| (i + 1) % count);
    table_select(table_state, scrollbar_state, count, Some(next));
}

pub(super) fn table_prev(
    table_state: &mut TableState,
    scrollbar_state: &mut ScrollbarState,
    count: usize,
) {
    if count == 0 {
        return;
    }
    let prev = table_state
        .selected()
        .map_or(0, |i| (i + count - 1) % count);
    table_select(table_state, scrollbar_state, count, Some(prev));
}

pub(super) fn table_row_style(index: usize) -> Style {
    let t = theme();
    if index.is_multiple_of(2) {
        t.table_row
    } else {
        t.table_row_alt
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_table_interactive<'a>(
    rows: Vec<Row<'a>>,
    header: Row<'a>,
    widths: impl IntoIterator<Item = Constraint>,
    block: Block<'a>,
    area: Rect,
    buf: &mut Buffer,
    table_state: &mut TableState,
    scrollbar_state: &mut ScrollbarState,
    target: Option<(TableTarget, ScrollTarget)>,
) {
    let t = theme();
    let row_count = rows.len();
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.width == 0 || inner.height == 0 {
        return;
    }

    let body_y = inner.y.saturating_add(1);
    let body_h = inner.height.saturating_sub(1);
    let needs_scrollbar = row_count > body_h as usize && inner.width > 1;
    let table_rect = if needs_scrollbar {
        Rect::new(inner.x, inner.y, inner.width - 1, inner.height)
    } else {
        inner
    };

    let table = Table::new(rows, widths)
        .header(header)
        .row_highlight_style(t.table_selected)
        .highlight_spacing(HighlightSpacing::Always);

    StatefulWidget::render(table, table_rect, buf, table_state);

    let sb_rect = Rect::new(inner.right().saturating_sub(1), inner.y, 1, inner.height);
    if needs_scrollbar {
        Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .render(sb_rect, buf, scrollbar_state);
    }

    if let Some((table_id, scroll_id)) = target {
        let offset = table_state.offset();
        let selected = table_state.selected();
        for vis in 0..body_h {
            let row_idx = offset + vis as usize;
            if row_idx >= row_count {
                break;
            }
            let row_rect = Rect::new(table_rect.x, body_y + vis, table_rect.width, 1);
            if selected != Some(row_idx) && is_hovered(row_rect) {
                buf.set_style(row_rect, t.hover);
            }
            publish(
                row_rect,
                HitTarget::TableRow {
                    table: table_id,
                    row: row_idx,
                },
            );
        }
        if needs_scrollbar {
            publish(
                sb_rect,
                HitTarget::Scrollbar {
                    target: scroll_id,
                    area: sb_rect,
                    max_scroll: row_count.saturating_sub(1),
                },
            );
        }
    }
}

#[cfg(test)]
pub(super) mod test_util {
    use std::path::Path;

    use ratatui::buffer::Buffer;
    use ratatui::layout::Rect;

    pub(crate) fn write_file(path: &Path, text: &str) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    pub(crate) fn render_screen(w: u16, h: u16, draw: impl FnOnce(Rect, &mut Buffer)) -> String {
        let area = Rect::new(0, 0, w, h);
        let mut buf = Buffer::empty(area);
        draw(area, &mut buf);
        (0..h)
            .map(|y| (0..w).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Top-level header categories organizing all TUI tabs into six groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TabCategory {
    Workspace,
    Train,
    Run,
    Tools,
    Measure,
    Infra,
}

impl TabCategory {
    pub const ALL: &'static [TabCategory] = &[
        TabCategory::Workspace,
        TabCategory::Train,
        TabCategory::Run,
        TabCategory::Tools,
        TabCategory::Measure,
        TabCategory::Infra,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            TabCategory::Workspace => "Workspace",
            TabCategory::Train => "Train",
            TabCategory::Run => "Run",
            TabCategory::Tools => "Tools",
            TabCategory::Measure => "Measure",
            TabCategory::Infra => "Infra",
        }
    }

    /// Tabs belonging to this category, in display order.
    pub fn tabs(self) -> Vec<Tab> {
        Tab::ALL
            .iter()
            .copied()
            .filter(|t| t.category() == self)
            .collect()
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&c| c == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }

    pub fn prev(self) -> Self {
        let idx = Self::ALL.iter().position(|&c| c == self).unwrap_or(0);
        Self::ALL[(idx + Self::ALL.len() - 1) % Self::ALL.len()]
    }
}

/// All available tabs in the TUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tab {
    // Workspace
    Device,
    Models,
    Datasets,
    Jobs,
    Dashboard,
    // Train
    Training,
    EmbedTrain,
    Pretrain,
    Distillation,
    Rlkd,
    Grpo,
    Preference,
    TrainMtp,
    TrainDraft,
    TrainDiffusion,
    TrainTts,
    TrainAsr,
    // Run
    Inference,
    Dflash,
    Decide,
    Serve,
    Speak,
    Transcribe,
    Image,
    Upscale,
    Compose,
    Video,
    Vocode,
    // Tools
    Tokenize,
    Fuse,
    Quantize,
    Imatrix,
    PackExperts,
    Merge,
    Verify,
    Upload,
    Ollama,
    // Measure
    Bench,
    BenchWorkload,
    BenchCorpus,
    BenchGen,
    BenchGdn,
    Eval,
    // Infra
    Cluster,
    ClusterUp,
    Plugins,
}

impl Tab {
    /// All tabs in category-grouped display order.
    pub const ALL: &[Tab] = &[
        // Workspace
        Tab::Device,
        Tab::Models,
        Tab::Datasets,
        Tab::Jobs,
        Tab::Dashboard,
        // Train
        Tab::Training,
        Tab::EmbedTrain,
        Tab::Pretrain,
        Tab::Distillation,
        Tab::Rlkd,
        Tab::Grpo,
        Tab::Preference,
        Tab::TrainMtp,
        Tab::TrainDraft,
        Tab::TrainDiffusion,
        Tab::TrainTts,
        Tab::TrainAsr,
        // Run
        Tab::Inference,
        Tab::Dflash,
        Tab::Decide,
        Tab::Serve,
        Tab::Speak,
        Tab::Transcribe,
        Tab::Image,
        Tab::Upscale,
        Tab::Compose,
        Tab::Video,
        Tab::Vocode,
        // Tools
        Tab::Tokenize,
        Tab::Fuse,
        Tab::Quantize,
        Tab::Imatrix,
        Tab::PackExperts,
        Tab::Merge,
        Tab::Verify,
        Tab::Upload,
        Tab::Ollama,
        // Measure
        Tab::Bench,
        Tab::BenchWorkload,
        Tab::BenchCorpus,
        Tab::BenchGen,
        Tab::BenchGdn,
        Tab::Eval,
        // Infra
        Tab::Cluster,
        Tab::ClusterUp,
        Tab::Plugins,
    ];

    /// Top-level header group for this tab.
    pub const fn category(self) -> TabCategory {
        match self {
            Tab::Device | Tab::Models | Tab::Datasets | Tab::Jobs | Tab::Dashboard => {
                TabCategory::Workspace
            }
            Tab::Training
            | Tab::EmbedTrain
            | Tab::Pretrain
            | Tab::Distillation
            | Tab::Rlkd
            | Tab::Grpo
            | Tab::Preference
            | Tab::TrainMtp
            | Tab::TrainDraft
            | Tab::TrainDiffusion
            | Tab::TrainTts
            | Tab::TrainAsr => TabCategory::Train,
            Tab::Inference
            | Tab::Dflash
            | Tab::Decide
            | Tab::Serve
            | Tab::Speak
            | Tab::Transcribe
            | Tab::Image
            | Tab::Upscale
            | Tab::Compose
            | Tab::Video
            | Tab::Vocode => TabCategory::Run,
            Tab::Tokenize
            | Tab::Fuse
            | Tab::Quantize
            | Tab::Imatrix
            | Tab::PackExperts
            | Tab::Merge
            | Tab::Verify
            | Tab::Upload
            | Tab::Ollama => TabCategory::Tools,
            Tab::Bench
            | Tab::BenchWorkload
            | Tab::BenchCorpus
            | Tab::BenchGen
            | Tab::BenchGdn
            | Tab::Eval => TabCategory::Measure,
            Tab::Cluster | Tab::ClusterUp | Tab::Plugins => TabCategory::Infra,
        }
    }

    /// Corresponding [`JobKind`] for recipe lookup, if applicable.
    pub const fn job_kind(self) -> Option<JobKind> {
        match self {
            Tab::Training => Some(JobKind::Train),
            Tab::Grpo => Some(JobKind::Grpo),
            Tab::Preference => Some(JobKind::Preference),
            Tab::Serve => Some(JobKind::Serve),
            _ => None,
        }
    }

    /// Icon for the tab (unique single ASCII character).
    pub fn icon(self) -> &'static str {
        match self {
            Tab::Dashboard => "#",
            Tab::Device => "@",
            Tab::Models => "~",
            Tab::Datasets => "&",
            Tab::Tokenize => "|",
            Tab::Training => ">",
            Tab::EmbedTrain => "e",
            Tab::Pretrain => "]",
            Tab::Distillation => "^",
            Tab::Rlkd => "r",
            Tab::Grpo => "!",
            Tab::Preference => "<",
            Tab::TrainMtp => "M",
            Tab::TrainDraft => "D",
            Tab::TrainDiffusion => "F",
            Tab::TrainTts => "T",
            Tab::TrainAsr => "A",
            Tab::Inference => "$",
            Tab::Dflash => "d",
            Tab::Decide => "c",
            Tab::Serve => "*",
            Tab::Speak => "s",
            Tab::Transcribe => "t",
            Tab::Image => "I",
            Tab::Upscale => "u",
            Tab::Compose => "m",
            Tab::Video => "V",
            Tab::Vocode => "v",
            Tab::Fuse => "f",
            Tab::Quantize => "=",
            Tab::Imatrix => "i",
            Tab::PackExperts => "p",
            Tab::Merge => "x",
            Tab::Verify => "Y",
            Tab::Upload => "U",
            Tab::Bench => "+",
            Tab::BenchWorkload => "W",
            Tab::BenchCorpus => "K",
            Tab::BenchGen => "G",
            Tab::BenchGdn => "N",
            Tab::Eval => "?",
            Tab::Ollama => "o",
            Tab::Jobs => "%",
            Tab::Cluster => "C",
            Tab::ClusterUp => "O",
            Tab::Plugins => "P",
        }
    }

    /// Next tab (wraps around).
    pub fn next(self) -> Tab {
        let all = Tab::ALL;
        let idx = all.iter().position(|t| *t == self).unwrap_or(0);
        all[(idx + 1) % all.len()]
    }

    /// Previous tab (wraps around).
    pub fn prev(self) -> Tab {
        let all = Tab::ALL;
        let idx = all.iter().position(|t| *t == self).unwrap_or(0);
        all[(idx + all.len() - 1) % all.len()]
    }

    /// Whether the tab runs a job from a form.
    pub fn is_form(self) -> bool {
        !matches!(
            self,
            Tab::Dashboard
                | Tab::Device
                | Tab::Models
                | Tab::Datasets
                | Tab::Inference
                | Tab::Jobs
                | Tab::Cluster
                | Tab::Plugins
        )
    }

    /// Cargo feature required by this tab's command when disabled in the
    /// current build, or `None` if available.
    pub fn feature_requirement(self) -> Option<&'static str> {
        match self {
            Tab::Training
            | Tab::EmbedTrain
            | Tab::Pretrain
            | Tab::Distillation
            | Tab::Rlkd
            | Tab::Grpo
            | Tab::Preference
            | Tab::TrainMtp
            | Tab::TrainDraft
            | Tab::TrainDiffusion
            | Tab::Bench
            | Tab::BenchWorkload
            | Tab::Eval
                if !cfg!(feature = "trainer") =>
            {
                Some("trainer")
            }
            Tab::TrainTts | Tab::TrainAsr
                if !cfg!(all(feature = "speech", feature = "trainer")) =>
            {
                Some("speech,trainer")
            }
            Tab::Serve if !cfg!(feature = "serve") => Some("serve"),
            Tab::Speak | Tab::Transcribe if !cfg!(feature = "speech") => Some("speech"),
            Tab::Image | Tab::Upscale if !cfg!(feature = "image") => Some("image"),
            Tab::Compose if !cfg!(feature = "music") => Some("music"),
            Tab::Video if !cfg!(feature = "video") => Some("video"),
            Tab::Vocode if !cfg!(feature = "vocoder") => Some("vocoder"),
            Tab::Fuse if !cfg!(feature = "lora") => Some("lora"),
            Tab::Merge if !cfg!(feature = "merge") => Some("merge"),
            Tab::ClusterUp if !cfg!(feature = "distributed") => Some("distributed"),
            _ => None,
        }
    }

    /// Whether this tab's backing command is compiled into this binary.
    pub fn is_available(self) -> bool {
        self.feature_requirement().is_none()
    }
}

impl std::fmt::Display for Tab {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Tab::Dashboard => write!(f, "Monitor"),
            Tab::Device => write!(f, "System"),
            Tab::Models => write!(f, "Models"),
            Tab::Datasets => write!(f, "Datasets"),
            Tab::Tokenize => write!(f, "Tokenize"),
            Tab::Training => write!(f, "Training"),
            Tab::EmbedTrain => write!(f, "EmbedTrain"),
            Tab::Pretrain => write!(f, "Pretrain"),
            Tab::Distillation => write!(f, "Distill"),
            Tab::Rlkd => write!(f, "RLKD"),
            Tab::Grpo => write!(f, "GRPO"),
            Tab::Preference => write!(f, "Preference"),
            Tab::TrainMtp => write!(f, "TrainMTP"),
            Tab::TrainDraft => write!(f, "TrainDraft"),
            Tab::TrainDiffusion => write!(f, "Diffusion"),
            Tab::TrainTts => write!(f, "TrainTTS"),
            Tab::TrainAsr => write!(f, "TrainASR"),
            Tab::Inference => write!(f, "Inference"),
            Tab::Dflash => write!(f, "DFlash"),
            Tab::Decide => write!(f, "Decide"),
            Tab::Serve => write!(f, "Serve"),
            Tab::Speak => write!(f, "Speak"),
            Tab::Transcribe => write!(f, "Transcribe"),
            Tab::Image => write!(f, "Image"),
            Tab::Upscale => write!(f, "Upscale"),
            Tab::Compose => write!(f, "Compose"),
            Tab::Video => write!(f, "Video"),
            Tab::Vocode => write!(f, "Vocode"),
            Tab::Fuse => write!(f, "Fuse"),
            Tab::Quantize => write!(f, "Quantize"),
            Tab::Imatrix => write!(f, "IMatrix"),
            Tab::PackExperts => write!(f, "PackExp"),
            Tab::Merge => write!(f, "Merge"),
            Tab::Verify => write!(f, "Verify"),
            Tab::Upload => write!(f, "Upload"),
            Tab::Bench => write!(f, "Bench"),
            Tab::BenchWorkload => write!(f, "Workload"),
            Tab::BenchCorpus => write!(f, "Corpus"),
            Tab::BenchGen => write!(f, "BenchGen"),
            Tab::BenchGdn => write!(f, "BenchGDN"),
            Tab::Eval => write!(f, "Eval"),
            Tab::Ollama => write!(f, "Modelfile"),
            Tab::Jobs => write!(f, "Jobs"),
            Tab::Cluster => write!(f, "Cluster"),
            Tab::ClusterUp => write!(f, "ClusterUp"),
            Tab::Plugins => write!(f, "Plugins"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_tab_is_listed_once_and_cycling_visits_them_all() {
        let mut seen = std::collections::HashSet::new();
        let mut tab = Tab::ALL[0];
        for _ in 0..Tab::ALL.len() {
            assert!(seen.insert(tab), "{tab} twice");
            tab = tab.next();
        }
        assert_eq!(tab, Tab::ALL[0]);
        assert_eq!(seen.len(), Tab::ALL.len());
        assert_eq!(Tab::ALL[0].prev(), *Tab::ALL.last().unwrap());
    }

    #[test]
    fn icons_and_names_tell_the_tabs_apart() {
        let mut icons = std::collections::HashSet::new();
        let mut names = std::collections::HashSet::new();
        for &tab in Tab::ALL {
            assert!(icons.insert(tab.icon()), "icon of {tab}");
            assert!(names.insert(tab.to_string()), "name of {tab}");
        }
    }

    #[test]
    fn categories_partition_every_tab_with_no_empty_groups() {
        let mut total = 0;
        for &cat in TabCategory::ALL {
            let tabs = cat.tabs();
            assert!(!tabs.is_empty(), "{cat:?} is empty");
            total += tabs.len();
        }
        assert_eq!(total, Tab::ALL.len());
    }
}
