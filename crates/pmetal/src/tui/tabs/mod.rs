//! Tab definitions and implementations for the PMetal TUI.

mod bench;
mod custom_dirs;
pub mod dashboard;
mod datasets;
mod device;
mod inference;
mod jobs;
mod models;
mod ollama;
pub mod panel;
mod serve;
mod status_panel;
mod tools;
mod trainers;

pub use bench::BenchTab;
pub use dashboard::DashboardTab;
pub use datasets::scan as scan_datasets;
pub use datasets::{DatasetEntry, DatasetPeek, DatasetsTab};
#[cfg(test)]
pub use datasets::{DatasetSource, Readiness as DatasetReadiness};
pub use device::{DeviceInfo, DeviceTab, read_memory_in_use};
pub use inference::{ChatMessage, ChatRole, InferenceFocus, InferenceTab};
pub use jobs::{JobEntry, JobsTab, Selection as JobSelection, history_roots, scan_history};
pub use models::{
    ModelEntry, ModelSource, ModelsTab, fit_style, is_lora_adapter, query_device_spec,
    record_base_model, scan as scan_models,
};
pub use ollama::OllamaTab;
pub use panel::{Applied, FormTab, Pick, RunState};
pub use serve::ServeTab;
pub use tools::ToolTab;
pub use trainers::TrainerTab;

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Rect};
use ratatui::style::Style;
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, HighlightSpacing, Row, Scrollbar, ScrollbarOrientation, ScrollbarState,
    StatefulWidget, Table, TableState, Widget,
};

use crate::tui::theme::THEME;

/// Extract a short model name from a model ID.
/// e.g. "Qwen/Qwen3-0.6B" → "Qwen3-0.6B", "trained/foo" → "foo"
pub fn model_short_name(model_id: &str) -> String {
    model_id.rsplit('/').next().unwrap_or(model_id).to_string()
}

pub(super) fn panel_block<'a>(title: impl Into<Line<'a>>) -> Block<'a> {
    Block::default()
        .title(title)
        .title_style(THEME.block_title)
        .borders(Borders::ALL)
        .border_style(THEME.block)
}

pub(super) fn focusable_block<'a>(title: impl Into<Line<'a>>, focused: bool) -> Block<'a> {
    Block::default()
        .title(title)
        .title_style(if focused {
            THEME.block_title_focused
        } else {
            THEME.block_title
        })
        .borders(Borders::ALL)
        .border_style(if focused {
            THEME.block_focused
        } else {
            THEME.block
        })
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
    Line::from(vec![
        Span::styled(format!("{key:<width$}"), THEME.kv_key),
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
    if index.is_multiple_of(2) {
        THEME.table_row
    } else {
        THEME.table_row_alt
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn render_table_with_scrollbar<'a>(
    rows: Vec<Row<'a>>,
    header: Row<'a>,
    widths: impl IntoIterator<Item = Constraint>,
    block: Block<'a>,
    area: Rect,
    buf: &mut Buffer,
    table_state: &mut TableState,
    scrollbar_state: &mut ScrollbarState,
) {
    let table = Table::new(rows, widths)
        .header(header)
        .block(block)
        .row_highlight_style(THEME.table_selected)
        .highlight_spacing(HighlightSpacing::Always);

    StatefulWidget::render(table, area, buf, table_state);

    Scrollbar::new(ScrollbarOrientation::VerticalRight)
        .begin_symbol(None)
        .end_symbol(None)
        .render(area, buf, scrollbar_state);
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

/// All available tabs in the TUI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Tab {
    Dashboard,
    Device,
    Models,
    Datasets,
    Tokenize,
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
    Fuse,
    Quantize,
    Imatrix,
    PackExperts,
    Merge,
    Bench,
    Eval,
    Ollama,
    Jobs,
}

impl Tab {
    /// All tabs in display order.
    ///
    /// Ordering rationale:
    /// - System/data tabs first: Device, Models, Datasets, Tokenize
    /// - Training family: Training, EmbedTrain, Pretrain, Distillation, Rlkd, Grpo, Preference,
    ///   TrainMtp, TrainDraft, TrainDiffusion, TrainTts, TrainAsr
    /// - Dashboard (metrics monitor) after training group
    /// - Inference/serving/audio/image: Inference, DFlash, Decide, Serve, Speak, Transcribe, Upscale, Compose, Vocode
    /// - Post-processing: Fuse, Quantize, IMatrix, PackExperts, Merge, Bench, Eval
    /// - External exports: Modelfile
    /// - Jobs log last
    pub const ALL: &[Tab] = &[
        Tab::Device,
        Tab::Models,
        Tab::Datasets,
        Tab::Tokenize,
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
        Tab::Dashboard,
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
        Tab::Fuse,
        Tab::Quantize,
        Tab::Imatrix,
        Tab::PackExperts,
        Tab::Merge,
        Tab::Bench,
        Tab::Eval,
        Tab::Ollama,
        Tab::Jobs,
    ];

    /// Icon for the tab (using ASCII-safe characters for wide terminal compat).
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
            Tab::Bench => "+",
            Tab::Eval => "?",
            Tab::Ollama => "o",
            Tab::Jobs => "%",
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
            Tab::Dashboard | Tab::Device | Tab::Models | Tab::Datasets | Tab::Inference | Tab::Jobs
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
            Tab::Bench => write!(f, "Bench"),
            Tab::Eval => write!(f, "Eval"),
            Tab::Ollama => write!(f, "Modelfile"),
            Tab::Jobs => write!(f, "Jobs"),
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
}
