//! Bench tab: spec-driven `pmetal bench` with verbatim results readout.
//!
//! Workload, corpus, generation, and GDN benchmarks live as dedicated
//! spec-driven [`ToolTab`](crate::tui::tabs::ToolTab) tabs under the Measure
//! category (`BenchWorkloadSpec`, `BenchCorpusSpec`, `BenchGenSpec`,
//! `BenchGdnSpec`).

use pmetal_core::jobs::BenchSpec;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};

use crate::tui::jobs::LaunchPlan;
use crate::tui::tabs::dashboard::Telemetry;
use crate::tui::tabs::panel::{FormTab, JobPanel, RunState};
use crate::tui::tabs::status_panel::render_standard;
use crate::tui::theme::theme;
use crate::tui::widgets::FormIssue;

/// The spec-driven training benchmark tab (`pmetal bench`).
pub struct BenchTab {
    panel: JobPanel,
}

impl BenchTab {
    pub fn new() -> Self {
        Self {
            panel: JobPanel::new::<BenchSpec>("Bench"),
        }
    }

    /// Lines from the benchmark's own results heading onward, unparsed.
    fn results(&self) -> Vec<String> {
        let lines = self.panel.log.tail_text(usize::MAX);
        let start = lines
            .iter()
            .rposition(|l| l.starts_with("Results (") || l.starts_with("Workload Benchmark"));
        match start {
            Some(i) => lines[i..]
                .iter()
                .filter(|l| !l.trim().is_empty())
                .take(24)
                .map(|l| l.to_string())
                .collect(),
            None => Vec::new(),
        }
    }
}

impl Default for BenchTab {
    fn default() -> Self {
        Self::new()
    }
}

impl FormTab for BenchTab {
    fn panel(&self) -> &JobPanel {
        &self.panel
    }

    fn panel_mut(&mut self) -> &mut JobPanel {
        &mut self.panel
    }

    fn plan(&self) -> Result<LaunchPlan, Vec<FormIssue>> {
        self.panel.plan_for::<BenchSpec>()
    }

    fn start_title(&self) -> String {
        "Run benchmark?".to_string()
    }

    fn render(&mut self, area: Rect, buf: &mut Buffer, _: &Telemetry<'_>) {
        let t = theme();
        let results = self.results();
        let mut extras: Vec<Line<'static>> = Vec::new();
        if !results.is_empty() {
            extras.push(Line::from(""));
            extras.push(Line::from(Span::styled("  Results", t.kv_key)));
            let finished = matches!(self.panel.run, RunState::Completed { .. });
            for line in results {
                extras.push(Line::from(Span::styled(
                    format!("  {line}"),
                    if finished { t.text } else { t.text_dim },
                )));
            }
        }
        let height = (8 + extras.len() as u16).min(area.height / 2).max(8);
        render_standard(&mut self.panel, area, buf, height, extras, "Benchmark Log");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::cli_check::assert_parses;
    use crate::tui::tabs::panel::Pick;

    #[test]
    fn bench_tab_launches_valid_spec_command() {
        let mut tab = BenchTab::new();
        tab.on_pick(
            "Model",
            Pick::Model {
                id: "Qwen/Qwen3-0.6B",
                architecture: None,
            },
        );
        let plan = tab.plan().unwrap();
        assert_eq!(plan.subcommand, "bench");
        assert_parses(&plan);
    }

    #[test]
    fn bench_tab_keeps_results_verbatim() {
        let mut tab = BenchTab::new();
        for line in [
            "Training benchmark",
            "Results (4 measured steps)",
            "  Step time: median 812.4 ms",
            "  Throughput: median 1260 tokens/s",
        ] {
            tab.panel.log.push(line, false);
        }
        let results = tab.results();
        assert_eq!(results.len(), 3);
        assert_eq!(results[0], "Results (4 measured steps)");
    }
}
