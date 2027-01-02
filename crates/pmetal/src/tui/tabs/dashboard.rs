//! The Monitor tab: loss curve, learning rate, throughput and timing of the
//! run being followed.
//!
//! Steps come from one of two places: the events of a job the interface
//! started, or a metrics file given on the command line
//! (`pmetal tui --metrics-file`). Either way they are the trainer's own
//! [`StepMetrics`], read by the same parser the job supervisor uses.

use crate::tui::widgets::trace::{Trace, plot_area, sample_at};
use pmetal_core::StepMetrics;
use pmetal_supervisor::JobId;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Gauge, Paragraph, Widget, Wrap};

use crate::tui::tabs::{kv_line, panel_block, render_panel};
use crate::tui::theme::{chart, theme};

/// Steps kept for the stats and the timing panel (the newest).
const MAX_STEPS: usize = 5_000;
/// Points kept for the charts. Past this the series is thinned to every other
/// point, so a run of any length stays in view as a coarser curve.
const MAX_CHART_POINTS: usize = 4_000;

/// What the training tabs need from the monitor to draw their charts.
pub struct Telemetry<'a> {
    /// The newest steps of the run being followed, oldest first.
    pub steps: &'a [StepMetrics],
    /// The run the monitor is following (its charts belong to that tab).
    pub following: Option<&'a str>,
}

impl Telemetry<'_> {
    /// No run is being followed.
    #[cfg(test)]
    pub fn none() -> Telemetry<'static> {
        Telemetry {
            steps: &[],
            following: None,
        }
    }

    /// Whether these charts are the run `job`'s.
    pub fn is_of(&self, job: Option<&str>) -> bool {
        job.is_some() && self.following == job
    }
}

/// Monitor tab state.
pub struct DashboardTab {
    steps: Vec<StepMetrics>,
    history: Vec<StepMetrics>,
    cursor: Option<usize>,
    window: Option<usize>,
    start: usize,
    /// Steps the run reported with a loss that is not a number.
    diverged: u64,
    pub paused: bool,
    pub diagnostics: bool,
    /// What the followed job says it is doing, until its first step.
    pub phase: Option<String>,
    following: Option<JobId>,
    /// Where the steps come from, for the title.
    source: Option<String>,
}

impl Default for DashboardTab {
    fn default() -> Self {
        Self::new()
    }
}

impl DashboardTab {
    pub fn new() -> Self {
        Self {
            steps: Vec::new(),
            history: Vec::new(),
            cursor: None,
            window: None,
            start: 0,
            diverged: 0,
            paused: false,
            diagnostics: false,
            phase: None,
            following: None,
            source: None,
        }
    }

    /// Follow a job: clear the charts and take its steps from now on.
    pub fn follow(&mut self, job: JobId, label: impl Into<String>) {
        self.reset();
        self.paused = false;
        self.following = Some(job);
        self.source = Some(label.into());
        self.phase = Some("Starting…".to_string());
    }

    /// Show the steps of a metrics file.
    pub fn follow_file(&mut self, label: impl Into<String>) {
        self.reset();
        self.paused = false;
        self.following = None;
        self.source = Some(label.into());
    }

    /// Stop following the job (it ended). The charts stay for reading.
    pub fn release(&mut self, job: &str) {
        if self.following.as_deref() == Some(job) {
            self.following = None;
            self.phase = None;
        }
    }

    pub fn following(&self) -> Option<&str> {
        self.following.as_deref()
    }

    /// The charts' data for the training tabs.
    pub fn telemetry(&self) -> Telemetry<'_> {
        Telemetry {
            steps: &self.steps,
            following: self.following.as_deref(),
        }
    }

    #[cfg(test)]
    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    /// Take one step of the run. Ignored while paused.
    pub fn push_step(&mut self, step: StepMetrics) {
        if self.paused {
            return;
        }
        self.phase = None;
        // A loss that is not a number would wreck the chart's bounds, but
        // dropping it hides the one thing the person watching needs to know.
        if !step.loss.is_finite() {
            self.diverged += 1;
            return;
        }
        self.history.push(step.clone());
        if self.history.len() > 2 * MAX_CHART_POINTS {
            // Thin all metrics together, retaining both ends.
            // Keep the pinned sample even if it falls between retained points.
            let pinned = self.cursor;
            let len = self.history.len();
            let mut index: usize = 0;
            self.history.retain(|_| {
                let take = index.is_multiple_of(2) || pinned == Some(index) || index + 1 == len;
                index += 1;
                take
            });
            self.cursor = pinned.map(|i| i.div_ceil(2));
            self.start /= 2;
        }
        self.steps.push(step);
        if self.steps.len() > MAX_STEPS * 2 {
            self.steps.drain(..self.steps.len() - MAX_STEPS);
        }
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
    }

    pub fn reset(&mut self) {
        self.steps.clear();
        self.history.clear();
        self.live();
        self.diverged = 0;
        self.phase = None;
    }
}

impl DashboardTab {
    pub fn live(&mut self) {
        self.window = None;
        self.cursor = None;
    }

    pub fn visible(&self) -> std::ops::Range<usize> {
        let n = self.history.len();
        let len = self.window.unwrap_or(n).min(n);
        let start = self.cursor.map_or(n - len, |i| {
            self.start
                .clamp(i.saturating_sub(len.saturating_sub(1)), i)
                .min(n - len)
        });
        start..start + len
    }
    pub fn zoom_at(&mut self, area: Rect, col: u16, out: bool) {
        let range = self.visible();
        if self.cursor.is_none() {
            self.pin(range.start + sample_at(area, col, range.len()));
        }
        self.zoom(out);
        if out && self.window.is_none() {
            self.live();
        }
    }
    pub fn zoom(&mut self, out: bool) {
        let n = self.history.len();
        let len = self.visible().len();
        if len == 0 {
            return;
        }
        let next = if out { len * 2 } else { (len / 2).max(8) };
        self.window = (next < n).then_some(next);
        self.start = self
            .cursor
            .unwrap_or(n)
            .saturating_sub(next / 2)
            .min(n.saturating_sub(next));
    }
    pub fn move_cursor(&mut self, delta: isize) {
        if let Some(last) = self.history.len().checked_sub(1) {
            let i = self
                .cursor
                .unwrap_or(last)
                .saturating_add_signed(delta)
                .min(last);
            self.start = self.visible().start;
            self.cursor = Some(i);
        }
    }
    pub fn pin(&mut self, i: usize) {
        if i < self.history.len() {
            self.start = self.visible().start;
            self.cursor = Some(i);
        }
    }

    pub fn render(&self, area: Rect, buf: &mut Buffer) {
        let wide = area.width >= 85 && area.height >= 18;
        let [plots, detail] = Layout::horizontal([
            Constraint::Fill(1),
            Constraint::Length(if wide {
                (area.width / 5 * 2).min(58)
            } else {
                26
            }),
        ])
        .areas(area);
        let [stats, timing] = Layout::vertical([
            Constraint::Length(13.min(detail.height)),
            Constraint::Fill(1),
        ])
        .areas(detail);
        let [loss, lr, speed] = Layout::vertical([
            Constraint::Fill(2),
            Constraint::Fill(1),
            Constraint::Fill(1),
        ])
        .areas(plots);
        let range = self.visible();
        let samples = &self.history[range.clone()];
        let hover = [loss, lr, speed]
            .into_iter()
            .filter(|_| !samples.is_empty())
            .map(plot_area)
            .find_map(|plot| {
                crate::tui::mouse::hover_column(plot).map(|col| sample_at(plot, col, samples.len()))
            });
        let cursor = self.cursor.map(|i| i - range.start).or(hover);
        let selected = cursor.map(|i| i + range.start);
        let steps = selected.map_or(self.steps.as_slice(), |i| &self.history[..=i]);
        self.render_stats(stats, buf, steps, selected.is_some());
        render_timing(steps.last(), steps, timing, buf);
        let title = if self.paused {
            "Loss Curve [PAUSED]".into()
        } else if let Some(source) = &self.source {
            format!("Loss Curve — {source}")
        } else {
            "Loss Curve".into()
        };
        let block = panel_block(format!(" {title} "));
        let area = plots;
        if self.history.is_empty() {
            let lines = if let Some(ref phase) = self.phase {
                vec![
                    Line::from(""),
                    Line::from(Span::styled(format!("  {phase}"), theme().text_warning)),
                    Line::from(""),
                    Line::from(Span::styled(
                        "  The loss curve appears once training begins.",
                        theme().text_dim,
                    )),
                ]
            } else if self.diverged > 0 {
                vec![
                    Line::from(""),
                    Line::from(Span::styled(
                        "  The loss is NaN or infinite: the run has diverged.",
                        theme().text_error,
                    )),
                    Line::from(Span::styled(
                        "  Lower the learning rate or check the data.",
                        theme().text_dim,
                    )),
                ]
            } else {
                vec![
                    Line::from(""),
                    Line::from(Span::styled("  No run to show.", theme().text_muted)),
                    Line::from(""),
                    Line::from(Span::styled(
                        "  Start a training job or follow a metrics file.",
                        theme().text_dim,
                    )),
                    Line::from(Span::styled(
                        "  pmetal tui --metrics-file <path>",
                        theme().text_bright,
                    )),
                ]
            };
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .block(block)
                .render(area, buf);
            if self.source.is_none() && area.height > 10 && self.diverged == 0 {
                use crate::tui::mouse::HitTarget::Tab as Open;
                use crate::tui::tabs::Tab;
                crate::tui::widgets::controls::strip(
                    Rect::new(
                        area.x + 1,
                        area.bottom() - 3,
                        area.width.saturating_sub(2),
                        1,
                    ),
                    buf,
                    &[
                        ("Training", Open(Tab::Training)),
                        ("Distill", Open(Tab::Distillation)),
                        ("GRPO", Open(Tab::Grpo)),
                    ],
                );
            }
            return;
        }

        Trace {
            title: &title,
            color: chart(0),
            samples,
            value: |s| s.loss,
            cursor,
        }
        .render(loss, buf);
        let schedule = Trace {
            title: "Learning rate",
            color: chart(1),
            samples,
            value: |s| s.lr,
            cursor,
        };
        let throughput = Trace {
            title: "Throughput · tok/s",
            color: chart(3),
            samples,
            value: |s| s.tok_sec,
            cursor,
        };
        if self.diagnostics {
            Trace {
                title: "Gradient norm",
                value: |s| s.grad_norm.unwrap_or(f64::NAN),
                ..schedule
            }
            .render(lr, buf);
            Trace {
                title: "Step time · ms",
                value: |s| {
                    if s.total_ms > 0. {
                        s.total_ms
                    } else {
                        f64::NAN
                    }
                },
                ..throughput
            }
            .render(speed, buf);
        } else {
            schedule.render(lr, buf);
            throughput.render(speed, buf);
        }
    }

    fn render_stats(&self, area: Rect, buf: &mut Buffer, steps: &[StepMetrics], inspecting: bool) {
        let title = match (self.cursor, inspecting, self.window) {
            (Some(_), _, _) => " Pinned · End to follow ",
            (_, true, _) => " Inspect ",
            (_, _, Some(_)) => " Latest · zoomed ",
            _ => " Latest ",
        };
        let inner = render_panel(title, area, buf);
        let mut lines: Vec<Line<'_>> = Vec::new();
        if let Some(last) = steps.last() {
            let trend = loss_trend(steps);
            let epoch = if last.total_epochs > 0 {
                format!("{}/{}", last.epoch + 1, last.total_epochs)
            } else {
                format!("{}", last.epoch + 1)
            };
            let step = if last.total_steps > 0 {
                format!("{}/{}", last.step, last.total_steps)
            } else {
                format!("{}", last.step)
            };
            lines.push(kv_line("Epoch:", 12, epoch, theme().kv_value));
            lines.push(kv_line("Step:", 12, step, theme().kv_value));
            lines.push(Line::from(vec![
                Span::styled(format!("{:<12}", "Loss:"), theme().kv_key),
                Span::styled(format!("{:.4}", last.loss), theme().kv_value),
                Span::styled(trend, theme().text_dim),
            ]));
            lines.push(kv_line(
                "LR:",
                12,
                format!("{:.2e}", last.lr),
                theme().kv_value,
            ));
            lines.push(kv_line(
                "Tok/sec:",
                12,
                format!("{:.0}", last.tok_sec),
                theme().kv_value,
            ));
            if let Some(norm) = last.grad_norm {
                lines.push(kv_line(
                    "Grad norm:",
                    12,
                    format!("{norm:.3}"),
                    theme().kv_value,
                ));
            }
            let (min, sum) = steps.iter().fold((f64::INFINITY, 0.), |(min, sum), s| {
                (min.min(s.loss), sum + s.loss)
            });
            let avg = sum / steps.len() as f64;
            lines.push(kv_line(
                "Min loss:",
                12,
                format!("{min:.4}"),
                theme().text_success,
            ));
            lines.push(kv_line(
                "Avg loss:",
                12,
                format!("{avg:.4}"),
                theme().text_dim,
            ));
            if self.diverged > 0 {
                lines.push(Line::from(Span::styled(
                    format!("{} NaN/inf loss step(s)", self.diverged),
                    theme().text_error,
                )));
            }
        } else if let Some(ref phase) = self.phase {
            lines.push(Line::from(Span::styled(
                phase.as_str(),
                theme().text_warning,
            )));
            lines.push(Line::from(""));
            lines.push(Line::from(Span::styled(
                "Waiting for the first step…",
                theme().text_muted,
            )));
        } else {
            lines.push(Line::from(Span::styled("No data yet", theme().text_muted)));
            if self.diverged > 0 {
                lines.push(Line::from(Span::styled(
                    format!("{} NaN/inf loss step(s)", self.diverged),
                    theme().text_error,
                )));
            }
        }
        let [body, buttons] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Length(u16::from(inner.height >= 10)),
        ])
        .areas(inner);
        Paragraph::new(lines).render(body, buf);
        use crate::tui::widgets::controls::{key, strip};
        strip(
            buttons,
            buf,
            &[
                (
                    if self.diagnostics {
                        "Throughput"
                    } else {
                        "Diagnostics"
                    },
                    key("g"),
                ),
                (if self.paused { "Resume" } else { "Pause" }, key("p")),
                ("Follow", key("End")),
            ],
        );
    }
}

/// Whether the loss is going down, from the last ten steps.
fn loss_trend(steps: &[StepMetrics]) -> &'static str {
    if steps.len() < 10 {
        return "";
    }
    let mean = |s: &[StepMetrics]| s.iter().map(|s| s.loss).sum::<f64>() / s.len() as f64;
    let recent = mean(&steps[steps.len() - 5..]);
    let previous = mean(&steps[steps.len() - 10..steps.len() - 5]);
    if recent < previous * 0.99 {
        " (decreasing)"
    } else if recent > previous * 1.01 {
        " (increasing)"
    } else {
        " (plateau)"
    }
}

/// The parts of a step's time the trainer measured, as `(name, ms)`; the ones
/// it did not measure are zero and left out.
pub fn timing_components(step: &StepMetrics) -> Vec<(&'static str, f64)> {
    [
        ("GPU fwd+bwd", step.gpu_fwd_bwd_ms),
        ("ANE fwd", step.ane_fwd_ms),
        ("ANE bwd", step.ane_bwd_ms),
        ("RMSNorm", step.rmsnorm_ms),
        ("cblas dW", step.cblas_ms),
        ("Adam", step.adam_ms),
        ("Optimizer", step.optimizer_ms),
        ("I/O staging", step.io_staging_ms),
        ("Overhead", step.overhead_ms),
    ]
    .into_iter()
    .filter(|(_, ms)| ms.is_finite() && *ms > 0.0)
    .collect()
}

/// Draw the timing breakdown of the newest step in a bordered panel.
pub fn render_timing(
    last: Option<&StepMetrics>,
    steps: &[StepMetrics],
    area: Rect,
    buf: &mut Buffer,
) {
    let inner = render_panel(" Timing Breakdown ", area, buf);

    let Some(last) = last else {
        Paragraph::new("No timing data")
            .style(theme().text_muted)
            .render(inner, buf);
        return;
    };

    let components = timing_components(last);
    if components.is_empty() && last.total_ms > 0. && inner.height >= 4 {
        let trend = Rect::new(inner.x, inner.y + 2, inner.width, inner.height - 2);
        let start = steps.len().saturating_sub(trend.width as usize);
        let ms: Vec<u64> = steps[start..].iter().map(|s| s.total_ms as u64).collect();
        ratatui::widgets::Sparkline::default()
            .data(&ms)
            .style(chart(2))
            .render(trend, buf);
    }
    let measured: f64 = components.iter().map(|(_, ms)| ms).sum();
    // The trainer's own total when it gave one, else what was measured.
    let total = if last.total_ms > 0.0 {
        last.total_ms
    } else {
        measured
    };
    if components.is_empty() && total <= 0.0 {
        Paragraph::new(vec![
            Line::from(Span::styled("No timing data", theme().text_muted)),
            Line::from(vec![
                Span::styled("Tok/sec: ", theme().kv_key),
                Span::styled(format!("{:.0}", last.tok_sec), theme().kv_value),
            ]),
        ])
        .render(inner, buf);
        return;
    }

    let recent = steps.len().saturating_sub(10);
    let window = &steps[recent..];
    let mean_avg = (window.len() >= 5)
        .then(|| window.iter().map(|s| s.total_ms).sum::<f64>() / window.len() as f64)
        .filter(|avg| avg.is_finite() && *avg > 0.0);
    let footer_rows: u16 = if mean_avg.is_some() && inner.height >= 2 {
        2
    } else {
        1
    };

    // One row per component, two rows tall each when there is room.
    let row_height = if inner.height as usize >= components.len() * 2 + footer_rows as usize {
        2
    } else {
        1
    };
    let mut y = inner.y;
    let limit_y = inner.bottom().saturating_sub(footer_rows);
    for (i, (name, ms)) in components.iter().enumerate() {
        if y + row_height > limit_y {
            break;
        }
        let ratio = if total > 0.0 {
            (ms / total).clamp(0.0, 1.0)
        } else {
            0.0
        };
        Gauge::default()
            .gauge_style(chart(i))
            .ratio(ratio)
            .label(Span::styled(
                format!("{name:>11}: {ms:7.1}ms ({:.0}%)", ratio * 100.0),
                theme().text,
            ))
            .render(Rect::new(inner.x, y, inner.width, row_height), buf);
        y += row_height;
    }
    if y < inner.bottom() {
        let per_minute = if total > 1.0 {
            format!("  ({:.0} steps/min)", 60_000.0 / total)
        } else {
            String::new()
        };
        let mut summary = Line::from(vec![
            Span::styled(" Step  ", theme().kv_key),
            Span::styled(format!("{total:.1}ms"), theme().kv_value),
        ]);
        if summary.width() + per_minute.len() <= inner.width as usize {
            summary.push_span(Span::styled(per_minute, theme().text_dim));
        }
        summary.render(Rect::new(inner.x, y, inner.width, 1), buf);
        if let Some(avg) = mean_avg
            && y + 1 < inner.bottom()
        {
            let mut mean = Line::from(vec![
                Span::styled(" Mean  ", theme().kv_key),
                Span::styled(format!("{avg:.1}ms"), theme().kv_value),
            ]);
            let period = format!("  (last {} steps)", window.len());
            if mean.width() + period.len() <= inner.width as usize {
                mean.push_span(Span::styled(period, theme().text_dim));
            }
            mean.render(Rect::new(inner.x, y + 1, inner.width, 1), buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(n: usize, loss: f64) -> StepMetrics {
        let mut metrics = StepMetrics::default();
        metrics.step = n;
        metrics.total_steps = 100;
        metrics.total_epochs = 2;
        metrics.loss = loss;
        metrics.lr = 1e-4;
        metrics.tok_sec = 1000.0 + n as f64;
        metrics.total_ms = 200.0;
        metrics.gpu_fwd_bwd_ms = 150.0;
        metrics.optimizer_ms = 30.0;
        metrics
    }

    fn draw(tab: &DashboardTab, w: u16, h: u16) -> String {
        crate::tui::tabs::test_util::render_screen(w, h, |area, buf| tab.render(area, buf))
    }

    #[test]
    fn an_empty_monitor_says_how_to_get_something_to_show() {
        let screen = draw(&DashboardTab::new(), 100, 30);
        assert!(screen.contains("No run to show"), "{screen}");
        assert!(screen.contains("--metrics-file"));
        assert!(screen.contains("No timing data"));
    }

    #[test]
    fn a_followed_job_shows_its_phase_until_its_first_step() {
        let mut tab = DashboardTab::new();
        tab.follow("j1".into(), "Training");
        tab.phase = Some("Loading model…".into());
        let screen = draw(&tab, 100, 30);
        assert!(screen.contains("Loading model…"), "{screen}");
        assert!(screen.contains("Waiting for the first step"));
        tab.push_step(step(1, 2.5));
        assert!(tab.phase.is_none());
        let screen = draw(&tab, 100, 30);
        assert!(screen.contains("Loss Curve — Training"), "{screen}");
        assert!(screen.contains("1/100"), "{screen}");
        assert!(screen.contains("2.5000"));
        assert!(screen.contains("1/2"), "epoch 1 of 2: {screen}");
    }

    #[test]
    fn the_timing_panel_shows_what_the_trainer_measured_and_nothing_else() {
        let components = timing_components(&step(1, 1.0));
        assert_eq!(components, [("GPU fwd+bwd", 150.0), ("Optimizer", 30.0)]);
        let mut tab = DashboardTab::new();
        tab.push_step(step(1, 1.0));
        let screen = draw(&tab, 100, 30);
        assert!(screen.contains("GPU fwd+bwd"), "{screen}");
        assert!(screen.contains("Optimizer"));
        assert!(!screen.contains("ANE fwd"));
        assert!(screen.contains("300 steps/min"), "{screen}");
        for n in 2..=10 {
            let mut sample = step(n, 1.0);
            sample.gpu_fwd_bwd_ms = 0.0;
            sample.optimizer_ms = 0.0;
            tab.push_step(sample);
        }
        let screen = draw(&tab, 100, 31);
        assert!(screen.contains("200.0ms  (last 10 steps)"), "{screen}");
    }

    #[test]
    fn a_diverged_run_is_reported_not_hidden() {
        let mut tab = DashboardTab::new();
        tab.push_step(step(1, f64::NAN));
        tab.push_step(step(2, f64::INFINITY));
        let screen = draw(&tab, 100, 30);
        assert!(screen.contains("has diverged"), "{screen}");
        assert!(screen.contains("2 NaN/inf loss step(s)"), "{screen}");
        // Finite steps after it chart as usual and the warning stays in stats.
        tab.push_step(step(3, 4.0));
        let screen = draw(&tab, 100, 30);
        assert!(screen.contains("2 NaN/inf loss step(s)"), "{screen}");
    }

    #[test]
    fn pausing_ignores_steps_and_reset_clears_them() {
        let mut tab = DashboardTab::new();
        tab.push_step(step(1, 2.0));
        tab.toggle_pause();
        tab.push_step(step(2, 1.0));
        assert_eq!(tab.step_count(), 1);
        assert!(draw(&tab, 100, 30).contains("[PAUSED]"));
        tab.toggle_pause();
        tab.reset();
        assert_eq!(tab.step_count(), 0);
    }

    #[test]
    fn a_very_long_run_stays_bounded() {
        let mut tab = DashboardTab::new();
        for n in 0..40_000 {
            tab.push_step(step(n, 3.0 - (n as f64) * 1e-5));
        }
        assert!(tab.steps.len() <= MAX_STEPS * 2, "{}", tab.steps.len());
        assert!(tab.history.len() <= MAX_CHART_POINTS * 2);
        // The curve still reaches the last step.
        assert_eq!(tab.history.last().unwrap().step, 39_999);
        draw(&tab, 100, 30);
    }

    #[test]
    fn compaction_preserves_a_pinned_sample_and_zoom_is_bounded() {
        let mut tab = DashboardTab::new();
        for n in 0..32 {
            tab.push_step(step(n, n as f64));
        }
        tab.pin(7);
        tab.zoom(false);
        for n in 32..20500 {
            tab.push_step(step(n, n as f64));
        }
        let cursor = tab.cursor.unwrap();
        assert_eq!(tab.history[cursor].step, 7);
        assert!(tab.visible().contains(&cursor));
        assert_eq!(tab.visible().len(), 16);
        tab.reset();
        tab.zoom(true);
        tab.push_step(step(1, 1.));
        assert_eq!(tab.visible(), 0..1);
    }

    #[test]
    fn releasing_a_job_keeps_the_charts_but_stops_following() {
        let mut tab = DashboardTab::new();
        tab.follow("j1".into(), "Training");
        tab.push_step(step(1, 2.0));
        tab.release("other");
        assert_eq!(tab.following(), Some("j1"));
        tab.release("j1");
        assert_eq!(tab.following(), None);
        assert_eq!(tab.step_count(), 1);
    }

    #[test]
    fn the_loss_trend_reads_the_last_ten_steps() {
        let falling: Vec<StepMetrics> = (0..10).map(|n| step(n, 5.0 - n as f64 * 0.3)).collect();
        assert_eq!(loss_trend(&falling), " (decreasing)");
        let flat: Vec<StepMetrics> = (0..10).map(|n| step(n, 2.0)).collect();
        assert_eq!(loss_trend(&flat), " (plateau)");
        assert_eq!(loss_trend(&falling[..4]), "");
    }

    #[test]
    fn drawing_never_panics_at_any_size() {
        let mut tab = DashboardTab::new();
        for n in 0..30 {
            tab.push_step(step(n, 3.0 - n as f64 * 0.01));
        }
        for (w, h) in [
            (0, 0),
            (1, 1),
            (5, 3),
            (20, 8),
            (40, 12),
            (100, 4),
            (200, 60),
        ] {
            draw(&tab, w, h);
            draw(&DashboardTab::new(), w, h);
        }
    }
}
