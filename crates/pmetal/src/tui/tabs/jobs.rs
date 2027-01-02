//! Jobs tab: what is running, what ran this session, and finished runs on disk.
//!
//! The live part is the supervisor's: each job it runs has a row with its
//! status and a log that follows it. The history part is the output directories
//! of earlier runs, read in the background.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pmetal_supervisor::{EventKind, JobId, JobMetrics, ProcessStatus, Stream};
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Cell, Paragraph, Row, ScrollbarState, TableState, Widget, Wrap};

use crate::tui::mouse::{DividerId, HitTarget, PaneId, ScrollTarget, TableTarget, publish};
use crate::tui::tabs::{
    kv_line, panel_block, render_panel, render_table_interactive, table_next, table_prev,
    table_row_style,
};
use crate::tui::theme::theme;
use crate::tui::widgets::{LogView, format_duration};

/// Finished jobs of this session kept in the list.
const MAX_LIVE_ROWS: usize = 40;

/// A job of this session.
pub struct LiveJob {
    pub id: JobId,
    /// What started it ("Training", "Download").
    pub label: String,
    /// The command line.
    pub command: String,
    pub status: ProcessStatus,
    pub metrics: JobMetrics,
    pub phase: Option<String>,
    pub started: Instant,
    pub took: Option<Duration>,
    pub log: LogView,
}

impl LiveJob {
    fn status_word(&self) -> &'static str {
        match self.status {
            ProcessStatus::Running => "Running",
            ProcessStatus::Stopping => "Stopping",
            ProcessStatus::Completed { .. } => "Done",
            ProcessStatus::Failed { .. } => "Failed",
            ProcessStatus::Stopped => "Stopped",
            // A state this table has no word for yet: whether it is still going.
            _ if self.status.is_active() => "Running",
            _ => "Ended",
        }
    }

    fn status_style(&self) -> ratatui::style::Style {
        match self.status {
            ProcessStatus::Running | ProcessStatus::Stopping => theme().status_running,
            ProcessStatus::Completed { .. } => theme().status_success,
            ProcessStatus::Failed { .. } => theme().status_error,
            ProcessStatus::Stopped => theme().status_idle,
            _ if self.status.is_active() => theme().status_running,
            _ => theme().status_idle,
        }
    }
}

/// A finished run found on disk.
#[derive(Debug, Clone)]
pub struct JobEntry {
    pub id: String,
    pub model: String,
    pub output_dir: PathBuf,
    pub final_loss: Option<f64>,
    pub modified: std::time::SystemTime,
}

/// Which row is selected: a job of this session, or a finished run on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selection<'a> {
    Live(&'a str),
    History(usize),
}

/// Jobs tab state.
pub struct JobsTab {
    pub live: Vec<LiveJob>,
    pub history: Vec<JobEntry>,
    pub table_state: TableState,
    pub scrollbar_state: ScrollbarState,
    pub scanning: bool,
}

impl JobsTab {
    pub fn new() -> Self {
        Self {
            live: Vec::new(),
            history: Vec::new(),
            table_state: TableState::default(),
            scrollbar_state: ScrollbarState::default(),
            scanning: true,
        }
    }

    fn rows(&self) -> usize {
        self.live.len() + self.history.len()
    }

    // ── This session's jobs ─────────────────────────────────────────────

    /// A job was started.
    pub fn started(&mut self, id: JobId, label: impl Into<String>, command: String) {
        let mut log = LogView::new(crate::tui::widgets::DEFAULT_LOG_CAP);
        log.push(format!("$ {command}"), false);
        self.live.insert(
            0,
            LiveJob {
                id,
                label: label.into(),
                command,
                status: ProcessStatus::Running,
                metrics: JobMetrics::default(),
                phase: None,
                started: Instant::now(),
                took: None,
                log,
            },
        );
        // Make room by forgetting the oldest finished jobs.
        while self.live.len() > MAX_LIVE_ROWS {
            if let Some(pos) = self.live.iter().rposition(|j| !j.status.is_active()) {
                self.live.remove(pos);
            } else {
                break;
            }
        }
        if self.table_state.selected().is_none() {
            self.table_state.select(Some(0));
        } else if let Some(i) = self.table_state.selected() {
            // The new row went in at the top: the selection follows what it was on.
            self.table_state
                .select(Some((i + 1).min(self.rows().saturating_sub(1))));
        }
        self.sync_scrollbar();
    }

    /// IDs of live jobs still marked active in the Jobs tab.
    pub fn active_ids(&self) -> Vec<JobId> {
        self.live
            .iter()
            .filter(|j| j.status.is_active())
            .map(|j| j.id.clone())
            .collect()
    }

    /// Settle a live job row to its supervisor exit status, returning true if changed.
    pub fn settle(&mut self, id: &str, status: &ProcessStatus) -> bool {
        let Some(job) = self.live.iter_mut().find(|j| j.id == id) else {
            return false;
        };
        if !job.status.is_active() {
            return false;
        }
        job.status = status.clone();
        job.took = Some(job.started.elapsed());
        job.phase = None;
        true
    }

    /// Fold an event for one of this session's jobs into its row.
    pub fn apply(&mut self, id: &str, kind: &EventKind) {
        let Some(job) = self.live.iter_mut().find(|j| j.id == id) else {
            return;
        };
        match kind {
            EventKind::Output(line) => job
                .log
                .push(line.text.clone(), line.stream == Stream::Stderr),
            EventKind::Job(event) => {
                job.metrics.apply(event);
                if let pmetal_core::events::JobEvent::Phase { phase, .. } = event {
                    job.phase = Some(phase.message());
                }
            }
            EventKind::Exited(status) => {
                job.status = status.clone();
                job.took = Some(job.started.elapsed());
                job.phase = None;
            }
            // Its start, streamed text, and any event the row does not show.
            _ => {}
        }
    }

    // ── Finished runs on disk ───────────────────────────────────────────

    pub fn begin_scan(&mut self) {
        self.scanning = true;
    }

    pub fn set_history(&mut self, history: Vec<JobEntry>) {
        let selected = self.selected_history().map(|h| h.output_dir.clone());
        self.history = history;
        self.scanning = false;
        if let Some(path) = selected {
            if let Some(pos) = self.history.iter().position(|h| h.output_dir == path) {
                self.table_state.select(Some(self.live.len() + pos));
            }
        }
        if self.table_state.selected().is_none() && self.rows() > 0 {
            self.table_state.select(Some(0));
        }
        let max = self.rows().saturating_sub(1);
        if let Some(i) = self.table_state.selected() {
            self.table_state.select(Some(i.min(max)));
        }
        self.sync_scrollbar();
    }

    // ── Selection and scrolling ─────────────────────────────────────────

    fn sync_scrollbar(&mut self) {
        self.scrollbar_state =
            ScrollbarState::new(self.rows()).position(self.table_state.selected().unwrap_or(0));
    }

    pub fn next_row(&mut self) {
        let count = self.rows();
        table_next(&mut self.table_state, &mut self.scrollbar_state, count);
    }

    pub fn prev_row(&mut self) {
        let count = self.rows();
        table_prev(&mut self.table_state, &mut self.scrollbar_state, count);
    }

    pub fn selection(&self) -> Option<Selection<'_>> {
        let i = self.table_state.selected()?;
        if i < self.live.len() {
            Some(Selection::Live(&self.live[i].id))
        } else if i - self.live.len() < self.history.len() {
            Some(Selection::History(i - self.live.len()))
        } else {
            None
        }
    }

    pub fn selected_live(&self) -> Option<&LiveJob> {
        match self.selection()? {
            Selection::Live(id) => self.live.iter().find(|j| j.id == id),
            Selection::History(_) => None,
        }
    }

    fn selected_live_mut(&mut self) -> Option<&mut LiveJob> {
        let i = self.table_state.selected()?;
        self.live.get_mut(i)
    }

    pub fn selected_history(&self) -> Option<&JobEntry> {
        match self.selection()? {
            Selection::History(i) => self.history.get(i),
            Selection::Live(_) => None,
        }
    }

    pub fn scroll_log_up(&mut self, rows: usize) {
        if let Some(job) = self.selected_live_mut() {
            job.log.scroll_up(rows);
        }
    }

    pub fn scroll_log_down(&mut self, rows: usize) {
        if let Some(job) = self.selected_live_mut() {
            job.log.scroll_down(rows);
        }
    }

    pub fn follow_log(&mut self) {
        if let Some(job) = self.selected_live_mut() {
            job.log.follow();
        }
    }

    pub fn select_row(&mut self, row: usize) {
        if row < self.rows() {
            self.table_state.select(Some(row));
            self.sync_scrollbar();
        }
    }

    pub fn scroll_to_offset(&mut self, offset: usize) {
        let count = self.rows();
        if count > 0 {
            *self.table_state.offset_mut() = offset.min(count.saturating_sub(1));
        }
    }
}

impl Default for JobsTab {
    fn default() -> Self {
        Self::new()
    }
}

impl Widget for &mut JobsTab {
    fn render(self, area: Rect, buf: &mut Buffer) {
        self.render_with_split(area, buf, 40);
    }
}

impl JobsTab {
    pub fn render_with_split(&mut self, area: Rect, buf: &mut Buffer, split_pct: u16) {
        let pct = split_pct.clamp(25, 75);
        let [table_area, detail_area] = Layout::vertical([
            Constraint::Percentage(pct),
            Constraint::Percentage(100 - pct),
        ])
        .areas(area);

        self.render_table(table_area, buf);
        self.render_detail(detail_area, buf);
        publish(
            Rect::new(area.x, table_area.bottom().saturating_sub(1), area.width, 2),
            HitTarget::Divider {
                id: DividerId::JobsSplit,
                vertical: false,
            },
        );
    }
}

impl JobsTab {
    fn render_table(&mut self, area: Rect, buf: &mut Buffer) {
        let block = panel_block(format!(
            " Jobs ({} this session, {} finished runs) ",
            self.live.len(),
            self.history.len()
        ));

        if self.rows() == 0 {
            let text = if self.scanning {
                "\n  Looking for finished runs..."
            } else {
                "\n  Nothing has run yet. Jobs you start appear here, with their output."
            };
            Paragraph::new(text)
                .style(theme().text_muted)
                .block(block)
                .render(area, buf);
            return;
        }

        let header = Row::new(vec!["Job", "What", "Status", "Loss / progress", "When"])
            .style(theme().table_header)
            .height(1);

        let mut rows: Vec<Row<'_>> = Vec::new();
        for (i, job) in self.live.iter().enumerate() {
            let progress = match (job.metrics.last_step, job.metrics.total_steps) {
                (Some(step), Some(total)) => format!("{step}/{total}"),
                (Some(step), None) => format!("step {step}"),
                _ => job.phase.clone().unwrap_or_else(|| "-".to_string()),
            };
            let progress = match job.metrics.last_loss {
                Some(loss) => format!("{progress}  loss {loss:.3}"),
                None => progress,
            };
            let elapsed = job.took.unwrap_or_else(|| job.started.elapsed());
            rows.push(
                Row::new(vec![
                    Cell::new(job.label.clone()),
                    Cell::new(job.command.clone()),
                    Cell::new(Span::styled(job.status_word(), job.status_style())),
                    Cell::new(progress),
                    Cell::new(format_duration(elapsed)),
                ])
                .style(table_row_style(i)),
            );
        }
        for (j, entry) in self.history.iter().enumerate() {
            rows.push(
                Row::new(vec![
                    Cell::new(entry.id.clone()),
                    Cell::new(entry.model.clone()),
                    Cell::new(Span::styled("Finished", theme().status_idle)),
                    Cell::new(
                        entry
                            .final_loss
                            .map_or("-".to_string(), |l| format!("loss {l:.4}")),
                    ),
                    Cell::new(age(entry.modified)),
                ])
                .style(table_row_style(self.live.len() + j)),
            );
        }

        publish(area, HitTarget::Pane(PaneId::JobsTable));
        render_table_interactive(
            rows,
            header,
            [
                Constraint::Length(18),
                Constraint::Fill(1),
                Constraint::Length(9),
                Constraint::Length(24),
                Constraint::Length(10),
            ],
            block,
            area,
            buf,
            &mut self.table_state,
            &mut self.scrollbar_state,
            Some((TableTarget::Jobs, ScrollTarget::JobsTable)),
        );
    }

    fn render_detail(&mut self, area: Rect, buf: &mut Buffer) {
        publish(area, HitTarget::Pane(PaneId::JobsDetail));
        if let Some(i) = self.table_state.selected() {
            if i < self.live.len() {
                let job = &mut self.live[i];
                let [info_area, log_area] =
                    Layout::horizontal([Constraint::Percentage(35), Constraint::Percentage(65)])
                        .areas(area);
                render_live_info(job, info_area, buf);
                job.log
                    .render_in_pane(log_area, buf, "Log", PaneId::JobsDetail);
                return;
            }
        }
        let inner = render_panel(" Details ", area, buf);
        match self.selected_history() {
            Some(entry) => {
                let lines = vec![
                    kv_line("Run:", 8, entry.id.clone(), theme().kv_value),
                    kv_line("Model:", 8, entry.model.clone(), theme().kv_value),
                    kv_line(
                        "Output:",
                        8,
                        entry.output_dir.display().to_string(),
                        theme().text_dim,
                    ),
                    kv_line(
                        "Loss:",
                        8,
                        entry
                            .final_loss
                            .map_or("not recorded".to_string(), |l| format!("{l:.4}")),
                        theme().text_success,
                    ),
                    Line::from(""),
                    Line::from(Span::styled(
                        "The output of a run from an earlier session is not kept.",
                        theme().text_muted,
                    )),
                ];
                Paragraph::new(lines)
                    .wrap(Wrap { trim: false })
                    .render(inner, buf);
            }
            None => {
                Paragraph::new("Select a job to see its output")
                    .style(theme().text_muted)
                    .render(inner, buf);
            }
        }
    }
}

fn render_live_info(job: &LiveJob, area: Rect, buf: &mut Buffer) {
    let inner = render_panel(" Info ", area, buf);
    let mut lines = vec![
        kv_line("Job:", 9, job.label.clone(), theme().kv_value),
        kv_line("Status:", 9, job.status_word(), job.status_style()),
        kv_line(
            "Elapsed:",
            9,
            format_duration(job.took.unwrap_or_else(|| job.started.elapsed())),
            theme().text_dim,
        ),
    ];
    if let ProcessStatus::Failed { error, .. } = &job.status {
        lines.push(kv_line("Error:", 9, error.clone(), theme().text_error));
    }
    if let Some(phase) = &job.phase {
        lines.push(kv_line("Phase:", 9, phase.clone(), theme().text_warning));
    }
    let m = &job.metrics;
    if let Some(step) = m.last_step {
        let steps = m
            .total_steps
            .map_or(step.to_string(), |t| format!("{step}/{t}"));
        lines.push(kv_line("Step:", 9, steps, theme().kv_value));
    }
    if let Some(loss) = m.last_loss {
        lines.push(kv_line("Loss:", 9, format!("{loss:.4}"), theme().kv_value));
    }
    if let Some(eval) = m.eval_loss {
        lines.push(kv_line("Eval:", 9, format!("{eval:.4}"), theme().kv_value));
    }
    if let Some(tps) = m.tokens_per_second {
        lines.push(kv_line(
            "Tok/sec:",
            9,
            format!("{tps:.0}"),
            theme().kv_value,
        ));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        job.command.clone(),
        theme().text_muted,
    )));
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .render(inner, buf);
}

fn age(time: std::time::SystemTime) -> String {
    let secs = time.elapsed().unwrap_or_default().as_secs();
    if secs < 3600 {
        format!("{}m ago", secs / 60)
    } else if secs < 86_400 {
        format!("{}h ago", secs / 3600)
    } else {
        format!("{}d ago", secs / 86_400)
    }
}

// ── Finished runs on disk ───────────────────────────────────────────────

/// The directories finished runs are found under: `./output` and, where
/// earlier versions put them, `~/.pmetal/output`.
pub fn history_roots() -> Vec<PathBuf> {
    let mut roots = vec![PathBuf::from("./output")];
    if let Some(home) = dirs::home_dir() {
        roots.push(home.join(".pmetal").join("output"));
    }
    roots
}

/// Find the finished runs under `roots`, newest first. Blocking.
pub fn scan_history(roots: &[PathBuf]) -> Vec<JobEntry> {
    let mut found = Vec::new();
    for root in roots {
        collect_runs(root, &mut found, 0);
    }
    found.sort_by_key(|e| std::cmp::Reverse(e.modified));
    found
}

fn collect_runs(dir: &Path, out: &mut Vec<JobEntry>, depth: usize) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if !path.is_dir() || name.starts_with('.') || name == "checkpoints" {
            continue;
        }
        if looks_like_a_run(&path) {
            let meta = read_run_meta(&path);
            out.push(JobEntry {
                id: name,
                model: meta.0.unwrap_or_else(|| "-".to_string()),
                final_loss: meta.1,
                modified: std::fs::metadata(&path)
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH),
                output_dir: path,
            });
        } else if depth < 2 {
            collect_runs(&path, out, depth + 1);
        }
    }
}

/// A run's output: adapter files, trainer arguments, or weights.
fn looks_like_a_run(path: &Path) -> bool {
    path.join("adapter_config.json").exists()
        || path.join("training_args.json").exists()
        || pmetal_core::TrainingInfo::path_in(path).exists()
        || std::fs::read_dir(path).is_ok_and(|entries| {
            entries
                .flatten()
                .any(|e| e.file_name().to_string_lossy().ends_with(".safetensors"))
        })
}

/// The base model and the last loss a run recorded.
fn read_run_meta(path: &Path) -> (Option<String>, Option<f64>) {
    let json = |file: &str| -> Option<serde_json::Value> {
        serde_json::from_str(&std::fs::read_to_string(path.join(file)).ok()?).ok()
    };
    let model = pmetal_core::TrainingInfo::read(path)
        .and_then(|info| info.base_model)
        .or_else(|| {
            let j = json("adapter_config.json")?;
            j["base_model_name_or_path"]
                .as_str()
                .or_else(|| j["base_model"].as_str())
                .map(String::from)
        })
        .or_else(|| {
            json("training_args.json")?["model_name_or_path"]
                .as_str()
                .map(String::from)
        });
    let loss = last_loss(&path.join("metrics.jsonl"))
        .or_else(|| json("training_args.json").and_then(|j| j["final_loss"].as_f64()));
    (model, loss)
}

/// The loss of the last step in a metrics file, read from its tail.
fn last_loss(file: &Path) -> Option<f64> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(file).ok()?;
    let len = f.metadata().ok()?.len();
    let from = len.saturating_sub(16 * 1024);
    f.seek(SeekFrom::Start(from)).ok()?;
    let mut tail = Vec::new();
    f.read_to_end(&mut tail).ok()?;
    let text = String::from_utf8_lossy(&tail);
    text.lines()
        .rev()
        .find_map(|line| match pmetal_supervisor::parse_record(line, "")? {
            pmetal_core::events::JobEvent::Metric {
                payload: pmetal_core::events::MetricPayload::Step(step),
                ..
            } if step.loss.is_finite() => Some(step.loss),
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::tabs::test_util::{render_screen, write_file as write};
    use pmetal_supervisor::LogLine;

    fn screen(tab: &mut JobsTab, w: u16, h: u16) -> String {
        render_screen(w, h, |area, buf| tab.render(area, buf))
    }

    #[test]
    fn a_job_of_this_session_shows_its_progress_and_its_output() {
        let mut tab = JobsTab::new();
        tab.set_history(Vec::new());
        tab.started("j1".into(), "Training", "pmetal train --model m".into());
        tab.apply(
            "j1",
            &EventKind::Output(LogLine {
                seq: 0,
                stream: Stream::Stdout,
                text: "loading weights".into(),
            }),
        );
        let mut step = pmetal_core::StepMetrics::default();
        step.step = 7;
        step.total_steps = 70;
        step.loss = 1.5;
        tab.apply(
            "j1",
            &EventKind::Job(pmetal_core::events::JobEvent::Metric {
                job_id: "j1".into(),
                payload: pmetal_core::events::MetricPayload::Step(step),
            }),
        );
        let text = screen(&mut tab, 140, 36);
        assert!(text.contains("Training"), "{text}");
        assert!(text.contains("Running"));
        assert!(
            text.contains("7/70") && text.contains("loss 1.500"),
            "{text}"
        );
        assert!(text.contains("loading weights"), "{text}");

        tab.apply(
            "j1",
            &EventKind::Exited(ProcessStatus::Failed {
                exit_code: 2,
                error: "out of memory".into(),
            }),
        );
        let text = screen(&mut tab, 140, 36);
        assert!(
            text.contains("Failed") && text.contains("out of memory"),
            "{text}"
        );
    }

    #[test]
    fn the_newest_job_is_on_top_and_old_finished_ones_make_room() {
        let mut tab = JobsTab::new();
        for n in 0..(MAX_LIVE_ROWS + 5) {
            tab.started(format!("j{n}"), "Eval", format!("pmetal eval {n}"));
            tab.apply(
                &format!("j{n}"),
                &EventKind::Exited(ProcessStatus::Completed { exit_code: 0 }),
            );
        }
        assert_eq!(tab.live.len(), MAX_LIVE_ROWS);
        assert_eq!(tab.live[0].id, format!("j{}", MAX_LIVE_ROWS + 4));
        // A running job is never the one forgotten.
        tab.started("run".into(), "Serve", "pmetal serve".into());
        assert!(tab.live.iter().any(|j| j.id == "run"));
    }

    #[test]
    fn selection_reaches_both_the_session_and_the_history() {
        let mut tab = JobsTab::new();
        tab.set_history(vec![JobEntry {
            id: "old".into(),
            model: "m".into(),
            output_dir: PathBuf::from("/o/old"),
            final_loss: Some(0.25),
            modified: std::time::SystemTime::now(),
        }]);
        assert_eq!(tab.selection(), Some(Selection::History(0)));
        tab.started("j1".into(), "Quantize", "pmetal quantize".into());
        // The selection stayed on the old run when the new job went above it.
        assert_eq!(tab.selection(), Some(Selection::History(0)));
        tab.prev_row();
        assert_eq!(tab.selection(), Some(Selection::Live("j1")));
        assert!(tab.selected_history().is_none());
        tab.next_row();
        assert_eq!(tab.selected_history().unwrap().id, "old");
        let text = screen(&mut tab, 140, 36);
        assert!(text.contains("0.2500"), "{text}");
    }

    #[test]
    fn a_log_scrolls_while_new_lines_arrive() {
        let mut tab = JobsTab::new();
        tab.started("j".into(), "Serve", "pmetal serve".into());
        for n in 0..50 {
            tab.apply(
                "j",
                &EventKind::Output(LogLine {
                    seq: n,
                    stream: Stream::Stdout,
                    text: format!("line {n}"),
                }),
            );
        }
        tab.scroll_log_up(10);
        assert!(!tab.live[0].log.is_following());
        tab.follow_log();
        assert!(tab.live[0].log.is_following());
        // History rows have no log to scroll, and that is not an error.
        tab.set_history(vec![]);
        tab.scroll_log_down(3);
    }

    #[test]
    fn finished_runs_are_found_with_their_base_model_and_last_loss() {
        let root = tempfile::tempdir().unwrap();
        let r = root.path();
        write(
            &r.join("output/a--lora/training_info.json"),
            r#"{"base_model":"org/base"}"#,
        );
        write(
            &r.join("output/a--lora/metrics.jsonl"),
            "{\"step\":1,\"loss\":3.0}\n{\"event\":\"epoch_end\",\"loss\":2.0}\n{\"step\":2,\"loss\":2.5}\n",
        );
        write(
            &r.join("output/nested/b/adapter_config.json"),
            r#"{"base_model_name_or_path":"org/other"}"#,
        );
        write(&r.join("output/not-a-run/readme.txt"), "x");
        write(&r.join("output/.hidden/adapter_config.json"), "{}");
        let runs = scan_history(&[r.join("output")]);
        let mut by_id: Vec<(&str, &str, Option<f64>)> = runs
            .iter()
            .map(|e| (e.id.as_str(), e.model.as_str(), e.final_loss))
            .collect();
        by_id.sort_by_key(|x| x.0);
        assert_eq!(
            by_id,
            [("a--lora", "org/base", Some(2.5)), ("b", "org/other", None)]
        );
    }

    #[test]
    fn the_tab_draws_at_any_size() {
        let mut tab = JobsTab::new();
        tab.started("j".into(), "Train", "pmetal train".into());
        for &(w, h) in &[(0, 0), (1, 1), (30, 8), (80, 24), (200, 60)] {
            screen(&mut tab, w, h);
            screen(&mut JobsTab::new(), w, h);
        }
    }
}
