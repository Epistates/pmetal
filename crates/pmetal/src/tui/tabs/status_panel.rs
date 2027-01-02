//! The status box and the standard two-column layout of a job tab.

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Gauge, Paragraph, Sparkline, Widget, Wrap};

use crate::tui::mouse::{DividerId, HitTarget, is_hovered, publish};
use crate::tui::tabs::dashboard::{Telemetry, render_timing};
use crate::tui::tabs::panel::{JobPanel, RunState};
use crate::tui::theme::{chart, theme};
use crate::tui::widgets::{StatusTone, format_duration, status_line};

/// The tone and word for a run state.
fn tone_of(run: &RunState) -> (StatusTone, &'static str) {
    match run {
        RunState::Idle => (StatusTone::Idle, "Idle"),
        RunState::Running { .. } => (StatusTone::Running, "Running"),
        RunState::Completed { .. } => (StatusTone::Completed, "Completed"),
        RunState::Failed(_) => (StatusTone::Failed, "Failed"),
        RunState::Stopped => (StatusTone::Idle, "Stopped"),
    }
}

/// The status line and the lines under it that every job tab shows: how long a
/// run has gone, what it is doing, how it ended.
pub fn status_lines(panel: &JobPanel) -> Vec<Line<'static>> {
    let (tone, word) = tone_of(&panel.run);
    let mut lines = Vec::new();
    match &panel.run {
        RunState::Idle => {
            lines.push(status_line(tone, word, None));
            let visible = panel.form.visibility_mask();
            let fields = panel
                .form
                .fields
                .iter()
                .zip(&visible)
                .filter(|(_, v)| **v)
                .map(|(f, _)| f);
            let missing = fields
                .clone()
                .filter(|f| f.required && f.value.is_empty())
                .count();
            let count = fields.count();
            lines.push(Line::from(vec![
                Span::styled(format!("  {count} fields  "), theme().text_dim),
                if missing > 0 {
                    Span::styled(
                        format!("{missing} required inputs missing"),
                        theme().text_warning,
                    )
                } else {
                    Span::styled("Review configuration", theme().text_success)
                },
            ]));
        }
        RunState::Running { since, phase } => {
            let elapsed = format_duration(since.elapsed());
            lines.push(status_line(tone, word, Some(&elapsed)));
            if let Some(phase) = phase {
                lines.push(Line::from(Span::styled(
                    format!("  {phase}"),
                    theme().text_warning,
                )));
            }
        }
        RunState::Completed { took } => {
            let detail = format!("in {}", format_duration(*took));
            lines.push(status_line(tone, word, Some(&detail)));
        }
        RunState::Failed(message) => {
            lines.push(status_line(tone, word, None));
            for line in message.lines().take(6) {
                lines.push(Line::from(Span::styled(
                    format!("  {line}"),
                    theme().text_error,
                )));
            }
            lines.push(Line::from(Span::styled(
                "  The log has the job's output",
                theme().text_muted,
            )));
        }
        RunState::Stopped => {
            lines.push(status_line(tone, word, Some("stopped on request")));
        }
    }
    lines
}

/// Draw `lines` in a bordered "Status" box.
pub fn render_status_box(lines: Vec<Line<'static>>, area: Rect, buf: &mut Buffer) {
    let block = Block::default()
        .title(" Status ")
        .title_style(theme().block_title)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block);
    let inner = block.inner(area);
    block.render(area, buf);
    Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .render(inner, buf);
}

/// The standard job tab: the form on the left, and on the right the status
/// box (`status_height` rows, `extra` lines after the common ones) over the
/// job's log.
pub fn render_standard(
    panel: &mut JobPanel,
    area: Rect,
    buf: &mut Buffer,
    status_height: u16,
    extra: Vec<Line<'static>>,
    log_title: &str,
) {
    let pct = panel.form.split_pct.clamp(25, 75);
    let [config_area, right_area] = Layout::horizontal([
        Constraint::Percentage(pct),
        Constraint::Percentage(100 - pct),
    ])
    .areas(area);
    panel
        .form
        .render_list(config_area, buf, &format!("{} Configuration", panel.title));
    let [status_area, log_area] =
        Layout::vertical([Constraint::Length(status_height), Constraint::Min(0)]).areas(right_area);
    let mut lines = status_lines(panel);
    lines.extend(extra);
    render_status_box(lines, status_area, buf);
    if matches!(panel.run, RunState::Idle) && panel.log.is_empty() && log_area.height >= 6 {
        let inner = crate::tui::tabs::render_panel(" Run setup ", log_area, buf);
        render_setup(panel, inner, buf);
    } else {
        panel.log.render(log_area, buf, log_title);
    }
    publish(
        Rect::new(
            config_area.right().saturating_sub(1),
            area.y,
            2,
            area.height,
        ),
        HitTarget::Divider {
            id: DividerId::FormSplit,
            vertical: true,
        },
    );
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------

/// The status box of a tab that trains: progress, loss, throughput and the
/// timing of the newest step while it runs, the result when it is done.
pub fn render_training_status(
    panel: &JobPanel,
    telemetry: &Telemetry<'_>,
    area: Rect,
    buf: &mut Buffer,
) {
    let (title, title_style) = match &panel.run {
        RunState::Running { .. } => (" Training Monitor ", theme().status_running),
        RunState::Completed { .. } => (" Training Complete ", theme().status_success),
        RunState::Failed(_) => (" Training Failed ", theme().status_error),
        RunState::Stopped => (" Training Stopped ", theme().status_idle),
        RunState::Idle => (" Status ", theme().block_title),
    };
    let block = Block::default()
        .title(title)
        .title_style(title_style)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(if panel.is_running() {
            theme().block_focused
        } else {
            theme().block
        });
    let inner = block.inner(area);
    block.render(area, buf);
    if inner.height == 0 || inner.width == 0 {
        return;
    }

    // The charts are the monitor's; they are this tab's only while the monitor
    // follows this tab's job.
    let own = telemetry.is_of(panel.job.as_deref());
    let steps = if own { telemetry.steps } else { &[] };
    let m = &panel.metrics;

    match &panel.run {
        RunState::Idle | RunState::Failed(_) | RunState::Stopped => {
            let lines = status_lines(panel);
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .render(inner, buf);
            if matches!(panel.run, RunState::Idle) && inner.height >= 6 {
                render_setup(
                    panel,
                    Rect::new(inner.x, inner.y + 3, inner.width, inner.height - 3),
                    buf,
                );
            }
            if matches!(panel.run, RunState::Stopped | RunState::Failed(_)) && m.last_step.is_some()
            {
                // What it had reached before it ended.
                let y = inner.y + (status_lines(panel).len() as u16 + 1).min(inner.height - 1);
                if y < inner.bottom() {
                    Line::from(Span::styled(
                        format!(
                            "  Reached step {} (loss {})",
                            m.last_step.unwrap_or(0),
                            m.last_loss.map_or("-".to_string(), |l| format!("{l:.4}"))
                        ),
                        theme().text_dim,
                    ))
                    .render(Rect::new(inner.x, y, inner.width, 1), buf);
                }
            }
        }
        RunState::Running { since, phase } => {
            let [stats_area, spark_area, timing_area, hint_area] = Layout::vertical([
                Constraint::Length(8),
                Constraint::Length(5),
                Constraint::Fill(1),
                Constraint::Length(1),
            ])
            .areas(inner);

            let epoch = match (m.epoch, m.total_epochs) {
                (Some(e), Some(t)) => format!("Epoch {e:.0}/{t}"),
                (Some(e), None) => format!("Epoch {e:.0}"),
                _ => String::new(),
            };
            let headline = vec![
                Span::styled("  ", theme().text),
                Span::styled("● Running", theme().status_running),
                Span::styled(
                    format!("  {}", format_duration(since.elapsed())),
                    theme().text_dim,
                ),
                Span::styled(
                    if epoch.is_empty() {
                        String::new()
                    } else {
                        format!("  |  {epoch}")
                    },
                    theme().status_running,
                ),
            ];
            let mut lines = vec![Line::from(headline), Line::from("")];
            // Progress: a gauge when the total is known.
            let step = m.last_step.unwrap_or(0);
            let progress = match m.total_steps {
                Some(total) if total > 0 => {
                    let ratio = (step as f64 / total as f64).clamp(0.0, 1.0);
                    Some((ratio, format!("{step}/{total} ({:.1}%)", ratio * 100.0)))
                }
                _ => None,
            };
            if let Some((ratio, label)) = &progress {
                if stats_area.height > 2 && stats_area.width > 2 {
                    Gauge::default()
                        .gauge_style(chart(1))
                        .ratio(*ratio)
                        .label(Span::styled(label.clone(), theme().text))
                        .render(
                            Rect::new(
                                stats_area.x + 1,
                                stats_area.y + 2,
                                stats_area.width.saturating_sub(2),
                                1,
                            ),
                            buf,
                        );
                }
                lines.push(Line::from(""));
            } else if m.last_step.is_some() {
                lines.push(Line::from(vec![
                    Span::styled("  Step:     ", theme().kv_key),
                    Span::styled(format!("{step}"), theme().kv_value),
                ]));
            } else if let Some(phase) = phase {
                lines.push(Line::from(Span::styled(
                    format!("  {phase}"),
                    theme().text_warning,
                )));
            } else {
                lines.push(Line::from(Span::styled(
                    "  Waiting for the first step…",
                    theme().text_muted,
                )));
            }
            if let Some(loss) = m.last_loss {
                let trend = trend_of(steps);
                lines.push(Line::from(vec![
                    Span::styled("  Loss:     ", theme().kv_key),
                    Span::styled(format!("{loss:.4}"), theme().kv_value),
                    Span::styled(trend, theme().text_dim),
                ]));
            }
            if let Some(lr) = m.last_lr {
                lines.push(Line::from(vec![
                    Span::styled("  LR:       ", theme().kv_key),
                    Span::styled(format!("{lr:.2e}"), theme().kv_value),
                ]));
            }
            if let Some(tps) = m.tokens_per_second {
                lines.push(Line::from(vec![
                    Span::styled("  Tok/sec:  ", theme().kv_key),
                    Span::styled(format!("{tps:.0}"), theme().kv_value),
                ]));
            }
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .render(stats_area, buf);

            render_loss_sparkline(
                telemetry.steps.iter().map(|s| s.loss),
                own,
                " Loss Trend ",
                spark_area,
                buf,
            );
            render_timing(steps.last(), steps, timing_area, buf);
            use crate::tui::widgets::controls::{key, strip};
            strip(
                hint_area,
                buf,
                &[
                    ("Monitor", HitTarget::Tab(crate::tui::tabs::Tab::Dashboard)),
                    ("Set LR", key("L")),
                    ("Checkpoint", key("C")),
                    ("Stop", key("x")),
                ],
            );
        }
        RunState::Completed { took } => {
            let [stats_area, spark_area] =
                Layout::vertical([Constraint::Length(8), Constraint::Fill(1)]).areas(inner);
            let value = |v: Option<f64>| v.map_or("-".to_string(), |v| format!("{v:.4}"));
            let lines = vec![
                Line::from(Span::styled("  ✓ Completed", theme().status_success)),
                Line::from(""),
                Line::from(vec![
                    Span::styled("  Steps:      ", theme().kv_key),
                    Span::styled(
                        m.last_step.map_or("-".to_string(), |s| s.to_string()),
                        theme().kv_value,
                    ),
                ]),
                Line::from(vec![
                    Span::styled("  Final loss: ", theme().kv_key),
                    Span::styled(value(m.last_loss), theme().text_success),
                ]),
                Line::from(vec![
                    Span::styled("  Eval loss:  ", theme().kv_key),
                    Span::styled(value(m.eval_loss), theme().text_dim),
                ]),
                Line::from(vec![
                    Span::styled("  Took:       ", theme().kv_key),
                    Span::styled(format_duration(*took), theme().text_dim),
                ]),
            ];
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .render(stats_area, buf);
            render_loss_sparkline(
                telemetry.steps.iter().map(|s| s.loss),
                own,
                " Loss Curve ",
                spark_area,
                buf,
            );
        }
    }
}

/// A sparkline of the loss, scaled to its own range, from the last 60 points.
fn render_loss_sparkline(
    loss: impl Iterator<Item = f64>,
    own: bool,
    title: &str,
    area: Rect,
    buf: &mut Buffer,
) {
    let block = Block::default()
        .title(title.to_string())
        .title_style(theme().block_title)
        .borders(Borders::ALL)
        .border_type(ratatui::widgets::BorderType::Rounded)
        .border_style(theme().block);
    let values: Vec<f64> = if own { loss.collect() } else { Vec::new() };
    if values.is_empty() {
        block.render(area, buf);
        return;
    }
    let start = values
        .len()
        .saturating_sub(area.width.saturating_sub(2).min(60) as usize);
    let window = &values[start..];
    let min = window.iter().copied().fold(f64::INFINITY, f64::min);
    let max = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let range = (max - min).max(0.001);
    let scaled: Vec<u64> = window
        .iter()
        .map(|v| (((v - min) / range) * 100.0) as u64)
        .collect();
    Sparkline::default()
        .block(block)
        .data(&scaled)
        .max(100)
        .style(chart(0))
        .render(area, buf);
}

fn trend_of(steps: &[pmetal_core::StepMetrics]) -> &'static str {
    if steps.len() < 10 {
        return "";
    }
    let mean =
        |s: &[pmetal_core::StepMetrics]| s.iter().map(|s| s.loss).sum::<f64>() / s.len() as f64;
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

/// Navigation only. Validation and final confirmation still use the job spec.
fn render_setup(panel: &JobPanel, area: Rect, buf: &mut Buffer) {
    use crate::tui::widgets::controls::{key, strip};
    let t = theme();
    let [actions, _, body] = Layout::vertical([
        Constraint::Length(1),
        Constraint::Length(1),
        Constraint::Fill(1),
    ])
    .areas(area);
    let form = &panel.form;
    if form.filtering || form.is_editing() {
        strip(
            actions,
            buf,
            &[("Apply", key("Enter")), ("Cancel", key("Esc"))],
        );
    } else {
        strip(
            actions,
            buf,
            &[
                ("Review run", key("S")),
                ("Filter", key("/")),
                ("Recipes", key("P")),
            ],
        );
    }
    let mask = form.visibility_mask();
    let mut sections: Vec<(&str, usize, usize, usize)> = Vec::new();
    for (i, f) in form.fields.iter().enumerate() {
        if !mask[i] || matches!(f.kind, crate::tui::widgets::FieldKind::ReadOnly) {
            continue;
        }
        let pos = sections
            .iter()
            .position(|s| s.0 == f.section)
            .unwrap_or_else(|| {
                sections.push((&f.section, i, 0, 0));
                sections.len() - 1
            });
        let entry = &mut sections[pos];
        entry.2 += 1;
        if f.required && f.value.is_empty() {
            if entry.3 == 0 {
                entry.1 = i
            }
            entry.3 += 1;
        }
    }
    sections.sort_by_key(|s| s.3 == 0);
    for (y, (section, idx, count, missing)) in
        sections.into_iter().take(body.height as usize).enumerate()
    {
        let r = Rect::new(body.x, body.y + y as u16, body.width, 1);
        let active = form.current().is_some_and(|f| f.section == section);
        let note = if missing > 0 {
            format!("{missing} missing ")
        } else {
            format!("{count} {} ", if count == 1 { "field" } else { "fields" })
        };
        let [name, info] =
            Layout::horizontal([Constraint::Fill(1), Constraint::Length(note.len() as u16)])
                .areas(r);
        let style = if active { t.block_title } else { t.text };
        Line::styled(
            format!("  {} {section}", if active { "▸" } else { "·" }),
            style,
        )
        .render(name, buf);
        Line::styled(
            note,
            if missing > 0 {
                t.text_warning
            } else {
                t.text_dim
            },
        )
        .render(info, buf);
        if !form.filtering && !form.is_editing() && form.filter_query.is_empty() {
            if is_hovered(r) {
                buf.set_style(r, t.hover);
            }
            publish(r, HitTarget::FormRow(idx));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_core::jobs::TrainSpec;
    use std::time::{Duration, Instant};

    fn screen(panel: &JobPanel, telemetry: &Telemetry<'_>, w: u16, h: u16) -> String {
        let area = Rect::new(0, 0, w, h);
        let mut buf = Buffer::empty(area);
        render_training_status(panel, telemetry, area, &mut buf);
        (0..h)
            .map(|y| (0..w).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    fn panel() -> JobPanel {
        JobPanel::new::<TrainSpec>("Training")
    }

    #[test]
    fn an_idle_tab_says_how_to_start() {
        let text = screen(&panel(), &Telemetry::none(), 60, 20);
        assert!(text.contains("Idle"), "{text}");
        assert!(text.contains("fields") && text.contains("Review"), "{text}");
    }

    #[test]
    fn a_running_job_shows_its_progress_from_its_own_metrics() {
        let mut p = panel();
        p.job = Some("j1".into());
        p.run = RunState::Running {
            since: Instant::now(),
            phase: None,
        };
        p.metrics.last_step = Some(25);
        p.metrics.total_steps = Some(100);
        p.metrics.last_loss = Some(1.2345);
        p.metrics.epoch = Some(1.0);
        p.metrics.total_epochs = Some(3);
        p.metrics.tokens_per_second = Some(842.0);
        let text = screen(&p, &Telemetry::none(), 70, 30);
        assert!(text.contains("Training Monitor"), "{text}");
        assert!(text.contains("25/100 (25.0%)"), "{text}");
        assert!(text.contains("1.2345"));
        assert!(text.contains("Epoch 1/3"));
        assert!(text.contains("842"));
    }

    #[test]
    fn a_job_that_has_not_stepped_shows_what_it_is_doing() {
        let mut p = panel();
        p.run = RunState::Running {
            since: Instant::now(),
            phase: Some("Loading model…".into()),
        };
        let text = screen(&p, &Telemetry::none(), 70, 30);
        assert!(text.contains("Loading model…"), "{text}");
    }

    #[test]
    fn a_finished_job_shows_its_result_and_a_failed_one_its_reason() {
        let mut p = panel();
        p.run = RunState::Completed {
            took: Duration::from_secs(95),
        };
        p.metrics.last_step = Some(100);
        p.metrics.last_loss = Some(0.5);
        p.metrics.eval_loss = Some(0.75);
        let text = screen(&p, &Telemetry::none(), 70, 30);
        assert!(
            text.contains("Training Complete") && text.contains("0.5000"),
            "{text}"
        );
        assert!(text.contains("0.7500") && text.contains("1m 35s"), "{text}");

        p.run = RunState::Failed("out of memory\nwhile loading shard 3".into());
        p.metrics.last_step = Some(12);
        p.metrics.last_loss = Some(2.0);
        let text = screen(&p, &Telemetry::none(), 70, 30);
        assert!(text.contains("Training Failed"), "{text}");
        assert!(
            text.contains("out of memory") && text.contains("shard 3"),
            "{text}"
        );
        assert!(text.contains("Reached step 12"), "{text}");
    }

    #[test]
    fn charts_belong_to_the_job_the_monitor_follows() {
        let mut step = pmetal_core::StepMetrics::default();
        step.step = 1;
        step.loss = 2.0;
        step.total_ms = 100.0;
        step.gpu_fwd_bwd_ms = 80.0;
        let steps = [step];
        let telemetry = Telemetry {
            steps: &steps,
            following: Some("mine"),
        };
        let mut p = panel();
        p.run = RunState::Running {
            since: Instant::now(),
            phase: None,
        };
        p.job = Some("mine".into());
        assert!(screen(&p, &telemetry, 70, 30).contains("GPU fwd+bwd"));
        // Another tab's job is being followed: this tab shows none of it.
        p.job = Some("someone else".into());
        assert!(!screen(&p, &telemetry, 70, 30).contains("GPU fwd+bwd"));
    }

    #[test]
    fn drawing_never_panics_at_any_size() {
        let mut p = panel();
        p.run = RunState::Running {
            since: Instant::now(),
            phase: None,
        };
        p.metrics.total_steps = Some(10);
        for run in [
            p.run.clone(),
            RunState::Idle,
            RunState::Stopped,
            RunState::Failed("x".into()),
            RunState::Completed {
                took: Duration::ZERO,
            },
        ] {
            p.run = run;
            for (w, h) in [(0, 0), (1, 1), (3, 3), (10, 4), (40, 9), (70, 30)] {
                screen(&p, &Telemetry::none(), w, h);
            }
        }
    }
}
