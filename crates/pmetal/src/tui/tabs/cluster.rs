//! Cluster tab: local RDMA/TB5 probe, fabric summary, and shard placement preview.
//!
//! Node advertisement and ring formation live in the spec-driven `ClusterUp`
//! form tab (`ClusterUpSpec`). This tab shows live local capability probes and
//! launches cluster inspection commands (`status`, `rdma`, `preview`).

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget, Wrap};

use crate::tui::mouse::{HitTarget, PaneId, publish};
use crate::tui::tabs::{kv_line, render_panel};
use crate::tui::theme::theme;

/// Snapshot of local RDMA / fabric capabilities.
#[derive(Debug, Clone)]
pub struct RdmaSnapshot {
    pub ready: bool,
    pub interfaces: Vec<String>,
    pub detail: String,
}

impl RdmaSnapshot {
    /// Probe local RDMA capabilities without blocking on network peers.
    pub fn probe() -> Self {
        #[cfg(feature = "distributed")]
        {
            let caps = pmetal_distributed::LocalRdmaCapabilities::probe();
            let ready = caps.is_ready();
            let detail = if ready {
                "Thunderbolt 5 RDMA / JACCL ready".to_string()
            } else if !caps.rdma_interfaces.is_empty() {
                format!(
                    "RDMA interfaces detected ({}), rdma_ctl: {:?}",
                    caps.rdma_interfaces.len(),
                    caps.rdma_ctl
                )
            } else {
                "TCP / Ring fabric (no RDMA interfaces active)".to_string()
            };
            Self {
                ready,
                interfaces: caps.rdma_interfaces,
                detail,
            }
        }
        #[cfg(not(feature = "distributed"))]
        {
            Self {
                ready: false,
                interfaces: Vec::new(),
                detail: "Rebuild with --features distributed to enable RDMA probing".to_string(),
            }
        }
    }
}

/// Ranked placement candidate shown in the shard placement preview pane.
#[derive(Debug, Clone)]
pub struct PlacementRow {
    pub strategy: &'static str,
    pub fit: &'static str,
    pub summary: String,
}

/// Cluster tab state.
pub struct ClusterTab {
    pub rdma: RdmaSnapshot,
    pub last_report: Option<String>,
    pub last_title: String,
    pub scroll: usize,
}

impl ClusterTab {
    pub fn new() -> Self {
        Self {
            rdma: RdmaSnapshot {
                ready: false,
                interfaces: Vec::new(),
                detail: "Press r to probe local RDMA / Thunderbolt 5 capabilities".to_string(),
            },
            last_report: None,
            last_title: "Placement Preview".to_string(),
            scroll: 0,
        }
    }

    /// Re-run the local RDMA probe immediately.
    pub fn probe_rdma(&mut self) {
        self.rdma = RdmaSnapshot::probe();
    }

    /// Store output from a background cluster command (`status`, `rdma`, `preview`).
    pub fn set_report(&mut self, title: impl Into<String>, text: String) {
        self.last_title = title.into();
        self.last_report = Some(text);
        self.scroll = 0;
    }

    pub fn scroll_up(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_sub(n);
    }

    pub fn scroll_down(&mut self, n: usize) {
        self.scroll = self.scroll.saturating_add(n);
    }

    /// Compute a local shard placement preview from host memory / RDMA state.
    pub fn placement_preview(&self, memory_bytes: u64, has_gpu: bool) -> Vec<PlacementRow> {
        let ram_gb = memory_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
        let rdma_status = if self.rdma.ready { "Ready" } else { "Standby" };
        vec![
            PlacementRow {
                strategy: "LocalMetal",
                fit: if has_gpu { "Primary" } else { "Unavailable" },
                summary: format!("{ram_gb:.0} GiB unified memory on this host"),
            },
            PlacementRow {
                strategy: "MlxJacclRdma",
                fit: rdma_status,
                summary: "Low-latency tensor-parallel clique over TB5 RDMA".to_string(),
            },
            PlacementRow {
                strategy: "HybridJacclPp",
                fit: rdma_status,
                summary: "Intra-node TP paired with pipeline stages across peers".to_string(),
            },
            PlacementRow {
                strategy: "MlxRing",
                fit: if cfg!(feature = "distributed") {
                    "Available"
                } else {
                    "Disabled"
                },
                summary: "Ethernet/Wi-Fi ring all-reduce without RDMA hardware".to_string(),
            },
            PlacementRow {
                strategy: "DisaggregatedPd",
                fit: if cfg!(feature = "distributed") {
                    "Available"
                } else {
                    "Disabled"
                },
                summary: "Separate prefill and decode nodes for high concurrency".to_string(),
            },
            PlacementRow {
                strategy: "SsdStreamed",
                fit: "Fallback",
                summary: "Stream frozen layers/experts from local NVMe storage".to_string(),
            },
        ]
    }
}

impl Default for ClusterTab {
    fn default() -> Self {
        Self::new()
    }
}

impl ClusterTab {
    pub fn render_with_host(
        &self,
        area: Rect,
        buf: &mut Buffer,
        memory_bytes: u64,
        has_gpu: bool,
    ) {
        let t = theme();
        let [left, right] =
            Layout::horizontal([Constraint::Percentage(46), Constraint::Percentage(54)])
                .areas(area);

        // Left: Cluster status & RDMA probe
        publish(left, HitTarget::Pane(PaneId::ClusterStatus));
        let inner = render_panel(" Cluster Status & RDMA ", left, buf);
        let status_style = if self.rdma.ready {
            t.status_success
        } else {
            t.text_warning
        };
        let status_word = if self.rdma.ready {
            "RDMA Ready"
        } else {
            "Single Node / Ring"
        };
        let secret_exists = dirs::home_dir()
            .is_some_and(|h| h.join(".pmetal").join("cluster_secret").exists());
        let token_exists = dirs::home_dir()
            .is_some_and(|h| h.join(".pmetal").join("cluster_join_token").exists());
        let mut lines = vec![
            kv_line("Fabric:", 12, status_word, status_style),
            kv_line("Detail:", 12, self.rdma.detail.clone(), t.text_dim),
            kv_line(
                "Interfaces:",
                12,
                if self.rdma.interfaces.is_empty() {
                    "(none)".to_string()
                } else {
                    self.rdma.interfaces.join(", ")
                },
                t.kv_value,
            ),
            kv_line(
                "Feature:",
                12,
                if cfg!(feature = "distributed") {
                    "distributed enabled"
                } else {
                    "distributed disabled"
                },
                if cfg!(feature = "distributed") {
                    t.text_success
                } else {
                    t.text_muted
                },
            ),
            kv_line(
                "Secret:",
                12,
                if secret_exists {
                    "~/.pmetal/cluster_secret present"
                } else {
                    "not initialized"
                },
                t.text_dim,
            ),
            kv_line(
                "Join Token:",
                12,
                if token_exists {
                    "~/.pmetal/cluster_join_token present"
                } else {
                    "none"
                },
                t.text_dim,
            ),
            Line::from(""),
            Line::from(Span::styled(" Actions", t.kv_key)),
            Line::from(vec![
                Span::styled("  r ", t.footer_key),
                Span::styled("Probe local RDMA / TB5", t.text),
            ]),
            Line::from(vec![
                Span::styled("  s ", t.footer_key),
                Span::styled("Run `pmetal cluster status --no-discovery`", t.text),
            ]),
            Line::from(vec![
                Span::styled("  p ", t.footer_key),
                Span::styled("Run `pmetal cluster preview`", t.text),
            ]),
            Line::from(vec![
                Span::styled("  u ", t.footer_key),
                Span::styled("Open ClusterUp form (advertise node)", t.text),
            ]),
        ];
        if lines.len() > inner.height as usize {
            lines.truncate(inner.height as usize);
        }
        Paragraph::new(lines)
            .wrap(Wrap { trim: false })
            .render(inner, buf);

        // Right: Shard placement preview or latest command report
        publish(right, HitTarget::Pane(PaneId::ClusterPreview));
        let title = format!(" {} ", self.last_title);
        let r_inner = render_panel(title, right, buf);
        if let Some(report) = &self.last_report {
            let lines: Vec<Line<'_>> = report
                .lines()
                .skip(self.scroll)
                .take(r_inner.height as usize)
                .map(|l| Line::from(Span::styled(l.to_string(), t.text)))
                .collect();
            Paragraph::new(lines).render(r_inner, buf);
        } else {
            let rows = self.placement_preview(memory_bytes, has_gpu);
            let mut lines = vec![
                Line::from(Span::styled(
                    " Ranked placement modes for this machine:",
                    t.kv_key,
                )),
                Line::from(""),
            ];
            for row in rows {
                let badge_style = match row.fit {
                    "Primary" | "Ready" => t.text_success,
                    "Available" | "Standby" => t.text_warning,
                    _ => t.text_muted,
                };
                lines.push(Line::from(vec![
                    Span::styled(format!("  {:<18}", row.strategy), t.kv_value),
                    Span::styled(format!("[{:<11}] ", row.fit), badge_style),
                ]));
                lines.push(Line::from(Span::styled(
                    format!("    {}", row.summary),
                    t.text_dim,
                )));
            }
            Paragraph::new(lines)
                .wrap(Wrap { trim: false })
                .render(r_inner, buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::tabs::test_util::render_screen;

    #[test]
    fn placement_preview_covers_all_six_strategies() {
        let tab = ClusterTab::new();
        let rows = tab.placement_preview(64u64 << 30, true);
        assert_eq!(rows.len(), 6);
        assert_eq!(rows[0].strategy, "LocalMetal");
        assert_eq!(rows[0].fit, "Primary");
        assert_eq!(rows[5].strategy, "SsdStreamed");
    }

    #[test]
    fn cluster_tab_renders_cleanly_at_any_size() {
        let tab = ClusterTab::new();
        for &(w, h) in &[(0, 0), (30, 8), (100, 28)] {
            render_screen(w, h, |area, buf| {
                tab.render_with_host(area, buf, 32u64 << 30, true);
            });
        }
    }
}
