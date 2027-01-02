//! Plugins tab: compiled native capabilities, MCP client configs & snippet,
//! and environment doctor checks.

use std::path::PathBuf;

use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Paragraph, Widget};

use crate::tui::mouse::{HitTarget, PaneId, publish};
use crate::tui::tabs::{kv_line, render_panel};
use crate::tui::theme::theme;

/// Canonical MCP JSON snippet shared with clients.
pub const MCP_SNIPPET: &str = r#"{
  "mcpServers": {
    "pmetal": {
      "command": "pmetal",
      "args": ["mcp"]
    }
  }
}"#;

/// Status of a compiled native plugin / feature module.
#[derive(Debug, Clone, Copy)]
pub struct NativePlugin {
    pub name: &'static str,
    pub enabled: bool,
    pub role: &'static str,
}

/// Detected MCP client configuration path.
#[derive(Debug, Clone)]
pub struct McpClientConfig {
    pub client: &'static str,
    pub path: PathBuf,
    pub exists: bool,
}

/// Return compiled-in feature modules in display order.
pub fn native_plugins() -> Vec<NativePlugin> {
    vec![
        NativePlugin {
            name: "metal",
            enabled: cfg!(feature = "metal"),
            role: "Metal GPU kernels & runtime",
        },
        NativePlugin {
            name: "ane",
            enabled: cfg!(feature = "ane"),
            role: "Apple Neural Engine execution",
        },
        NativePlugin {
            name: "trainer",
            enabled: cfg!(feature = "trainer"),
            role: "LoRA, GRPO, preference, distill",
        },
        NativePlugin {
            name: "serve",
            enabled: cfg!(feature = "serve"),
            role: "OpenAI/Anthropic HTTP server",
        },
        NativePlugin {
            name: "mcp",
            enabled: cfg!(feature = "mcp"),
            role: "Model Context Protocol stdio server",
        },
        NativePlugin {
            name: "distributed",
            enabled: cfg!(feature = "distributed"),
            role: "Multi-Mac ring & RDMA clustering",
        },
        NativePlugin {
            name: "speech",
            enabled: cfg!(feature = "speech"),
            role: "TTS / ASR synthesis & recognition",
        },
        NativePlugin {
            name: "image",
            enabled: cfg!(feature = "image"),
            role: "Image generation & super-resolution",
        },
        NativePlugin {
            name: "music",
            enabled: cfg!(feature = "music"),
            role: "Text-to-song music synthesis",
        },
        NativePlugin {
            name: "video",
            enabled: cfg!(feature = "video"),
            role: "Video diffusion generation",
        },
        NativePlugin {
            name: "vocoder",
            enabled: cfg!(feature = "vocoder"),
            role: "Neural audio vocoding",
        },
        NativePlugin {
            name: "experimental-plugins",
            enabled: cfg!(feature = "experimental-plugins"),
            role: "Dynamic native plugin loader",
        },
    ]
}

/// Probe common MCP client configuration files on disk.
pub fn detect_mcp_configs() -> Vec<McpClientConfig> {
    let Some(home) = dirs::home_dir() else {
        return Vec::new();
    };
    let entries = [
        (
            "Claude Desktop",
            home.join("Library/Application Support/Claude/claude_desktop_config.json"),
        ),
        ("Cursor", home.join(".cursor/mcp.json")),
        ("Zed", home.join(".config/zed/settings.json")),
        ("Windsurf", home.join(".codeium/windsurf/mcp_config.json")),
    ];
    entries
        .into_iter()
        .map(|(client, path)| McpClientConfig {
            client,
            exists: path.exists(),
            path,
        })
        .collect()
}

/// Plugins & integrations tab state.
pub struct PluginsTab {
    pub list: crate::tui::widgets::report::Report,
    pub configs: crate::tui::widgets::report::Report,
    pub report: crate::tui::widgets::report::Report,
    pub plugins: Vec<NativePlugin>,
    pub mcp_configs: Vec<McpClientConfig>,
    pub doctor_report: Option<String>,
}

impl PluginsTab {
    pub fn new() -> Self {
        Self {
            list: Default::default(),
            configs: Default::default(),
            report: Default::default(),
            plugins: native_plugins(),
            mcp_configs: detect_mcp_configs(),
            doctor_report: None,
        }
    }

    pub fn refresh(&mut self) {
        self.plugins = native_plugins();
        self.mcp_configs = detect_mcp_configs();
    }

    pub fn set_doctor_report(&mut self, report: String) {
        self.doctor_report = Some(report);
        self.report.reset();
    }

    pub fn scroll_up(&mut self, n: usize) {
        self.report.scroll(-(n as isize));
    }

    pub fn scroll_down(&mut self, n: usize) {
        self.report.scroll(n as isize);
    }
}

impl Default for PluginsTab {
    fn default() -> Self {
        Self::new()
    }
}

impl Widget for &PluginsTab {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let t = theme();
        let [left, right] =
            Layout::horizontal([Constraint::Percentage(48), Constraint::Percentage(52)])
                .areas(area);

        // Left: Compiled native modules
        publish(left, HitTarget::Pane(PaneId::PluginsList));
        let l_inner = render_panel(" Native Plugins & Capabilities ", left, buf);
        let mut l_lines: Vec<Line<'_>> = Vec::with_capacity(self.plugins.len() + 3);
        for p in &self.plugins {
            let (tag, style) = if p.enabled {
                ("[on ]", t.text_success)
            } else {
                ("[off]", t.text_muted)
            };
            l_lines.push(Line::from(vec![
                Span::styled(format!(" {tag} "), style),
                Span::styled(format!("{:<22}", p.name), t.kv_value),
                Span::styled(p.role, t.text_dim),
            ]));
        }
        use crate::tui::widgets::controls::{key, strip};
        let [actions, body] =
            Layout::vertical([Constraint::Length(1), Constraint::Fill(1)]).areas(l_inner);
        strip(
            actions,
            buf,
            &[
                ("Run doctor", key("d")),
                ("Copy MCP JSON", key("y")),
                ("Refresh", key("R")),
            ],
        );
        self.list.draw(l_lines, body, buf, PaneId::PluginsList);

        // Right: MCP configs + snippet on top, doctor output on bottom
        publish(right, HitTarget::Pane(PaneId::PluginsDetail));
        let [mcp_area, doctor_area] =
            Layout::vertical([Constraint::Percentage(52), Constraint::Percentage(48)]).areas(right);
        let m_inner = render_panel(" MCP Client Configs & Snippet ", mcp_area, buf);
        let mut m_lines: Vec<Line<'_>> = Vec::new();
        for cfg in &self.mcp_configs {
            let status = if cfg.exists { "found" } else { "missing" };
            let st_style = if cfg.exists {
                t.text_success
            } else {
                t.text_muted
            };
            m_lines.push(kv_line(
                cfg.client,
                16,
                format!("{status}  {}", cfg.path.display()),
                st_style,
            ));
        }
        m_lines.push(Line::from(""));
        m_lines.push(Line::from(Span::styled(" Snippet (y to copy):", t.kv_key)));
        for line in MCP_SNIPPET.lines() {
            m_lines.push(Line::from(Span::styled(format!("  {line}"), t.text_dim)));
        }
        self.configs
            .draw(m_lines, m_inner, buf, PaneId::PluginsConfig);

        let d_inner = render_panel(" Doctor Checks ", doctor_area, buf);
        if let Some(report) = &self.doctor_report {
            let lines: Vec<Line<'_>> = report
                .lines()
                .map(|line| {
                    let style = if line.contains("[FAIL]") || line.contains("FAIL") {
                        t.text_error
                    } else if line.contains("[WARN]") || line.contains("WARN") {
                        t.text_warning
                    } else if line.contains("[OK]") || line.contains("OK") {
                        t.text_success
                    } else {
                        t.text
                    };
                    Line::from(Span::styled(line.to_string(), style))
                })
                .collect();
            self.report.draw(lines, d_inner, buf, PaneId::PluginsDetail);
        } else {
            Paragraph::new("  Press d to run `pmetal doctor` checks.")
                .style(t.text_muted)
                .render(d_inner, buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::tabs::test_util::render_screen;

    #[test]
    fn plugins_tab_lists_native_features_and_valid_mcp_json() {
        let tab = PluginsTab::new();
        assert!(!tab.plugins.is_empty());
        let parsed: serde_json::Value = serde_json::from_str(MCP_SNIPPET).unwrap();
        assert_eq!(parsed["mcpServers"]["pmetal"]["command"], "pmetal");
        let text = render_screen(120, 32, |area, buf| (&tab).render(area, buf));
        assert!(text.contains("Native Plugins"), "{text}");
        assert!(text.contains("MCP Client Configs"), "{text}");
        assert!(text.contains("Doctor Checks"), "{text}");
    }
}
