//! Serve tab: the OpenAI-compatible inference server with live 24-bit
//! TrueColor Braille oscilloscope telemetry polled from `/v1/metrics`.
//!
//! "Serving" means something answers on the address, not that the process
//! started: the app connects to the address the server announces and tells the
//! tab when it is reachable. A server that fails to bind (the port is taken)
//! is therefore never shown as serving.

use std::collections::VecDeque;
use std::io::{Read as _, Write as _};
use std::net::TcpStream;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use pmetal_core::jobs::ServeSpec;
use ratatui::buffer::Buffer;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Widget};

use crate::tui::jobs::LaunchPlan;
use crate::tui::tabs::dashboard::Telemetry;
use crate::tui::tabs::panel::{FormTab, JobPanel, RunState};
use crate::tui::tabs::status_panel::render_standard;
use crate::tui::theme::THEME;
use crate::tui::widgets::{FormIssue, format_duration};

/// Log lines the server emits once its listener is bound (`run_server` and
/// `run_server_loading` in `pmetal-serve`).
const ANNOUNCEMENTS: &[&str] = &[
    "OpenAI-compatible API available at http://",
    "PMetal server listening on http://",
];

const HISTORY_CAP: usize = 64;
const POLL_INTERVAL: Duration = Duration::from_millis(1000);
const SPARK_BLOCKS: &[char] = &['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Parsed snapshot of `GET /v1/metrics` used by both `ServeTab` and `serve_hud`.
#[derive(Debug, Clone, Default)]
pub struct ServeMetricsSample {
    pub tok_s: f64,
    pub phys_footprint_bytes: u64,
    pub working_set_bytes: u64,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub expert_hit_rate: f64,
    pub expert_resident_count: u64,
    pub prefix_hit_rate: f64,
    pub prefix_ram_hits: u64,
    pub prefix_ssd_hits: u64,
    pub prefix_ram_bytes: u64,
    pub prefix_ssd_bytes: u64,
    pub spec_accepted: u64,
    pub spec_drafted: u64,
    pub spec_replayed: u64,
    pub in_flight: u64,
    pub total_requests: u64,
    pub recent_requests: Vec<RecentRequestRow>,
}

#[derive(Debug, Clone, Default)]
pub struct RecentRequestRow {
    pub id: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub tok_s: f64,
    pub spec_accepted: usize,
    pub spec_drafted: usize,
}

impl ServeMetricsSample {
    /// Parse JSON returned by `GET /v1/metrics` cleanly with safe defaults.
    pub fn from_json_str(raw: &str) -> Option<Self> {
        let v: serde_json::Value = serde_json::from_str(raw).ok()?;
        let mem = v.get("memory");
        let moe = v.get("moe");
        let pfx = v.get("prefix_cache");
        let recent = v
            .get("recent_requests")
            .and_then(serde_json::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .take(6)
                    .map(|r| RecentRequestRow {
                        id: r
                            .get("id")
                            .and_then(serde_json::Value::as_str)
                            .unwrap_or("-")
                            .to_string(),
                        prompt_tokens: r
                            .get("prompt_tokens")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                        cached_tokens: r
                            .get("cached_tokens")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                        completion_tokens: r
                            .get("completion_tokens")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                        ttft_ms: r
                            .get("ttft_ms")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0),
                        tok_s: r
                            .get("tokens_per_second")
                            .and_then(serde_json::Value::as_f64)
                            .unwrap_or(0.0),
                        spec_accepted: r
                            .get("spec_accepted")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                        spec_drafted: r
                            .get("spec_drafted")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0) as usize,
                    })
                    .collect()
            })
            .unwrap_or_default();

        Some(Self {
            tok_s: v
                .get("rolling_tokens_per_second")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            phys_footprint_bytes: mem
                .and_then(|m| m.get("phys_footprint_bytes"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            working_set_bytes: mem
                .and_then(|m| m.get("working_set_bytes"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            ttft_p50_ms: v
                .get("ttft_p50_ms")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            ttft_p95_ms: v
                .get("ttft_p95_ms")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            ttft_p99_ms: v
                .get("ttft_p99_ms")
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            expert_hit_rate: moe
                .and_then(|m| m.get("expert_hit_rate"))
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            expert_resident_count: moe
                .and_then(|m| m.get("resident_count"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            prefix_hit_rate: pfx
                .and_then(|p| p.get("hit_rate"))
                .and_then(serde_json::Value::as_f64)
                .unwrap_or(0.0),
            prefix_ram_hits: pfx
                .and_then(|p| p.get("ram_hits"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            prefix_ssd_hits: pfx
                .and_then(|p| p.get("ssd_hits"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            prefix_ram_bytes: pfx
                .and_then(|p| p.get("ram_bytes"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            prefix_ssd_bytes: pfx
                .and_then(|p| p.get("ssd_bytes"))
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            spec_accepted: v
                .get("speculative_accepted_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            spec_drafted: v
                .get("speculative_drafted_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            spec_replayed: v
                .get("speculative_replayed_tokens")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            in_flight: v
                .get("in_flight_requests")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            total_requests: v
                .get("total_requests")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0),
            recent_requests: recent,
        })
    }
}

/// Render a 2×4 Unicode Braille oscilloscope chart (`height` rows × `width` cols).
///
/// Each character cell packs 2 horizontal samples × 4 vertical sub-pixels into
/// Unicode Braille Pattern bits (`U+2800`..`U+28FF`).
pub fn render_braille_chart(
    samples: &[f64],
    width: usize,
    height: usize,
    max_val: f64,
) -> Vec<String> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let h_dots = height * 4;
    let w_dots = width * 2;
    let ceiling = if max_val.is_finite() && max_val > 0.0 {
        max_val
    } else {
        samples
            .iter()
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .fold(1.0f64, f64::max)
    };
    let mut grid = vec![vec![0u8; width]; height];
    let left_bits = [0x01u8, 0x02, 0x04, 0x40];
    let right_bits = [0x08u8, 0x10, 0x20, 0x80];
    let start = samples.len().saturating_sub(w_dots);
    let view = &samples[start..];
    let pad = w_dots.saturating_sub(view.len());

    for (i, &val) in view.iter().enumerate() {
        let x = pad + i;
        let col = x / 2;
        if col >= width {
            continue;
        }
        let norm = (val / ceiling).clamp(0.0, 1.0);
        let filled = (norm * (h_dots as f64 - 1.0)).round() as usize;
        let bits = if x % 2 == 0 { left_bits } else { right_bits };
        for dot_y in 0..=filled {
            let y_from_top = h_dots - 1 - dot_y;
            let row = y_from_top / 4;
            let sub_y = y_from_top % 4;
            grid[row][col] |= bits[sub_y];
        }
    }

    grid.into_iter()
        .map(|row| {
            row.into_iter()
                .map(|mask| char::from_u32(0x2800 | u32::from(mask)).unwrap_or(' '))
                .collect()
        })
        .collect()
}

/// Render an 8-level Unicode block sparkline (`▁▂▃▄▅▆▇█`).
pub fn render_sparkline(samples: &[f64], width: usize) -> String {
    if width == 0 {
        return String::new();
    }
    let start = samples.len().saturating_sub(width);
    let view = &samples[start..];
    let max_v = view
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(1.0f64, f64::max);
    let mut out = String::with_capacity(width * 3);
    for _ in view.len()..width {
        out.push(' ');
    }
    for &v in view {
        let norm = (v / max_v).clamp(0.0, 1.0);
        let idx = (norm * (SPARK_BLOCKS.len() - 1) as f64).round() as usize;
        out.push(SPARK_BLOCKS[idx]);
    }
    out
}

/// Render a compact horizontal gauge bar `[████░░░]`.
pub fn render_gauge_bar(fraction: f64, width: usize) -> String {
    let f = fraction.clamp(0.0, 1.0);
    let filled = (f * width as f64).round() as usize;
    let mut s = String::with_capacity(width * 3);
    for i in 0..width {
        s.push(if i < filled { '█' } else { '░' });
    }
    s
}

/// Minimal zero-dependency HTTP GET for loopback `/v1/metrics` polling.
fn fetch_metrics_http(host: &str, port: &str) -> Option<ServeMetricsSample> {
    let addr = format!("{host}:{port}");
    let sock = addr.parse().ok()?;
    let mut stream = TcpStream::connect_timeout(&sock, Duration::from_millis(250)).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(350)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(250)));
    let req =
        format!("GET /v1/metrics HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut buf = String::new();
    stream.read_to_string(&mut buf).ok()?;
    let (_, body) = buf.split_once("\r\n\r\n")?;
    ServeMetricsSample::from_json_str(body)
}

#[derive(Default)]
struct MetricsState {
    latest: Option<ServeMetricsSample>,
    tok_s_history: VecDeque<f64>,
    ram_gb_history: VecDeque<f64>,
    ttft_history: VecDeque<f64>,
    polling: bool,
}

/// Whether a bind address is this machine only.
fn is_loopback(host: &str) -> bool {
    let host = host.trim().trim_start_matches('[').trim_end_matches(']');
    host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// Serve tab state.
pub struct ServeTab {
    panel: JobPanel,
    /// The address the server announced, not yet checked.
    announced: Option<String>,
    /// The address, once something answers there.
    serving: Option<(String, Instant)>,
    /// Live polled `/v1/metrics` snapshot and history rings.
    metrics: Arc<Mutex<MetricsState>>,
    last_poll: Option<Instant>,
}

impl ServeTab {
    pub fn new() -> Self {
        Self {
            panel: JobPanel::new::<ServeSpec>("Serve"),
            announced: None,
            serving: None,
            metrics: Arc::new(Mutex::new(MetricsState::default())),
            last_poll: None,
        }
    }

    /// Something answers on the server's address.
    #[cfg(test)]
    pub fn is_serving(&self) -> bool {
        self.serving.is_some()
    }

    /// Where the form says the server will listen.
    pub fn bind_url(&self) -> String {
        format!(
            "http://{}:{}",
            self.panel.form.value("Host"),
            self.panel.form.value("Port")
        )
    }

    fn maybe_poll_metrics(&mut self) {
        if self.serving.is_none() {
            return;
        }
        if let Some(prev) = self.last_poll
            && prev.elapsed() < POLL_INTERVAL
        {
            return;
        }
        {
            let mut st = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
            if st.polling {
                return;
            }
            st.polling = true;
        }
        self.last_poll = Some(Instant::now());
        let host = self.panel.form.value("Host").to_string();
        let port = self.panel.form.value("Port").to_string();
        let slot = Arc::clone(&self.metrics);
        std::thread::spawn(move || {
            let sample = fetch_metrics_http(&host, &port);
            let mut st = slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(s) = sample {
                if st.tok_s_history.len() >= HISTORY_CAP {
                    st.tok_s_history.pop_front();
                }
                st.tok_s_history.push_back(s.tok_s);
                let ram_gb = s.phys_footprint_bytes as f64 / 1_073_741_824.0;
                if st.ram_gb_history.len() >= HISTORY_CAP {
                    st.ram_gb_history.pop_front();
                }
                st.ram_gb_history.push_back(ram_gb);
                if st.ttft_history.len() >= HISTORY_CAP {
                    st.ttft_history.pop_front();
                }
                st.ttft_history.push_back(s.ttft_p50_ms);
                st.latest = Some(s);
            }
            st.polling = false;
        });
    }

    fn render_hud_panel(&self, area: Rect, buf: &mut Buffer) {
        let st = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
        let tok_vals: Vec<f64> = st.tok_s_history.iter().copied().collect();
        let ram_vals: Vec<f64> = st.ram_gb_history.iter().copied().collect();
        let ttft_vals: Vec<f64> = st.ttft_history.iter().copied().collect();
        let sample = st.latest.clone().unwrap_or_default();
        drop(st);

        let cols = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(area);

        // Left: dual Braille oscilloscope charts (tok/s + unified phys_footprint)
        let chart_w = cols[0].width.saturating_sub(4).max(8) as usize;
        let tok_chart = render_braille_chart(&tok_vals, chart_w, 2, 0.0);
        let ram_max = (sample.working_set_bytes as f64 / 1_073_741_824.0).max(1.0);
        let ram_chart = render_braille_chart(&ram_vals, chart_w, 2, ram_max);
        let spark = render_sparkline(&ttft_vals, chart_w.min(24));
        let cyan = Style::default().fg(Color::Rgb(86, 211, 255));
        let green = Style::default().fg(Color::Rgb(92, 232, 148));
        let amber = Style::default().fg(Color::Rgb(255, 196, 86));
        let magenta = Style::default().fg(Color::Rgb(212, 134, 255));

        let mut left_lines = vec![Line::from(vec![
            Span::styled("TOK/S ", cyan.add_modifier(Modifier::BOLD)),
            Span::styled(format!("{:.1}", sample.tok_s), THEME.kv_value),
            Span::styled(
                format!(
                    "  TTFT p50/p95/p99 {:.0}/{:.0}/{:.0}ms ",
                    sample.ttft_p50_ms, sample.ttft_p95_ms, sample.ttft_p99_ms
                ),
                THEME.text_dim,
            ),
        ])];
        for row in tok_chart {
            left_lines.push(Line::from(Span::styled(row, cyan)));
        }
        left_lines.push(Line::from(vec![
            Span::styled("UNIFIED RAM ", green.add_modifier(Modifier::BOLD)),
            Span::styled(
                format!(
                    "{:.2} GiB  {}",
                    sample.phys_footprint_bytes as f64 / 1_073_741_824.0,
                    spark
                ),
                THEME.kv_value,
            ),
        ]));
        for row in ram_chart {
            left_lines.push(Line::from(Span::styled(row, green)));
        }

        Paragraph::new(left_lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Oscilloscope (Braille) "),
            )
            .render(cols[0], buf);

        // Right: 4 subsystem gauges + live request stream
        let spec_rate = if sample.spec_drafted > 0 {
            sample.spec_accepted as f64 / sample.spec_drafted as f64
        } else {
            0.0
        };
        let unified_frac = if sample.working_set_bytes > 0 {
            sample.phys_footprint_bytes as f64 / sample.working_set_bytes as f64
        } else {
            0.0
        };
        let mut right_lines = vec![
            Line::from(vec![
                Span::styled("EXPERTS ", magenta.add_modifier(Modifier::BOLD)),
                Span::styled(render_gauge_bar(sample.expert_hit_rate, 12), magenta),
                Span::styled(
                    format!(
                        " {:>5.1}% ({} res)",
                        sample.expert_hit_rate * 100.0,
                        sample.expert_resident_count
                    ),
                    THEME.text_dim,
                ),
            ]),
            Line::from(vec![
                Span::styled("PREFIX  ", cyan.add_modifier(Modifier::BOLD)),
                Span::styled(render_gauge_bar(sample.prefix_hit_rate, 12), cyan),
                Span::styled(
                    format!(
                        " {:>5.1}% R:{}/{}M S:{}/{}M",
                        sample.prefix_hit_rate * 100.0,
                        sample.prefix_ram_hits,
                        sample.prefix_ram_bytes / (1024 * 1024),
                        sample.prefix_ssd_hits,
                        sample.prefix_ssd_bytes / (1024 * 1024)
                    ),
                    THEME.text_dim,
                ),
            ]),
            Line::from(vec![
                Span::styled("SPEC    ", amber.add_modifier(Modifier::BOLD)),
                Span::styled(render_gauge_bar(spec_rate, 12), amber),
                Span::styled(
                    format!(
                        " {}/{} rpl:{}",
                        sample.spec_accepted, sample.spec_drafted, sample.spec_replayed
                    ),
                    THEME.text_dim,
                ),
            ]),
            Line::from(vec![
                Span::styled("UNIFIED ", green.add_modifier(Modifier::BOLD)),
                Span::styled(render_gauge_bar(unified_frac, 12), green),
                Span::styled(
                    format!(
                        " {:>5.1}% inflight:{} tot:{}",
                        unified_frac * 100.0,
                        sample.in_flight,
                        sample.total_requests
                    ),
                    THEME.text_dim,
                ),
            ]),
        ];
        if !sample.recent_requests.is_empty() {
            for r in sample.recent_requests.iter().take(2) {
                right_lines.push(Line::from(Span::styled(
                    format!(
                        "{} p:{} c:{} o:{} {:.0}ms {:.1}t/s s:{}/{}",
                        r.id,
                        r.prompt_tokens,
                        r.cached_tokens,
                        r.completion_tokens,
                        r.ttft_ms,
                        r.tok_s,
                        r.spec_accepted,
                        r.spec_drafted
                    ),
                    THEME.text_dim,
                )));
            }
        }
        Paragraph::new(right_lines)
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Subsystems & Stream "),
            )
            .render(cols[1], buf);
    }
}

impl Default for ServeTab {
    fn default() -> Self {
        Self::new()
    }
}

impl FormTab for ServeTab {
    fn panel(&self) -> &JobPanel {
        &self.panel
    }

    fn panel_mut(&mut self) -> &mut JobPanel {
        &mut self.panel
    }

    fn plan(&self) -> Result<LaunchPlan, Vec<FormIssue>> {
        self.panel.plan_for::<ServeSpec>()
    }

    fn begin(&mut self) {
        self.announced = None;
        self.serving = None;
        self.last_poll = None;
        let mut st = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
        *st = MetricsState::default();
    }

    fn summary(&self) -> Vec<String> {
        let mut lines = self.panel.form.summary();
        if !is_loopback(&self.panel.form.value("Host")) {
            lines.push(String::new());
            lines.push("This listens on the network. Anyone who can reach the".to_string());
            lines.push("port can use the model unless PMETAL_API_KEY is set.".to_string());
        }
        lines
    }

    fn on_line(&mut self, line: &str) {
        if self.announced.is_none() && self.serving.is_none() {
            for prefix in ANNOUNCEMENTS {
                if let Some(at) = line.find(prefix) {
                    let rest = &line[at + prefix.len()..];
                    let address = rest.split(['/', ' ', ';']).next().unwrap_or("");
                    if !address.is_empty() {
                        self.announced = Some(address.to_string());
                        break;
                    }
                }
            }
        }
    }

    fn take_announcement(&mut self) -> Option<String> {
        self.announced.take()
    }

    fn on_reachable(&mut self) {
        if self.panel.is_running() && self.serving.is_none() {
            self.serving = Some((self.bind_url(), Instant::now()));
        }
    }

    fn render(&mut self, area: Rect, buf: &mut Buffer, _: &Telemetry<'_>) {
        self.maybe_poll_metrics();
        let mut extras = Vec::new();
        let is_serving = matches!(
            (&self.panel.run, &self.serving),
            (RunState::Running { .. }, Some(_))
        );
        match (&self.panel.run, &self.serving) {
            (RunState::Running { .. }, Some((url, since))) => {
                extras.push(Line::from(vec![
                    Span::styled("  ✓ Serving   ", THEME.status_success),
                    Span::styled(url.clone(), THEME.kv_value),
                ]));
                extras.push(Line::from(vec![
                    Span::styled("  Up for      ", THEME.kv_key),
                    Span::styled(format_duration(since.elapsed()), THEME.kv_value),
                ]));
                let mut apis = vec![
                    "/v1/chat/completions",
                    "/v1/responses",
                    "/v1/messages",
                    "/api/*",
                    "/v1/adapters",
                    "/v1/metrics",
                ];
                if !self.panel.form.value("Speech Model").is_empty() {
                    apis.push("/v1/audio/speech");
                }
                if !self.panel.form.value("Transcription Model").is_empty() {
                    apis.push("/v1/audio/transcriptions");
                }
                if !self.panel.form.value("Image Model").is_empty() {
                    apis.push("/v1/images/upscale");
                }
                if !self.panel.form.value("Image Gen Model").is_empty() {
                    apis.push("/v1/images/generations");
                }
                if !self.panel.form.value("Music Model").is_empty() {
                    apis.push("/v1/audio/music");
                }
                if !self.panel.form.value("Video Model").is_empty() {
                    apis.push("/v1/videos/generations");
                }
                if cfg!(feature = "distributed") {
                    apis.push("/v1/cluster/*");
                }
                extras.push(Line::from(Span::styled(
                    format!("  API: {}", apis.join(", ")),
                    THEME.text_dim,
                )));
            }
            (RunState::Running { .. }, None) => {
                extras.push(Line::from(Span::styled(
                    format!("  Waiting for {} to answer...", self.bind_url()),
                    THEME.text_warning,
                )));
            }
            _ => {}
        }
        if is_serving && area.height >= 20 {
            let split = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Min(12), Constraint::Length(8)])
                .split(area);
            render_standard(&mut self.panel, split[0], buf, 9, extras, "Server Log");
            self.render_hud_panel(split[1], buf);
        } else {
            render_standard(&mut self.panel, area, buf, 9, extras, "Server Log");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::tabs::panel::Pick;

    fn tab_with_model() -> ServeTab {
        let mut tab = ServeTab::new();
        tab.on_pick(
            "Model",
            Pick::Model {
                id: "/models/m",
                architecture: None,
            },
        );
        tab
    }

    fn screen(tab: &mut ServeTab) -> String {
        let area = Rect::new(0, 0, 120, 30);
        let mut buf = Buffer::empty(area);
        tab.render(area, &mut buf, &Telemetry::none());
        (0..30)
            .map(|y| (0..120).map(|x| buf[(x, y)].symbol()).collect::<String>())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_server_defaults_to_this_machine_only() {
        let tab = ServeTab::new();
        assert_eq!(tab.panel.form.value("Host"), "127.0.0.1");
        assert_eq!(tab.bind_url(), "http://127.0.0.1:8080");
    }

    #[test]
    fn a_server_that_listens_on_the_network_says_so_before_it_starts() {
        let mut tab = tab_with_model();
        assert!(!tab.summary().join("\n").contains("network"));
        tab.panel.form.set_value("Host", "0.0.0.0");
        let text = tab.summary().join("\n");
        assert!(
            text.contains("listens on the network") && text.contains("PMETAL_API_KEY"),
            "{text}"
        );
        for loopback in ["127.0.0.1", "localhost", "::1", "[::1]", "127.0.0.2"] {
            tab.panel.form.set_value("Host", loopback);
            assert!(!tab.summary().join("\n").contains("network"), "{loopback}");
        }
    }

    #[test]
    fn it_is_serving_when_something_answers_not_when_the_process_starts() {
        let mut tab = tab_with_model();
        tab.panel.begin("j".into(), "pmetal serve".into());
        tab.begin();
        assert!(screen(&mut tab).contains("Waiting for http://127.0.0.1:8080 to answer"));
        assert!(!screen(&mut tab).contains("Serving"));
        // The line pmetal-serve logs, as the tracing formatter writes it.
        tab.on_line("2026-10-20T10:00:00Z  INFO pmetal_serve::server: OpenAI-compatible API available at http://127.0.0.1:8080/v1");
        assert_eq!(tab.take_announcement().as_deref(), Some("127.0.0.1:8080"));
        assert_eq!(tab.take_announcement(), None, "announced once");
        assert!(!screen(&mut tab).contains("✓ Serving"));
        tab.on_reachable();
        let text = screen(&mut tab);
        assert!(
            text.contains("✓ Serving") && text.contains("http://127.0.0.1:8080"),
            "{text}"
        );
        assert!(
            text.contains("EXPERTS")
                && text.contains("PREFIX")
                && text.contains("SPEC")
                && text.contains("UNIFIED")
        );
    }

    #[test]
    fn a_server_that_cannot_bind_never_looks_like_it_is_serving() {
        let mut tab = tab_with_model();
        tab.panel.begin("j".into(), "pmetal serve".into());
        tab.on_line(
            "INFO pmetal_serve: OpenAI-compatible API available at http://127.0.0.1:8080/v1",
        );
        tab.take_announcement();
        // The bind fails and the process ends; nothing ever answered.
        tab.panel.apply(&pmetal_supervisor::EventKind::Exited(
            pmetal_supervisor::ProcessStatus::Failed {
                exit_code: 1,
                error: "Address already in use".into(),
            },
        ));
        tab.on_reachable();
        let text = screen(&mut tab);
        assert!(!text.contains("✓ Serving"), "{text}");
        assert!(text.contains("Address already in use"));
    }

    #[test]
    fn a_new_run_forgets_the_last_servers_address() {
        let mut tab = tab_with_model();
        tab.panel.begin("j".into(), "c".into());
        tab.on_reachable();
        assert!(tab.serving.is_some());
        tab.begin();
        assert!(tab.serving.is_none());
    }

    #[test]
    fn braille_chart_sparkline_and_metrics_parser() {
        let chart = render_braille_chart(&[0.0, 25.0, 50.0, 100.0], 8, 2, 100.0);
        assert_eq!(chart.len(), 2);
        assert_eq!(chart[0].chars().count(), 8);
        assert!(
            chart[1]
                .chars()
                .all(|c| ('\u{2800}'..='\u{28FF}').contains(&c))
        );

        let spark = render_sparkline(&[10.0, 40.0, 80.0, 120.0], 6);
        assert_eq!(spark.chars().count(), 6);
        assert!(spark.contains('█'));

        let sample = ServeMetricsSample::from_json_str(
            r#"{
                "rolling_tokens_per_second": 64.5,
                "ttft_p50_ms": 120.0,
                "ttft_p95_ms": 210.0,
                "ttft_p99_ms": 340.0,
                "speculative_accepted_tokens": 18,
                "speculative_drafted_tokens": 24,
                "speculative_replayed_tokens": 6,
                "memory": { "phys_footprint_bytes": 4294967296, "working_set_bytes": 8589934592 },
                "moe": { "expert_hit_rate": 0.875, "resident_count": 42 },
                "prefix_cache": { "hit_rate": 0.5, "ram_hits": 4, "ssd_hits": 2 }
            }"#,
        )
        .unwrap();
        assert!((sample.tok_s - 64.5).abs() < 1e-6);
        assert!((sample.expert_hit_rate - 0.875).abs() < 1e-6);
        assert_eq!(sample.spec_replayed, 6);
        assert_eq!(sample.prefix_ssd_hits, 2);
    }
}
