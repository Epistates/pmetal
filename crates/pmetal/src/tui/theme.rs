//! Live switchable theme engine for the PMetal TUI.
//!
//! Fifteen curated palettes (`Obsidian` default dark, `WarmPaper` default
//! light, plus thirteen alternatives), adapted to [`ColorDepth`] with
//! programmatic WCAG AA contrast enforcement and persistence in
//! `<config_dir>/pmetal/tui.json`.

use std::cell::Cell;
use std::path::{Path, PathBuf};

use ratatui::style::{Color, Modifier, Style};
use serde::{Deserialize, Serialize};

use crate::tui::color::best_text_on;
pub use crate::tui::color::{ColorDepth, adapt, enforce_palette_contrast, lerp_color};
#[cfg(test)]
pub use crate::tui::color::{MIN_TEXT_CONTRAST, MIN_UI_CONTRAST, contrast_ratio};
pub use crate::tui::palettes::{ThemeId, palette_of};

/// Application-wide semantic styles built from a [`ThemeId`] and [`ColorDepth`].
#[derive(Debug, Clone, Copy)]
pub struct Theme {
    pub id: ThemeId,
    pub depth: ColorDepth,

    // Layout
    pub root: Style,
    pub header: Style,
    pub header_title: Style,
    pub footer: Style,
    pub footer_key: Style,
    pub footer_desc: Style,
    pub hover: Style,
    pub modal_backdrop: Style,

    // Categories & Tabs
    pub category_active: Style,
    pub category_inactive: Style,
    pub tab_active: Style,
    pub tab_inactive: Style,
    pub chip: Style,
    pub chip_active: Style,
    pub header_button: Style,

    // Blocks / panels
    pub block: Style,
    pub block_title: Style,
    pub block_focused: Style,
    pub block_title_focused: Style,

    // Text
    pub text: Style,
    pub text_dim: Style,
    pub text_muted: Style,
    pub text_bright: Style,
    pub text_success: Style,
    pub text_warning: Style,
    pub text_error: Style,

    // Table
    pub table_header: Style,
    pub table_row: Style,
    pub table_row_alt: Style,
    pub table_selected: Style,

    // Charts & gauges
    pub chart_axis: Style,
    pub charts: [Color; 5],
    pub gauge_low: Color,
    pub gauge_med: Color,
    pub gauge_high: Color,
    pub gauge_label: Style,

    // Key-value pairs
    pub kv_key: Style,
    pub kv_value: Style,
    pub kv_unit: Style,

    // Status indicators
    pub status_running: Style,
    pub status_success: Style,
    pub status_error: Style,
    pub status_idle: Style,

    // Logo
    pub logo: Style,
}

thread_local! {
    static ACTIVE_THEME: Cell<Option<Theme>> = const { Cell::new(None) };
}

/// Execute `f` with `theme` installed as the active render theme on this thread.
pub fn with_theme<R>(theme: Theme, f: impl FnOnce() -> R) -> R {
    ACTIVE_THEME.with(|slot| {
        let prev = slot.replace(Some(theme));
        let result = f();
        slot.set(prev);
        result
    })
}

/// Active theme for the current render pass.
pub fn theme() -> Theme {
    ACTIVE_THEME.with(|slot| {
        slot.get()
            .unwrap_or_else(|| Theme::for_id(ThemeId::default(), ColorDepth::detect()))
    })
}

/// One of the chart colors from the active theme.
pub fn chart(index: usize) -> Color {
    let t = theme();
    t.charts[index % t.charts.len()]
}

impl Theme {
    /// Build a theme for `id` adapted to `depth`.
    pub fn for_id(id: ThemeId, depth: ColorDepth) -> Self {
        let effective_id = if depth == ColorDepth::Mono {
            ThemeId::Monochrome
        } else {
            id
        };
        let raw = enforce_palette_contrast(palette_of(effective_id));
        let is_mono = effective_id == ThemeId::Monochrome || depth == ColorDepth::Mono;
        let is_term = effective_id == ThemeId::Terminal;
        let ansi16 = !is_mono && (is_term || depth == ColorDepth::Ansi16);
        let c = |color: Color| {
            if is_mono {
                Color::Reset
            } else if is_term {
                color
            } else {
                adapt(color, depth)
            }
        };
        let fg = |color: Color| Style::new().fg(c(color));
        let fgbg = |f: Color, b: Color| Style::new().fg(c(f)).bg(c(b));
        let bold = Modifier::BOLD;

        let selected = if is_mono {
            Style::new().add_modifier(Modifier::REVERSED | bold)
        } else if ansi16 {
            Style::new()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(bold)
        } else {
            let sel_fg = best_text_on(raw.primary_dim, raw.text_bright, raw.surface_0);
            fgbg(sel_fg, raw.primary_dim).add_modifier(bold)
        };
        let tab_active = if is_mono {
            Style::new().add_modifier(bold | Modifier::UNDERLINED)
        } else if ansi16 {
            Style::new()
                .fg(Color::LightCyan)
                .bg(Color::Blue)
                .add_modifier(bold)
        } else {
            fgbg(raw.primary_bright, raw.surface_0).add_modifier(bold)
        };
        let category_active = if is_mono {
            Style::new().add_modifier(Modifier::REVERSED | bold)
        } else if ansi16 {
            Style::new()
                .fg(Color::Black)
                .bg(Color::LightCyan)
                .add_modifier(bold)
        } else {
            let cat_fg = best_text_on(raw.primary_dim, raw.text_bright, raw.surface_0);
            fgbg(cat_fg, raw.primary_dim).add_modifier(bold)
        };
        let hover = if is_mono {
            Style::new().add_modifier(Modifier::UNDERLINED)
        } else if ansi16 {
            Style::new().fg(Color::White).bg(Color::Blue)
        } else {
            fgbg(raw.text_bright, raw.hover_bg)
        };
        let error = if is_mono {
            Style::new().add_modifier(bold | Modifier::UNDERLINED)
        } else {
            fg(raw.error)
        };
        let charts = raw.charts.map(c);
        Self {
            id: effective_id,
            depth,
            root: if is_mono || is_term {
                Style::new()
            } else {
                fgbg(raw.text, raw.surface_0)
            },
            header: if is_mono {
                Style::new().add_modifier(Modifier::REVERSED)
            } else if is_term {
                Style::new().fg(Color::Reset).bg(Color::Black)
            } else {
                fgbg(raw.text, raw.surface_1)
            },
            header_title: fg(raw.primary_bright).add_modifier(bold),
            footer: if is_mono {
                Style::new().add_modifier(Modifier::REVERSED)
            } else if is_term {
                Style::new().fg(Color::Gray).bg(Color::Black)
            } else {
                fgbg(raw.text_dim, raw.surface_1)
            },
            footer_key: fg(raw.accent).add_modifier(bold),
            footer_desc: fg(raw.text_dim),
            hover,
            modal_backdrop: Style::new().add_modifier(Modifier::DIM),
            category_active,
            category_inactive: if is_mono {
                Style::new()
            } else {
                fgbg(raw.text_dim, raw.surface_1)
            },
            tab_active,
            tab_inactive: if is_mono {
                Style::new()
            } else {
                fgbg(raw.text_dim, raw.surface_1)
            },
            chip: if is_mono {
                Style::new().add_modifier(Modifier::DIM)
            } else {
                fgbg(raw.text_dim, raw.surface_2)
            },
            chip_active: if is_mono {
                Style::new().add_modifier(Modifier::REVERSED)
            } else if ansi16 {
                Style::new()
                    .fg(Color::Black)
                    .bg(Color::LightCyan)
                    .add_modifier(bold)
            } else {
                fgbg(raw.primary_bright, raw.surface_2).add_modifier(bold)
            },
            header_button: if is_mono {
                Style::new().add_modifier(Modifier::UNDERLINED)
            } else {
                fgbg(raw.accent, raw.surface_2).add_modifier(bold)
            },
            block: fg(raw.border),
            block_title: fg(raw.text).add_modifier(bold),
            block_focused: fg(raw.border_focus),
            block_title_focused: fg(raw.primary_bright).add_modifier(bold),
            text: fg(raw.text),
            text_dim: fg(raw.text_dim),
            text_muted: fg(raw.text_muted),
            text_bright: fg(raw.text_bright).add_modifier(bold),
            text_success: fg(raw.success),
            text_warning: fg(raw.warning),
            text_error: error,
            table_header: if is_mono {
                Style::new().add_modifier(bold | Modifier::UNDERLINED)
            } else {
                fgbg(raw.text_bright, raw.surface_2).add_modifier(bold)
            },
            table_row: if is_mono || is_term {
                Style::new()
            } else {
                fgbg(raw.text, raw.surface_0)
            },
            table_row_alt: if is_mono || is_term {
                Style::new()
            } else {
                fgbg(raw.text, raw.surface_1)
            },
            table_selected: selected,
            chart_axis: fg(raw.text_dim),
            charts,
            gauge_low: c(raw.success),
            gauge_med: c(raw.warning),
            gauge_high: c(raw.error),
            gauge_label: fg(raw.text).add_modifier(bold),
            kv_key: fg(raw.text_dim),
            kv_value: fg(raw.text_bright).add_modifier(bold),
            kv_unit: fg(raw.text_muted),
            status_running: fg(raw.primary_bright).add_modifier(bold),
            status_success: fg(raw.success).add_modifier(bold),
            status_error: error.add_modifier(bold),
            status_idle: fg(raw.text_muted),
            logo: fg(raw.primary_bright).add_modifier(bold),
        }
    }

    /// Color for a HUD series `index` routed through the active theme.
    pub fn hud_color(&self, index: usize) -> Color {
        self.charts[index % self.charts.len()]
    }
}

/// Gauge color for a utilization ratio (0.0-1.0) drawn from the active theme.
pub fn gauge_color(ratio: f64) -> Color {
    let t = theme();
    if t.depth == ColorDepth::Mono || t.id == ThemeId::Monochrome {
        return Color::Reset;
    }
    if ratio < 0.6 {
        adapt(lerp_color(t.gauge_low, t.gauge_med, ratio / 0.6), t.depth)
    } else {
        adapt(
            lerp_color(t.gauge_med, t.gauge_high, (ratio - 0.6) / 0.4),
            t.depth,
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct TuiConfig {
    #[serde(default)]
    theme: ThemeId,
}

/// Path to the persisted TUI preferences file.
pub fn config_path() -> Option<PathBuf> {
    dirs::config_dir().map(|d| d.join("pmetal").join("tui.json"))
}

/// Read the saved theme ID from disk, defaulting to [`ThemeId::Obsidian`].
pub fn load_saved_theme_id() -> ThemeId {
    let Some(path) = config_path() else {
        return ThemeId::default();
    };
    load_theme_from(&path)
}

/// Read a theme ID from an explicit JSON file path.
pub fn load_theme_from(path: &Path) -> ThemeId {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| serde_json::from_str::<TuiConfig>(&s).ok())
        .map(|cfg| cfg.theme)
        .unwrap_or_default()
}

/// Persist the selected theme ID to disk.
pub fn save_theme_id(id: ThemeId) -> std::io::Result<()> {
    let Some(path) = config_path() else {
        return Ok(());
    };
    save_theme_to(&path, id)
}

/// Persist a theme ID to an explicit JSON file path.
pub fn save_theme_to(path: &Path, id: ThemeId) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(&TuiConfig { theme: id })
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    std::fs::write(path, json)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_truecolor_palette_meets_wcag_aa_contrast() {
        for &id in ThemeId::ALL {
            if matches!(id, ThemeId::Terminal | ThemeId::Monochrome) {
                continue;
            }
            let p = enforce_palette_contrast(palette_of(id));
            let text_roles = [
                ("text", p.text),
                ("text_dim", p.text_dim),
                ("text_muted", p.text_muted),
                ("text_bright", p.text_bright),
                ("primary_bright", p.primary_bright),
                ("accent", p.accent),
                ("success", p.success),
                ("warning", p.warning),
                ("error", p.error),
            ];
            for (name, fg) in text_roles {
                for (bg_name, bg) in [("surface_0", p.surface_0), ("surface_1", p.surface_1)] {
                    let ratio = contrast_ratio(fg, bg).unwrap();
                    assert!(
                        ratio >= MIN_TEXT_CONTRAST,
                        "{id:?}.{name} on {bg_name} is {ratio:.2}:1 (< 4.5:1)"
                    );
                }
            }
            let t = Theme::for_id(id, ColorDepth::TrueColor);
            let hdr_ratio =
                contrast_ratio(t.table_header.fg.unwrap(), t.table_header.bg.unwrap()).unwrap();
            assert!(
                hdr_ratio >= MIN_TEXT_CONTRAST,
                "{id:?} header {hdr_ratio:.2}"
            );
            let sel_ratio =
                contrast_ratio(t.table_selected.fg.unwrap(), t.table_selected.bg.unwrap()).unwrap();
            assert!(
                sel_ratio >= MIN_TEXT_CONTRAST,
                "{id:?} selected {sel_ratio:.2}"
            );
            for (name, col) in [("border", p.border), ("border_focus", p.border_focus)] {
                for bg in [p.surface_0, p.surface_1] {
                    let ratio = contrast_ratio(col, bg).unwrap();
                    assert!(ratio >= MIN_UI_CONTRAST, "{id:?}.{name} {ratio:.2}");
                }
            }
            for (i, series) in p.charts.into_iter().enumerate() {
                let ratio = contrast_ratio(series, p.surface_0).unwrap();
                assert!(ratio >= MIN_UI_CONTRAST, "{id:?}.chart[{i}] {ratio:.2}");
            }
        }
    }

    #[test]
    fn raw_palettes_already_meet_wcag_aa_text_contrast() {
        for &id in ThemeId::ALL {
            if matches!(id, ThemeId::Terminal | ThemeId::Monochrome) {
                continue;
            }
            let raw = palette_of(id);
            let enforced = enforce_palette_contrast(raw);
            assert!(
                contrast_ratio(raw.text, raw.surface_0).unwrap() >= 4.5,
                "{id:?}"
            );
            assert_eq!(enforced.text, raw.text, "{id:?} text needed adjustment");
        }
    }

    #[test]
    fn color_depth_and_quantization_behave_cleanly() {
        let depth = |pairs: &[(&str, &str)]| {
            ColorDepth::from_env(|name| {
                pairs
                    .iter()
                    .find(|(k, _)| *k == name)
                    .map(|(_, v)| v.to_string())
            })
        };
        assert_eq!(depth(&[("COLORTERM", "truecolor")]), ColorDepth::TrueColor);
        assert_eq!(depth(&[("TERM", "xterm-256color")]), ColorDepth::Ansi256);
        assert_eq!(depth(&[("TERM", "xterm")]), ColorDepth::Ansi16);
        assert_eq!(depth(&[("NO_COLOR", "1")]), ColorDepth::Mono);
        let teal = palette_of(ThemeId::Obsidian).primary_bright;
        assert_eq!(adapt(teal, ColorDepth::TrueColor), teal);
        assert!(matches!(
            adapt(teal, ColorDepth::Ansi256),
            Color::Indexed(_)
        ));
        assert!(!matches!(adapt(teal, ColorDepth::Ansi16), Color::Rgb(..)));
        assert_eq!(adapt(teal, ColorDepth::Mono), Color::Reset);
        assert_eq!(
            adapt(Color::Rgb(128, 128, 128), ColorDepth::Ansi256),
            Color::Indexed(244)
        );
    }

    #[test]
    fn monochrome_terminal_persistence_and_scoping() {
        let mono = Theme::for_id(ThemeId::Obsidian, ColorDepth::Mono);
        assert_eq!(mono.id, ThemeId::Monochrome);
        assert!(
            mono.table_selected
                .add_modifier
                .contains(Modifier::REVERSED)
        );
        assert!(mono.text_error.add_modifier.contains(Modifier::UNDERLINED));
        let term = Theme::for_id(ThemeId::Terminal, ColorDepth::TrueColor);
        assert!(!matches!(term.charts[0], Color::Rgb(..)));

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("pmetal").join("tui.json");
        assert_eq!(load_theme_from(&path), ThemeId::Obsidian);
        for &id in ThemeId::ALL {
            save_theme_to(&path, id).unwrap();
            assert_eq!(load_theme_from(&path), id);
        }

        let warm = Theme::for_id(ThemeId::WarmPaper, ColorDepth::TrueColor);
        let dark = Theme::for_id(ThemeId::Obsidian, ColorDepth::TrueColor);
        with_theme(dark, || {
            assert_eq!(theme().id, ThemeId::Obsidian);
            with_theme(warm, || assert!(theme().id.is_light()));
            assert_eq!(theme().id, ThemeId::Obsidian);
        });
    }
}
