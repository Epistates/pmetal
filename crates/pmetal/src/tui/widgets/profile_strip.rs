//! Shared `ModelProfile` capability chip strip used across forms, Models, and Inference.

use pmetal_core::{ModelCategory, ModelProfile};
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::text::{Line, Span};
use ratatui::widgets::Widget;

use crate::tui::theme::theme;

/// Canonical compact capability chips for a [`ModelProfile`].
///
/// Always includes the core hardware/runtime flags requested across surfaces:
/// `thinking`, `direct_metal`, `native_engine`, `moe`, `vision`, `ple`,
/// `audio`, `quantized`, plus `ane`, `mtp`, `dflash`, `looped`, and `video`.
pub fn capability_chips(profile: &ModelProfile) -> Vec<(&'static str, bool)> {
    let c = &profile.capabilities;
    let mut chips = Vec::with_capacity(13);
    if c.thinking {
        chips.push(("thinking", true));
    }
    if c.direct_metal {
        chips.push(("direct_metal", true));
    }
    if c.native_engine {
        chips.push(("native_engine", true));
    }
    if c.moe {
        chips.push(("moe", true));
    }
    if c.chat_vision || c.vision {
        chips.push(("vision", true));
    }
    if c.ple {
        chips.push(("ple", true));
    }
    if c.audio_input {
        chips.push(("audio", true));
    }
    if profile.quantized {
        chips.push(("quantized", true));
    }
    if c.ane {
        chips.push(("ane", true));
    }
    if c.mtp {
        chips.push(("mtp", true));
    }
    if c.dflash {
        chips.push(("dflash", true));
    }
    if c.looped_depth {
        chips.push(("looped", true));
    }
    if c.video_input {
        chips.push(("video", true));
    }
    chips
}

/// Build a styled single-line capability strip showing the family and active chips.
pub fn profile_strip_line(profile: &ModelProfile, max_width: usize) -> Line<'static> {
    let t = theme();
    let mut spans = vec![
        Span::styled(" ", t.text_muted),
        Span::styled(profile.family.clone(), t.kv_value),
    ];
    let mut used = 1 + profile.family.chars().count();
    if profile.category != ModelCategory::Unknown {
        let cat = format!(" {}", profile.category.as_str());
        used += cat.chars().count();
        spans.push(Span::styled(cat, t.text_dim));
    }
    for (chip, active) in capability_chips(profile) {
        let label = format!(" {chip} ");
        let cost = label.chars().count() + 1;
        if used + cost > max_width {
            break;
        }
        used += cost;
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            label,
            if active { t.chip_active } else { t.chip },
        ));
    }
    Line::from(spans)
}

/// Render a one-row capability strip inside `area`.
pub fn render_profile_strip(profile: &ModelProfile, area: Rect, buf: &mut Buffer) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    profile_strip_line(profile, area.width as usize).render(area, buf);
}

#[cfg(test)]
mod tests {
    use super::*;
    use pmetal_core::ModelCapabilities;

    #[test]
    fn chips_include_all_active_wave0_capabilities() {
        let profile = ModelProfile {
            category: ModelCategory::Vlm,
            family: "Qwen3.5".into(),
            quantized: true,
            capabilities: ModelCapabilities {
                thinking: true,
                direct_metal: true,
                native_engine: true,
                moe: true,
                vision: true,
                ple: true,
                audio_input: true,
                ..ModelCapabilities::default()
            },
            ..ModelProfile::default()
        };
        let labels: Vec<_> = capability_chips(&profile)
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        for expected in [
            "thinking",
            "direct_metal",
            "native_engine",
            "moe",
            "vision",
            "ple",
            "audio",
            "quantized",
        ] {
            assert!(
                labels.contains(&expected),
                "missing {expected} in {labels:?}"
            );
        }
    }
}
