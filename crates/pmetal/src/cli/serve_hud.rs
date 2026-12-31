//! Compact live 24-bit TrueColor Braille stderr HUD for `pmetal serve`.
//!
//! Auto-enables only when stderr is a TTY and neither `--plain` nor `NO_COLOR`
//! is set, emitting zero ANSI escape sequences in pipes/logs.

use std::io::IsTerminal as _;

const SPARK_BLOCKS: &[char] = &['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Input snapshot rendered onto one compact stderr HUD frame.
#[derive(Debug, Clone, Default)]
pub struct ServeHudSnapshot {
    pub tok_s: f64,
    pub tok_s_history: Vec<f64>,
    pub ttft_history_ms: Vec<f64>,
    pub ttft_p50_ms: f64,
    pub ttft_p95_ms: f64,
    pub ttft_p99_ms: f64,
    pub phys_footprint_gb: f64,
    pub working_set_gb: f64,
    pub expert_hit_rate: f64,
    pub prefix_ram_hits: u64,
    pub prefix_ssd_hits: u64,
    pub spec_accepted: u64,
    pub spec_drafted: u64,
    pub spec_replayed: u64,
    pub in_flight: u64,
}

/// Determine whether the live TrueColor stderr HUD should be enabled.
pub fn should_enable_hud(plain_flag: bool) -> bool {
    !plain_flag && std::env::var_os("NO_COLOR").is_none() && std::io::stderr().is_terminal()
}

fn braille_wave(samples: &[f64], width: usize) -> String {
    let left_bits = [0x01u8, 0x02, 0x04, 0x40];
    let right_bits = [0x08u8, 0x10, 0x20, 0x80];
    let max_v = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(1.0f64, f64::max);
    let w_dots = width * 2;
    let start = samples.len().saturating_sub(w_dots);
    let view = &samples[start..];
    let pad = w_dots.saturating_sub(view.len());
    let mut cells = vec![0u8; width];
    for (i, &v) in view.iter().enumerate() {
        let x = pad + i;
        let col = x / 2;
        if col >= width {
            continue;
        }
        let filled = ((v / max_v).clamp(0.0, 1.0) * 3.0).round() as usize;
        let bits = if x % 2 == 0 { left_bits } else { right_bits };
        for dot_y in 0..=filled {
            cells[col] |= bits[3 - dot_y];
        }
    }
    cells
        .into_iter()
        .map(|m| char::from_u32(0x2800 | u32::from(m)).unwrap_or(' '))
        .collect()
}

fn sparkline(samples: &[f64], width: usize) -> String {
    let max_v = samples
        .iter()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .fold(1.0f64, f64::max);
    let start = samples.len().saturating_sub(width);
    let view = &samples[start..];
    let mut s = String::with_capacity(width * 3);
    for _ in view.len()..width {
        s.push(' ');
    }
    for &v in view {
        let idx = ((v / max_v).clamp(0.0, 1.0) * (SPARK_BLOCKS.len() - 1) as f64).round() as usize;
        s.push(SPARK_BLOCKS[idx]);
    }
    s
}

/// Format one compact 2-line 24-bit TrueColor ANSI Braille HUD frame.
pub fn format_hud_frame(snap: &ServeHudSnapshot, color: bool) -> String {
    let wave = braille_wave(&snap.tok_s_history, 16);
    let spark = sparkline(&snap.ttft_history_ms, 10);
    let spec_pct = if snap.spec_drafted > 0 {
        snap.spec_accepted as f64 * 100.0 / snap.spec_drafted as f64
    } else {
        0.0
    };
    if !color {
        return format!(
            "tok/s {:>5.1} {wave} | TTFT {:>4.0}/{:>4.0}/{:>4.0}ms {spark}\n\
             EXP {:>4.1}% | PFX R:{} S:{} | SPEC {:>4.1}% rpl:{} | RAM {:.1}/{:.1}G | req:{}",
            snap.tok_s,
            snap.ttft_p50_ms,
            snap.ttft_p95_ms,
            snap.ttft_p99_ms,
            snap.expert_hit_rate * 100.0,
            snap.prefix_ram_hits,
            snap.prefix_ssd_hits,
            spec_pct,
            snap.spec_replayed,
            snap.phys_footprint_gb,
            snap.working_set_gb,
            snap.in_flight,
        );
    }
    format!(
        "\x1b[38;2;86;211;255mtok/s\x1b[0m {:>5.1} \x1b[38;2;86;211;255m{wave}\x1b[0m | \
         \x1b[38;2;255;196;86mTTFT\x1b[0m {:>4.0}/{:>4.0}/{:>4.0}ms \x1b[38;2;255;196;86m{spark}\x1b[0m\n\
         \x1b[38;2;212;134;255mEXP\x1b[0m {:>4.1}% | \
         \x1b[38;2;86;211;255mPFX\x1b[0m R:{} S:{} | \
         \x1b[38;2;255;196;86mSPEC\x1b[0m {:>4.1}% rpl:{} | \
         \x1b[38;2;92;232;148mRAM\x1b[0m {:.1}/{:.1}G | req:{}",
        snap.tok_s,
        snap.ttft_p50_ms,
        snap.ttft_p95_ms,
        snap.ttft_p99_ms,
        snap.expert_hit_rate * 100.0,
        snap.prefix_ram_hits,
        snap.prefix_ssd_hits,
        spec_pct,
        snap.spec_replayed,
        snap.phys_footprint_gb,
        snap.working_set_gb,
        snap.in_flight,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_formats_plain_and_truecolor_braille_frames() {
        let snap = ServeHudSnapshot {
            tok_s: 72.4,
            tok_s_history: vec![20.0, 40.0, 60.0, 72.4],
            ttft_history_ms: vec![150.0, 120.0, 95.0, 80.0],
            ttft_p50_ms: 80.0,
            ttft_p95_ms: 140.0,
            ttft_p99_ms: 210.0,
            phys_footprint_gb: 6.2,
            working_set_gb: 24.0,
            expert_hit_rate: 0.91,
            prefix_ram_hits: 12,
            prefix_ssd_hits: 3,
            spec_accepted: 18,
            spec_drafted: 24,
            spec_replayed: 6,
            in_flight: 2,
        };
        let plain = format_hud_frame(&snap, false);
        assert!(!plain.contains("\x1b["));
        assert!(plain.contains("72.4") && plain.contains("PFX R:12 S:3"));

        let color = format_hud_frame(&snap, true);
        assert!(color.contains("\x1b[38;2;"));
        assert!(
            color
                .chars()
                .any(|c| ('\u{2800}'..='\u{28FF}').contains(&c))
        );
        assert!(!should_enable_hud(true));
    }
}
