//! Terminal color depth detection, palette quantization, and WCAG contrast math.

use ratatui::style::Color;

use crate::tui::palettes::Palette;

/// Minimum WCAG AA contrast ratios.
pub const MIN_TEXT_CONTRAST: f64 = 4.5;
pub const MIN_UI_CONTRAST: f64 = 3.0;

/// How many colors the terminal can show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorDepth {
    /// No color: `NO_COLOR` is set or the terminal is `dumb`.
    Mono,
    /// The 16 ANSI colors.
    Ansi16,
    /// The 256-color palette.
    Ansi256,
    /// 24-bit color.
    TrueColor,
}

impl ColorDepth {
    /// What the environment says the terminal supports.
    pub fn detect() -> Self {
        Self::from_env(|name| std::env::var(name).ok())
    }

    pub(crate) fn from_env(var: impl Fn(&str) -> Option<String>) -> Self {
        if var("NO_COLOR").is_some_and(|v| !v.is_empty()) {
            return Self::Mono;
        }
        let term = var("TERM").unwrap_or_default();
        if term == "dumb" {
            return Self::Mono;
        }
        let colorterm = var("COLORTERM").unwrap_or_default().to_ascii_lowercase();
        if colorterm == "truecolor" || colorterm == "24bit" {
            return Self::TrueColor;
        }
        if term.contains("256color") || term.contains("direct") {
            return Self::Ansi256;
        }
        Self::Ansi16
    }
}

/// WCAG relative luminance of an sRGB color.
pub fn relative_luminance(color: Color) -> Option<f64> {
    let Color::Rgb(r, g, b) = color else {
        return None;
    };
    let channel = |v: u8| {
        let v = f64::from(v) / 255.0;
        if v <= 0.03928 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    Some(0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b))
}

/// WCAG contrast ratio between two RGB colors (returns `None` for non-RGB).
pub fn contrast_ratio(a: Color, b: Color) -> Option<f64> {
    let (la, lb) = (relative_luminance(a)?, relative_luminance(b)?);
    let (hi, lo) = if la > lb { (la, lb) } else { (lb, la) };
    Some((hi + 0.05) / (lo + 0.05))
}

pub(crate) fn best_text_on(bg: Color, a: Color, b: Color) -> Color {
    let ca = contrast_ratio(a, bg).unwrap_or(0.0);
    let cb = contrast_ratio(b, bg).unwrap_or(0.0);
    if ca >= cb { a } else { b }
}

/// Adjust `fg` toward white (dark bg) or black (light bg) until it meets
/// `min_ratio` against every RGB surface in `bgs`.
pub fn ensure_contrast(fg: Color, bgs: &[Color], min_ratio: f64) -> Color {
    let Color::Rgb(..) = fg else {
        return fg;
    };
    let rgb_bgs: Vec<Color> = bgs
        .iter()
        .copied()
        .filter(|c| matches!(c, Color::Rgb(..)))
        .collect();
    if rgb_bgs.is_empty() {
        return fg;
    }
    let meets = |cand: Color| {
        rgb_bgs
            .iter()
            .all(|&bg| contrast_ratio(cand, bg).unwrap_or(21.0) >= min_ratio)
    };
    if meets(fg) {
        return fg;
    }
    let avg_lum: f64 = rgb_bgs
        .iter()
        .filter_map(|&c| relative_luminance(c))
        .sum::<f64>()
        / rgb_bgs.len() as f64;
    let target = if avg_lum < 0.5 {
        Color::Rgb(255, 255, 255)
    } else {
        Color::Rgb(0, 0, 0)
    };
    for step in 1..=24 {
        let cand = lerp_color(fg, target, step as f64 / 24.0);
        if meets(cand) {
            return cand;
        }
    }
    target
}

/// Enforce WCAG AA minimums on every semantic role of a raw RGB [`Palette`].
pub fn enforce_palette_contrast(mut p: Palette) -> Palette {
    let surfaces = [p.surface_0, p.surface_1];
    let raised = [p.surface_0, p.surface_1, p.surface_2];
    p.text = ensure_contrast(p.text, &surfaces, MIN_TEXT_CONTRAST);
    p.text_dim = ensure_contrast(p.text_dim, &surfaces, MIN_TEXT_CONTRAST);
    p.text_muted = ensure_contrast(p.text_muted, &surfaces, MIN_TEXT_CONTRAST);
    p.text_bright = ensure_contrast(p.text_bright, &raised, MIN_TEXT_CONTRAST);
    p.primary_bright = ensure_contrast(p.primary_bright, &raised, MIN_TEXT_CONTRAST);
    p.accent = ensure_contrast(p.accent, &raised, MIN_TEXT_CONTRAST);
    p.success = ensure_contrast(p.success, &surfaces, MIN_TEXT_CONTRAST);
    p.warning = ensure_contrast(p.warning, &surfaces, MIN_TEXT_CONTRAST);
    p.error = ensure_contrast(p.error, &surfaces, MIN_TEXT_CONTRAST);
    p.border = ensure_contrast(p.border, &surfaces, MIN_UI_CONTRAST);
    p.border_focus = ensure_contrast(p.border_focus, &surfaces, MIN_UI_CONTRAST);
    for color in &mut p.charts {
        *color = ensure_contrast(*color, &surfaces, MIN_UI_CONTRAST);
    }
    p
}

/// Quantize `color` to what a terminal showing `depth` colors can display.
pub fn adapt(color: Color, depth: ColorDepth) -> Color {
    let Color::Rgb(r, g, b) = color else {
        return color;
    };
    match depth {
        ColorDepth::TrueColor => color,
        ColorDepth::Ansi256 => Color::Indexed(nearest_256(r, g, b)),
        ColorDepth::Ansi16 => nearest_16(r, g, b),
        ColorDepth::Mono => Color::Reset,
    }
}

fn nearest_256(r: u8, g: u8, b: u8) -> u8 {
    const STEPS: [u8; 6] = [0, 95, 135, 175, 215, 255];
    let nearest_step = |v: u8| {
        (0..6)
            .min_by_key(|&i| (i32::from(STEPS[i]) - i32::from(v)).abs())
            .unwrap_or(0)
    };
    let (ri, gi, bi) = (nearest_step(r), nearest_step(g), nearest_step(b));
    let cube = (
        STEPS[ri],
        STEPS[gi],
        STEPS[bi],
        16 + 36 * ri as u8 + 6 * gi as u8 + bi as u8,
    );
    let average = ((u16::from(r) + u16::from(g) + u16::from(b)) / 3) as u8;
    let gray_index = (average.saturating_sub(8) / 10).min(23);
    let gray_level = 8 + 10 * gray_index;
    let gray = (gray_level, gray_level, gray_level, 232 + gray_index);
    let distance = |(cr, cg, cb, _): (u8, u8, u8, u8)| {
        let d = |a: u8, b: u8| (i32::from(a) - i32::from(b)).pow(2);
        d(cr, r) + d(cg, g) + d(cb, b)
    };
    if distance(gray) < distance(cube) {
        gray.3
    } else {
        cube.3
    }
}

fn nearest_16(r: u8, g: u8, b: u8) -> Color {
    const ANSI: [(Color, (u8, u8, u8)); 16] = [
        (Color::Black, (0, 0, 0)),
        (Color::Red, (205, 0, 0)),
        (Color::Green, (0, 205, 0)),
        (Color::Yellow, (205, 205, 0)),
        (Color::Blue, (0, 0, 238)),
        (Color::Magenta, (205, 0, 205)),
        (Color::Cyan, (0, 205, 205)),
        (Color::Gray, (229, 229, 229)),
        (Color::DarkGray, (127, 127, 127)),
        (Color::LightRed, (255, 0, 0)),
        (Color::LightGreen, (0, 255, 0)),
        (Color::LightYellow, (255, 255, 0)),
        (Color::LightBlue, (92, 92, 255)),
        (Color::LightMagenta, (255, 0, 255)),
        (Color::LightCyan, (0, 255, 255)),
        (Color::White, (255, 255, 255)),
    ];
    ANSI.iter()
        .min_by_key(|(_, (cr, cg, cb))| {
            let d = |a: u8, b: u8| (i32::from(a) - i32::from(b)).pow(2);
            d(*cr, r) + d(*cg, g) + d(*cb, b)
        })
        .map_or(Color::Reset, |(color, _)| *color)
}

/// Linearly interpolate between two RGB colors.
pub fn lerp_color(a: Color, b: Color, t: f64) -> Color {
    let t = t.clamp(0.0, 1.0) as f32;
    match (a, b) {
        (Color::Rgb(r1, g1, b1), Color::Rgb(r2, g2, b2)) => {
            let r = (r1 as f32 + (r2 as f32 - r1 as f32) * t) as u8;
            let g = (g1 as f32 + (g2 as f32 - g1 as f32) * t) as u8;
            let b = (b1 as f32 + (b2 as f32 - b1 as f32) * t) as u8;
            Color::Rgb(r, g, b)
        }
        _ => {
            if t < 0.5 {
                a
            } else {
                b
            }
        }
    }
}
