//! Time series with a shared sample cursor. The same scale maps data to
//! Braille dots, grid labels, hover positions and draggable hit regions.
use crate::tui::{
    mouse::{HitTarget, publish},
    theme::theme,
};
use pmetal_core::StepMetrics;
use ratatui::{
    buffer::Buffer,
    layout::Rect,
    style::Color,
    symbols::Marker,
    text::{Line, Span},
    widgets::{
        Widget,
        canvas::{Canvas, Line as Segment, Points},
    },
};

pub struct Trace<'a> {
    pub title: &'a str,
    pub color: Color,
    pub samples: &'a [StepMetrics],
    pub value: fn(&StepMetrics) -> f64,
    pub cursor: Option<usize>,
}

pub fn plot_area(area: Rect) -> Rect {
    let mut r = area.inner(ratatui::layout::Margin::new(1, 1));
    let margin = if r.width >= 28 { 9 } else { 0 };
    r.x += margin;
    r.width -= margin;
    r.height = r.height.saturating_sub(u16::from(r.height >= 4));
    r
}

fn scale(v: f64) -> String {
    if v == 0.0 {
        "0".into()
    } else if !(0.001..10000.).contains(&v.abs()) {
        format!("{v:.1e}")
    } else if v.abs() >= 100. {
        format!("{v:.1}")
    } else {
        format!("{v:.3}")
    }
}

// Sample indices preserve the order of resumed jobs whose step counter restarts.
pub fn sample_at(area: Rect, col: u16, len: usize) -> usize {
    let width = area.width.saturating_sub(1).max(1) as usize;
    let x = (col.saturating_sub(area.x) as usize).min(width);
    (x * len.saturating_sub(1) + width / 2) / width
}

impl Widget for Trace<'_> {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let t = theme();
        let samples = self.samples;
        let read = self.value;
        let plot = plot_area(area);
        let accent = t.text_bright.fg(self.color);
        let current = self
            .cursor
            .and_then(|i| samples.get(i))
            .or_else(|| samples.last());
        let value = current
            .map(read)
            .filter(|v| v.is_finite())
            .map(scale)
            .unwrap_or_else(|| "—".into());
        let block = ratatui::widgets::Block::bordered()
            .border_type(ratatui::widgets::BorderType::Rounded)
            .border_style(t.block)
            .title(Line::from(vec![
                Span::styled(format!(" {} ", self.title), t.block_title),
                Span::styled(format!(" {value} "), accent),
            ]));
        block.render(area, buf);
        if plot.width < 2 || plot.height == 0 || samples.is_empty() {
            return;
        }
        publish(plot, HitTarget::Trace(plot));
        let (lo, hi) = samples
            .iter()
            .map(read)
            .filter(|v| v.is_finite())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        if !lo.is_finite() {
            Line::styled("No readings reported", t.text_muted).render(plot, buf);
            return;
        }
        let last = samples.len() - 1;
        let x_max = last.max(1) as f64;
        let range = hi - lo;
        let y = |v: f64| if range > 0. { (v - lo) / range } else { 0.5 };
        Canvas::default()
            .background_color(t.root.bg.unwrap_or(Color::Reset))
            .marker(Marker::Braille)
            .x_bounds([0., x_max])
            .y_bounds([0., 1.])
            .paint(|ctx| {
                let mut prev = None;
                for (i, s) in samples.iter().enumerate() {
                    let v = read(s);
                    if !v.is_finite() {
                        prev = None;
                        continue;
                    }
                    let point = (i as f64, y(v));
                    if let Some((x1, y1)) = prev {
                        ctx.draw(&Segment {
                            x1,
                            y1,
                            x2: point.0,
                            y2: point.1,
                            color: self.color,
                        });
                    } else {
                        ctx.draw(&Points {
                            coords: &[point],
                            color: self.color,
                        });
                    }
                    prev = Some(point);
                }
            })
            .render(plot, buf);
        let cursor = self
            .cursor
            .filter(|&i| i < samples.len())
            .map(|i| plot.x + (i as f64 / x_max * f64::from(plot.width - 1)).round() as u16);
        for row in 0..plot.height {
            let cy = plot.y + row;
            let grid =
                row == 0 || row + 1 == plot.height || (plot.height >= 7 && row == plot.height / 2);
            if grid && plot.x > area.x + 1 && (range > 0. || row == 0) {
                let f = f64::from(row) / f64::from(plot.height.saturating_sub(1).max(1));
                Line::styled(format!("{:>8}", scale(hi - range * f)), t.chart_axis)
                    .render(Rect::new(area.x + 1, cy, 8, 1), buf);
            }
            for x in plot.x..plot.right() {
                let cell = &mut buf[(x, cy)];
                let blank = matches!(cell.symbol(), " " | "⠀");
                if Some(x) == cursor {
                    if blank {
                        cell.set_symbol("┊").set_style(t.chart_axis);
                    } else {
                        cell.set_symbol("●").set_style(accent);
                    }
                } else if blank && grid && (x - plot.x).is_multiple_of(3) {
                    cell.set_symbol("·").set_style(t.block);
                }
            }
        }
        if plot.bottom() + 1 < area.bottom() {
            let axis = Rect::new(plot.x, plot.bottom(), plot.width, 1);
            Line::styled(format!("Step {}", samples[0].step), t.chart_axis).render(axis, buf);
            if axis.width >= 20 && last > 0 {
                Line::styled(samples[last].step.to_string(), t.chart_axis)
                    .right_aligned()
                    .render(axis, buf);
            }
        }
    }
}
