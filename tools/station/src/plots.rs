//! Telemetry plots: one panel per value, sharing the time axis. Raw
//! detection and filter estimate for the box, then the commands.

use std::hash::Hash;
use std::ops::RangeInclusive;

use eframe::egui::{self, Color32, Id, RichText, Shape, Stroke};
use egui_plot::{HoverPosition, Line, LineStyle, Plot, PlotPoint, Points, VLine};

use crate::session::TelemetryPoint;
use crate::telemetry::Field;

// Validated categorical slots 1 to 3 of the default palette, dark mode.
// Detection and filter also differ by mark: dots vs line.
pub const DETECTION_COLOR: Color32 = Color32::from_rgb(0x33, 0x8c, 0xed);
pub const FILTER_COLOR: Color32 = Color32::from_rgb(0xe7, 0x66, 0x24);
pub const COMMAND_COLOR: Color32 = Color32::from_rgb(0x00, 0xa8, 0x88);
/// Setpoint and frame center: secondary text ink
pub const REFERENCE_COLOR: Color32 = Color32::from_rgb(0x9c, 0x9c, 0x9c);
/// The frame shown: primary text ink
pub const CURSOR_COLOR: Color32 = Color32::from_rgb(0xef, 0xef, 0xef);

/// What a panel shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Panel {
    Box(Field),
    Throttle,
    Steering,
}

/// In display order: row by row, two per row. Width and height are not
/// plotted: the area already shows them.
const PANELS: [Panel; 6] = [
    Panel::Box(Field::Area),
    Panel::Box(Field::Age),
    Panel::Box(Field::CenterX),
    Panel::Box(Field::CenterY),
    Panel::Throttle,
    Panel::Steering,
];

impl Panel {
    fn title(self) -> &'static str {
        match self {
            Panel::Box(field) => field.title(),
            Panel::Throttle => "Throttle command (-1 brake, 1 full speed)",
            Panel::Steering => "Steering command (-1 full left, 1 full right)",
        }
    }

    fn format(self, value: f64) -> String {
        match self {
            Panel::Box(field) => field.format(value),
            Panel::Throttle | Panel::Steering => format!("{value:.3}"),
        }
    }
}

#[derive(Default)]
struct PanelData {
    detection: Vec<PlotPoint>,
    /// Split where the target is lost, to leave a gap
    filter: Vec<Vec<PlotPoint>>,
    reference: Vec<PlotPoint>,
    /// Split where the motors start or stop following: (applied, points)
    command: Vec<(bool, Vec<PlotPoint>)>,
}

/// Telemetry ready to plot, x in seconds.
pub struct PlotData {
    panels: Vec<(Panel, PanelData)>,
}

impl PlotData {
    /// x = pts - t0.
    pub fn build<'a>(points: impl IntoIterator<Item = &'a TelemetryPoint>, t0: f64) -> Self {
        let mut panels: Vec<_> = PANELS.iter().map(|&p| (p, PanelData::default())).collect();
        let mut filter_visible = false;
        let mut command_visible = false;
        for point in points {
            let x = point.pts - t0;
            let telemetry = &point.telemetry;
            for (kind, panel) in panels.iter_mut() {
                match *kind {
                    Panel::Box(field) => {
                        if let Some(det) = &telemetry.det {
                            panel.detection.push(PlotPoint::new(x, field.get(det)));
                        }
                        if let Some(filt) = &telemetry.filt {
                            if !filter_visible {
                                panel.filter.push(Vec::new());
                            }
                            panel.filter.last_mut().unwrap().push(PlotPoint::new(x, field.get(filt)));
                        }
                        if let Some(reference) = field.reference(telemetry) {
                            panel.reference.push(PlotPoint::new(x, reference));
                        }
                    }
                    Panel::Throttle | Panel::Steering => {
                        let Some(cmd) = &telemetry.cmd else { continue };
                        let value = if *kind == Panel::Throttle { cmd.throttle } else { cmd.steering };
                        let point = PlotPoint::new(x, value);
                        let last = panel.command.last_mut().filter(|_| command_visible);
                        match last {
                            Some((applied, segment)) if *applied == cmd.applied => segment.push(point),
                            // Starts where the previous segment ends: no gap in the line
                            Some((_, segment)) => {
                                let start = segment[segment.len() - 1];
                                panel.command.push((cmd.applied, vec![start, point]));
                            }
                            None => panel.command.push((cmd.applied, vec![point])),
                        }
                    }
                }
            }
            filter_visible = telemetry.filt.is_some();
            command_visible = telemetry.cmd.is_some();
        }
        Self { panels }
    }
}

/// How a series is drawn, for the legend and the readout.
#[derive(Clone, Copy)]
pub enum Mark {
    Dot(Color32),
    Line(Color32),
    Dashed(Color32),
    Cursor(Color32),
}

/// Draws a small sample of a series' mark, inline with text.
pub fn mark(ui: &mut egui::Ui, mark: Mark) {
    let (rect, _) = ui.allocate_exact_size(egui::vec2(18.0, 12.0), egui::Sense::hover());
    let painter = ui.painter();
    let (left, right, center) = (rect.left_center(), rect.right_center(), rect.center());
    match mark {
        Mark::Dot(color) => {
            painter.circle_filled(center, 3.5, color);
        }
        Mark::Line(color) => {
            painter.line_segment([left, right], Stroke::new(2.0, color));
        }
        Mark::Dashed(color) => {
            painter.extend(Shape::dashed_line(&[left, right], Stroke::new(1.5, color), 4.0, 3.0));
        }
        Mark::Cursor(color) => {
            let half_height = egui::vec2(0.0, 6.0);
            painter.line_segment([center - half_height, center + half_height], Stroke::new(1.5, color));
        }
    }
}

/// The legend, shared by all panels.
pub fn legend(ui: &mut egui::Ui, with_cursor: bool) {
    ui.horizontal_wrapped(|ui| {
        let item = |ui: &mut egui::Ui, kind: Mark, label: &str| {
            mark(ui, kind);
            ui.label(label);
            ui.add_space(10.0);
        };
        item(ui, Mark::Dot(DETECTION_COLOR), "detection");
        item(ui, Mark::Line(FILTER_COLOR), "filter estimate");
        item(ui, Mark::Dashed(REFERENCE_COLOR), "setpoint / frame center");
        item(ui, Mark::Line(COMMAND_COLOR), "command");
        item(ui, Mark::Dashed(COMMAND_COLOR), "command, not sent to the motors");
        if with_cursor {
            item(ui, Mark::Cursor(CURSOR_COLOR), "frame shown: click a plot to jump");
        }
    });
}

/// Draws the panels in two columns. `x_range`: fixed time range (live),
/// otherwise the plots fit the data and can be zoomed. Returns the time
/// clicked, if any.
pub fn show(
    ui: &mut egui::Ui,
    data: &PlotData,
    id_salt: impl Hash + Copy + std::fmt::Debug,
    cursor: Option<f64>,
    x_range: Option<RangeInclusive<f64>>,
    x_label: &str,
) -> Option<f64> {
    let group = Id::new(("plots", id_salt));
    let rows = data.panels.len().div_ceil(2);
    let title_height = ui.text_style_height(&egui::TextStyle::Small) + ui.spacing().item_spacing.y;
    let plot_height = ((ui.available_height() - rows as f32 * (title_height + 6.0)) / rows as f32).max(60.0);
    let mut clicked = None;

    ui.columns(2, |columns| {
        for (i, (kind, panel)) in data.panels.iter().enumerate() {
            let ui = &mut columns[i % 2];
            ui.label(RichText::new(kind.title()).small());
            let last_row = i / 2 == rows - 1;
            let fixed = x_range.is_some();

            let mut plot = Plot::new(Id::new((group, *kind)))
                .height(plot_height)
                .link_axis(group, [true, false])
                .link_cursor(group, [true, false])
                .y_axis_min_width(44.0)
                .show_axes([last_row, true])
                .auto_bounds([!fixed, true])
                .allow_drag([!fixed, !fixed])
                .allow_zoom([!fixed, !fixed])
                .allow_scroll([!fixed, !fixed])
                // Readout of the data point under the pointer
                .label_formatter(move |pos| match pos {
                    HoverPosition::NearDataPoint { plot_name, position, .. } if !plot_name.is_empty() => {
                        Some(format!("{plot_name}\n{}\nt = {:.3} s", kind.format(position.y), position.x))
                    }
                    _ => None,
                });
            if last_row {
                plot = plot.x_axis_label(x_label);
            }
            plot = match kind {
                // Always the full range: full lock must look like full lock
                Panel::Steering => plot.include_y(-1.0).include_y(1.0),
                Panel::Throttle => plot.include_y(0.0),
                Panel::Box(_) => plot,
            };

            let response = plot.show(ui, |plot_ui| {
                if let Some(range) = x_range.clone() {
                    plot_ui.set_plot_bounds_x(range);
                }
                if !panel.reference.is_empty() {
                    plot_ui.line(
                        Line::new("setpoint / frame center", panel.reference.as_slice())
                            .color(REFERENCE_COLOR)
                            .width(1.5)
                            .style(LineStyle::dashed_dense()),
                    );
                }
                for segment in &panel.filter {
                    plot_ui.line(Line::new("filter estimate", segment.as_slice()).color(FILTER_COLOR).width(2.0));
                }
                for (applied, segment) in &panel.command {
                    let (name, style) = if *applied {
                        ("command", LineStyle::Solid)
                    } else {
                        ("command, not sent to the motors", LineStyle::dashed_loose())
                    };
                    plot_ui.line(
                        Line::new(name, segment.as_slice()).color(COMMAND_COLOR).width(2.0).style(style),
                    );
                }
                plot_ui.points(
                    Points::new("detection", panel.detection.as_slice())
                        .color(DETECTION_COLOR)
                        .radius(2.0)
                        .filled(true),
                );
                if let Some(x) = cursor {
                    plot_ui.vline(VLine::new("frame shown", x).color(CURSOR_COLOR).width(1.0).allow_hover(false));
                }
                if plot_ui.response().clicked() {
                    plot_ui.pointer_coordinate().map(|p| p.x)
                } else {
                    None
                }
            });
            clicked = clicked.or(response.inner);
        }
    });
    clicked
}
