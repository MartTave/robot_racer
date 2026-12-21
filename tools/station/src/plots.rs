//! Telemetry plots: one panel per value, raw detection and filter estimate,
//! sharing the time axis.

use std::hash::Hash;
use std::ops::RangeInclusive;

use eframe::egui::{self, Color32, Id, RichText, Shape, Stroke};
use egui_plot::{Line, LineStyle, Plot, PlotPoint, Points, VLine};

use crate::session::TelemetryPoint;
use crate::telemetry::Field;

// Validated categorical slots 1 and 2 of the default palette, dark mode.
// Detection and filter also differ by mark: dots vs line.
pub const DETECTION_COLOR: Color32 = Color32::from_rgb(0x33, 0x8c, 0xed);
pub const FILTER_COLOR: Color32 = Color32::from_rgb(0xe7, 0x66, 0x24);
/// Setpoint and frame center: secondary text ink
pub const REFERENCE_COLOR: Color32 = Color32::from_rgb(0x9c, 0x9c, 0x9c);
/// The frame shown: primary text ink
pub const CURSOR_COLOR: Color32 = Color32::from_rgb(0xef, 0xef, 0xef);

#[derive(Default)]
struct PanelData {
    detection: Vec<PlotPoint>,
    /// Split where the target is lost, to leave a gap
    filter: Vec<Vec<PlotPoint>>,
    reference: Vec<PlotPoint>,
}

/// Telemetry ready to plot, x in seconds.
pub struct PlotData {
    panels: Vec<(Field, PanelData)>,
}

impl PlotData {
    /// x = pts - t0.
    pub fn build<'a>(points: impl IntoIterator<Item = &'a TelemetryPoint>, t0: f64) -> Self {
        let mut panels: Vec<_> = Field::PLOTTED.iter().map(|&f| (f, PanelData::default())).collect();
        let mut filter_visible = false;
        for point in points {
            let x = point.pts - t0;
            let telemetry = &point.telemetry;
            for (field, panel) in panels.iter_mut() {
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
            filter_visible = telemetry.filt.is_some();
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
        for (i, (field, panel)) in data.panels.iter().enumerate() {
            let ui = &mut columns[i % 2];
            ui.label(RichText::new(field.title()).small());
            let last_row = i / 2 == rows - 1;
            let fixed = x_range.is_some();

            let mut plot = Plot::new(Id::new((group, *field)))
                .height(plot_height)
                .link_axis(group, [true, false])
                .link_cursor(group, [true, false])
                .y_axis_min_width(44.0)
                .show_axes([last_row, true])
                .auto_bounds([!fixed, true])
                .allow_drag([!fixed, !fixed])
                .allow_zoom([!fixed, !fixed])
                .allow_scroll([!fixed, !fixed]);
            if last_row {
                plot = plot.x_axis_label(x_label);
            }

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
                plot_ui.points(
                    Points::new("detection", panel.detection.as_slice())
                        .color(DETECTION_COLOR)
                        .radius(2.0)
                        .filled(true),
                );
                if let Some(x) = cursor {
                    plot_ui.vline(VLine::new("frame shown", x).color(CURSOR_COLOR).width(1.0));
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
