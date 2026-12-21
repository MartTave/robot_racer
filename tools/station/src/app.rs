//! The window: live video and telemetry, recording, and review of a
//! recorded or opened session.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eframe::egui::{
    self, Align, Button, CentralPanel, Color32, ColorImage, Id, Key, Layout, Modal, Panel, RichText,
    TextureHandle, TextureOptions, ViewportCommand,
};

use crate::net::{self, Live};
use crate::plots::{self, DETECTION_COLOR, FILTER_COLOR, Mark, PlotData};
use crate::session::Session;
use crate::telemetry::{Field, Telemetry};
use crate::video::{FrameDecoder, Slot};

/// Seconds of telemetry shown by the live plots.
const LIVE_WINDOW: f64 = 20.0;
/// No data for this long: the stream is considered stopped.
const STREAM_TIMEOUT: Duration = Duration::from_secs(1);
const RECORD_COLOR: Color32 = Color32::from_rgb(0xdc, 0x3c, 0x3d);

#[derive(PartialEq, Eq, Clone, Copy)]
enum View {
    Live,
    Review,
}

/// What the user asked for, waiting for the unsaved-session question.
enum Action {
    Record,
    Open(PathBuf),
    Quit,
}

/// A session being reviewed, with the frame shown.
struct Review {
    session: Session,
    plot_data: PlotData,
    decoder: FrameDecoder,
    /// The frame selected
    index: usize,
    /// The frame in the texture
    shown: Option<usize>,
    requested: Option<usize>,
    /// Playing since this instant, from this session time
    playing: Option<(Instant, f64)>,
}

impl Review {
    fn new(session: Session, ctx: &egui::Context) -> Self {
        let plot_data = PlotData::build(&session.telemetry, session.t0());
        let decoder = FrameDecoder::new(session.frames.clone(), ctx.clone());
        Self { session, plot_data, decoder, index: 0, shown: None, requested: None, playing: None }
    }

    fn last_index(&self) -> usize {
        self.session.frames.len() - 1
    }

    fn seek(&mut self, index: usize) {
        self.index = index.min(self.last_index());
        self.playing = None;
    }

    fn toggle_play(&mut self) {
        if self.playing.is_some() {
            self.playing = None;
        } else {
            if self.index == self.last_index() {
                self.index = 0;
            }
            self.playing = Some((Instant::now(), self.session.frame_time(self.index)));
        }
    }
}

pub struct StationApp {
    port: u16,
    live: Arc<Mutex<Live>>,
    live_image: Slot<ColorImage>,
    texture: Option<TextureHandle>,
    /// What the texture holds
    texture_is_live: bool,
    last_live_image: Option<Instant>,
    review: Option<Review>,
    view: View,
    /// Waiting for the user to save or discard the session
    pending: Option<Action>,
    /// Set once the user agreed to quit
    may_close: bool,
    /// Last message for the user, and whether it is an error
    message: Option<(String, bool)>,
    /// For the data rate: (time, bytes) at the last measure, and the rate
    rate_sample: (Instant, u64),
    rate: f64,
}

impl StationApp {
    /// `open`: a session to open right away.
    pub fn new(ctx: &egui::Context, port: u16, open: Option<PathBuf>) -> Self {
        let live = Arc::new(Mutex::new(Live::default()));
        let live_image: Slot<ColorImage> = Arc::default();
        net::spawn_receiver(port, live.clone(), live_image.clone(), ctx.clone());
        let mut app = Self {
            port,
            live,
            live_image,
            texture: None,
            texture_is_live: false,
            last_live_image: None,
            review: None,
            view: View::Live,
            pending: None,
            may_close: false,
            message: None,
            rate_sample: (Instant::now(), 0),
            rate: 0.0,
        };
        if let Some(path) = open {
            app.perform(Action::Open(path), ctx);
        }
        app
    }

    fn is_recording(&self) -> bool {
        self.live.lock().unwrap().recording.is_some()
    }

    fn has_unsaved_session(&self) -> bool {
        self.review.as_ref().is_some_and(|r| !r.session.saved)
    }

    fn info(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), false));
    }

    fn error(&mut self, text: impl Into<String>) {
        self.message = Some((text.into(), true));
    }

    // ---------------------------------------
    // Actions
    // ---------------------------------------

    /// Does `action`, after asking to save the session if it is not saved.
    fn request(&mut self, action: Action, ctx: &egui::Context) {
        if self.has_unsaved_session() {
            self.pending = Some(action);
        } else {
            self.perform(action, ctx);
        }
    }

    fn perform(&mut self, action: Action, ctx: &egui::Context) {
        match action {
            Action::Record => {
                self.review = None;
                self.live.lock().unwrap().recording = Some(Session::new());
                self.view = View::Live;
                self.info("Recording");
            }
            Action::Open(path) => match Session::load(&path) {
                Ok(session) => {
                    self.info(format!("Opened {}", session.name()));
                    self.review = Some(Review::new(session, ctx));
                    self.view = View::Review;
                }
                Err(error) => self.error(format!("{error:#}")),
            },
            Action::Quit => {
                self.may_close = true;
                ctx.send_viewport_cmd(ViewportCommand::Close);
            }
        }
    }

    fn stop_recording(&mut self, ctx: &egui::Context) {
        let Some(mut session) = self.live.lock().unwrap().recording.take() else { return };
        session.finish();
        if session.frames.is_empty() {
            self.error("Nothing recorded: no video was received");
            return;
        }
        self.info(format!(
            "Recorded {:.1} s, {} frames. Not saved yet.",
            session.duration(),
            session.frames.len()
        ));
        self.review = Some(Review::new(session, ctx));
        self.view = View::Review;
    }

    /// Asks where to save the session and saves it. True if saved.
    fn save_session(&mut self) -> bool {
        let Some(review) = self.review.as_mut() else { return false };
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save the session")
            .add_filter("MPEG-TS recording", &["ts"])
            .set_file_name(review.session.default_file_name());
        if let Some(dir) = review.session.path.as_ref().and_then(|p| p.parent()) {
            dialog = dialog.set_directory(dir);
        }
        let Some(path) = dialog.save_file() else { return false };
        match review.session.save(&path) {
            Ok(()) => {
                self.info(format!("Saved {}", path.display()));
                true
            }
            Err(error) => {
                self.error(format!("{error:#}"));
                false
            }
        }
    }

    // ---------------------------------------
    // Per-frame updates
    // ---------------------------------------

    fn handle_close_request(&mut self, ctx: &egui::Context) {
        if !ctx.input(|i| i.viewport().close_requested()) || self.may_close {
            return;
        }
        if self.is_recording() {
            self.stop_recording(ctx);
        }
        if self.has_unsaved_session() {
            ctx.send_viewport_cmd(ViewportCommand::CancelClose);
            self.pending = Some(Action::Quit);
        }
    }

    /// Shortcuts: R record / stop, Ctrl+S save, Ctrl+O open. In review:
    /// arrows step, Home / End, space plays.
    fn handle_keys(&mut self, ctx: &egui::Context) {
        if self.pending.is_some() || ctx.egui_wants_keyboard_input() {
            return;
        }
        let (record, save, open) = ctx.input_mut(|input| {
            (
                input.key_pressed(Key::R) && input.modifiers.is_none(),
                input.consume_key(egui::Modifiers::COMMAND, Key::S),
                input.consume_key(egui::Modifiers::COMMAND, Key::O),
            )
        });
        let recording = self.is_recording();
        if record {
            if recording {
                self.stop_recording(ctx);
            } else {
                self.request(Action::Record, ctx);
            }
        }
        if save && !recording && self.review.is_some() {
            self.save_session();
        }
        if open && !recording {
            self.open_dialog(ctx);
        }

        if self.view != View::Review {
            return;
        }
        let Some(review) = self.review.as_mut() else { return };
        ctx.input(|input| {
            let last = review.last_index();
            if input.key_pressed(Key::ArrowRight) {
                review.seek((review.index + 1).min(last));
            }
            if input.key_pressed(Key::ArrowLeft) {
                review.seek(review.index.saturating_sub(1));
            }
            if input.key_pressed(Key::Home) {
                review.seek(0);
            }
            if input.key_pressed(Key::End) {
                review.seek(last);
            }
            if input.key_pressed(Key::Space) {
                review.toggle_play();
            }
        });
    }

    fn open_dialog(&mut self, ctx: &egui::Context) {
        if let Some(path) = rfd::FileDialog::new()
            .set_title("Open a session")
            .add_filter("MPEG-TS recording", &["ts"])
            .pick_file()
        {
            self.request(Action::Open(path), ctx);
        }
    }

    /// Puts the right image in the texture: live, or the reviewed frame.
    fn update_video(&mut self, ctx: &egui::Context) {
        let live_image = self.live_image.lock().unwrap().take();
        if live_image.is_some() {
            self.last_live_image = Some(Instant::now());
        }

        let image = match self.view {
            View::Live => live_image.map(|image| (true, egui::ImageData::from(image))),
            View::Review => {
                let Some(review) = self.review.as_mut() else { return };
                if let Some((start, from)) = review.playing {
                    let time = from + start.elapsed().as_secs_f64();
                    review.index = review.session.frame_at(time);
                    if review.index == review.last_index() {
                        review.playing = None;
                    }
                    ctx.request_repaint();
                }
                if review.requested != Some(review.index) {
                    review.decoder.request(review.index);
                    review.requested = Some(review.index);
                }
                review.decoder.take().map(|(index, image)| {
                    review.shown = Some(index);
                    (false, egui::ImageData::from(image))
                })
            }
        };

        if let Some((is_live, image)) = image {
            self.texture_is_live = is_live;
            match &mut self.texture {
                Some(texture) => texture.set(image, TextureOptions::LINEAR),
                None => self.texture = Some(ctx.load_texture("video", image, TextureOptions::LINEAR)),
            }
        }
    }

    fn update_rate(&mut self, bytes: u64) {
        let (time, previous) = self.rate_sample;
        let elapsed = time.elapsed().as_secs_f64();
        if elapsed >= 1.0 {
            self.rate = (bytes - previous) as f64 / elapsed;
            self.rate_sample = (Instant::now(), bytes);
        }
    }

    // ---------------------------------------
    // UI
    // ---------------------------------------

    fn toolbar(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let (recording, receiving, lost, bytes, error) = {
            let live = self.live.lock().unwrap();
            let recording = live
                .recording
                .as_ref()
                .map(|s| (s.duration(), s.frames.len(), s.size_bytes()));
            let receiving = live.last_data.is_some_and(|t| t.elapsed() < STREAM_TIMEOUT);
            (recording, receiving, live.lost, live.bytes, live.error.clone())
        };
        self.update_rate(bytes);

        ui.horizontal(|ui| {
            if let Some((duration, frames, size)) = recording {
                if ui
                    .button(RichText::new("⏹ Stop").color(RECORD_COLOR).strong())
                    .on_hover_text("Stop recording (R)")
                    .clicked()
                {
                    self.stop_recording(&ctx);
                }
                ui.label(RichText::new("⏺ REC").color(RECORD_COLOR).strong());
                ui.label(format!("{duration:.1} s · {frames} frames · {:.1} MB", size as f64 / 1e6));
            } else if ui
                .button(RichText::new("⏺ Record").color(RECORD_COLOR).strong())
                .on_hover_text("Record the live stream (R)")
                .clicked()
            {
                self.request(Action::Record, &ctx);
            }

            ui.separator();
            let idle = recording.is_none();
            if ui.add_enabled(idle, Button::new("Open…")).on_hover_text("Open a saved session (Ctrl+O)").clicked() {
                self.open_dialog(&ctx);
            }
            if ui
                .add_enabled(idle && self.review.is_some(), Button::new("Save…"))
                .on_hover_text("Save the session (Ctrl+S)")
                .clicked()
            {
                self.save_session();
            }

            ui.separator();
            ui.selectable_value(&mut self.view, View::Live, "Live");
            ui.add_enabled_ui(idle && self.review.is_some(), |ui| {
                ui.selectable_value(&mut self.view, View::Review, "Review");
            });
            if let Some(review) = &self.review {
                let unsaved = if review.session.saved { "" } else { " (not saved)" };
                ui.label(RichText::new(format!("{}{unsaved}", review.session.name())).weak());
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if let Some(error) = error {
                    ui.label(RichText::new(error).color(RECORD_COLOR));
                } else if receiving {
                    ui.label(format!(
                        "UDP :{} · {:.0} kB/s · telemetry lost: {lost}",
                        self.port,
                        self.rate / 1000.0
                    ));
                } else {
                    ui.label(RichText::new(format!("No stream on UDP :{}", self.port)).weak());
                }
                if let Some((text, is_error)) = &self.message {
                    ui.separator();
                    let text = RichText::new(text);
                    ui.label(if *is_error { text.color(RECORD_COLOR) } else { text });
                }
            });
        });
    }

    fn video_panel(&mut self, ui: &mut egui::Ui) {
        Panel::bottom("video controls").show(ui, |ui| {
            ui.add_space(6.0);
            let telemetry = match self.view {
                View::Live => {
                    let live = self.live.lock().unwrap();
                    live.telemetry.back().map(|p| p.telemetry.clone())
                }
                View::Review => {
                    self.review_controls(ui);
                    ui.add_space(6.0);
                    self.review.as_ref().and_then(|r| r.session.telemetry_for_frame(r.index).cloned())
                }
            };
            readout(ui, telemetry.as_ref());
            ui.add_space(4.0);
        });
        CentralPanel::default().show(ui, |ui| self.video_image(ui));
    }

    /// The video, as large as fits, centered.
    fn video_image(&self, ui: &mut egui::Ui) {
        let area = ui.available_rect_before_wrap();
        let showing_live = self.view == View::Live;
        let live_stopped = self.last_live_image.is_none_or(|t| t.elapsed() > STREAM_TIMEOUT);
        let texture = self.texture.as_ref().filter(|_| self.texture_is_live == showing_live);

        match texture {
            Some(texture) if !(showing_live && live_stopped) => {
                let size = texture.size_vec2();
                let scale = (area.width() / size.x).min(area.height() / size.y);
                let rect = egui::Rect::from_center_size(area.center(), size * scale);
                ui.put(rect, egui::Image::new((texture.id(), size * scale)));
            }
            _ if showing_live => {
                let text = format!("Waiting for the video stream on UDP port {}…", self.port);
                ui.put(area, egui::Label::new(RichText::new(text).size(16.0).weak()));
            }
            _ => {
                ui.put(egui::Rect::from_center_size(area.center(), egui::vec2(32.0, 32.0)), egui::Spinner::new());
            }
        }
    }

    fn review_controls(&mut self, ui: &mut egui::Ui) {
        let Some(review) = self.review.as_mut() else { return };
        let last = review.last_index();

        ui.horizontal(|ui| {
            let play = if review.playing.is_some() { "⏸" } else { "▶" };
            if ui.button(play).on_hover_text("Play / pause (space)").clicked() {
                review.toggle_play();
            }
            if ui.button("⏴").on_hover_text("Previous frame (left arrow)").clicked() {
                review.seek(review.index.saturating_sub(1));
            }
            if ui.button("⏵").on_hover_text("Next frame (right arrow)").clicked() {
                review.seek((review.index + 1).min(last));
            }

            let label = format!(
                "{:7.2} s / {:.2} s   frame {} / {}",
                review.session.frame_time(review.index),
                review.session.duration(),
                review.index + 1,
                last + 1
            );
            // The label first, from the right: the slider takes what is left
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.monospace(label);
                ui.spacing_mut().slider_width = (ui.available_width() - 12.0).max(80.0);
                let mut index = review.index;
                if ui.add(egui::Slider::new(&mut index, 0..=last).show_value(false)).changed() {
                    review.seek(index);
                }
            });
        });
    }

    fn plots_panel(&mut self, ui: &mut egui::Ui) {
        match self.view {
            View::Live => {
                let live = self.live.lock().unwrap();
                let newest = live.telemetry.back().map_or(0.0, |p| p.pts);
                let data = PlotData::build(
                    live.telemetry.iter().filter(|p| p.pts >= newest - LIVE_WINDOW),
                    newest,
                );
                drop(live);
                plots::legend(ui, false);
                plots::show(ui, &data, "live", None, Some(-LIVE_WINDOW..=0.0), "time (s, 0 = now)");
            }
            View::Review => {
                let Some(review) = self.review.as_mut() else { return };
                plots::legend(ui, true);
                let cursor = review.session.frame_time(review.index);
                let id = ("review", review.session.id);
                if let Some(time) = plots::show(ui, &review.plot_data, id, Some(cursor), None, "time (s)") {
                    let index = review.session.frame_at(time.max(0.0));
                    review.seek(index);
                }
            }
        }
    }

    fn unsaved_dialog(&mut self, ctx: &egui::Context) {
        let Some(action) = &self.pending else { return };
        let Some(review) = &self.review else {
            // Nothing to save any more
            let action = self.pending.take().unwrap();
            self.perform(action, ctx);
            return;
        };
        let then = match action {
            Action::Record => "start a new recording",
            Action::Open(_) => "open another session",
            Action::Quit => "quit",
        };
        let summary = format!(
            "The last recording ({:.1} s, {} frames) is not saved.\nSave it before you {then}?",
            review.session.duration(),
            review.session.frames.len()
        );

        let mut choice = None;
        let modal = Modal::new(Id::new("unsaved session")).show(ctx, |ui| {
            ui.set_width(380.0);
            ui.heading("Unsaved recording");
            ui.add_space(6.0);
            ui.label(summary);
            ui.add_space(12.0);
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Save…").strong()).clicked() {
                    choice = Some("save");
                }
                if ui.button("Discard").clicked() {
                    choice = Some("discard");
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if ui.button("Cancel").clicked() {
                        choice = Some("cancel");
                    }
                });
            });
        });
        if choice.is_none() && modal.should_close() {
            choice = Some("cancel");
        }

        match choice {
            Some("save") => {
                // Stays open if the save dialog is cancelled or fails
                if self.save_session() {
                    let action = self.pending.take().unwrap();
                    self.perform(action, ctx);
                }
            }
            Some("discard") => {
                self.review = None;
                let action = self.pending.take().unwrap();
                self.perform(action, ctx);
            }
            Some(_) => self.pending = None,
            None => {}
        }
    }
}

/// Values of the telemetry shown: one row per box, one column per value.
fn readout(ui: &mut egui::Ui, telemetry: Option<&Telemetry>) {
    egui::Grid::new("readout").striped(true).spacing([18.0, 4.0]).show(ui, |ui| {
        ui.label("");
        for field in Field::ALL {
            ui.label(RichText::new(field.short_name()).small().weak());
        }
        for header in ["setpoint", "throttle", "steering", "motors"] {
            ui.label(RichText::new(header).small().weak());
        }
        ui.end_row();

        let rows = [
            (Mark::Dot(DETECTION_COLOR), "detection", telemetry.and_then(|t| t.det)),
            (Mark::Line(FILTER_COLOR), "filter", telemetry.and_then(|t| t.filt)),
        ];
        for (i, (kind, name, stats)) in rows.into_iter().enumerate() {
            ui.horizontal(|ui| {
                plots::mark(ui, kind);
                ui.label(name);
            });
            for field in Field::ALL {
                match &stats {
                    Some(stats) => ui.monospace(field.format(field.get(stats))),
                    None => ui.label(RichText::new("—").weak()),
                };
            }
            // Values that are not per box: on the first row
            if i == 0 {
                match telemetry {
                    Some(t) => ui.monospace(Field::Area.format(t.stop_area)),
                    None => ui.label(RichText::new("—").weak()),
                };
                match telemetry.and_then(|t| t.cmd) {
                    Some(cmd) => {
                        ui.monospace(format!("{:+.3}", cmd.throttle));
                        ui.monospace(format!("{:+.3}", cmd.steering));
                        let motors = if cmd.applied { "on" } else { "off" };
                        ui.monospace(motors).on_hover_text(
                            "off: the command was not sent to the motors (--motors-off, or stopped from the gamepad)",
                        );
                    }
                    None => {
                        for _ in 0..3 {
                            ui.label(RichText::new("—").weak());
                        }
                    }
                }
            }
            ui.end_row();
        }
    });
}

impl eframe::App for StationApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.handle_close_request(&ctx);
        self.handle_keys(&ctx);
        self.update_video(&ctx);

        Panel::top("toolbar").show(ui, |ui| {
            ui.add_space(4.0);
            self.toolbar(ui);
            ui.add_space(2.0);
        });
        Panel::right("plots")
            .resizable(true)
            .default_size(ctx.content_rect().width() * 0.5)
            .min_size(320.0)
            .show(ui, |ui| self.plots_panel(ui));
        CentralPanel::default().show(ui, |ui| self.video_panel(ui));

        self.unsaved_dialog(&ctx);

        // The live plots and the "no stream" state change without new data
        if self.view == View::Live {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
    }
}

#[cfg(test)]
mod tests {
    use egui_kittest::Harness;
    use egui_kittest::kittest::Queryable;

    use super::*;
    use crate::ts::tests::ts_packets;

    fn harness() -> Harness<'static, StationApp> {
        Harness::builder()
            .with_size([1400.0, 800.0])
            .build_eframe(|cc| StationApp::new(&cc.egui_ctx, 0, None))
    }

    /// Two frames, the first a keyframe. Not real H.264: the flow does not
    /// need images.
    fn receive_frames(harness: &mut Harness<'static, StationApp>) {
        let mut stream = ts_packets(0x100, 0xE0, &[0, 0, 0, 1, 0x65, 1], 90_000, false);
        stream.extend(ts_packets(0x100, 0xE0, &[0, 0, 0, 1, 0x41, 1], 93_000, false));
        let mut live = harness.state().live.lock().unwrap();
        live.recording.as_mut().expect("recording").push(&stream);
    }

    fn click(harness: &mut Harness<'static, StationApp>, label: &str) {
        harness.get_by_label(label).click();
        harness.run_steps(3);
    }

    fn dialog_open(harness: &Harness<'static, StationApp>) -> bool {
        harness.query_by_label("Unsaved recording").is_some()
    }

    #[test]
    fn asks_before_dropping_an_unsaved_recording() {
        let mut harness = harness();
        harness.run_steps(2);

        click(&mut harness, "⏺ Record");
        assert!(harness.state().is_recording());
        receive_frames(&mut harness);
        click(&mut harness, "⏹ Stop");
        assert!(!harness.state().is_recording());
        assert!(harness.state().has_unsaved_session());
        assert!(harness.state().view == View::Review);

        // New recording: asks first, and Cancel keeps everything as it was
        click(&mut harness, "⏺ Record");
        assert!(dialog_open(&harness));
        assert!(!harness.state().is_recording());
        click(&mut harness, "Cancel");
        assert!(!dialog_open(&harness));
        assert!(harness.state().has_unsaved_session());
        assert!(!harness.state().is_recording());

        // Discard drops the session and starts the new recording
        click(&mut harness, "⏺ Record");
        assert!(dialog_open(&harness));
        click(&mut harness, "Discard");
        assert!(!dialog_open(&harness));
        assert!(harness.state().review.is_none());
        assert!(harness.state().is_recording());

        // Stopping without any video keeps nothing
        click(&mut harness, "⏹ Stop");
        assert!(harness.state().review.is_none());
        assert!(harness.state().message.as_ref().is_some_and(|(_, error)| *error));
    }

    #[test]
    fn does_not_ask_once_saved() {
        let mut harness = harness();
        harness.run_steps(2);
        click(&mut harness, "⏺ Record");
        receive_frames(&mut harness);
        click(&mut harness, "⏹ Stop");

        harness.state_mut().review.as_mut().unwrap().session.saved = true;
        click(&mut harness, "⏺ Record");
        assert!(!dialog_open(&harness));
        assert!(harness.state().is_recording());
    }

    #[test]
    fn quitting_with_an_unsaved_recording_asks_first() {
        let mut harness = harness();
        harness.run_steps(2);
        click(&mut harness, "⏺ Record");
        receive_frames(&mut harness);

        // Closing while recording stops the recording, then asks
        harness
            .input_mut()
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .events
            .push(egui::ViewportEvent::Close);
        harness.run_steps(3);
        assert!(!harness.state().is_recording());
        assert!(matches!(harness.state().pending, Some(Action::Quit)));
        assert!(dialog_open(&harness));
        assert!(!harness.state().may_close);

        click(&mut harness, "Discard");
        assert!(harness.state().may_close);
    }
}
