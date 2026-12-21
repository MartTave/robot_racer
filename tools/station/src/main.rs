//! Racer Station: live video and telemetry of the robot, with recording and
//! review of sessions.
//!
//! Usage: racer_station [--port 5000] [--open session.ts]
//! Listens for the robot's MPEG-TS stream (H.264 + telemetry KLV) on UDP.

// No console window in release builds
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod net;
mod plots;
mod session;
mod telemetry;
mod ts;
mod video;

const DEFAULT_PORT: u16 = 5000;

struct Args {
    port: u16,
    /// Session to open at start
    open: Option<std::path::PathBuf>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut parsed = Args { port: DEFAULT_PORT, open: None };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--port" | "-p" => {
                let value = args.next().ok_or("--port needs a value")?;
                parsed.port = value.parse().map_err(|_| format!("invalid port: {value}"))?;
            }
            "--open" => parsed.open = Some(args.next().ok_or("--open needs a file")?.into()),
            "--help" | "-h" => {
                return Err(format!(
                    "usage: racer_station [--port PORT] [--open SESSION.ts]   (default port: {DEFAULT_PORT})"
                ));
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(parsed)
}

fn main() -> eframe::Result {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            std::process::exit(2);
        }
    };

    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Racer Station")
            // Video and plots need the space; restores to a size that fits
            // any screen
            .with_maximized(true)
            .with_inner_size([1280.0, 760.0])
            .with_min_inner_size([900.0, 560.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Racer Station",
        options,
        Box::new(move |cc| {
            // The plot colors are validated against the dark surface
            cc.egui_ctx.set_theme(eframe::egui::Theme::Dark);
            Ok(Box::new(app::StationApp::new(&cc.egui_ctx, args.port, args.open)))
        }),
    )
}
