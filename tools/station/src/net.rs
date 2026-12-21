//! Receives the robot's MPEG-TS stream over UDP: feeds the live video, the
//! live telemetry and, while recording, the session.

use std::collections::VecDeque;
use std::net::{SocketAddr, UdpSocket};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, ColorImage};
use socket2::{Domain, Protocol, Socket, Type};

use crate::session::{Session, TelemetryPoint};
use crate::ts::{Demuxer, Unit};
use crate::video::{self, LiveUnit, Slot};

/// Seconds of live telemetry kept for the live plots.
pub const LIVE_HISTORY: f64 = 60.0;

/// State shared between the network thread and the UI.
#[derive(Default)]
pub struct Live {
    /// The session being recorded, None when not recording
    pub recording: Option<Session>,
    /// The last LIVE_HISTORY seconds of telemetry, sorted by PTS
    pub telemetry: VecDeque<TelemetryPoint>,
    /// Total bytes received, for the data rate
    pub bytes: u64,
    pub last_data: Option<Instant>,
    /// Telemetry packets lost since the robot started
    pub lost: u64,
    last_seq: Option<u64>,
    /// Set if the network thread stopped
    pub error: Option<String>,
}

impl Live {
    fn add_telemetry(&mut self, point: TelemetryPoint) {
        let seq = point.telemetry.seq;
        match self.last_seq {
            // The robot restarted: its counters and clock start again
            Some(last) if seq <= last => {
                self.telemetry.clear();
                self.lost = 0;
            }
            Some(last) => self.lost += seq - last - 1,
            None => {}
        }
        self.last_seq = Some(seq);

        let newest = point.pts;
        self.telemetry.push_back(point);
        while self.telemetry.front().is_some_and(|p| p.pts < newest - LIVE_HISTORY) {
            self.telemetry.pop_front();
        }
    }
}

/// Starts receiving on `port`. Live images go to `live_image`.
pub fn spawn_receiver(port: u16, live: Arc<Mutex<Live>>, live_image: Slot<ColorImage>, ctx: egui::Context) {
    let decoder = video::spawn_live_decoder(ctx.clone(), live_image);
    thread::Builder::new()
        .name("receiver".into())
        .spawn(move || {
            if let Err(error) = receive(port, &live, &decoder, &ctx) {
                live.lock().unwrap().error = Some(format!("UDP port {port}: {error}"));
                ctx.request_repaint();
            }
        })
        .expect("cannot start the receiver thread");
}

fn open_socket(port: u16) -> std::io::Result<UdpSocket> {
    let socket = Socket::new(Domain::IPV4, Type::DGRAM, Some(Protocol::UDP))?;
    // The video comes in bursts at each frame: avoid drops while the UI is busy
    socket.set_recv_buffer_size(8 << 20)?;
    socket.bind(&SocketAddr::from(([0, 0, 0, 0], port)).into())?;
    let socket: UdpSocket = socket.into();
    socket.set_read_timeout(Some(Duration::from_millis(200)))?;
    Ok(socket)
}

fn receive(
    port: u16,
    live: &Mutex<Live>,
    decoder: &std::sync::mpsc::Sender<LiveUnit>,
    ctx: &egui::Context,
) -> std::io::Result<()> {
    let socket = open_socket(port)?;
    let mut buffer = vec![0u8; 65536];
    let mut demuxer = Demuxer::default();
    let mut units = Vec::new();

    loop {
        let size = match socket.recv(&mut buffer) {
            Ok(size) => size,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
            // Windows reports an ICMP "port unreachable" from an earlier send as an error here
            Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => continue,
            Err(e) => return Err(e),
        };
        let data = &buffer[..size];
        demuxer.feed(data, &mut units);

        let mut new_telemetry = false;
        {
            let mut live = live.lock().unwrap();
            live.bytes += size as u64;
            live.last_data = Some(Instant::now());
            if let Some(session) = live.recording.as_mut() {
                session.push(data);
            }
            for unit in units.iter_mut() {
                if let Unit::Telemetry { pts, telemetry } = unit {
                    live.add_telemetry(TelemetryPoint { pts: *pts, telemetry: telemetry.clone() });
                    new_telemetry = true;
                }
            }
        }

        for unit in units.drain(..) {
            if let Unit::Video { data, keyframe, .. } = unit {
                let _ = decoder.send(LiveUnit { data, keyframe });
            }
        }
        if new_telemetry {
            ctx.request_repaint();
        }
    }
}
