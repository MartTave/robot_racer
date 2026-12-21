# Racer Station

Shows the robot's video and telemetry in one window. You can record a session, save it, and open it again later to step through it frame by frame next to the plots.

```
just station              # listens on UDP 5000, like `just view`
just station 5001         # or on the copy that `just view` forwards
just station 5000 --open session.ts
```

It replaces `just view`. Both listen on port 5000, so run only one of them, or point the station at 5001 while `just view` runs.

## Use

- **Live view:** the video, the last 20 s of telemetry, and the latest values under the video.
- **⏺ Record / ⏹ Stop (R):** records the stream as received. Recording starts at the next keyframe, at most 1 s later. When you stop, the session opens in **Review**.
- **Review:** drag the slider, or click a plot, to show any frame. The cursor on the plots and the table under the video follow the frame. Keys: ← / → one frame, Home / End, space plays.
- **Save… (Ctrl+S) / Open… (Ctrl+O):** sessions are `.ts` files.
- **Unsaved recording:** if you record again, open another session or quit before saving, the station asks whether to save or discard the recording, or cancel.

Plots: blue dots are the raw detection, the orange line is the filter estimate, the dashed gray line is the setpoint (area) or the frame center (center x / y). A gap means nothing was detected or the target was lost. The green lines are the throttle and steering commands, dashed while they do not reach the motors (`--motors-off`, or stopped from the gamepad). Width and height are not shown: the area already gives them.

## Session files

A session is the raw MPEG-TS stream exactly as the robot sent it: H.264 video plus one telemetry KLV packet per frame, carrying the frame's PTS (see `src/telemetry/telemetry.py`). VLC or `ffplay` play the video.

## Development

No system libraries needed: the H.264 decoder (OpenH264) builds from source with MSVC.

```
cargo test                      # demuxer, sessions, and the record / save / discard flow in the real UI
STATION_TEST_TS=session.ts cargo test --release -- --ignored   # decodes a real recording
```

Modules: `ts` demuxes the stream, `session` stores a recording, `video` decodes it (live and for review), `net` receives over UDP, `plots` and `app` are the UI.

Limits: the video must have no B-frames, which is the Jetson encoder's default (Baseline profile). If the robot restarts during a recording, its timestamps restart and the review of that recording is wrong.
