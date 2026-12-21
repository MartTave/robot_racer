set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Mutagen is installed in ~/bin, which is not on PATH in every terminal
export PATH := home_directory() / "bin" + (if os() == "windows" { ";" } else { ":" }) + env("PATH")

# Jetson address (hostname or IP). Override it before the recipe name: `just ip=192.168.1.42 sync`
ip      := "jetson.local"
jetson  := "jetson@" + ip
folder  := "~/robot_ctrl"
remote  := jetson + ":" + folder
session := "robot-racer"

# List available recipes
default:
    @just --list

# Start syncing this folder with the Jetson (resumes the session if it exists, recreates it if the address changed). Use another address with `just ip=<address> sync`
[windows]
sync:
    @$current = mutagen sync list --template '{{{{range .}}{{{{.Beta.User}}@{{{{.Beta.Host}}{{{{end}}' {{session}} 2>$null; \
    if ($current -eq '{{jetson}}') { mutagen sync resume {{session}}; exit $LASTEXITCODE }; \
    if ($current) { mutagen sync terminate {{session}}; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE } }; \
    mutagen sync create --name={{session}} --ignore-vcs --ignore=.venv --ignore=target --ignore=__pycache__ "{{justfile_directory()}}" "{{remote}}"; \
    exit $LASTEXITCODE

# Show sync status and conflicts
sync-status:
    mutagen sync list --long {{session}}

# Stop syncing and remove the session (files are kept on both sides)
sync-stop:
    mutagen sync terminate {{session}}

# Start the program on the Jetson and stream the video to host (Ctrl+C to stop). Extra args go to main.py, e.g. --detector target --motors-off. Use another address with `just ip=<address> run ...`
run host *args:
    ssh -t {{jetson}} 'cd {{folder}} && PATH=$HOME/.local/bin:$PATH uv run src/main.py --host {{host}} {{args}}'

# Show the video stream on this PC (needs GStreamer; start before or after `just run`). Also forwards the stream to telemetry_port for `just telemetry`
[windows]
view port="5000" telemetry_port="5001":
    @$env:PATH += ';C:\gstreamer\1.0\msvc_x86_64\bin;C:\Program Files\gstreamer\1.0\msvc_x86_64\bin'; gst-launch-1.0 udpsrc port={{port}} 'caps=video/mpegts,systemstream=true,packetsize=188' ! tee name=t t. ! queue ! tsdemux ! h264parse ! avdec_h264 ! videoconvert ! autovideosink sync=false t. ! queue ! udpsink host=127.0.0.1 port={{telemetry_port}} sync=false

# Video and telemetry in one window, with recording and review (replaces `just view`, same port). Extra args go to the station, e.g. --open session.ts
station port="5000" *args:
    cargo run --release --manifest-path tools/station/Cargo.toml -- --port {{port}} {{args}}
