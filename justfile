set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Mutagen is installed in ~/bin, which is not on PATH in every terminal
export PATH := home_directory() / "bin" + (if os() == "windows" { ";" } else { ":" }) + env("PATH")

jetson  := "jetson@jetson.local"
folder  := "~/robot_ctrl"
remote  := jetson + ":" + folder
session := "robot-racer"

# List available recipes
default:
    @just --list

# Start syncing this folder with the Jetson (resumes the session if it exists)
[windows]
sync:
    @mutagen sync list {{session}} *> $null; if ($LASTEXITCODE -eq 0) { mutagen sync resume {{session}} } else { mutagen sync create --name={{session}} --ignore-vcs --ignore=.venv "{{justfile_directory()}}" "{{remote}}" }; exit $LASTEXITCODE

# Show sync status and conflicts
sync-status:
    mutagen sync list --long {{session}}

# Stop syncing and remove the session (files are kept on both sides)
sync-stop:
    mutagen sync terminate {{session}}

# Start the program on the Jetson and stream the video to host (Ctrl+C to stop). Extra args go to main.py, e.g. --detector target --motors-off
run host *args:
    ssh -t {{jetson}} 'cd {{folder}} && PATH=$HOME/.local/bin:$PATH uv run src/main.py --host {{host}} {{args}}'

# Show the video stream on this PC (needs GStreamer; start before or after `just run`)
[windows]
view port="5000":
    @$env:PATH += ';C:\gstreamer\1.0\msvc_x86_64\bin;C:\Program Files\gstreamer\1.0\msvc_x86_64\bin'; gst-launch-1.0 udpsrc port={{port}} 'caps=application/x-rtp,media=video,clock-rate=90000,encoding-name=H264,payload=96' ! rtph264depay ! h264parse ! avdec_h264 ! videoconvert ! autovideosink sync=false
