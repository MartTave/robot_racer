set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Mutagen is installed in ~/bin, which is not on PATH in every terminal
export PATH := home_directory() / "bin" + (if os() == "windows" { ";" } else { ":" }) + env("PATH")

remote  := "jetson@jetson.local:~/robot_ctrl"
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
