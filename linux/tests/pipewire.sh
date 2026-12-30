#!/bin/bash
set -eu
cd "$(dirname "$0")"
pipewire & pw=$!
wireplumber & wp=$!
pipewire-pulse & pp=$!
trap 'kill "$pw" "$pp" "$wp" || true' EXIT
sleep 3
pactl info
PIPEDOWN_TEST_NATIVE=1 timeout 40 /usr/bin/python3 live.py
STUDIO_CI=1 PIPEDOWN_TEST_NATIVE=1 STUDIO_PATH="$PWD/../app" timeout 80 xvfb-run -a /usr/bin/python3 session_gui.py
