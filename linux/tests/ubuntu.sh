#!/bin/bash
set -euo pipefail
cd /work/package
sha256sum -c SHA256SUMS
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y ./pipedown-linux-amd64.deb pulseaudio dbus-x11 xvfb xdotool xauth procps fonts-dejavu-core
cd /work/linux
runuser -u ubuntu -- bash -eu <<'INNER'
export XDG_RUNTIME_DIR=$(mktemp -d)
python3 --version
pulseaudio --start --exit-idle-time=-1
timeout 40 dbus-run-session -- xvfb-run -a /bin/bash tests/startup.sh
STUDIO_CI=1 STUDIO_AI=1 timeout 100 dbus-run-session -- xvfb-run -a /usr/bin/python3 tests/session_gui.py
INNER
