#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir -p "$dir"/{DEBIAN,usr/bin,usr/lib/pipedown,usr/share/{applications,doc/pipedown}}
cp -r ../Dsp app/{*.cs,*.csproj,*.py,build-ai} "$dir/usr/lib/pipedown/"
chmod 755 "$dir"/usr/lib/pipedown/{ui.py,build-ai}
ln -s ../lib/pipedown/ui.py "$dir/usr/bin/pipedown"
ln -s ../lib/pipedown/build-ai "$dir/usr/bin/pipedown-build-ai"
cp app/pipedown.desktop "$dir/usr/share/applications/"
cp ../LICENSE "$dir/usr/share/doc/pipedown/copyright"
cp README.md ../THIRD_PARTY_NOTICES.txt "$dir/usr/share/doc/pipedown/"
cat > "$dir/DEBIAN/control" <<'CONTROL'
Package: pipedown
Version: 1.3.0~linux0.1
Section: sound
Priority: optional
Architecture: amd64
Maintainer: PipeDown Linux community port <pipedown@localhost.invalid>
Depends: python3 (>= 3.10), python3-gi, gir1.2-gtk-3.0, pulseaudio-utils (>= 15), libspeexdsp1
Recommends: pipewire-pulse | pulseaudio
Description: Local microphone filtering for PipeWire and PulseAudio
 GTK front end with a SpeexDSP processor and optional locally built
 PipeDown AI audio engine. Unofficial Linux preview.
CONTROL
dpkg-deb --root-owner-group --build "$dir" pipedown-linux-amd64.deb
