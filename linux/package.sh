#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
mkdir -p "$dir"/{DEBIAN,usr/bin,usr/lib/pipedown,usr/share/{applications,doc/pipedown}}
cp -r ../Dsp app/{*.cs,*.csproj,*.py,*.css,*.svg,build-ai} "$dir/usr/lib/pipedown/"
mkdir -p "$dir/usr/lib/pipedown/voicerig"
cp app/voicerig/{__init__,rack,profiles,designer,take,live,speech,conversion,vc_bridge,vc_protocol,resampler,stt_bridge}.py "$dir/usr/lib/pipedown/voicerig/"
rm -f "$dir/usr/lib/pipedown/voicerig_ui.py"
mkdir -p "$dir/usr/lib/pipedown/voicerig_workers"
cp voicerig_workers/stt_worker_cpu.py "$dir/usr/lib/pipedown/voicerig_workers/"
bash build-native.sh
install -m755 app/pipedown-pw "$dir/usr/lib/pipedown/"
if [[ -n ${PIPEDOWN_AI:-} ]]; then
    "$PIPEDOWN_AI/Engine" --check
    cp -rL "$PIPEDOWN_AI" "$dir/usr/lib/pipedown/ai"
    chmod -R a+rX "$dir/usr/lib/pipedown/ai"
fi
chmod 755 "$dir"/usr/lib/pipedown/{ui.py,build-ai}
ln -s ../lib/pipedown/ui.py "$dir/usr/bin/pipedown"
ln -s ../lib/pipedown/build-ai "$dir/usr/bin/pipedown-build-ai"
install -Dm644 app/pipedown.desktop "$dir/usr/share/applications/io.github.pipedown.Linux.desktop"
install -Dm644 app/io.github.pipedown.Linux.svg "$dir/usr/share/icons/hicolor/scalable/apps/io.github.pipedown.Linux.svg"
cp ../LICENSE "$dir/usr/share/doc/pipedown/copyright"
cp README.md ../THIRD_PARTY_NOTICES.txt "$dir/usr/share/doc/pipedown/"
cat > "$dir/DEBIAN/control" <<'CONTROL'
Package: pipedown
Version: 1.3.0~linux0.3.5+voicerig1
Section: sound
Priority: optional
Architecture: amd64
Maintainer: PipeDown Linux community port <pipedown@localhost.invalid>
Depends: python3 (>= 3.10), python3-numpy, ffmpeg, python3-gi, python3-gi-cairo, gir1.2-adw-1 (>= 1.2), gir1.2-gtk-4.0, pulseaudio-utils (>= 15), libspeexdsp1, libpipewire-0.3-0, libicu74 | libicu76 | libicu78 | libicu-dev
Recommends: pipewire-pulse | pulseaudio
Description: Local microphone filtering for PipeWire and PulseAudio
 GTK front end with a SpeexDSP processor and optional locally built
 PipeDown AI audio engine. Unofficial Linux preview.
CONTROL
dpkg-deb --root-owner-group --build "$dir" pipedown-linux-amd64.deb
