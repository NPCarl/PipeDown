#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if (( EUID == 0 )); then echo 'Run as your desktop user, without sudo.'; exit 1; fi
sudo apt install build-essential pkg-config libpipewire-0.3-dev
bash package.sh
sudo apt install ./pipedown-linux-amd64.deb
if [[ ${1:-} == --ai ]]; then
    sudo apt install build-essential git wget ca-certificates autoconf automake libtool pkg-config cargo rustc dotnet-sdk-10.0
    pipedown-build-ai
fi
