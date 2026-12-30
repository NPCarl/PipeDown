#!/bin/bash
set -eu
cd "$(dirname "$0")"
cc -O2 -Wall -Wextra -Wno-unused-parameter -Werror=implicit-function-declaration \
    app/bridge.c -o app/pipedown-pw $(pkg-config --cflags --libs libpipewire-0.3)
