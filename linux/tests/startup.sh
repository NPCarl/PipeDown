#!/bin/bash
# Launch the actual installed entry point against the live CI audio server.
set -euo pipefail
export XDG_DATA_HOME="$(mktemp -d)"
export GSK_RENDERER=cairo
log="$XDG_DATA_HOME/startup.log"
pactl info >/dev/null
/usr/bin/pipedown >"$log" 2>&1 &
pid=$!
trap 'cat "$log"; kill "$pid" 2>/dev/null || true' EXIT
for _ in {1..80}; do
    kill -0 "$pid"
    if xdotool search --onlyvisible --name 'PipeDown Studio' >/dev/null 2>&1 &&
       pgrep -P "$pid" -af 'pactl subscribe' >/dev/null; then
        break
    fi
    sleep .15
done
xdotool search --onlyvisible --name 'PipeDown Studio' >/dev/null
pgrep -P "$pid" -af 'pactl subscribe'
sid=$(pactl load-module module-null-sink sink_name=studio_startup_test)
sleep .5
pactl unload-module "$sid"
sleep .5
kill -TERM "$pid"
wait "$pid"
trap - EXIT
cat "$log"
if grep -Eq 'Traceback|NameError|PyGIDeprecationWarning.*unix_signal_add' "$log"; then
    exit 1
fi
echo 'Installed launcher, visible window, real device subscription and clean shutdown passed'
