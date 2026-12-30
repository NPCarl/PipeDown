# PipeDown for Linux · 1.3.0 Linux preview 0.2

Unofficial port for Ubuntu 26.04 x86-64. Based on Timothy Hoogland's
[PipeDown](https://github.com/houseofbugs/PipeDown/tree/fae138d53c9da38fa0b0f68c078eaed3caa3bce0)
under MIT. This distribution has no upstream endorsement.

## Install

Clone the Linux branch and run the installer from your desktop session.

```sh
git clone --depth 1 --branch linux-port https://github.com/NPCarl/PipeDown.git
cd PipeDown/linux
bash install.sh --ai
```

This builds the deb from source, installs the desktop app and build dependencies
through apt, then builds the original AI pipeline as your ordinary user.
Allow several GB of free storage and internet access for GitHub, Xiph, NuGet,
and Cargo. Do not run the script with sudo. It requests sudo only for apt.
No Windows audio driver, GPU runtime or system-wide Python packages from pip
are necessary. The package is unsigned.

For a smaller install, run `bash install.sh` without the AI option.
This installs only the GTK app and lightweight processor. You can rerun
`bash install.sh --ai` later. If a build fails, the app remains installed.
After fixing the reported error, run `pipedown-build-ai` again. It uses a
local cache and replaces the active engine symlink only after its checks pass.

## First call

1. Open PipeDown from Applications or run `pipedown` in a terminal.
2. Choose the physical input, such as Logitech C615. Select **AI · PipeDown**
   after a successful AI install. Start with **Selective Hearing**, **Any Voice**
   and **Laptop / webcam** for a webcam microphone.
3. Press **Start**, speak and check the meters. In Discord, OBS, a browser or
   your recorder select **PipeDown_Microphone** (internal name `pipedown_mic`).
   Disable additional suppression in that app while comparing sound.
4. For **My Voice**, go to Voices → Enroll me and read aloud for ten seconds.
   Then select My Voice. To add a blocked voice, get the speaker's permission
   and have only that person talk for the entire recording. Up to four profiles
   can be blocked. Use Stop → Voices → Clear profiles to delete all profiles.
5. Leave PipeDown open during calls. Compact mode requests always-on-top,
   which some Wayland compositors ignore. Closing stops processing and removes
   the virtual microphone. The app never sets a system default device.

Mute affects only the PipeDown output. Other programs can still open the
physical microphone. Check your call application's selected input after
stopping, crashing or unplugging a device, as apps may switch to a different
source. Some sound servers may reroute capture before the disconnect check.
For privacy use hardware mute. Speaker filtering can miss or suppress words.
Enroll off-call. Output is silenced during enrollment and for about a second
afterward. Previously queued audio may still play briefly.

## Desktop controls

The header bar keeps Start and Mute available on every page. The meters
show peak levels and change color near clipping. Hover over the sample
rate for the skipped-block count. AI-only pages appear when you select
the AI engine.

| Shortcut while focused | Action |
| --- | --- |
| Ctrl+Enter | Start or stop processing |
| Ctrl+M | Mute or unmute the virtual microphone |
| Ctrl+K | Switch between full and compact views |

PipeDown listens for changes to the audio server's device list. When a
saved microphone is missing, reconnect it or choose a replacement. After
a disconnect, check the input and press Start again. Devices and settings
are remembered between launches. Compact mode requests always-on-top
where supported by the desktop.

## What is included

| Capability | Lightweight | AI |
| --- | --- | --- |
| Mono 48 kHz, input selection, meters, mute, compact panel | Yes | Yes |
| Three intensity presets and gain | SpeexDSP with expander and limiter | Original PipeDown settings |
| DeepFilterNet3 and optional RNNoise in Full Muzzle | No | Yes |
| VoxLock INT8, WeSpeaker CAM++, voice lock and blocking | No | Yes |
| Four tone presets, four custom EQ bands, de-esser, click reduction, whisper and shout controls | No | Yes |

The Windows UI, WASAPI, VB-Cable, registry, startup, updater and global
keyboard hooks are excluded. No tray, in-game overlay, hold-to-talk, automatic
device repair or A/B playback UI in this preview. For desktop shortcuts bind
`pipedown --toggle-mute` or `pipedown --stop` in your keyboard settings.
These commands address an already running window over the session bus.
No automatic switching to the lightweight processor if AI startup fails.

## Implementation and storage

The source in ../Dsp is upstream C# from commit
`fae138d53c9da38fa0b0f68c078eaed3caa3bce0`. Program.cs hosts it on .NET 10
linux-x64. The AI builder pins PipeDown models, RNNoise v0.2 and DeepFilterNet
v0.5.6 by Git commit. RNNoise autogen downloads its additional model from
Xiph. The builder updates the old Rust time dependency to 0.3.36 for compiler
compatibility. Dependencies and model downloads are external to this archive.
Review app/build-ai before installation. The AI build is CPU-only.
Upstream third-party notices cover the Windows project as well. The
lightweight engine dynamically calls system SpeexDSP (BSD license).

The GTK 3 UI runs separately from a Python audio thread. parec delivers
48 kHz mono signed little-endian PCM. AI exchanges 512 samples per frame
with the C# worker via private pipes. Lightweight mode processes 480 samples
per call. Output goes to a user-private FIFO read by module-pipe-source on
PipeWire-Pulse or PulseAudio. The writer discards queued samples on overflow
to bound delay. Skipped blocks can increase when no app listens. Continuous
increases during recording indicate a routing or performance problem.

Processing is local. Settings and sensitive voice embeddings are in
`$XDG_DATA_HOME/pipedown` (default `~/.local/share/pipedown`). The optional
warm-up audio is removed before saving profiles. Embeddings are unencrypted.
The app sets a private umask. Treat profiles and backups as sensitive.
Engine versions remain there as engine-* folders. The ai symlink selects
the current one. Build caches are under `~/.cache/pipedown` or XDG_CACHE_HOME.
Close the app before rebuilding or removing it. Remove with
`sudo apt remove pipedown`. Per-user files remain until you delete them.

## Troubleshooting

- Run `pactl info` and `pactl list short sources` in the logged-in desktop
  session. No connection means the session audio server is unavailable.
  Confirm PipeWire's PulseAudio compatibility service or PulseAudio is running.
  A server without module-pipe-source support cannot provide this output.
- If a crash leaves the virtual mic behind, close PipeDown and inspect
  `pactl list short modules`. Find the module-pipe-source row containing both
  source_name=pipedown_mic and the pipedown- FIFO path. Use
  `pactl unload-module NUMBER` with only that row's numeric ID.
- Launch from a terminal for native error details. Recheck the AI build with
  `~/.local/share/pipedown/ai/Engine --check` for the default data path.
  A blank or clipped signal warrants checking OS input volume and gain first.
- For a source rebuild run `bash package.sh` and install the resulting deb
  with apt.

## Verification status

[GitHub Actions on Ubuntu 24.04](https://github.com/NPCarl/PipeDown/actions/runs/52701020891) passed all 10 unit tests, GTK startup and compact mode, the AI build and 400 synthetic audio blocks, PulseAudio routing, mute, source removal, and Debian packaging. These checks use synthetic signals. Testing with physical microphones and PipeWire on Ubuntu 26.04 is still needed.

Run from the linux directory with the application closed:

```sh
/usr/bin/python3 -m unittest discover -s tests -v
/usr/bin/python3 tests/gui.py
timeout 35 /usr/bin/python3 tests/live.py
```

The GUI check requires a display. The live test temporarily creates a null
sink, routes a generated tone from its monitor through the lightweight
processor, checks mute, then removes its modules. Use an idle test session.
A forced process kill can prevent cleanup. AI installation runs native model
initialization, 300 DSP blocks and a separate IPC and enrollment-cancel
check. Test real speech, overlap, USB disconnect, mute, re-enrollment,
and long calls before relying on this for daily use.
