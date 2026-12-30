# PipeDown Studio · Linux preview 0.3.2

GTK 4 and Libadwaita desktop client for [PipeDown](https://github.com/houseofbugs/PipeDown).
Unofficial Linux port of Timothy Hoogland’s MIT-licensed DSP. Target: Ubuntu x86-64.
The [release tests](https://github.com/NPCarl/PipeDown/actions/runs/52723429141) use virtual devices on Ubuntu 24.04 and 26.04.

## Install the full build

**[Download PipeDown Studio 0.3.2 for Ubuntu x86-64](https://github.com/NPCarl/PipeDown/releases/download/linux-v0.3.2/PipeDown-Studio-0.3.2-amd64.deb)** · [SHA256SUMS](https://github.com/NPCarl/PipeDown/releases/download/linux-v0.3.2/SHA256SUMS) · [Release notes](https://github.com/NPCarl/PipeDown/releases/tag/linux-v0.3.2)

Quit any running copy of PipeDown. Save the Debian package and checksum file in the same folder, then open a terminal there.

```bash
sha256sum -c SHA256SUMS && sudo apt install ./PipeDown-Studio-0.3.2-amd64.deb
pipedown
```

The unsigned package includes the AI models and CPU runtime. The checksum verifies download integrity. The bundled engine takes precedence over an older per-user build.

## First run

Choose the physical input under Dashboard. In **Settings** choose the native PipeWire
path on a PipeWire system or PulseAudio compatibility on either server. Both require
pactl and its PulseAudio server or PipeWire-Pulse for discovery, playback tests and rules.
Native audio uses a C bridge with PipeWire stream callbacks and a bounded PCM buffer.
The compatibility path uses parec and module-pipe-source. Device loss stops the
session. Check the selected device and press Start again when it returns.

Choose AI or Lightweight, then press **Start**. Select **PipeDown_Microphone** in
the calling app. Mute silences only that virtual output. Other apps can open the
physical microphone and might switch inputs after a device change. Use hardware
mute for privacy. The processing time shown is per block, excluding device latency.

## Test Lab

Stop live processing first. This test opens your selected physical mic independently
of virtual mute. Use headphones. Test audio stays in process memory. The app does
not save takes to disk.

- **Record 10 seconds**. Speak, pause and type. The test renders a second track
  using your current engine and manual settings. Select A or B during playback to
  switch tracks. The processed track includes DSP delay and a short tail.
- Change the profile or EQ, return to Test Lab, and choose **Reprocess take**.
  Discard clears the take. Starting live audio also clears it. App rules, the live
  transport and speaker echo cancellation are excluded from offline comparison.
- **Calibrate** steps through six five-second prompts for room noise, typing,
  clicks, speech, quiet speech and louder speech. Review the suggested reduction,
  click control and output gain before applying. Click filtering requires AI.
  Calibration disables adaptive mode so you can hear the chosen settings.

## Studio and isolation

Lightweight uses SpeexDSP suppression, an expander and a limiter. Tone controls,
manual dynamics, click suppression, shout protection, whispers, and speaker
profiles require AI. Choose Custom tone for four fixed EQ bands and the de-esser.
Manual dynamics override preset leveling, silence cleanup and isolation strength.
Adaptive mode estimates low-level noise every two seconds and adjusts intensity.

For My Voice, start AI in Any Voice mode, open Isolation, and enroll for ten
seconds off-call. Output is silenced during training and briefly afterward.
Only enroll other speakers with consent. Up to four blocked voices are supported.
Filtering can miss words or other speakers. Profiles are unencrypted local
embeddings. To delete them, stop processing and use Clear profiles.

Experimental echo cancellation needs module-echo-cancel with WebRTC support.
Set physical speakers as the default and enable the option before Start. Select
**PipeDown_Speakers** as playback in the calling app. Only audio routed there
provides the reference. Disable extra call-app processing when comparing results.
If your audio server rejects the module, turn the option off or use headphones.

## Desktop

Ctrl+Enter starts and stops, Ctrl+M toggles mute, Ctrl+K toggles compact view and
Ctrl+Q quits. To bind global desktop shortcuts use `pipedown --toggle-mute`,
`pipedown --stop` or `pipedown --quit`. Settings offers optional login launch and
background operation. Login opens the app without starting the mic. With background
operation enabled, closing a live window keeps the process running. Reopen it from
Applications. The background process exits when explicitly quit.

Applications lists reported recording clients of the virtual microphone.
Create a rule using the exact listed process name. The first match wins for
all listeners. Native-only clients may be invisible to PulseAudio, and browser
tabs can share a process. Rules do not start a mic or change unrelated streams.

## Build and test

```bash
git clone --branch linux-port --depth 1 https://github.com/NPCarl/PipeDown.git
cd PipeDown/linux
bash install.sh --ai
```

Omit --ai for the lightweight build. Run as a normal user. The installer requests
sudo for apt. Compilation requires several GB and access to GitHub, Xiph, NuGet
and Cargo. The optional worker uses .NET 10, ONNX Runtime, RNNoise, DeepFilterNet3,
VoxLock and WeSpeaker. See [build-ai](app/build-ai) and the upstream
[notices](../THIRD_PARTY_NOTICES.txt).

Run in an idle session with PipeDown closed. The live test temporarily creates
a null sink and a virtual source. It uses generated audio.

```bash
/usr/bin/python3 -m unittest discover -s tests -v
/usr/bin/python3 tests/gui.py
timeout 40 /usr/bin/python3 tests/live.py
timeout 20 /usr/bin/python3 tests/audition.py
```

For PipeWire, build the helper with `bash build-native.sh` and run
`PIPEDOWN_TEST_NATIVE=1 timeout 40 /usr/bin/python3 tests/live.py`.
For the full package, `/usr/lib/pipedown/ai/Engine --check` tests the native models.

## Troubleshooting and removal

Run `pactl info` and `pactl list short sources` from the desktop user session.
Check hardware gain if the input meter clips. Try extra buffering before restarting
a session with dropouts. If an abnormal exit leaves a compatibility module, check
`pactl list short modules`. Unload only the matching PipeDown module by its numeric
ID using `pactl unload-module ID`.

Disable login launch, quit, then run `sudo apt remove pipedown`. Settings, embeddings
and source-built engines remain under `~/.local/share/pipedown` and build caches
under `~/.cache/pipedown`, subject to XDG overrides.
