<div align="center">
  <img src="Assets/linux-overview.svg" width="1040" alt="PipeDown for Linux — local AI microphone filtering at 48 kHz" />
  <p><a href="#install-on-ubuntu"><strong>Install on Ubuntu</strong></a> &nbsp; · &nbsp; <a href="https://github.com/NPCarl/PipeDown/tree/linux-port/linux">Linux source</a> &nbsp; · &nbsp; <a href="https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md">User guide</a> &nbsp; · &nbsp; <a href="https://github.com/NPCarl/PipeDown/actions/workflows/linux.yml?query=branch%3Alinux-port">Builds</a></p>
</div>

**PipeDown for Linux** turns your microphone into a filtered input for Discord, OBS, browsers, and recording apps. Reduce fan noise and keyboard clicks, or enroll your voice to help separate it from other speakers in the room. Audio processing runs locally on your CPU.

This is an unofficial Linux preview of [Timothy Hoogland’s PipeDown](https://github.com/houseofbugs/PipeDown). Linux development lives on [`linux-port`](https://github.com/NPCarl/PipeDown/tree/linux-port). For Windows, use the [original releases](https://github.com/houseofbugs/PipeDown/releases/latest).

## Install on Ubuntu

The preview targets Ubuntu 26.04 x86-64 with PipeWire’s PulseAudio compatibility service or PulseAudio. The audio server must support `module-pipe-source`.

```bash
git clone --depth 1 --branch linux-port https://github.com/NPCarl/PipeDown.git
cd PipeDown/linux
bash install.sh --ai
```

Run as your desktop user. The installer requests `sudo` for apt, builds a Debian package, then downloads the models and compiles the AI engine. Allow several GB of free space. For a quicker first run, replace the last command with `bash install.sh`.

| Choose | Best for | What runs |
| --- | --- | --- |
| **Lightweight** | Everyday background noise | SpeexDSP, soft expander, peak limiter |
| **AI · Any Voice** | Shared computers and calls without enrollment | DeepFilterNet3, click reduction, voice tone and EQ controls |
| **AI · My Voice** | Nearby conversations and overlapping speech | VoxLock and WeSpeaker CAM++ with a 10-second voice sample |

## Make your first call

1. Open **PipeDown** from Applications or run `pipedown`. Select your physical microphone.
2. For AI, start with **Any Voice** and **Selective Hearing**. Press **Start** and check both meters as you speak.
3. Select **PipeDown_Microphone** in your call or recording app. Leave PipeDown running during the call.

To try **My Voice**, open **Voices → Enroll me** before joining a call. Read aloud for ten seconds, then select **My Voice**. You can also enroll up to four other speakers with their permission.

> [!IMPORTANT]
> Mute affects only the virtual microphone. Other apps can still use your physical input, and a call app may switch inputs if PipeDown stops. Use hardware mute when privacy matters.

## Test status

The [Ubuntu 24.04 CI run](https://github.com/NPCarl/PipeDown/actions/runs/52701020891) passed all 10 unit tests, the GTK window check, Debian packaging, and 400 synthetic AI audio blocks. The PulseAudio test verified routing, mute, and virtual microphone removal using a generated tone.

Real-world voice separation, latency, and hardware compatibility on Ubuntu 26.04 with PipeWire still need testing. [Run the checks locally](https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md#verification-status) or [troubleshoot your audio setup](https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md#troubleshooting).

## Project

The Linux port pairs a GTK 3 desktop app with the original [C# audio processor](https://github.com/NPCarl/PipeDown/tree/linux-port/Dsp). See the [implementation and profile storage notes](https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md#implementation-and-storage) for model versions, local data paths, and removal instructions.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.txt) · [Upstream project](https://github.com/houseofbugs/PipeDown)
