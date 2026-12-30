<div align="center">
  <img src="Assets/linux-overview.svg" width="1040" alt="PipeDown for Linux — local AI microphone filtering at 48 kHz" />
  <p><a href="#install-on-ubuntu"><strong>Install on Ubuntu</strong></a> &nbsp; · &nbsp; <a href="https://github.com/NPCarl/PipeDown/tree/linux-port/linux">Linux source</a> &nbsp; · &nbsp; <a href="https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md">User guide</a> &nbsp; · &nbsp; <a href="https://github.com/NPCarl/PipeDown/actions/workflows/linux.yml?query=branch%3Alinux-port">Builds</a></p>
</div>

**PipeDown Studio** turns your microphone into a filtered input for Discord, OBS, browsers, and recording apps. Reduce fan noise and keyboard clicks, or enroll your voice to help separate it from other speakers in the room. Audio processing runs locally on your CPU.

This is an unofficial Linux preview of [Timothy Hoogland’s PipeDown](https://github.com/houseofbugs/PipeDown). Linux development lives on [`linux-port`](https://github.com/NPCarl/PipeDown/tree/linux-port). For Windows, use the [original releases](https://github.com/houseofbugs/PipeDown/releases/latest).

## Install on Ubuntu

For Ubuntu x86-64, download **PipeDown-Ubuntu-amd64** from the [Studio build](https://github.com/NPCarl/PipeDown/actions/runs/52718839557) while signed into GitHub. Extract the archive and run these commands in the extracted folder. The unsigned package includes the AI models and CPU runtime.

```bash
sha256sum -c SHA256SUMS
sudo apt install ./pipedown-linux-amd64.deb
pipedown
```

Studio uses native PipeWire or PulseAudio. Keep PipeWire-Pulse enabled on PipeWire desktops for device discovery, app rules and test playback.

<details>
<summary>Build from source instead</summary>


```bash
git clone --depth 1 --branch linux-port https://github.com/NPCarl/PipeDown.git
cd PipeDown/linux
bash install.sh --ai
```

Run as your desktop user. The installer requests `sudo` for apt, builds a Debian package, then downloads the models and compiles the AI engine. Allow several GB of free space. For a quicker first run, replace the last command with `bash install.sh`.

</details>

## Choose your engine

| Choose | Best for | What runs |
| --- | --- | --- |
| **Lightweight** | Everyday background noise | SpeexDSP, soft expander, peak limiter |
| **AI · Any Voice** | Shared computers and calls without enrollment | DeepFilterNet3, click reduction, voice tone and EQ controls |
| **AI · My Voice** | Nearby conversations and overlapping speech | VoxLock and WeSpeaker CAM++ with a 10-second voice sample |

## Listen before your first call

![Test Lab with synthetic input and processed output displayed in two lanes](Assets/studio-test-lab.png)

1. Select your mic on the **Dashboard**. With live processing stopped, open **Test Lab** and record ten seconds of speech, pauses and typing.
2. Switch between **A · Original** and **B · Processed** while the take plays. Change the profile or EQ and choose **Reprocess take** to compare the same performance. Audio stays in memory.
3. Try **Calibrate** for a guided 30-second room check. Review the suggested gain and filtering before applying them.

## Make your first call

1. Open **PipeDown** from Applications or run `pipedown`. Select your physical microphone.
2. For AI, start with **Any Voice** and **Selective Hearing**. Press **Start** and check both meters as you speak.
3. Select **PipeDown_Microphone** in your call or recording app. Leave PipeDown running during the call.

To try **My Voice**, open **Isolation → Enroll me** before joining a call. Read aloud for ten seconds, then select **My Voice**. You can also enroll up to four other speakers with their permission.

> [!IMPORTANT]
> Mute affects only the virtual microphone. Other apps can still use your physical input, and a call app may switch inputs if PipeDown stops. Use hardware mute when privacy matters.

## Studio controls

- **Voice Studio** offers nine profiles via the Dashboard, custom four-band EQ, de-essing, leveling and manual isolation strength.
- **Applications** matches profiles to recording clients visible to the audio server. The first matching rule controls the shared microphone.
- **Settings** offers startup, background operation, extra buffering and experimental echo cancellation. Route your call output to **PipeDown_Speakers** when using echo cancellation.

## Verification

The [Ubuntu 24.04 workflow](https://github.com/NPCarl/PipeDown/actions/runs/52718839557) checks GTK 4 and Libadwaita, both audio paths with synthetic devices, mute, teardown, A/B playback, and AI processing. Physical microphone quality, speaker echo removal, and latency on your hardware need a listening test.

[Build and test](https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md#build-and-test) · [Troubleshooting](https://github.com/NPCarl/PipeDown/blob/linux-port/linux/README.md#troubleshooting-and-removal) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.txt) · [Upstream project](https://github.com/houseofbugs/PipeDown)
