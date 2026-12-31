# PipeDown VoiceRig · CPU preview

Development branch based on Linux Studio 0.3.5. No release or model installation.
The import commit preserves the supplied overlay for comparison. Use the tip of
voicerig-dev for testing. Do not unzip the original files over it.

On a Linux desktop with GTK4, libadwaita, python3-gi-cairo, NumPy, FFmpeg and SpeexDSP,
run from this checkout without replacing the installed package. Close Studio
first. To keep saved settings separate, run the following from the repo root.

```bash
dotnet publish linux/app/Engine.csproj -c Release -r linux-x64 --self-contained true
cd linux
/usr/bin/python3 -m unittest discover -s tests -v
dbus-run-session -- xvfb-run -a /usr/bin/python3 tests/gui.py
XDG_DATA_HOME="$HOME/.local/share/voicerig-preview" /usr/bin/python3 app/ui.py
```

Choose Lightweight and use Test Lab with headphones. Compare the original to the
processed take with VoiceRig master on. Drag right for drive and up for room.
Try Radio comms and React to volume. The pad controls effects, not speaker identity.
Live mode uses the same rack after isolation. Verify mute, resume and device
changes before connecting a call. The preview uses the usual Studio application
ID and virtual mic. The isolated data directory does not include existing AI models.
Publishing the .NET project alone does not provision those models or native libraries.

## Integration status

The dry leveler bypass flag defaults off. Engine telemetry includes in_db,
out_db, gate, speaking and tse. No global biometric file is written. The live
rack handles 480 and 512 samples and clears history on privacy transitions.
The packaged app imports the CPU rack, local designer and profile importer from the VoiceRig package.

Remaining overlay files are experimental source, excluded from the live path.
The original worker setup and launcher are disabled. CUDA conversion lacks a
model adapter, STT discards frames, and TTS and the local LLM are unverified.
Do not rely on censoring, translation, rewriting, cloning or stunt double.
No GPU lane or automatic worker fallback is enabled.

## Prompt to DSP

Use a local OpenAI-compatible llama-server on 127.0.0.1 port 8080 with model
alias Qwen3-8B. Set VOICERIG_LLM_PORT and VOICERIG_LLM_MODEL to match your
existing local server. No model is started automatically. Design sends only
the description and control instructions. Apply updates drive, room, radio
and volume reaction after validation. The master switch stays unchanged.
