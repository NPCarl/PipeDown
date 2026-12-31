# PipeDown VoiceRig · Local CPU Streaming STT Specification

## 1. Supported Model & Pinned Environment
Only **one** verified English online transducer model is supported in this vertical slice (no Moonshine or Nemotron claims, no silent engine switching, no network at runtime, no automatic downloads):

- **Model ID**: `csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26`
- **Architecture**: Online streaming Zipformer transducer (`sherpa_onnx.OnlineRecognizer.from_transducer`, 16 kHz, 80-dim fbank, greedy search, built-in endpoint detection, real partials + token timestamps).
- **License**: Apache-2.0 (`k2-fsa/sherpa-onnx` release model).
- **Model Source**: `https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2`
- **Required Local Files**:
  - `tokens.txt`
  - `encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx`
  - `decoder-epoch-99-avg-1-chunk-16-left-128.onnx`
  - `joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx`
- **Pinned `venv-stt` Versions** (`linux/voicerig_workers/setup_stt_cpu.sh`):
  - `sherpa-onnx==1.12.40`
  - `numpy==2.3.5`
  - `scipy==1.16.3` *(kept strictly in `venv-stt`; `stt_bridge.py` has ZERO SciPy imports)*
- **Archive SHA-256** `639e25b578e9e997131402199419c13a941f8e4e198e2da1ce57dbf5cf401282`

## 2. Explicit Setup & Manual Download Commands
```bash
chmod +x linux/voicerig_workers/setup_stt_cpu.sh
./linux/voicerig_workers/setup_stt_cpu.sh

MODEL_ROOT="$HOME/.local/share/pipedown/voicerig/models"
mkdir -p "$MODEL_ROOT"
curl -L -o "$MODEL_ROOT/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2" \
  https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2
tar -xjf "$MODEL_ROOT/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2" -C "$MODEL_ROOT"
```

## 3. Resampling, Timestamps & Privacy Guarantees
- **Input Format**: 48 kHz mono signed LE `int16`, 480-sample (10.0 ms) or 512-sample (10.67 ms) hops, including mixed hops.
- **Resampling**: `StatefulResampler48To16(num_taps=63)` runs inside `stt_worker_cpu.py` (`venv-stt`). Exact 3:1 integer decimation with carried filter state `zi` and modulo-3 phase accumulator drops **0 samples** across 480- and 512-sample hops. Group delay: `31 samples @ 48 kHz` (`0.646 ms`).
- **Timestamps**: Decoder token timestamps (seconds relative to current stream start) are mapped to 48 kHz input sample indices: `max(0, stream_origin_sample_48k + round(ts_s * 48000) - 31)`. When the decoder does not return token timestamps, `words` is `None` (never invented).
- **Socket Security**: Private per-user Unix domain stream socket `$XDG_RUNTIME_DIR/pipedown-voicerig/stt_cpu.sock` (`0o700` dir, `0o600` socket), binary framed (`magic=b'VRST'`, `version=1`, `<4sBBHII`, `json <= 64 KiB`, `pcm <= 16 KiB`).
- **Privacy**: Zero audio or transcript files written to disk by default. Mute, enrollment, profile change, reconnect, or sample discontinuity flushes outbound/inbound queues, resampler state, and recognizer stream.

## 4. Short Integration Example for ChatGPT (`Session.run()`, Disabled by Default)
```python
from voicerig.stt_bridge import SttBridge, SubmitStatus

# Keep STT disabled until explicitly enabled in user config:
stt = SttBridge() if cfg.get('RigSttEnabled', False) else None
if stt is not None:
    stt.start()

generation = 1
sample_cursor = 0

# Inside Session.run() audio loop (48 kHz mono s16le, 480 or 512 samples):
if stt is not None:
    if muted or enrolling:
        if not was_paused:
            generation += 1
            stt.reset(generation, reason='enroll' if enrolling else 'mute')
            was_paused = True
    else:
        was_paused = False
        res = stt.submit(clean_pcm_s16le, generation, sample_cursor)
        sample_cursor += len(clean_pcm_s16le) // 2
        if res.status == SubmitStatus.DROPPED_OVERFLOW:
            pass  # Surface drop counter in telemetry; never block audio thread
        for event in stt.poll():
            # event.event_type in ('partial', 'final', 'reset')
            on_stt_event(event)
```
