# PipeDown VoiceRig · RVC v2 CUDA FP16 Specification

## 1. Target Hardware & Hard Runtime Rules
- **Target GPU**: NVIDIA GeForce GTX 1660 SUPER (6 GB GDDR6, Turing `sm_75`), pinned to `CUDA_VISIBLE_DEVICES=0`.
- **Precision**: **FP16** on `onnxruntime-gpu` `CUDAExecutionProvider`. **BF16 is explicitly rejected** (`sm_75` has no native BF16).
- **No CPU / Resampling Substitution**: `CUDAExecutionProvider` is the sole ONNX Runtime provider. If CUDA, a `>= sm_75` GPU with `>= 4096 MiB` VRAM, or any required weight file is missing, the worker reports an explicit failure state (`UNSUPPORTED_GPU` or `MODEL_MISSING`) and never substitutes CPU inference or pitch-shifting.
- **No Automatic Downloads**: All weights must be placed locally by the user.
- **Experimental Guard**: `seed_vc` is explicitly rejected with `EXPERIMENTAL_BACKEND` until separately validated.

## 2. Supported RVC v2 Model Format & Tensor Shapes
Supported version: **RVC v2 (`f0=1`, 768-dim ContentVec features)** exported to **ONNX opset 17/18** at **48 kHz** (preferred, zero output resampling) or **40 kHz** (phase-preserving 6:5 rational FIR resampled to 48 kHz).

| Stage | Required Local File | Inputs (Name, Dtype, Shape) | Outputs (Dtype, Shape) |
| :--- | :--- | :--- | :--- |
| **Feature Encoder** | `contentvec_768_l12.onnx` (HuBERT/ContentVec L12 768-dim) | `source` (first input): `fp16`/`fp32`, `[1, T_16k]` (16 kHz mono) | `fp16`/`fp32`, `[1, T_50hz, 768]` (320-sample hop, upsampled 2× to 100 Hz) |
| **Pitch Extractor** | `rmvpe.onnx` (RMVPE 5-stage U-Net) | `input` (first input): `fp16`/`fp32`, `[1, 128, T_mel_pad]` (16 kHz log-mel, `n_fft=1024`, `hop=160`, `30..8000 Hz`, `T_mel` padded to multiple of 32) | `fp16`/`fp32`, `[1, T_mel_pad, 360]` (20-cent salience decoded to continuous F0 Hz @ 100 Hz) |
| **Synthesizer** | `rvc_v2_net_g.onnx` (`SynthesizerTrnMs768NSFsid`) | `phone`: `fp16`/`fp32` `[1, T_100hz, 768]`<br>`phone_lengths`: `int64` `[1]`<br>`pitch`: `int64` `[1, T_100hz]` (`0` unvoiced, `1..255` mel F0)<br>`pitchf`: `fp32` `[1, T_100hz]` (Hz)<br>`ds`: `int64` `[1]` (speaker ID)<br>`rnd`: `fp16`/`fp32` `[1, 192, T_100hz]` | `fp32`/`fp16`, `[1, 1, T_out]` where `T_out = T_100hz * (model_sr // 100)` (`480` @ 48 kHz, `400` @ 40 kHz) |
| **Optional Index** | `*.index` (FAISS IVF 768-dim) | 768-dim ContentVec query vectors | Blended into `phone` by `index_rate` (`0.0..1.0`) |

## 3. Streaming Latency Budget & Phase Preservation
- **Input Hops**: 48 kHz mono `s16le`, `480` samples (10.00 ms) or `512` samples (10.67 ms).
- **Phase-Preserving Resampling (`voicerig/resampler.py`)**: Stateful 63-tap Kaiser FIR 3:1 decimator (`48 kHz -> 16 kHz`) with carried filter state `zi` and modulo-3 decimation phase accumulator. Zero samples are dropped across 512-sample hops (`512 = 170*3 + 2`). Group delay: `31 / 48000 = 0.65 ms`.
- **Context, Lookahead, Overlap & Warm-Up**:
  - `left_context_ms = 320 ms` (past audio only — **0 ms added latency**, gives ContentVec/RMVPE receptive field).
  - `block_ms = 80 ms` (accumulated inference stride = `1280` samples @ 16 kHz / `3840` samples @ 48 kHz).
  - `right_lookahead_ms = 20 ms` (future context for RMVPE + HiFiGAN boundary stability).
  - `crossfade_ms = 10 ms` (480-sample 48 kHz SOLA overlap-add crossfade, `±4 ms` correlation search).
  - **Warm-up**: 2 dummy CUDA forward passes execute during `LOAD_MODEL` (`WARMING_UP -> READY`) before live audio is accepted.
  - **Nominal End-to-End VC Latency**: `block_ms (80) + right_lookahead_ms (20) + crossfade_ms (10) + resampler_delay (0.65) + gpu_infer_ms` (expected ~120–135 ms total on GTX 1660 SUPER in FP16, pending on-device benchmark).

## 4. Protocol v2 & Fail-Closed Async Bridge
- **Wire Frame (`voicerig/vc_protocol.py`)**: 16-byte little-endian header `<4sBBHII` (`magic=b'VRVC'`, `version=2`, `msg_type`, `flags`, `json_len <= 64 KiB`, `pcm_len <= 256 KiB`) + UTF-8 JSON + raw PCM.
- **Messages**: `HELLO`/`CAPABILITIES`, `LOAD_MODEL`/`READY`, `AUDIO_IN`/`AUDIO_OUT` (carrying `generation_id`, `seq_id`, `sample_count`), `RESET`/`RESET_ACK`, `STATUS`/`STATUS_REPLY`, `ERROR`.
- **Non-Blocking Bridge (`voicerig/vc_bridge.py`)**: `Session.run()` calls O(1) `process_block()`. Outbound/inbound queues are strictly bounded. On mute, enrollment, profile change, or reset, `generation_id` increments, queues flush, and `RESET` clears worker ring/resampler/SOLA state. Obsolete generations and delayed replies are dropped.
- **Fail-Closed Privacy Invariant**: When `replace_voice=True`, the bridge **never** transmits unconverted dry speech if the worker is disconnected, loading, failed, unsupported, stalled, or underrunning — it outputs exact silence (`bytes(frame_bytes)`) and exposes the worker's error state.

## 5. Opt-In Local Benchmark
```bash
python3 linux/voicerig_workers/bench_rvc_cuda.py \
  --rvc-onnx /path/to/rvc_v2_net_g.onnx \
  --contentvec-onnx /path/to/contentvec_768_l12.onnx \
  --rmvpe-onnx /path/to/rmvpe.onnx \
  --frame-size 512 --duration-s 10
```
