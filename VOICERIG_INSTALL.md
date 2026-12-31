# PipeDown VoiceRig (`linux-port` Drop-In Pack)

Complete local Linux vocal workstation integrated directly into **PipeDown Studio** (`linux-port` branch), tuned for **NVIDIA GTX 1660 Ti (CUDA FP16 Fast Lane)** + **AMD Radeon AI PRO R9700 (Vulkan/ROCm 32 GB Async AI Lane)** + **CPU PipeDown Isolation & Streaming STT**.

## Quick Install (on your `linux-port` branch)

### Option A — Apply from this ZIP overlay
```bash
cd /path/to/PipeDown
git checkout linux-port
unzip -o PipeDown_VoiceRig_linux_port.zip -d .
```

### Option B — Apply the unified git patch
```bash
cd /path/to/PipeDown
git checkout linux-port
git apply PipeDown_VoiceRig_linux_port.patch
```

## Rebuild the .NET 10.0 Engine
The C# engine gained `BypassLevelerForVc`, enriched telemetry (`in_db`, `out_db`, `gate`, `speaking`, `tse`), and zero-copy `/dev/shm/pipedown_campp_emb_v1` 512-dim CAM++ embedding export.
```bash
dotnet publish linux/app/Engine.csproj -c Release -r linux-x64 --self-contained true
```
*(Or run your existing `linux/build.sh` / packaging script.)*

## Set Up Isolated Dual-GPU Worker Environments
```bash
chmod +x linux/voicerig_workers/setup_dual_gpu.sh linux/voicerig_workers/start_workers.sh
./linux/voicerig_workers/setup_dual_gpu.sh
```
This creates three isolated Python venvs under `~/.local/share/pipedown/voicerig-envs/`:
- `venv-cuda` — PyTorch CUDA (`CUDA_VISIBLE_DEVICES=0`, GTX 1660 Ti FP16 VC worker)
- `venv-rocm` — PyTorch ROCm (`ROCR_VISIBLE_DEVICES=0`, AMD R9700 Qwen3-TTS 1.7B worker)
- `venv-stt` — CPU `sherpa-onnx` streaming STT worker

## Launch
1. Start the background workers (optional — **PipeDown Studio** works immediately with the built-in CPU Cinematic DSP Rack, Emotion Gate, XY Morph Pad, Living Soundstage, and Smart Censor even before starting GPU workers):
   ```bash
   ./linux/voicerig_workers/start_workers.sh
   ```
   *(Point `LLM_MODEL` to your local Qwen3-8B or Qwen3-14B GGUF for Vulkan `llama-server` on the R9700.)*
2. Launch **PipeDown Studio** as usual, click **VoiceRig** in the left sidebar (or **Open VoiceRig** on the Dashboard), and enable **VoiceRig Master**.
3. Use **`Ctrl+Shift+D`** in-app — or bind `pipedown --stunt-double` in your desktop environment — to fire the **AI Vocal Stunt Double** anytime.
