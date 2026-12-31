#!/usr/bin/env bash
# Sets up cleanly isolated Python virtual environments for a Linux Dual-GPU rig:
#   - venv-cuda : NVIDIA GTX 1660 SUPER (6 GB Turing CUDA, FP16) -> Real-Time VC
#   - venv-rocm : AMD Radeon AI PRO R9700 (32 GB RDNA 4 / gfx1201 ROCm) -> Qwen3-TTS 1.7B
#   - venv-cpu  : CPU sherpa-onnx -> Streaming Moonshine v2 / Nemotron 0.6B STT
set -euo pipefail
echo "Prototype disabled. See VOICERIG_INSTALL.md for worker status." >&2
exit 1

ROOT="${XDG_DATA_HOME:-$HOME/.local/share}/pipedown/voicerig/envs"
mkdir -p "$ROOT"

echo "[1/3] Creating venv-cuda (GTX 1660 SUPER — CUDA FP16)..."
python3 -m venv "$ROOT/venv-cuda"
"$ROOT/venv-cuda/bin/pip" install --upgrade pip
"$ROOT/venv-cuda/bin/pip" install numpy onnxruntime-gpu torch --index-url https://download.pytorch.org/whl/cu124

echo "[2/3] Creating venv-rocm (AMD Radeon AI PRO R9700 — ROCm gfx1201)..."
python3 -m venv "$ROOT/venv-rocm"
"$ROOT/venv-rocm/bin/pip" install --upgrade pip
"$ROOT/venv-rocm/bin/pip" install numpy torch --index-url https://download.pytorch.org/whl/rocm6.3
"$ROOT/venv-rocm/bin/pip" install qwen-tts || echo "Note: install qwen-tts or cosyvoice manually if wheel name differs."

echo "[3/3] Creating venv-cpu (CPU sherpa-onnx Streaming STT)..."
python3 -m venv "$ROOT/venv-cpu"
"$ROOT/venv-cpu/bin/pip" install --upgrade pip
"$ROOT/venv-cpu/bin/pip" install numpy sherpa-onnx

echo ""
echo "Done! Isolated environments installed in: $ROOT"
echo "For the R9700 Local LLM Director, build/run llama.cpp with Vulkan:"
echo "  llama-server -m Qwen3-8B-Q8_0.gguf --host 127.0.0.1 --port 8080 -ngl 99"
