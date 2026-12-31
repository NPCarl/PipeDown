#!/usr/bin/env bash
# Launch all VoiceRig Dual-GPU workers cleanly in parallel with SIGINT/SIGTERM cleanup.
set -euo pipefail
echo "Prototype disabled. See VOICERIG_INSTALL.md for worker status." >&2
exit 1

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS="${XDG_DATA_HOME:-$HOME/.local/share}/pipedown/voicerig/envs"

PIDS=()
cleanup() {
  echo "[VoiceRig] Stopping workers..."
  for pid in "${PIDS[@]}"; do
    kill "$pid" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup INT TERM EXIT

PY_CUDA="$ENVS/venv-cuda/bin/python"
PY_ROCM="$ENVS/venv-rocm/bin/python"
PY_CPU="$ENVS/venv-cpu/bin/python"
[[ -x "$PY_CUDA" ]] || PY_CUDA="python3"
[[ -x "$PY_ROCM" ]] || PY_ROCM="python3"
[[ -x "$PY_CPU"  ]] || PY_CPU="python3"

echo "[VoiceRig] Starting GTX 1660 SUPER VC worker (CUDA_VISIBLE_DEVICES=0)..."
CUDA_VISIBLE_DEVICES=0 "$PY_CUDA" "$DIR/vc_worker_cuda.py" &
PIDS+=($!)

echo "[VoiceRig] Starting AMD R9700 TTS worker (ROCR_VISIBLE_DEVICES=0, gfx1201)..."
ROCR_VISIBLE_DEVICES=0 HSA_OVERRIDE_GFX_VERSION=12.0.1 "$PY_ROCM" "$DIR/tts_worker_rocm.py" &
PIDS+=($!)

echo "[VoiceRig] Starting CPU STT worker..."
"$PY_CPU" "$DIR/stt_worker_cpu.py" &
PIDS+=($!)

echo "[VoiceRig] All workers running. Press Ctrl+C to stop."
wait
