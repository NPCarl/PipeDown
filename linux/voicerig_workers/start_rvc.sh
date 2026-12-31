#!/usr/bin/env bash
# Run from the checkout. Never install into the OS interpreter or fetch weights.
set -euo pipefail
umask 077
: "${XDG_RUNTIME_DIR:?Run from your logged-in desktop session}"
runtime="$XDG_RUNTIME_DIR/pipedown-voicerig"
mkdir -p "$runtime"
worker="$(cd "$(dirname "$0")" && pwd)/vc_worker_cuda.py"
venv="${VOICERIG_CUDA_VENV:-${XDG_DATA_HOME:-$HOME/.local/share}/pipedown/voicerig/envs/venv-cuda}"
if [[ "${1:-}" == --setup ]]; then
    python3 -m venv "$venv"
    "$venv/bin/python" -m pip install numpy scipy 'onnxruntime-gpu[cuda,cudnn]>=1.21,<2'
fi
[[ -x "$venv/bin/python" ]] || { echo "Run bash $0 --setup to install the isolated CUDA worker dependencies." >&2; exit 1; }
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONNOUSERSITE=1
exec "$venv/bin/python" "$worker" --socket "$runtime/vc_cuda.sock" --device 0
