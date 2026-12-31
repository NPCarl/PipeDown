#!/usr/bin/env bash
# Isolated CPU venv setup for PipeDown VoiceRig Streaming STT (sherpa-onnx).
# - NEVER installs into system Python.
# - NEVER downloads model weights automatically.
set -euo pipefail

VENV_DIR="${VOICERIG_STT_VENV:-$HOME/.local/share/pipedown/voicerig-envs/venv-stt}"
MODEL_ROOT="${VOICERIG_STT_MODEL_ROOT:-$HOME/.local/share/pipedown/voicerig/models}"
MODEL_ID="sherpa-onnx-streaming-zipformer-en-2023-06-26"
MODEL_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${MODEL_ID}.tar.bz2"

echo "[setup_stt_cpu] Creating isolated venv at: $VENV_DIR"
mkdir -p "$(dirname "$VENV_DIR")"
python3 -m venv "$VENV_DIR"

"$VENV_DIR/bin/pip" install --upgrade pip==24.3.1
"$VENV_DIR/bin/pip" install \
  sherpa-onnx==1.12.40 \
  numpy==2.3.5 \
  scipy==1.16.3

echo ""
echo "[setup_stt_cpu] Isolated venv ready: $VENV_DIR"
echo "[setup_stt_cpu] Automatic model downloads are disabled."
echo "[setup_stt_cpu] To download the supported Apache-2.0 English online Zipformer model manually:"
echo ""
echo "  mkdir -p \"$MODEL_ROOT\""
echo "  curl -L -o \"$MODEL_ROOT/${MODEL_ID}.tar.bz2\" \"$MODEL_URL\""
echo "  tar -xjf \"$MODEL_ROOT/${MODEL_ID}.tar.bz2\" -C \"$MODEL_ROOT\""
echo "  sha256sum \"$MODEL_ROOT/${MODEL_ID}/tokens.txt\" \\"
echo "            \"$MODEL_ROOT/${MODEL_ID}/encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx\" \\"
echo "            \"$MODEL_ROOT/${MODEL_ID}/decoder-epoch-99-avg-1-chunk-16-left-128.onnx\" \\"
echo "            \"$MODEL_ROOT/${MODEL_ID}/joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx\""
echo ""
echo "[setup_stt_cpu] Start the worker:"
echo "  \"$VENV_DIR/bin/python\" linux/voicerig_workers/stt_worker_cpu.py \\"
echo "    --model-dir \"$MODEL_ROOT/${MODEL_ID}\""
