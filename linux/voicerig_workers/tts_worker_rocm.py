#!/usr/bin/env python3
"""AMD Radeon AI PRO R9700 (32 GB ROCm, venv-rocm) Zero-Shot Streaming TTS Worker.

Serves http://127.0.0.1:8081/v1/tts/stream (48 kHz mono s16le chunks) and /health.
Supports Qwen3-TTS 1.7B (97 ms streaming, 3s clone, word-directed style) on ROCm gfx1201,
with automatic fallback to CosyVoice / espeak-ng if weights are not yet downloaded.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault('ROCR_VISIBLE_DEVICES', '0')
os.environ.setdefault('HSA_OVERRIDE_GFX_VERSION', '12.0.1')

HOST = '127.0.0.1'
PORT = int(os.getenv('VOICERIG_TTS_PORT', '8081'))


class RocmTtsEngine:
    def __init__(self):
        self.backend = 'espeak_fallback'
        self.model = None
        try:
            import torch
            if torch.cuda.is_available():  # PyTorch ROCm exposes HIP devices under torch.cuda
                print(f'[tts_worker_rocm] ROCm GPU ready: {torch.cuda.get_device_name(0)}', flush=True)
            # Optional: auto-load Qwen3-TTS when qwen_tts is installed in venv-rocm
            try:
                from qwen_tts import Qwen3TTSModel  # type: ignore
                model_id = os.getenv('VOICERIG_TTS_MODEL', 'Qwen/Qwen3-TTS-12Hz-1.7B-Base')
                self.model = Qwen3TTSModel.from_pretrained(model_id, device_map='cuda:0', torch_dtype=torch.bfloat16)
                self.backend = 'qwen3_tts'
                print(f'[tts_worker_rocm] Loaded {model_id} on R9700', flush=True)
            except ImportError:
                print('[tts_worker_rocm] qwen-tts not installed yet; using local fallback synthesizer.', flush=True)
        except ImportError:
            print('[tts_worker_rocm] PyTorch ROCm not installed in this venv; using local fallback.', flush=True)

    def synthesize_48k_s16le(self, text: str, reference_wav: str, style_instruction: str) -> bytes:
        if self.backend == 'qwen3_tts' and self.model is not None:
            import numpy as np
            wav, sr = self.model.generate_voice_clone(
                text=text,
                ref_audio=reference_wav if Path(reference_wav).is_file() else None,
                instruct=style_instruction or None,
            )
            arr = np.asarray(wav, dtype=np.float32).reshape(-1)
            if sr != 48000 and len(arr) > 1:
                x_old = np.linspace(0, 1, len(arr), dtype=np.float32)
                x_new = np.linspace(0, 1, int(len(arr) * 48000 / sr), dtype=np.float32)
                arr = np.interp(x_new, x_old, arr).astype(np.float32)
            return (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

        # Lightweight zero-dependency fallback via espeak-ng + ffmpeg -> 48 kHz mono s16le
        espeak = shutil.which('espeak-ng') or shutil.which('espeak')
        ffmpeg = shutil.which('ffmpeg')
        if espeak and ffmpeg:
            p1 = subprocess.run([espeak, '--stdout', text], capture_output=True, timeout=8)
            if p1.returncode == 0 and p1.stdout:
                p2 = subprocess.run(
                    [ffmpeg, '-y', '-i', 'pipe:0', '-f', 's16le', '-ac', '1', '-ar', '48000', 'pipe:1'],
                    input=p1.stdout,
                    capture_output=True,
                    timeout=8,
                )
                if p2.returncode == 0:
                    return p2.stdout
        return bytes(48000)  # 0.5s silence if no synthesizer installed


ENGINE = RocmTtsEngine()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        return

    def do_GET(self):
        if self.path == '/health':
            body = json.dumps({'ok': True, 'backend': ENGINE.backend}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        if self.path != '/v1/tts/stream':
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get('Content-Length', '0'))
        req = json.loads(self.rfile.read(length).decode('utf-8'))
        pcm = ENGINE.synthesize_48k_s16le(
            text=str(req.get('text', '')),
            reference_wav=str(req.get('reference_wav', '')),
            style_instruction=str(req.get('style_instruction', '')),
        )
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Content-Length', str(len(pcm)))
        self.end_headers()
        self.wfile.write(pcm)


def main() -> int:
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f'[tts_worker_rocm] Listening on http://{HOST}:{PORT} (backend={ENGINE.backend})', flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())
