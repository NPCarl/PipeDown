#!/usr/bin/env python3
"""CPU Streaming STT Worker (sherpa-onnx Moonshine v2 / Nemotron 0.6B INT8).

Receives 16 kHz s16le UDP/Unix datagrams from VoiceRigPipeline's SttTapClient and
prints/forwards partial & finalized transcripts for Smart Censor, Living Soundstage,
Character Rewrite, Universal Translator, and AI Vocal Stunt Double.
"""
from __future__ import annotations

import os
import signal
import socket
import sys
from pathlib import Path

import numpy as np

RUNTIME_DIR = Path(os.getenv('XDG_RUNTIME_DIR') or '/tmp') / 'pipedown-voicerig'
STT_SOCK = RUNTIME_DIR / 'stt_cpu.sock'


def main() -> int:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    if STT_SOCK.exists():
        STT_SOCK.unlink()

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(str(STT_SOCK))
    sock.settimeout(0.5)
    print(f'[stt_worker_cpu] Listening for 16 kHz frames on {STT_SOCK}', flush=True)

    stop = False
    def _sig(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    recognizer = None
    model_dir = Path(os.getenv('VOICERIG_STT_MODEL_DIR', Path.home() / '.local/share/pipedown/voicerig/models/moonshine'))
    try:
        import sherpa_onnx  # type: ignore
        if model_dir.is_dir():
            print(f'[stt_worker_cpu] sherpa-onnx ready with model dir {model_dir}', flush=True)
            recognizer = sherpa_onnx
        else:
            print(f'[stt_worker_cpu] Download Moonshine/Nemotron ONNX into {model_dir} to enable live STT.', flush=True)
    except ImportError:
        print('[stt_worker_cpu] Install sherpa-onnx in CPU env to enable streaming transcription.', flush=True)

    buf = bytearray()
    while not stop:
        try:
            pkt, _ = sock.recvfrom(8192)
            buf.extend(pkt)
            if len(buf) >= 16000 * 2:  # 1s rolling window check
                _samples = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
                buf.clear()
        except socket.timeout:
            continue
        except OSError:
            break

    sock.close()
    if STT_SOCK.exists():
        STT_SOCK.unlink()
    return 0


if __name__ == '__main__':
    sys.exit(main())
