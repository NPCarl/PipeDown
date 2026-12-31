"""POSIX IPC clients and health probes for the isolated GPU/CPU VoiceRig workers."""
from __future__ import annotations

import json
import os
import socket
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

RUNTIME_DIR = Path(os.getenv('XDG_RUNTIME_DIR') or '/tmp') / 'pipedown-voicerig'
VC_SOCK = RUNTIME_DIR / 'vc_cuda.sock'
STT_SOCK = RUNTIME_DIR / 'stt_cpu.sock'
CAMPP_SHM_PATH = Path('/dev/shm/pipedown_campp_emb_v1')


class VcWorkerClient:
    """Low-latency Unix socket client talking to the GTX 1660 SUPER (venv-cuda) VC worker.

    Falls back cleanly to dry audio if the CUDA worker is offline or reloading.
    """

    def __init__(self, sock_path: Path = VC_SOCK):
        self.sock_path = sock_path
        self._sock: socket.socket | None = None
        self._last_attempt = 0.0
        self.connected = False

    def _ensure_connected(self) -> bool:
        if self._sock is not None:
            return True
        now = time.monotonic()
        if now - self._last_attempt < 1.5:
            return False
        self._last_attempt = now
        if not self.sock_path.exists():
            self.connected = False
            return False
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.035)  # Never stall PipeWire past 35 ms
            s.connect(str(self.sock_path))
            self._sock = s
            self.connected = True
            return True
        except OSError:
            self.connected = False
            return False

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self.connected = False

    def convert(
        self,
        hop_f32: np.ndarray,
        *,
        backend: str,
        profile_id: str,
        reference_wav: str,
        rvc_checkpoint: str,
        pitch_semitones: float,
        formant_shift: float,
        xy_x: float,
        xy_y: float,
        y_profile_id: str,
    ) -> tuple[np.ndarray, bool]:
        if backend == 'dsp_only' or not self._ensure_connected():
            return hop_f32, False
        assert self._sock is not None
        meta = json.dumps({
            'backend': backend,
            'profile_id': profile_id,
            'reference_wav': reference_wav,
            'rvc_checkpoint': rvc_checkpoint,
            'pitch': pitch_semitones,
            'formant': formant_shift,
            'xy_x': xy_x,
            'xy_y': xy_y,
            'y_profile_id': y_profile_id,
        }).encode('utf-8')
        pcm = hop_f32.astype(np.float32, copy=False).tobytes()
        header = struct.pack('<II', len(meta), len(pcm))
        try:
            self._sock.sendall(header + meta + pcm)
            resp_hdr = self._recv_exact(4)
            (out_len,) = struct.unpack('<I', resp_hdr)
            if out_len != len(pcm):
                return hop_f32, False
            out_bytes = self._recv_exact(out_len)
            return np.frombuffer(out_bytes, dtype=np.float32).copy(), True
        except OSError:
            self.close()
            return hop_f32, False

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionResetError('VC worker closed stream')
            buf.extend(chunk)
        return bytes(buf)


class SttTapClient:
    """Non-blocking Unix datagram tap sending 16 kHz PCM frames to the CPU sherpa-onnx STT worker."""

    def __init__(self, sock_path: Path = STT_SOCK):
        self.sock_path = sock_path
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self.online = False

    def send_48k_hop(self, hop_f32: np.ndarray) -> None:
        if not self.sock_path.exists():
            self.online = False
            return
        # Fast 3x boxcar decimation 48 kHz -> 16 kHz
        n3 = (len(hop_f32) // 3) * 3
        if n3 <= 0:
            return
        pcm16 = (np.clip(hop_f32[:n3].reshape(-1, 3).mean(axis=1), -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        try:
            self._sock.sendto(pcm16, str(self.sock_path))
            self.online = True
        except OSError:
            self.online = False

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


def read_campp_embedding_shm() -> np.ndarray | None:
    """Read the latest 512-dim WeSpeaker CAM++ vector published by PipeDown Engine via seqlock."""
    if not CAMPP_SHM_PATH.is_file():
        return None
    try:
        raw = CAMPP_SHM_PATH.read_bytes()
        if len(raw) < 8 + 512 * 4:
            return None
        seq1, = struct.unpack('<Q', raw[:8])
        if seq1 & 1:
            return None
        emb = np.frombuffer(raw[8 : 8 + 512 * 4], dtype=np.float32).copy()
        return emb
    except OSError:
        return None


def probe_http(url: str, timeout: float = 0.6) -> bool:
    try:
        req = urllib.request.Request(url, method='GET')
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except (urllib.error.URLError, OSError, TimeoutError):
        return False


def probe_workers(profile: dict[str, Any]) -> dict[str, bool]:
    ai = profile.get('ai_director', {})
    llm_base = str(ai.get('llm_endpoint', 'http://127.0.0.1:8080/v1/chat/completions')).split('/v1/')[0]
    tts_base = str(ai.get('tts_endpoint', 'http://127.0.0.1:8081/v1/tts/stream')).split('/v1/')[0]
    return {
        'vc_1660ti': VC_SOCK.exists(),
        'stt_cpu': STT_SOCK.exists(),
        'llm_r9700': probe_http(f'{llm_base}/health'),
        'tts_r9700': probe_http(f'{tts_base}/health'),
    }
