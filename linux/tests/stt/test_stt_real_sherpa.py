"""Real sherpa-onnx streaming CPU speech decoding test (SEPARATE from mocked tests).

This test executes REAL `sherpa-onnx` decoding using the supported Apache-2.0
English online Zipformer model (`sherpa-onnx-streaming-zipformer-en-2023-06-26`)
and either its bundled `test_wavs/0.wav` or a user-supplied WAV via
`VOICERIG_STT_TEST_WAV`.

Run locally inside `venv-stt` after running `setup_stt_cpu.sh` and downloading
the model:
    ~/.local/share/pipedown/voicerig-envs/venv-stt/bin/python \
      -m unittest linux/tests/stt/test_stt_real_sherpa.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

_LINUX_DIR = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(_LINUX_DIR / 'app'))
sys.path.insert(0, str(_LINUX_DIR / 'voicerig_workers'))

from voicerig.stt_bridge import STT_SAMPLE_RATE, SttBridge, SttWorkerState, SubmitStatus  # noqa: E402
from stt_worker_cpu import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    SherpaZipformerDecoder,
    SttWorkerServer,
)

# Reuse ThreadedSttServer helper from sibling test module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_stt_worker import ThreadedSttServer  # noqa: E402


def _has_sherpa() -> bool:
    try:
        import sherpa_onnx  # noqa: F401
        return True
    except ImportError:
        return False


def _resolve_model_dir() -> Path:
    return Path(os.getenv('VOICERIG_STT_MODEL_DIR', str(DEFAULT_MODEL_DIR)))


def _resolve_wav(model_dir: Path) -> Path | None:
    override = os.getenv('VOICERIG_STT_TEST_WAV', '').strip()
    if override:
        p = Path(override)
        return p if p.is_file() else None
    bundled = model_dir / 'test_wavs' / '0.wav'
    return bundled if bundled.is_file() else None


class RealSherpaOnnxDecodingTests(unittest.TestCase):
    def test_real_sherpa_onnx_streaming_zipformer_decode(self):
        if not _has_sherpa():
            self.skipTest(
                'REAL STT UNRUN: sherpa_onnx is not installed in this Python environment. '
                'Run linux/voicerig_workers/setup_stt_cpu.sh and invoke this test with venv-stt.'
            )
        model_dir = _resolve_model_dir()
        try:
            SherpaZipformerDecoder._validate_model_files(model_dir)
        except FileNotFoundError as exc:
            self.skipTest(f'REAL STT UNRUN: {exc}')

        wav_path = _resolve_wav(model_dir)
        if wav_path is None:
            self.skipTest(
                'REAL STT UNRUN: No authorized speech WAV found. '
                'Set VOICERIG_STT_TEST_WAV=/path/to/speech.wav or use model_dir/test_wavs/0.wav.'
            )

        with wave.open(str(wav_path), 'rb') as wf:
            ch, sw, sr = wf.getnchannels(), wf.getsampwidth(), wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        self.assertEqual(sw, 2)
        audio = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
        if ch > 1:
            audio = audio.reshape(-1, ch).mean(axis=1)
        if sr != STT_SAMPLE_RATE:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(sr, STT_SAMPLE_RATE)
            audio = resample_poly(audio, STT_SAMPLE_RATE // g, sr // g).astype(np.float32)
        pcm = np.clip(np.rint(audio * 32768.0), -32768, 32767).astype('<i2').tobytes()
        pcm += bytes(STT_SAMPLE_RATE * 4)  # 2.0 s trailing silence for endpointing

        decoder = SherpaZipformerDecoder(model_dir, num_threads=2)
        worker = SttWorkerServer(decoder=decoder)
        with tempfile.TemporaryDirectory() as td:
            sock = Path(td) / 'real_stt.sock'
            host = ThreadedSttServer(sock, worker)
            bridge = SttBridge(sock_path=sock, hang_timeout_s=5.0)
            try:
                bridge.start()
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and bridge.health().state != SttWorkerState.READY:
                    time.sleep(0.02)
                self.assertEqual(bridge.health().state, SttWorkerState.READY)

                events = []
                cursor = 0
                hop = 512
                hop_bytes = hop * 2
                for off in range(0, len(pcm) - hop_bytes + 1, hop_bytes):
                    res = bridge.submit(pcm[off : off + hop_bytes], 1, cursor)
                    self.assertEqual(res.status, SubmitStatus.ACCEPTED)
                    cursor += hop
                    events.extend(bridge.poll())
                    time.sleep(hop / STT_SAMPLE_RATE)

                time.sleep(0.5)
                events.extend(bridge.poll())
                partials = [e for e in events if e.event_type == 'partial' and e.text]
                finals = [e for e in events if e.event_type == 'final' and e.text]
                self.assertTrue(len(partials) > 0, 'Expected real streaming partial transcripts')
                self.assertTrue(len(finals) > 0, 'Expected at least one real finalized transcript')
            finally:
                bridge.close()
                host.close()


if __name__ == '__main__':
    unittest.main()
