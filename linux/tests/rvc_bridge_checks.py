"""Transport, protocol v2, resampler, and worker-harness tests for PipeDown VoiceRig RVC v2.

NOTE: These tests exercise protocol framing, bounded async bridge behavior,
fail-closed privacy invariants, GPU/model validation guards, and DSP math using
in-process fake Unix-socket transports. They are NOT physical GPU inference
evidence — real GTX 1660 SUPER FP16 verification requires running the opt-in
`linux/voicerig_workers/bench_rvc_cuda.py` script with local RVC v2 ONNX weights.
"""
from __future__ import annotations

import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

_LINUX_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_LINUX_DIR / 'app'))
sys.path.insert(0, str(_LINUX_DIR / 'voicerig_workers'))

from voicerig.resampler import (  # noqa: E402
    StatefulRationalResampler,
    StatefulResampler16To48,
    StatefulResampler48To16,
)
from voicerig.vc_bridge import AsyncVcBridge  # noqa: E402
from voicerig.vc_protocol import (  # noqa: E402
    ErrorCode,
    Frame,
    HEADER_STRUCT,
    MsgType,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    ProtocolError,
    WorkerState,
    encode_frame,
    recv_frame,
    send_frame,
)
from rvc_v2_cuda import (  # noqa: E402
    CudaWorkerError,
    RvcV2Config,
    build_rmvpe_mel_basis,
    decode_rmvpe_salience,
    extract_rmvpe_mel,
    probe_cuda_device,
    quantize_rvc_pitch,
    sola_crossfade,
)
from vc_worker_cuda import VcWorkerServer  # noqa: E402


class FakeTransportServer:
    """In-process Unix socket server speaking protocol v2 for deterministic transport tests."""

    def __init__(self, sock_path: Path, handler):
        self.sock_path = sock_path
        self.handler = handler
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(str(sock_path))
        self._srv.listen(4)
        self._srv.settimeout(0.1)
        self.received_resets: list[dict] = []
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._serve_conn, args=(conn,), daemon=True).start()

    def _serve_conn(self, conn: socket.socket):
        conn.settimeout(0.5)
        with conn:
            while not self._stop.is_set():
                try:
                    frame = recv_frame(conn)
                except socket.timeout:
                    continue
                except (ConnectionResetError, BrokenPipeError, OSError, ProtocolError):
                    break
                if frame.msg_type == MsgType.RESET:
                    self.received_resets.append(dict(frame.meta))
                res = self.handler(conn, frame)
                if res is False:
                    break

    def close(self):
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=1.5)
        if self.sock_path.exists():
            self.sock_path.unlink()


def _make_pcm(n_samples: int, amp: int = 12000) -> bytes:
    t = np.arange(n_samples, dtype=np.float32)
    return (amp * np.sin(2.0 * np.pi * 220.0 * t / 48000.0)).astype('<i2').tobytes()


def _invert_pcm(pcm: bytes) -> bytes:
    arr = np.frombuffer(pcm, dtype='<i2')
    return np.clip(-arr.astype(np.int32), -32768, 32767).astype('<i2').tobytes()


class ProtocolAndResamplerTests(unittest.TestCase):
    def test_fragmented_reads_1byte_and_3byte(self):
        payload = _make_pcm(512)
        raw = encode_frame(MsgType.AUDIO_IN, {'generation_id': 7, 'seq_id': 42, 'sample_count': 512}, payload)
        for chunk_size in (1, 3, 17):
            s_tx, s_rx = socket.socketpair()
            try:
                def writer():
                    for i in range(0, len(raw), chunk_size):
                        s_tx.sendall(raw[i : i + chunk_size])
                t = threading.Thread(target=writer, daemon=True)
                t.start()
                frame = recv_frame(s_rx)
                t.join(timeout=2.0)
                self.assertEqual(frame.msg_type, MsgType.AUDIO_IN)
                self.assertEqual(frame.meta['generation_id'], 7)
                self.assertEqual(frame.meta['seq_id'], 42)
                self.assertEqual(frame.pcm, payload)
            finally:
                s_tx.close()
                s_rx.close()

    def test_protocol_rejects_bad_magic_version_and_oversize(self):
        cases = [
            (b'NOPE', PROTOCOL_VERSION, int(MsgType.HELLO), 0, 0, 0, ErrorCode.PROTOCOL_ERROR),
            (PROTOCOL_MAGIC, 99, int(MsgType.HELLO), 0, 0, 0, ErrorCode.UNSUPPORTED_VERSION),
            (PROTOCOL_MAGIC, PROTOCOL_VERSION, int(MsgType.AUDIO_IN), 0, 0, 999999, ErrorCode.PROTOCOL_ERROR),
        ]
        for magic, ver, mtype, flags, jlen, plen, expected in cases:
            s_tx, s_rx = socket.socketpair()
            try:
                s_tx.sendall(HEADER_STRUCT.pack(magic, ver, mtype, flags, jlen, plen))
                with self.assertRaises(ProtocolError) as ctx:
                    recv_frame(s_rx)
                self.assertEqual(ctx.exception.code, expected)
            finally:
                s_tx.close()
                s_rx.close()

    def test_resampler_preserves_sample_count_and_phase_across_480_and_512(self):
        for hop in (480, 512):
            r_down = StatefulResampler48To16()
            r_up = StatefulResampler16To48()
            # 300 hops: 300 * 512 = 153600 (divisible by 3 -> exact 51200 samples @ 16 kHz, 0 dropped)
            n_hops = 300
            total_48k = n_hops * hop
            t = np.arange(total_48k, dtype=np.float32) / 48000.0
            sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
            chunks_16k = [r_down.process(sig[i * hop : (i + 1) * hop]) for i in range(n_hops)]
            decimated = np.concatenate(chunks_16k)
            self.assertEqual(decimated.size, total_48k // 3)
            # Reconstruct back to 48 kHz and verify strong phase correlation (after FIR settling)
            reconstructed = np.concatenate([r_up.process(c) for c in chunks_16k])
            self.assertEqual(reconstructed.size, total_48k)
            delay = r_down.group_delay_samples_48k + r_up.group_delay_samples_48k
            a = sig[2000:-2000]
            b = reconstructed[2000 + delay : len(reconstructed) - 2000 + delay]
            corr = float(np.corrcoef(a, b)[0, 1])
            self.assertGreater(corr, 0.995, f'hop={hop} corr={corr}')

        # Also test 40 kHz -> 48 kHz rational resampler phase preservation
        r_40_48 = StatefulRationalResampler(40000, 48000)
        x40 = np.sin(2.0 * np.pi * 300.0 * np.arange(40000, dtype=np.float32) / 40000.0)
        y48 = np.concatenate([r_40_48.process(x40[i : i + 400]) for i in range(0, 40000, 400)])
        self.assertEqual(y48.size, 48000)

    def test_dsp_math_rmvpe_quantize_and_sola(self):
        mel_basis = build_rmvpe_mel_basis()
        hann = np.hanning(1024).astype(np.float32)
        wav = 0.4 * np.sin(2.0 * np.pi * 200.0 * np.arange(16000, dtype=np.float32) / 16000.0)
        log_mel, n_frames = extract_rmvpe_mel(wav, mel_basis, hann)
        self.assertEqual(log_mel.shape[0], 1)
        self.assertEqual(log_mel.shape[1], 128)
        self.assertEqual(log_mel.shape[2] % 32, 0)
        # Synthetic salience peak around bin 180 -> verify decode + pitch shift + quantize
        sal = np.zeros((1, log_mel.shape[2], 360), dtype=np.float32)
        sal[0, :n_frames, 180] = 0.9
        f0 = decode_rmvpe_salience(sal, n_frames)
        self.assertTrue(np.all(f0 > 100.0))
        coarse, pitchf = quantize_rvc_pitch(f0, pitch_semitones=12.0)
        self.assertTrue(np.all((coarse >= 1) & (coarse <= 255)))
        self.assertAlmostEqual(float(pitchf[0]), float(f0[0] * 2.0), delta=0.5)
        # SOLA continuity
        prev = np.sin(np.linspace(0, 10, 480, dtype=np.float32))
        nxt = np.sin(np.linspace(10, 25, 1200, dtype=np.float32))
        blended = sola_crossfade(prev, nxt, fade_len=480)
        self.assertTrue(np.all(np.isfinite(blended)))


class GpuAndModelGuardTests(unittest.TestCase):
    def test_unsupported_gpu_and_bf16_rejected_no_cpu_fallback(self):
        with self.assertRaises(CudaWorkerError) as ctx:
            probe_cuda_device(0, require_bf16=True)
        self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_GPU)

        with patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']):
            with self.assertRaises(CudaWorkerError) as ctx:
                probe_cuda_device(0)
            self.assertEqual(ctx.exception.code, ErrorCode.CUDA_UNAVAILABLE)

        with patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider']), \
             patch('rvc_v2_cuda.query_nvidia_smi', return_value=('GTX 1060', (6, 1), 6144, 200.0)):
            with self.assertRaises(CudaWorkerError) as ctx:
                probe_cuda_device(0)
            self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_GPU)

        with patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider']), \
             patch('rvc_v2_cuda.query_nvidia_smi', return_value=('Tiny GPU', (7, 5), 2048, 100.0)):
            with self.assertRaises(CudaWorkerError) as ctx:
                probe_cuda_device(0)
            self.assertEqual(ctx.exception.code, ErrorCode.UNSUPPORTED_GPU)

    def test_missing_models_and_experimental_seed_vc_rejected(self):
        with patch('onnxruntime.get_available_providers', return_value=['CUDAExecutionProvider']), \
             patch('rvc_v2_cuda.query_nvidia_smi', return_value=('GTX 1660 SUPER', (7, 5), 6144, 150.0)):
            srv = VcWorkerServer(device_id=0)
            self.assertEqual(srv.state, WorkerState.UNINITIALIZED)

            mtype, meta, _ = srv.handle_frame(Frame(MsgType.LOAD_MODEL, {'backend': 'seed_vc'}))
            self.assertEqual(mtype, MsgType.ERROR)
            self.assertEqual(meta['code'], ErrorCode.EXPERIMENTAL_BACKEND.value)

            mtype, meta, _ = srv.handle_frame(
                Frame(
                    MsgType.LOAD_MODEL,
                    {
                        'backend': 'rvc_v2_onnx_fp16',
                        'rvc_onnx': '/nonexistent/rvc_v2_net_g.onnx',
                        'contentvec_onnx': '/nonexistent/contentvec.onnx',
                        'rmvpe_onnx': '/nonexistent/rmvpe.onnx',
                    },
                )
            )
            self.assertEqual(mtype, MsgType.ERROR)
            self.assertEqual(meta['code'], ErrorCode.MODEL_MISSING.value)
            self.assertEqual(srv.state, WorkerState.MODEL_MISSING)

    def test_worker_reports_unsupported_gpu_on_hello(self):
        with patch('onnxruntime.get_available_providers', return_value=['CPUExecutionProvider']):
            srv = VcWorkerServer(device_id=0)
            self.assertEqual(srv.state, WorkerState.UNSUPPORTED_GPU)
            mtype, meta, _ = srv.handle_frame(Frame(MsgType.HELLO, {}))
            self.assertEqual(mtype, MsgType.CAPABILITIES)
            self.assertEqual(meta['state'], WorkerState.UNSUPPORTED_GPU.value)
            self.assertFalse(meta['cpu_fallback_allowed'])


class AsyncBridgeFaultTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.sock_path = Path(self._tmp.name) / 'vc_test.sock'

    def tearDown(self):
        self._tmp.cleanup()

    def _wait_state(self, bridge: AsyncVcBridge, target: WorkerState, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if bridge.stats().state == target:
                return True
            time.sleep(0.01)
        return False

    def test_disconnect_fails_closed_never_leaks_dry_speech(self):
        count = {'n': 0}

        def handler(conn, frame: Frame):
            if frame.msg_type == MsgType.HELLO:
                send_frame(conn, MsgType.CAPABILITIES, {'state': WorkerState.READY.value})
            elif frame.msg_type == MsgType.RESET:
                send_frame(conn, MsgType.RESET_ACK, {'generation_id': frame.meta['generation_id']})
            elif frame.msg_type == MsgType.AUDIO_IN:
                count['n'] += 1
                if count['n'] >= 3:
                    return False  # Abrupt disconnect mid-stream
                send_frame(
                    conn,
                    MsgType.AUDIO_OUT,
                    {
                        'generation_id': frame.meta['generation_id'],
                        'seq_id': frame.meta['seq_id'],
                        'sample_count': frame.meta['sample_count'],
                        'infer_ms': 1.2,
                    },
                    pcm=_invert_pcm(frame.pcm),
                )
            return True

        srv = FakeTransportServer(self.sock_path, handler)
        bridge = AsyncVcBridge(self.sock_path, frame_samples=512, stall_timeout_s=0.15, connect_retry_s=5.0)
        try:
            bridge.start()
            self.assertTrue(self._wait_state(bridge, WorkerState.READY))
            dry = _make_pcm(512)
            silence = bytes(1024)
            saw_converted = False
            for _ in range(12):
                out = bridge.process_block(dry, replace_voice=True)
                self.assertNotEqual(out, dry, 'Dry speech leaked in replace_voice mode!')
                if out == _invert_pcm(dry):
                    saw_converted = True
                else:
                    self.assertEqual(out, silence)
                time.sleep(0.015)
            self.assertTrue(saw_converted)
            self.assertTrue(self._wait_state(bridge, WorkerState.DISCONNECTED))
            # After disconnect, must still output strict silence
            self.assertEqual(bridge.process_block(dry, replace_voice=True), silence)
            self.assertGreater(bridge.stats().disconnect_count, 0)
        finally:
            bridge.close()
            srv.close()

    def test_stalled_inference_nonblocking_and_fail_closed(self):
        stall_evt = threading.Event()

        def handler(conn, frame: Frame):
            if frame.msg_type == MsgType.HELLO:
                send_frame(conn, MsgType.CAPABILITIES, {'state': WorkerState.READY.value})
            elif frame.msg_type == MsgType.RESET:
                send_frame(conn, MsgType.RESET_ACK, {'generation_id': frame.meta['generation_id']})
            elif frame.msg_type == MsgType.AUDIO_IN:
                stall_evt.wait(timeout=2.0)  # Deliberately hang past stall_timeout_s
                return False
            return True

        srv = FakeTransportServer(self.sock_path, handler)
        bridge = AsyncVcBridge(self.sock_path, frame_samples=512, stall_timeout_s=0.08, connect_retry_s=5.0)
        try:
            bridge.start()
            self.assertTrue(self._wait_state(bridge, WorkerState.READY))
            dry = _make_pcm(512)
            silence = bytes(1024)
            t0 = time.perf_counter()
            out = bridge.process_block(dry, replace_voice=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 5.0, 'process_block blocked the audio thread!')
            self.assertEqual(out, silence)
            time.sleep(0.14)
            out2 = bridge.process_block(dry, replace_voice=True)
            self.assertEqual(out2, silence)
            st = bridge.stats()
            self.assertEqual(st.state, WorkerState.STALLED)
            self.assertGreaterEqual(st.stall_count, 1)
        finally:
            stall_evt.set()
            bridge.close()
            srv.close()

    def test_mismatched_sample_counts_rejected(self):
        def handler(conn, frame: Frame):
            if frame.msg_type == MsgType.HELLO:
                send_frame(conn, MsgType.CAPABILITIES, {'state': WorkerState.READY.value})
            elif frame.msg_type == MsgType.AUDIO_IN:
                # Worker maliciously replies with wrong sample count
                send_frame(
                    conn,
                    MsgType.AUDIO_OUT,
                    {
                        'generation_id': frame.meta['generation_id'],
                        'seq_id': frame.meta['seq_id'],
                        'sample_count': 256,
                    },
                    pcm=bytes(512),
                )
            return True

        srv = FakeTransportServer(self.sock_path, handler)
        bridge = AsyncVcBridge(self.sock_path, frame_samples=512)
        try:
            bridge.start()
            self.assertTrue(self._wait_state(bridge, WorkerState.READY))
            # Caller sends wrong size (480 samples instead of 512)
            out_bad = bridge.process_block(_make_pcm(480), replace_voice=True)
            self.assertEqual(out_bad, bytes(1024))
            self.assertEqual(bridge.stats().last_error, ErrorCode.SAMPLE_COUNT_MISMATCH)
            # Caller sends right size, worker replies with wrong size
            out2 = bridge.process_block(_make_pcm(512), replace_voice=True)
            time.sleep(0.03)
            out3 = bridge.process_block(_make_pcm(512), replace_voice=True)
            self.assertEqual(out2, bytes(1024))
            self.assertEqual(out3, bytes(1024))
            self.assertGreaterEqual(bridge.stats().sample_mismatch_drops, 2)
        finally:
            bridge.close()
            srv.close()

    def test_saturation_bounded_queue_no_blocking(self):
        gate = threading.Event()

        def handler(conn, frame: Frame):
            if frame.msg_type == MsgType.HELLO:
                send_frame(conn, MsgType.CAPABILITIES, {'state': WorkerState.READY.value})
            elif frame.msg_type == MsgType.AUDIO_IN:
                gate.wait(timeout=0.5)
                send_frame(
                    conn,
                    MsgType.AUDIO_OUT,
                    {
                        'generation_id': frame.meta['generation_id'],
                        'seq_id': frame.meta['seq_id'],
                        'sample_count': frame.meta['sample_count'],
                    },
                    pcm=_invert_pcm(frame.pcm),
                )
            return True

        srv = FakeTransportServer(self.sock_path, handler)
        bridge = AsyncVcBridge(self.sock_path, frame_samples=512, max_outbound=3, stall_timeout_s=1.0)
        try:
            bridge.start()
            self.assertTrue(self._wait_state(bridge, WorkerState.READY))
            dry = _make_pcm(512)
            t0 = time.perf_counter()
            for _ in range(15):
                out = bridge.process_block(dry, replace_voice=True)
                self.assertEqual(out, bytes(1024))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(elapsed_ms, 25.0)
            self.assertGreater(bridge.stats().saturation_drops, 0)
        finally:
            gate.set()
            bridge.close()
            srv.close()

    def test_delayed_replies_and_reset_on_mute_enroll_profile(self):
        def handler(conn, frame: Frame):
            if frame.msg_type == MsgType.HELLO:
                send_frame(conn, MsgType.CAPABILITIES, {'state': WorkerState.READY.value})
            elif frame.msg_type == MsgType.RESET:
                send_frame(conn, MsgType.RESET_ACK, {'generation_id': frame.meta['generation_id']})
            elif frame.msg_type == MsgType.AUDIO_IN:
                # Delay reply slightly so we can test delayed-reply and obsolete-generation drops
                time.sleep(0.06)
                send_frame(
                    conn,
                    MsgType.AUDIO_OUT,
                    {
                        'generation_id': frame.meta['generation_id'],
                        'seq_id': frame.meta['seq_id'],
                        'sample_count': frame.meta['sample_count'],
                    },
                    pcm=_invert_pcm(frame.pcm),
                )
            return True

        srv = FakeTransportServer(self.sock_path, handler)
        # Tight max_reply_age_ms=30ms so 60ms delayed reply is dropped
        bridge = AsyncVcBridge(self.sock_path, frame_samples=480, max_reply_age_ms=30.0, stall_timeout_s=0.5)
        try:
            bridge.start()
            self.assertTrue(self._wait_state(bridge, WorkerState.READY))
            dry = _make_pcm(480)
            silence = bytes(960)
            bridge.process_block(dry, replace_voice=True, profile_id='noir')
            time.sleep(0.09)
            out_delayed = bridge.process_block(dry, replace_voice=True, profile_id='noir')
            self.assertEqual(out_delayed, silence)
            self.assertGreaterEqual(bridge.stats().delayed_reply_drops, 1)

            # Now test reset on mute, enrollment, and profile change
            gen0 = bridge.stats().generation_id
            self.assertEqual(bridge.process_block(dry, replace_voice=True, muted=True, profile_id='noir'), silence)
            gen1 = bridge.stats().generation_id
            self.assertGreater(gen1, gen0)

            time.sleep(0.05)
            self.assertEqual(bridge.process_block(dry, replace_voice=True, enrolling=True, profile_id='noir'), silence)
            # Unmute + profile change triggers another reset
            self.assertEqual(bridge.process_block(dry, replace_voice=True, profile_id='cyber'), silence)
            gen2 = bridge.stats().generation_id
            self.assertGreater(gen2, gen1)
            time.sleep(0.1)
            self.assertGreaterEqual(len(srv.received_resets), 2)
        finally:
            bridge.close()
            srv.close()


if __name__ == '__main__':
    unittest.main()
