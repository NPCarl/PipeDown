#!/usr/bin/env python3
"""GTX 1660 SUPER (6 GB CUDA, venv-cuda) Real-Time RVC v2 Voice Conversion Worker.

Protocol v2 Unix domain socket server pinned strictly to CUDA_VISIBLE_DEVICES=0,
FP16 only, with ZERO BF16 and ZERO CPU or resampling substitution.

Run with:
    python3 linux/voicerig_workers/vc_worker_cuda.py [--socket /path/to/vc_cuda.sock]
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
from pathlib import Path
from typing import Any

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np

_APP_DIR = Path(__file__).resolve().parents[1] / 'app'
if not (_APP_DIR / "voicerig").is_dir():
    _APP_DIR = _APP_DIR.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))
_WORKER_DIR = Path(__file__).resolve().parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

from voicerig.vc_protocol import (  # noqa: E402
    ErrorCode,
    Frame,
    MsgType,
    PROTOCOL_VERSION,
    ProtocolError,
    SUPPORTED_FRAME_SIZES,
    SUPPORTED_SAMPLE_RATE,
    WorkerState,
    recv_frame,
    send_frame,
)
from rvc_v2_cuda import (  # noqa: E402
    CudaDeviceInfo,
    CudaWorkerError,
    RvcV2Config,
    RvcV2CudaPipeline,
    probe_cuda_device,
    query_nvidia_smi,
)

RUNTIME_DIR = Path(os.getenv('XDG_RUNTIME_DIR') or f'/tmp/pipedown-uid-{os.getuid()}') / 'pipedown-voicerig'
DEFAULT_SOCK_PATH = RUNTIME_DIR / 'vc_cuda.sock'


class VcWorkerServer:
    """Protocol v2 state machine wrapping RvcV2CudaPipeline (no CPU fallback)."""

    def __init__(self, device_id: int = 0):
        self.device_id = int(device_id)
        self.state = WorkerState.STARTING
        self.last_error = ErrorCode.OK
        self.last_error_detail = ''
        self.device_info: CudaDeviceInfo | None = None
        self.pipeline: RvcV2CudaPipeline | None = None
        self.generation_id = 0
        self.last_seq = 0

        try:
            self.device_info = probe_cuda_device(self.device_id)
            self.state = WorkerState.UNINITIALIZED
        except CudaWorkerError as exc:
            self.state = WorkerState.UNSUPPORTED_GPU
            self.last_error = exc.code
            self.last_error_detail = exc.detail

    def _capabilities_payload(self) -> dict[str, Any]:
        gpu = (
            {
                'device_id': self.device_info.device_id,
                'name': self.device_info.name,
                'compute_cap': f'{self.device_info.compute_cap[0]}.{self.device_info.compute_cap[1]}',
                'vram_total_mb': self.device_info.vram_total_mb,
                'fp16': True,
                'bf16': False,
            }
            if self.device_info
            else None
        )
        return {
            'protocol_version': PROTOCOL_VERSION,
            'state': self.state.value,
            'error_code': self.last_error.value,
            'error_detail': self.last_error_detail,
            'sample_rate': SUPPORTED_SAMPLE_RATE,
            'frame_sizes': list(SUPPORTED_FRAME_SIZES),
            'supported_backends': ['rvc_v2_onnx_fp16'],
            'experimental_backends': {'seed_vc': 'experimental_unvalidated'},
            'cpu_fallback_allowed': False,
            'gpu': gpu,
            'latency_budget_ms': self.pipeline.latency_budget_ms() if self.pipeline else {},
        }

    def handle_frame(self, frame: Frame) -> tuple[MsgType, dict[str, Any], bytes]:
        if frame.msg_type == MsgType.HELLO:
            return MsgType.CAPABILITIES, self._capabilities_payload(), b''

        if frame.msg_type == MsgType.STATUS:
            return MsgType.STATUS_REPLY, self._capabilities_payload(), b''

        if frame.msg_type == MsgType.RESET:
            self.generation_id = int(frame.meta.get('generation_id', self.generation_id + 1))
            self.last_seq = 0
            if self.pipeline is not None:
                self.pipeline.reset()
            return MsgType.RESET_ACK, {
                'generation_id': self.generation_id,
                'reason': str(frame.meta.get('reason', 'manual')),
                'state': self.state.value,
            }, b''

        if frame.msg_type == MsgType.LOAD_MODEL:
            return self._handle_load_model(frame.meta)

        if frame.msg_type == MsgType.AUDIO_IN:
            return self._handle_audio_in(frame)

        return MsgType.ERROR, {
            'code': ErrorCode.PROTOCOL_ERROR.value,
            'state': self.state.value,
            'detail': f'Unsupported message type {frame.msg_type}',
        }, b''

    def _handle_load_model(self, meta: dict[str, Any]) -> tuple[MsgType, dict[str, Any], bytes]:
        self.state = WorkerState.LOADING
        self.pipeline = None
        self.last_seq = 0
        try:
            cfg = RvcV2Config(
                backend=str(meta.get('backend', 'rvc_v2_onnx_fp16')),
                rvc_onnx=str(meta.get('rvc_onnx', '')),
                contentvec_onnx=str(meta.get('contentvec_onnx', '')),
                rmvpe_onnx=str(meta.get('rmvpe_onnx', '')),
                faiss_index=str(meta.get('faiss_index', '')),
                model_sample_rate=int(meta.get('model_sample_rate', 48000)),
                speaker_id=int(meta.get('speaker_id', 0)),
                frame_samples_48k=int(meta.get('frame_samples', 512)),
                block_ms=float(meta.get('block_ms', 80.0)),
                left_context_ms=float(meta.get('left_context_ms', 320.0)),
                right_lookahead_ms=float(meta.get('right_lookahead_ms', 20.0)),
                crossfade_ms=float(meta.get('crossfade_ms', 10.0)),
                device_id=self.device_id,
                precision=str(meta.get('precision', 'fp16')),
            )
            self.state = WorkerState.WARMING_UP
            self.pipeline = RvcV2CudaPipeline(cfg)
            self.state = WorkerState.READY
            self.last_error = ErrorCode.OK
            self.last_error_detail = ''
            return MsgType.READY, {
                'state': self.state.value,
                'backend': cfg.backend,
                'model_sample_rate': cfg.model_sample_rate,
                'frame_samples': cfg.frame_samples_48k,
                'latency_budget_ms': self.pipeline.latency_budget_ms(),
            }, b''
        except CudaWorkerError as exc:
            self.pipeline = None
            if exc.code in (ErrorCode.UNSUPPORTED_GPU, ErrorCode.CUDA_UNAVAILABLE):
                self.state = WorkerState.UNSUPPORTED_GPU
            elif exc.code in (ErrorCode.MODEL_MISSING, ErrorCode.MODEL_INVALID, ErrorCode.EXPERIMENTAL_BACKEND):
                self.state = WorkerState.MODEL_MISSING
            else:
                self.state = WorkerState.FAILED
            self.last_error = exc.code
            self.last_error_detail = exc.detail
            return MsgType.ERROR, {
                'code': exc.code.value,
                'state': self.state.value,
                'detail': exc.detail,
            }, b''
        except Exception as exc:
            self.pipeline = None
            self.state = WorkerState.FAILED
            self.last_error = ErrorCode.INFERENCE_FAILED
            self.last_error_detail = str(exc)
            return MsgType.ERROR, {
                'code': ErrorCode.INFERENCE_FAILED.value,
                'state': self.state.value,
                'detail': str(exc),
            }, b''

    def _handle_audio_in(self, frame: Frame) -> tuple[MsgType, dict[str, Any], bytes]:
        if self.state != WorkerState.READY or self.pipeline is None:
            return MsgType.ERROR, {
                'code': (self.last_error if self.last_error != ErrorCode.OK else ErrorCode.NOT_READY).value,
                'state': self.state.value,
                'detail': self.last_error_detail or f'Worker not ready (state={self.state.value})',
            }, b''

        gen_id = int(frame.meta.get('generation_id', 0))
        seq_id = int(frame.meta.get('seq_id', 0))
        sample_count = int(frame.meta.get('sample_count', 0))
        pcm_format = str(frame.meta.get('pcm_format', 's16le'))

        if sample_count != self.pipeline.cfg.frame_samples_48k:
            return MsgType.ERROR, {
                'code': ErrorCode.SAMPLE_COUNT_MISMATCH.value,
                'state': self.state.value,
                'detail': f'Expected {self.pipeline.cfg.frame_samples_48k} samples, got {sample_count}',
            }, b''

        expected_bytes = sample_count * (2 if pcm_format == 's16le' else 4)
        if len(frame.pcm) != expected_bytes:
            return MsgType.ERROR, {
                'code': ErrorCode.SAMPLE_COUNT_MISMATCH.value,
                'state': self.state.value,
                'detail': f'Expected {expected_bytes} PCM bytes ({pcm_format}), got {len(frame.pcm)}',
            }, b''

        if gen_id < self.generation_id or seq_id <= 0:
            return MsgType.ERROR, {'code':ErrorCode.PROTOCOL_ERROR.value, 'detail':'Obsolete audio generation or sequence'}, b''
        if gen_id != self.generation_id or seq_id != self.last_seq + 1:
            self.generation_id = gen_id
            self.pipeline.reset()

        self.last_seq = seq_id
        if pcm_format == 's16le':
            hop_f32 = np.frombuffer(frame.pcm, dtype='<i2').astype(np.float32) / 32768.0
        else:
            hop_f32 = np.frombuffer(frame.pcm, dtype='<f4').copy()

        try:
            out_f32, infer_ms = self.pipeline.process_hop_48k(
                hop_f32,
                pitch_semitones=float(frame.meta.get('pitch_semitones', 0.0)),
                index_rate=float(frame.meta.get('index_rate', 0.0)),
                protect=float(frame.meta.get('protect', 0.33)),
                mix=float(frame.meta.get('mix', 1.0)),
            )
            if pcm_format == 's16le':
                out_bytes = np.clip(np.rint(out_f32 * 32768.0), -32768, 32767).astype('<i2').tobytes()
            else:
                out_bytes = out_f32.astype('<f4').tobytes()
            # Never launch nvidia-smi in the real-time worker loop.
            vram_used = self.pipeline.device_info.vram_used_mb
            return MsgType.AUDIO_OUT, {
                'generation_id': gen_id,
                'seq_id': seq_id,
                'sample_count': sample_count,
                'pcm_format': pcm_format,
                'infer_ms': round(infer_ms, 3),
                'vram_used_mb': vram_used,
                'state': self.state.value,
            }, out_bytes
        except CudaWorkerError as exc:
            self.state = WorkerState.FAILED
            self.last_error = exc.code
            self.last_error_detail = exc.detail
            return MsgType.ERROR, {
                'code': exc.code.value,
                'state': self.state.value,
                'detail': exc.detail,
            }, b''
        except Exception as exc:
            self.state = WorkerState.FAILED
            self.last_error = ErrorCode.INFERENCE_FAILED
            self.last_error_detail = str(exc)
            return MsgType.ERROR, {
                'code': ErrorCode.INFERENCE_FAILED.value,
                'state': self.state.value,
                'detail': str(exc),
            }, b''


def serve_forever(sock_path: Path, device_id: int = 0) -> int:
    sock_path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    directory = sock_path.parent
    if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise PermissionError('Use a private socket directory owned by this user')
    if sock_path.exists() or sock_path.is_symlink():
        raise FileExistsError(f'RVC socket already exists: {sock_path}')

    server = VcWorkerServer(device_id=device_id)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(2)
    print(
        f'[vc_worker_cuda] Listening on {sock_path} '
        f'(state={server.state.value}, error={server.last_error.value})',
        flush=True,
    )

    stop = False
    conn = None

    def _sig(*_):
        nonlocal stop
        stop = True
        try:
            srv.close()
            if conn is not None:
                conn.close()
        except OSError:
            pass

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    while not stop:
        try:
            conn, _ = srv.accept()
        except OSError:
            break
        # A client must never inherit another session's queued speech.
        server.generation_id = 0
        server.last_seq = 0
        server.pipeline = None
        if server.device_info is not None:
            server.state = WorkerState.UNINITIALIZED
        with conn:
            while not stop:
                try:
                    frame = recv_frame(conn)
                    reply_type, reply_meta, reply_pcm = server.handle_frame(frame)
                    send_frame(conn, reply_type, reply_meta, reply_pcm)
                except ProtocolError as exc:
                    try:
                        send_frame(
                            conn,
                            MsgType.ERROR,
                            {'code': exc.code.value, 'state': server.state.value, 'detail': exc.message},
                        )
                    except OSError:
                        pass
                    break
                except (OSError, ValueError, TypeError, OverflowError):
                    break
        server.pipeline = None

    if sock_path.exists():
        sock_path.unlink()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='PipeDown VoiceRig RVC v2 CUDA FP16 Worker')
    ap.add_argument('--socket', type=Path, default=DEFAULT_SOCK_PATH, help='Unix domain socket path')
    ap.add_argument('--device', type=int, default=0, help='CUDA device index (default: 0)')
    args = ap.parse_args()
    if args.device != 0:
        ap.error('This worker requires CUDA device 0')
    return serve_forever(args.socket, device_id=args.device)


if __name__ == '__main__':
    sys.exit(main())
