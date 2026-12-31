"""Bounded, non-blocking asynchronous client bridge for the CUDA VC worker.

Designed so `Session.run()` NEVER blocks on IPC or GPU inference:
- `process_block()` only performs O(1) validation, queue operations, and ring pops.
- A dedicated daemon I/O thread manages the Unix socket, protocol v2 framing,
  capability handshake, model load/readiness, RESET commands, and stall detection.
- Strict fail-closed invariant: when `replace_voice=True` (voice replacement or
  censor mode), unconverted dry speech is NEVER transmitted if the worker is
  disconnected, loading, failed, unsupported, stalled, or underrunning; exact
  silence (`bytes(frame_bytes)`) is emitted instead and worker state is exposed.
"""
from __future__ import annotations

import collections
import socket
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .vc_protocol import (
    ErrorCode,
    Frame,
    MsgType,
    ProtocolError,
    SUPPORTED_FRAME_SIZES,
    SUPPORTED_SAMPLE_RATE,
    WorkerState,
    recv_frame,
    send_frame,
)


@dataclass(slots=True)
class BridgeStats:
    state: WorkerState = WorkerState.DISCONNECTED
    last_error: ErrorCode = ErrorCode.OK
    last_error_detail: str = ''
    generation_id: int = 0
    submitted_blocks: int = 0
    completed_blocks: int = 0
    fail_closed_blocks: int = 0
    underrun_blocks: int = 0
    saturation_drops: int = 0
    obsolete_gen_drops: int = 0
    delayed_reply_drops: int = 0
    sample_mismatch_drops: int = 0
    stall_count: int = 0
    disconnect_count: int = 0
    reset_count: int = 0
    last_infer_ms: float = 0.0
    last_rtt_ms: float = 0.0
    vram_used_mb: float = 0.0


@dataclass(slots=True)
class _OutItem:
    generation_id: int
    seq_id: int
    pcm: bytes
    pitch_semitones: float
    index_rate: float
    protect: float
    mix: float
    sent_mono: float


@dataclass(slots=True)
class _InItem:
    generation_id: int
    seq_id: int
    pcm: bytes
    infer_ms: float
    vram_used_mb: float
    recv_mono: float
    sent_mono: float


class AsyncVcBridge:
    """Non-blocking bounded async bridge between PipeDown's audio thread and vc_worker_cuda."""

    def __init__(
        self,
        sock_path: Path | str,
        *,
        frame_samples: int = 512,
        max_outbound: int = 4,
        max_inbound: int = 8,
        max_reply_age_ms: float = 250.0,
        stall_timeout_s: float = 0.30,
        connect_retry_s: float = 0.50,
        model_config: dict[str, Any] | None = None,
    ):
        if frame_samples not in SUPPORTED_FRAME_SIZES:
            raise ValueError(f'Unsupported frame_samples={frame_samples}; expected one of {SUPPORTED_FRAME_SIZES}')
        self.sock_path = Path(sock_path)
        self.frame_samples = int(frame_samples)
        self.frame_bytes = self.frame_samples * 2  # 48 kHz mono s16le
        self.max_outbound = max(1, int(max_outbound))
        self.max_inbound = max(1, int(max_inbound))
        self.max_reply_age_ms = float(max_reply_age_ms)
        self.stall_timeout_s = float(stall_timeout_s)
        self.connect_retry_s = float(connect_retry_s)
        self._model_config = dict(model_config) if model_config else None

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()

        self._generation_id = 1
        self._next_seq_id = 1
        self._last_emitted_seq = 0
        self._active_profile_id = ''
        self._was_muted_or_enrolling = False

        self._outbound: collections.deque[_OutItem] = collections.deque()
        self._inbound: collections.deque[_InItem] = collections.deque()
        self._pending_reset: tuple[int, str] | None = None
        self._pending_model_load: dict[str, Any] | None = dict(model_config) if model_config else None
        self._inflight_sent: dict[tuple[int, int], float] = {}

        self._capabilities: dict[str, Any] = {}
        self._latency_budget: dict[str, Any] = {}
        self._stats = BridgeStats(state=WorkerState.DISCONNECTED, generation_id=self._generation_id)

        self._sock: socket.socket | None = None
        self._next_reconnect_mono = 0.0
        self._io_thread: threading.Thread | None = None
        self._silence = bytes(self.frame_bytes)

    def start(self) -> None:
        if self._io_thread is not None and self._io_thread.is_alive():
            return
        self._stop.clear()
        self._io_thread = threading.Thread(target=self._io_loop, name='PipeDown-VC-Bridge', daemon=True)
        self._io_thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._close_socket()
        if self._io_thread is not None:
            self._io_thread.join(timeout=2.0)
            self._io_thread = None

    def configure_model(self, model_config: dict[str, Any]) -> None:
        """Schedule a model load/switch on the worker and invalidate any pending speech."""
        with self._lock:
            self._model_config = dict(model_config)
            self._pending_model_load = dict(model_config)
            self._stats.state = WorkerState.LOADING
            self._invalidate_locked(reason='profile_change')
        self._wake.set()

    def reset(self, reason: str = 'manual') -> int:
        """Immediately invalidate pending speech and schedule a worker RESET. Non-blocking."""
        with self._lock:
            gen = self._invalidate_locked(reason=reason)
        self._wake.set()
        return gen

    def _invalidate_locked(self, reason: str) -> int:
        self._generation_id += 1
        self._next_seq_id = 1
        self._last_emitted_seq = 0
        self._outbound.clear()
        self._inbound.clear()
        self._inflight_sent.clear()
        self._pending_reset = (self._generation_id, reason)
        self._stats.generation_id = self._generation_id
        self._stats.reset_count += 1
        return self._generation_id

    def stats(self) -> BridgeStats:
        with self._lock:
            return replace(self._stats)

    def capabilities(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._capabilities)

    def latency_budget(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._latency_budget)

    def process_block(
        self,
        pcm_s16le: bytes,
        *,
        replace_voice: bool = True,
        pitch_semitones: float = 0.0,
        index_rate: float = 0.0,
        protect: float = 0.33,
        mix: float = 1.0,
        muted: bool = False,
        enrolling: bool = False,
        profile_id: str = '',
    ) -> bytes:
        """Non-blocking audio-thread entry point called once per 480- or 512-sample hop.

        Never blocks on network I/O or inference.
        When `replace_voice=True`, never returns unconverted dry speech on error,
        disconnect, stall, loading, or underrun — returns exact silence instead.
        """
        now = time.monotonic()

        # 1. Strict sample-count validation
        if len(pcm_s16le) != self.frame_bytes:
            with self._lock:
                self._stats.sample_mismatch_drops += 1
                self._stats.last_error = ErrorCode.SAMPLE_COUNT_MISMATCH
                self._stats.last_error_detail = (
                    f'Expected {self.frame_bytes} bytes ({self.frame_samples} samples), got {len(pcm_s16le)} bytes'
                )
                if replace_voice:
                    self._stats.fail_closed_blocks += 1
            return self._silence if replace_voice else pcm_s16le

        with self._lock:
            # 2. Privacy / profile invalidation
            if muted or enrolling:
                if not self._was_muted_or_enrolling:
                    self._invalidate_locked(reason='enroll' if enrolling else 'mute')
                    self._was_muted_or_enrolling = True
                    self._wake.set()
                return self._silence
            self._was_muted_or_enrolling = False

            if profile_id and self._active_profile_id and profile_id != self._active_profile_id:
                self._invalidate_locked(reason='profile_change')
                self._wake.set()
            if profile_id:
                self._active_profile_id = profile_id

            # 3. Stall watchdog check on audio thread (O(1))
            if self._inflight_sent and self._stats.state == WorkerState.READY:
                oldest = min(self._inflight_sent.values())
                if (now - oldest) > self.stall_timeout_s:
                    self._stats.state = WorkerState.STALLED
                    self._stats.last_error = ErrorCode.STALLED
                    self._stats.last_error_detail = (
                        f'Worker inference stalled for {(now - oldest) * 1000:.1f} ms '
                        f'(limit {self.stall_timeout_s * 1000:.0f} ms)'
                    )
                    self._stats.stall_count += 1
                    self._invalidate_locked(reason='stall_recovery')
                    # Reader is already bounded by its socket timeout.
            state = self._stats.state

            # 4. If worker is not READY, fail closed immediately in replace mode
            if state != WorkerState.READY:
                if replace_voice:
                    self._stats.fail_closed_blocks += 1
                    return self._silence
                return pcm_s16le

            # 5. Enqueue current hop into bounded outbound queue (drop oldest on saturation)
            if len(self._outbound) >= self.max_outbound:
                self._outbound.popleft()
                self._stats.saturation_drops += 1
                self._stats.last_error = ErrorCode.QUEUE_SATURATED
                self._stats.last_error_detail = f'Outbound queue saturated ({self.max_outbound} hops)'

            seq = self._next_seq_id
            self._next_seq_id += 1
            self._outbound.append(
                _OutItem(
                    generation_id=self._generation_id,
                    seq_id=seq,
                    pcm=pcm_s16le,
                    pitch_semitones=float(pitch_semitones),
                    index_rate=float(index_rate),
                    protect=float(protect),
                    mix=float(mix),
                    sent_mono=now,
                )
            )
            self._stats.submitted_blocks += 1
            self._wake.set()

            # 6. Drain inbound replies, dropping obsolete generations and stale/delayed frames
            valid_out: _InItem | None = None
            while self._inbound:
                cand = self._inbound.popleft()
                if cand.generation_id != self._generation_id:
                    self._stats.obsolete_gen_drops += 1
                    continue
                if cand.seq_id <= self._last_emitted_seq:
                    self._stats.delayed_reply_drops += 1
                    continue
                age_ms = (now - cand.sent_mono) * 1000.0
                if age_ms > self.max_reply_age_ms:
                    self._stats.delayed_reply_drops += 1
                    continue
                if len(cand.pcm) != self.frame_bytes:
                    self._stats.sample_mismatch_drops += 1
                    continue
                valid_out = cand
                break

            if valid_out is not None:
                self._last_emitted_seq = valid_out.seq_id
                self._stats.completed_blocks += 1
                if valid_out.infer_ms > 0:
                    self._stats.last_infer_ms = valid_out.infer_ms
                self._stats.last_rtt_ms = (valid_out.recv_mono - valid_out.sent_mono) * 1000.0
                self._stats.vram_used_mb = valid_out.vram_used_mb
                return valid_out.pcm

            # 7. Underrun (worker warming/pipelining or slow) -> fail closed in replace mode
            self._stats.underrun_blocks += 1
            if replace_voice:
                self._stats.fail_closed_blocks += 1
                return self._silence
            return pcm_s16le

    # --- Background I/O thread ---

    def _close_socket(self) -> None:
        with self._lock:
            s = self._sock
            self._sock = None
            self._invalidate_locked('disconnect')
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                s.close()
            except OSError:
                pass

    def _connect_and_handshake(self) -> bool:
        if not self.sock_path.exists():
            with self._lock:
                if self._stats.state not in (WorkerState.UNSUPPORTED_GPU, WorkerState.MODEL_MISSING):
                    self._stats.state = WorkerState.DISCONNECTED
                    self._stats.last_error = ErrorCode.DISCONNECTED
                    self._stats.last_error_detail = f'Socket not found: {self.sock_path}'
            return False

        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(min(1.0, max(0.2, self.stall_timeout_s)))
        try:
            s.connect(str(self.sock_path))
            send_frame(
                s,
                MsgType.HELLO,
                {
                    'client': 'pipedown_voicerig_bridge',
                    'sample_rate': SUPPORTED_SAMPLE_RATE,
                    'frame_samples': self.frame_samples,
                },
            )
            cap = recv_frame(s)
            if cap.msg_type == MsgType.ERROR:
                self._apply_error_frame(cap)
                s.close()
                return False
            if cap.msg_type != MsgType.CAPABILITIES:
                raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Expected CAPABILITIES, got {cap.msg_type}')

            with self._lock:
                if self._stop.is_set():
                    s.close()
                    return False
                self._capabilities = dict(cap.meta)
                self._sock = s
                worker_state = WorkerState(cap.meta.get('state', WorkerState.UNINITIALIZED.value))
                self._stats.state = WorkerState.LOADING if self._model_config and worker_state == WorkerState.READY else worker_state
                if worker_state in (WorkerState.UNSUPPORTED_GPU, WorkerState.FAILED):
                    self._stats.last_error = ErrorCode(cap.meta.get('error_code', ErrorCode.UNSUPPORTED_GPU.value))
                    self._stats.last_error_detail = str(cap.meta.get('error_detail', 'GPU unsupported'))
                elif worker_state == WorkerState.READY:
                    self._stats.last_error = ErrorCode.OK
                    self._stats.last_error_detail = ''
                    self._latency_budget = dict(cap.meta.get('latency_budget_ms', {}))

            # If a model config was pre-configured, load it now
            with self._lock:
                load_cfg = self._pending_model_load or (
                    dict(self._model_config) if self._model_config else None
                )
                self._pending_model_load = None

            if load_cfg is not None and self._stats.state != WorkerState.UNSUPPORTED_GPU:
                self._send_load_model(s, load_cfg)
            return True
        except (OSError, ProtocolError, ValueError) as exc:
            try:
                s.close()
            except OSError:
                pass
            with self._lock:
                if self._sock is s:
                    self._sock = None
                self._stats.state = WorkerState.DISCONNECTED
                self._stats.disconnect_count += 1
                self._stats.last_error = exc.code if isinstance(exc, ProtocolError) else ErrorCode.DISCONNECTED
                self._stats.last_error_detail = str(exc)
            return False

    def _send_load_model(self, s: socket.socket, cfg: dict[str, Any]) -> None:
        with self._lock:
            self._stats.state = WorkerState.LOADING
        prev_timeout = s.gettimeout()
        s.settimeout(max(60.0, self.stall_timeout_s * 4.0))
        try:
            send_frame(s, MsgType.LOAD_MODEL, cfg)
            reply = recv_frame(s)
            if reply.msg_type == MsgType.READY:
                if int(reply.meta.get('frame_samples',0)) != self.frame_samples or reply.meta.get('backend') != cfg.get('backend'):
                    raise ProtocolError(ErrorCode.PROTOCOL_ERROR, 'Model or frame size mismatch')
                with self._lock:
                    self._stats.state = WorkerState.READY
                    self._stats.last_error = ErrorCode.OK
                    self._stats.last_error_detail = ''
                    self._latency_budget = dict(reply.meta.get('latency_budget_ms', {}))
            elif reply.msg_type == MsgType.ERROR:
                self._apply_error_frame(reply)
            else:
                raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Unexpected reply to LOAD_MODEL: {reply.msg_type}')
        finally:
            s.settimeout(prev_timeout)

    def _apply_error_frame(self, frame: Frame) -> None:
        code_str = str(frame.meta.get('code', ErrorCode.INFERENCE_FAILED.value))
        try:
            code = ErrorCode(code_str)
        except ValueError:
            code = ErrorCode.INFERENCE_FAILED
        state_str = str(frame.meta.get('state', ''))
        if state_str in {w.value for w in WorkerState}:
            new_state = WorkerState(state_str)
        elif code in (ErrorCode.UNSUPPORTED_GPU, ErrorCode.CUDA_UNAVAILABLE):
            new_state = WorkerState.UNSUPPORTED_GPU
        elif code in (ErrorCode.MODEL_MISSING, ErrorCode.MODEL_INVALID):
            new_state = WorkerState.MODEL_MISSING
        else:
            new_state = WorkerState.FAILED
        with self._lock:
            self._stats.state = new_state
            self._stats.last_error = code
            self._stats.last_error_detail = str(frame.meta.get('detail', ''))

    def _io_loop(self) -> None:
        while not self._stop.is_set():
            if self._sock is None:
                wait_s = self._next_reconnect_mono - time.monotonic()
                if wait_s > 0:
                    self._stop.wait(min(wait_s, 0.05))
                    continue
                if not self._connect_and_handshake():
                    self._next_reconnect_mono = time.monotonic() + self.connect_retry_s
                    continue

            s = self._sock
            if s is None:
                continue

            # Check pending RESET, LOAD_MODEL, or AUDIO_IN
            reset_req: tuple[int, str] | None = None
            load_cfg: dict[str, Any] | None = None
            out_item: _OutItem | None = None
            with self._lock:
                if self._pending_reset is not None:
                    reset_req = self._pending_reset
                    self._pending_reset = None
                elif self._pending_model_load is not None:
                    load_cfg = self._pending_model_load
                    self._pending_model_load = None
                elif self._outbound:
                    out_item = self._outbound.popleft()

            try:
                if reset_req is not None:
                    gen_id, reason = reset_req
                    send_frame(s, MsgType.RESET, {'generation_id': gen_id, 'reason': reason})
                    ack = recv_frame(s)
                    if ack.msg_type == MsgType.ERROR:
                        self._apply_error_frame(ack)
                    elif ack.msg_type != MsgType.RESET_ACK:
                        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Expected RESET_ACK, got {ack.msg_type}')
                    continue

                if load_cfg is not None:
                    self._send_load_model(s, load_cfg)
                    continue

                if out_item is None:
                    self._wake.wait(0.02)
                    self._wake.clear()
                    continue

                with self._lock:
                    if out_item.generation_id != self._generation_id:
                        self._stats.obsolete_gen_drops += 1
                        continue
                    self._inflight_sent[(out_item.generation_id, out_item.seq_id)] = out_item.sent_mono

                s.settimeout(self.stall_timeout_s)
                send_frame(
                    s,
                    MsgType.AUDIO_IN,
                    {
                        'generation_id': out_item.generation_id,
                        'seq_id': out_item.seq_id,
                        'sample_count': self.frame_samples,
                        'pcm_format': 's16le',
                        'pitch_semitones': out_item.pitch_semitones,
                        'index_rate': out_item.index_rate,
                        'protect': out_item.protect,
                        'mix': out_item.mix,
                    },
                    pcm=out_item.pcm,
                )
                reply = recv_frame(s)
                recv_mono = time.monotonic()

                with self._lock:
                    self._inflight_sent.pop((out_item.generation_id, out_item.seq_id), None)

                if reply.msg_type == MsgType.ERROR:
                    self._apply_error_frame(reply)
                    continue
                if reply.msg_type != MsgType.AUDIO_OUT:
                    raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Unexpected reply {reply.msg_type}')

                rep_gen = int(reply.meta.get('generation_id', 0))
                rep_seq = int(reply.meta.get('seq_id', 0))
                rep_samples = int(reply.meta.get('sample_count', 0))

                with self._lock:
                    if rep_samples != self.frame_samples or len(reply.pcm) != self.frame_bytes:
                        self._stats.sample_mismatch_drops += 1
                        self._stats.last_error = ErrorCode.SAMPLE_COUNT_MISMATCH
                        self._stats.last_error_detail = (
                            f'Reply sample mismatch: meta={rep_samples}, bytes={len(reply.pcm)}'
                        )
                        continue
                    if rep_gen != self._generation_id or rep_gen != out_item.generation_id or rep_seq != out_item.seq_id:
                        self._stats.obsolete_gen_drops += 1
                        continue
                    if len(self._inbound) >= self.max_inbound:
                        self._inbound.popleft()
                        self._stats.delayed_reply_drops += 1
                    self._inbound.append(
                        _InItem(
                            generation_id=rep_gen,
                            seq_id=rep_seq,
                            pcm=reply.pcm,
                            infer_ms=float(reply.meta.get('infer_ms', 0.0)),
                            vram_used_mb=float(reply.meta.get('vram_used_mb', 0.0)),
                            recv_mono=recv_mono,
                            sent_mono=out_item.sent_mono,
                        )
                    )
            except socket.timeout:
                with self._lock:
                    self._stats.state = WorkerState.STALLED
                    self._stats.last_error = ErrorCode.STALLED
                    self._stats.last_error_detail = (
                        f'Worker timed out after {self.stall_timeout_s * 1000:.0f} ms'
                    )
                    self._stats.stall_count += 1
                self._next_reconnect_mono = time.monotonic() + self.connect_retry_s
                self._close_socket()
            except (OSError, ProtocolError, ValueError, TypeError) as exc:
                with self._lock:
                    if self._stats.state != WorkerState.STALLED:
                        self._stats.state = WorkerState.DISCONNECTED
                        self._stats.disconnect_count += 1
                        self._stats.last_error = (
                            exc.code if isinstance(exc, ProtocolError) else ErrorCode.DISCONNECTED
                        )
                        self._stats.last_error_detail = str(exc)
                self._next_reconnect_mono = time.monotonic() + self.connect_retry_s
                self._close_socket()
