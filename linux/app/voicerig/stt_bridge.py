"""Bounded, non-blocking asynchronous client bridge for PipeDown VoiceRig CPU STT.

Runs inside the PipeDown audio/Studio process with ZERO SciPy dependency
(all 48 kHz -> 16 kHz anti-aliased resampling lives inside the isolated STT
worker venv).

Public API:
    bridge = SttBridge(sock_path=...)
    bridge.start()
    res = bridge.submit(pcm_s16le, generation, first_sample)
    events = bridge.poll()
    bridge.reset(new_generation)
    bridge.close()

Hard guarantees:
  - `submit()` NEVER waits on a socket, inference, logging, or disk.
  - Bounded outbound & inbound queues; returns explicit `DROPPED_OVERFLOW` on
    saturation instead of growing unboundedly.
  - Private per-user Unix socket under `XDG_RUNTIME_DIR` (`0o700` dir, `0o600` sock).
  - Ignores late events from obsolete generations and flushes state on mute,
    enrollment, profile change, reconnect, or sample-index discontinuity.
  - Stores NO audio or transcripts on disk.
"""
from __future__ import annotations

import collections
import enum
import json
import os
import socket
import struct
import threading
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

STT_MAGIC = b'VRST'
STT_PROTOCOL_VERSION = 1
STT_HEADER_STRUCT = struct.Struct('<4sBBHII')
STT_HEADER_SIZE = STT_HEADER_STRUCT.size  # 16 bytes

STT_MAX_JSON_BYTES = 64 * 1024
STT_MAX_PCM_BYTES = 16 * 1024  # Plenty for 480 or 512 s16le hops (960 / 1024 bytes)
STT_SAMPLE_RATE = 48000
STT_SUPPORTED_HOPS = (480, 512)


class SttMsgType(enum.IntEnum):
    HELLO = 1
    CAPABILITIES = 2
    AUDIO_HOP = 3
    RESET = 4
    RESET_ACK = 5
    EVENT = 6
    PING = 7
    PONG = 8
    ERROR = 9


class SttWorkerState(str, enum.Enum):
    DISABLED = 'disabled'
    DISCONNECTED = 'disconnected'
    CONNECTING = 'connecting'
    READY = 'ready'
    MODEL_MISSING = 'model_missing'
    HUNG = 'hung'
    FAILED = 'failed'


class SubmitStatus(str, enum.Enum):
    ACCEPTED = 'accepted'
    DROPPED_OVERFLOW = 'dropped_overflow'
    DROPPED_NOT_READY = 'dropped_not_ready'
    DROPPED_STALE_GENERATION = 'dropped_stale_generation'
    INVALID_FRAME = 'invalid_frame'


class SttProtocolError(ValueError):
    """Raised on invalid magic, version, bounds, or malformed JSON in STT frames."""


@dataclass(slots=True)
class SttFrame:
    msg_type: SttMsgType
    meta: dict[str, Any]
    pcm: bytes = b''
    flags: int = 0


def default_stt_socket_path() -> Path:
    base = Path(os.getenv('XDG_RUNTIME_DIR') or f'/tmp/pipedown-uid-{os.getuid()}')
    return base / 'pipedown-voicerig' / 'stt_cpu.sock'


def encode_stt_frame(
    msg_type: SttMsgType,
    meta: dict[str, Any] | None = None,
    pcm: bytes = b'',
    flags: int = 0,
) -> bytes:
    json_bytes = json.dumps(meta or {}, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(json_bytes) > STT_MAX_JSON_BYTES:
        raise SttProtocolError(f'STT JSON payload too large: {len(json_bytes)} bytes')
    if len(pcm) > STT_MAX_PCM_BYTES:
        raise SttProtocolError(f'STT PCM payload too large: {len(pcm)} bytes')
    hdr = STT_HEADER_STRUCT.pack(
        STT_MAGIC,
        STT_PROTOCOL_VERSION,
        int(msg_type),
        int(flags) & 0xFFFF,
        len(json_bytes),
        len(pcm),
    )
    return hdr + json_bytes + pcm


def recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b''
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:], n - got)
        if r == 0:
            raise ConnectionResetError(f'STT peer closed stream after {got}/{n} bytes')
        got += r
    return bytes(buf)


def recv_stt_frame(sock: socket.socket) -> SttFrame:
    raw_hdr = recv_exact(sock, STT_HEADER_SIZE)
    magic, version, raw_type, flags, json_len, pcm_len = STT_HEADER_STRUCT.unpack(raw_hdr)
    if magic != STT_MAGIC:
        raise SttProtocolError(f'Invalid STT magic: {magic!r}')
    if version != STT_PROTOCOL_VERSION:
        raise SttProtocolError(f'Unsupported STT protocol version: {version}')
    try:
        msg_type = SttMsgType(raw_type)
    except ValueError as exc:
        raise SttProtocolError(f'Unknown STT message type: {raw_type}') from exc
    if json_len > STT_MAX_JSON_BYTES:
        raise SttProtocolError(f'STT JSON length {json_len} exceeds limit {STT_MAX_JSON_BYTES}')
    if pcm_len > STT_MAX_PCM_BYTES:
        raise SttProtocolError(f'STT PCM length {pcm_len} exceeds limit {STT_MAX_PCM_BYTES}')
    json_bytes = recv_exact(sock, json_len)
    pcm_bytes = recv_exact(sock, pcm_len)
    try:
        meta = json.loads(json_bytes.decode('utf-8')) if json_len else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SttProtocolError(f'Invalid STT JSON metadata: {exc}') from exc
    if not isinstance(meta, dict):
        raise SttProtocolError('STT frame metadata must be a JSON object')
    return SttFrame(msg_type=msg_type, meta=meta, pcm=pcm_bytes, flags=flags)


def send_stt_frame(
    sock: socket.socket,
    msg_type: SttMsgType,
    meta: dict[str, Any] | None = None,
    pcm: bytes = b'',
    flags: int = 0,
) -> None:
    sock.sendall(encode_stt_frame(msg_type, meta, pcm, flags))


@dataclass(slots=True)
class SubmitResult:
    status: SubmitStatus
    generation: int
    first_sample: int
    sample_count: int
    discontinuity: bool = False
    queue_depth: int = 0


@dataclass(slots=True)
class SttEvent:
    event_type: str  # 'partial' | 'final' | 'reset'
    utterance_id: int
    generation: int
    revision: int
    text: str
    start_sample: int | None
    end_sample: int | None
    words: list[dict[str, Any]] | None
    emitted_mono_ns: int
    reason: str = ''


@dataclass(slots=True)
class SttHealth:
    state: SttWorkerState = SttWorkerState.DISCONNECTED
    model_ready: bool = False
    model_id: str = ''
    last_error: str = ''
    generation: int = 0
    queue_depth: int = 0
    queue_drops: int = 0
    discontinuity_count: int = 0
    late_event_drops: int = 0
    disconnect_count: int = 0
    hang_count: int = 0
    total_samples_submitted: int = 0


@dataclass(slots=True)
class _QueuedHop:
    generation: int
    first_sample: int
    sample_count: int
    pcm: bytes


class SttBridge:
    """Bounded background Unix-socket client for PipeDown's local CPU STT worker."""

    def __init__(
        self,
        sock_path: Path | str | None = None,
        *,
        max_outbound_hops: int = 16,
        max_inflight_hops: int = 4,
        max_inbound_events: int = 64,
        hang_timeout_s: float = 0.50,
        ping_interval_s: float = 0.25,
        connect_retry_s: float = 0.40,
    ):
        self.sock_path = Path(sock_path) if sock_path is not None else default_stt_socket_path()
        self.max_outbound_hops = max(1, int(max_outbound_hops))
        self.max_inflight_hops = max(1, int(max_inflight_hops))
        self.max_inbound_events = max(1, int(max_inbound_events))
        self.hang_timeout_s = float(hang_timeout_s)
        self.ping_interval_s = float(ping_interval_s)
        self.connect_retry_s = float(connect_retry_s)

        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()

        self._generation = 0
        self._expected_next_sample: int | None = None
        self._outbound: collections.deque[_QueuedHop] = collections.deque()
        self._inbound: collections.deque[SttEvent] = collections.deque()
        self._pending_reset: tuple[int, str] | None = None

        self._health = SttHealth(state=SttWorkerState.DISCONNECTED)
        self._capabilities: dict[str, Any] = {}
        self._sock: socket.socket | None = None
        self._next_reconnect_mono = 0.0
        self._last_rx_mono = 0.0
        self._last_ping_mono = 0.0
        self._awaiting_activity_since: float | None = None
        self._inflight_hops = 0

        self._tx_thread: threading.Thread | None = None
        self._rx_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._tx_thread is not None and self._tx_thread.is_alive():
            return
        self._stop.clear()
        self._tx_thread = threading.Thread(target=self._io_loop, name='PipeDown-STT-Bridge', daemon=True)
        self._tx_thread.start()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._close_socket()
        if self._tx_thread is not None:
            self._tx_thread.join(timeout=2.0)
            self._tx_thread = None

    def health(self) -> SttHealth:
        with self._lock:
            self._health.queue_depth = len(self._outbound)
            return replace(self._health)

    def capabilities(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._capabilities)

    def reset(self, generation: int, reason: str = 'manual') -> None:
        """Flush stale audio/events and schedule a worker reset for `generation`. Non-blocking."""
        gen = int(generation)
        with self._lock:
            self._reset_locked(gen, reason)
        self._wake.set()

    def _reset_locked(self, generation: int, reason: str) -> None:
        self._generation = generation
        self._expected_next_sample = None
        self._outbound.clear()
        self._inbound.clear()
        self._pending_reset = (generation, reason)
        self._inflight_hops = 0
        self._health.generation = generation
        self._health.queue_depth = 0

    def submit(self, pcm_s16le: bytes, generation: int, first_sample: int) -> SubmitResult:
        """Submit one 48 kHz mono s16le hop (480 or 512 samples). Strictly non-blocking."""
        n_bytes = len(pcm_s16le)
        if n_bytes % 2 != 0:
            return SubmitResult(SubmitStatus.INVALID_FRAME, generation, first_sample, 0)
        sample_count = n_bytes // 2
        if sample_count not in STT_SUPPORTED_HOPS:
            return SubmitResult(SubmitStatus.INVALID_FRAME, generation, first_sample, sample_count)

        gen = int(generation)
        first = int(first_sample)
        discontinuity = False

        with self._lock:
            if gen < self._generation:
                return SubmitResult(
                    SubmitStatus.DROPPED_STALE_GENERATION,
                    gen,
                    first,
                    sample_count,
                    queue_depth=len(self._outbound),
                )

            if gen > self._generation:
                self._reset_locked(gen, 'generation_change')

            if self._expected_next_sample is not None and first != self._expected_next_sample:
                discontinuity = True
                self._health.discontinuity_count += 1
                self._outbound.clear()
                self._inbound.clear()
                self._pending_reset = (self._generation, 'discontinuity')

            self._expected_next_sample = first + sample_count

            if self._health.state != SttWorkerState.READY or not self._health.model_ready:
                return SubmitResult(
                    SubmitStatus.DROPPED_NOT_READY,
                    self._generation,
                    first,
                    sample_count,
                    discontinuity=discontinuity,
                    queue_depth=len(self._outbound),
                )

            if len(self._outbound) >= self.max_outbound_hops:
                self._health.queue_drops += 1
                return SubmitResult(
                    SubmitStatus.DROPPED_OVERFLOW,
                    self._generation,
                    first,
                    sample_count,
                    discontinuity=discontinuity,
                    queue_depth=len(self._outbound),
                )

            self._outbound.append(_QueuedHop(self._generation, first, sample_count, pcm_s16le))
            self._health.total_samples_submitted += sample_count
            depth = len(self._outbound)
            if self._awaiting_activity_since is None:
                self._awaiting_activity_since = time.monotonic()

        self._wake.set()
        return SubmitResult(
            SubmitStatus.ACCEPTED,
            gen,
            first,
            sample_count,
            discontinuity=discontinuity,
            queue_depth=depth,
        )

    def poll(self) -> list[SttEvent]:
        """Drain ready STT events for the current generation (dropping any late generations)."""
        out: list[SttEvent] = []
        with self._lock:
            cur_gen = self._generation
            while self._inbound:
                ev = self._inbound.popleft()
                if ev.generation != cur_gen:
                    self._health.late_event_drops += 1
                    continue
                out.append(ev)
        return out

    # --- Background socket management ---

    def _close_socket(self) -> None:
        with self._lock:
            s = self._sock
            self._sock = None
            self._awaiting_activity_since = None
            self._inflight_hops = 0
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
                self._health.state = SttWorkerState.DISCONNECTED
                self._health.model_ready = False
                self._health.last_error = f'Socket not found: {self.sock_path}'
            return False

        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(min(1.0, max(0.2, self.hang_timeout_s)))
        try:
            with self._lock:
                self._health.state = SttWorkerState.CONNECTING
            s.connect(str(self.sock_path))
            send_stt_frame(
                s,
                SttMsgType.HELLO,
                {
                    'client': 'pipedown_stt_bridge',
                    'sample_rate': STT_SAMPLE_RATE,
                    'supported_hops': list(STT_SUPPORTED_HOPS),
                },
            )
            cap = recv_stt_frame(s)
            if cap.msg_type == SttMsgType.ERROR:
                with self._lock:
                    self._health.state = SttWorkerState.FAILED
                    self._health.model_ready = False
                    self._health.last_error = str(cap.meta.get('detail', 'Worker handshake error'))
                s.close()
                return False
            if cap.msg_type != SttMsgType.CAPABILITIES:
                raise SttProtocolError(f'Expected CAPABILITIES, got {cap.msg_type}')

            now = time.monotonic()
            model_ready = bool(cap.meta.get('model_ready', False))
            state_str = str(cap.meta.get('state', SttWorkerState.READY.value if model_ready else SttWorkerState.MODEL_MISSING.value))
            try:
                wstate = SttWorkerState(state_str)
            except ValueError:
                wstate = SttWorkerState.READY if model_ready else SttWorkerState.FAILED

            with self._lock:
                self._capabilities = dict(cap.meta)
                self._sock = s
                self._last_rx_mono = now
                self._last_ping_mono = now
                self._awaiting_activity_since = None
                self._health.state = wstate
                self._health.model_ready = model_ready
                self._health.model_id = str(cap.meta.get('model_id', ''))
                self._health.last_error = str(cap.meta.get('error', ''))
                # Flush stale local audio on reconnect and sync generation with worker
                self._outbound.clear()
                self._inbound.clear()
                self._expected_next_sample = None
                self._pending_reset = (self._generation, 'reconnect')

            # Start reader thread for this connection
            self._rx_thread = threading.Thread(
                target=self._rx_loop,
                args=(s,),
                name='PipeDown-STT-RX',
                daemon=True,
            )
            self._rx_thread.start()
            return True
        except (OSError, SttProtocolError, ConnectionResetError) as exc:
            try:
                s.close()
            except OSError:
                pass
            with self._lock:
                self._health.state = SttWorkerState.DISCONNECTED
                self._health.model_ready = False
                self._health.disconnect_count += 1
                self._health.last_error = str(exc)
            return False

    def _rx_loop(self, s: socket.socket) -> None:
        s.settimeout(0.15)
        while not self._stop.is_set():
            try:
                frame = recv_stt_frame(s)
            except socket.timeout:
                with self._lock:
                    if self._sock is not s:
                        break
                continue
            except (ConnectionResetError, BrokenPipeError, OSError, SttProtocolError) as exc:
                with self._lock:
                    if self._sock is s:
                        self._sock = None
                        self._awaiting_activity_since = None
                        if self._health.state != SttWorkerState.HUNG:
                            self._health.state = SttWorkerState.DISCONNECTED
                            self._health.model_ready = False
                            self._health.disconnect_count += 1
                            self._health.last_error = str(exc)
                        self._next_reconnect_mono = time.monotonic() + self.connect_retry_s
                try:
                    s.close()
                except OSError:
                    pass
                break

            now = time.monotonic()
            with self._lock:
                if self._sock is not s:
                    break
                self._last_rx_mono = now
                self._awaiting_activity_since = None

            if frame.msg_type == SttMsgType.PONG:
                with self._lock:
                    if self._inflight_hops > 0 and frame.meta.get('generation') == self._generation:
                        self._inflight_hops -= 1
                self._wake.set()
                continue
            if frame.msg_type == SttMsgType.RESET_ACK:
                ev = SttEvent(
                    event_type='reset',
                    utterance_id=0,
                    generation=int(frame.meta.get('generation', 0)),
                    revision=0,
                    text='',
                    start_sample=None,
                    end_sample=None,
                    words=None,
                    emitted_mono_ns=time.monotonic_ns(),
                    reason=str(frame.meta.get('reason', '')),
                )
                self._push_event(ev)
            elif frame.msg_type == SttMsgType.EVENT:
                m = frame.meta
                ev = SttEvent(
                    event_type=str(m.get('event_type', 'partial')),
                    utterance_id=int(m.get('utterance_id', 0)),
                    generation=int(m.get('generation', 0)),
                    revision=int(m.get('revision', 0)),
                    text=str(m.get('text', '')),
                    start_sample=int(m['start_sample']) if m.get('start_sample') is not None else None,
                    end_sample=int(m['end_sample']) if m.get('end_sample') is not None else None,
                    words=m.get('words') if isinstance(m.get('words'), list) else None,
                    emitted_mono_ns=int(m.get('emitted_mono_ns', time.monotonic_ns())),
                    reason=str(m.get('reason', '')),
                )
                self._push_event(ev)
            elif frame.msg_type == SttMsgType.ERROR:
                with self._lock:
                    self._health.last_error = str(frame.meta.get('detail', 'Worker error'))
                    if frame.meta.get('fatal'):
                        self._health.state = SttWorkerState.FAILED
                        self._health.model_ready = False

    def _push_event(self, ev: SttEvent) -> None:
        with self._lock:
            if ev.generation != self._generation:
                self._health.late_event_drops += 1
                return
            if len(self._inbound) >= self.max_inbound_events:
                self._inbound.popleft()
            self._inbound.append(ev)

    def _io_loop(self) -> None:
        while not self._stop.is_set():
            with self._lock:
                s = self._sock
            if s is None:
                wait_s = self._next_reconnect_mono - time.monotonic()
                if wait_s > 0:
                    self._stop.wait(min(wait_s, 0.04))
                    continue
                if not self._connect_and_handshake():
                    self._next_reconnect_mono = time.monotonic() + self.connect_retry_s
                    continue
                continue

            now = time.monotonic()
            # Hang watchdog: if we sent audio/ping and received zero worker activity past hang_timeout_s
            with self._lock:
                since = self._awaiting_activity_since
                need_ping = (now - self._last_ping_mono) >= self.ping_interval_s
                if since is not None and (now - since) > self.hang_timeout_s:
                    self._health.state = SttWorkerState.HUNG
                    self._health.model_ready = False
                    self._health.hang_count += 1
                    self._health.last_error = f'STT worker hung (no response for {(now - since) * 1000:.0f} ms)'
                    self._next_reconnect_mono = now + self.connect_retry_s
                    hung = True
                else:
                    hung = False

            if hung:
                self._close_socket()
                continue

            reset_req: tuple[int, str] | None = None
            hop: _QueuedHop | None = None
            with self._lock:
                if self._pending_reset is not None:
                    reset_req = self._pending_reset
                    self._pending_reset = None
                elif self._outbound and self._inflight_hops < self.max_inflight_hops:
                    hop = self._outbound.popleft()
                    self._inflight_hops += 1

            try:
                if reset_req is not None:
                    gen, reason = reset_req
                    with self._lock:
                        if self._awaiting_activity_since is None:
                            self._awaiting_activity_since = now
                    send_stt_frame(s, SttMsgType.RESET, {'generation': gen, 'reason': reason})
                    continue

                if hop is not None:
                    with self._lock:
                        if hop.generation != self._generation:
                            continue
                        if self._awaiting_activity_since is None:
                            self._awaiting_activity_since = now
                    send_stt_frame(
                        s,
                        SttMsgType.AUDIO_HOP,
                        {
                            'generation': hop.generation,
                            'first_sample': hop.first_sample,
                            'sample_count': hop.sample_count,
                        },
                        pcm=hop.pcm,
                    )
                    continue

                if need_ping:
                    with self._lock:
                        self._last_ping_mono = now
                        if self._awaiting_activity_since is None:
                            self._awaiting_activity_since = now
                    send_stt_frame(s, SttMsgType.PING, {'ts_ns': time.monotonic_ns()})

                self._wake.wait(0.015)
                self._wake.clear()
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                with self._lock:
                    if self._health.state != SttWorkerState.HUNG:
                        self._health.state = SttWorkerState.DISCONNECTED
                        self._health.model_ready = False
                        self._health.disconnect_count += 1
                        self._health.last_error = str(exc)
                    self._next_reconnect_mono = time.monotonic() + self.connect_retry_s
                self._close_socket()
