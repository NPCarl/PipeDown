"""Versioned binary-framed Unix socket protocol (v2) for PipeDown VoiceRig VC workers.

Wire format (little-endian):
    Header (16 bytes): <4sBBHII
        - magic      (4s)     : b'VRVC'
        - version    (uint8)  : 2
        - msg_type   (uint8)  : MsgType enum
        - flags      (uint16) : bitflags (0 for normal)
        - json_len   (uint32) : UTF-8 JSON metadata byte length (<= MAX_JSON_BYTES)
        - pcm_len    (uint32) : raw PCM payload byte length (<= MAX_PCM_BYTES)
    Body:
        - json_bytes (json_len bytes, UTF-8 JSON object)
        - pcm_bytes  (pcm_len bytes, little-endian float32 or int16 mono PCM)

Designed for resilient fragmented reads, strict bounds checking, explicit
capabilities/readiness/error/reset messages, and session generation + block
sequence IDs so stale audio can always be invalidated cleanly.
"""
from __future__ import annotations

import enum
import json
import socket
import struct
from dataclasses import dataclass
from typing import Any

PROTOCOL_MAGIC = b'VRVC'
PROTOCOL_VERSION = 2
HEADER_STRUCT = struct.Struct('<4sBBHII')
HEADER_SIZE = HEADER_STRUCT.size  # 16 bytes

MAX_JSON_BYTES = 64 * 1024
MAX_PCM_BYTES = 256 * 1024
SUPPORTED_SAMPLE_RATE = 48000
SUPPORTED_FRAME_SIZES = (480, 512)


class MsgType(enum.IntEnum):
    HELLO = 1
    CAPABILITIES = 2
    LOAD_MODEL = 3
    READY = 4
    AUDIO_IN = 5
    AUDIO_OUT = 6
    RESET = 7
    RESET_ACK = 8
    STATUS = 9
    STATUS_REPLY = 10
    ERROR = 11


class WorkerState(str, enum.Enum):
    DISCONNECTED = 'disconnected'
    STARTING = 'starting'
    UNINITIALIZED = 'uninitialized'
    LOADING = 'loading'
    WARMING_UP = 'warming_up'
    READY = 'ready'
    STALLED = 'stalled'
    FAILED = 'failed'
    UNSUPPORTED_GPU = 'unsupported_gpu'
    MODEL_MISSING = 'model_missing'


class ErrorCode(str, enum.Enum):
    OK = 'ok'
    PROTOCOL_ERROR = 'protocol_error'
    UNSUPPORTED_VERSION = 'unsupported_version'
    UNSUPPORTED_GPU = 'unsupported_gpu'
    CUDA_UNAVAILABLE = 'cuda_unavailable'
    MODEL_MISSING = 'model_missing'
    MODEL_INVALID = 'model_invalid'
    EXPERIMENTAL_BACKEND = 'experimental_backend'
    SAMPLE_COUNT_MISMATCH = 'sample_count_mismatch'
    NOT_READY = 'not_ready'
    INFERENCE_FAILED = 'inference_failed'
    STALLED = 'stalled'
    DISCONNECTED = 'disconnected'
    QUEUE_SATURATED = 'queue_saturated'


class ProtocolError(ValueError):
    """Raised when a wire frame violates protocol magic, version, or size limits."""

    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(slots=True)
class Frame:
    msg_type: MsgType
    meta: dict[str, Any]
    pcm: bytes = b''
    flags: int = 0


def encode_frame(msg_type: MsgType, meta: dict[str, Any] | None = None, pcm: bytes = b'', flags: int = 0) -> bytes:
    json_bytes = json.dumps(meta or {}, separators=(',', ':'), allow_nan=False).encode('utf-8')
    if len(json_bytes) > MAX_JSON_BYTES:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'JSON payload too large: {len(json_bytes)} bytes')
    if len(pcm) > MAX_PCM_BYTES:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'PCM payload too large: {len(pcm)} bytes')
    header = HEADER_STRUCT.pack(
        PROTOCOL_MAGIC,
        PROTOCOL_VERSION,
        int(msg_type),
        int(flags) & 0xFFFF,
        len(json_bytes),
        len(pcm),
    )
    return header + json_bytes + pcm


def recv_exact(sock: socket.socket, n: int) -> bytes:
    """Read exactly `n` bytes from a stream socket, safely handling arbitrary fragmentation."""
    if n == 0:
        return b''
    buf = bytearray(n)
    view = memoryview(buf)
    received = 0
    while received < n:
        chunk_len = sock.recv_into(view[received:], n - received)
        if chunk_len == 0:
            raise ConnectionResetError(f'Peer closed stream after {received}/{n} bytes')
        received += chunk_len
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Frame:
    """Receive and validate one complete protocol v2 frame from `sock`."""
    raw_hdr = recv_exact(sock, HEADER_SIZE)
    magic, version, raw_type, flags, json_len, pcm_len = HEADER_STRUCT.unpack(raw_hdr)
    if magic != PROTOCOL_MAGIC:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Invalid protocol magic: {magic!r}')
    if version != PROTOCOL_VERSION:
        raise ProtocolError(
            ErrorCode.UNSUPPORTED_VERSION,
            f'Unsupported protocol version {version} (expected {PROTOCOL_VERSION})',
        )
    try:
        msg_type = MsgType(raw_type)
    except ValueError as exc:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Unknown message type: {raw_type}') from exc
    if json_len > MAX_JSON_BYTES:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'JSON length {json_len} exceeds limit {MAX_JSON_BYTES}')
    if pcm_len > MAX_PCM_BYTES:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'PCM length {pcm_len} exceeds limit {MAX_PCM_BYTES}')

    json_bytes = recv_exact(sock, json_len)
    pcm_bytes = recv_exact(sock, pcm_len)
    try:
        meta = json.loads(json_bytes.decode('utf-8')) if json_len else {}
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, f'Invalid JSON metadata: {exc}') from exc
    if not isinstance(meta, dict):
        raise ProtocolError(ErrorCode.PROTOCOL_ERROR, 'Frame metadata must be a JSON object')
    return Frame(msg_type=msg_type, meta=meta, pcm=pcm_bytes, flags=flags)


def send_frame(sock: socket.socket, msg_type: MsgType, meta: dict[str, Any] | None = None, pcm: bytes = b'', flags: int = 0) -> None:
    sock.sendall(encode_frame(msg_type, meta, pcm, flags))
