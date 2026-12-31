#!/usr/bin/env python3
"""Local CPU Streaming Speech-Recognition Worker (sherpa-onnx Online Zipformer Transducer).

Supported English Online Model (single verified online transducer — no Moonshine/Nemotron claims):
  - Model ID : csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26
  - License  : Apache-2.0
  - Files    : tokens.txt
               encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx
               decoder-epoch-99-avg-1-chunk-16-left-128.onnx
               joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx

Runtime guarantees:
  - Runs in isolated `venv-stt` (with SciPy for phase-preserving 48 kHz -> 16 kHz FIR decimation).
  - Zero network access at runtime, zero automatic downloads, zero silent engine switching.
  - Private per-user Unix socket under `XDG_RUNTIME_DIR/pipedown-voicerig/stt_cpu.sock`
    (`0o700` dir, `0o600` socket).
  - Preserves exact resampler phase across mixed 480- and 512-sample hops and converts
    decoder token timestamps into 48 kHz input sample coordinates accounting for FIR group delay.
  - Stores NO audio or transcripts on disk.
"""
from __future__ import annotations

import argparse
import os
import signal
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

_APP_DIR = Path(__file__).resolve().parents[1]
if (_APP_DIR / 'app').is_dir():
    _APP_DIR = _APP_DIR / 'app'
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from voicerig.resampler import RATE_16K, RATE_48K, StatefulResampler48To16  # noqa: E402
from voicerig.stt_bridge import (  # noqa: E402
    STT_PROTOCOL_VERSION,
    STT_SAMPLE_RATE,
    STT_SUPPORTED_HOPS,
    SttFrame,
    SttMsgType,
    SttProtocolError,
    SttWorkerState,
    default_stt_socket_path,
    recv_stt_frame,
    send_stt_frame,
)

SUPPORTED_MODEL_ID = 'csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26'
REQUIRED_MODEL_FILES = {
    'tokens': 'tokens.txt',
    'encoder': 'encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx',
    'decoder': 'decoder-epoch-99-avg-1-chunk-16-left-128.onnx',
    'joiner': 'joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx',
}
DEFAULT_MODEL_DIR = Path.home() / '.local/share/pipedown/voicerig/models/sherpa-onnx-streaming-zipformer-en-2023-06-26'


@dataclass(slots=True)
class DecodedSnapshot:
    """Output from one streaming decoder step."""
    text: str
    is_endpoint: bool
    tokens: list[str] | None = None
    timestamps_s: list[float] | None = None  # Relative to current stream start (seconds); None if unavailable


class StreamingDecoder(Protocol):
    """Injectable decoder interface separating real sherpa-onnx from mocked unit tests."""

    @property
    def model_id(self) -> str: ...

    def accept_16k(self, samples_16k: np.ndarray) -> DecodedSnapshot: ...

    def reset_stream(self) -> None: ...


class SherpaZipformerDecoder:
    """Real CPU sherpa-onnx OnlineRecognizer for streaming-zipformer-en-2023-06-26."""

    def __init__(self, model_dir: Path, *, num_threads: int = 2):
        self.model_dir = Path(model_dir)
        paths = self._validate_model_files(self.model_dir)
        try:
            import sherpa_onnx  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                'sherpa-onnx is not installed in this environment. '
                'Run linux/voicerig_workers/setup_stt_cpu.sh to create venv-stt.'
            ) from exc

        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(paths['tokens']),
            encoder=str(paths['encoder']),
            decoder=str(paths['decoder']),
            joiner=str(paths['joiner']),
            num_threads=int(num_threads),
            sample_rate=RATE_16K,
            feature_dim=80,
            decoding_method='greedy_search',
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=0.8,
            rule3_min_utterance_length=20.0,
            provider='cpu',
        )
        self._stream = self._recognizer.create_stream()

    @staticmethod
    def _validate_model_files(model_dir: Path) -> dict[str, Path]:
        if not model_dir.is_dir():
            raise FileNotFoundError(
                f'STT model directory not found: {model_dir}. Automatic downloads are disabled.'
            )
        paths: dict[str, Path] = {}
        missing: list[str] = []
        for key, fname in REQUIRED_MODEL_FILES.items():
            p = model_dir / fname
            if not p.is_file():
                missing.append(fname)
            paths[key] = p
        if missing:
            raise FileNotFoundError(
                f'Missing required {SUPPORTED_MODEL_ID} files in {model_dir}: {", ".join(missing)}'
            )
        return paths

    @property
    def model_id(self) -> str:
        return SUPPORTED_MODEL_ID

    def reset_stream(self) -> None:
        self._stream = self._recognizer.create_stream()

    def accept_16k(self, samples_16k: np.ndarray) -> DecodedSnapshot:
        if samples_16k.size > 0:
            self._stream.accept_waveform(RATE_16K, samples_16k.astype(np.float32, copy=False))
            while self._recognizer.is_ready(self._stream):
                self._recognizer.decode_stream(self._stream)

        res = self._recognizer.get_result_all(self._stream)
        text = str(getattr(res, 'text', '') or '').strip()
        raw_tokens = getattr(res, 'tokens', None)
        raw_ts = getattr(res, 'timestamps', None)
        tokens: list[str] | None = None
        timestamps_s: list[float] | None = None
        if raw_tokens and raw_ts and len(raw_tokens) == len(raw_ts):
            tokens = [str(t) for t in raw_tokens]
            timestamps_s = [float(ts) for ts in raw_ts]
        is_ep = bool(self._recognizer.is_endpoint(self._stream))
        return DecodedSnapshot(text=text, is_endpoint=is_ep, tokens=tokens, timestamps_s=timestamps_s)


def tokens_to_words(
    tokens: list[str] | None,
    timestamps_s: list[float] | None,
    stream_origin_sample_48k: int,
    filter_delay_samples_48k: int,
) -> list[dict[str, Any]] | None:
    """Group subword BPE/SentencePiece tokens + real timestamps into word timings at 48 kHz.

    Returns None when real token timestamps are unavailable — NEVER invents timings.
    """
    if not tokens or not timestamps_s or len(tokens) != len(timestamps_s):
        return None
    words: list[dict[str, Any]] = []
    cur_word = ''
    cur_start: int | None = None
    last_start: int | None = None
    for tok, ts_s in zip(tokens, timestamps_s):
        sample_48k = max(0, stream_origin_sample_48k + int(round(ts_s * RATE_48K)) - filter_delay_samples_48k)
        is_word_start = tok.startswith(' ') or tok.startswith('\u2581')
        clean = tok.lstrip(' \u2581')
        if is_word_start or not cur_word:
            if cur_word and cur_start is not None:
                words.append({'word': cur_word, 'start_sample': cur_start, 'end_sample': None})
            cur_word = clean
            cur_start = sample_48k
        else:
            cur_word += clean
        last_start = sample_48k
    if cur_word and cur_start is not None:
        words.append({'word': cur_word, 'start_sample': cur_start, 'end_sample': None})
    return words or None


class SttWorkerServer:
    """Protocol v1 streaming STT state machine with phase-preserving 48 kHz -> 16 kHz resampling."""

    def __init__(self, decoder: StreamingDecoder | None = None, *, error_detail: str = ''):
        self.decoder = decoder
        self.error_detail = error_detail
        self.state = SttWorkerState.READY if decoder is not None else SttWorkerState.MODEL_MISSING
        self.resampler = StatefulResampler48To16(num_taps=63)
        self.generation = 0
        self.utterance_id = 1
        self.revision = 0
        self._last_partial_text = ''
        self._finalized_utterance_id = 0
        self._expected_next_sample: int | None = None
        self._stream_origin_sample: int | None = None
        self._total_48k_samples = 0
        self._total_16k_samples = 0

    def capabilities_payload(self) -> dict[str, Any]:
        return {
            'protocol_version': STT_PROTOCOL_VERSION,
            'state': self.state.value,
            'model_ready': self.decoder is not None,
            'model_id': self.decoder.model_id if self.decoder is not None else SUPPORTED_MODEL_ID,
            'sample_rate': STT_SAMPLE_RATE,
            'supported_hops': list(STT_SUPPORTED_HOPS),
            'resampler_taps': self.resampler.num_taps,
            'resampler_group_delay_samples_48k': self.resampler.group_delay_samples_48k,
            'resampler_group_delay_ms': round(self.resampler.group_delay_ms, 3),
            'error': self.error_detail,
        }

    def reset_state(self, generation: int) -> None:
        self.generation = int(generation)
        self.resampler.reset()
        if self.decoder is not None:
            self.decoder.reset_stream()
        self.utterance_id += 1
        self.revision = 0
        self._last_partial_text = ''
        self._expected_next_sample = None
        self._stream_origin_sample = None

    def handle_frame(self, frame: SttFrame) -> list[tuple[SttMsgType, dict[str, Any], bytes]]:
        if frame.msg_type == SttMsgType.HELLO:
            return [(SttMsgType.CAPABILITIES, self.capabilities_payload(), b'')]

        if frame.msg_type == SttMsgType.PING:
            return [(SttMsgType.PONG, {'ts_ns': frame.meta.get('ts_ns', 0)}, b'')]

        if frame.msg_type == SttMsgType.RESET:
            gen = int(frame.meta.get('generation', self.generation))
            reason = str(frame.meta.get('reason', 'manual'))
            self.reset_state(gen)
            return [(SttMsgType.RESET_ACK, {'generation': self.generation, 'reason': reason}, b'')]

        if frame.msg_type == SttMsgType.AUDIO_HOP:
            return self._handle_audio_hop(frame)

        return [(SttMsgType.ERROR, {'detail': f'Unsupported message type: {frame.msg_type}', 'fatal': False}, b'')]

    def _handle_audio_hop(self, frame: SttFrame) -> list[tuple[SttMsgType, dict[str, Any], bytes]]:
        if self.decoder is None:
            return [(SttMsgType.ERROR, {'detail': self.error_detail or 'STT model not loaded', 'fatal': True}, b'')]

        gen = int(frame.meta.get('generation', 0))
        first_sample = int(frame.meta.get('first_sample', 0))
        sample_count = int(frame.meta.get('sample_count', 0))

        if sample_count not in STT_SUPPORTED_HOPS or len(frame.pcm) != sample_count * 2:
            return [(
                SttMsgType.ERROR,
                {'detail': f'Invalid hop size: count={sample_count}, bytes={len(frame.pcm)}', 'fatal': False},
                b'',
            )]

        if gen < self.generation:
            return []  # Ignore late generation audio silently

        replies: list[tuple[SttMsgType, dict[str, Any], bytes]] = []
        if gen > self.generation:
            self.reset_state(gen)
        elif self._expected_next_sample is not None and first_sample != self._expected_next_sample:
            # Discontinuity detected on worker side -> flush resampler & recognizer cleanly
            self.reset_state(gen)
            replies.append((SttMsgType.RESET_ACK, {'generation': self.generation, 'reason': 'discontinuity'}, b''))

        if self._stream_origin_sample is None:
            self._stream_origin_sample = first_sample
        self._expected_next_sample = first_sample + sample_count
        self._total_48k_samples += sample_count

        pcm_48k = np.frombuffer(frame.pcm, dtype='<i2').astype(np.float32) / 32768.0
        pcm_16k = self.resampler.process(pcm_48k)
        self._total_16k_samples += int(pcm_16k.size)

        snap = self.decoder.accept_16k(pcm_16k)
        end_sample_48k = max(0, (first_sample + sample_count) - self.resampler.group_delay_samples_48k)
        origin_48k = self._stream_origin_sample
        words = tokens_to_words(
            snap.tokens,
            snap.timestamps_s,
            origin_48k,
            self.resampler.group_delay_samples_48k,
        )
        start_sample_48k = (
            words[0]['start_sample']
            if words
            else max(0, origin_48k - self.resampler.group_delay_samples_48k)
        )

        text = snap.text.strip()
        if text and text != self._last_partial_text and not snap.is_endpoint:
            self._last_partial_text = text
            self.revision += 1
            replies.append((
                SttMsgType.EVENT,
                {
                    'event_type': 'partial',
                    'utterance_id': self.utterance_id,
                    'generation': self.generation,
                    'revision': self.revision,
                    'text': text,
                    'start_sample': start_sample_48k,
                    'end_sample': end_sample_48k,
                    'words': words,
                    'emitted_mono_ns': time.monotonic_ns(),
                },
                b'',
            ))

        if snap.is_endpoint:
            if text and self._finalized_utterance_id != self.utterance_id:
                self._finalized_utterance_id = self.utterance_id
                self.revision += 1
                replies.append((
                    SttMsgType.EVENT,
                    {
                        'event_type': 'final',
                        'utterance_id': self.utterance_id,
                        'generation': self.generation,
                        'revision': self.revision,
                        'text': text,
                        'start_sample': start_sample_48k,
                        'end_sample': end_sample_48k,
                        'words': words,
                        'emitted_mono_ns': time.monotonic_ns(),
                    },
                    b'',
                ))
            # Always reset recognizer stream on endpoint and prepare next utterance
            self.decoder.reset_stream()
            self.utterance_id += 1
            self.revision = 0
            self._last_partial_text = ''
            self._stream_origin_sample = self._expected_next_sample

        replies.append((SttMsgType.PONG, {'generation': self.generation, 'end_sample': first_sample + sample_count}, b''))
        return replies


def serve_forever(sock_path: Path, server: SttWorkerServer) -> int:
    sock_path.parent.mkdir(mode=0o700,parents=True, exist_ok=True)
    directory = sock_path.parent
    if directory.is_symlink() or directory.stat().st_uid != os.getuid() or directory.stat().st_mode & 0o077:
        raise PermissionError('Use a private socket directory owned by this user')
    if sock_path.exists() or sock_path.is_symlink():
        raise FileExistsError(f'STT socket already exists: {sock_path}')

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(sock_path))
    os.chmod(sock_path, 0o600)
    srv.listen(2)
    print(
        f'[stt_worker_cpu] Listening on {sock_path} '
        f'(state={server.state.value}, model={server.capabilities_payload()["model_id"]})',
        flush=True,
    )

    stop = False

    def _sig(*_):
        nonlocal stop
        stop = True
        try:
            srv.close()
        except OSError:
            pass

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    while not stop:
        try:
            conn, _ = srv.accept()
        except OSError:
            break
        server.reset_state(0)
        with conn:
            while not stop:
                try:
                    frame = recv_stt_frame(conn)
                    for rtype, rmeta, rpcm in server.handle_frame(frame):
                        send_stt_frame(conn, rtype, rmeta, rpcm)
                except SttProtocolError as exc:
                    try:
                        send_stt_frame(conn, SttMsgType.ERROR, {'detail': str(exc), 'fatal': False})
                    except OSError:
                        pass
                    break
                except (ConnectionResetError, BrokenPipeError, OSError):
                    break

    if sock_path.exists():
        sock_path.unlink()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description='PipeDown VoiceRig CPU Streaming STT Worker (sherpa-onnx)')
    ap.add_argument('--socket', type=Path, default=default_stt_socket_path())
    ap.add_argument(
        '--model-dir',
        type=Path,
        default=Path(os.getenv('VOICERIG_STT_MODEL_DIR', str(DEFAULT_MODEL_DIR))),
    )
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--take',action='store_true',help='Read one mono 48 kHz s16le clip from stdin.')
    args = ap.parse_args()

    decoder: StreamingDecoder | None = None
    err = ''
    try:
        decoder = SherpaZipformerDecoder(args.model_dir, num_threads=args.threads)
    except Exception as exc:
        err = str(exc)
        print(f'[stt_worker_cpu] Model unavailable: {err}', file=sys.stderr, flush=True)

    server = SttWorkerServer(decoder=decoder, error_detail=err)
    if args.take:
        if decoder is None:
            return 2
        raw = sys.stdin.buffer.read(1152001)
        if not raw or len(raw)>1152000 or len(raw)%2:
            return 3
        lines = []
        partial = ''
        for off in range(0,len(raw)+192000,960):
            hop = raw[off:off+960].ljust(960,bytes(1))
            msg = SttFrame(SttMsgType.AUDIO_HOP,dict(generation=1,first_sample=off//2,sample_count=480),hop)
            for kind,item,_ in server.handle_frame(msg):
                if kind==SttMsgType.EVENT:
                    partial = item['text']
                    if item['event_type']=='final':
                        lines.append(partial)
                        partial = ''
        print(' '.join(lines+[partial]).strip())
        return 0
    return serve_forever(args.socket, server)


if __name__ == '__main__':
    sys.exit(main())
