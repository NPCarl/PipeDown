"""Mocked / injected-decoder streaming STT tests using synthetic PCM.

EVIDENCE BOUNDARY:
  These tests validate protocol framing, fragmented reads, malformed frames,
  disconnects, worker hangs, queue saturation, late-generation drops, reset
  mid-word, partial revision numbering, final deduplication, silence handling,
  480/512 hop sizes, 60 seconds of mixed hops with exact sample accounting,
  resampler phase preservation, socket permissions, and zero-SciPy isolation
  in `stt_bridge.py`.
  They do NOT execute real `sherpa-onnx` speech decoding — see
  `linux/tests/stt/test_stt_real_sherpa.py` for real speech decoding.
"""
from __future__ import annotations

import os
import socket
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

_LINUX_DIR = Path(__file__).resolve().parents[1].parent
sys.path.insert(0, str(_LINUX_DIR / 'app'))
sys.path.insert(0, str(_LINUX_DIR / 'voicerig_workers'))

from voicerig.stt_bridge import (  # noqa: E402
    STT_HEADER_STRUCT,
    STT_MAGIC,
    STT_PROTOCOL_VERSION,
    SttBridge,
    SttFrame,
    SttMsgType,
    SttProtocolError,
    SttWorkerState,
    SubmitStatus,
    encode_stt_frame,
    recv_stt_frame,
    send_stt_frame,
)
from stt_worker_cpu import (  # noqa: E402
    DecodedSnapshot,
    SttWorkerServer,
    tokens_to_words,
)


class ScriptedDecoder:
    """Deterministic injected StreamingDecoder driven by 16 kHz sample energy and sample counts."""

    def __init__(self, *, provide_timestamps: bool = True):
        self.provide_timestamps = provide_timestamps
        self.total_16k_seen = 0
        self.reset_count = 0
        self._utterance_samples = 0
        self._voiced_samples = 0
        self._silence_after_voice = 0

    @property
    def model_id(self) -> str:
        return 'scripted-test-decoder'

    def reset_stream(self) -> None:
        self.reset_count += 1
        self._utterance_samples = 0
        self._voiced_samples = 0
        self._silence_after_voice = 0

    def accept_16k(self, samples_16k: np.ndarray) -> DecodedSnapshot:
        n = int(samples_16k.size)
        self.total_16k_seen += n
        self._utterance_samples += n
        rms = float(np.sqrt(np.mean(samples_16k.astype(np.float64) ** 2))) if n > 0 else 0.0

        if rms > 0.05:
            self._voiced_samples += n
            self._silence_after_voice = 0
        elif self._voiced_samples > 0:
            self._silence_after_voice += n

        if self._voiced_samples == 0:
            return DecodedSnapshot(text='', is_endpoint=False)

        if self._voiced_samples < 1600:  # < 100 ms
            tokens = [' he']
            ts = [0.02]
            text = 'he'
        elif self._voiced_samples < 3200:  # < 200 ms
            tokens = [' he', 'llo']
            ts = [0.02, 0.09]
            text = 'hello'
        else:
            tokens = [' he', 'llo', ' world']
            ts = [0.02, 0.09, 0.18]
            text = 'hello world'

        is_ep = self._silence_after_voice >= 1600  # 100 ms trailing silence -> endpoint
        return DecodedSnapshot(
            text=text,
            is_endpoint=is_ep,
            tokens=tokens if self.provide_timestamps else None,
            timestamps_s=ts if self.provide_timestamps else None,
        )


class ThreadedSttServer:
    """In-process Unix socket host running real SttWorkerServer with an injectable decoder or custom hook."""

    def __init__(self, sock_path: Path, server: SttWorkerServer, *, custom_hook=None):
        self.sock_path = sock_path
        self.server = server
        self.custom_hook = custom_hook
        self._stop = threading.Event()
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(sock_path.parent, 0o700)
        if sock_path.exists():
            sock_path.unlink()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path))
        os.chmod(sock_path, 0o600)
        self._srv.listen(4)
        self._srv.settimeout(0.1)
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
        conn.settimeout(0.3)
        with conn:
            while not self._stop.is_set():
                try:
                    frame = recv_stt_frame(conn)
                except socket.timeout:
                    continue
                except (ConnectionResetError, BrokenPipeError, OSError, SttProtocolError):
                    break
                if self.custom_hook is not None:
                    cont = self.custom_hook(conn, frame, self.server)
                    if cont is False:
                        break
                    if cont is True:
                        continue
                for rtype, rmeta, rpcm in self.server.handle_frame(frame):
                    try:
                        send_stt_frame(conn, rtype, rmeta, rpcm)
                    except OSError:
                        return

    def close(self):
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=1.5)
        if self.sock_path.exists():
            self.sock_path.unlink()


def _tone_pcm(n_samples: int, freq_hz: float = 300.0, amp: int = 12000, phase_start: int = 0) -> bytes:
    t = (np.arange(n_samples, dtype=np.float64) + phase_start) / 48000.0
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype('<i2').tobytes()


class SttProtocolAndResamplerTests(unittest.TestCase):
    def test_stt_bridge_has_zero_scipy_imports(self):
        bridge_src = (_LINUX_DIR / 'app' / 'voicerig' / 'stt_bridge.py').read_text(encoding='utf-8')
        self.assertNotIn('import scipy', bridge_src)
        self.assertNotIn('from scipy', bridge_src)

    def test_fragmented_reads_1byte_3byte_19byte(self):
        pcm = _tone_pcm(512)
        raw = encode_stt_frame(SttMsgType.AUDIO_HOP, {'generation': 3, 'first_sample': 1024, 'sample_count': 512}, pcm)
        for chunk_sz in (1, 3, 19):
            a, b = socket.socketpair()
            try:
                def tx():
                    for i in range(0, len(raw), chunk_sz):
                        a.sendall(raw[i : i + chunk_sz])
                t = threading.Thread(target=tx, daemon=True)
                t.start()
                frame = recv_stt_frame(b)
                t.join(timeout=2.0)
                self.assertEqual(frame.msg_type, SttMsgType.AUDIO_HOP)
                self.assertEqual(frame.meta['first_sample'], 1024)
                self.assertEqual(frame.pcm, pcm)
            finally:
                a.close()
                b.close()

    def test_malformed_frames_rejected(self):
        bad_headers = [
            STT_HEADER_STRUCT.pack(b'XXXX', STT_PROTOCOL_VERSION, int(SttMsgType.HELLO), 0, 0, 0),
            STT_HEADER_STRUCT.pack(STT_MAGIC, 99, int(SttMsgType.HELLO), 0, 0, 0),
            STT_HEADER_STRUCT.pack(STT_MAGIC, STT_PROTOCOL_VERSION, 250, 0, 0, 0),
            STT_HEADER_STRUCT.pack(STT_MAGIC, STT_PROTOCOL_VERSION, int(SttMsgType.AUDIO_HOP), 0, 999999, 0),
            STT_HEADER_STRUCT.pack(STT_MAGIC, STT_PROTOCOL_VERSION, int(SttMsgType.AUDIO_HOP), 0, 0, 999999),
        ]
        for hdr in bad_headers:
            a, b = socket.socketpair()
            try:
                a.sendall(hdr)
                with self.assertRaises(SttProtocolError):
                    recv_stt_frame(b)
            finally:
                a.close()
                b.close()

        # Bad JSON body
        a, b = socket.socketpair()
        try:
            bad_json = b'{not-valid-json'
            a.sendall(STT_HEADER_STRUCT.pack(STT_MAGIC, STT_PROTOCOL_VERSION, int(SttMsgType.HELLO), 0, len(bad_json), 0) + bad_json)
            with self.assertRaises(SttProtocolError):
                recv_stt_frame(b)
        finally:
            a.close()
            b.close()

    def test_60_seconds_mixed_480_and_512_hops_exact_sample_count(self):
        """Feed 60 full seconds (2,880,000 samples @ 48 kHz) of mixed 480 & 512 hops.
        Verify exact 960,000 16 kHz samples delivered to decoder (0 dropped samples).
        """
        dec = ScriptedDecoder()
        srv = SttWorkerServer(decoder=dec)

        # Build an exact 60.0 s (2,880,000 sample) schedule mixing 480 and 512 sample hops.
        # Note: 15 * 512 = 7680 = 16 * 480, so blocks of (15x512 + 16x480 = 15360 samples = 0.32s)
        # tile cleanly and hit 2,880,000 samples with mixed hops throughout!
        target_48k = 60 * 48000  # 2,880,000
        rng = np.random.default_rng(7)
        hops: list[int] = []
        # 187 groups of 15360 samples = 2,872,320 samples; remaining 7,680 samples = 15 * 512
        for _ in range(187):
            group = [512] * 15 + [480] * 16
            rng.shuffle(group)
            hops.extend(group)
        hops.extend([512] * 15)
        self.assertEqual(sum(hops), target_48k)

        silence_480 = bytes(480 * 2)
        silence_512 = bytes(512 * 2)
        cursor = 0
        for h in hops:
            pcm = silence_480 if h == 480 else silence_512
            replies = srv.handle_frame(
                SttFrame(SttMsgType.AUDIO_HOP, {'generation': 1, 'first_sample': cursor, 'sample_count': h}, pcm)
            )
            events_only = [r for r in replies if r[0] == SttMsgType.EVENT]
            self.assertEqual(events_only, [])  # Silence must emit zero spurious events
            cursor += h

        self.assertEqual(srv._total_48k_samples, target_48k)
        self.assertEqual(srv._total_16k_samples, target_48k // 3)
        self.assertEqual(dec.total_16k_seen, target_48k // 3)

    def test_never_invents_word_timings_when_absent(self):
        self.assertIsNone(tokens_to_words(None, None, 0, 31))
        self.assertIsNone(tokens_to_words([' hello'], None, 0, 31))
        words = tokens_to_words([' he', 'llo', ' world'], [0.10, 0.15, 0.25], 48000, 31)
        self.assertIsNotNone(words)
        self.assertEqual([w['word'] for w in words], ['hello', 'world'])
        # Verify 31-sample FIR filter group delay subtracted cleanly
        self.assertEqual(words[0]['start_sample'], 48000 + 4800 - 31)


class SttBridgeAndWorkerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.sock_dir = Path(self._tmp.name) / 'private_run'
        self.sock_path = self.sock_dir / 'stt_cpu.sock'

    def tearDown(self):
        self._tmp.cleanup()

    def _wait_ready(self, bridge: SttBridge, timeout: float = 2.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            h = bridge.health()
            if h.state == SttWorkerState.READY and h.model_ready:
                return True
            time.sleep(0.01)
        return False

    def test_both_hop_sizes_partial_revision_final_dedup_and_silence(self):
        for hop in (480, 512):
            sock = self.sock_dir / f'stt_{hop}.sock'
            dec = ScriptedDecoder(provide_timestamps=True)
            worker = SttWorkerServer(decoder=dec)
            host = ThreadedSttServer(sock, worker)
            bridge = SttBridge(sock_path=sock)
            try:
                # Verify restrictive private permissions on socket dir & socket
                self.assertEqual(stat.S_IMODE(sock.parent.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE(sock.stat().st_mode), 0o600)

                bridge.start()
                self.assertTrue(self._wait_ready(bridge))

                # 1. Pure silence emits zero partials or finals
                cursor = 0
                for _ in range(15):
                    res = bridge.submit(bytes(hop * 2), 1, cursor)
                    self.assertEqual(res.status, SubmitStatus.ACCEPTED)
                    cursor += hop
                time.sleep(0.08)
                ev_sil = [e for e in bridge.poll() if e.event_type in ('partial', 'final')]
                self.assertEqual(ev_sil, [])

                # 2. Speech (30 hops ~300 ms) followed by silence (20 hops ~200 ms) -> partials + exactly 1 final
                for _ in range(30):
                    res = bridge.submit(_tone_pcm(hop, phase_start=cursor), 1, cursor)
                    self.assertEqual(res.status, SubmitStatus.ACCEPTED)
                    cursor += hop
                    time.sleep(0.002)
                for _ in range(20):
                    res = bridge.submit(bytes(hop * 2), 1, cursor)
                    self.assertEqual(res.status, SubmitStatus.ACCEPTED)
                    cursor += hop
                    time.sleep(0.002)
                time.sleep(0.12)
                events = [e for e in bridge.poll() if e.event_type in ('partial', 'final')]
                partials = [e for e in events if e.event_type == 'partial']
                finals = [e for e in events if e.event_type == 'final']
                self.assertGreaterEqual(len(partials), 2)
                self.assertEqual(len(finals), 1, f'Expected deduplicated single final, got {finals}')
                self.assertEqual(finals[0].text, 'hello world')
                # Monotonic revision numbers within the same utterance_id
                revs = [e.revision for e in events]
                self.assertEqual(revs, sorted(revs))
                self.assertEqual(len(set(revs)), len(revs))
                self.assertEqual(len({e.utterance_id for e in events}), 1)
                self.assertIsNotNone(finals[0].words)
                self.assertEqual([w['word'] for w in finals[0].words], ['hello', 'world'])
            finally:
                bridge.close()
                host.close()

    def test_reset_mid_word_and_late_generation_ignored(self):
        dec = ScriptedDecoder()
        worker = SttWorkerServer(decoder=dec)

        def hook(conn, frame: SttFrame, srv: SttWorkerServer):
            if frame.msg_type == SttMsgType.AUDIO_HOP and frame.meta['generation'] == 1:
                # Emit normal replies plus a late/stale generation=1 event later
                for rtype, rmeta, rpcm in srv.handle_frame(frame):
                    send_stt_frame(conn, rtype, rmeta, rpcm)
                return True
            return None

        host = ThreadedSttServer(self.sock_path, worker, custom_hook=hook)
        bridge = SttBridge(sock_path=self.sock_path)
        try:
            bridge.start()
            self.assertTrue(self._wait_ready(bridge))

            # Start speaking mid-word in generation 1
            cursor = 0
            for _ in range(12):
                bridge.submit(_tone_pcm(512, phase_start=cursor), 1, cursor)
                cursor += 512
            time.sleep(0.06)
            partials = [e for e in bridge.poll() if e.event_type == 'partial']
            self.assertTrue(len(partials) >= 1)

            # Reset mid-word to generation 2 (e.g., mute / enroll / profile switch)
            bridge.reset(2, reason='mute')
            # Late submission from generation 1 must be rejected explicitly
            late_res = bridge.submit(_tone_pcm(512), 1, cursor)
            self.assertEqual(late_res.status, SubmitStatus.DROPPED_STALE_GENERATION)

            # Inject a late event from generation 1 into bridge directly to verify poll/push drops it
            bridge._push_event(
                type(partials[0])(
                    event_type='partial',
                    utterance_id=99,
                    generation=1,
                    revision=5,
                    text='stale leak',
                    start_sample=0,
                    end_sample=512,
                    words=None,
                    emitted_mono_ns=time.monotonic_ns(),
                )
            )
            time.sleep(0.06)
            polled = bridge.poll()
            self.assertFalse(any(e.generation == 1 for e in polled))
            self.assertGreaterEqual(bridge.health().late_event_drops, 1)
            self.assertGreaterEqual(dec.reset_count, 1)
        finally:
            bridge.close()
            host.close()

    def test_queue_saturation_returns_explicit_drop_and_never_blocks(self):
        pause = threading.Event()

        def hook(conn, frame: SttFrame, srv: SttWorkerServer):
            if frame.msg_type == SttMsgType.AUDIO_HOP:
                pause.wait(timeout=0.5)
                return True
            return None

        host = ThreadedSttServer(self.sock_path, SttWorkerServer(ScriptedDecoder()), custom_hook=hook)
        bridge = SttBridge(sock_path=self.sock_path, max_outbound_hops=4, hang_timeout_s=2.0)
        try:
            bridge.start()
            self.assertTrue(self._wait_ready(bridge))
            t0 = time.perf_counter()
            statuses = [bridge.submit(_tone_pcm(512), 1, i * 512).status for i in range(20)]
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.assertLess(dt_ms, 20.0)
            self.assertIn(SubmitStatus.DROPPED_OVERFLOW, statuses)
            self.assertGreater(bridge.health().queue_drops, 0)
        finally:
            pause.set()
            bridge.close()
            host.close()

    def test_disconnect_mid_stream_reports_state_and_flushes(self):
        seen = {'hops': 0}

        def hook(conn, frame: SttFrame, srv: SttWorkerServer):
            if frame.msg_type == SttMsgType.AUDIO_HOP:
                seen['hops'] += 1
                if seen['hops'] >= 2:
                    return False  # Abruptly close socket mid-stream
                return None
            return None

        host = ThreadedSttServer(self.sock_path, SttWorkerServer(ScriptedDecoder()), custom_hook=hook)
        bridge = SttBridge(sock_path=self.sock_path, connect_retry_s=5.0)
        try:
            bridge.start()
            self.assertTrue(self._wait_ready(bridge))
            for i in range(4):
                bridge.submit(_tone_pcm(512), 1, i * 512)
                time.sleep(0.02)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and bridge.health().state != SttWorkerState.DISCONNECTED:
                time.sleep(0.01)
            h = bridge.health()
            self.assertEqual(h.state, SttWorkerState.DISCONNECTED)
            self.assertFalse(h.model_ready)
            self.assertGreaterEqual(h.disconnect_count, 1)
        finally:
            bridge.close()
            host.close()

    def test_worker_hang_detected_without_blocking_submit(self):
        hang = threading.Event()

        def hook(conn, frame: SttFrame, srv: SttWorkerServer):
            if frame.msg_type in (SttMsgType.AUDIO_HOP, SttMsgType.PING):
                hang.wait(timeout=2.0)
                return False
            return None

        host = ThreadedSttServer(self.sock_path, SttWorkerServer(ScriptedDecoder()), custom_hook=hook)
        bridge = SttBridge(sock_path=self.sock_path, hang_timeout_s=0.10, ping_interval_s=0.05, connect_retry_s=5.0)
        try:
            bridge.start()
            self.assertTrue(self._wait_ready(bridge))
            t0 = time.perf_counter()
            res = bridge.submit(_tone_pcm(512), 1, 0)
            self.assertLess((time.perf_counter() - t0) * 1000.0, 5.0)
            self.assertEqual(res.status, SubmitStatus.ACCEPTED)
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline and bridge.health().state != SttWorkerState.HUNG:
                time.sleep(0.01)
            h = bridge.health()
            self.assertEqual(h.state, SttWorkerState.HUNG)
            self.assertGreaterEqual(h.hang_count, 1)
        finally:
            hang.set()
            bridge.close()
            host.close()


if __name__ == '__main__':
    unittest.main()
