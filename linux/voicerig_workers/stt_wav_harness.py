#!/usr/bin/env python3
"""Standalone wall-clock WAV streaming harness for PipeDown VoiceRig CPU STT.

Feeds a local WAV file into `SttBridge` -> `stt_worker_cpu.py` at real wall-clock
pace (480 or 512 samples @ 48 kHz) WITHOUT opening a microphone.

Reports:
  - latency_to_first_partial_ms (wall-clock from first speech/stream start)
  - finalization_latency_ms (wall-clock from end of audio to final event)
  - submit_p50_ms / submit_p95_ms / submit_p99_ms / submit_max_ms
  - worker + bridge CPU time and CPU%
  - queue_drops and discontinuity_count
  - word error rate (WER) when --reference-text is provided
  - explicit 280 ms Smart Censor feasibility verdict (never promises censorship
    when measured latency cannot support a 280 ms lookahead budget)
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

_APP_DIR = Path(__file__).resolve().parents[1] / 'app'
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from voicerig.stt_bridge import (  # noqa: E402
    STT_SAMPLE_RATE,
    SttBridge,
    SttEvent,
    SttWorkerState,
    SubmitStatus,
)


def _load_wav_48k_s16le(wav_path: Path) -> bytes:
    with wave.open(str(wav_path), 'rb') as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f'Expected 16-bit PCM WAV, got {sw * 8}-bit')
    samples = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    if sr != STT_SAMPLE_RATE:
        from scipy.signal import resample_poly
        from math import gcd
        g = gcd(sr, STT_SAMPLE_RATE)
        samples = resample_poly(samples, STT_SAMPLE_RATE // g, sr // g).astype(np.float32)
    return np.clip(np.rint(samples * 32768.0), -32768, 32767).astype('<i2').tobytes()


def _word_error_rate(reference: str, hypothesis: str) -> float:
    ref = [w.strip('.,!?;:"\'').lower() for w in reference.split() if w.strip()]
    hyp = [w.strip('.,!?;:"\'').lower() for w in hypothesis.split() if w.strip()]
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / float(len(ref))


def _proc_cpu_seconds(pid: int) -> float | None:
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().split()
        utime = int(fields[13])
        stime = int(fields[14])
        clk = os.sysconf(os.sysconf_names['SC_CLK_TCK'])
        return (utime + stime) / float(clk)
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description='Wall-clock WAV harness for PipeDown CPU STT')
    ap.add_argument('--wav', type=Path, required=True, help='Local input WAV file')
    ap.add_argument('--model-dir', type=Path, required=True, help='Local sherpa-onnx Zipformer model directory')
    ap.add_argument('--hop-size', type=int, default=512, choices=(480, 512))
    ap.add_argument('--trailing-silence-s', type=float, default=1.2, help='Trailing silence to trigger endpoint')
    ap.add_argument('--reference-text', default='', help='Optional reference transcript for WER calculation')
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()

    pcm_speech = _load_wav_48k_s16le(args.wav)
    speech_samples = len(pcm_speech) // 2
    silence_bytes = bytes(int(round(args.trailing_silence_s * STT_SAMPLE_RATE)) * 2)
    total_pcm = pcm_speech + silence_bytes
    hop_bytes = args.hop_size * 2
    n_hops = len(total_pcm) // hop_bytes
    hop_period_s = args.hop_size / float(STT_SAMPLE_RATE)

    worker_script = Path(__file__).resolve().parent / 'stt_worker_cpu.py'
    with tempfile.TemporaryDirectory(prefix='pipedown_stt_harness_') as td:
        sock_path = Path(td) / 'stt_cpu.sock'
        proc = subprocess.Popen(
            [
                sys.executable,
                str(worker_script),
                '--socket',
                str(sock_path),
                '--model-dir',
                str(args.model_dir),
                '--threads',
                str(args.threads),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        bridge = SttBridge(sock_path=sock_path, hang_timeout_s=2.0)
        try:
            # Wait for worker socket + handshake
            deadline = time.monotonic() + 15.0
            while not sock_path.exists() and time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'Worker exited early: {proc.stderr.read()}')
                time.sleep(0.05)

            bridge.start()
            while time.monotonic() < deadline:
                h = bridge.health()
                if h.state in (SttWorkerState.READY, SttWorkerState.MODEL_MISSING, SttWorkerState.FAILED):
                    break
                time.sleep(0.05)

            h = bridge.health()
            if h.state != SttWorkerState.READY:
                print(json.dumps({'ok': False, 'state': h.state.value, 'error': h.last_error}, indent=2))
                return 2

            submit_ms: list[float] = []
            events: list[SttEvent] = []
            first_partial_ms: float | None = None
            last_final_mono: float | None = None
            speech_end_mono: float | None = None
            drops = 0

            cpu_bridge_0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime
            cpu_worker_0 = _proc_cpu_seconds(proc.pid) or 0.0
            t_start = time.monotonic()
            gen = 1
            sample_cursor = 0

            for i in range(n_hops):
                target_t = t_start + i * hop_period_s
                sleep_s = target_t - time.monotonic()
                if sleep_s > 0:
                    time.sleep(sleep_s)

                chunk = total_pcm[i * hop_bytes : (i + 1) * hop_bytes]
                ts0 = time.perf_counter()
                res = bridge.submit(chunk, gen, sample_cursor)
                submit_ms.append((time.perf_counter() - ts0) * 1000.0)
                if res.status != SubmitStatus.ACCEPTED:
                    drops += 1
                sample_cursor += args.hop_size
                if speech_end_mono is None and sample_cursor >= speech_samples:
                    speech_end_mono = time.monotonic()

                for ev in bridge.poll():
                    events.append(ev)
                    now_m = time.monotonic()
                    if ev.event_type == 'partial' and first_partial_ms is None:
                        first_partial_ms = (now_m - t_start) * 1000.0
                    elif ev.event_type == 'final':
                        last_final_mono = now_m

            # Drain briefly for any final event arriving at end of trailing silence
            drain_end = time.monotonic() + 0.5
            while time.monotonic() < drain_end:
                for ev in bridge.poll():
                    events.append(ev)
                    now_m = time.monotonic()
                    if ev.event_type == 'partial' and first_partial_ms is None:
                        first_partial_ms = (now_m - t_start) * 1000.0
                    elif ev.event_type == 'final':
                        last_final_mono = now_m
                time.sleep(0.02)

            wall_s = time.monotonic() - t_start
            cpu_bridge_1 = resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime
            cpu_worker_1 = _proc_cpu_seconds(proc.pid) or cpu_worker_0
            total_cpu_s = (cpu_bridge_1 - cpu_bridge_0) + max(0.0, cpu_worker_1 - cpu_worker_0)

            finals = [e.text for e in events if e.event_type == 'final' and e.text]
            partials = [e for e in events if e.event_type == 'partial']
            transcript = ' '.join(finals) if finals else (partials[-1].text if partials else '')
            finalization_ms = (
                (last_final_mono - speech_end_mono) * 1000.0
                if (last_final_mono is not None and speech_end_mono is not None)
                else None
            )

            # Conservative 280 ms censor feasibility check:
            # First partial must arrive well under 280 ms (leaving >= 40 ms margin for keyword match + crossfade)
            censor_feasible = (first_partial_ms is not None) and (first_partial_ms <= 240.0) and (drops == 0)
            arr = np.array(submit_ms or [0.0], dtype=np.float64)
            report = {
                'ok': True,
                'evidence_type': 'real_sherpa_onnx_cpu_decoding',
                'wav': str(args.wav),
                'speech_duration_s': round(speech_samples / float(STT_SAMPLE_RATE), 3),
                'hop_size': args.hop_size,
                'latency_to_first_partial_ms': round(first_partial_ms, 2) if first_partial_ms is not None else None,
                'finalization_latency_ms': round(finalization_ms, 2) if finalization_ms is not None else None,
                'submit_p50_ms': round(float(np.percentile(arr, 50)), 4),
                'submit_p95_ms': round(float(np.percentile(arr, 95)), 4),
                'submit_p99_ms': round(float(np.percentile(arr, 99)), 4),
                'submit_max_ms': round(float(np.max(arr)), 4),
                'cpu_time_s': round(total_cpu_s, 3),
                'cpu_percent_of_1_core': round((total_cpu_s / max(wall_s, 1e-6)) * 100.0, 1),
                'queue_drops': drops,
                'health_drops': bridge.health().queue_drops,
                'partial_count': len(partials),
                'final_count': len(finals),
                'transcript': transcript,
                'wer': round(_word_error_rate(args.reference_text, transcript), 4) if args.reference_text else None,
                'censor_280ms_feasible': censor_feasible,
                'censor_280ms_note': (
                    'Measured first-partial latency fits inside 280 ms lookahead budget with >=40 ms margin.'
                    if censor_feasible
                    else 'Measured latency does NOT prove reliable 280 ms lookahead censorship; do not promise real-time word censorship at 280 ms.'
                ),
            }
            print(json.dumps(report, indent=2))
            return 0
        finally:
            bridge.close()
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == '__main__':
    sys.exit(main())
