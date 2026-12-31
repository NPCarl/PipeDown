#!/usr/bin/env python3
"""Opt-in local GPU benchmark for PipeDown VoiceRig RVC v2 (GTX 1660 SUPER 6 GB, FP16).

This script is NOT run during unit tests and NEVER downloads models automatically.
It requires real local RVC v2 ONNX weights + CUDAExecutionProvider on device 0 and
reports:
  - GPU name, compute capability, total/peak VRAM (MiB)
  - Exact latency budget breakdown (hop, block, lookahead, crossfade, resampler)
  - Time to first non-silent converted audio (ms)
  - Per-hop and per-inference-block latency (p50 / p95 / p99 / max ms)
  - Real-time underrun count and underrun rate against the 48 kHz hop budget
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_WORKER_DIR = Path(__file__).resolve().parent
if str(_WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(_WORKER_DIR))

from rvc_v2_cuda import (  # noqa: E402
    CudaWorkerError,
    RvcV2Config,
    RvcV2CudaPipeline,
    query_nvidia_smi,
)


def main() -> int:
    ap = argparse.ArgumentParser(description='Opt-in local GTX 1660 SUPER RVC v2 FP16 benchmark')
    ap.add_argument('--rvc-onnx', required=True, help='Path to RVC v2 SynthesizerTrnMs768NSFsid ONNX')
    ap.add_argument('--contentvec-onnx', required=True, help='Path to ContentVec 768-L12 ONNX')
    ap.add_argument('--rmvpe-onnx', required=True, help='Path to RMVPE ONNX')
    ap.add_argument('--faiss-index', default='', help='Optional FAISS .index path')
    ap.add_argument('--model-sr', type=int, default=48000, choices=(40000, 48000))
    ap.add_argument('--frame-size', type=int, default=512, choices=(480, 512))
    ap.add_argument('--block-ms', type=float, default=80.0)
    ap.add_argument('--duration-s', type=float, default=10.0)
    ap.add_argument('--pitch', type=float, default=0.0)
    ap.add_argument('--device', type=int, default=0)
    args = ap.parse_args()

    cfg = RvcV2Config(
        rvc_onnx=args.rvc_onnx,
        contentvec_onnx=args.contentvec_onnx,
        rmvpe_onnx=args.rmvpe_onnx,
        faiss_index=args.faiss_index,
        model_sample_rate=args.model_sr,
        frame_samples_48k=args.frame_size,
        block_ms=args.block_ms,
        device_id=args.device,
        precision='fp16',
    )

    try:
        pipe = RvcV2CudaPipeline(cfg)
    except CudaWorkerError as exc:
        print(json.dumps({'ok': False, 'error_code': exc.code.value, 'detail': exc.detail}, indent=2))
        return 2

    hop_budget_ms = (args.frame_size / 48000.0) * 1000.0
    total_hops = max(1, int(round(args.duration_s * 48000.0 / args.frame_size)))
    t_all = np.arange(total_hops * args.frame_size, dtype=np.float32) / 48000.0
    # Synthetic voiced test signal (150 Hz + harmonics) so RMVPE + ContentVec exercise active frames
    synth = (
        0.30 * np.sin(2.0 * np.pi * 150.0 * t_all)
        + 0.12 * np.sin(2.0 * np.pi * 300.0 * t_all)
        + 0.06 * np.sin(2.0 * np.pi * 450.0 * t_all)
    ).astype(np.float32)

    hop_times_ms: list[float] = []
    infer_times_ms: list[float] = []
    underruns = 0
    peak_vram_mb = pipe.device_info.vram_used_mb
    first_audio_ms: float | None = None
    stream_start = time.perf_counter()

    for i in range(total_hops):
        hop = synth[i * args.frame_size : (i + 1) * args.frame_size]
        t0 = time.perf_counter()
        out, infer_ms = pipe.process_hop_48k(hop, pitch_semitones=args.pitch)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        hop_times_ms.append(dt_ms)
        if infer_ms > 0.0:
            infer_times_ms.append(infer_ms)
            if infer_ms > args.block_ms:
                underruns += 1
        if first_audio_ms is None and float(np.max(np.abs(out))) > 1e-4:
            first_audio_ms = (time.perf_counter() - stream_start) * 1000.0
        if i % 25 == 0:
            smi = query_nvidia_smi(args.device)
            if smi:
                peak_vram_mb = max(peak_vram_mb, smi[3])

    arr_hop = np.array(hop_times_ms, dtype=np.float64)
    arr_inf = np.array(infer_times_ms or [0.0], dtype=np.float64)
    report = {
        'ok': True,
        'gpu': {
            'name': pipe.device_info.name,
            'compute_cap': f'{pipe.device_info.compute_cap[0]}.{pipe.device_info.compute_cap[1]}',
            'vram_total_mb': pipe.device_info.vram_total_mb,
            'peak_vram_mb': round(peak_vram_mb, 1),
            'precision': 'fp16',
        },
        'config': {
            'model_sr': args.model_sr,
            'frame_samples_48k': args.frame_size,
            'hop_budget_ms': round(hop_budget_ms, 2),
            'block_ms': args.block_ms,
            'total_hops': total_hops,
        },
        'latency_budget_ms': pipe.latency_budget_ms(),
        'measured': {
            'time_to_first_audio_ms': round(first_audio_ms, 2) if first_audio_ms is not None else None,
            'hop_p50_ms': round(float(np.percentile(arr_hop, 50)), 2),
            'hop_p95_ms': round(float(np.percentile(arr_hop, 95)), 2),
            'hop_p99_ms': round(float(np.percentile(arr_hop, 99)), 2),
            'hop_max_ms': round(float(np.max(arr_hop)), 2),
            'block_infer_p50_ms': round(float(np.percentile(arr_inf, 50)), 2),
            'block_infer_p95_ms': round(float(np.percentile(arr_inf, 95)), 2),
            'block_infer_p99_ms': round(float(np.percentile(arr_inf, 99)), 2),
            'block_infer_max_ms': round(float(np.max(arr_inf)), 2),
            'underrun_count': underruns,
            'underrun_rate': round(underruns / max(1, len(infer_times_ms)), 4),
        },
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
