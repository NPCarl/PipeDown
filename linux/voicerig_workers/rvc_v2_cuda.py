"""Real RVC v2 CUDA FP16 inference pipeline for NVIDIA GTX 1660 SUPER (6 GB, sm_75).

Model & Weight Specification (RVC v2 ONNX, FP16 on CUDAExecutionProvider):
  1. Feature encoder : ContentVec 768-L12 ONNX (`contentvec_768_l12.onnx`)
     - Input  : `source` (or first input) float32/float16 [1, T_16k] at 16 kHz
     - Output : float32/float16 [1, T_50hz, 768] (320-sample hop @ 16 kHz = 20 ms)
     - Upsampled 2x along time to 100 Hz ([1, 2*T_50hz, 768]) to align with RMVPE.
  2. Pitch extractor : RMVPE ONNX (`rmvpe.onnx`)
     - Input  : log-mel spectrogram float32/float16 [1, 128, T_mel_pad]
                (16 kHz, n_fft=1024, hop=160, win=1024, fmin=30, fmax=8000,
                T_mel padded to multiple of 32 for the 5-stage U-Net)
     - Output : pitch salience [1, T_mel_pad, 360] -> decoded to continuous F0 (Hz)
                at 100 Hz (10 ms hop), shifted by semitones, and quantized to
                RVC v2 mel-scale coarse pitch `pitch` int64 [1, T_f0] in [0..255].
  3. Synthesizer     : RVC v2 `SynthesizerTrnMs768NSFsid` ONNX (`rvc_v2_net_g.onnx`)
     - Inputs :
         phone         : float16/float32 [1, T_f0, 768]
         phone_lengths : int64           [1]
         pitch         : int64           [1, T_f0]
         pitchf        : float32         [1, T_f0]
         ds            : int64           [1]
         rnd           : float16/float32 [1, 192, T_f0]
     - Output :
         audio         : float32/float16 [1, 1, T_out] where
                         T_out = T_f0 * (model_sr // 100) (480 @ 48 kHz, 400 @ 40 kHz).
  4. Optional index  : FAISS IVF 768-dim `.index` file (blended when `faiss` installed
     and `index_rate > 0`).

Hard constraints:
  - Strictly pins CUDA device 0 (`CUDA_VISIBLE_DEVICES=0`), FP16 only, NO BF16.
  - NEVER falls back to CPUExecutionProvider or resampling/pitch-shift stubs.
  - NEVER downloads weights automatically.
  - Seed-VC is explicitly rejected as experimental/unvalidated on this path.
"""
from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Import phase-preserving resamplers from app/voicerig
import sys
_APP_DIR = Path(__file__).resolve().parents[1] / 'app'
if not (_APP_DIR / "voicerig").is_dir():
    _APP_DIR = _APP_DIR.parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from voicerig.resampler import (  # noqa: E402
    RATE_16K,
    RATE_48K,
    StatefulRationalResampler,
    StatefulResampler48To16,
)
from voicerig.vc_protocol import ErrorCode, SUPPORTED_FRAME_SIZES  # noqa: E402

SUPPORTED_RVC_MODEL_RATES = (40000, 48000)
MIN_COMPUTE_CAP = (7, 5)  # Turing sm_75 (GTX 1660 SUPER / 1660 Ti / RTX 20xx+)
MIN_VRAM_MB = 4096

# RMVPE constants (standard 16 kHz, 128-mel, 360-bin 20-cent pitch grid)
RMVPE_N_FFT = 1024
RMVPE_HOP = 160
RMVPE_N_MELS = 128
RMVPE_FMIN = 30.0
RMVPE_FMAX = 8000.0
RMVPE_N_CLASS = 360
RMVPE_F0_MIN = 32.70319566257483  # C1
RMVPE_CENTS_PER_BIN = 20.0
RMVPE_THRESHOLD = 0.03


class CudaWorkerError(RuntimeError):
    """Explicit structured worker failure (never hidden behind a CPU fallback)."""

    def __init__(self, code: ErrorCode, detail: str):
        super().__init__(detail)
        self.code = code
        self.detail = detail


@dataclass(slots=True)
class CudaDeviceInfo:
    device_id: int
    name: str
    compute_cap: tuple[int, int]
    vram_total_mb: int
    vram_used_mb: float
    fp16_supported: bool
    bf16_allowed: bool = False


def query_nvidia_smi(device_id: int = 0) -> tuple[str, tuple[int, int], int, float] | None:
    """Query NVIDIA GPU metadata via nvidia-smi without requiring PyTorch."""
    try:
        out = subprocess.check_output(
            [
                'nvidia-smi',
                f'--id={int(device_id)}',
                '--query-gpu=name,compute_cap,memory.total,memory.used',
                '--format=csv,noheader,nounits',
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            return None
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(',')]
        if len(parts) < 4:
            return None
        name = parts[0]
        cc_parts = parts[1].split('.')
        compute_cap = (int(cc_parts[0]), int(cc_parts[1]))
        vram_total = int(float(parts[2]))
        vram_used = float(parts[3])
        return name, compute_cap, vram_total, vram_used
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def probe_cuda_device(device_id: int = 0, *, require_bf16: bool = False) -> CudaDeviceInfo:
    """Strictly verify CUDAExecutionProvider + Turing+ GPU (>= sm_75, >= 4 GB VRAM, FP16, no BF16)."""
    if require_bf16:
        raise CudaWorkerError(
            ErrorCode.UNSUPPORTED_GPU,
            'BF16 is explicitly disallowed on GTX 1660 SUPER (Turing sm_75); use FP16.',
        )
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise CudaWorkerError(
            ErrorCode.CUDA_UNAVAILABLE,
            f'onnxruntime-gpu is not installed in venv-cuda: {exc}',
        ) from exc

    providers = ort.get_available_providers()
    if 'CUDAExecutionProvider' not in providers:
        raise CudaWorkerError(
            ErrorCode.CUDA_UNAVAILABLE,
            f'CUDAExecutionProvider unavailable (found providers: {providers}). '
            'CPU substitution is strictly disabled.',
        )

    smi = query_nvidia_smi(device_id)
    if smi is None:
        raise CudaWorkerError(
            ErrorCode.UNSUPPORTED_GPU,
            f'Unable to query NVIDIA GPU device {device_id} via nvidia-smi.',
        )
    name, cc, vram_total, vram_used = smi
    if cc < MIN_COMPUTE_CAP:
        raise CudaWorkerError(
            ErrorCode.UNSUPPORTED_GPU,
            f'GPU {name} compute capability {cc[0]}.{cc[1]} is below required '
            f'{MIN_COMPUTE_CAP[0]}.{MIN_COMPUTE_CAP[1]} (Turing FP16).',
        )
    if vram_total < MIN_VRAM_MB:
        raise CudaWorkerError(
            ErrorCode.UNSUPPORTED_GPU,
            f'GPU {name} has {vram_total} MiB VRAM (minimum {MIN_VRAM_MB} MiB required).',
        )
    return CudaDeviceInfo(
        device_id=device_id,
        name=name,
        compute_cap=cc,
        vram_total_mb=vram_total,
        vram_used_mb=vram_used,
        fp16_supported=True,
        bf16_allowed=False,
    )


def _hz_to_mel_slaney(f: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    mels = np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-8) / min_log_hz) / logstep, f / f_sp)
    return mels


def _mel_to_hz_slaney(m: np.ndarray) -> np.ndarray:
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f_sp * m)


def build_rmvpe_mel_basis() -> np.ndarray:
    """Build 128-bin Slaney-normalized mel filterbank for RMVPE (16 kHz, n_fft=1024, 30..8000 Hz)."""
    n_freqs = RMVPE_N_FFT // 2 + 1
    fft_freqs = np.linspace(0.0, RATE_16K / 2.0, n_freqs)
    mel_min = float(_hz_to_mel_slaney(np.array([RMVPE_FMIN]))[0])
    mel_max = float(_hz_to_mel_slaney(np.array([RMVPE_FMAX]))[0])
    mel_pts = np.linspace(mel_min, mel_max, RMVPE_N_MELS + 2)
    hz_pts = _mel_to_hz_slaney(mel_pts)
    weights = np.zeros((RMVPE_N_MELS, n_freqs), dtype=np.float32)
    fdiff = np.diff(hz_pts)
    for i in range(RMVPE_N_MELS):
        lower = (fft_freqs - hz_pts[i]) / max(fdiff[i], 1e-8)
        upper = (hz_pts[i + 2] - fft_freqs) / max(fdiff[i + 1], 1e-8)
        enorm = 2.0 / max(hz_pts[i + 2] - hz_pts[i], 1e-8)
        weights[i] = np.maximum(0.0, np.minimum(lower, upper)) * enorm
    return weights


def extract_rmvpe_mel(audio_16k: np.ndarray, mel_basis: np.ndarray, hann_win: np.ndarray) -> tuple[np.ndarray, int]:
    """Compute RMVPE log-mel [1, 128, T_pad] padded to a multiple of 32 frames."""
    pad = RMVPE_N_FFT // 2
    x = np.pad(audio_16k.astype(np.float32, copy=False), (pad, pad), mode='reflect')
    n_frames = 1 + (len(x) - RMVPE_N_FFT) // RMVPE_HOP
    strides = (x.strides[0] * RMVPE_HOP, x.strides[0])
    frames = np.lib.stride_tricks.as_strided(x, shape=(n_frames, RMVPE_N_FFT), strides=strides)
    spec = np.abs(np.fft.rfft(frames * hann_win[None, :], axis=1)).astype(np.float32)  # [T, 513]
    mel = np.matmul(mel_basis, spec.T)  # [128, T]
    log_mel = np.log(np.clip(mel, 1e-5, None)).astype(np.float32)
    pad_t = (32 - (n_frames % 32)) % 32
    if pad_t:
        log_mel = np.pad(log_mel, ((0, 0), (0, pad_t)), mode='reflect')
    return log_mel[None, :, :], n_frames


def decode_rmvpe_salience(salience: np.ndarray, n_frames: int, threshold: float = RMVPE_THRESHOLD) -> np.ndarray:
    """Decode RMVPE [1, T_pad, 360] salience into continuous F0 (Hz) [n_frames]."""
    sal = np.asarray(salience[0, :n_frames], dtype=np.float32)
    cents_mapping = np.arange(RMVPE_N_CLASS, dtype=np.float32) * RMVPE_CENTS_PER_BIN + 1997.3794084376191
    center = np.argmax(sal, axis=1)
    # Local 9-bin weighted average around peak
    f0 = np.zeros(n_frames, dtype=np.float32)
    for t in range(n_frames):
        c = int(center[t])
        lo = max(0, c - 4)
        hi = min(RMVPE_N_CLASS, c + 5)
        w = sal[t, lo:hi]
        if float(np.max(w)) <= threshold:
            continue
        denom = float(np.sum(w))
        if denom > 1e-8:
            cents = float(np.sum(w * cents_mapping[lo:hi]) / denom)
            f0[t] = 10.0 * (2.0 ** (cents / 1200.0))
    return f0


def quantize_rvc_pitch(f0_hz: np.ndarray, pitch_semitones: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Shift continuous F0 by semitones and quantize to RVC v2 mel-scale coarse pitch [0..255]."""
    f0 = f0_hz.astype(np.float32, copy=True)
    if abs(pitch_semitones) > 1e-4:
        voiced = f0 > 0.0
        f0[voiced] *= float(2.0 ** (pitch_semitones / 12.0))
    f0_min = 50.0
    f0_max = 1100.0
    f0_mel_min = 1127.0 * np.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * np.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    coarse = np.zeros_like(f0, dtype=np.int64)
    mask = f0 > 0.0
    if np.any(mask):
        scaled = (f0_mel[mask] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        coarse[mask] = np.clip(np.rint(scaled), 1, 255).astype(np.int64)
    return coarse, f0


def sola_crossfade(prev_tail: np.ndarray, new_chunk: np.ndarray, fade_len: int, search_len: int = 192) -> np.ndarray:
    """Synchronized Overlap-Add (SOLA) crossfade at 48 kHz to eliminate hop-boundary phase clicks."""
    if fade_len <= 0 or prev_tail.size < fade_len or new_chunk.size < fade_len + search_len:
        return new_chunk
    # Find best correlation offset in [0, search_len]
    ref = prev_tail[-fade_len:]
    best_off = 0
    best_score = -1e30
    ref_norm = float(np.linalg.norm(ref)) + 1e-8
    for off in range(0, search_len + 1, 4):
        cand = new_chunk[off : off + fade_len]
        score = float(np.dot(ref, cand)) / (ref_norm * (float(np.linalg.norm(cand)) + 1e-8))
        if score > best_score:
            best_score = score
            best_off = off
    aligned = new_chunk[best_off:]
    ramp = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
    out = aligned.copy()
    out[:fade_len] = ref * (1.0 - ramp) + aligned[:fade_len] * ramp
    return out


def _ort_dtype(ort_type: str) -> np.dtype:
    if 'float16' in ort_type:
        return np.float16
    if 'int64' in ort_type:
        return np.int64
    return np.float32


@dataclass(slots=True)
class RvcV2Config:
    backend: str = 'rvc_v2_onnx_fp16'
    rvc_onnx: str = ''
    contentvec_onnx: str = ''
    rmvpe_onnx: str = ''
    faiss_index: str = ''
    model_sample_rate: int = 48000
    speaker_id: int = 0
    frame_samples_48k: int = 512
    block_ms: float = 80.0
    left_context_ms: float = 320.0
    right_lookahead_ms: float = 20.0
    crossfade_ms: float = 10.0
    device_id: int = 0
    precision: str = 'fp16'

    def validate(self) -> None:
        if self.backend == 'seed_vc':
            raise CudaWorkerError(
                ErrorCode.EXPERIMENTAL_BACKEND,
                'Seed-VC is experimental and unvalidated; use backend="rvc_v2_onnx_fp16".',
            )
        if self.backend != 'rvc_v2_onnx_fp16':
            raise CudaWorkerError(
                ErrorCode.MODEL_INVALID,
                f'Unsupported VC backend "{self.backend}"; expected "rvc_v2_onnx_fp16".',
            )
        if self.precision.lower() != 'fp16':
            raise CudaWorkerError(
                ErrorCode.UNSUPPORTED_GPU,
                f'Precision "{self.precision}" rejected; GTX 1660 SUPER requires FP16 (no BF16).',
            )
        if self.model_sample_rate not in SUPPORTED_RVC_MODEL_RATES:
            raise CudaWorkerError(
                ErrorCode.MODEL_INVALID,
                f'Unsupported RVC v2 sample rate {self.model_sample_rate} (expected {SUPPORTED_RVC_MODEL_RATES}).',
            )
        if self.frame_samples_48k not in SUPPORTED_FRAME_SIZES:
            raise CudaWorkerError(
                ErrorCode.SAMPLE_COUNT_MISMATCH,
                f'Unsupported frame size {self.frame_samples_48k} (expected {SUPPORTED_FRAME_SIZES}).',
            )
        for label, p in (
            ('rvc_onnx', self.rvc_onnx),
            ('contentvec_onnx', self.contentvec_onnx),
            ('rmvpe_onnx', self.rmvpe_onnx),
        ):
            if not p or not Path(p).is_file():
                raise CudaWorkerError(
                    ErrorCode.MODEL_MISSING,
                    f'Required RVC v2 weight file missing ({label}): {p!r}. Automatic downloads are disabled.',
                )


class RvcV2CudaPipeline:
    """End-to-end streaming RVC v2 ONNX FP16 pipeline pinned to CUDA device 0."""

    def __init__(self, cfg: RvcV2Config):
        cfg.validate()
        if cfg.device_id != 0 or not (20 <= cfg.block_ms <= 240 and cfg.block_ms % 10 == 0
                and 100 <= cfg.left_context_ms <= 2000 and 0 <= cfg.right_lookahead_ms <= 500
                and 0 <= cfg.crossfade_ms <= cfg.block_ms):
            raise CudaWorkerError(ErrorCode.MODEL_INVALID,'Unsupported device or streaming geometry')
        self.cfg = cfg
        self.device_info = probe_cuda_device(cfg.device_id, require_bf16=(cfg.precision.lower() == 'bf16'))

        import onnxruntime as ort

        if hasattr(ort,'preload_dlls'):
            ort.preload_dlls(directory='')
        cuda_opts = {
            'device_id': int(cfg.device_id),
            'arena_extend_strategy': 'kSameAsRequested',
            'cudnn_conv_algo_search': 'HEURISTIC',
            'do_copy_in_default_stream': True,
        }
        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_opts.add_session_config_entry('session.disable_cpu_ep_fallback','1')
        providers = [('CUDAExecutionProvider', cuda_opts)]

        self._cv_sess = ort.InferenceSession(cfg.contentvec_onnx, sess_options=sess_opts, providers=providers)
        self._rmvpe_sess = ort.InferenceSession(cfg.rmvpe_onnx, sess_options=sess_opts, providers=providers)
        self._rvc_sess = ort.InferenceSession(cfg.rvc_onnx, sess_options=sess_opts, providers=providers)

        # Verify CUDAExecutionProvider actually bound (no silent CPU fallback)
        for name, sess in (('contentvec', self._cv_sess), ('rmvpe', self._rmvpe_sess), ('rvc_v2', self._rvc_sess)):
            sess.disable_fallback()
            if 'CUDAExecutionProvider' not in sess.get_providers():
                raise CudaWorkerError(
                    ErrorCode.CUDA_UNAVAILABLE,
                    f'Session "{name}" did not bind CUDAExecutionProvider (bound: {sess.get_providers()}).',
                )

        # Validate RVC v2 ONNX input names
        self._rvc_inputs = {inp.name: inp for inp in self._rvc_sess.get_inputs()}
        required_inputs = {'phone', 'phone_lengths', 'pitch', 'pitchf', 'ds', 'rnd'}
        missing = required_inputs - set(self._rvc_inputs)
        if missing:
            raise CudaWorkerError(
                ErrorCode.MODEL_INVALID,
                f'RVC v2 ONNX missing required inputs {sorted(missing)} (found {sorted(self._rvc_inputs)}).',
            )

        for name in ('phone','rnd'):
            if self._rvc_inputs[name].type != 'tensor(float16)':
                raise CudaWorkerError(ErrorCode.MODEL_INVALID, f'Expected FP16 RVC {name} tensor')
        self._cv_in = self._cv_sess.get_inputs()[0]
        self._rmvpe_in = self._rmvpe_sess.get_inputs()[0]

        for inp in (self._cv_in, self._rmvpe_in, self._rvc_inputs['pitchf']):
            if inp.type not in ('tensor(float)','tensor(float16)'):
                raise CudaWorkerError(ErrorCode.MODEL_INVALID,f'Invalid feature input {inp.type}')

        # Optional FAISS index
        self._faiss_index = None
        if cfg.faiss_index and Path(cfg.faiss_index).is_file():
            try:
                import faiss
                self._faiss_index = faiss.read_index(cfg.faiss_index)
            except Exception as exc:
                raise CudaWorkerError(ErrorCode.MODEL_INVALID,f'Cannot load FAISS index: {exc}') from exc
        elif cfg.faiss_index:
            raise CudaWorkerError(ErrorCode.MODEL_MISSING,'Requested FAISS index is missing')

        # Signal processing state
        self._resamp_in = StatefulResampler48To16()
        self._resamp_out = StatefulRationalResampler(cfg.model_sample_rate, RATE_48K)
        self._mel_basis = build_rmvpe_mel_basis()
        self._hann = np.hanning(RMVPE_N_FFT).astype(np.float32)

        self._block_16k = int(round(cfg.block_ms * RATE_16K / 1000.0))
        self._left_16k = int(round(cfg.left_context_ms * RATE_16K / 1000.0))
        self._right_16k = int(round(cfg.right_lookahead_ms * RATE_16K / 1000.0))
        self._window_16k = self._left_16k + self._block_16k + self._right_16k
        self._block_48k = int(round(cfg.block_ms * RATE_48K / 1000.0))
        self._fade_48k = int(round(cfg.crossfade_ms * RATE_48K / 1000.0))
        self._rng = np.random.default_rng(2026)

        self._ring_16k = np.zeros(self._window_16k, dtype=np.float32)
        self._dry_context = np.zeros(self._window_16k*3,dtype=np.float32)
        self._sola_tail = np.zeros(self._fade_48k, dtype=np.float32)
        self._out_fifo = np.empty(0, dtype=np.float32)

        self.warmup_infer_ms = self._warmup()
        self.reset()

    def _warmup(self) -> float:
        """Run 2 CUDA warm-up forward passes so cuDNN/arena allocations finish before READY."""
        dummy_16k = np.zeros(self._window_16k, dtype=np.float32)
        times = []
        for _ in range(2):
            t0 = time.perf_counter()
            self._infer_window_16k(dummy_16k, pitch_semitones=0.0, index_rate=0.0, protect=0.33)
            times.append((time.perf_counter() - t0) * 1000.0)
        return times[-1]

    def reset(self) -> None:
        self._resamp_in.reset()
        self._resamp_out.reset()
        self._ring_16k.fill(0.0)
        self._pending = np.empty(0,dtype=np.float32)
        self._dry_context.fill(0.0)
        self._mix_context = np.ones_like(self._dry_context)
        self._pending_mix = np.empty(0,dtype=np.float32)
        self._last_mix = 1.0
        self._sola_tail.fill(0.0)
        # One full inference block guarantees phase-independent startup for 512 sample hops.
        self._out_fifo = np.zeros(self._block_48k,dtype=np.float32)

    def latency_budget_ms(self) -> dict[str, float]:
        resamp_ms = self._resamp_in.group_delay_ms + self._resamp_out.group_delay_ms
        total = self.cfg.block_ms + self.cfg.right_lookahead_ms + self.cfg.crossfade_ms + resamp_ms + self.warmup_infer_ms
        return {
            'hop_ms': round((self.cfg.frame_samples_48k / RATE_48K) * 1000.0, 2),
            'block_ms': float(self.cfg.block_ms),
            'left_context_ms': float(self.cfg.left_context_ms),
            'right_lookahead_ms': float(self.cfg.right_lookahead_ms),
            'crossfade_ms': float(self.cfg.crossfade_ms),
            'resampler_group_delay_ms': round(resamp_ms, 2),
            'warmup_infer_ms': round(self.warmup_infer_ms, 2),
            'total_nominal_ms': round(total, 2),
        }

    def _infer_window_16k(
        self,
        window_16k: np.ndarray,
        *,
        pitch_semitones: float,
        index_rate: float,
        protect: float,
    ) -> np.ndarray:
        # 1. ContentVec 768-L12 (16 kHz -> 50 Hz -> 2x upsample to 100 Hz)
        cv_dtype = _ort_dtype(self._cv_in.type)
        cv_in = window_16k[None, :].astype(cv_dtype, copy=False)
        feats_50hz = np.asarray(self._cv_sess.run(None, {self._cv_in.name: cv_in})[0], dtype=np.float32)
        feats_100hz = np.repeat(feats_50hz, 2, axis=1)  # [1, 2*T_50hz, 768]

        # 2. Optional FAISS retrieval blend
        if self._faiss_index is not None and index_rate > 0.01:
            q = np.ascontiguousarray(feats_100hz[0], dtype=np.float32)
            dists, idxs = self._faiss_index.search(q, k=8)
            weights = 1.0 / np.maximum(dists, 1e-6)
            weights /= np.sum(weights, axis=1, keepdims=True)
            reconstructed = np.zeros_like(q)
            for i in range(q.shape[0]):
                vecs = np.stack([self._faiss_index.reconstruct(int(j)) for j in idxs[i]], axis=0)
                reconstructed[i] = np.sum(vecs * weights[i, :, None], axis=0)
            feats_100hz[0] = (1.0 - index_rate) * q + index_rate * reconstructed

        # 3. RMVPE pitch extraction (16 kHz -> log-mel -> 360-bin salience -> F0 Hz @ 100 Hz)
        log_mel, n_mel_frames = extract_rmvpe_mel(window_16k, self._mel_basis, self._hann)
        rmvpe_dtype = _ort_dtype(self._rmvpe_in.type)
        salience = self._rmvpe_sess.run(None, {self._rmvpe_in.name: log_mel.astype(rmvpe_dtype, copy=False)})[0]
        f0_hz = decode_rmvpe_salience(salience, n_mel_frames)
        coarse_pitch, pitchf = quantize_rvc_pitch(f0_hz, pitch_semitones=pitch_semitones)

        # 4. Exact frame alignment between ContentVec (100 Hz) and RMVPE (100 Hz)
        t_frames = min(feats_100hz.shape[1], len(coarse_pitch))
        phone = feats_100hz[:, :t_frames, :]
        pitch = coarse_pitch[:t_frames][None, :]
        pitchf_arr = pitchf[:t_frames][None, :]

        # Protect unvoiced consonants from over-blending
        if protect < 0.5 and self._faiss_index is not None:
            unvoiced = (pitchf_arr[0] <= 0.0).astype(np.float32)[:, None]
            phone[0] = phone[0] * (1.0 - unvoiced * (0.5 - protect))

        # 5. RVC v2 SynthesizerTrnMs768NSFsid ONNX forward pass on CUDA
        phone_dtype = _ort_dtype(self._rvc_inputs['phone'].type)
        rnd_dtype = _ort_dtype(self._rvc_inputs['rnd'].type)
        rnd = self._rng.standard_normal((1, 192, t_frames)).astype(rnd_dtype)
        feed = {
            'phone': phone.astype(phone_dtype, copy=False),
            'phone_lengths': np.array([t_frames], dtype=np.int64),
            'pitch': pitch.astype(np.int64, copy=False),
            'pitchf': pitchf_arr.astype(_ort_dtype(self._rvc_inputs['pitchf'].type), copy=False),
            'ds': np.array([int(self.cfg.speaker_id)], dtype=np.int64),
            'rnd': rnd,
        }
        audio_out = np.asarray(self._rvc_sess.run(None, feed)[0], dtype=np.float32).reshape(-1)
        # These windows overlap. Never seed the beginning with the end of the previous window.
        self._resamp_out.reset()
        return self._resamp_out.process(audio_out)

    def process_hop_48k(
        self,
        hop_48k: np.ndarray,
        *,
        pitch_semitones: float = 0.0,
        index_rate: float = 0.0,
        protect: float = 0.33,
        mix: float = 1.0,
    ) -> tuple[np.ndarray, float]:
        """Process one 48 kHz mono float32 hop (480 or 512 samples). Returns (hop_out, infer_ms)."""
        if hop_48k.size != self.cfg.frame_samples_48k:
            raise CudaWorkerError(
                ErrorCode.SAMPLE_COUNT_MISMATCH,
                f'Expected {self.cfg.frame_samples_48k} samples, got {hop_48k.size}.',
            )
        t0 = time.perf_counter()
        if not (0 <= mix <= 1 and -12 <= pitch_semitones <= 12 and np.isfinite(hop_48k).all()):
            raise CudaWorkerError(ErrorCode.MODEL_INVALID, 'Invalid mix, pitch or PCM')
        # Accumulate exactly one block at 48 kHz. Shifting the model window by
        # every hop before slicing would jitter by 256 samples every other
        # inference for 512-sample hops with an 80 ms block.
        self._pending = np.concatenate((self._pending,hop_48k))
        # Keep expressive controls aligned with their input, including short
        # unvoiced segments which can be shorter than a synthesis block.
        curve = np.linspace(self._last_mix,mix,hop_48k.size,dtype=np.float32)
        self._pending_mix = np.concatenate((self._pending_mix,curve))
        self._last_mix = mix
        infer_ms = 0.0
        if self._pending.size >= self._block_48k:
            block = self._pending[:self._block_48k]
            self._pending = self._pending[self._block_48k:]
            self._dry_context[:-self._block_48k] = self._dry_context[self._block_48k:]
            self._dry_context[-self._block_48k:] = block
            self._mix_context[:-self._block_48k] = self._mix_context[self._block_48k:]
            self._mix_context[-self._block_48k:] = self._pending_mix[:self._block_48k]
            self._pending_mix = self._pending_mix[self._block_48k:]
            self._ring_16k[:-self._block_16k] = self._ring_16k[self._block_16k:]
            self._ring_16k[-self._block_16k:] = self._resamp_in.process(block)
            full = self._infer_window_16k(self._ring_16k,pitch_semitones=pitch_semitones,
                                          index_rate=index_rate,protect=protect)
            end = full.size - self._right_16k*3
            start = end - self._block_48k - self._fade_48k - 192
            if start < 0 or not np.isfinite(full).all():
                raise CudaWorkerError(ErrorCode.INFERENCE_FAILED,'Invalid synthesis window')
            chunk = full[start:end]
            blended = sola_crossfade(self._sola_tail,chunk,self._fade_48k)
            emitted = blended[:self._block_48k]
            self._sola_tail = blended[self._block_48k:self._block_48k+self._fade_48k].copy()
            if np.any(self._mix_context < 1.0):
                # Explicit blend only after successful inference. Align the dry
                # channel to the same SOLA offset and source sample interval.
                aligned = start + chunk.size - blended.size - self._resamp_in.group_delay_samples_48k
                dry = self._dry_context[aligned:aligned+self._block_48k]
                if dry.size != emitted.size:
                    raise CudaWorkerError(ErrorCode.INFERENCE_FAILED,'Dry alignment outside context')
                amount = self._mix_context[aligned:aligned+self._block_48k]
                emitted = amount*emitted + (1.0-amount)*dry
            self._out_fifo = np.concatenate((self._out_fifo,emitted))
            infer_ms = (time.perf_counter()-t0)*1000
        n = self.cfg.frame_samples_48k
        out = self._out_fifo[:n]
        self._out_fifo = self._out_fifo[n:]
        return np.clip(out,-1.,1.), infer_ms
