"""Real-time Emotion Preservation (voiced/unvoiced & laugh detector) + Actor-Driven Register Triggers."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class FrameAnalysis:
    rms_db: float
    f0_hz: float
    f0_confidence: float
    voiced_prob: float
    zcr_variance: float
    is_laugh_or_unvoiced: bool
    dry_bypass_ratio: float
    active_trigger: str


class EmotionAndActorGate:
    """Computes fast 48 kHz pitch, voiced/unvoiced confidence, laugh bursts, and actor-driven overrides."""

    def __init__(self, sample_rate: int = 48000):
        self.sample_rate = sample_rate
        # Keep 1,024 samples (~21.3 ms) for reliable pitch down to ~65 Hz
        self._pitch_buf = np.zeros(1024, dtype=np.float32)
        self._zcr_hist = np.zeros(12, dtype=np.float32)
        self._zcr_idx = 0
        self._bypass_env = 0.0
        self._trigger_hold_ms: dict[str, float] = {}
        self._active_trigger = ''

        # Pitch search lags at 16 kHz decimated (3x downsample): 65 Hz .. 450 Hz
        self._min_lag = int(16000 / 450)  # 35
        self._max_lag = int(16000 / 65)   # 246

    def analyze(self, hop_f32: np.ndarray, profile: dict[str, Any]) -> tuple[FrameAnalysis, dict[str, Any]]:
        n = len(hop_f32)
        hop_ms = (n / self.sample_rate) * 1000.0

        # Update rolling pitch window
        if n >= len(self._pitch_buf):
            self._pitch_buf[:] = hop_f32[-len(self._pitch_buf):]
        else:
            self._pitch_buf[:-n] = self._pitch_buf[n:]
            self._pitch_buf[-n:] = hop_f32

        rms = float(np.sqrt(np.mean(hop_f32 * hop_f32) + 1e-12))
        rms_db = 20.0 * math.log10(max(rms, 1e-6))

        # Zero-crossing rate & short-term variance (laughs/breaths have bursty ZCR variance)
        zcr = float(np.mean(hop_f32[:-1] * hop_f32[1:] < 0.0)) if n > 1 else 0.0
        self._zcr_hist[self._zcr_idx] = zcr
        self._zcr_idx = (self._zcr_idx + 1) % len(self._zcr_hist)
        zcr_var = float(np.std(self._zcr_hist))

        f0_hz, f0_conf = self._estimate_f0()
        voiced_prob = max(0.0, min(1.0, (f0_conf - 0.15) / 0.55)) if rms_db > -52.0 else 0.0

        emo = profile.get('emotion_preservation', {})
        emo_enabled = bool(emo.get('enabled', True))
        f0_thresh = float(emo.get('f0_confidence_threshold', 0.42))
        unvoiced_mix = float(emo.get('unvoiced_bypass_mix', 0.80))
        laugh_cfg = emo.get('laugh_burst_detector', {})
        laugh_enabled = bool(laugh_cfg.get('enabled', True))
        laugh_thresh = float(laugh_cfg.get('zero_crossing_variance_threshold', 0.28))
        laugh_ratio = float(laugh_cfg.get('blend_dry_ratio', 0.65))

        is_unvoiced = rms_db > -54.0 and f0_conf < f0_thresh
        is_laugh = laugh_enabled and rms_db > -40.0 and zcr_var > laugh_thresh

        target_bypass = 0.0
        if emo_enabled:
            if is_unvoiced:
                target_bypass = max(target_bypass, unvoiced_mix)
            if is_laugh:
                target_bypass = max(target_bypass, laugh_ratio)

        attack_ms = max(5.0, float(laugh_cfg.get('attack_ms', 15.0)))
        release_ms = max(20.0, float(laugh_cfg.get('release_ms', 140.0)))
        alpha = 1.0 - math.exp(-hop_ms / (attack_ms if target_bypass > self._bypass_env else release_ms))
        self._bypass_env += (target_bypass - self._bypass_env) * alpha

        # Evaluate Actor-Driven Register Triggers (Core #1)
        dsp_overrides: dict[str, Any] = {}
        active_name = ''
        actor_cfg = profile.get('actor_morph', {})
        if actor_cfg.get('enabled', True):
            for trig in actor_cfg.get('register_triggers', []):
                name = str(trig.get('name', 'trigger'))
                cond = trig.get('condition', {})
                matched = rms_db > -55.0
                if 'rms_db_below' in cond:
                    matched = matched and rms_db < float(cond['rms_db_below'])
                if 'rms_db_above' in cond:
                    matched = matched and rms_db > float(cond['rms_db_above'])
                if 'voiced_prob_below' in cond:
                    matched = matched and voiced_prob < float(cond['voiced_prob_below'])
                if 'f0_hz_below' in cond:
                    matched = matched and f0_hz > 50.0 and f0_hz < float(cond['f0_hz_below'])
                if 'f0_hz_above' in cond:
                    matched = matched and f0_hz > float(cond['f0_hz_above'])

                held = self._trigger_hold_ms.get(name, 0.0)
                if matched:
                    held = min(2000.0, held + hop_ms)
                else:
                    held = max(0.0, held - hop_ms * 1.5)
                self._trigger_hold_ms[name] = held

                if held >= float(cond.get('hold_ms', 120.0)):
                    active_name = name
                    override = trig.get('override', {})
                    if isinstance(override.get('dsp_patch'), dict):
                        dsp_overrides.update(override['dsp_patch'])
                    break

        self._active_trigger = active_name
        return (
            FrameAnalysis(
                rms_db=rms_db,
                f0_hz=f0_hz,
                f0_confidence=f0_conf,
                voiced_prob=voiced_prob,
                zcr_variance=zcr_var,
                is_laugh_or_unvoiced=is_unvoiced or is_laugh,
                dry_bypass_ratio=float(self._bypass_env),
                active_trigger=active_name,
            ),
            dsp_overrides,
        )

    def _estimate_f0(self) -> tuple[float, float]:
        """Lightweight decimated autocorrelation F0 estimator (<0.15 ms on CPU)."""
        # Simple 3x boxcar decimation 48 kHz -> 16 kHz (341 samples)
        trimmed = self._pitch_buf[:1023].reshape(341, 3).mean(axis=1)
        x = trimmed - np.mean(trimmed)
        energy = float(np.dot(x, x))
        if energy < 1e-6:
            return 0.0, 0.0

        # FFT autocorrelation
        n_fft = 1024
        spec = np.fft.rfft(x, n=n_fft)
        acf = np.fft.irfft(spec * np.conj(spec), n=n_fft)[: self._max_lag + 1]
        if acf[0] <= 1e-9:
            return 0.0, 0.0
        acf /= acf[0]

        window = acf[self._min_lag : self._max_lag + 1]
        if len(window) == 0:
            return 0.0, 0.0
        rel_idx = int(np.argmax(window))
        conf = float(window[rel_idx])
        if conf < 0.20:
            return 0.0, max(0.0, conf)
        lag = self._min_lag + rel_idx
        return 16000.0 / float(lag), max(0.0, min(1.0, conf))
