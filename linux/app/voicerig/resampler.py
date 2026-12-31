"""Stateful phase-preserving 48 kHz <-> 16 kHz FIR resamplers.

PipeWire delivers 48 kHz mono blocks of 480 samples (10.0 ms) or 512 samples
(10.67 ms). Because 512 is not divisible by 3 (512 = 170 * 3 + 2), naive
per-hop decimation drops 2 samples every block and introduces phase drift.

These resamplers maintain both the FIR anti-aliasing filter state (zi) and the
3-sample decimation phase carry across hops so zero samples are ever dropped
and phase remains continuous across 480- and 512-sample frames.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter, lfilter_zi

RATE_48K = 48000
RATE_16K = 16000
FACTOR = 3  # Exact integer ratio 48000 / 16000


class StatefulResampler48To16:
    """Anti-aliased 3:1 decimator (48 kHz -> 16 kHz) preserving filter and decimation phase."""

    def __init__(self, num_taps: int = 63):
        if num_taps % 2 == 0:
            num_taps += 1
        self.num_taps = num_taps
        # Linear-phase lowpass below 16 kHz Nyquist (7.2 kHz cutoff @ 48 kHz)
        self._taps = firwin(num_taps, cutoff=7200.0, fs=RATE_48K, window=('kaiser', 7.0)).astype(np.float64)
        self._zi_template = np.zeros(num_taps - 1, dtype=np.float64)
        self.group_delay_samples_48k = (num_taps - 1) // 2
        self.group_delay_ms = (self.group_delay_samples_48k / RATE_48K) * 1000.0
        self.reset()

    def reset(self) -> None:
        self._zi = self._zi_template.copy()
        self._phase = 0  # Next sample index mod 3 to keep (0, 1, or 2)

    def process(self, pcm_48k: np.ndarray) -> np.ndarray:
        """Decimate a 48 kHz float32 hop to 16 kHz float32 with zero dropped samples."""
        x = np.asarray(pcm_48k, dtype=np.float64)
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        y, self._zi = lfilter(self._taps, [1.0], x, zi=self._zi)
        start = self._phase
        if start >= y.size:
            self._phase = start - y.size
            return np.empty(0, dtype=np.float32)
        out = y[start::FACTOR]
        # Advance phase so the next hop picks up exactly 3 samples after the last kept sample
        last_kept = start + (out.size - 1) * FACTOR
        self._phase = (last_kept + FACTOR) - y.size
        return out.astype(np.float32, copy=False)


class StatefulResampler16To48:
    """Anti-imaged 1:3 interpolator (16 kHz -> 48 kHz) preserving filter state."""

    def __init__(self, num_taps: int = 63):
        if num_taps % 2 == 0:
            num_taps += 1
        self.num_taps = num_taps
        # Gain of 3.0 compensates for zero-insertion energy loss
        self._taps = (FACTOR * firwin(num_taps, cutoff=7200.0, fs=RATE_48K, window=('kaiser', 7.0))).astype(np.float64)
        self._zi_template = np.zeros(num_taps - 1, dtype=np.float64)
        self.group_delay_samples_48k = (num_taps - 1) // 2
        self.group_delay_ms = (self.group_delay_samples_48k / RATE_48K) * 1000.0
        self.reset()

    def reset(self) -> None:
        self._zi = self._zi_template.copy()

    def process(self, pcm_16k: np.ndarray) -> np.ndarray:
        """Interpolate a 16 kHz float32 hop to 48 kHz float32 preserving filter continuity."""
        x = np.asarray(pcm_16k, dtype=np.float64)
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        up = np.zeros(x.size * FACTOR, dtype=np.float64)
        up[::FACTOR] = x
        y, self._zi = lfilter(self._taps, [1.0], up, zi=self._zi)
        return y.astype(np.float32, copy=False)


class StatefulRationalResampler:
    """Exact phase-preserving rational resampler (e.g. 40 kHz RVC v2 -> 48 kHz PipeWire = 6:5).

    Uses zero-insertion by `up`, stateful Kaiser-windowed FIR filtering, and exact
    modulo-`down` decimation phase tracking across arbitrarily sized hops.
    """

    def __init__(self, src_rate: int, dst_rate: int, taps_per_phase: int = 16):
        from math import gcd
        g = gcd(int(src_rate), int(dst_rate))
        self.up = int(dst_rate) // g
        self.down = int(src_rate) // g
        self.src_rate = int(src_rate)
        self.dst_rate = int(dst_rate)
        self.identity = (self.up == 1 and self.down == 1)
        if not self.identity:
            num_taps = 2 * taps_per_phase * max(self.up, self.down) + 1
            cutoff = 0.45 / max(self.up, self.down)
            self._taps = (self.up * firwin(num_taps, cutoff=cutoff, window=('kaiser', 7.0))).astype(np.float64)
            self._zi_template = np.zeros(num_taps - 1, dtype=np.float64)
            self.group_delay_ms = (((num_taps - 1) / 2.0) / (self.src_rate * self.up)) * 1000.0
        else:
            self._taps = np.array([1.0], dtype=np.float64)
            self._zi_template = np.empty(0, dtype=np.float64)
            self.group_delay_ms = 0.0
        self.reset()

    def reset(self) -> None:
        self._zi = self._zi_template.copy()
        self._phase = 0

    def process(self, pcm: np.ndarray) -> np.ndarray:
        x = np.asarray(pcm, dtype=np.float64)
        if x.size == 0:
            return np.empty(0, dtype=np.float32)
        if self.identity:
            return x.astype(np.float32, copy=False)
        up_buf = np.zeros(x.size * self.up, dtype=np.float64)
        up_buf[::self.up] = x
        y, self._zi = lfilter(self._taps, [1.0], up_buf, zi=self._zi)
        start = self._phase
        if start >= y.size:
            self._phase = start - y.size
            return np.empty(0, dtype=np.float32)
        out = y[start::self.down]
        last_kept = start + (out.size - 1) * self.down
        self._phase = (last_kept + self.down) - y.size
        return out.astype(np.float32, copy=False)
