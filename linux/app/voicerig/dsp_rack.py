"""Real-time 48 kHz Cinematic DSP Rack, Living Soundstage Foley Mixer, and Smart Censor Gate."""
from __future__ import annotations

import math
import wave
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


def _biquad_coeffs(kind: str, fs: float, freq: float, q: float = 0.707, gain_db: float = 0.0) -> tuple[float, float, float, float, float]:
    freq = max(20.0, min(fs * 0.45, float(freq)))
    w0 = 2.0 * math.pi * freq / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.1, q))

    if kind == 'highpass':
        b0 = (1.0 + cos_w0) * 0.5
        b1 = -(1.0 + cos_w0)
        b2 = (1.0 + cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    elif kind == 'lowpass':
        b0 = (1.0 - cos_w0) * 0.5
        b1 = 1.0 - cos_w0
        b2 = (1.0 - cos_w0) * 0.5
        a0 = 1.0 + alpha
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha
    else:  # peaking EQ
        a_amp = 10.0 ** (gain_db / 40.0)
        b0 = 1.0 + alpha * a_amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * a_amp
        a0 = 1.0 + alpha / a_amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / a_amp

    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


class BiquadFilter:
    def __init__(self):
        self.coeffs = (1.0, 0.0, 0.0, 0.0, 0.0)
        self.z1 = 0.0
        self.z2 = 0.0
        self._key: tuple | None = None

    def configure(self, kind: str, fs: float, freq: float, q: float = 0.707, gain_db: float = 0.0) -> None:
        key = (kind, round(freq, 1), round(q, 3), round(gain_db, 2))
        if key != self._key:
            self.coeffs = _biquad_coeffs(kind, fs, freq, q, gain_db)
            self._key = key

    def process(self, x: np.ndarray) -> np.ndarray:
        b0, b1, b2, a1, a2 = self.coeffs
        z1, z2 = self.z1, self.z2
        y = np.empty_like(x)
        for i in range(len(x)):
            xi = float(x[i])
            yi = b0 * xi + z1
            z1 = b1 * xi - a1 * yi + z2
            z2 = b2 * xi - a2 * yi
            y[i] = yi
        self.z1, self.z2 = z1, z2
        return y


def _generate_procedural_ir(preset: str, fs: int = 48000) -> np.ndarray:
    """Fast procedural impulse responses for zero-asset convolution reverb."""
    rng = np.random.default_rng(abs(hash(preset)) % (2**32))
    specs = {
        'cockpit': (0.14, 0.008, 0.25),
        'tin_can': (0.18, 0.004, 0.45),
        'rainy_office': (0.35, 0.014, 0.20),
        'cavern': (1.10, 0.028, 0.35),
        'cathedral': (1.60, 0.035, 0.30),
    }
    dur_s, pre_s, bright = specs.get(preset, (0.25, 0.010, 0.20))
    n = int(fs * dur_s)
    t = np.arange(n, dtype=np.float32) / fs
    decay = np.exp(-6.9 * t / max(dur_s, 0.05))
    noise = rng.standard_normal(n).astype(np.float32)
    ir = noise * decay
    # Simple 1-pole damping for natural room warmth
    damp = 1.0 - bright
    for i in range(1, n):
        ir[i] = (1.0 - damp) * ir[i] + damp * ir[i - 1]
    pre_samples = min(n - 1, int(fs * pre_s))
    ir[:pre_samples] *= 0.15
    norm = float(np.sqrt(np.sum(ir * ir)) + 1e-6)
    return (ir / norm).astype(np.float32)


def _load_wav_mono_f32(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    try:
        with wave.open(str(path), 'rb') as wf:
            frames = wf.readframes(wf.getnframes())
            raw = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
            if wf.getnchannels() > 1:
                raw = raw.reshape(-1, wf.getnchannels()).mean(axis=1)
            return raw
    except Exception:
        return None


class PartitionedConvolver:
    """Overlap-add FFT convolver for 512-sample real-time 48 kHz hops."""

    def __init__(self, hop_size: int = 512):
        self.hop = hop_size
        self._preset_key = ''
        self._ir_fft: np.ndarray | None = None
        self._n_fft = 2048
        self._overlap = np.zeros(1, dtype=np.float32)

    def load_ir(self, preset: str, custom_path: Path | None = None) -> None:
        key = f'{preset}:{custom_path}' if custom_path else preset
        if key == self._preset_key:
            return
        self._preset_key = key
        if preset == 'dry' and not (custom_path and custom_path.is_file()):
            self._ir_fft = None
            return
        ir = _load_wav_mono_f32(custom_path) if custom_path else None
        if ir is None:
            ir = _generate_procedural_ir(preset)
        # Cap IR length to 0.75s (36,000 samples) for crisp real-time CPU performance
        ir = ir[:36000]
        total = len(ir) + self.hop - 1
        n_fft = 1 << (total - 1).bit_length()
        self._n_fft = n_fft
        self._ir_fft = np.fft.rfft(ir, n=n_fft)
        self._overlap = np.zeros(n_fft - self.hop, dtype=np.float32)

    def process(self, x: np.ndarray, wet_mix: float) -> np.ndarray:
        if self._ir_fft is None or wet_mix <= 0.001:
            return x
        y_full = np.fft.irfft(np.fft.rfft(x, n=self._n_fft) * self._ir_fft, n=self._n_fft).astype(np.float32)
        wet = y_full[: self.hop] + self._overlap[: self.hop]
        rem = len(self._overlap) - self.hop
        if rem > 0:
            self._overlap[:rem] = self._overlap[self.hop:] + y_full[self.hop : self.hop + rem]
            self._overlap[rem:] = y_full[self.hop + rem : self.hop + len(self._overlap)]
        else:
            self._overlap[:] = y_full[self.hop : self.hop + len(self._overlap)]
        return x * (1.0 - wet_mix) + wet * wet_mix


class LivingSoundstageMixer:
    """Generates or plays contextual ambient foley beds (rain, spaceship hum, cavern wind) with auto-ducking."""

    def __init__(self, sample_rate: int = 48000):
        self.fs = sample_rate
        self._active_bed = ''
        self._target_gain = 0.0
        self._cur_gain = 0.0
        self._rng = np.random.default_rng(42)
        self._phase = 0.0
        self._lp_state = 0.0

    def trigger_bed(self, preset: str, gain_db: float = -24.0) -> None:
        self._active_bed = preset
        self._target_gain = 10.0 ** (gain_db / 20.0) if preset else 0.0

    def clear(self) -> None:
        self._active_bed = ''
        self._target_gain = 0.0

    def mix_into(self, x: np.ndarray, speaking: bool, duck_db: float = -14.0) -> np.ndarray:
        if not self._active_bed and self._cur_gain < 1e-5:
            return x
        n = len(x)
        duck = 1.0 if speaking else (10.0 ** (duck_db / 20.0))
        goal = self._target_gain * duck
        self._cur_gain += (goal - self._cur_gain) * 0.03
        if self._cur_gain < 1e-5:
            return x

        if self._active_bed == 'spaceship_hum':
            t = (np.arange(n, dtype=np.float32) + self._phase) / self.fs
            self._phase = (self._phase + n) % self.fs
            bed = 0.55 * np.sin(2.0 * math.pi * 62.0 * t) + 0.25 * np.sin(2.0 * math.pi * 124.0 * t)
            bed += 0.12 * self._rng.standard_normal(n).astype(np.float32)
        elif self._active_bed == 'cavern_wind':
            raw = self._rng.standard_normal(n).astype(np.float32)
            bed = np.empty(n, dtype=np.float32)
            st = self._lp_state
            for i in range(n):
                st = 0.96 * st + 0.04 * float(raw[i])
                bed[i] = st * 2.5
            self._lp_state = st
        else:  # rain
            raw = self._rng.standard_normal(n).astype(np.float32)
            bed = np.empty(n, dtype=np.float32)
            st = self._lp_state
            for i in range(n):
                st = 0.72 * st + 0.28 * float(raw[i])
                bed[i] = st
            self._lp_state = st

        return x + bed * self._cur_gain


class SmartCensorGate:
    """Toggleable 280 ms lookahead ring buffer that replaces flagged words with sci-fi radio glitch bursts."""

    def __init__(self, sample_rate: int = 48000, hop_size: int = 512):
        self.fs = sample_rate
        self.hop = hop_size
        self._queue: deque[np.ndarray] = deque()
        self._glitch_hops_left = 0
        self._rng = np.random.default_rng(1337)

    def trigger_glitch(self, duration_ms: float = 340.0) -> None:
        hops = max(4, int(round((duration_ms / 1000.0) * self.fs / self.hop)))
        self._glitch_hops_left = max(self._glitch_hops_left, hops)

    def process(self, x: np.ndarray, enabled: bool, lookahead_ms: float = 280.0) -> np.ndarray:
        if not enabled:
            self._queue.clear()
            self._glitch_hops_left = 0
            return x
        target_hops = max(1, int(round((lookahead_ms / 1000.0) * self.fs / self.hop)))
        self._queue.append(x.copy())
        if len(self._queue) <= target_hops:
            return np.zeros_like(x)
        out = self._queue.popleft()
        if self._glitch_hops_left > 0:
            self._glitch_hops_left -= 1
            t = np.arange(len(out), dtype=np.float32) / self.fs
            burst = 0.22 * np.sin(2.0 * math.pi * 1050.0 * t) + 0.16 * self._rng.standard_normal(len(out)).astype(np.float32)
            return burst.astype(np.float32)
        return out


class CinematicDspRack:
    """Shared final 48 kHz DSP chain for both live voice and R9700 AI-generated speech."""

    def __init__(self, sample_rate: int = 48000, hop_size: int = 512):
        self.fs = sample_rate
        self.hop = hop_size
        self._hp = BiquadFilter()
        self._lp = BiquadFilter()
        self._mid = BiquadFilter()
        self._radio_hp = BiquadFilter()
        self._radio_lp = BiquadFilter()
        self._convolver = PartitionedConvolver(hop_size)
        self.foley = LivingSoundstageMixer(sample_rate)
        self._rng = np.random.default_rng(7)
        self._sub_phase = 0.0
        self._was_speaking = False
        self._squelch_tail = np.zeros(0, dtype=np.float32)
        self._comp_gain = 1.0

    def _make_squelch_chirp(self, opening: bool) -> np.ndarray:
        n = int(self.fs * (0.045 if opening else 0.060))
        t = np.arange(n, dtype=np.float32) / self.fs
        f0, f1 = (950.0, 1450.0) if opening else (1200.0, 620.0)
        freq = np.linspace(f0, f1, n, dtype=np.float32)
        env = np.hanning(n).astype(np.float32)
        chirp = 0.18 * np.sin(2.0 * math.pi * np.cumsum(freq) / self.fs) + 0.10 * self._rng.standard_normal(n).astype(np.float32)
        return (chirp * env).astype(np.float32)

    def process(
        self,
        x: np.ndarray,
        profile: dict[str, Any],
        profile_dir: Path | None,
        *,
        rms_db: float,
        speaking: bool,
        f0_hz: float = 0.0,
    ) -> np.ndarray:
        dsp = profile.get('dsp_rack', {})
        y = x.astype(np.float32, copy=True)

        # 1. Core EQ
        eq = dsp.get('eq', {})
        self._hp.configure('highpass', self.fs, float(eq.get('highpass_hz', 90.0)))
        self._lp.configure('lowpass', self.fs, float(eq.get('lowpass_hz', 14000.0)))
        y = self._lp.process(self._hp.process(y))
        mid_db = float(eq.get('mid_presence_db', 0.0))
        if abs(mid_db) > 0.1:
            self._mid.configure('peak', self.fs, float(eq.get('mid_presence_hz', 2500.0)), q=1.2, gain_db=mid_db)
            y = self._mid.process(y)

        # 2. Energy-Reactive FX (Overdrive + Octave-Down Sub-Bass)
        efx = dsp.get('energy_reactive_fx', {})
        if efx.get('enabled', False):
            thresh = float(efx.get('threshold_db', -18.0))
            intensity = max(0.0, min(1.0, (rms_db - thresh + 10.0) / 14.0))
            drive = float(efx.get('drive_amount', 0.0)) * (0.35 + 0.65 * intensity)
            if drive > 0.01:
                gain = 1.0 + drive * 5.0
                y = np.tanh(y * gain) / math.tanh(gain)
            sub_mix = float(efx.get('sub_bass_layer_mix', 0.0))
            if sub_mix > 0.01 and f0_hz > 65.0:
                sub_f = f0_hz * (0.5 if efx.get('sub_bass_octave_down', True) else 1.0)
                t = (np.arange(len(y), dtype=np.float32) + self._sub_phase) / self.fs
                self._sub_phase = (self._sub_phase + len(y)) % self.fs
                amp = float(np.sqrt(np.mean(y * y) + 1e-10))
                y = y + (np.sin(2.0 * math.pi * sub_f * t) * amp * sub_mix * 1.4).astype(np.float32)

        # 3. Radio / Comms Filter + PTT Squelch
        rc = dsp.get('radio_comms', {})
        if rc.get('enabled', False):
            self._radio_hp.configure('highpass', self.fs, float(rc.get('bandpass_low_hz', 320.0)), q=0.9)
            self._radio_lp.configure('lowpass', self.fs, float(rc.get('bandpass_high_hz', 3400.0)), q=0.9)
            y = self._radio_lp.process(self._radio_hp.process(y))
            bits = max(6, min(16, int(rc.get('bitcrush_bits', 12))))
            if bits < 15:
                step = 2.0 ** (bits - 1)
                y = np.round(y * step) / step
            floor_db = float(rc.get('static_floor_db', -54.0))
            if speaking:
                y = y + self._rng.standard_normal(len(y)).astype(np.float32) * (10.0 ** (floor_db / 20.0))
            if rc.get('ptt_squelch_enabled', True) and speaking != self._was_speaking:
                self._squelch_tail = self._make_squelch_chirp(opening=speaking)
            if len(self._squelch_tail) > 0:
                take = min(len(y), len(self._squelch_tail))
                y[:take] += self._squelch_tail[:take]
                self._squelch_tail = self._squelch_tail[take:]
        self._was_speaking = speaking

        # 4. Convolution Reverb (Procedural Presets or Custom WAV IR)
        rv = dsp.get('convolution_reverb', {})
        if rv.get('enabled', False):
            preset = str(rv.get('preset', 'dry'))
            ir_rel = str(rv.get('ir_wav', '')).strip()
            ir_path = (profile_dir / ir_rel) if (profile_dir and ir_rel) else None
            self._convolver.load_ir(preset, ir_path)
            y = self._convolver.process(y, float(rv.get('wet_mix', 0.16)))

        # 5. Living Soundstage Foley Bed
        ls = profile.get('ai_director', {}).get('living_soundstage', {})
        if ls.get('enabled', True):
            y = self.foley.mix_into(y, speaking=speaking, duck_db=float(ls.get('duck_when_silent_db', -14.0)))

        # 6. Dynamics Compressor + Soft Limiter
        dyn = dsp.get('dynamics', {})
        thresh_db = float(dyn.get('compressor_threshold_db', -16.0))
        ratio = max(1.0, float(dyn.get('compressor_ratio', 3.5)))
        blk_rms = float(np.sqrt(np.mean(y * y) + 1e-12))
        blk_db = 20.0 * math.log10(max(blk_rms, 1e-6))
        target_gain = 1.0
        if blk_db > thresh_db:
            over = blk_db - thresh_db
            reduced = over * (1.0 - 1.0 / ratio)
            target_gain = 10.0 ** (-reduced / 20.0)
        self._comp_gain += (target_gain - self._comp_gain) * 0.25
        y *= self._comp_gain

        ceiling = 10.0 ** (float(dyn.get('limiter_ceiling_db', -1.0)) / 20.0)
        return (ceiling * np.tanh(y / max(ceiling, 0.1))).astype(np.float32)
