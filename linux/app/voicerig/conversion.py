"""Optional pre-DSP VoiceRig RVC lane. No model loading or socket reads on audio."""
from __future__ import annotations

import math
import os
from pathlib import Path

from .vc_bridge import AsyncVcBridge
from .vc_protocol import SUPPORTED_FRAME_SIZES, WorkerState


class LiveRvc:
    """One model and hop size per session. Call start/close outside audio callbacks.

    The default 100% replacement never mixes in mic PCM. Lower mix values
    explicitly permit natural speech, aligned to successfully inferred blocks.
    """

    def __init__(self, folder, frame_samples=512, *, model_rate=48000, speaker_id=0, socket_path=None):
        if frame_samples not in SUPPORTED_FRAME_SIZES:
            raise ValueError('RVC needs 480 or 512 samples per hop')
        self._silent = bytes(2 * frame_samples)
        self._bridge = None
        self._started = False
        self._error = ''
        self._blended = False
        if not folder:
            self._error = 'Select an RVC model folder'
            return
        root = Path(folder).expanduser().resolve()
        paths = dict(rvc_onnx=root/'rvc_v2_net_g.onnx',
                     contentvec_onnx=root/'contentvec_768_l12.onnx',
                     rmvpe_onnx=root/'rmvpe.onnx')
        missing = [p.name for p in paths.values() if not p.is_file() or p.stat().st_size == 0]
        if missing:
            self._error = 'Missing ' + ', '.join(missing)
            return
        if model_rate not in (40000,48000) or type(speaker_id) is not int or speaker_id < 0:
            self._error = 'Unsupported RVC sample rate or speaker ID'
            return
        if socket_path is None:
            run = os.environ.get('XDG_RUNTIME_DIR')
            if not run:
                self._error = 'XDG_RUNTIME_DIR unavailable'
                return
            socket_path = Path(run)/'pipedown-voicerig'/'vc_cuda.sock'
        config = {key:str(p) for key,p in paths.items()}
        config.update(backend='rvc_v2_onnx_fp16', precision='fp16', frame_samples=frame_samples,
                      model_sample_rate=model_rate, speaker_id=speaker_id)
        self._bridge = AsyncVcBridge(socket_path,frame_samples=frame_samples,model_config=config,
                                     max_outbound=12,max_inbound=12)

    def start(self):
        if self._bridge and not self._started:
            self._bridge.start()
            self._started = True

    @property
    def ready(self):
        return self._started and self._bridge.stats().state == WorkerState.READY

    @property
    def status(self):
        if self._error:
            return self._error
        if not self._started:
            return 'RVC off'
        stats = self._bridge.stats()
        if stats.state != WorkerState.READY:
            return 'RVC ' + stats.state.value + ' · ' + (stats.last_error_detail or 'output muted')
        return (f'RVC ready · {stats.last_infer_ms:.1f} ms inference · '
                f'{stats.underrun_blocks} underruns · {stats.saturation_drops} queue drops')

    def process(self, pcm, pitch=0.0, mix=1.0, *, preserve=False):
        if not self._started or len(pcm) != len(self._silent):
            return self._silent
        if not (math.isfinite(pitch) and math.isfinite(mix) and 0 <= mix <= 1):
            self.reset('invalid_controls')
            return self._silent
        # Purge any queued mixed speech when switching to full replacement.
        if self._blended and mix == 1 and not preserve:
            self.reset('full_replacement')
        self._blended = bool(preserve or mix < 1)
        return self._bridge.process_block(pcm,replace_voice=True,
                                          pitch_semitones=max(-12.,min(12.,pitch)),mix=mix)

    def reset(self, reason='manual'):
        if self._started:
            self._bridge.reset(reason)
        self._blended = False

    def close(self):
        if self._started:
            self.reset('close')
            self._started = False
            self._bridge.close()
