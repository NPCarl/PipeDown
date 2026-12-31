"""Session-local routing. Worker startup, files and HTTP stay outside the audio loop."""
from collections import deque
from pathlib import Path
import os
import re
import subprocess
import sys
import tempfile
import threading
import numpy as np

from .stt_bridge import SttBridge, SubmitStatus

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT/'voicerig_workers'/'stt_worker_cpu.py'
if not WORKER.exists():
    WORKER = ROOT.parent/'voicerig_workers'/'stt_worker_cpu.py'
MODEL = Path(os.environ.get('VOICERIG_STT_MODEL_DIR', ROOT/'stt-model' if (ROOT/'stt-model').exists()
                            else Path.home()/'.local/share/pipedown/voicerig/models/sherpa-onnx-streaming-zipformer-en-2023-06-26'))


class Delay:
    """Replace only the still-buffered portion of a detected word. Report late hits."""
    def __init__(self):
        self.delay = 13440
        self.pending = bytearray(self.delay*2)
        self.ranges = deque(maxlen=64)
        self.late = 0
        self.beep = (4800*np.sin(2*np.pi*1000*np.arange(48)/48000)).astype('<i2').tobytes()*24

    def mark(self, start, now):
        if start < now-self.delay:
            self.late += 1
        self.ranges.append((start,start+19200))

    def process(self, pcm, first):
        self.pending.extend(pcm)
        n = len(pcm)
        out = self.pending[:n]
        del self.pending[:n]
        origin = first-self.delay
        while self.ranges and self.ranges[0][1] <= origin:
            self.ranges.popleft()
        for a,b in self.ranges:
            lo,hi = max(a,origin),min(b,origin+n//2)
            if lo < hi:
                offset = 2*((lo-a)%48)
                out[2*(lo-origin):2*(hi-origin)] = self.beep[offset:offset+2*(hi-lo)]
        return bytes(out)


class LiveBus:
    def __init__(self, options, size):
        self.options = options
        self.bridge = self.process = self.tmp = self.voice = self.speech = None
        self.epoch = self.cursor = self.bed = self.until = 0
        self.caption = self.error = ''
        self.seen = set()
        self.blocked = set(re.findall(r"[\w']+", options.get('words','').casefold()))
        self.delay = Delay() if self.blocked else None
        self.suspended = False
        try:
            if options.get('rvc'):
                from .conversion import LiveRvc
                self.voice = LiveRvc(options['rvc'],frame_samples=size//2)
                self.voice.start()
            if options.get('reference'):
                from .speech import SpeechDirector
                self.speech = SpeechDirector()
                self.speech.configure(mode=options['mode'],reference_wav=options['reference'],
                                      style=options['style'],language=options['language'])
                self.speech.probe()
            if options.get('listen'):
                if not WORKER.is_file() or not MODEL.is_dir():
                    raise RuntimeError('English STT model or worker missing. Check VOICERIG_STT_MODEL_DIR.')
                self.tmp = tempfile.TemporaryDirectory(dir=os.environ.get('XDG_RUNTIME_DIR'),prefix='vr-')
                sock = Path(self.tmp.name)/'ears.sock'
                py = os.getenv('VOICERIG_STT_PYTHON',sys.executable)
                self.process = subprocess.Popen([py,str(WORKER),'--socket',str(sock),'--model-dir',str(MODEL)],
                                                stdout=subprocess.DEVNULL)
                self.bridge = SttBridge(sock_path=sock,hang_timeout_s=2,max_outbound_hops=36)
                self.bridge.start()
        except Exception:
            self.close()
            raise

    def close(self):
        if self.bridge:
            self.bridge.close()
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.tmp:
            self.tmp.cleanup()
        if self.voice:
            self.voice.close()
        if self.speech:
            self.speech.close()

    def reset(self):
        self.epoch += 1
        self.cursor = self.bed = self.until = 0
        self.caption = ''
        self.seen.clear()
        self.suspended = True
        if self.delay:
            self.delay = Delay()
        if self.bridge:
            self.bridge.reset(self.epoch)
        if self.voice:
            self.voice.reset()
        if self.speech:
            self.speech.reset()

    def status(self):
        lines = []
        if self.bridge:
            h = self.bridge.health()
            state = h.state.value
            if self.process.poll() is not None:
                state = 'worker exited'
            lines.append(f'English STT · {state} · {h.queue_drops} dropped')
        if self.voice:
            lines.append(self.voice.status)
        if self.speech:
            lines.append(self.speech.status)
        if self.delay:
            lines.append(f'Experimental bleep · {self.delay.late} late detections')
        return '   /   '.join(lines)

    def event(self,ev):
        if ev.generation != self.epoch or ev.event_type=='reset':
            return
        self.caption = ev.text[-300:]
        if self.delay:
            for word in ev.words or ():
                key = (ev.utterance_id,word['start_sample'])
                if word['word'].casefold() in self.blocked and key not in self.seen:
                    self.seen.add(key)
                    self.delay.mark(word['start_sample'],self.cursor)
        if ev.event_type=='final':
            self.seen.clear()
            if self.options.get('stage'):
                for word in re.findall(r"[\w']+",ev.text.lower()):
                    cue = {'rain':1,'storm':1,'cockpit':2,'spaceship':2,'cave':3,'cavern':3,'quiet':0}.get(word)
                    if cue is not None:
                        self.bed,self.until = cue,self.cursor+48000*12
            if self.speech:
                self.speech.feed(ev.text,final=True)

    def route(self, pcm, cfg, rack):
        self.suspended = False
        first = self.cursor
        self.cursor += len(pcm)//2
        if self.bridge:
            result = self.bridge.submit(pcm,self.epoch,first)
            if result.status == SubmitStatus.DROPPED_OVERFLOW:
                self.reset()
                return bytes(len(pcm)),cfg
            for event in self.bridge.poll():
                self.event(event)
        if self.options.get('stage') and self.cursor < self.until:
            cfg = dict(cfg,RigBed=self.bed)
        injected = self.speech.read(len(pcm)) if self.speech else None
        if injected is not None:
            return injected,cfg
        if self.voice:
            mix = cfg.get('RigMix',1.)
            if cfg.get('RigPreserve'):
                mix *= 1-getattr(rack,'dry_ratio',0.)
            pcm = self.voice.process(pcm,pitch=cfg.get('RigPitch',0.),mix=mix,preserve=cfg.get('RigPreserve',False))
        if self.delay:
            pcm = self.delay.process(pcm,first)
        return pcm,cfg
