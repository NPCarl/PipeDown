"""Presets, measurement and private local audition. No audio files are written."""
import json
import math
import os
import statistics
import subprocess as sp
import threading
import time
from array import array
from pathlib import Path
from contextlib import ExitStack
import audio

PRESETS = {
    'Natural': (2, 0, 0., False, True),
    'Warm podcast': (1, 1, 1., False, True),
    'Broadcast': (1, 4, 2., False, True),
    'Crystal clear': (1, 2, .5, False, True),
    'Deep & rich': (1, 3, 1., False, True),
    'Competitive gaming': (0, 2, 0., False, True),
    'Late night': (1, 1, 1., True, True),
    'Meeting room': (0, 0, 1., False, False),
    'Dictation': (2, 2, 2., False, False)
}

def preset(name):
    level, tone, gain, whisper, click = PRESETS[name]
    result = dict(ActivePreset=level, TonePreset=tone, OutputGainDb=gain,
                  WhisperBoostEnabled=whisper, KeyboardClickShaver=click, ClutchScreamTamer=True)
    if tone == 4:
        result.update(EqWarmthDb=2., EqBodyMudDb=-2.5, EqClarityDb=2., EqAirDb=1., EqDeEsserAmount=.6)
    result['ManualDynamics'] = False
    return result

def clients():
    sources = json.loads(audio.pulse('-f','json','list','sources'))
    ids = {str(r['index']) for r in sources if r['name']==audio.SOURCE}
    result = set()
    for row in json.loads(audio.pulse('-f','json','list','source-outputs')):
        if str(row.get('source')) in ids and not row.get('corked'):
            props = row.get('properties', {})
            name = props.get('application.process.binary') or props.get('application.name')
            if name:
                result.add(name.casefold())
    return sorted(result)

def choose(rules, running):
    # One shared mic. The first matching rule wins, even with two clients.
    for app, name in rules:
        if app.casefold() in running and name in PRESETS:
            return name
    return None

def rms(buf):
    x = array('h',buf)
    return 20*math.log10(max(1, math.sqrt(sum(v*v for v in x)/max(len(x),1)))/32768)

class Adaptive:
    def __init__(self):
        self.floor = -65.
        self.frames = []
        self.current = 1

    def apply(self, block, config):
        if not config.get('Adaptive'):
            return config
        self.frames.append(rms(block))
        if len(self.frames) >= 200:
            # Lower decile estimates steady room noise. Ignore sustained loud speech.
            floor = sorted(self.frames)[20]
            self.frames.clear()
            if floor < -28:
                self.floor = .6*self.floor+.4*floor
                if self.floor > -43:
                    self.current = 0
                elif self.floor < -60:
                    self.current = 2
                elif -57 < self.floor < -46:
                    self.current = 1
        return dict(config,ActivePreset=self.current)

def calibrate(raw):
    frames = [raw[i:i+960] for i in range(0,len(raw)-959,960)]
    if len(frames)<2950:
        raise ValueError('Calibration stopped early. Try again.')
    noise = statistics.median(rms(b) for b in frames[:500])
    keys = sorted(audio.level(b) for b in frames[500:1500])[950]
    speech = sorted(audio.level(b) for b in frames[1500:])[int((len(frames)-1500)*.95)]
    peak = max(audio.level(b) for b in frames[1500:])
    if speech < -50 or speech-noise < 8:
        raise ValueError('Speech too quiet. Check the input and speak closer to the microphone.')
    suggested = dict(ActivePreset=0 if noise>-43 else 1 if noise>-58 else 2,
                     OutputGainDb=round(max(-10.,min(9.,-9-speech,-2-peak))*2)/2,
                     KeyboardClickShaver=keys>noise+12,ClutchScreamTamer=True,
                     WhisperBoostEnabled=False,Adaptive=False)
    return suggested, noise, peak, keys

def envelope(raw, bars=112):
    if not raw:
        return []
    step = max(2,len(raw)//(2*bars)*2)
    return [audio.level(raw[i:i+step]) for i in range(0,len(raw),step)][:bars]

def render(raw, ai, config, launch, stop):
    from voicerig import Rack
    # Re-render the same take with fresh DSP state. Include the delayed tail.
    with ExitStack() as stack:
        engine = audio.Neural(launch) if ai else audio.Light()
        stack.callback(engine.close)
        if not config['UniversalVoiceMode'] and not engine.info['target']:
            raise ValueError('Enroll your voice first.')
        result = bytearray()
        adapt = Adaptive()
        rack = Rack(engine.size)
        tail = 14400 + (36*engine.size if config.get('RigOn') else 0)
        for i in range(0,len(raw)+tail,engine.size):
            if stop.is_set():
                raise InterruptedError
            frame = raw[i:i+engine.size].ljust(engine.size,b'\0')
            clean = engine.process(frame,adapt.apply(frame,config),'')
            result.extend(rack.process(clean,config))
        return bytes(result)

def isolation_key(ai, config):
    return ai, {k:v for k,v in config.items() if not k.startswith('Rig')}


class Audition(threading.Thread):
    def __init__(self, source, action, ai, config, sample, notify):
        super().__init__(daemon=True)
        self.source, self.action, self.ai, self.config = source, action, ai, config
        self.side = action
        self.loop = False
        self.sample, self.notify = sample, notify
        self.halt = threading.Event()
        self.children = []

    def launch(self, args, **kw):
        p = sp.Popen(args, **kw)
        self.children.append(p)
        if self.halt.is_set():
            p.terminate()
            raise InterruptedError
        return p

    def stop(self):
        if not self.halt.is_set():
            self.halt.set()
            for p in self.children:
                audio.request_stop(p)

    def playback_blocks(self):
        from voicerig import Rack
        original, isolated = self.sample
        size = 1024 if self.ai else 960
        rack = Rack(size)
        total = max(len(original),len(isolated))
        if not total:
            return
        while True:
            rack.reset()
            for pos in range(0,total,size):
                if self.halt.is_set():
                    raise InterruptedError
                if pos % (10*size) == 0:
                    self.notify('playhead',pos/total)
                # Keep the room history current even on A so switching to B is immediate.
                wet = rack.process(isolated[pos:pos+size].ljust(size,bytes(1)),self.config)
                yield original[pos:pos+size].ljust(size,bytes(1)) if self.side=='original' else wet
            if self.side != 'original' and self.config.get('RigOn'):
                for _ in range(rack.tail_blocks):
                    if self.halt.is_set():
                        raise InterruptedError
                    yield rack.process(bytes(size),self.config)
            if not self.loop:
                break

    def capture(self, seconds):
        if self.source not in audio.inputs():
            raise ValueError('Choose a connected microphone.')
        mic = self.launch(['parec','--raw','--device='+self.source,'--format=s16le',
                           '--channels=1','--rate=48000','--latency-msec=35',
                           '--property=node.dont-reconnect=true'],stdout=sp.PIPE)
        data = bytearray()
        try:
            for n in range(seconds*10):
                block = audio.exact(mic.stdout,9600)
                data.extend(block)
                self.notify('progress', (n+1)/10,audio.level(block))
        finally:
            audio.terminate(mic)
        return bytes(data)

    def run(self):
        value, error = None, ''
        try:
            if self.action == 'calibrate':
                value = calibrate(self.capture(30))
            elif self.action == 'record':
                value = self.capture(10)
            elif self.action == 'render':
                # Cache isolation only. The pad is evaluated during playback.
                value = render(self.sample,self.ai,dict(self.config,RigOn=False),self.launch,self.halt)
            else:
                p = self.launch(['pacat','--raw','--rate=48000','--channels=1',
                                 '--format=s16le','--latency-msec=50'],stdin=sp.PIPE,bufsize=0)
                for block in self.playback_blocks():
                    p.stdin.write(block)
                p.stdin.close()
                p.wait(timeout=3)
                self.notify('playhead',1.)
                if p.returncode:
                    raise ValueError('Playback failed. Check your output device.')
        except BrokenPipeError:
            error = 'Audio worker disconnected. Check your sound device and retry.'
        except Exception as exc:
            error = str(exc) or 'Test interrupted'
        finally:
            # Finish exactly once, including when cleanup of one child fails.
            try:
                for child in self.children:
                    try:
                        audio.terminate(child)
                    except Exception as exc:
                        error = error or f'Audio cleanup failed: {exc}'
            finally:
                if self.halt.is_set():
                    error = 'Canceled'
                self.notify('finish', self.action, None if error else value, error)
