"""Linux transport and two explicitly selected processing engines."""
from collections import deque
import ctypes as ct
import fcntl
import json
import math
import os
import queue
import select
import shlex
from concurrent.futures import ThreadPoolExecutor
import struct
import subprocess as sp
import tempfile
import threading
import time
from array import array
from contextlib import contextmanager, ExitStack, suppress
from pathlib import Path

DATA = Path(os.getenv('XDG_DATA_HOME') or Path.home()/'.local/share')/'pipedown'
ENGINE = DATA/'ai/Engine'
BUNDLED = Path(__file__).resolve().parent/'ai/Engine'
if BUNDLED.is_file():
    ENGINE = BUNDLED
PROFILE = DATA/'profiles.json'
SOURCE = 'pipedown_mic'
DEFAULT = dict(UniversalVoiceMode=True, ActivePreset=1, TonePreset=0, MicType=2,
               KeyboardClickShaver=True, WhisperBoostEnabled=False, ClutchScreamTamer=True,
               BlockedVoiceEnabled=True, OutputGainDb=1.5, TargetVoiceSensitivity=.32,
               BlockedVoiceThreshold=.36, EqWarmthDb=0., EqBodyMudDb=0., EqClarityDb=0.,
               EqAirDb=0., EqDeEsserAmount=.45, EcoIdleGpuSleep=True)


def pulse(*args):
    result = sp.run(['pactl', *args], capture_output=True, text=True, timeout=4)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or 'Audio server unavailable')
    return result.stdout.strip()


def inputs(rows=None):
    if rows is None:
        rows = json.loads(pulse('-f', 'json', 'list', 'sources'))
    return {r['name']: r.get('description') or r['name'] for r in rows
            if not r['name'].startswith('pipedown_echo_') and r['name'] != SOURCE and not r['name'].endswith('.monitor')
            and r.get('monitor_of_sink') in (None, 'n/a', 4294967295, '4294967295')}


class CleanupError(RuntimeError):
    pass


@contextmanager
def virtual():
    runtime = os.environ['XDG_RUNTIME_DIR']
    if any(r['name'] == SOURCE for r in json.loads(pulse('-f', 'json', 'list', 'sources'))):
        raise RuntimeError('PipeDown microphone already exists. Close other instances or see recovery in README.')
    with tempfile.TemporaryDirectory(prefix='pipedown-', dir=runtime) as folder:
        fifo = folder + '/voice'
        module = pulse('load-module', 'module-pipe-source', 'source_name='+SOURCE,
                       'source_properties=device.description=PipeDown_Microphone',
                       'file='+fifo, 'format=s16le', 'rate=48000', 'channels=1',
                       'channel_map=mono')
        try:
            deadline = time.monotonic()+4
            while True:
                try:
                    fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise RuntimeError('Audio server did not open the microphone FIFO')
                    time.sleep(.04)
            try:
                # Bound queued sound when an application pauses consumption.
                try:
                    fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, 4096)
                except OSError:
                    pass
                # A suspended source can keep old speech queued indefinitely.
                # Drain the stale backlog on overflow before sending current sound.
                drain = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
                try:
                    yield fd, drain
                finally:
                    os.close(drain)
            finally:
                os.close(fd)
        finally:
            try:
                remove_source(module, fifo)
            except Exception as exc:
                raise CleanupError(f'Virtual microphone cleanup failed: {exc}') from exc


def has_arg(args, key, value):
    if isinstance(args,dict):
        return args.get(key)==value
    try:
        tokens = shlex.split(str(args))
    except ValueError:
        return False
    matches = [x for x in tokens if x.startswith(key+'=')]
    return matches == [key+'='+value]


def remove_source(module, fifo):
    # Short listings have stable ID, name and argument columns. Check the
    # unique FIFO too, in case the server restarted and reused the ID.
    rows = (pulse('list', 'short', 'modules') or '').splitlines()
    owned = False
    for line in rows:
        fields = line.split(None, 2)
        if fields[:2] == [module, 'module-pipe-source'] and len(fields) == 3:
            owned = has_arg(fields[2],'file',fifo)
            break
    if not owned:
        modules = json.loads(pulse('-f', 'json', 'list', 'modules'))
        owned = any(str(m.get('index')) == module and m.get('name') == 'module-pipe-source'
                    and has_arg(m.get('argument') or m.get('arguments'),'file',fifo)
                    for m in modules)
    if owned:
        pulse('unload-module', module)
    deadline = time.monotonic() + 3
    while any(r['name'] == SOURCE for r in json.loads(pulse('-f', 'json', 'list', 'sources'))):
        if not owned:
            raise CleanupError('Cannot verify module ownership. See README for recovery.')
        if time.monotonic() >= deadline:
            raise CleanupError('Audio server did not remove the virtual microphone')
        time.sleep(.05)


def request_stop(child):
    """Interrupt blocking reads and writes without waiting on the GTK thread."""
    if child.poll() is not None:
        return
    child.terminate()

    def escalate():
        if child.poll() is None:
            child.kill()
    timer = threading.Timer(1.5, escalate)
    timer.daemon = True
    timer.start()


def terminate(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=1)
        except sp.TimeoutExpired:
            child.kill()
            child.wait()
    for stream in (child.stdin, child.stdout):
        if stream and not stream.closed:
            # A buffered stdin may flush after the reader has already exited.
            with suppress(BrokenPipeError):
                stream.close()


def exact(pipe, count):
    data = pipe.read(count)
    if len(data) != count:
        raise RuntimeError('Audio stream ended unexpectedly. Check the device and engine.')
    return data


class Neural:
    size = 1024

    def __init__(self, launch):
        self.proc = launch([str(ENGINE), str(PROFILE)], stdin=sp.PIPE, stdout=sp.PIPE)
        self.info = self.receive()
        self.last = None

    def receive(self):
        n, = struct.unpack('<I', exact(self.proc.stdout, 4))
        if not 0 < n < 65536:
            raise RuntimeError('Invalid AI worker response')
        return json.loads(exact(self.proc.stdout, n))

    def process(self, block, config, action):
        payload = b''
        if self.last != config or action:
            payload = json.dumps(dict(Config=config, Action=action, ManualDynamics=config.get('ManualDynamics', False))).encode()
            self.last = config.copy()
        self.proc.stdin.write(struct.pack('<I', len(payload))+payload+block)
        self.proc.stdin.flush()
        self.info = self.receive()
        return exact(self.proc.stdout, self.size)

    def close(self):
        pass  # Session owns the subprocess.


class Light:
    """SpeexDSP frames at 48 kHz followed by a soft expander and peak limiter."""
    size = 960

    def __init__(self):
        self.info = dict(state='SpeexDSP', blocked=0, target=False, progress=0, message='')
        self.lib = lib = ct.CDLL('libspeexdsp.so.1')
        lib.speex_preprocess_state_init.restype = ct.c_void_p
        self.ptr = ct.c_void_p(lib.speex_preprocess_state_init(480, 48000))
        if not self.ptr:
            raise MemoryError('Cannot initialize SpeexDSP')
        self.gain = 0.
        self.preset = None

    def process(self, block, config, action):
        if action or not config['UniversalVoiceMode']:
            raise ValueError('Voice profiles require the AI engine')
        preset = config['ActivePreset']
        if self.preset != preset:
            attenuation = ct.c_int((-36, -24, -12)[preset])
            if self.lib.speex_preprocess_ctl(self.ptr, 18, ct.byref(attenuation)):
                raise RuntimeError('SpeexDSP rejected noise suppression')
            self.preset = preset
        buf = (ct.c_short*480).from_buffer_copy(block)
        self.lib.speex_preprocess_run(self.ptr, buf)
        rms = math.sqrt(sum(x*x for x in buf)/480)
        target = min(1., (rms/(230, 125, 55)[preset])**2)
        target *= 10**(config['OutputGainDb']/20)
        delta = (target-self.gain)*(.65 if target > self.gain else .045)/480
        for i, x in enumerate(buf):
            self.gain += delta
            buf[i] = int(31000*math.tanh(x*self.gain/31000))
        return bytes(buf)

    def close(self):
        self.lib.speex_preprocess_state_destroy(self.ptr)


def level(block):
    return max(-72., 20*math.log10(max(1, max(map(abs, array('h', block))))/32768))


BRIDGE = Path(__file__).resolve().with_name('pipedown-pw')


@contextmanager
def echo_source(source):
    import secrets
    key = secrets.token_hex(6)
    name = 'pipedown_echo_'+key
    sink = 'pipedown_speakers_'+key
    master = pulse('get-default-sink')
    if master.startswith('pipedown_speakers_'):
        raise RuntimeError('Select your physical speakers as the default output first.')
    module = pulse('load-module','module-echo-cancel','aec_method=webrtc',
                   'source_master='+source,'sink_master='+master,'rate=48000',
                   'source_name='+name,'sink_name='+sink,
                   'sink_properties=device.description=PipeDown_Speakers')
    try:
        for _ in range(40):
            if any(r['name']==name for r in json.loads(pulse('-f','json','list','sources'))):
                break
            time.sleep(.05)
        else:
            raise RuntimeError('Echo cancellation source did not appear.')
        yield name
    finally:
        for row in pulse('list','short','modules').splitlines():
            cols = row.split(None,2)
            if (len(cols)==3 and cols[:2]==[module,'module-echo-cancel']
                    and has_arg(cols[2],'source_name',name) and has_arg(cols[2],'sink_name',sink)):
                pulse('unload-module',module)
                break


def audio_stream(stack, session, source):
    cfg = session.config
    if cfg.get('Echo'):
        source = stack.enter_context(echo_source(source))
    if cfg.get('Native'):
        if not BRIDGE.is_file():
            raise RuntimeError('Missing PipeWire helper. Reinstall the Studio package.')
        if any(s['name']==SOURCE for s in json.loads(pulse('-f','json','list','sources'))):
            raise RuntimeError('PipeDown microphone already exists')
        read_cmd, cmd = os.pipe()
        ack, write_ack = os.pipe()
        stack.callback(os.close,cmd)
        stack.callback(os.close,ack)
        try:
            mic = session.launch([str(BRIDGE),source,'safe' if cfg.get('SafeBuffer') else 'fast',
                                  str(read_cmd),str(write_ack)], stdin=sp.PIPE,stdout=sp.PIPE,
                                 pass_fds=(read_cmd,write_ack))
        finally:
            os.close(read_cmd)
            os.close(write_ack)
        def reset(current):
            os.write(cmd,b'R')
            if not select.select([ack],[],[],2)[0] or os.read(ack,1)!=b'R':
                raise RuntimeError('PipeWire did not confirm mute reset')
            # Discard Python read-ahead as well as the kernel pipe backlog.
            fd = current.stdout.fileno()
            os.set_blocking(fd,False)
            try:
                while current.stdout.read(65536):
                    pass
            finally:
                os.set_blocking(fd,True)
            return current
        session.reset_capture = reset
        stack.callback(terminate,mic)
        os.set_blocking(mic.stdin.fileno(),False)
        return mic,mic.stdin.fileno(),None
    fd, drain = stack.enter_context(virtual())
    def reset(current):
        if current is not None:
            session.retire(current)
        return session.launch(['parec', '--raw', '--device='+source, '--rate=48000',
                          '--format=s16le', '--channels=1',
                          '--latency-msec='+('50' if cfg.get('SafeBuffer') else '24'),
                          '--process-time-msec=10', '--client-name=PipeDown',
                          '--property=node.dont-reconnect=true'], stdout=sp.PIPE)
    session.reset_capture = reset
    return reset(None),fd,drain


def has_target():
    try:
        voice = json.loads(PROFILE.read_bytes())['Voice']
        return (voice.get('IsEnrolled') is True and
                all(isinstance(voice.get(k),list) and voice[k]
                    for k in ('EnrollNData','KData','VData')))
    except (OSError,ValueError,TypeError,KeyError,AttributeError):
        return False


def profile_version():
    try:
        st = PROFILE.stat()
        return st.st_ino, st.st_mtime_ns, st.st_size
    except FileNotFoundError:
        return None


class Standby:
    """At most one unused worker. Never send it microphone data."""
    def __init__(self, session):
        self.session = session
        self.pool = ThreadPoolExecutor(1, thread_name_prefix='pipedown-warm')
        self.pending = self.pool.submit(self.prepare)

    def prepare(self):
        stamp = profile_version()
        engine = Neural(self.session.launch)
        # Warm up the protocol and inference with silence only.
        engine.process(bytes(engine.size), DEFAULT, '')
        return stamp, engine

    def take(self):
        if not self.pending.done():
            return None
        stamp, engine = self.pending.result()
        if stamp != profile_version():
            self.pool.submit(self.session.retire,engine.proc)
            engine = None
        self.pending = self.pool.submit(self.prepare)
        return engine

    def close(self):
        # Interrupt a worker blocked in receive before waiting for its thread.
        self.session.shutting_down = True
        for child in tuple(self.session.children):
            request_stop(child)
        self.pool.shutdown(wait=True,cancel_futures=True)


class Session(threading.Thread):
    def __init__(self, source, ai, config, muted, send):
        super().__init__(daemon=True)
        self.source, self.ai, self.config, self.send = source, ai, config, send
        self._privacy = (0, bool(muted))
        self.applied = 0
        self.reset_capture = None
        self.bus = None
        self.actions = queue.SimpleQueue()
        self.halt = threading.Event()
        self.children = []
        self.shutting_down = False
        self.beat = time.monotonic()
        self.ready = False
        self.last_scan = 0.

    @property
    def muted(self):
        return self._privacy[1]

    @muted.setter
    def muted(self, value):
        epoch, old = self._privacy
        if bool(value) != old:
            self._privacy = (epoch+1, bool(value))

    @property
    def switching(self):
        return self.applied != self._privacy[0]

    def enroll(self, action):
        version, muted = self._privacy
        if not muted and self.applied == version:
            self.actions.put((version, action))

    def retire(self, child):
        terminate(child)
        self.children.remove(child)

    def launch(self, args, **kwargs):
        child = sp.Popen(args, **kwargs)
        self.children.append(child)
        if self.halt.is_set() or self.shutting_down:
            child.terminate()
            raise InterruptedError
        return child

    def stop(self):
        if not self.halt.is_set():
            self.halt.set()
            for child in tuple(self.children):
                request_stop(child)

    def run(self):
        error = ''
        try:
            with ExitStack() as stack:
                if self.bus:
                    stack.callback(self.bus.close)
                stack.callback(lambda: [terminate(p) for p in reversed(self.children)])
                def fresh():
                    return Neural(self.launch) if self.ai else Light()
                engine = fresh()
                stack.callback(lambda: engine and engine.close())
                if not self.config['UniversalVoiceMode'] and not engine.info['target']:
                    raise RuntimeError('Select Any Voice and enroll your voice first.')
                if self.source not in inputs():
                    raise RuntimeError('Selected microphone is disconnected')
                from studio import Adaptive
                from voicerig import Rack
                adaptive = Adaptive()
                mic, fd, drain = audio_stream(stack,self,self.source)
                if self.ai:
                    spare = Standby(self)
                    stack.callback(spare.close)
                replacing = False
                size = engine.size
                rack = Rack(size)
                self.beat = last = time.monotonic()
                pending = deque()
                drops = 0
                last_write = time.monotonic()
                epoch = 0
                while not self.halt.is_set():
                    version, muted = self._privacy
                    if version != epoch:
                        rack.reset()
                        if self.bus:
                            self.bus.reset()
                        pending.clear()
                        if drain is not None:
                            with suppress(BlockingIOError):
                                os.read(drain,65536)
                        if self.reset_capture is None:
                            raise RuntimeError('Capture reset unavailable. Restart the microphone.')
                        if self.config.get('Native') and (muted or not self.ai):
                            mic = self.reset_capture(mic)
                        if muted or version-epoch>1:
                            # Discard all delay lines, pending enrollment and adaptive history.
                            adaptive = Adaptive()
                            if self.ai:
                                if not replacing:
                                    # Retire asynchronously. Keep metadata only for muted UI.
                                    spare.pool.submit(self.retire,engine.proc)
                                    engine.info.update(progress=0,message='',match=0)
                                    replacing = True
                            else:
                                engine.close()
                                engine = None
                                engine = fresh()
                        if not muted and not replacing and (self.ai or not self.config.get('Native')):
                            mic = self.reset_capture(mic)
                        switch_start = time.monotonic()
                        epoch = version
                        if self._privacy[0]!=version:
                            continue
                        last = 0
                    if replacing and not muted:
                        clean = spare.take()
                        if clean is not None:
                            engine = clean
                            if not self.config['UniversalVoiceMode'] and not engine.info['target']:
                                raise RuntimeError('Select Any Voice and enroll your voice first.')
                            mic = self.reset_capture(mic)
                            replacing = False
                            last = 0
                            if self._privacy[0]!=version:
                                continue
                    block = exact(mic.stdout, size)
                    if version != self._privacy[0]:
                        continue
                    try:
                        action_version, action = self.actions.get_nowait()
                        if action_version != version:
                            action = ''
                    except queue.Empty:
                        action = ''
                    if action in ('target','blocked','cancel'):
                        pending.clear()
                    start = time.monotonic()
                    if muted or replacing:
                        block = bytes(size)
                        action = ''
                    config = adaptive.apply(block, self.config)
                    if self.bus and self.bus.voice and self.bus.voice.ready:
                        config = dict(config,BypassLevelerForVc=True)
                    out = bytes(size) if muted or replacing else engine.process(block, config, action)
                    if version != self._privacy[0] or self.halt.is_set():
                        continue
                    # Enforce enrollment silence at the transport boundary too.
                    if muted or replacing or action in ('target','blocked','cancel') or engine.info['progress']:
                        rack.reset()
                        if self.bus and not self.bus.suspended:
                            self.bus.reset()
                        out = bytes(size)
                    else:
                        if self.bus:
                            out, config = self.bus.route(out, config, rack)
                        out = rack.process(out, config)
                    duration = (time.monotonic()-start)*1000
                    # Nonblocking writes may refuse whole blocks. Preserve short
                    # bursts without blocking capture or replaying across edges.
                    pending.append(out)
                    limit = 32000 // size  # one third of a second at 48 kHz
                    if len(pending) > limit:
                        drops += 1
                        pending.popleft()
                    delivered = False
                    while pending and self._privacy[0]==version and not self.halt.is_set():
                        try:
                            if os.write(fd,pending[0]) != size:
                                raise RuntimeError('Short write to virtual microphone')
                        except BlockingIOError:
                            if drain is not None and time.monotonic()-last_write > .34:
                                # Pulse FIFO has no active reader. Drop stale data.
                                try:
                                    skipped = os.read(drain,65536)
                                except BlockingIOError:
                                    break
                                if not skipped:
                                    break
                                drops += len(skipped)//size + len(pending)-1
                                pending.clear()
                                pending.append(out)
                                try:
                                    if os.write(fd,out) != size:
                                        raise RuntimeError('Short write to virtual microphone')
                                except BlockingIOError:
                                    break
                            else:
                                break
                        pending.popleft()
                        delivered = True
                    if self._privacy[0]!=version:
                        continue
                    if not delivered:
                        if time.monotonic()-last_write > 2:
                            raise RuntimeError('Virtual microphone is no longer accepting audio.')
                        continue
                    last_write = time.monotonic()
                    self.ready = True
                    self.beat = time.monotonic()
                    if replacing and not muted:
                        if self.beat - switch_start > 5:
                            raise RuntimeError('Clean AI worker did not become ready.')
                        continue
                    self.applied = version
                    if self.beat-last >= .08 or engine.info['message']:
                        self.send('meter', level(block), level(out), dict(engine.info, epoch=version, ms=duration, preset=config['ActivePreset']), drops)
                        last = self.beat
        except Exception as exc:
            if not self.halt.is_set() or isinstance(exc, CleanupError):
                error = str(exc)
        finally:
            self.ready = False
            self.send('done', error)
