"""Fault injection at the live session's device boundary."""
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import audio


class Privacy(unittest.TestCase):
    def session(self):
        self.events = []
        self.out = []
        self.s = audio.Session('fixture',False,audio.DEFAULT.copy(),False,lambda *e:self.events.append(e))
        self.s.reset_capture = lambda m:m

    def exercise(self,read,write=None):
        mic = SimpleNamespace(stdout=SimpleNamespace(read=read))
        def collect(fd,b):
            self.out.append(b)
            return len(b)
        with patch.object(audio,'inputs',return_value=['fixture']), patch.object(
                audio,'audio_stream',return_value=(mic,123,None)), patch.object(
                audio.os,'write',write or collect):
            self.s.run()
        self.assertFalse(self.s.ready)
        self.assertEqual(len([e for e in self.events if e[0]=='done']),1)

    def test_muted_only_signal(self):
        self.session()
        ticks = iter(range(250))
        def read(n):
            i = next(ticks,250)
            if i==250: return b''
            if i==20: self.s.muted=True
            if i==180: self.s.muted=False
            return (b'\x40\x39'*(n//2)) if 20<=i<180 else bytes(n)
        self.exercise(read)
        self.assertGreater(len(self.out),230)
        self.assertFalse(any(b''.join(self.out)))

    def test_double_toggle_mid_read(self):
        self.session()
        reset=[]
        self.s.reset_capture=lambda mic:reset.append(1) or mic
        def read(n):
            if reset:return b''
            self.s.muted=True
            self.s.muted=False
            return bytes(n)
        self.exercise(read)
        self.assertEqual(reset,[1])
        self.assertFalse(self.out)

    def test_output_failure(self):
        def broken(*_):raise BrokenPipeError('output lost')
        for write in (broken,lambda fd,b:len(b)-2):
            self.session()
            self.exercise(bytes,write)
            self.assertTrue(self.events[-1][1])

    def test_reset_failure_stops(self):
        self.session()
        def fail(m):raise RuntimeError('reset failed')
        self.s.reset_capture=fail
        self.s.config["Native"]=True
        self.s.muted=True
        self.exercise(bytes)
        self.assertEqual(self.events[-1],('done','reset failed'))

    def test_open_failure(self):
        self.session()
        with patch.object(audio,'inputs',return_value=['fixture']), patch.object(
                audio,'audio_stream',side_effect=OSError('missing sink')):
            self.s.run()
        self.assertFalse(self.s.ready)
        self.assertEqual(self.events,[('done','missing sink')])

    def test_backpressure_timeout(self):
        self.session()
        def full(*args):raise BlockingIOError()
        ticks=iter(range(100))
        with patch.object(audio.time,'monotonic',lambda:next(ticks)),patch.object(audio.os,'read',full):
            self.exercise(bytes,full)
        self.assertIn('no longer accepting',self.events[-1][1])

    def test_saved_mic_missing(self):
        self.session()
        with patch.object(audio,'inputs',return_value={'fixture_pro':'fixture Pro'}), patch.object(audio,'audio_stream') as stream:
            self.s.run()
        stream.assert_not_called()
        self.assertIn('disconnected',self.events[-1][1])

    def test_reused_module_id_and_similar_fifo(self):
        for args in ('file=/tmp/a/voice_backup','other=/tmp/a/voice','file=/tmp/a/voice file=x'):
            calls=[]
            def server(*a):
                calls.append(a)
                if a[0]=='list':return '44\tmodule-pipe-source\t'+args
                if a[-1]=='modules':
                    return audio.json.dumps([dict(index=44,name='module-pipe-source',argument=args)])
                return '[]'
            with patch.object(audio,'pulse',server):
                audio.remove_source('44','/tmp/a/voice')
            self.assertNotIn(('unload-module','44'),calls)

    def test_second_instance_leaves_route_alone(self):
        with patch.dict(audio.os.environ,XDG_RUNTIME_DIR='/tmp'), patch.object(
                audio,'pulse',return_value='[{"name":"pipedown_mic"}]') as server:
            with self.assertRaisesRegex(RuntimeError,'already exists'):
                with audio.virtual():
                    self.fail('non-owner acquired virtual mic')
            server.assert_called_once_with('-f','json','list','sources')

    def test_blocked_only_is_not_target(self):
        with patch.object(audio,'PROFILE') as profile:
            for data in (b'{}',b'{"Blocked":{}}',b'{"Voice":{"IsEnrolled":true}}',b'bad'):
                profile.read_bytes.return_value=data
                self.assertFalse(audio.has_target())

    def test_nonblocking_output_burst(self):
        for stalls in ([],[(20,35)],[(20,50)],[(20,35),(65,80)]):
            self.session()
            blocks=iter(range(140))
            def read(n):
                self.tick=next(blocks,140)
                if self.tick==140:return b''
                return bytes([self.tick])*n
            def write(fd,b):
                if any(lo<=self.tick<hi for lo,hi in stalls):raise BlockingIOError()
                self.out.append(b[0])
                return len(b)
            with patch.object(audio.Light,'process',lambda _,b,*args:b):
                self.exercise(read,write)
            self.assertEqual(self.out,list(range(140)))

    def test_mute_invalidates_output_burst(self):
        self.session()
        frames=iter(range(90))
        def read(n):
            self.tick=next(frames,90)
            if self.tick==90:return b''
            if self.tick==15:self.s.muted=True
            if self.tick==25:self.s.muted=False
            return bytes([int(self.tick<25)])*n
        def write(fd,b):
            if self.tick<30:raise BlockingIOError()
            self.out.append(b)
            return len(b)
        with patch.object(audio.Light,'process',lambda _,b,*args:b):
            self.exercise(read,write)
        self.assertGreater(len(self.out),50)
        self.assertFalse(any(b''.join(self.out)))
