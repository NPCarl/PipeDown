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
