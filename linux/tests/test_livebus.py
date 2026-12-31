import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from voicerig.live import LiveBus, Delay
from voicerig.stt_bridge import SttEvent


class LiveTests(unittest.TestCase):
    def test_delay_exact(self):
        for n in (480,512):
            d = Delay()
            clip = b'xy'*n
            out = b''.join(d.process(clip,i*n) for i in range(32))
            self.assertEqual(out[:26880],bytes(26880))
            self.assertEqual(out[26880:],b'xy'*(32*n-13440))
            d.mark(0,n*32)
            self.assertEqual(d.late,1)
            self.assertNotEqual(d.process(clip,n*32),clip)

    def test_reset_drops_stale_transcript(self):
        bus = LiveBus(dict(stage=True,words='rain'),960)
        bus.speech = Mock()
        event = SttEvent('final',1,0,1,'rain',0,480,[dict(word='rain',start_sample=0)],0)
        bus.event(event)
        self.assertEqual(bus.bed,1)
        self.assertTrue(bus.delay.ranges)
        bus.reset()
        bus.event(event)
        self.assertFalse(bus.delay.ranges)
        self.assertEqual(bus.caption,'')
        self.assertEqual(bus.bed,0)
        bus.speech.feed.assert_called_once_with('rain',final=True)

    def test_speech_never_returns_dry_on_failure(self):
        bus = LiveBus({},1024)
        bus.speech = Mock()
        bus.speech.read.return_value = bytes(1024)
        self.assertEqual(bus.route(b'x'*1024,{},None)[0],bytes(1024))
