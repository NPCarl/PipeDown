import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
from voicerig import rack as fx


def tone(n, frequency=120, level=6000, count=1):
    return (level*np.sin(2*np.pi*frequency*np.arange(n*count)/48000)).astype('<i2').reshape(-1,n)


class EffectsTests(unittest.TestCase):
    def test_low_voice_and_quiet_air(self):
        for n in (480,512):
            rack = fx.Rack(n*2)
            cfg = dict(RigOn=True,RigActor=True,RigPreserve=True)
            for x in tone(n,count=16):
                rack.process(x.tobytes(),cfg)
            self.assertEqual(rack.last_register,'growl')
            self.assertGreater(rack.drive,.7)
            rng = np.random.default_rng(3)
            for _ in range(15):
                x = (rng.standard_normal(n)*320).astype('<i2')
                rack.process(x.tobytes(),cfg)
            self.assertEqual(rack.last_register,'whisper')
            self.assertGreater(rack.space,.65)
            self.assertGreater(rack.dry_ratio,.7)
            rack.reset()
            self.assertEqual(rack.dry_ratio,0)
            self.assertEqual(rack.pitch,0)

    def test_repeated_onsets_not_first_onset(self):
        rack = fx.Rack(960)
        cfg = dict(RigOn=True,RigPreserve=True)
        first = tone(480,200)[0].tobytes()
        for _ in range(10):
            rack.process(bytes(960),cfg)
        rack.process(first,cfg)
        self.assertNotEqual(rack.last_register,'burst')
        for _ in range(8):
            rack.process(bytes(960),cfg)
        rack.process(first,cfg)
        self.assertEqual(rack.last_register,'burst')
        self.assertGreater(rack.dry_ratio,.7)

    def test_preservation_reduces_distortion(self):
        rng = np.random.default_rng(4)
        frames = (rng.standard_normal((10,480))*2600).astype('<i2')
        errors = []
        for preserve in (False,True):
            rack = fx.Rack(960)
            for x in frames:
                out = rack.process(x.tobytes(),dict(RigOn=True,RigPreserve=preserve,RigDrive=1.))
            errors.append(np.std(np.frombuffer(out,'<i2').astype(float)-frames[-1]))
        self.assertLess(errors[1],.3*errors[0])

    def test_octave_below(self):
        for n in (480,512):
            rack = fx.Rack(n*2)
            output = b''.join(rack.process(x.tobytes(),dict(RigOn=True,RigSub=.8))
                              for x in tone(n,count=112))
            y = np.frombuffer(output,'<i2')[-48000:]
            spectrum = np.abs(np.fft.rfft(y))
            self.assertGreater(spectrum[60],spectrum[120]*.5)
            self.assertGreater(spectrum[60],spectrum[61]*30)

    def test_radio_squelch_opens_and_closes(self):
        rack = fx.Rack(960)
        cfg = dict(RigOn=True,RigPTT=True,RigRadio=True)
        x = tone(480,1000)[0].tobytes()
        self.assertFalse(any(rack.process(bytes(960),cfg)))
        ref = fx.Rack(960).process(x,dict(cfg,RigPTT=False))
        self.assertNotEqual(rack.process(x,cfg),ref)
        for _ in range(15):
            rack.process(bytes(960),cfg)
        self.assertTrue(any(rack.process(bytes(960),cfg)))
        self.assertFalse(any(rack.process(bytes(960),cfg)))

    def test_beds_distinct_ducked_and_cleared(self):
        for n in (480,512):
            last = set()
            for bed in (1,2,3):
                rack = fx.Rack(2*n)
                cfg = dict(RigOn=True,RigBed=bed,RigBedLevel=.4)
                self.assertFalse(any(rack.process(bytes(n*2),cfg)))
                rack.process(tone(n)[0].tobytes(),cfg)
                for _ in range(90):
                    out = rack.process(bytes(n*2),cfg)
                self.assertTrue(any(out))
                last.add(out)
                gain = rack.bed_gain[bed-1]
                for x in tone(n,count=15):
                    rack.process(x.tobytes(),cfg)
                self.assertLess(rack.bed_gain[bed-1],.3*gain)
                rack.reset()
                self.assertFalse(any(rack.process(bytes(n*2),cfg)))
            self.assertEqual(len(last),3)

    def test_long_ir_both_hops_and_no_live_io(self):
        with patch.object(fx,'_custom',{}), tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'ir.wav'
            sig = np.zeros(30000,dtype='<i2')
            sig[28000] = 12000
            with wave.open(str(path),'wb') as f:
                f.setparams((1,2,48000,0,'NONE',''))
                f.writeframes(sig.tobytes())
            self.assertIn('48 kHz',fx.load_ir(path))
            path.unlink()
            with self.assertRaises(ValueError):
                fx.load_ir(path)
            with patch.object(fx.subprocess,'run',side_effect=AssertionError('Unexpected I/O')):
                for n in (480,512):
                    rack = fx.Rack(2*n)
                    cfg = dict(RigOn=True,RigCustomIR=True,RigSpace=1.)
                    x = np.zeros(n,dtype='<i2')
                    x[7] = 10000
                    out = rack.process(x.tobytes(),cfg)
                    self.assertGreater(rack.tail_blocks,36)
                    out += b''.join(rack.process(bytes(n*2),cfg) for _ in range(rack.tail_blocks))
                    self.assertEqual(np.frombuffer(out,'<i2')[28007],7800)
                    rack.process(x.tobytes(),cfg)
                    rack.reset()
                    self.assertFalse(any(b''.join(rack.process(bytes(n*2),cfg) for _ in range(65))))
