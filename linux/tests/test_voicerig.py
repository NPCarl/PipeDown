import sys
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import audio
import studio
from voicerig import Rack, DEFAULTS


class VoiceRigTests(unittest.TestCase):
    def test_bypass_and_reset(self):
        for n in (480,512):
            rack = Rack(2*n)
            pcm = np.random.default_rng(42).integers(-32768,32768,n,dtype='<i2').tobytes()
            self.assertIs(rack.process(pcm,DEFAULTS),pcm)
            cfg = dict(DEFAULTS,RigOn=True,RigSpace=1.,RigRadio=True)
            self.assertNotEqual(rack.process(pcm,cfg),pcm)
            silence = bytes(n*2)
            self.assertTrue(any(rack.process(silence,cfg)+rack.process(silence,cfg)))
            rack.reset()
            self.assertFalse(any(b''.join(rack.process(silence,cfg) for _ in range(40))))
            rack.process(pcm,cfg)
            self.assertIs(rack.process(pcm,DEFAULTS),pcm)
            self.assertFalse(any(b''.join(rack.process(silence,cfg) for _ in range(40))))

    def test_radio(self):
        for n in (480,512):
            for freq, low, high in [(1000,.9,1.1),(8000,0,.01)]:
                rack = Rack(2*n)
                tone = (12000*np.sin(2*np.pi*np.arange(n*6)*freq/48000)).astype('<i2')
                for frame in np.split(tone,6):
                    out = rack.process(frame.tobytes(),dict(RigOn=True,RigRadio=True))
                gain = np.std(np.frombuffer(out,'<i2'))/np.std(frame)
                self.assertTrue(low <= gain < high, gain)

    def test_enrollment_clears_tail(self):
        from types import SimpleNamespace
        cfg = dict(audio.DEFAULT,RigOn=True,RigSpace=1.)
        output = []
        session = audio.Session('mic',False,cfg,False,lambda *a:None)
        engine = SimpleNamespace(size=1024,info=dict(progress=0,message=''),close=lambda:None)
        ticks = iter(range(48))
        def read(n):
            i = next(ticks,48)
            if i==48:
                return b''
            if i==5:
                session.enroll('target')
            engine.info['progress'] = .5 if 6<=i<=8 else 0
            return b'\x12\x26'*512 if i<=8 else bytes(n)
        engine.process = lambda data,*args:data
        stream = SimpleNamespace(stdout=SimpleNamespace(read=read))
        with patch.object(audio,'inputs',return_value=['mic']), patch.object(audio,'Light',return_value=engine), \
             patch.object(audio,'audio_stream',return_value=(stream,123,None)), \
             patch.object(audio.os,'write',lambda fd,b:output.append(b) or len(b)):
            session.run()
        self.assertEqual(len(output),48)
        self.assertTrue(any(output[4]))
        self.assertFalse(any(b''.join(output[5:])))

    def test_render(self):
        raw = np.random.default_rng(9).integers(-18000,18000,48000,dtype='<i2').tobytes()
        def render(on):
            return studio.render(raw, False, dict(audio.DEFAULT,RigOn=on,RigDrive=.9,
                                 RigSpace=.7,RigReact=True),None,threading.Event())
        self.assertNotEqual(render(False)[:len(raw)],render(True)[:len(raw)])

    def test_reference_import(self):
        import tempfile
        import wave
        from voicerig.profiles import ProfileManager
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)/'sample.wav'
            manager = ProfileManager(Path(root)/'profiles')
            def create(seconds):
                with wave.open(str(source),'wb') as f:
                    f.setparams((2,2,16000,0,'NONE',''))
                    wave_data = (10000*np.sin(np.arange(seconds*16000)*.1)).astype('<i2')
                    f.writeframes(np.repeat(wave_data,2).tobytes())
            create(12)
            a,b = [manager.import_zero_shot_wav(source) for _ in range(2)]
            self.assertNotEqual(a['id'],b['id'])
            self.assertEqual(a['voice_engine']['live_backend'],'dsp_only')
            with wave.open(str(manager.reference_wav_path(a)),'rb') as f:
                self.assertEqual(f.getparams()[:4],(1,2,48000,480000))
            before = set(manager.root.iterdir())
            create(1)
            with self.assertRaises(ValueError):
                manager.import_zero_shot_wav(source)
            self.assertEqual(set(manager.root.iterdir()),before)

    def test_local_design(self):
        from voicerig.designer import design
        import json
        content = '{"drive":0.3,"room":0.27,"radio":true,"react":false}'
        with patch('voicerig.designer.http.client.HTTPConnection') as connect:
            response = connect.return_value.getresponse.return_value
            response.status = 200
            response.read.return_value = json.dumps({'choices':[{'message':{'content':content}}]}).encode()
            self.assertEqual(design('payphone'),dict(RigDrive=.3,RigSpace=.27,RigRadio=True,RigReact=False))
            self.assertEqual(connect.call_args.args[0],'127.0.0.1')
            response.status = 302
            with self.assertRaises(ValueError):
                design('payphone')

    def test_design_rejects_bad_values(self):
        from voicerig.designer import parse_settings
        for value in ('true','-1','NaN','1.1','"0.5"'):
            with self.assertRaises(ValueError):
                parse_settings('{"drive":'+value+',"room":0,"radio":true,"react":false}')
        with self.assertRaises(ValueError):
            parse_settings('{"drive":0,"room":0,"radio":true,"react":false,"RigOn":true}')

    def test_pad_during_playback_and_ab(self):
        for ai,n in ((True,512),(False,480)):
            pcm = (1500*np.sin(np.arange(n)*.11)).astype('<i2').tobytes()
            dry = bytes(n*2)
            job = studio.Audition('', 'processed', ai, dict(DEFAULTS), (dry*60,pcm*60),lambda *a:None)
            stream = job.playback_blocks()
            self.assertEqual(next(stream),pcm)
            job.config = dict(DEFAULTS,RigOn=True,RigDrive=1.,RigSpace=0.)
            next(stream)
            driven = np.frombuffer(next(stream),'<i2').astype(float)
            self.assertGreater(np.std(driven),1.6*np.std(np.frombuffer(pcm,'<i2')))
            job.side = 'original'
            self.assertEqual(next(stream),dry)
            job.side = 'processed'
            job.config = dict(DEFAULTS,RigOn=True,RigDrive=0.,RigSpace=1.)
            next(stream)
            self.assertNotEqual(next(stream),pcm)
            job.config = dict(DEFAULTS)
            self.assertEqual(next(stream),pcm)
            job.stop()
            with self.assertRaises(InterruptedError):
                next(stream)

    def test_loop_and_cache(self):
        cfg = dict(DEFAULTS,ActivePreset=0)
        self.assertEqual(studio.isolation_key(False,cfg),studio.isolation_key(False,dict(cfg,RigOn=True,RigDrive=.8)))
        self.assertNotEqual(studio.isolation_key(False,cfg),studio.isolation_key(False,dict(cfg,ActivePreset=2)))
        job = studio.Audition('', 'original', False,cfg,(bytes(960),bytes(960)),lambda *a:None)
        job.loop = True
        blocks = job.playback_blocks()
        self.assertEqual(next(blocks),next(blocks))
        job.loop = False
        self.assertEqual(list(blocks),[])
