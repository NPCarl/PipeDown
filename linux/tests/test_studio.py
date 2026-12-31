import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import audio
import studio
import unittest
import threading
from array import array
from unittest.mock import patch

class StudioTests(unittest.TestCase):
    def test_calibration(self):
        sample = array('h',[30]*240000+[4000]*480000+[12000]*720000).tobytes()
        values,noise,peak,keys = studio.calibrate(sample)
        self.assertLess(noise,-50)
        self.assertTrue(values['KeyboardClickShaver'])
        self.assertLessEqual(peak+values['OutputGainDb'],-2)
        with self.assertRaises(ValueError):
            studio.calibrate(bytes(len(sample)))

    def test_manual_priority(self):
        rules = [('obs','Broadcast'),('discord','Meeting room')]
        self.assertEqual(studio.choose(rules,['discord','obs']),'Broadcast')
        self.assertIsNone(studio.choose(rules,['other']))

    def test_adaptive(self):
        adaptive = studio.Adaptive()
        config = dict(audio.DEFAULT,Adaptive=True)
        block = array('h',[850]*480).tobytes()
        for i in range(1200):
            result = adaptive.apply(block,config)
        self.assertEqual(result['ActivePreset'],0)
        self.assertEqual(config['ActivePreset'],1)

    def test_render(self):
        raw = array('h',[12000,-12000]*24000).tobytes()
        a = studio.render(raw,False,audio.DEFAULT,None,threading.Event())
        self.assertGreater(len(a),len(raw))
        self.assertEqual(len(studio.envelope(a)),112)
        self.assertNotEqual(a[:len(raw)],raw)

    def test_echo_cleanup(self):
        log = []
        def pulse(*args):
            log.append(args)
            if args[0]=='get-default-sink': return 'speakers'
            if args[0]=='load-module': return '99'
            if args[-1]=='sources': return json.dumps([{'name': log[1][6].split('=')[1]}])
            if args[-1]=='modules': return '99 module-echo-cancel '+' '.join(log[1])
        with patch.object(audio,'pulse',pulse):
            with audio.echo_source('mic') as source:
                self.assertTrue(source.startswith('pipedown_echo_'))
        self.assertEqual(log[-1],('unload-module','99'))
