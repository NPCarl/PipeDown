import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import audio

class TestAudio(unittest.TestCase):
    def test_gtk_import(self):
        import ui
        self.assertEqual(ui.Gtk.MAJOR_VERSION, 4)

    def test_levels(self):
        self.assertEqual(audio.level(bytes(960)), -72)
        self.assertEqual(audio.level(struct.pack('<h', -32768)), 0)

    def test_speex(self):
        e = audio.Light()
        self.addCleanup(e.close)
        self.assertFalse(any(e.process(bytes(960), audio.DEFAULT, '')))
        peak = -72
        for n in range(300):
            block = array('h', (int(31000*math.sin((n*480+i)*.061)) for i in range(480)))
            result = e.process(block.tobytes(), dict(audio.DEFAULT, ActivePreset=n//100, OutputGainDb=15), '')
            self.assertEqual(len(result), 960)
            peak = max(peak, audio.level(result))
        self.assertGreater(peak, -30)
        self.assertLess(peak, 0)

    def test_no_implicit_voice_fallback(self):
        e = audio.Light()
        self.addCleanup(e.close)
        with self.assertRaises(ValueError):
            e.process(bytes(960), dict(audio.DEFAULT, UniversalVoiceMode=False), '')

    def test_discovery(self):
        rows = [dict(name='USB', description='Desk mic'), dict(name='speaker.monitor'),
                dict(name='virtual', monitor_of_sink=3), dict(name=audio.SOURCE)]
        with patch.object(audio, 'pulse', return_value=json.dumps(rows)):
            self.assertEqual(audio.inputs(), {'USB':'Desk mic'})

    def test_short_read(self):
        with self.assertRaises(RuntimeError):
            audio.exact(io.BytesIO(b'ab'), 3)

    def test_ai_protocol(self):
        reply = struct.pack('<I', 2)+b'{}'
        child = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(reply+(reply+bytes(1024))*2))
        e = audio.Neural(lambda *a, **kw: child)
        for _ in range(2):
            self.assertEqual(e.process(bytes(1024), audio.DEFAULT, ''), bytes(1024))
        child.stdin.seek(0)
        n, = struct.unpack('<I', child.stdin.read(4))
        self.assertEqual(json.loads(child.stdin.read(n))['Config'], audio.DEFAULT)
        self.assertEqual(child.stdin.read(), bytes(2052))

    def test_bad_reply(self):
        child = SimpleNamespace(stdout=io.BytesIO(b'xxxx'))
        with self.assertRaises(RuntimeError):
            audio.Neural(lambda *a, **kw: child)

    def test_fifo_cleanup(self):
        for owned in (True, False):
            log = []
            def server(*args):
                if args[-1]=='sources': return '[]'
                log.append(args)
                if args[0]=='load-module':
                    path = args[4].split('=',1)[1]
                    os.mkfifo(path)
                    self.fd = os.open(path, os.O_RDONLY|os.O_NONBLOCK)
                    return '31'
                if args[0]=='-f':
                    return json.dumps([dict(index=31, name='module-pipe-source',
                                            argument=log[0][4] if owned else 'file=other')])
            with tempfile.TemporaryDirectory() as runtime, patch.dict(os.environ, XDG_RUNTIME_DIR=runtime), patch.object(audio,'pulse',server):
                with self.assertRaisesRegex(ValueError, 'simulate'):
                    with audio.virtual() as (fd, drain):
                        os.write(fd, b'test')
                        self.assertEqual(os.read(self.fd,4), b'test')
                        raise ValueError('simulate')
                os.close(self.fd)
                self.assertEqual(('unload-module','31') in log, owned)
                self.assertEqual(os.listdir(runtime), [])

    def test_muted_session(self):
        from contextlib import nullcontext
        with patch.object(audio,'inputs',return_value={'mic':'Test'}), patch.object(audio,'virtual',return_value=nullcontext((123,124))):
            for muted in (True, False):
                output = []
                events = []
                s = audio.Session('mic', False, audio.DEFAULT, muted, lambda *a: events.append(a))
                data = array('h', (int(24000*math.sin(i*.06)) for i in range(480*12)))
                s.launch = lambda *a,**kw: SimpleNamespace(stdout=io.BytesIO(data.tobytes()))
                with patch.object(audio.os, 'write', lambda fd,block: output.append(block) or len(block)):
                    s.run()
                self.assertEqual(len(output), 12)
                self.assertEqual(any(b''.join(output)), not muted)
                self.assertIn('unexpectedly', events[-1][1])
