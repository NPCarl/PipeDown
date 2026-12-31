"""Exercise director HTTP boundaries, framing and privacy with scripted responses."""
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
from voicerig.speech import SpeechDirector


class Reply:
    def __init__(self, data=None, parts=(), *, status=200, mime='application/octet-stream',
                 length=None, blocker=None):
        self.data = data
        self.parts = deque(parts)
        self.status = status
        self.mime = mime
        self.length = length
        self.blocker = blocker

    def read(self, size):
        return json.dumps(self.data).encode()[:size]

    def getheader(self, key, default=None):
        return {'Content-Type': self.mime, 'Content-Length':self.length}.get(key,default)

    def read1(self, size):
        if self.blocker:
            self.blocker.wait(2)
        return self.parts.popleft() if self.parts else b''


def health(**fields):
    return Reply(dict(dict(ok=True,backend='qwen3_tts',device='hip:0',sample_rate=48000), **fields))


def line(text):
    return Reply({'choices':[{'message':{'content':text}}]})


class SpeechTests(unittest.TestCase):
    def setUp(self):
        self.responses = deque()
        self.requests = []
        self.clients = []
        self.blocker = threading.Event()
        replies, requests, clients = self.responses, self.requests, self.clients
        class Client:
            def __init__(self, host, port, timeout):
                clients.append((host, port))

            def request(self, method, path, body, headers):
                requests.append((method,path,json.loads(body) if body else None))

            def getresponse(self):
                return replies.popleft()

            def close(self):
                pass
        mock = patch('voicerig.speech.http.client.HTTPConnection',Client)
        mock.start()
        self.addCleanup(mock.stop)
        self.d = SpeechDirector()
        self.addCleanup(self.shutdown)
        self.ref = str(Path(__file__).resolve())

    def shutdown(self):
        self.d.close()
        self.blocker.set()
        self.d._thread.join(2)
        self.assertFalse(self.d._thread.is_alive())

    def wait(self, condition):
        until = time.monotonic()+2
        while not condition() and time.monotonic()<until:
            time.sleep(.002)
        self.assertTrue(condition(),self.d.status)

    def test_translate_framing_and_tail(self):
        self.responses.extend([health(),line('hola'),Reply(parts=[b'a',b'bc',b'de',b'f'])])
        self.d.configure('translate', self.ref, 'noir','Spanish')
        self.assertEqual(self.d.read(960),bytes(960))
        self.assertFalse(self.d.feed('interim',final=False))
        self.assertTrue(self.d.feed('hello'))
        self.wait(lambda:self.d.status=='Cloned speech received')
        self.assertEqual(self.d.read(4),b'abcd')
        self.assertEqual(self.d.read(4),b'ef\0\0')
        self.assertEqual(self.d.read(1024),bytes(1024))
        self.assertEqual([x[1] for x in self.requests],['/health','/v1/chat/completions','/v1/tts/stream'])
        self.assertEqual({x[0] for x in self.clients},{'127.0.0.1'})
        self.assertIn('Spanish',self.requests[1][2]['messages'][0]['content'])
        self.assertEqual(self.requests[-1][2],dict(text='hola',language='Spanish',sample_rate=48000,
                         reference_wav=self.ref,style_instruction='noir'))

    def test_stunt_history_and_reset(self):
        self.d.configure('off', self.ref)
        self.assertIsNone(self.d.read(960))
        self.assertFalse(self.d.stunt())
        with patch('voicerig.speech.time.monotonic',return_value=time.monotonic()-26):
            self.d.feed('expired')
        self.d.feed('recent')
        self.responses.extend([health(),line('reply'),Reply(parts=[b'ok'])])
        self.assertTrue(self.d.stunt())
        self.wait(lambda:self.d.status=='Cloned speech received')
        self.assertEqual(self.requests[1][2]['messages'][1]['content'],'recent')
        self.assertEqual(self.d.read(4),b'ok\0\0')
        self.assertIsNone(self.d.read(960))
        self.d.reset()
        self.assertFalse(self.d.stunt())

    def test_rewrite_and_mode_change_flush_pending_audio(self):
        self.d.configure('rewrite', self.ref, 'warm')
        self.responses.extend([health(),line('rewritten'),Reply(parts=[b'1234'])])
        self.d.feed('test')
        self.wait(lambda:self.d.status=='Cloned speech received')
        self.assertIn('warm',self.requests[1][2]['messages'][0]['content'])
        self.d.configure('off', self.ref)
        self.assertIsNone(self.d.read(1024))

    def test_cancel_inflight_and_bound_backlog(self):
        self.responses.extend([health(), Reply(parts=[b'secret'],blocker=self.blocker)])
        self.d.configure('off',self.ref)
        before = self.d.generation
        self.d.speak('test')
        self.wait(lambda:len(self.requests)==2)
        for _ in range(self.d.MAX_JOBS):
            self.assertTrue(self.d.speak('queued'))
        self.assertFalse(self.d.speak('dropped'))
        self.d.reset()
        self.assertFalse(self.d.feed('old transcript',generation=before))
        self.blocker.set()
        self.responses.append(health())
        self.d.probe()
        self.wait(lambda:self.d.ready)
        self.assertEqual(len(self.requests),3)
        self.assertIsNone(self.d.read(960))

    def test_no_cpu_fallback_or_redirect(self):
        self.d.configure('rewrite',self.ref)
        for reply in (health(device='cpu'),health(backend='espeak'),health(sample_rate=24000),
                      Reply(status=302)):
            self.d.reset()
            self.responses.append(reply)
            self.d.feed('test')
            self.wait(lambda:'Expected' in self.d.status or '302' in self.d.status)
            self.assertFalse(self.d.ready)
            self.assertEqual(self.d.read(1024),bytes(1024))
        self.assertEqual([x[1] for x in self.requests],['/health']*4)

    def test_reject_truncated_stream_and_malformed_model_text(self):
        self.d.configure('translate',self.ref)
        self.responses.extend([health(),line('ok'),Reply(parts=[b'odd'])])
        self.d.feed('test')
        self.wait(lambda:'incomplete' in self.d.status)
        self.assertEqual(self.d.read(960),bytes(960))
        self.d.reset()
        self.responses.extend([health(),line('<think>hidden</think>')])
        self.d.feed('test')
        self.wait(lambda:'invalid speech' in self.d.status)
        self.assertEqual(self.requests[-1][1],'/v1/chat/completions')
        self.assertEqual(self.d.read(960),bytes(960))
