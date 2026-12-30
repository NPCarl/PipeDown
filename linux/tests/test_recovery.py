"""Force pipe closure, partial input, cancellation and cleanup faults."""
import os
import sys
import subprocess
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import audio
import studio


class Recovery(unittest.TestCase):
    def test_reader_exits_with_buffered_input(self):
        p = subprocess.Popen(['/bin/true'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        p.wait(timeout=3)
        p.stdin.write(b'pending data')
        audio.terminate(p)
        self.assertTrue(p.stdin.closed and p.stdout.closed)
        audio.terminate(p)

    def test_cleanup_error_always_finishes(self):
        for cancelled in [True,False]:
            events = []
            job = studio.Audition('', 'record',False,{},None,lambda *args:events.append(args))
            job.children = [Mock(),Mock()]
            if cancelled:
                job.halt.set()
            with patch.object(job,'capture',return_value=b'abc'), patch.object(
                    audio,'terminate',side_effect=[BrokenPipeError('closed'),None]) as close:
                job.run()
            self.assertEqual(close.call_count,2)
            self.assertEqual(len(events),1)
            self.assertEqual(events[0][:3],('finish','record',None))
            self.assertIn('Canceled' if cancelled else 'cleanup failed',events[0][3])

    def test_cancel_stalled_reader(self):
        job = studio.Audition('', 'original',False,{},(bytes(960000),b''),Mock())
        ready = threading.Event()
        original = job.launch
        def stalled(*args,**kw):
            child = original([sys.executable,'-c','import time;time.sleep(30)'],**kw)
            ready.set()
            return child
        job.launch = stalled
        job.start()
        self.assertTrue(ready.wait(3))
        job.stop()
        job.stop()
        job.join(4)
        self.assertFalse(job.is_alive())
        self.assertEqual(job.notify.call_args.args,('finish','original',None,'Canceled'))

    def test_unexpected_player_exit(self):
        events = []
        job = studio.Audition('', 'processed', False,{},(bytes(96000),bytes(96000)),
                              lambda *args:events.append(args))
        original = job.launch
        job.launch = lambda *args,**kw: original(['/bin/false'],**kw)
        job.run()
        self.assertEqual(events[-1][0],'finish')
        self.assertTrue(events[-1][3])
        self.assertEqual(sum(e[0]=='finish' for e in events),1)
