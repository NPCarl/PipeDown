"""Opt-in server integration test. Uses an isolated null sink as the input."""
import os
import math
import sys
import time
import subprocess as sp
from pathlib import Path
from array import array
from contextlib import ExitStack

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import audio
from unittest.mock import patch

def run():
    key = 'pd_test_'+str(os.getpid())
    events = []
    with ExitStack() as stack:
        sid = audio.pulse('load-module', 'module-null-sink', 'sink_name='+key, 'rate=48000', 'channels=1')
        stack.callback(audio.pulse, 'unload-module', sid)
        mic = key+'.monitor'
        native = bool(os.getenv('PIPEDOWN_TEST_NATIVE'))
        if native:
            remap = audio.pulse('load-module','module-remap-source','master='+mic,
                                'source_name='+key+'_input')
            stack.callback(audio.pulse,'unload-module',remap)
            mic = key+'_input'
            time.sleep(.5)
        # Only the synthetic monitor can be used for this test.
        stack.enter_context(patch.object(audio,'inputs',return_value={mic:'Fixture'}))
        s = audio.Session(mic, False, dict(audio.DEFAULT,Native=native), False, lambda *event: events.append(event))
        s.start()
        stack.callback(s.join, 10)
        stack.callback(s.stop)
        end = time.monotonic()+8
        while not s.ready and s.is_alive() and time.monotonic()<end:
            time.sleep(.05)
        assert s.ready, events
        for _ in range(80):
            if audio.SOURCE in audio.pulse('list','short','sources'):
                break
            time.sleep(.05)
        else:
            raise RuntimeError(str(events[-1:]))
        recorder = sp.Popen(['parec','--device='+audio.SOURCE,'--raw','--format=s16le',
                             '--rate=48000','--channels=1','--latency-msec=25'],stdout=sp.PIPE)
        stack.callback(audio.terminate,recorder)
        tone = array('h',(int(20000*math.sin(i*.043)*(1+.3*math.cos(i*.001))) for i in range(96000)))
        player = sp.Popen(['pacat','--device='+key,'--raw','--format=s16le','--rate=48000',
                           '--channels=1','--latency-msec=25'], stdin=sp.PIPE)
        stack.callback(audio.terminate,player)
        import threading
        writer = threading.Thread(target=player.communicate, args=(tone.tobytes(),))
        writer.start()
        peak = max(audio.level(audio.exact(recorder.stdout,960)) for _ in range(150))
        assert peak > -55, (peak,events[-3:])
        s.muted = True
        for _ in range(100):
            audio.exact(recorder.stdout,960)
        assert not any(audio.exact(recorder.stdout,9600)), 'Mute failed'
        writer.join(4)
        s.muted = False
        for _ in range(80):
            audio.exact(recorder.stdout,960)
        assert s.ready and not s.switching and s.is_alive(),events[-2:]
        assert not any(audio.exact(recorder.stdout,9600)), 'Muted backlog replayed'
        second = sp.Popen(['pacat','--device='+key,'--raw','--format=s16le','--rate=48000',
                           '--channels=1','--latency-msec=25'], stdin=sp.PIPE)
        stack.callback(audio.terminate,second)
        writer = threading.Thread(target=second.communicate,args=(tone.tobytes(),))
        writer.start()
        assert max(audio.level(audio.exact(recorder.stdout,960)) for _ in range(150)) > -55, events[-2:]
        writer.join(4)
        print('PASS: unmute, silent backlog, fresh speech path')
    assert events[-1]==('done',''), events[-1]
    for _ in range(30):
        if audio.SOURCE not in audio.pulse('list','short','sources'):
            break
        time.sleep(.05)
    assert audio.SOURCE not in audio.pulse('list','short','sources'), 'Virtual mic was not removed'
    print('PASS: synthetic audio, virtual source, mute, teardown. Peak dBFS:', peak)

if __name__=='__main__':
    if audio.SOURCE in audio.pulse('list','short','sources'):
        sys.exit('Stop PipeDown before this test')
    run()
