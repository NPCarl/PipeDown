"""Test both A/B tracks through an isolated sink, with no physical microphone."""
from pathlib import Path
import sys
import time
import math
import os
from array import array
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import audio
import studio

key = 'pipedown_playtest'
sink = audio.pulse('load-module','module-null-sink','sink_name='+key,'rate=48000')
try:
    os.environ['PULSE_SINK'] = key
    events = []
    raw = array('h',(int(8000*math.sin(i*.04)) for i in range(48000))).tobytes()
    job = studio.Audition('', 'original',False,audio.DEFAULT,(raw,bytes(len(raw))),lambda *a:events.append(a))
    job.start()
    time.sleep(.4)
    job.side = 'processed'
    job.join(10)
    assert events[-1]==('finish','original',None,''), events[-1:]
    assert any(e[0]=='playhead' and e[1]==1 for e in events)
    print('A/B playback and progress passed')
finally:
    audio.pulse('unload-module',sink)
