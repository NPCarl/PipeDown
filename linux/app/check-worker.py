"""Run the actual framed protocol with a synthetic signal before activation."""
import subprocess
import sys
import math
from pathlib import Path
from array import array
import audio

audio.ENGINE, audio.PROFILE = map(Path, sys.argv[1:])
engine = audio.Neural(subprocess.Popen)
try:
    peak = -72
    for n in range(100):
        block = array('h', (int(11000*math.sin((n*512+i)*.032)) for i in range(512)))
        result = engine.process(block.tobytes(), audio.DEFAULT, '')
        peak = max(peak, audio.level(result))
    print('100 framed blocks passed, peak dBFS', peak)
    for action in ('target', '', 'cancel'):
        if any(engine.process(block.tobytes(), audio.DEFAULT, action)):
            raise RuntimeError('Enrollment output was not silent')
    if audio.PROFILE.exists():
        raise RuntimeError('Canceled enrollment stored a profile')
finally:
    audio.terminate(engine.proc)
