"""Offline transcription of a single in-memory VoiceRig take."""
from pathlib import Path
import os
import subprocess
import sys

from .live import MODEL, WORKER


def transcribe(pcm):
    if not pcm or len(pcm)>48_000*2*12:
        raise ValueError('Record a ten-second take first.')
    if not MODEL.is_dir():
        raise ValueError('English speech model is missing.')
    prog = os.getenv('VOICERIG_STT_PYTHON',sys.executable)
    proc = subprocess.run([prog,str(WORKER),'--take','--model-dir',str(MODEL)],
                          input=pcm,capture_output=True,timeout=40)
    if proc.returncode:
        raise RuntimeError('Local speech recognition failed. Check the model and worker environment.')
    return proc.stdout.decode('utf-8').strip() or 'No speech recognized.'
