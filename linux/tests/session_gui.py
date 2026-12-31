"""Exercise the installed or source GTK window against an isolated sound server."""
import json
import math
import os
import sys
import tempfile
import time
import threading
import subprocess
from array import array
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack

assert os.getenv('STUDIO_CI') == '1', 'Use only with the disposable CI audio server'
sys.path.insert(0,os.getenv('STUDIO_PATH','/usr/lib/pipedown'))
os.environ['XDG_DATA_HOME'] = tempfile.mkdtemp()
import ui
import studio
import audio

failures = []
def fail(*exc):
    sys.__excepthook__(*exc)
    failures.append(exc)
sys.excepthook = fail
threading.excepthook = lambda exc: fail(exc.exc_type,exc.exc_value,exc.exc_traceback)
def wait(check, seconds=8):
    deadline = time.monotonic()+seconds
    while time.monotonic()<deadline:
        ui.GLib.MainContext.default().iteration(False)
        assert not failures, failures
        if check():
            return
        time.sleep(.003)
    raise AssertionError(f'Timeout at {check.__code__.co_firstlineno}: {panel.notice.get_text()} / {panel.lab_text.get_text()}')

def click(w):
    assert w.get_sensitive()
    w.emit('clicked')

def module(stack, *args):
    mid = audio.pulse('load-module',*args)
    stack.callback(audio.pulse,'unload-module',mid)
    return mid

with ExitStack() as stack:
    sink = 'pd_ci_sink'
    mic = 'pd_ci_input'
    module(stack,'module-null-sink','sink_name='+sink,'channels=1','rate=48000')
    module(stack,'module-remap-source','master='+sink+'.monitor','source_name='+mic)
    os.environ['PULSE_SINK'] = sink
    native = bool(os.getenv('PIPEDOWN_TEST_NATIVE'))
    ai = bool(os.getenv('STUDIO_AI'))
    assert not ai or audio.ENGINE.is_file()
    audio.DATA.mkdir(parents=True,exist_ok=True)
    ui.SETTINGS.write_text(json.dumps(dict(source=mic,ai=ai,Native=native,rules=[['test','Broadcast']])))
    app = ui.Studio()
    app.register()
    app.activate()
    panel = app.panel
    wait(lambda:panel.start.get_sensitive() and panel.subscription)
    assert panel.selected==mic and panel.ai==ai and panel.config['Native']==native
    for cycle in range(3):
        panel.nav[6].set_active(True)
        panel.controls["RigOn"].set_active(cycle != 0)
        panel.controls["RigRadio"].set_active(cycle == 2)
        panel.controls["RigReact"].set_active(cycle == 2)
        assert panel.config["RigOn"] == (cycle != 0)
        click(panel.start)
        wait(lambda:panel.last_frame>0)
        assert panel.session.ready
        panel.nav[4].set_active(True)
        if cycle==0:
            # Hold app discovery in flight while a real source notification arrives.
            wait(lambda:panel.app_query is None)
            release = threading.Event()
            old = studio.clients
            def delayed():
                release.wait(5)
                return old()
            panel.last_apps = time.monotonic()
            with patch.object(studio,'clients',delayed):
                panel.check_apps()
                extra = audio.pulse('load-module','module-remap-source','master='+sink+'.monitor','source_name=pd_change')
                try:
                    wait(lambda:'pd_change' in panel.devices,4)
                    assert panel.app_query is panel.session
                finally:
                    release.set()
                    audio.pulse('unload-module',extra)
            wait(lambda:panel.app_query is None and 'pd_change' not in panel.devices)
        click(panel.mute)
        assert panel.session.muted
        if cycle==0:
            wait(lambda:not panel.session.switching and panel.status.get_text()=="Muted")
        click(panel.mute)
        assert not panel.session.muted
        wait(lambda:not panel.session.switching and panel.status.get_text()=="Live")
        click(panel.start)
        wait(lambda:panel.session is None)
        wait(lambda:audio.SOURCE not in audio.pulse('list','short','sources'))
    print('PASS: GTK Start, overlapping device changes and app discovery, mute and stop x3',flush=True)
    panel.nav[6].set_active(True)
    click(panel.rig_record)
    wait(lambda:panel.progress.get_fraction()>0)
    click(panel.rig_stop)
    wait(lambda:panel.job is None)
    assert panel.rec.get_sensitive()
    # Exercise the real ten-second capture and automatic render on a silent sink.
    click(panel.rig_record)
    wait(lambda:panel.job is None,30)
    assert len(panel.raw)==960000 and panel.processed, panel.lab_text.get_text()
    assert 'quiet' in panel.lab_text.get_text(),panel.lab_text.get_text()
    print('PASS: full recording, automatic processing and quiet input guidance',flush=True)
    panel.raw = array('h',(int(12000*math.sin(i*.041)) for i in range(144000))).tobytes()
    panel.test('render')
    wait(lambda:panel.job is None,15)
    assert panel.processed and panel.fx_btn.get_sensitive()
    panel.rig_loop.set_active(True)
    click(panel.rig_b)
    wait(lambda:panel.progress.get_fraction()>.05)
    panel.rig_move(12,12)
    assert panel.job.config['RigSpace']==1 and panel.job.config['RigDrive']==0
    click(panel.rig_a)
    assert panel.job.side=='original'
    click(panel.rig_b)
    wait(lambda:panel.progress.get_fraction()>.8)
    wait(lambda:panel.progress.get_fraction()<.2)
    click(panel.rig_stop)
    wait(lambda:panel.job is None)
    panel.rig_loop.set_active(False)
    print('PASS: VoiceRig recording, XY during playback, A/B and loop',flush=True)
    panel.nav[1].set_active(True)
    for _ in range(5):
        click(panel.raw_btn)
        wait(lambda:panel.progress.get_fraction()>.04)
        click(panel.fx_btn)
        click(panel.stop_test)
        wait(lambda:panel.job is None)
        assert panel.raw_btn.get_sensitive() and panel.start.get_sensitive()
    click(panel.fx_btn)
    wait(lambda:panel.job is None)
    assert panel.lab_text.get_text()=='Playback finished.',panel.lab_text.get_text()
    print('PASS: canceled recording, reprocessing, playback cancellation x5 and replay',flush=True)
    click(panel.start)
    wait(lambda:panel.last_frame>0)
    panel.quit_app()
    wait(lambda:panel.closed)
    assert not failures
    print('PASS: restart after Test Lab and active-session shutdown',flush=True)
