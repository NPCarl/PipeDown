"""Test real GTK4 widgets and the test lab without a physical microphone."""
import json
from array import array
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'app'))
import ui

app = ui.Studio()
app.register()
failures = []
def report(*exc):
    failures.append(exc)
    sys.__excepthook__(*exc)
sys.excepthook = report

def tick(seconds):
    end = time.monotonic()+seconds
    while time.monotonic()<end:
        ui.GLib.MainContext.default().iteration(False)
        time.sleep(.002)

with tempfile.TemporaryDirectory() as tmp, patch.object(ui.Panel,'scan'), patch.object(ui.Panel,'subscribe'):
    ui.SETTINGS = Path(tmp)/'settings.json'
    ui.audio.ENGINE = Path(tmp)/'Engine'
    ui.audio.PROFILE = Path(tmp)/'profile.json'
    ui.SETTINGS.write_text('{"source":"usb","ai":false,"sound_profile":"Natural","ActivePreset":2,"OutputGainDb":0.0}')
    app.activate()
    panel = app.panel
    assert panel.quick.get_selected()==1
    panel.discovered({'webcam':'Other microphone'},'PulseAudio','')
    assert not panel.start.get_sensitive()
    panel.discovered({'webcam':'Other microphone','usb':'USB microphone'},'PulseAudio','')
    assert panel.start.get_sensitive()
    panel.backend.set_selected(1)
    assert not panel.start.get_sensitive()
    panel.backend.set_selected(0)
    panel.compact_view()
    assert not panel.stack.get_visible()
    panel.compact_view()
    assert panel.stack.get_visible()
    panel.toggle_mute()
    assert panel.start.get_label()=='Start muted'
    panel.open_test.emit('clicked')
    assert panel.nav[1].get_active() and panel.lab_device.get_text()=='USB microphone'
    panel.pick_device.emit('clicked')
    assert panel.nav[0].get_active()
    panel.quick.set_selected(3)
    panel.controls["RigOn"].set_active(True)
    panel.controls["RigDrive"].set_value(.42)
    assert panel.config["RigOn"] and panel.config["RigDrive"] == .42
    for i,b in enumerate(panel.nav):
        b.set_active(True)
        tick(.18)
        assert panel.stack.get_visible_child_name()==str(i)
    panel.nav[6].set_active(True)
    tick(.3)
    fixture = array('h', (int(19000*math.sin(i*.035)*abs(math.sin(i*.000052)**3*math.sin(i*.00018))) for i in range(480000)))
    with patch.object(ui.studio.Audition,'capture',return_value=fixture.tobytes()):
        panel.rig_record.emit('clicked')
        for _ in range(100):
            tick(.08)
            if not panel.job:
                break
    assert panel.fx_btn.get_sensitive() and panel.raw_btn.get_sensitive(), panel.lab_text.get_text()
    cached = panel.processed
    panel.controls['RigOn'].set_active(False)
    panel.rig_tools.set_visible_child_name("fx")
    panel.controls["RigActor"].set_active(True)
    panel.controls["RigBed"].set_selected(1)
    assert panel.config["RigBed"]==1
    panel.rig_tools.set_visible_child_name("voices")
    panel.mode_rig.set_selected(1)
    panel.morph.set_active(True)
    panel.rig_move(12,12)
    assert panel.config["RigMix"]==0 and panel.config["RigPitch"]==12
    panel.mode_rig.set_selected(0)
    panel.rig_tools.set_visible_child_name("play")
    tick(.3)
    panel.rig_move(panel.rig_pad.get_width()-12,12)
    assert panel.config['RigOn'] and panel.config['RigDrive']==1 and panel.config['RigSpace']==1
    assert panel.rig_b.get_sensitive() and panel.processed is cached
    panel.nav[1].set_active(True)
    assert 'ORIGINAL' in panel.before.get_text()
    with patch.object(ui.studio.Audition,'capture',side_effect=RuntimeError('Calibration interrupted')):
        panel.test('calibrate')
        for _ in range(30):
            tick(.05)
            if not panel.job:
                break
    assert panel.lab_text.get_text()=='Calibration interrupted' and panel.fx_btn.get_sensitive()
    if os.getenv('STUDIO_PREVIEW'):
        panel.toggle_mute()
        ui.Adw.StyleManager.get_default().set_color_scheme(ui.Adw.ColorScheme.FORCE_DARK)
        for index in (1,0,2):
            if index==0:
                ui.audio.ENGINE.touch()
                panel.backend.set_selected(1)
            panel.nav[index].set_active(True)
            tick(.55)
            subprocess.run(['import','-window','root','-trim','studio-'+str(index)+'.png'],check=True)
        panel.toggle_mute()
    panel.source.set_selected(0)
    assert not panel.raw and not panel.fx_btn.get_sensitive()
    panel.source.set_selected(1)
    panel.clear_take()
    assert not panel.raw
    panel.quit_app()
    saved = json.loads(ui.SETTINGS.read_text())
    assert saved['sound_profile']=='Broadcast'
    assert saved['mute'] and saved['source']=='usb'
    assert not failures,failures
print('GTK4 and Libadwaita: all seven views, controls, device selection and test reprocessing passed')
