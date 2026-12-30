"""Test real GTK4 widgets and the test lab without a physical microphone."""
import json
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
    ui.SETTINGS.write_text('{"source":"usb","ai":false}')
    app.activate()
    panel = app.panel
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
    panel.quick.set_selected(3)
    for i,b in enumerate(panel.nav):
        b.set_active(True)
        tick(.18)
        assert panel.stack.get_visible_child_name()==str(i)
    if os.getenv('STUDIO_PREVIEW'):
        for index in (0,1,2):
            panel.nav[index].set_active(True)
            tick(.4)
            subprocess.run(['import','-window','root','-trim','studio-'+str(index)+'.png'],check=True)
    panel.nav[1].set_active(True)
    with patch.object(ui.studio.Audition,'capture',return_value=bytes(96000)):
        panel.test('record')
        tick(1)
    assert panel.fx_btn.get_sensitive() and panel.raw_btn.get_sensitive()
    panel.clear_take()
    assert not panel.raw
    panel.quit_app()
    saved = json.loads(ui.SETTINGS.read_text())
    assert saved['mute'] and saved['source']=='usb'
    assert not failures,failures
print('GTK4 and Libadwaita: all six views, controls, device selection and test reprocessing passed')
