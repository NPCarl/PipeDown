"""Exercise GTK in a disposable profile without opening a physical mic."""
import sys
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import ui

app = ui.Gtk.Application(application_id='io.github.pipedown.Test')
app.register()
failures = []
sys.excepthook = lambda *exc: failures.append(exc)
with tempfile.TemporaryDirectory() as folder, patch.object(ui.Panel, 'scan'):
    ui.SETTINGS = Path(folder)/'settings.json'
    ui.ENGINE = Path(folder)/'engine'
    ui.SETTINGS.write_text('{"source":"usb","ai":false}')
    panel = ui.Panel(app)
    panel.devices({'webcam': 'Camera mic'}, '')
    assert not panel.start.get_sensitive()
    assert not panel.source.get_active_id()
    panel.devices({'webcam': 'Camera mic', 'usb':'Desk mic'}, '')
    assert panel.source.get_active_id() == 'usb'
    assert panel.start.get_sensitive()
    assert not panel.switcher.get_visible()
    panel.backend.set_active(1)
    assert not panel.start.get_sensitive()
    assert panel.switcher.get_visible()
    panel.tabs.set_visible_child_name('Voices')
    panel.backend.set_active(0)
    assert panel.tabs.get_visible_child_name() == 'Sound'
    panel.compact.set_active(True)
    assert not panel.tabs.get_visible() and not panel.scroll.get_visible()
    panel.compact.set_active(False)
    assert panel.tabs.get_visible()
    panel.keypress(None, SimpleNamespace(state=ui.Gdk.ModifierType.CONTROL_MASK, keyval=ui.Gdk.KEY_m))
    assert panel.mute.get_active()
    panel.source.set_active_id('webcam')
    panel.update('OutputGainDb', 2.5)
    panel.destroy()
    saved = json.loads(ui.SETTINGS.read_text())
    assert saved['mute'] and saved['source']=='webcam' and saved['OutputGainDb']==2.5
    assert not failures, failures
print('GTK panel, saved device, compact view, engine selection, shortcuts and persistence passed')
