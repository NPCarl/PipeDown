import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'app'))
import ui
app = ui.Gtk.Application(application_id='io.github.pipedown.Test')
app.register()
panel = ui.Panel(app)
panel.compact.set_active(True)
assert not panel.tabs.get_visible()
panel.compact.set_active(False)
assert panel.tabs.get_visible()
panel.destroy()
print('GTK panel passed')
