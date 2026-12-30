#!/usr/bin/python3
import json
import os
import signal
import sys
import threading
import time

import gi
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk, GLib, Gio
from audio import DATA, DEFAULT, ENGINE, PROFILE, Session, inputs

SETTINGS = DATA/'settings.json'


def row(parent, *widgets):
    box = Gtk.Box(spacing=10)
    for w in widgets:
        box.pack_start(w, w.get_hexpand(), True, 0)
    parent.pack_start(box, False, False, 0)
    return box


def label(text):
    return Gtk.Label(label=text, xalign=0, hexpand=True, wrap=True, max_width_chars=54)


def button(text, callback):
    w = Gtk.Button(label=text)
    w.connect('clicked', lambda _: callback())
    return w


def combo(items, index):
    w = Gtk.ComboBoxText()
    for name in items:
        w.append_text(name)
    w.set_active(index)
    return w


class Panel(Gtk.ApplicationWindow):
    def __init__(self, app):
        super().__init__(application=app, title='PipeDown', default_width=530)
        self.session = None
        self.closing = False
        self.error = ''
        self.config = DEFAULT.copy()
        try:
            saved = json.loads(SETTINGS.read_text())
            if not isinstance(saved, dict):
                raise ValueError
            for key, default in DEFAULT.items():
                value = saved.get(key)
                if type(value) is type(default):
                    if type(value) is int and not 0 <= value <= dict(ActivePreset=2, TonePreset=4, MicType=3)[key]:
                        continue
                    if type(value) is float and not -10 <= value <= 15:
                        continue
                    self.config[key] = value
        except (OSError, ValueError, TypeError, KeyError):
            saved = {}
        installed = ENGINE.is_file()
        self.ai = bool(saved.get('ai', installed))
        if not self.ai:
            self.config['UniversalVoiceMode'] = True
        self.selected = saved.get('source', '')
        self.scanning = False
        self.enrolled = False
        self.connect('delete-event', self.close_panel)
        body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, border_width=18)
        self.add(body)
        title = label('')
        title.set_markup('<span size="xx-large" weight="bold">PipeDown</span>    48 kHz  ·  Mono')
        self.start = button('Start', self.toggle)
        self.start.get_style_context().add_class('suggested-action')
        self.mute = Gtk.ToggleButton(label='Mute', active=saved.get('mute', False))
        self.mute.connect('toggled', self.change)
        row(body, title, self.mute, self.start)
        self.source = Gtk.ComboBoxText(hexpand=True)
        self.refresh = button('Refresh', self.scan)
        row(body, self.source, self.refresh)
        self.backend = combo(['Lightweight · SpeexDSP', 'AI · PipeDown'], int(self.ai))
        self.backend.connect('changed', self.switch_engine)
        row(body, label('Processing'), self.backend)
        self.state = label('Stopped')
        row(body, self.state)
        self.meters = []
        for name in ('Input', 'Output'):
            bar = Gtk.ProgressBar(hexpand=True)
            db = Gtk.Label(label='−72 dB', width_chars=8)
            row(body, Gtk.Label(label=name, width_chars=7, xalign=0), bar, db)
            self.meters.append((bar, db))
        self.tabs = Gtk.Notebook()
        body.pack_start(self.tabs, True, True, 0)
        sound = self.page('Sound')
        self.voices = self.page('Voices')
        self.eq = self.page('Studio EQ')
        self.options(sound, 'Isolation', 'ActivePreset', ['Full Muzzle', 'Selective Hearing', 'Polite Nod'])
        self.slider(sound, 'Output gain (dB)', 'OutputGainDb', -10, 15, .5)
        self.advanced = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9)
        sound.pack_start(self.advanced, False, False, 0)
        self.options(self.advanced, 'Microphone', 'MicType', ['Condenser', 'Dynamic', 'Headset', 'Laptop / webcam'])
        for text, key in [('Reduce keyboard clicks', 'KeyboardClickShaver'),
                          ('Tame loud shouts', 'ClutchScreamTamer'),
                          ('Boost whispers', 'WhisperBoostEnabled'),
                          ('Sleep during silence', 'EcoIdleGpuSleep')]:
            w = Gtk.CheckButton(label=text, active=self.config[key])
            w.connect('toggled', lambda b, k=key: self.update(k, b.get_active()))
            row(self.advanced, w)
        self.mode = combo(['Any Voice', 'My Voice'], int(not self.config['UniversalVoiceMode']))
        self.mode.connect('changed', self.mode_changed)
        self.slots = label('Start AI to load profiles')
        row(self.voices, self.slots, self.mode)
        row(self.voices, label('Read aloud for 10 seconds. Only the person being enrolled should speak. Output is muted during training.'))
        self.target = button('Enroll me', lambda: self.record('target'))
        self.block = button('Add blocked voice', lambda: self.record('blocked'))
        self.cancel = button('Cancel', lambda: self.record('cancel'))
        row(self.voices, self.target, self.block, self.cancel)
        self.progress = Gtk.ProgressBar(hexpand=True)
        row(self.voices, self.progress)
        self.slider(self.voices, 'My voice threshold', 'TargetVoiceSensitivity', .15, .75, .01)
        self.slider(self.voices, 'Block threshold', 'BlockedVoiceThreshold', .15, .75, .01)
        self.enable = Gtk.CheckButton(label='Block saved voices', active=self.config['BlockedVoiceEnabled'])
        self.enable.connect('toggled', lambda b: self.update('BlockedVoiceEnabled', b.get_active()))
        self.erase = button('Clear profiles…', self.clear_profiles)
        row(self.voices, self.enable, self.erase)
        self.options(self.eq, 'Tone', 'TonePreset', ['Natural', 'Warm', 'Crisp', 'Deep', 'Custom'])
        self.custom = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.eq.pack_start(self.custom, False, False, 0)
        for text, key in [('Warmth', 'Warmth'), ('Body', 'BodyMud'), ('Clarity', 'Clarity'), ('Air', 'Air')]:
            self.slider(self.custom, text+' (dB)', 'Eq'+key+'Db', -6, 6, .1)
        self.slider(self.custom, 'De-esser', 'EqDeEsserAmount', 0, 1, .01)
        self.note = label('')
        row(body, self.note)
        self.compact = Gtk.ToggleButton(label='Compact')
        self.compact.connect('toggled', lambda _: self.layout())
        row(body, label('In your call app, select PipeDown Microphone.'), self.compact)
        self.show_all()
        self.layout()
        self.scan()
        GLib.timeout_add(500, self.watch)

    def page(self, name):
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10, border_width=12)
        self.tabs.append_page(box, Gtk.Label(label=name))
        return box

    def options(self, box, title, key, choices):
        w = combo(choices, self.config[key])
        w.connect('changed', lambda b: self.update(key, b.get_active()))
        row(box, label(title), w)

    def slider(self, box, title, key, lo, hi, step):
        w = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, lo, hi, step)
        w.set_digits(2 if step < .1 else 1)
        w.set_value_pos(Gtk.PositionType.RIGHT)
        w.set_size_request(250, -1)
        w.set_value(self.config[key])
        w.connect('value-changed', lambda b: self.update(key, b.get_value()))
        row(box, label(title), w)

    def layout(self):
        small = self.compact.get_active()
        self.set_keep_above(small)
        for widget in (self.tabs, self.source.get_parent(), self.backend.get_parent()):
            widget.set_visible(not small)
        self.resize(530, 1)
        for widget in (self.voices, self.eq, self.advanced):
            widget.set_sensitive(self.ai)
        self.custom.set_sensitive(self.config['TonePreset'] == 4)
        running = self.session is not None
        self.backend.set_sensitive(not running)
        self.source.set_sensitive(not running)
        self.refresh.set_sensitive(not running)
        self.erase.set_sensitive(not running)
        self.start.set_label('Stop' if running else 'Start')
        self.start.set_sensitive(running or (bool(self.source.get_active_id()) and (not self.ai or ENGINE.is_file())))
        if not running:
            self.target.set_sensitive(False)
            self.block.set_sensitive(False)
            self.cancel.set_sensitive(False)
            self.progress.set_fraction(0)
            self.slots.set_text('Start AI to load profiles')
            self.note.set_text(self.error or ('Run pipedown-build-ai to install the AI engine.' if self.ai and not ENGINE.is_file()
                               else 'AI controls require the AI engine.' if not self.ai else 'Voice profiles stay on this computer.'))

    def switch_engine(self, widget):
        self.ai = bool(widget.get_active())
        self.error = ''
        if not self.ai:
            self.mode.set_active(0)
        self.layout()
        self.change()

    def mode_changed(self, widget):
        if widget.get_active() == 1 and not self.enrolled:
            widget.set_active(0)
            self.note.set_text('Start AI and enroll your voice first.')
            return
        self.update('UniversalVoiceMode', widget.get_active() == 0)

    def update(self, key, value):
        self.config[key] = value
        if key == 'TonePreset':
            self.custom.set_sensitive(value == 4)
        self.change()

    def change(self, *_):
        if self.session:
            self.session.config = self.config.copy()
            self.session.muted = self.mute.get_active()
        temp = SETTINGS.with_suffix('.new')
        temp.write_text(json.dumps(dict(self.config, source=self.source.get_active_id() or self.selected,
                                        ai=self.ai, mute=self.mute.get_active())))
        temp.replace(SETTINGS)

    def scan(self):
        if self.scanning:
            return
        self.scanning = True

        def worker():
            try:
                GLib.idle_add(self.devices, inputs(), '')
            except Exception as exc:
                GLib.idle_add(self.devices, {}, str(exc))
        threading.Thread(target=worker, daemon=True).start()

    def devices(self, devices, error):
        self.scanning = False
        if self.session:
            if self.selected not in devices:
                self.error = error or 'Microphone disconnected. Reconnect and refresh.'
                self.session.stop()
            return
        self.error = error or ('' if devices else 'No input devices. Connect a microphone and refresh.')
        previous = self.source.get_active_id() or self.selected
        self.source.remove_all()
        for key, name in devices.items():
            self.source.append(key, name[:48])
        if previous in devices:
            self.source.set_active_id(previous)
        elif devices:
            self.source.set_active(0)
            if previous:
                self.error = 'Previous input unavailable. Check the selected microphone before starting.'
        self.layout()

    def toggle(self):
        if self.session:
            self.session.stop()
            self.state.set_text('Stopping…')
            return
        self.selected = self.source.get_active_id()
        if not self.selected:
            return
        self.error = ''
        self.state.set_text('Starting…')
        self.note.set_text('')
        self.session = Session(self.selected, self.ai, self.config.copy(), self.mute.get_active(),
                               lambda *args: GLib.idle_add(self.event, *args))
        self.change()
        self.layout()
        self.session.start()

    def record(self, action):
        if self.session:
            self.session.actions.put(action)
            self.note.set_text('Recording…' if action != 'cancel' else 'Canceling…')

    def clear_profiles(self):
        dialog = Gtk.MessageDialog(transient_for=self, modal=True, buttons=Gtk.ButtonsType.OK_CANCEL,
                                   text='Delete your voice profile and all blocked voices?')
        if dialog.run() == Gtk.ResponseType.OK:
            PROFILE.unlink(missing_ok=True)
            self.enrolled = False
            self.mode.set_active(0)
            self.note.set_text('Profiles removed.')
        dialog.destroy()

    def event(self, kind, *args):
        if kind == 'done':
            self.session = None
            self.error = args[0] or self.error
            self.state.set_text('Stopped')
            for bar, db in self.meters:
                bar.set_fraction(0)
                db.set_text('−72 dB')
            self.layout()
            if self.closing:
                self.destroy()
            return
        before, after, info, drops = args
        for (bar, db), value in zip(self.meters, (before, after)):
            bar.set_fraction(min(1., (value+72)/72))
            db.set_text(f'{value:.0f} dB')
        self.enrolled = info['target']
        recording = info['progress'] > 0
        self.target.set_sensitive(not recording)
        self.block.set_sensitive(not recording and info['blocked'] < 4)
        self.cancel.set_sensitive(recording)
        self.progress.set_fraction(info['progress'])
        self.slots.set_text(('Enrolled' if self.enrolled else 'No profile') + f"  ·  {info['blocked']}/4 blocked")
        status = 'Muted' if self.mute.get_active() or recording else 'Live'
        detail = f"  ·  Match {info['match']:.2f}" if self.enrolled else ''
        self.state.set_text(f"{status}  ·  {info['state']}{detail}  ·  {drops} skipped blocks")
        if info['message']:
            self.note.set_text(info['message'])

    def watch(self):
        s = self.session
        if s and not s.halt.is_set():
            if time.monotonic()-s.beat > (6 if s.ready else 45):
                self.error = 'Audio stalled. Check the device and restart processing.'
                s.stop()
            elif s.ready and time.monotonic()-s.last_scan >= 2:
                s.last_scan = time.monotonic()
                self.scan()
        return True

    def close_panel(self, *_):
        if self.session:
            self.closing = True
            self.session.stop()
            return True
        return False


def command(app, cmd):
    args = cmd.get_arguments()[1:]
    window = app.get_active_window()
    if not args:
        (window or Panel(app)).present()
    elif not window:
        return 1
    elif args == ['--toggle-mute']:
        window.mute.set_active(not window.mute.get_active())
    elif args == ['--stop']:
        if window.session:
            window.session.stop()
    else:
        return 2
    return 0


if __name__ == '__main__':
    os.umask(0o077)
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    app = Gtk.Application(application_id='io.github.pipedown.Linux',
                          flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE)
    app.connect('command-line', command)
    for sig in (signal.SIGINT, signal.SIGTERM):
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, lambda: app.get_active_window().close() or False)
    sys.exit(app.run(sys.argv))
