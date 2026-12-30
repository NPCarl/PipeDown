#!/usr/bin/python3
import json
import os
import signal
import subprocess
import sys
import threading
import time

import gi
gi.require_version('Gtk', '3.0')
gi.require_version("Gdk", "3.0")
from gi.repository import Gtk, GLib, Gio, Gdk, Pango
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


def decorate(widget, name):
    widget.get_style_context().add_class(name)
    return widget


def icon_button(icon, tip, callback=None):
    w = Gtk.Button() if callback else Gtk.ToggleButton()
    w.set_image(Gtk.Image.new_from_icon_name(icon, Gtk.IconSize.BUTTON))
    w.set_tooltip_text(tip)
    w.get_accessible().set_name(tip)
    if callback:
        w.connect('clicked', lambda _: callback())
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
        self.closed = False
        self.writing = 0
        self.reloading = False
        self.catalog = None
        self.subscriber = None
        self.subscription = 0
        self.retry = 0
        self.last_poll = time.monotonic()
        self.normal_size = (560, 690)
        self.connect('destroy', self.shutdown)
        self.connect('key-press-event', self.keypress)
        self.set_icon_name('io.github.pipedown.Linux')
        self.set_default_size(*self.normal_size)
        self.set_name('pipedown')
        css = Gtk.CssProvider()
        css.load_from_data(b"""
            #pipedown .panel {
                background-color: alpha(@theme_base_color, 0.66);
                border: 1px solid alpha(@theme_fg_color, 0.14);
                border-radius: 12px;
            }
            #pipedown .section { font-weight: bold; }
            #pipedown .subtle { font-size: 92%; }
            #pipedown progressbar trough, #pipedown progressbar progress {
                min-height: 8px; border-radius: 5px;
            }
            #pipedown .peak progress { background: #e47b25; }
            #pipedown .meters { font-feature-settings: "tnum"; }
        """)
        Gtk.StyleContext.add_provider_for_screen(self.get_screen(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        self.header = Gtk.HeaderBar(title='PipeDown', show_close_button=True, subtitle='Stopped')
        self.set_titlebar(self.header)
        self.start = button('Start', self.toggle)
        self.start.set_tooltip_text('Start or stop the virtual microphone (Ctrl+Enter)')
        self.header.pack_start(self.start)
        self.compact = icon_button('view-restore-symbolic', 'Toggle compact view (Ctrl+K)')
        self.compact.connect('toggled', lambda _: self.layout())
        self.header.pack_end(self.compact)
        self.mute = Gtk.ToggleButton(label='Mute', active=bool(saved.get('mute', False)))
        self.mute.set_tooltip_text('Mute only the virtual microphone (Ctrl+M)')
        self.mute.connect('toggled', self.change)
        self.header.pack_end(self.mute)
        self.header.show_all()

        body = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, border_width=16)
        self.add(body)
        monitor = decorate(Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9), 'panel')
        body.pack_start(monitor, False, False, 0)
        inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=9, border_width=14)
        monitor.add(inner)
        self.state = decorate(label('Stopped'), 'section')
        self.details = decorate(Gtk.Label(label='48 kHz · Mono'), 'dim-label')
        row(inner, self.state, self.details)
        self.meters = []
        for name in ('Input', 'Output'):
            bar = Gtk.ProgressBar(hexpand=True)
            db = Gtk.Label(label='−72 dB', width_chars=8)
            row(inner, Gtk.Label(label=name, width_chars=7, xalign=0), bar, db)
            decorate(db, "meters")
            bar.get_accessible().set_name(name+" peak level")
            self.meters.append((bar, db))
        self.note = decorate(label(''), 'subtle')
        self.note.set_selectable(True)
        body.pack_start(self.note, False, False, 0)
        self.setup = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        body.pack_start(self.setup, False, False, 0)
        self.source = Gtk.ComboBoxText(hexpand=True)
        self.source.get_accessible().set_name('Microphone')
        renderer = self.source.get_cells()[0]
        renderer.set_property('ellipsize', Pango.EllipsizeMode.END)
        renderer.set_property('max-width-chars', 32)
        self.source.connect('changed', self.choose)
        self.refresh = icon_button('view-refresh-symbolic', 'Refresh microphones', self.scan)
        row(self.setup, Gtk.Label(label='Microphone', width_chars=12, xalign=0), self.source, self.refresh)
        self.backend = combo(['Lightweight · SpeexDSP', 'AI · PipeDown'], int(self.ai))
        self.backend.get_accessible().set_name('Processing engine')
        self.backend.connect('changed', self.switch_engine)
        row(self.setup, label('Processing engine'), self.backend)

        self.tabs = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE,
                              transition_duration=130, vhomogeneous=False)
        self.switcher = Gtk.StackSwitcher(stack=self.tabs, halign=Gtk.Align.CENTER)
        body.pack_start(self.switcher, False, False, 0)
        self.scroll = Gtk.ScrolledWindow()
        self.scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.scroll.set_min_content_height(150)
        self.scroll.add(self.tabs)
        body.pack_start(self.scroll, True, True, 0)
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
            w = Gtk.Switch(active=self.config[key], valign=Gtk.Align.CENTER)
            w.get_accessible().set_name(text)
            w.connect('notify::active', lambda b, _, k=key: self.update(k, b.get_active()))
            row(self.advanced, label(text), w)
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
        self.footer = row(body, decorate(label('In your call app, choose PipeDown_Microphone.'), 'dim-label'))
        self.show_all()
        self.layout()
        self.scan()
        self.subscribe()
        self.timer = GLib.timeout_add(500, self.watch)

    def page(self, name):
        card = decorate(Gtk.Box(orientation=Gtk.Orientation.VERTICAL), 'panel')
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, border_width=16)
        card.pack_start(box, False, False, 0)
        self.tabs.add_titled(card, name, name)
        return box

    def keypress(self, _, event):
        if event.state & Gtk.accelerator_get_default_mod_mask() != Gdk.ModifierType.CONTROL_MASK:
            return False
        target = {Gdk.KEY_m: self.mute, Gdk.KEY_k: self.compact, Gdk.KEY_Return: self.start}.get(event.keyval)
        if target and target.get_sensitive():
            target.clicked()
            return True
        return False

    def paint_mute(self):
        muted = self.mute.get_active()
        self.mute.set_label('Unmute' if muted else 'Mute')
        style = self.mute.get_style_context()
        (style.add_class if muted else style.remove_class)('destructive-action')

    def options(self, box, title, key, choices):
        w = combo(choices, self.config[key])
        w.get_accessible().set_name(title)
        w.connect('changed', lambda b: self.update(key, b.get_active()))
        row(box, label(title), w)

    def slider(self, box, title, key, lo, hi, step):
        w = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, lo, hi, step)
        w.get_accessible().set_name(title)
        w.set_digits(2 if step < .1 else 1)
        w.set_value_pos(Gtk.PositionType.RIGHT)
        w.set_size_request(250, -1)
        w.set_value(self.config[key])
        w.connect('value-changed', lambda b: self.update(key, b.get_value()))
        row(box, label(title), w)

    def layout(self):
        small = self.compact.get_active()
        self.set_keep_above(small)
        if small != getattr(self, 'small', False):
            if small:
                self.normal_size = self.get_size()
            self.small = small
            self.resize(*((420, 1) if small else self.normal_size))
        for w in (self.tabs, self.setup, self.scroll, self.footer):
            w.set_visible(not small)
        if not self.ai:
            self.tabs.set_visible_child_name('Sound')
        self.switcher.set_visible(self.ai and not small)
        self.advanced.set_visible(self.ai)
        self.paint_mute()
        self.custom.set_sensitive(self.config['TonePreset'] == 4)
        running = self.session is not None
        self.backend.set_sensitive(not running)
        self.source.set_sensitive(not running)
        self.refresh.set_sensitive(not running)
        self.erase.set_sensitive(not running)
        self.start.set_label('Stop' if running else 'Start')
        style = self.start.get_style_context()
        (style.remove_class if running else style.add_class)('suggested-action')
        self.header.set_subtitle(("Muted" if self.mute.get_active() else "Live") if running and self.session.ready else ("Starting…" if running else "Stopped"))
        self.start.set_sensitive(running or (bool(self.source.get_active_id()) and (not self.ai or ENGINE.is_file())))
        if not running:
            self.target.set_sensitive(False)
            self.block.set_sensitive(False)
            self.cancel.set_sensitive(False)
            self.progress.set_fraction(0)
            self.slots.set_text('Start AI to load profiles')
            self.note.set_text(self.error or ('Run pipedown-build-ai to install the AI engine.' if self.ai and not ENGINE.is_file()
                               else 'Select AI for voice profiles and Studio EQ.' if not self.ai else 'Select Start to create the virtual microphone.'))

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
        self.paint_mute()
        if self.writing:
            GLib.source_remove(self.writing)
        self.writing = GLib.timeout_add(300, self.save)

    def save(self):
        self.writing = 0
        try:
            temp = SETTINGS.with_suffix('.new')
            temp.write_text(json.dumps(dict(self.config, source=self.selected,
                                            ai=self.ai, mute=self.mute.get_active())))
            temp.replace(SETTINGS)
        except OSError as exc:
            self.note.set_text(f'Unable to save settings: {exc}')
        return False

    def choose(self, widget):
        if not self.reloading and widget.get_active_id():
            self.selected = widget.get_active_id()
            self.error = ''
            self.layout()
            self.change()

    def subscribe(self):
        # Listen to source changes instead of running pactl for every heartbeat.
        try:
            self.subscriber = subprocess.Popen(['pactl', 'subscribe'], stdout=subprocess.PIPE,
                                              env=dict(os.environ, LC_ALL='C'), stderr=subprocess.DEVNULL)
            fd = self.subscriber.stdout.fileno()
            os.set_blocking(fd, False)
            self.pending = b''
            self.subscription = GLib.io_add_watch(fd, GLib.PRIORITY_DEFAULT,
                GLib.IO_IN | GLib.IO_HUP | GLib.IO_ERR, self.device_event)
        except OSError:
            self.retry = time.monotonic()+10

    def device_event(self, fd, condition):
        try:
            chunk = os.read(fd, 8192)
        except BlockingIOError:
            return True
        except OSError:
            chunk = b''
        if not chunk:
            self.subscription = 0
            self.disconnect_events()
            self.retry = time.monotonic()+5
            self.scan()
            return False
        *lines, self.pending = (self.pending+chunk).split(b'\n')
        if any(b'on source ' in line or b'on server ' in line for line in lines):
            self.scan()
        return True

    def disconnect_events(self):
        if self.subscriber:
            self.subscriber.stdout.close()
            if self.subscriber.poll() is None:
                self.subscriber.terminate()
            threading.Thread(target=self.subscriber.wait, daemon=True).start()
            self.subscriber = None

    def shutdown(self, *_):
        self.closed = True
        for source in (self.subscription, self.timer, self.writing):
            if source:
                GLib.source_remove(source)
        if self.writing:
            self.save()
        self.disconnect_events()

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
        if self.closed:
            return
        if self.session:
            if self.selected not in devices:
                self.error = error or 'Microphone disconnected. Reconnect and refresh.'
                self.session.stop()
            return
        if devices == self.catalog and not error and not self.error:
            return
        self.catalog = devices
        self.error = error or ('' if devices else 'No microphones found. Connect a device to continue.')
        self.reloading = True
        self.source.remove_all()
        for key, name in devices.items():
            self.source.append(key, name)
        if self.selected in devices:
            self.source.set_active_id(self.selected)
        elif devices and not self.selected:
            self.source.set_active(0)
            self.selected = self.source.get_active_id()
        elif devices:
            self.error = 'Saved microphone unavailable. Choose another input or reconnect it.'
        self.reloading = False
        self.layout()

    def toggle(self):
        if self.session:
            self.session.stop()
            self.state.set_text('Stopping…')
            self.start.set_sensitive(False)
            self.header.set_subtitle('Stopping…')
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
            self.details.set_text('48 kHz · Mono')
            self.layout()
            if self.error and self.error.startswith("Microphone disconnected"):
                self.catalog = None
                self.scan()
            if self.closing:
                self.destroy()
            return
        before, after, info, drops = args
        for (bar, db), value in zip(self.meters, (before, after)):
            style = bar.get_style_context()
            (style.add_class if value > -1 else style.remove_class)('peak')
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
        self.header.set_subtitle(status)
        self.state.set_text(f"{status}  ·  {info['state']}{detail}")
        self.details.set_text('48 kHz · Mono')
        self.details.set_tooltip_text(f'{drops} audio blocks skipped, including time without a listener')
        if recording:
            self.note.set_text(f"Recording voice · {max(1, 10-int(info['progress']*10))} seconds left")
        if info['message']:
            self.note.set_text(info['message'])

    def watch(self):
        s = self.session
        if s and not s.halt.is_set():
            if time.monotonic()-s.beat > (6 if s.ready else 45):
                self.error = 'Audio stalled. Check the device and restart processing.'
                s.stop()
        now = time.monotonic()
        if not self.subscription and now >= self.retry:
            self.subscribe()
            self.scan()
        if now-self.last_poll >= (15 if self.subscription else 2):
            self.last_poll = now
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
    window = next((w for w in app.get_windows() if isinstance(w, Panel)), None)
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
    GLib.set_prgname('io.github.pipedown.Linux')
    GLib.set_application_name('PipeDown')
    os.umask(0o077)
    DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
    app = Gtk.Application(application_id='io.github.pipedown.Linux',
                          flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE)
    app.connect('command-line', command)
    for sig in (signal.SIGINT, signal.SIGTERM):
        GLib.unix_signal_add(GLib.PRIORITY_DEFAULT, sig, lambda: app.get_active_window().close() or False)
    sys.exit(app.run(sys.argv))
