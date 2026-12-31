#!/usr/bin/python3
"""PipeDown Studio. The GTK main loop owns all widgets and persistent settings."""
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

# Prefer the software renderer for stable waveform drawing on mixed-GPU desktops.
os.environ.setdefault("GSK_RENDERER", "cairo")

import gi
gi.require_version('Gtk', '4.0')
gi.require_version('Gdk', '4.0')
gi.require_version('Adw', '1')
from gi.repository import Adw, Gdk, Gio, GLib, GObject, Gtk, Pango
import audio
import studio
import voicerig

SETTINGS = audio.DATA/'settings.json'
AUTOSTART = Path(os.getenv('XDG_CONFIG_HOME') or Path.home()/'.config')/'autostart/io.github.pipedown.Linux.desktop'
PAGES = [('Dashboard','audio-input-microphone-symbolic'),('Test Lab','media-playback-start-symbolic'),
         ('Voice Studio','audio-volume-high-symbolic'),('Isolation','system-users-symbolic'),
         ('Applications','view-grid-symbolic'),('Settings','preferences-system-symbolic'),
         ('VoiceRig','audio-volume-high-symbolic')]
LEVELS = ['Full Muzzle', 'Selective Hearing', 'Polite Nod']
TONES = ['Natural','Warm','Crisp','Deep','Custom']
STYLE = Path(__file__).resolve().with_name('studio.css')


def style(w, names):
    for name in names.split():
        w.add_css_class(name)
    return w


def box(*items, vertical=False, gap=10, css=''):
    b = Gtk.Box(orientation=Gtk.Orientation.VERTICAL if vertical else Gtk.Orientation.HORIZONTAL,
                spacing=gap)
    for w in items:
        b.append(w)
    return style(b,css)


def column(*items, **opts):
    return box(*items,vertical=True,**opts)


def margin(w, x):
    for side in ('start','top','end','bottom'):
        getattr(w,'set_margin_'+side)(x)
    return w


def label(text='', css='', grow=True):
    return style(Gtk.Label(label=text,xalign=0,wrap=grow,wrap_mode=Pango.WrapMode.WORD_CHAR,
                           hexpand=grow,selectable=False),css)


def hint(text):
    return label(text,'caption dim-label')


def btn(title, fn, css='', icon=None):
    w = Gtk.Button(valign=Gtk.Align.CENTER)
    if icon:
        w.set_icon_name(icon)
        w.set_tooltip_text(title)
        w.update_property([Gtk.AccessibleProperty.LABEL],[title])
    else:
        w.set_label(title)
    w.connect('clicked',lambda _:fn())
    return style(w,css)


def card(*items):
    return column(*items,gap=10,css='card pod')


def line(name, widget):
    return box(label(name),widget,css='line')


def switch(value,fn):
    w = Gtk.Switch(active=value,valign=Gtk.Align.CENTER)
    w.connect('notify::active',lambda w,_:fn(w.get_active()))
    return w


def choice(names,index,fn):
    w = Gtk.DropDown.new_from_strings(names)
    w.set_selected(index)
    w.connect('notify::selected',lambda w,_:fn(w.get_selected()) if w.get_selected()<len(names) else None)
    return w


def load_settings():
    try:
        saved = json.loads(SETTINGS.read_text())
        return saved if isinstance(saved,dict) else {}
    except (OSError,ValueError):
        return {}


class Scope(Gtk.DrawingArea):
    """Paired peak envelopes. Each lane keeps its own fixed scale."""
    def __init__(self):
        super().__init__(height_request=134,hexpand=True)
        self.data = [deque([-72.]*112,maxlen=112) for _ in range(2)]
        self.set_draw_func(self.draw)

    def push(self, a, b):
        for lane,value in zip(self.data,(a,b)):
            lane.append(value)
        self.queue_draw()

    def show_take(self, raw, result):
        for lane,data in zip(self.data,(raw,result)):
            lane.clear()
            lane.extend(studio.envelope(data) or [-72.]*112)
        self.queue_draw()

    def draw(self, _, cr, width, height):
        cr.set_line_width(1)
        cr.set_source_rgba(.76,.88,1,.09)
        for i in range(17):
            x = int(width*i/16)+.5
            cr.move_to(x,0)
            cr.line_to(x,height)
        for i in (1,2,3):
            cr.move_to(0,int(height*i/4)+.5)
            cr.line_to(width,int(height*i/4)+.5)
        cr.stroke()
        for j,lane in enumerate(self.data):
            y = height*(.25+.5*j)
            rgb = (.55,.72,1) if j==0 else (.36,.96,.77)
            pitch = width/len(lane)
            cr.set_line_cap(1)
            for i,db in enumerate(lane):
                x = (i+.5)*pitch
                h = max(.35, (max(0,(db+70)/70)**1.8)*height*.205)
                cr.set_line_width(max(1,pitch*.55))
                cr.set_source_rgba(*((1.,.48,.4) if db>-1 else rgb),.35 if db<=-70 else .96)
                cr.move_to(x,y-h)
                cr.line_to(x,y+h)
                cr.stroke()


class Panel(Adw.ApplicationWindow):
    def __init__(self,app):
        super().__init__(application=app,title='PipeDown Studio',default_width=988,default_height=790)
        saved = load_settings()
        self.config = audio.DEFAULT.copy()
        self.config.update(Adaptive=False, Echo=False, Native=False, SafeBuffer=False, ManualDynamics=False,
                           VoiceSmoothingAgc=.58, SilenceCleanup=.38, NeuralVoiceIsolation=.88)
        for k,v in self.config.items():
            x = saved.get(k)
            if type(x) is type(v):
                if type(x) is int and not 0<=x<=dict(MicType=3,TonePreset=4,ActivePreset=2)[k]:
                    continue
                if type(x) is float and not -10<=x<=15:
                    continue
                self.config[k] = x
        for key,default in voicerig.DEFAULTS.items():
            value = saved.get(key)
            valid = type(value) is type(default) and 0 <= value <= (3 if key=='RigBed' else 1)
            self.config[key] = value if valid else default
        self.ai = bool(saved.get('ai',audio.ENGINE.is_file()))
        self.saved_preset = saved.get('sound_profile')
        self.rescan = False
        self.stop_reason = ''
        self.test_error = ''
        self.take_peak = None
        if not self.ai:
            self.config['UniversalVoiceMode'] = True
        self.selected = saved.get('source','') if isinstance(saved.get('source'),str) else ''
        self.muted = bool(saved.get('mute',False))
        self.background = bool(saved.get('background',False))
        self.rules = [r for r in (saved.get('rules') if isinstance(saved.get('rules'),list) else []) if isinstance(r,list) and len(r)==2 and
                      isinstance(r[0],str) and isinstance(r[1],str) and r[1] in studio.PRESETS]
        self.override = None
        self.session = self.job = self.app_query = None
        self.device_buffer = b''
        self.raw = self.processed = b''
        self.suggestion = None
        self.closed = self.closing = self.syncing = self.scanning = False
        self.devices = {}
        self.writing = self.subscription = self.retry = 0
        self.subscriber = None
        self.last_poll = self.last_apps = 0
        self.controls = {}
        self.small = False
        self.normal_size = (988,790)
        self.last_epoch = -1
        self.last_frame = self.blocked = 0
        self.cpu = 0
        self.recording = False
        self.toast = Adw.ToastOverlay()
        self.set_content(self.toast)
        self.header = Adw.HeaderBar()
        self.status = label('Stopped','status',False)
        self.header.pack_start(self.status)
        self.title_label = label('PipeDown Studio','heading',False)
        self.header.set_title_widget(self.title_label)
        self.compact = btn('Compact view  ·  Ctrl+K',self.compact_view,'flat','view-restore-symbolic')
        self.mute = btn('Mute',self.toggle_mute,'transport')
        self.start = btn('Start',self.toggle,'suggested-action transport')
        for w in (self.start,self.mute,self.compact):
            self.header.pack_end(w)
        self.rail = column(gap=4,css='rail')
        brand = box(Gtk.Image.new_from_file(str(STYLE.with_name('io.github.pipedown.Linux.svg'))),
                    column(label('PipeDown','brand'),label('STUDIO','eyebrow dim-label'),gap=1))
        brand.get_first_child().set_pixel_size(38)
        self.rail.append(margin(brand,19))
        self.nav = []
        self.stack = Gtk.Stack(transition_type=Gtk.StackTransitionType.CROSSFADE,
                               transition_duration=145,vhomogeneous=False,hexpand=True)
        self.pages = []
        for i,(name,icon) in enumerate(PAGES):
            b = Gtk.ToggleButton()
            if self.nav:
                b.set_group(self.nav[0])
            b.set_child(box(Gtk.Image.new_from_icon_name(icon),label(name),gap=12))
            b.connect('toggled',lambda w,j=i:self.go(j) if w.get_active() else None)
            b.set_margin_start(10)
            b.set_margin_end(10)
            self.nav.append(style(b,'flat nav'))
            self.rail.append(b)
            page = column(gap=16)
            self.pages.append(page)
            self.stack.add_named(page,str(i))
        filler = Gtk.Box(vexpand=True)
        self.rail.append(filler)
        self.system = hint('Checking audio…')
        self.rail.append(margin(column(self.system,hint('48 kHz  /  Mono  /  CPU'),gap=5),16))
        self.rail.set_size_request(200,-1)
        self.scope = Scope()
        self.before = label('INPUT    −∞','in readout')
        self.after = label('OUTPUT    −∞','out readout')
        self.metric = label('48 kHz','quiet readout',False)
        self.graph = column(box(self.before,self.after,self.metric),self.scope,css='scope',gap=6)
        self.heading = label('Dashboard','hero')
        self.engine_name = label('','dim-label',False)
        self.top = box(self.heading,self.engine_name)
        self.notice = hint('')
        self.notice.set_selectable(True)
        self.center = margin(column(self.top,self.graph,self.notice,self.stack,gap=14),22)
        self.scroll = Gtk.ScrolledWindow(hexpand=True,vexpand=True,hscrollbar_policy=Gtk.PolicyType.NEVER)
        self.scroll.set_child(self.center)
        self.toast.set_child(column(self.header,box(self.rail,self.scroll,gap=0),gap=0))
        self.dashboard()
        self.lab()
        self.voice()
        self.isolation()
        self.apps()
        self.settings()
        self.voice_rig()
        self.nav[0].set_active(True)
        self.refresh()
        self.scan()
        self.subscribe()
        self.timer = GLib.timeout_add(500,self.watch)
        self.connect('close-request',self.closing_window)

    def say(self, message):
        self.toast.add_toast(Adw.Toast(title=message,timeout=4))

    def go(self, index):
        self.stack.set_visible_child_name(str(index))
        self.heading.set_text(PAGES[index][0])
        self.graph.set_visible(self.small or index in (0,1,2))
        self.scroll.get_vadjustment().set_value(0)
        self.refresh()
        if index==1 and self.raw:
            self.display_take()
        elif self.raw:
            self.scope.show_take(None,None)
            self.before.set_text('INPUT     —')
            self.after.set_text('OUTPUT     —')

    def dashboard(self):
        self.source = Gtk.DropDown(hexpand=True)
        self.source.set_enable_search(True)
        self.source.connect('notify::selected',self.select_source)
        self.backend = choice(['Lightweight','AI · PipeDown'],int(self.ai),self.change_engine)
        self.mode = choice(['Any Voice','My Voice'],int(not self.config['UniversalVoiceMode']),self.change_mode)
        self.refresh_btn = btn('Refresh devices',self.scan,'flat','view-refresh-symbolic')
        preset_index = 0
        if isinstance(self.saved_preset,str) and self.saved_preset in studio.PRESETS and not self.config['Adaptive']:
            if all(self.config[k]==v for k,v in studio.preset(self.saved_preset).items()):
                preset_index = list(studio.PRESETS).index(self.saved_preset)+1
        self.quick = choice(['Custom']+list(studio.PRESETS),preset_index,self.apply_preset)
        self.open_test = btn('Test microphone',lambda:self.nav[1].set_active(True))
        self.pages[0].append(card(box(label('Microphone','heading'),self.open_test),
            box(self.source,self.refresh_btn),
            box(label('Processing'),self.backend,self.mode)))
        self.pages[0].append(card(line('Sound profile', self.quick),
            self.option('Noise reduction','ActivePreset',LEVELS),
            self.slider('Output gain','OutputGainDb',-10,15,.5,' dB'),
            self.flag('Adapt to steady room noise','Adaptive')))
        self.pages[0].append(hint('Mute affects the virtual mic only. Other apps can still open your physical mic.'))

    def lab(self):
        page = self.pages[1]
        self.lab_text = label('Record 10 seconds of speech, then compare the original and filtered sound.')
        self.lab_device = hint('')
        self.pick_device = btn('Change mic',lambda:self.nav[0].set_active(True),'flat')
        page.append(box(self.lab_device,self.pick_device))
        self.progress = Gtk.ProgressBar()
        self.rec = btn('Record 10 seconds',lambda:self.test('record'),'suggested-action transport')
        self.stop_test = btn('Stop',self.cancel_test,'destructive-action')
        self.raw_btn = btn('A   ·   Original',lambda:self.test('original'),'listen')
        self.fx_btn = btn('B   ·   Processed',lambda:self.test('processed'),'listen')
        for b in (self.raw_btn,self.fx_btn):
            b.set_hexpand(True)
        self.redo = btn('Reprocess take',lambda:self.test('render'))
        self.discard = btn('Discard',self.clear_take,'flat')
        self.cal = btn('Calibrate  ·  30 s',lambda:self.test('calibrate'))
        self.accept = btn('Apply suggestion',self.apply_calibration,'suggested-action')
        self.advice = label('Start in a quiet room. Follow the prompts for silence, typing, clicks and speech.')
        page.append(card(box(label('Listening test','heading'),self.rec,self.stop_test),self.lab_text,self.progress,
                         box(self.raw_btn,self.fx_btn),box(hint('Headphones recommended. Audio stays in memory.'),self.redo,self.discard)))
        page.append(card(box(label('Room calibration','heading'),self.cal),self.advice,self.accept))
        page.append(hint('Recording uses your physical mic even when virtual output is muted. Echo cancellation and app rules are off during tests.'))

    def option(self,title,key,names):
        w = choice(names,self.config[key],lambda v:self.set_value(key,v))
        self.controls[key] = w
        return line(title,w)

    def slider(self,title,key,lo,hi,step,unit=''):
        w = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL,lo,hi,step)
        w.set_hexpand(True)
        w.set_draw_value(False)
        w.set_value(self.config[key])
        val = label('','readout',False)
        val.set_width_chars(8)
        def update(w):
            v = round(w.get_value(),2)
            val.set_text(f'{v:g}{unit}')
            self.set_value(key,v)
        val.set_text(f'{self.config[key]:g}{unit}')
        w.connect('value-changed',update)
        w.update_property([Gtk.AccessibleProperty.LABEL],[title])
        self.controls[key] = w
        name = label(title,'',False)
        name.set_width_chars(16)
        return box(name,w,val)

    def flag(self,title,key):
        w = switch(self.config[key],lambda v:self.set_value(key,v))
        self.controls[key] = w
        return line(title,w)

    def voice(self):
        p = self.pages[2]
        self.studio = column(card(self.option('Tone','TonePreset',TONES),
            hint('Choose Custom to adjust four frequency bands and reduce sibilance.')))
        self.eq = card(*(self.slider(title,key,-6,6,.1,' dB') for title,key in
            [('135 Hz · Warmth','EqWarmthDb'),('360 Hz · Body','EqBodyMudDb'),
             ('3.1 kHz · Clarity','EqClarityDb'),('8.2 kHz · Air','EqAirDb')]),
             self.slider('De-esser','EqDeEsserAmount',0,1,.01))
        self.studio.append(self.eq)
        self.dynamics = column(self.slider('Leveling','VoiceSmoothingAgc',0,1,.01),
                               self.slider('Silence gate','SilenceCleanup',0,1,.01),
                               self.slider('Isolation','NeuralVoiceIsolation',.1,1,.01))
        self.studio.append(card(self.flag('Override preset dynamics','ManualDynamics'),self.dynamics))
        self.studio.append(card(self.option('Microphone type','MicType',['Condenser','Dynamic','Headset','Laptop / webcam']),
            self.flag('Reduce keyboard clicks','KeyboardClickShaver'),self.flag('Tame loud shouts','ClutchScreamTamer'),
            self.flag('Lift quiet speech','WhisperBoostEnabled'),self.flag('Sleep during silence','EcoIdleGpuSleep')))
        p.append(self.studio)
        p.append(btn('Compare in Test Lab',lambda:self.nav[1].set_active(True)))

    def clear_rig_take(self):
        if not self.job and not self.session:
            self.clear_take()

    def set_loop(self,enabled):
        if self.job and self.job.action in ('original','processed'):
            self.job.loop = enabled

    def voice_rig(self):
        root = self.pages[6]
        tools = Gtk.Stack(hexpand=True,vhomogeneous=False)
        root.append(Gtk.StackSwitcher(stack=tools))
        root.append(tools)
        page,fx,voices = column(gap=12),column(gap=12),column(gap=12)
        for ident,title,child in [('play','Record & play',page),('fx','Effects',fx),('voices','Live voices',voices)]:
            tools.add_titled(child,ident,title)
        self.rig_tools = tools
        self.rig_record = btn('Record 10 s',lambda:self.test('render' if self.raw and not self.processed else 'record'),'suggested-action')
        self.rig_stop = btn('Stop',self.cancel_test,'destructive-action')
        self.rig_a = btn('A · Original',lambda:self.test('original'))
        self.rig_b = btn('B · VoiceRig',lambda:self.test('processed'))
        self.rig_loop = Gtk.CheckButton(label='Loop')
        self.rig_loop.connect('toggled',lambda w:self.set_loop(w.get_active()))
        self.rig_status = hint('')
        self.rig_progress = Gtk.ProgressBar()
        self.lab_text.bind_property('label',self.rig_status,'label',GObject.BindingFlags.SYNC_CREATE)
        self.progress.bind_property('fraction',self.rig_progress,'fraction',GObject.BindingFlags.SYNC_CREATE)
        page.append(card(box(self.flag('VoiceRig master','RigOn'),self.rig_loop,self.rig_stop),
                         box(self.rig_record,self.rig_a,self.rig_b,btn('Discard',self.clear_rig_take,'flat')),
                         self.rig_progress,self.rig_status,
                         hint('Record once. Play B and drag to hear changes. A stays dry. Recording uses your physical mic even when muted.')))
        pad = Gtk.DrawingArea(hexpand=True,content_height=170)
        self.rig_pad = pad
        self.morph = Gtk.CheckButton(label='Control live RVC mix and pitch instead')
        self.morph.connect('toggled',lambda _:pad.queue_draw())
        def draw(_,cr,w,h):
            cr.set_source_rgb(.055,.105,.16)
            cr.paint()
            cr.set_line_width(1)
            for i in range(1,8):
                cr.set_source_rgba(.48,.78,.89,.32 if i==4 else .12)
                cr.move_to(i*w/8,0)
                cr.line_to(i*w/8,h)
                cr.move_to(0,i*h/8)
                cr.line_to(w,i*h/8)
                cr.stroke()
            if self.morph.get_active():
                x = 12+(w-24)*self.config['RigMix']
                y = 12+(h-24)*(12-self.config['RigPitch'])/24
            else:
                x = 12+(w-24)*self.config['RigDrive']
                y = 12+(h-24)*(1-self.config['RigSpace'])
            cr.set_source_rgba(.36,.96,.81,.45)
            cr.move_to(x,0)
            cr.line_to(x,h)
            cr.move_to(0,y)
            cr.line_to(w,y)
            cr.stroke()
            cr.set_source_rgb(.36,.96,.81)
            cr.arc(x,y,8,0,2*math.pi)
            cr.fill()
        pad.set_draw_func(draw)
        def move(x,y):
            drive = (x-12)/max(1,pad.get_width()-24)
            space = 1-(y-12)/max(1,pad.get_height()-24)
            if self.morph.get_active():
                self.apply_values(dict(RigMix=round(min(1,max(0,drive)),2),RigPitch=round(min(12,max(-12,space*24-12)),1)))
                pad.queue_draw()
                return
            self.apply_values({'RigOn':True,'RigDrive':round(min(1,max(0,drive)),2),
                               'RigSpace':round(min(1,max(0,space)),2)})
            pad.queue_draw()
        self.rig_move = move
        drag = Gtk.GestureDrag.new()
        drag.connect('drag-begin',lambda _,x,y:move(x,y))
        def update(g,dx,dy):
            ok,x,y = g.get_start_point()
            if ok:
                move(x+dx,y+dy)
        drag.connect('drag-update',update)
        pad.add_controller(drag)
        self.axes = label('Clean → Distorted      ·      Dry ↑ Echo','heading')
        self.morph.connect('toggled',lambda w:self.axes.set_text('Natural → Converted     ·     Low ↑ High' if w.get_active() else 'Clean → Distorted      ·      Dry ↑ Echo'))
        page.append(card(self.axes,pad,self.morph,
                         self.slider('Drive','RigDrive',0,1,.01),
                         self.slider('Room','RigSpace',0,1,.01)))
        for key in ('RigDrive','RigSpace'):
            self.controls[key].connect('value-changed',lambda _:pad.queue_draw())
        self.take_text = hint('')
        self.take_text.set_selectable(True)
        self.take_button = btn('Transcribe take',self.transcribe_take)
        self.reading_take = False
        page.append(card(self.take_button,self.take_text))
        fx.append(card(self.flag('Radio comms','RigRadio'),
                         self.flag('React to volume','RigReact'),
                         hint('Quiet phrases add room reflections. Loud phrases add grit.')))


        status = hint('Prepare 5–10 seconds of speech locally. Longer files use the first 10 seconds. Voice cloning is offline.')
        def prepare(path):
            if not path or not choose.get_sensitive():
                return False
            choose.set_sensitive(False)
            status.set_text('Preparing reference…')
            def done(message):
                choose.set_sensitive(True)
                if message.startswith('Reference saved') and not self.session:
                    self.load_references()
                status.set_text(message)
                return False
            def convert():
                try:
                    from voicerig.profiles import ProfileManager
                    profile = ProfileManager().import_zero_shot_wav(path)
                    message = 'Reference saved locally · ' + profile['display_name'] + ' · 48 kHz mono'
                except Exception as exc:
                    message = 'Import failed · ' + str(exc)
                GLib.idle_add(done,message)
            threading.Thread(target=convert,daemon=True).start()
            return True
        def browse():
            dialog = Gtk.FileChooserNative.new('Choose reference audio',self,Gtk.FileChooserAction.OPEN,'Import','Cancel')
            self.rig_dialog = dialog
            def response(d,result):
                if result == Gtk.ResponseType.ACCEPT and d.get_file():
                    prepare(d.get_file().get_path())
                d.destroy()
                self.rig_dialog = None
            dialog.connect('response',response)
            dialog.show()
        choose = btn('Import voice reference',browse)
        drop = Gtk.DropTarget.new(Gio.File,Gdk.DragAction.COPY)
        drop.connect('drop',lambda _,file,x,y:prepare(file.get_path()))
        choose.add_controller(drop)
        voices.append(card(line('Drop audio here',choose),status))

        prompt = Gtk.Entry(placeholder_text='1940s detective on a stormy payphone',hexpand=True,max_length=512)
        feedback = hint('Sends only your description to the local LLM. Preview the values before applying.')
        proposal = {}
        def accept():
            if proposal:
                self.apply_values(proposal.copy())
                pad.queue_draw()
                clear()
                feedback.set_text('Applied. VoiceRig master is unchanged.')
        def clear(*_):
            proposal.clear()
            apply.set_sensitive(False)
        def suggest():
            text = prompt.get_text()
            clear()
            generate.set_sensitive(False)
            prompt.set_sensitive(False)
            feedback.set_text('Asking the local model…')
            def complete(result,message):
                generate.set_sensitive(True)
                prompt.set_sensitive(True)
                if result:
                    proposal.update(result)
                    apply.set_sensitive(True)
                feedback.set_text(message)
                return False
            def worker():
                try:
                    from voicerig.designer import design
                    result = design(text)
                    summary = 'Drive {RigDrive:.2f} · Room {RigSpace:.2f} · Radio {RigRadio} · React {RigReact}'.format(**result)
                    GLib.idle_add(complete,result,summary)
                except Exception as exc:
                    GLib.idle_add(complete,None,'No changes. Check the local LLM · '+str(exc)[:140])
            threading.Thread(target=worker,daemon=True).start()
        generate = btn('Design',suggest)
        apply = btn('Apply',accept)
        clear()
        prompt.connect('changed',clear)
        self.voice_tools(voices,fx)
        fx.append(card(label('Prompt to DSP','heading'),box(prompt,generate,apply),feedback))

    def transcribe_take(self):
        sample = self.raw
        if not sample or self.reading_take:
            return
        self.reading_take = True
        self.take_text.set_text('Recognizing English locally…')
        self.refresh()
        def finish(text):
            self.reading_take = False
            if not self.closed:
                if self.raw is sample:
                    self.take_text.set_text(text)
                self.refresh()
            return False
        def decode():
            try:
                from voicerig.take import transcribe
                result = transcribe(sample)
            except Exception as exc:
                result = str(exc)
            GLib.idle_add(finish,result)
        threading.Thread(target=decode,daemon=True).start()

    def voice_tools(self,page,fx):
        self.config.update(RigPitch=0.,RigMix=1.,RigCustomIR=False)
        self.reference_paths = ['']
        self.reference = Gtk.DropDown.new_from_strings(['No reference'])
        self.load_references()
        self.captions = Gtk.Switch()
        self.stage = Gtk.Switch()
        self.bleep = Gtk.Entry(placeholder_text='Words, separated by commas',max_length=160)
        self.rvc_path = Gtk.Entry(placeholder_text='Folder with three ONNX models',hexpand=True)
        self.morph.set_sensitive(False)
        self.mode_rig = choice(['Natural mic','RVC v2 · CUDA','Character rewrite','Translate'],0,lambda _:None)
        def rvc_mode(w,_):
            use_rvc = w.get_selected()==1
            self.morph.set_sensitive(use_rvc)
            if not use_rvc:
                self.morph.set_active(False)
        self.mode_rig.connect('notify::selected',rvc_mode)
        self.roles = Gtk.Entry(placeholder_text='e.g. a dry-witted detective',max_length=320)
        self.languages = ['English','Spanish','German','French','Japanese','Korean','Italian','Chinese','Portuguese','Russian']
        self.language = choice(self.languages,0,lambda _:None)
        self.live_opts = column(line('Live microphone',self.mode_rig),
            line('English captions',self.captions),line('Cue soundstage by voice',self.stage),
            line('Experimental bleep',self.bleep),
            hint('Bleep adds 280 ms. Recognition can be late and words may be audible. Use with Natural mic only.'),
            line('Voice reference',self.reference),line('Character',self.roles),
            line('Output language',self.language),line('RVC model',self.rvc_path))
        self.live_text = label('Choose options before Start. No audio goes to a cloud service.')
        self.live_text.set_selectable(True)
        self.worker_text = hint('Rewrite and translate need English recognition, a local LLM and cloned TTS. Voice replacement stays silent while unavailable.')
        self.line_text = Gtk.Entry(placeholder_text='A line to send through the virtual mic',hexpand=True,max_length=240)
        self.say_line = btn('Speak',lambda:self.speak_live(False))
        self.double = btn('Stunt double',self.stunt)
        page.append(card(label('Live voice director','heading'),self.live_opts,self.worker_text,self.live_text,
                         box(self.line_text,self.say_line,self.double),
                         hint('Ctrl+Shift+D uses the previous 25 seconds of recognized mic speech. Speak and Stunt double send audio to your call.')))
        self.ir_message = hint('Choose a WAV impulse response for this session.')
        fx.append(card(label('Cinematic rack','heading'),self.flag('Actor triggers','RigActor'),
            self.flag('Preserve unvoiced sounds','RigPreserve'),
            self.flag('Radio squelch','RigPTT'),self.slider('Octave down','RigSub',0,1,.01),
            self.option('Soundstage','RigBed',['Off','Rain','Cockpit','Cavern']),
            self.slider('Bed level','RigBedLevel',0,1,.01),
            box(btn('Load room WAV',self.select_ir),self.flag('Custom room','RigCustomIR')),self.ir_message))
        self.controls['RigCustomIR'].set_sensitive(False)
        page.append(card(label('Live RVC controls','heading'),
            self.slider('Pitch','RigPitch',-12,12,.5,' st'), self.slider('Converted mix','RigMix',0,1,.01),
            hint('Mix below 1 or preservation blends in natural speech. CUDA requires a running FP16 worker and an exported model.')))
        self.live_timer = GLib.timeout_add(150,self.live_update)

    def select_ir(self):
        dialog = Gtk.FileChooserNative.new('Room impulse response',self,Gtk.FileChooserAction.OPEN,'Load','Cancel')
        self.ir_dialog = dialog
        def done(msg,ok):
            self.ir_message.set_text(msg)
            if ok:
                self.controls['RigCustomIR'].set_sensitive(True)
                self.apply_values(dict(RigCustomIR=True,RigOn=True))
            return False
        def load(path):
            try:
                from voicerig.rack import load_ir
                GLib.idle_add(done,load_ir(path),True)
            except Exception as exc:
                GLib.idle_add(done,str(exc),False)
        def response(d,result):
            if result==Gtk.ResponseType.ACCEPT and d.get_file():
                threading.Thread(target=load,args=(d.get_file().get_path(),),daemon=True).start()
            d.destroy()
            self.ir_dialog = None
        dialog.connect('response',response)
        dialog.show()

    def load_references(self):
        from voicerig.profiles import PROFILES_DIR
        names = ['No reference']
        self.reference_paths = ['']
        for path in sorted(PROFILES_DIR.glob('*/reference_10s.wav')):
            if not path.resolve().is_relative_to(PROFILES_DIR.resolve()):
                continue
            names.append(path.parent.name)
            self.reference_paths.append(str(path))
        self.reference.set_model(Gtk.StringList.new(names))
        self.reference.set_selected(0)

    def live_options(self):
        mode = self.mode_rig.get_selected()
        reference = self.reference_paths[self.reference.get_selected()]
        words = self.bleep.get_text().strip()
        folder = self.rvc_path.get_text().strip()
        if mode==1 and not folder:
            raise ValueError('Choose an RVC model folder before starting.')
        if mode>=2 and not reference:
            raise ValueError('Import and select a voice reference for speech replacement.')
        if words and mode:
            raise ValueError('Clear the experimental bleep list before using voice replacement.')
        return dict(listen=bool(self.captions.get_active() or self.stage.get_active() or words or mode>=2),
                    stage=self.stage.get_active(),words=words,reference=reference,
                    rvc=folder if mode==1 else '',mode=['off','off','rewrite','translate'][mode],
                    style=self.roles.get_text(),language=self.languages[self.language.get_selected()])

    def live_update(self):
        s = self.session
        bus = getattr(s,'bus',None)
        active = bool(bus and s.ready and not s.halt.is_set() and not self.muted and
                      not s.switching and not self.recording and not bus.suspended)
        self.say_line.set_sensitive(bool(active and bus.speech))
        self.double.set_sensitive(bool(active and bus.speech and bus.bridge))
        if bus:
            self.worker_text.set_text(bus.status())
            self.live_text.set_text((bus.caption or 'Listening…') if active and bus.bridge else
                                    'Live voice' if active else 'Waiting for live audio')
        else:
            self.live_text.set_text('Start the microphone to use live voice tools.')
            self.worker_text.set_text('Replacement modes stay silent until ready. Stop to change routing.')
        return True

    def stunt(self):
        self.speak_live(True)

    def speak_live(self,stunt):
        self.live_update()
        if not (self.double if stunt else self.say_line).get_sensitive():
            self.say('Start with a voice reference. Enable captions for Stunt double.')
            return
        director = self.session.bus.speech
        ok = director.stunt() if stunt else director.speak(self.line_text.get_text())
        if not ok:
            self.say(director.status)

    def isolation(self):
        p = self.pages[3]
        self.identity = label('Start the AI engine to load profiles.','heading')
        self.enroll = btn('Enroll me',lambda:self.enroll_voice('target'),'suggested-action')
        self.block = btn('Add blocked voice',lambda:self.enroll_voice('blocked'))
        self.cancel = btn('Cancel',lambda:self.enroll_voice('cancel'))
        self.enroll_bar = Gtk.ProgressBar()
        self.erase = btn('Clear profiles…',self.clear_profiles,'destructive-action')
        p.append(card(self.identity,hint('Enroll off-call. Speak alone for 10 seconds. Output is muted during enrollment. Only record others with permission.'),
                      box(self.enroll,self.block,self.cancel),self.enroll_bar))
        self.thresholds = card(self.flag('Block saved voices','BlockedVoiceEnabled'),
            self.slider('Voice threshold','TargetVoiceSensitivity',.15,.75,.01),
            self.slider('Block threshold','BlockedVoiceThreshold',.15,.75,.01))
        p.append(self.thresholds)
        p.append(card(hint('Voice embeddings are stored locally without encryption. Stop processing to remove them.'),self.erase))

    def apps(self):
        p = self.pages[4]
        self.clients = label('Start the microphone to see connected apps.')
        self.app_name = Gtk.Entry(placeholder_text='Process name, e.g. discord',hexpand=True)
        self.rule_preset = choice(list(studio.PRESETS),0,lambda v:None)
        self.rules_box = column()
        p.append(card(label('Using PipeDown','heading'),self.clients,
            hint('Only applications reported by the audio server appear. Browser tabs may share a process.')))
        p.append(card(label('Automatic profiles','heading'),
            hint('The first matching rule controls the shared microphone. Your manual settings return when no rule matches.'),
            box(self.app_name,self.rule_preset,btn('Add',self.add_rule,'suggested-action')),self.rules_box))
        self.draw_rules()

    def settings(self):
        p = self.pages[5]
        self.transport = choice(['PulseAudio compatible','Native PipeWire'],int(self.config['Native']),
                                lambda i:self.set_value('Native',bool(i)))
        self.route = card(line('Audio path',self.transport),
            self.flag('Extra buffering for dropouts','SafeBuffer'),
            self.flag('Echo cancellation · experimental','Echo'),
            hint('For echo cancellation, route your call’s speaker output to PipeDown_Speakers. Start with your physical speakers as the system default.'))
        p.append(self.route)
        self.autostart = switch(AUTOSTART.exists(),self.set_login)
        p.append(card(line('Open on login',self.autostart),
            line('Keep a live mic running when the window closes',switch(self.background,self.keep_running)),
            hint('Reopen PipeDown from Applications to restore the window. Ctrl+Q always stops and quits.')))
        p.append(card(label('Keyboard shortcuts','heading'),hint('Ctrl+Enter   Start / stop     ·     Ctrl+M   Mute     ·     Ctrl+K   Compact view'),
            hint('For a global shortcut, bind pipedown --toggle-mute in your desktop settings.'),
            btn('Quit PipeDown',self.quit_app)))

    def keep_running(self,on):
        self.background = on
        self.changed()

    def set_login(self,on):
        try:
            if on:
                AUTOSTART.parent.mkdir(parents=True,exist_ok=True)
                AUTOSTART.write_text('[Desktop Entry]\nType=Application\nName=PipeDown Studio\nExec=pipedown\n')
            else:
                AUTOSTART.unlink(missing_ok=True)
        except OSError as exc:
            self.say(str(exc))

    def add_rule(self):
        name = self.app_name.get_text().strip().casefold()
        if not name or any(r[0]==name for r in self.rules):
            self.say('Enter a unique process name.')
            return
        self.rules.append([name,list(studio.PRESETS)[self.rule_preset.get_selected()]])
        self.app_name.set_text('')
        self.draw_rules()
        self.changed()

    def remove_rule(self,rule):
        self.rules.remove(rule)
        self.draw_rules()
        self.override = None
        self.changed()

    def draw_rules(self):
        while self.rules_box.get_first_child():
            self.rules_box.remove(self.rules_box.get_first_child())
        for rule in self.rules:
            self.rules_box.append(box(label(rule[0]),hint(rule[1]),
                btn('Remove rule',lambda r=rule:self.remove_rule(r),'flat','user-trash-symbolic')))

    def effective(self):
        cfg = self.config.copy()
        if self.override:
            cfg.update(studio.preset(self.override),Adaptive=False)
        return cfg

    def select_source(self,w,_):
        idx = w.get_selected()
        if not self.syncing and idx<len(self.devices):
            self.selected = list(self.devices)[idx]
            self.suggestion = None
            self.advice.set_text('Calibrate this microphone for your room.')
            self.clear_take()
            self.refresh()
            self.changed()

    def change_engine(self,i):
        self.ai = bool(i)
        if not self.ai:
            self.mode.set_selected(0)
        self.refresh()
        self.changed()

    def change_mode(self,i):
        if i and not audio.has_target():
            self.mode.set_selected(0)
            self.say('Start AI and enroll in Isolation first.')
            return
        self.config['UniversalVoiceMode'] = not i
        self.changed()

    def set_value(self,key,value):
        if self.syncing:
            return
        self.config[key] = value
        if not key.startswith('Rig') and key not in ('Echo','Native','SafeBuffer'):
            self.quick.set_selected(0)
        self.changed()
        self.refresh()

    def apply_preset(self,i):
        if i:
            self.apply_values(studio.preset(list(studio.PRESETS)[i-1]) | {'Adaptive':False})

    def apply_values(self,values):
        self.config.update(values)
        self.syncing = True
        for key,v in values.items():
            w = self.controls.get(key)
            if isinstance(w,Gtk.Switch):
                w.set_active(v)
            elif isinstance(w,Gtk.DropDown):
                w.set_selected(v)
            elif isinstance(w,Gtk.Scale):
                w.set_value(v)
        self.syncing = False
        self.changed()
        self.refresh()

    def changed(self):
        if self.session:
            self.session.config = self.effective()
            self.session.muted = self.muted
        if self.job and self.job.action in ('original','processed'):
            self.job.config = self.config.copy()
        if self.raw and self.processed and self.render_config != studio.isolation_key(self.ai,self.config):
            self.processed = b''
            self.lab_text.set_text('Settings changed. Reprocess your original take to hear the difference.')
            if self.nav[1].get_active():
                self.display_take()
            self.refresh()
        if self.writing:
            GLib.source_remove(self.writing)
        self.writing = GLib.timeout_add(300,self.save)

    def save(self):
        self.writing = 0
        try:
            temp = SETTINGS.with_suffix('.new')
            temp.write_text(json.dumps(dict(self.config,source=self.selected,ai=self.ai,
                mute=self.muted,background=self.background,rules=self.rules,
                sound_profile=(['Custom']+list(studio.PRESETS))[self.quick.get_selected()])))
            temp.replace(SETTINGS)
        except OSError as exc:
            self.notice.set_text(str(exc))
        return False

    def refresh(self):
        busy = bool(self.job)
        running = bool(self.session)
        ready = running and self.session.ready and not self.session.halt.is_set()
        valid = self.selected in self.devices
        available = not self.ai or audio.ENGINE.is_file()
        locked = running or busy
        for w in (self.source,self.backend,self.route,self.refresh_btn):
            w.set_sensitive(not locked)
        for w in (self.mode,self.thresholds,self.studio):
            w.set_sensitive(self.ai and not busy)
        self.dynamics.set_visible(self.config['ManualDynamics'])
        self.eq.set_sensitive(self.config['TonePreset']==4)
        self.start.set_sensitive(not busy and (running or (valid and available)))
        self.start.set_label('Stop' if running else 'Start muted' if self.muted else 'Start')
        self.lab_device.set_text(self.devices.get(self.selected,'No microphone selected'))
        self.pick_device.set_sensitive(not locked)
        self.open_test.set_sensitive(not busy)
        self.open_test.set_label('Open Test Lab' if running else 'Test microphone')
        self.mute.set_label('Unmute' if self.muted else 'Mute')
        (self.mute.add_css_class if self.muted else self.mute.remove_css_class)('destructive-action')
        self.engine_name.set_text(('AI · PipeDown' if self.ai else 'SpeexDSP') +
                                  ('   /   '+self.override if self.override else ''))
        self.controls['ActivePreset'].set_sensitive(not self.config['Adaptive'])
        self.enroll.set_sensitive(ready and self.ai and not self.muted and not self.session.switching and not self.recording)
        self.block.set_sensitive(ready and self.ai and not self.muted and not self.session.switching and not self.recording and getattr(self,'blocked',0)<4)
        self.cancel.set_sensitive(self.recording)
        self.erase.set_sensitive(not locked and audio.PROFILE.exists())
        self.rec.set_sensitive(not locked and valid and available)
        self.cal.set_sensitive(not locked and valid)
        self.stop_test.set_visible(busy)
        playing = busy and self.job.action in ('original','processed')
        self.raw_btn.set_sensitive((not locked or playing) and bool(self.raw))
        self.fx_btn.set_sensitive((not locked or playing) and bool(self.processed))
        for w,key in ((self.raw_btn,'original'),(self.fx_btn,'processed')):
            (w.add_css_class if playing and self.job.side==key else w.remove_css_class)('suggested-action')
        self.redo.set_sensitive(not locked and bool(self.raw) and available)
        self.discard.set_sensitive(not locked and bool(self.raw))
        self.accept.set_visible(bool(self.suggestion) and not locked)
        self.compact.set_sensitive(not busy)
        for i,b in enumerate(self.nav):
            b.set_sensitive(not busy or b.get_active())
        self.take_button.set_sensitive(not locked and not self.reading_take and bool(self.raw))
        self.live_opts.set_sensitive(not locked)
        self.rig_stop.set_visible(busy)
        self.rig_record.set_sensitive(self.rec.get_sensitive())
        self.rig_record.set_label('Refresh take' if self.raw and not self.processed and not busy else 'Record 10 s')
        self.rig_a.set_sensitive(self.raw_btn.get_sensitive())
        self.rig_b.set_sensitive(self.fx_btn.get_sensitive())
        for button,side in ((self.rig_a,'original'),(self.rig_b,'processed')):
            (button.add_css_class if playing and self.job.side==side else button.remove_css_class)('suggested-action')
        if not available:
            msg = 'AI engine missing. Install the full package or select Lightweight.'
        elif not valid:
            msg = 'Saved microphone disconnected. Reconnect or choose another.' if self.selected else 'Connect a microphone to get started.'
        elif running and self.session.halt.is_set():
            msg = self.stop_reason or 'Stopping the virtual microphone…'
        elif running and self.session.switching:
            msg = 'Clearing buffered audio…'
        elif running and not ready:
            msg = 'Starting the audio engine…'
        elif running and self.muted:
            msg = 'Virtual microphone muted. Choose Unmute to send audio to your call.'
        elif running and self.config['Echo']:
            msg = 'For echo cancellation, choose PipeDown_Speakers as the call output.'
        elif running:
            msg = 'Call input  ·  PipeDown_Microphone'
        elif busy:
            msg = 'Private test  ·  No virtual microphone output'
        elif self.nav[1].get_active():
            msg = 'Private test · Audio stays in memory. Use headphones for playback.'
        elif self.muted:
            msg = 'Start will create a muted microphone. Choose Unmute to start with sound.'
        elif not self.ai:
            msg = 'Lightweight processing  ·  Choose AI for Studio EQ and voice isolation.'
        else:
            msg = 'Ready  ·  Start to create your virtual microphone, or try Test Lab first.'
        if (self.nav[1].get_active() or self.nav[6].get_active()) and running:
            msg = 'Choose Stop above to end live audio before recording a private test.'
        self.notice.set_text(msg)
        status = ('Testing' if busy else 'Stopped' if not running else 'Stopping' if self.session.halt.is_set()
                  else 'Switching' if self.session.switching else 'Starting' if not ready else 'Enrolling' if self.recording else 'Muted' if self.muted else 'Live')
        self.status.set_text(status)
        for key in ('live','muted'):
            self.status.remove_css_class(key)
        if status in ('Live','Muted'):
            self.status.add_css_class(status.lower())

    def compact_view(self):
        if self.job:
            return
        self.small = not self.small
        if self.small:
            self.normal_size = (max(860,self.get_width()),max(725,self.get_height()))
        for w in (self.rail,self.stack,self.top,self.notice):
            w.set_visible(not self.small)
        self.graph.set_visible(self.small or self.nav[0].get_active() or self.nav[1].get_active() or self.nav[2].get_active())
        self.title_label.set_visible(not self.small)
        self.scope.set_size_request(-1,78 if self.small else 134)
        self.set_default_size(*((530,226) if self.small else self.normal_size))

    def toggle_mute(self):
        self.muted = not self.muted
        self.changed()
        self.refresh()

    def toggle(self):
        if self.session:
            self.session.stop()
            self.refresh()
            return
        if not self.start.get_sensitive():
            return
        self.clear_take()
        self.last_frame = 0
        self.stop_reason = ''
        self.session = audio.Session(self.selected,self.ai,self.config.copy(),self.muted,
                                      lambda *a:GLib.idle_add(self.event,*a))
        try:
            options = self.live_options()
            if options['listen'] or options['rvc'] or options['reference']:
                from voicerig.live import LiveBus
                self.session.bus = LiveBus(options,1024 if self.ai else 960)
        except Exception as exc:
            self.session = None
            self.say(str(exc))
            return
        self.session.start()
        self.refresh()

    def enroll_voice(self,action):
        if self.session:
            self.session.enroll(action)

    def clear_profiles(self):
        dialog = Adw.MessageDialog(transient_for=self,heading='Delete all voice profiles?',
                                   body='This removes your enrollment and all blocked voices.')
        dialog.add_response('cancel','Cancel')
        dialog.add_response('erase','Delete')
        dialog.set_response_appearance('erase',Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_close_response('cancel')
        def response(_,name):
            if name=='erase' and not self.session and not self.job:
                audio.PROFILE.unlink(missing_ok=True)
                self.mode.set_selected(0)
                self.identity.set_text('Profiles removed.')
                self.refresh()
        dialog.connect('response',response)
        dialog.present()

    def levels(self,a,b):
        self.scope.push(a,b)
        for w,name,v in [(self.before,'INPUT',a),(self.after,'OUTPUT',b)]:
            w.set_text(f'{name}   {v:.0f} dBFS')
            (w.add_css_class if v>=-1 else w.remove_css_class)('hot')

    def event(self,kind,*args):
        if kind=='done':
            self.session = self.app_query = None
            self.recording = False
            self.override = None
            self.clients.set_text('Start the microphone to see connected apps.')
            self.identity.set_text('Start the AI engine to load profiles.')
            self.enroll_bar.set_fraction(0)
            self.metric.set_text('48 kHz')
            self.levels(-72,-72)
            self.scope.show_take(None,None)
            self.refresh()
            error = args[0] or self.stop_reason
            if error:
                self.notice.set_text(error)
                self.say(error)
            if self.closing:
                self.quit_app()
            elif not self.get_visible():
                self.present()
            return
        a,b,info,drops = args
        self.levels(a,b)
        self.metric.set_text(f"{info['ms']:.1f} ms DSP")
        self.metric.set_tooltip_text(f"Processing per block, excluding device latency. {drops} skipped blocks.")
        self.identity.set_text(('Enrolled' if info['target'] else 'No voice enrolled')+
                               f"   ·   {info['blocked']}/4 blocked" if self.ai else 'Select AI on the Dashboard to enroll.')
        if self.last_epoch != info.get('epoch') or self.last_frame==0 or self.recording != (info['progress']>0) or self.blocked!=info['blocked']:
            self.last_epoch = info.get('epoch')
            self.recording = info['progress']>0
            self.blocked = info['blocked']
            self.refresh()
        self.last_frame = time.monotonic()
        self.enroll_bar.set_fraction(info['progress'])
        if self.recording:
            self.notice.set_text(f"Output muted   ·   Speak for {10-int(10*info['progress'])} more seconds")
        elif self.config['Adaptive'] and not self.override:
            self.engine_name.set_text('Adaptive   /   '+LEVELS[info['preset']])
        if info['message'] and info['message']!='Ready':
            self.say(info['message'])

    def test(self,action):
        if self.job and self.job.action in ('original','processed') and action in ('original','processed'):
            self.job.side = action
            self.lab_text.set_text('Playing A · Original' if action=='original' else 'Playing B · Processed')
            self.refresh()
            return
        if self.job or self.session:
            return
        self.test_error = ''
        if action in ('record','calibrate'):
            if action=='record':
                self.clear_take()
            else:
                self.scope.show_take(None,None)
                self.advice.set_text('Follow the countdown above.')
            self.suggestion = None
            self.progress.set_fraction(0)
        self.job = studio.Audition(self.selected,action,self.ai,self.config.copy(),
            (self.raw,self.processed) if action in ('original','processed') else self.raw,lambda *a:GLib.idle_add(self.test_event,*a))
        self.job.loop = self.nav[6].get_active() and self.rig_loop.get_active()
        self.job_started = self.job_beat = time.monotonic()
        self.lab_text.set_text(dict(original='Playing A · Original',processed='Playing B · Processed',
            render='Processing your take…',record='Speak normally for ten seconds.',calibrate='Stay silent for five seconds.')[action])
        self.refresh()
        self.job.start()

    def test_event(self,kind,*args):
        self.job_beat = time.monotonic()
        if kind=='playhead':
            self.progress.set_fraction(args[0])
            return
        if kind=='progress':
            seconds,db = args
            calibration = self.job.action=='calibrate'
            length = 30 if calibration else 10
            self.levels(db,-72)
            self.progress.set_fraction(seconds/length)
            steps = ['Stay silent','Type on your keyboard','Click your mouse','Speak normally','Speak quietly','Speak loudly']
            stage = min(5,int(seconds//5))
            text = steps[stage] if calibration else 'Speak normally'
            remain = (stage+1)*5 if calibration else 10
            self.lab_text.set_text(f'{text}   ·   {max(0,math.ceil(remain-seconds))} s')
            return
        action,value,error = args
        error = self.test_error or error
        if action=='calibrate' and error:
            self.advice.set_text('Calibration stopped. Your settings have not changed.')
        self.job = None
        if self.closing:
            self.quit_app()
            return
        if error:
            self.progress.set_fraction(0)
            self.lab_text.set_text(error)
        elif action=='record':
            self.raw = value
            self.take_peak = audio.level(value)
            self.test('render')
            return
        elif action=='render':
            self.processed = value
            self.render_config = studio.isolation_key(self.ai,self.config)
            peak = self.take_peak if self.take_peak is not None else audio.level(self.raw)
            self.lab_text.set_text('Very quiet input. Check the selected mic and its input volume.' if peak < -45 else
                                   'Input near clipping. Lower the microphone volume and record again.' if peak >= -1 else
                                   'Play B and move the pad to hear changes. Select A for the original.')
        elif action=='calibrate':
            self.suggestion,noise,peak,keys = value
            self.advice.set_text(f"Room {noise:.0f} dBFS   ·   Clicks {keys:.0f} dBFS   ·   Speech peak {peak:.0f} dBFS\n"
                                 f"Try {LEVELS[self.suggestion['ActivePreset']]} with {self.suggestion['OutputGainDb']:+g} dB gain. "+
                                 ('Lower the hardware input level to avoid clipping.' if peak>-1 else ''))
            self.lab_text.set_text('Calibration complete. Review the suggestion below.')
        else:
            self.lab_text.set_text('Playback finished.')
        self.display_take()
        self.refresh()

    def display_take(self):
        self.scope.show_take(self.raw,self.processed)
        for widget,name,data in ((self.before,'ORIGINAL',self.raw),(self.after,'PROCESSED',self.processed)):
            peak = audio.level(data) if data else -72
            widget.set_text(f'{name}   {peak:.0f} dBFS' if data else name+'   —')
            (widget.add_css_class if peak>=-1 else widget.remove_css_class)('hot')

    def apply_calibration(self):
        if self.suggestion:
            self.quick.set_selected(0)
            self.apply_values(self.suggestion)
            self.suggestion = None
            self.advice.set_text('Settings applied. Record a take to check the result.')
            self.refresh()

    def cancel_test(self):
        if self.job:
            self.job.stop()

    def clear_take(self):
        self.take_text.set_text('')
        self.take_peak = None
        self.raw = self.processed = b''
        self.progress.set_fraction(0)
        self.lab_text.set_text('Record a new take to compare your settings.')
        self.levels(-72,-72)
        self.scope.show_take(None,None)
        self.refresh()

    def subscribe(self):
        # Listen to source changes instead of running pactl for every heartbeat.
        try:
            self.subscriber = subprocess.Popen(['pactl', 'subscribe'], stdout=subprocess.PIPE,
                                              env=dict(os.environ, LC_ALL='C'), stderr=subprocess.DEVNULL)
            fd = self.subscriber.stdout.fileno()
            os.set_blocking(fd, False)
            self.device_buffer = b''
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
        *lines, self.device_buffer = (self.device_buffer+chunk).split(b'\n')
        if any(b'on source ' in line or b'on server ' in line for line in lines):
            self.scan()
        return True

    def disconnect_events(self):
        if self.subscriber:
            self.subscriber.stdout.close()
            if self.subscriber.poll() is None:
                audio.request_stop(self.subscriber)
            threading.Thread(target=self.subscriber.wait, daemon=True).start()
            self.subscriber = None

    def scan(self):
        if self.closed:
            return
        if self.scanning:
            self.rescan = True
            return
        self.scanning = True
        self.last_poll = time.monotonic()
        check = self.session if self.session and self.session.ready else None
        def worker():
            try:
                rows = json.loads(audio.pulse('-f','json','list','sources'))
                if check:
                    GLib.idle_add(self.verify_output,check,any(r['name']==audio.SOURCE for r in rows))
                devices = audio.inputs(rows)
                server = audio.pulse('info')
                GLib.idle_add(self.discovered,devices,'PipeWire' if 'PipeWire' in server else 'PulseAudio','')
            except Exception as exc:
                GLib.idle_add(self.discovered,{},'Offline',str(exc))
        threading.Thread(target=worker,daemon=True).start()

    def verify_output(self,session,present):
        if self.closed or session is not self.session or session.halt.is_set():
            return
        if present:
            session.missing_output = False
            return
        # Allow the server to finish registering a newly created virtual node.
        if not getattr(session,'missing_output',False):
            session.missing_output = True
            GLib.timeout_add(1500,self.retry_output,session)
            return
        self.stop_reason = 'Virtual microphone disconnected. Restart processing.'
        session.stop()

    def retry_output(self,session):
        if self.session is session:
            self.scan()
        return False

    def discovered(self,devices,server,error):
        self.scanning = False
        if self.closed:
            return
        if self.rescan:
            self.rescan = False
            self.scan()
        self.system.set_text(server)
        if not SETTINGS.exists() and not self.devices and not self.session and server=='PipeWire':
            self.transport.set_selected(1)
        if list(self.devices.items())!=list(devices.items()):
            self.devices = devices
            self.syncing = True
            self.source.set_model(Gtk.StringList.new([str(n)[:46] for n in devices.values()]))
            if not self.selected and devices:
                self.selected = next(iter(devices))
            self.source.set_selected(list(devices).index(self.selected) if self.selected in devices else Gtk.INVALID_LIST_POSITION)
            self.syncing = False
            self.refresh()
        if self.selected not in devices:
            if self.session:
                self.stop_reason = 'Microphone disconnected. Reconnect it or choose another input.'
                self.session.stop()
            if self.job and self.job.action in ('record','calibrate'):
                self.test_error = 'Microphone disconnected. Check the selected input.'
                self.cancel_test()
        if error:
            self.notice.set_text(error)

    def check_apps(self):
        session = self.session
        if session is None or self.app_query is not None:
            return
        self.app_query = session
        def worker():
            try:
                result = studio.clients()
            except Exception:
                result = None
            GLib.idle_add(self.detected,session,result)
        threading.Thread(target=worker,daemon=True).start()

    def detected(self,session,names):
        if self.app_query is not session:
            return
        self.app_query = None
        if self.closed or session is not self.session:
            return
        self.clients.set_text('App detection unavailable' if names is None else ', '.join(names) or 'Waiting for a listener…')
        match = studio.choose(self.rules,names or [])
        if match!=self.override:
            self.override = match
            session.config = self.effective()
            self.refresh()

    def watch(self):
        now = time.monotonic()
        if self.job and not self.job.halt.is_set():
            streaming = self.job.action != 'render'
            looping = self.job.loop and self.job.action in ('original','processed')
            if (not looping and now-self.job_started>50) or (streaming and now-self.job_beat>8):
                self.test_error = 'Audio stalled. Check the sound device and try again.'
                self.cancel_test()
        if self.session and not self.session.halt.is_set():
            if now-self.session.beat > (7 if self.session.ready else 45):
                self.stop_reason = 'Audio stalled. Check the device and restart.'
                self.notice.set_text(self.stop_reason)
                self.session.stop()
            elif self.app_query is None and now-self.last_apps>=2 and (self.rules or self.nav[4].get_active()):
                self.last_apps = now
                self.check_apps()
        if not self.subscription and now>=self.retry:
            self.subscribe()
            self.scan()
        if now-self.last_poll >= (12 if self.subscription else 2):
            self.scan()
        return True

    def closing_window(self,*_):
        if self.background and self.session and not self.recording and not self.closing:
            self.set_visible(False)
            return True
        self.quit_app()
        return True

    def quit_app(self):
        self.closing = True
        if self.session:
            self.session.stop()
            return
        if self.job:
            self.job.stop()
            return
        self.closed = True
        self.raw = self.processed = b''
        for source in (self.subscription,self.timer,self.writing,self.live_timer):
            if source:
                GLib.source_remove(source)
        if self.writing:
            self.save()
        self.disconnect_events()
        self.destroy()


class Studio(Adw.Application):
    def __init__(self):
        super().__init__(application_id='io.github.pipedown.Linux',flags=Gio.ApplicationFlags.HANDLES_COMMAND_LINE)
        self.panel = None

    def do_startup(self):
        Adw.Application.do_startup(self)
        css = Gtk.CssProvider()
        css.load_from_data(STYLE.read_bytes())
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(),css,Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
        for name,method,key in [('mute','toggle_mute','m'),('start','toggle','Return'),
                                ('compact','compact_view','k'),('quit','quit_app','q'),('stunt','stunt','<Shift>d')]:
            action = Gio.SimpleAction.new(name,None)
            action.connect('activate',lambda a,v,m=method:getattr(self.panel,m)() if self.panel else None)
            self.add_action(action)
            self.set_accels_for_action('app.'+name,['<Control>'+key])

    def do_activate(self):
        if not self.panel:
            self.panel = Panel(self)
        self.panel.present()

    def do_command_line(self,cmd):
        args = cmd.get_arguments()[1:]
        if not args:
            self.activate()
        elif not self.panel:
            return 1
        elif args == ['--stunt-double']:
            self.panel.stunt()
        elif args == ['--toggle-mute']:
            self.panel.toggle_mute()
        elif args == ['--stop']:
            if self.panel.session:
                self.panel.session.stop()
        elif args == ['--quit']:
            self.panel.quit_app()
        else:
            return 2
        return 0


if __name__=='__main__':
    os.umask(0o077)
    audio.DATA.mkdir(mode=0o700,parents=True,exist_ok=True)
    GLib.set_prgname('io.github.pipedown.Linux')
    GLib.set_application_name('PipeDown Studio')
    app = Studio()
    # GLibUnix is available on newer desktops. Older typelib versions
    # can expose the namespace without the signal_add function.
    try:
        gi.require_version('GLibUnix', '2.0')
        from gi.repository import GLibUnix
        add_signal = GLibUnix.signal_add
    except (ValueError, ImportError, AttributeError):
        add_signal = GLib.unix_signal_add

    def shutdown(*_):
        if app.panel:
            app.panel.quit_app()
        else:
            app.quit()
        return GLib.SOURCE_REMOVE

    for sig in (signal.SIGTERM,signal.SIGINT):
        add_signal(GLib.PRIORITY_DEFAULT, sig, shutdown)
    sys.exit(app.run(sys.argv))
