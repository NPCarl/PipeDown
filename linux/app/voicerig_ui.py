"""Native GTK4 / libadwaita VoiceRig page and interactive Cairo XY Morph Pad for PipeDown Studio."""
from __future__ import annotations

import threading
from typing import Any, Callable

import gi
gi.require_version('Gtk', '4.0')
gi.require_version('Adw', '1')
from gi.repository import Adw, Gdk, Gio, GLib, Gtk, Pango

from voicerig.pipeline import VoiceRigPipeline
from voicerig.profiles import REVERB_PRESETS, TRANSLATE_LANGUAGES, VC_BACKENDS

BACKEND_LABELS = [
    'DSP Rack Only (Zero GPU)',
    'RVC v2 FP16 (GTX 1660 SUPER)',
    'Seed-VC 10s Clone (GTX 1660 SUPER)',
]


def _style(w, names: str):
    for name in names.split():
        w.add_css_class(name)
    return w


def _box(*items, vertical=False, gap=10, css=''):
    b = Gtk.Box(orientation=Gtk.Orientation.VERTICAL if vertical else Gtk.Orientation.HORIZONTAL, spacing=gap)
    for w in items:
        b.append(w)
    return _style(b, css)


def _col(*items, **kw):
    return _box(*items, vertical=True, **kw)


def _lbl(text='', css='', grow=True):
    return _style(Gtk.Label(label=text, xalign=0, wrap=grow, wrap_mode=Pango.WrapMode.WORD_CHAR, hexpand=grow), css)


def _card(*items):
    return _col(*items, gap=10, css='card pod')


def _line(name: str, widget):
    return _box(_lbl(name), widget, css='line')


def _slider(lo: float, hi: float, step: float, val: float, fn: Callable[[float], None]):
    s = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, lo, hi, step)
    s.set_value(val)
    s.set_hexpand(True)
    s.set_draw_value(True)
    s.set_value_pos(Gtk.PositionType.RIGHT)
    s.connect('value-changed', lambda w: fn(w.get_value()))
    return s


class XYMorphPad(Gtk.DrawingArea):
    """Interactive 2D Cairo pad for real-time speaker embedding & character blending."""

    def __init__(self, on_change: Callable[[float, float], None], x: float = 0.85, y: float = 0.15):
        super().__init__(height_request=168, hexpand=True)
        self.x_val = x
        self.y_val = y
        self._on_change = on_change
        self.x_label = 'Primary Voice'
        self.y_label = 'Morph Target'
        self.set_draw_func(self._draw)

        drag = Gtk.GestureDrag()
        drag.connect('drag-begin', self._on_drag_begin)
        drag.connect('drag-update', self._on_drag_update)
        self.add_controller(drag)

        click = Gtk.GestureClick()
        click.connect('pressed', self._on_click)
        self.add_controller(click)
        self._drag_origin = (0.0, 0.0)

    def set_coords(self, x: float, y: float) -> None:
        self.x_val = max(0.0, min(1.0, float(x)))
        self.y_val = max(0.0, min(1.0, float(y)))
        self.queue_draw()

    def _update_from_px(self, px: float, py: float) -> None:
        w = max(1, self.get_width())
        h = max(1, self.get_height())
        self.x_val = max(0.0, min(1.0, px / w))
        self.y_val = max(0.0, min(1.0, 1.0 - (py / h)))
        self._on_change(self.x_val, self.y_val)
        self.queue_draw()

    def _on_click(self, _gesture, _n, x, y) -> None:
        self._update_from_px(x, y)

    def _on_drag_begin(self, _gesture, x, y) -> None:
        self._drag_origin = (x, y)
        self._update_from_px(x, y)

    def _on_drag_update(self, _gesture, dx, dy) -> None:
        self._update_from_px(self._drag_origin[0] + dx, self._drag_origin[1] + dy)

    def _draw(self, _area, cr, width: int, height: int) -> None:
        # Dark studio canvas matching PipeDown Scope
        cr.set_source_rgb(0.065, 0.11, 0.175)
        cr.rectangle(0, 0, width, height)
        cr.fill()

        # Grid lines
        cr.set_line_width(1.0)
        cr.set_source_rgba(0.76, 0.88, 1.0, 0.12)
        for i in range(1, 4):
            gx = width * i / 4.0
            gy = height * i / 4.0
            cr.move_to(gx, 0)
            cr.line_to(gx, height)
            cr.move_to(0, gy)
            cr.line_to(width, gy)
        cr.stroke()

        # Crosshair & glowing reticle
        px = self.x_val * width
        py = (1.0 - self.y_val) * height
        cr.set_source_rgba(0.40, 0.96, 0.79, 0.35)
        cr.move_to(px, 0)
        cr.line_to(px, height)
        cr.move_to(0, py)
        cr.line_to(width, py)
        cr.stroke()

        cr.set_source_rgba(0.40, 0.96, 0.79, 0.25)
        cr.arc(px, py, 16, 0, 6.2832)
        cr.fill()

        cr.set_source_rgb(0.40, 0.96, 0.79)
        cr.arc(px, py, 6.5, 0, 6.2832)
        cr.fill()

        # Corner axis labels
        cr.set_source_rgba(0.85, 0.92, 1.0, 0.78)
        cr.select_font_face('Sans', 0, 1)
        cr.set_font_size(11.0)
        cr.move_to(10, 18)
        cr.show_text(f'Y: {self.y_label} ({int(self.y_val * 100)}%)')
        cr.move_to(10, height - 10)
        cr.show_text(f'X: {self.x_label} ({int(self.x_val * 100)}%)')


class VoiceRigPage:
    """Builds and synchronizes the native VoiceRig tab inside PipeDown Studio."""

    def __init__(self, window: Adw.ApplicationWindow, container: Gtk.Box, pipeline: VoiceRigPipeline, on_toast: Callable[[str], None]):
        self.window = window
        self.pipeline = pipeline
        self.on_toast = on_toast
        self._syncing = False
        self._profile_ids: list[str] = []

        # Status pills
        self.pill_vc = _lbl('1660 SUPER VC: Offline', 'status', False)
        self.pill_llm = _lbl('R9700 LLM: Offline', 'status', False)
        self.pill_tts = _lbl('R9700 TTS: Offline', 'status', False)
        self.pill_stt = _lbl('CPU STT: Offline', 'status', False)
        self.ai_status = _lbl('Ready — select a Character Profile or describe a voice.', 'caption dim-label')
        self.trigger_badge = _lbl('Register: Normal', 'status', False)

        # Card 1: Character Profile & 10s Drop-to-Clone
        self.master_sw = Gtk.Switch(active=self.pipeline.enabled, valign=Gtk.Align.CENTER)
        self.master_sw.connect('notify::active', self._on_master_toggle)

        self.profile_dd = Gtk.DropDown()
        self.profile_dd.connect('notify::selected', self._on_profile_selected)

        import_btn = Gtk.Button(label='+ Import 10s WAV', valign=Gtk.Align.CENTER)
        import_btn.add_css_class('suggested-action')
        import_btn.connect('clicked', lambda _: self._import_wav_dialog())

        self.backend_dd = Gtk.DropDown.new_from_strings(BACKEND_LABELS)
        self.backend_dd.connect('notify::selected', self._on_backend_selected)

        card1 = _card(
            _box(_lbl('Character & 10-Second Drop-to-Clone', 'heading'), self.master_sw),
            _box(self.profile_dd, import_btn, gap=8),
            _line('Live Voice Engine (GTX 1660 SUPER)', self.backend_dd),
            _box(self.pill_vc, self.pill_llm, self.pill_tts, self.pill_stt, gap=6),
        )

        # Card 2: Actor-Driven Morphing & Emotion Preservation
        self.xy_pad = XYMorphPad(self._on_xy_changed)
        self.actor_sw = Gtk.Switch(active=True, valign=Gtk.Align.CENTER)
        self.actor_sw.connect('notify::active', lambda w, _: self._set('actor_morph.enabled', w.get_active()))
        self.emo_sw = Gtk.Switch(active=True, valign=Gtk.Align.CENTER)
        self.emo_sw.connect('notify::active', lambda w, _: self._set('emotion_preservation.enabled', w.get_active()))

        card2 = _card(
            _box(_lbl('Actor-Driven Morphing & Emotion Gate', 'heading'), self.trigger_badge),
            _style(self.xy_pad, 'xy-pad'),
            _line('Vocal-Register Auto Triggers (Whisper / Growl)', self.actor_sw),
            _line('Preserve Laughs, Sighs & Whispers', self.emo_sw),
        )

        # Card 3: AI Prompt-to-DSP & Cinematic Rack
        self.prompt_entry = Gtk.Entry(placeholder_text='e.g. Tired 1970s astronaut on a dying radio inside a tin can…', hexpand=True)
        self.prompt_entry.connect('activate', lambda _: self._apply_ai_prompt())
        self.prompt_btn = Gtk.Button(label='Apply (R9700)', valign=Gtk.Align.CENTER)
        self.prompt_btn.add_css_class('suggested-action')
        self.prompt_btn.connect('clicked', lambda _: self._apply_ai_prompt())

        self.pitch_sl = _slider(-12.0, 12.0, 0.5, 0.0, lambda v: self._set('voice_engine.pitch_shift_semitones', round(v, 2)))
        self.radio_sw = Gtk.Switch(active=False, valign=Gtk.Align.CENTER)
        self.radio_sw.connect('notify::active', lambda w, _: self._set('dsp_rack.radio_comms.enabled', w.get_active()))
        self.squelch_sw = Gtk.Switch(active=True, valign=Gtk.Align.CENTER)
        self.squelch_sw.connect('notify::active', lambda w, _: self._set('dsp_rack.radio_comms.ptt_squelch_enabled', w.get_active()))
        self.reverb_dd = Gtk.DropDown.new_from_strings([p.replace('_', ' ').title() for p in REVERB_PRESETS])
        self.reverb_dd.connect('notify::selected', self._on_reverb_preset)
        self.reverb_sl = _slider(0.0, 0.75, 0.02, 0.16, lambda v: self._set('dsp_rack.convolution_reverb.wet_mix', round(v, 3)))
        self.drive_sl = _slider(0.0, 1.0, 0.05, 0.2, self._on_drive_changed)
        self.sub_sl = _slider(0.0, 0.5, 0.02, 0.0, self._on_sub_changed)

        card3 = _card(
            _lbl('AI Prompt-to-DSP & Cinematic Rack', 'heading'),
            _box(self.prompt_entry, self.prompt_btn, gap=8),
            _line('Pitch Shift (semitones)', self.pitch_sl),
            _line('Comms / Radio Filter', self.radio_sw),
            _line('PTT Squelch Clicks', self.squelch_sw),
            _line('Space / Convolution Reverb', self.reverb_dd),
            _line('Reverb Wet Mix', self.reverb_sl),
            _line('Energy-Reactive Overdrive', self.drive_sl),
            _line('Octave Sub-Bass Layer', self.sub_sl),
        )

        # Card 4: Local AI Co-Pilot (R9700)
        self.rewrite_sw = Gtk.Switch(active=False, valign=Gtk.Align.CENTER)
        self.rewrite_sw.connect('notify::active', self._on_rewrite_toggle)
        self.trans_sw = Gtk.Switch(active=False, valign=Gtk.Align.CENTER)
        self.trans_sw.connect('notify::active', self._on_translate_toggle)
        self.lang_dd = Gtk.DropDown.new_from_strings(TRANSLATE_LANGUAGES)
        self.lang_dd.connect('notify::selected', self._on_lang_selected)
        self.foley_sw = Gtk.Switch(active=True, valign=Gtk.Align.CENTER)
        self.foley_sw.connect('notify::active', lambda w, _: self._set('ai_director.living_soundstage.enabled', w.get_active()))
        self.censor_sw = Gtk.Switch(active=False, valign=Gtk.Align.CENTER)
        self.censor_sw.connect('notify::active', lambda w, _: self._set('ai_director.smart_censor.enabled', w.get_active()))

        stunt_btn = Gtk.Button(label='Fire AI Vocal Stunt Double  (Ctrl+Shift+D)', hexpand=True)
        stunt_btn.add_css_class('suggested-action')
        stunt_btn.add_css_class('transport')
        stunt_btn.connect('clicked', lambda _: self.fire_stunt_double())

        card4 = _card(
            _lbl('Local AI Co-Pilot (Radeon AI PRO R9700)', 'heading'),
            _line('Character Rewrite Mode (Dialect / Slang)', self.rewrite_sw),
            _line('Universal Translator Mode (Cloned Voice)', self.trans_sw),
            _line('Target Translation Language', self.lang_dd),
            _line('Living Soundstage (Contextual Foley Beds)', self.foley_sw),
            _line('Smart Censor (280 ms Radio-Glitch Lookahead)', self.censor_sw),
            stunt_btn,
            self.ai_status,
        )

        for c in (card1, card2, card3, card4):
            container.append(c)

        self.reload_profiles()
        GLib.timeout_add(2500, self._poll_health)

    def set_status_text(self, text: str) -> None:
        GLib.idle_add(self.ai_status.set_text, text)

    def fire_stunt_double(self) -> None:
        if not self.pipeline.enabled:
            self.master_sw.set_active(True)
        self.pipeline.director.fire_stunt_double()
        self.on_toast('AI Vocal Stunt Double triggered')

    def reload_profiles(self, select_id: str | None = None) -> None:
        items = self.pipeline.profiles.list_profiles()
        self._profile_ids = [p['id'] for p in items]
        names = [p.get('display_name', p['id']) for p in items]
        self._syncing = True
        self.profile_dd.set_model(Gtk.StringList.new(names))
        target = select_id or self.pipeline.active_profile.get('id')
        idx = self._profile_ids.index(target) if target in self._profile_ids else 0
        self.profile_dd.set_selected(idx)
        self._syncing = False
        if self._profile_ids:
            prof = self.pipeline.select_profile(self._profile_ids[idx])
            self._sync_widgets(prof)

    def _sync_widgets(self, prof: dict[str, Any]) -> None:
        self._syncing = True
        ve = prof.get('voice_engine', {})
        dsp = prof.get('dsp_rack', {})
        am = prof.get('actor_morph', {})
        ai = prof.get('ai_director', {})

        backend = ve.get('live_backend', 'dsp_only')
        self.backend_dd.set_selected(VC_BACKENDS.index(backend) if backend in VC_BACKENDS else 0)
        self.pitch_sl.set_value(float(ve.get('pitch_shift_semitones', 0.0)))

        xy = am.get('xy_pad', {})
        self.xy_pad.x_label = prof.get('display_name', prof['id'])
        self.xy_pad.y_label = str(xy.get('y_axis_target_profile', 'Secondary')).replace('_', ' ').title()
        self.xy_pad.set_coords(float(xy.get('default_x', 0.85)), float(xy.get('default_y', 0.15)))
        self.actor_sw.set_active(bool(am.get('enabled', True)))
        self.emo_sw.set_active(bool(prof.get('emotion_preservation', {}).get('enabled', True)))

        rc = dsp.get('radio_comms', {})
        self.radio_sw.set_active(bool(rc.get('enabled', False)))
        self.squelch_sw.set_active(bool(rc.get('ptt_squelch_enabled', True)))

        rv = dsp.get('convolution_reverb', {})
        preset = rv.get('preset', 'dry')
        self.reverb_dd.set_selected(REVERB_PRESETS.index(preset) if preset in REVERB_PRESETS else 0)
        self.reverb_sl.set_value(float(rv.get('wet_mix', 0.0)))

        efx = dsp.get('energy_reactive_fx', {})
        self.drive_sl.set_value(float(efx.get('drive_amount', 0.0)))
        self.sub_sl.set_value(float(efx.get('sub_bass_layer_mix', 0.0)))

        self.rewrite_sw.set_active(bool(ai.get('character_rewrite', {}).get('enabled', False)))
        self.trans_sw.set_active(bool(ai.get('universal_translator', {}).get('enabled', False)))
        lang = ai.get('universal_translator', {}).get('target_language', 'Japanese')
        self.lang_dd.set_selected(TRANSLATE_LANGUAGES.index(lang) if lang in TRANSLATE_LANGUAGES else 0)
        self.foley_sw.set_active(bool(ai.get('living_soundstage', {}).get('enabled', True)))
        self.censor_sw.set_active(bool(ai.get('smart_censor', {}).get('enabled', False)))
        self._syncing = False

    def _set(self, key: str, value: Any) -> None:
        if not self._syncing:
            self.pipeline.update_field(key, value)

    def _on_master_toggle(self, sw, _pspec) -> None:
        self.pipeline.enabled = sw.get_active()
        self.on_toast('VoiceRig enabled' if self.pipeline.enabled else 'VoiceRig bypassed (Clean PipeDown)')

    def _on_profile_selected(self, dd, _pspec) -> None:
        if self._syncing:
            return
        idx = dd.get_selected()
        if 0 <= idx < len(self._profile_ids):
            prof = self.pipeline.select_profile(self._profile_ids[idx])
            self._sync_widgets(prof)

    def _on_backend_selected(self, dd, _pspec) -> None:
        if self._syncing:
            return
        idx = dd.get_selected()
        if 0 <= idx < len(VC_BACKENDS):
            self.pipeline.update_field('voice_engine.live_backend', VC_BACKENDS[idx])

    def _on_xy_changed(self, x: float, y: float) -> None:
        if not self._syncing:
            self.pipeline.set_xy(x, y)

    def _on_reverb_preset(self, dd, _pspec) -> None:
        if self._syncing:
            return
        idx = dd.get_selected()
        if 0 <= idx < len(REVERB_PRESETS):
            preset = REVERB_PRESETS[idx]
            self.pipeline.update_field('dsp_rack.convolution_reverb.preset', preset, save=False)
            self.pipeline.update_field('dsp_rack.convolution_reverb.enabled', preset != 'dry')

    def _on_drive_changed(self, val: float) -> None:
        if self._syncing:
            return
        self.pipeline.update_field('dsp_rack.energy_reactive_fx.drive_amount', round(val, 3), save=False)
        self.pipeline.update_field('dsp_rack.energy_reactive_fx.enabled', val > 0.01 or self.sub_sl.get_value() > 0.01)

    def _on_sub_changed(self, val: float) -> None:
        if self._syncing:
            return
        self.pipeline.update_field('dsp_rack.energy_reactive_fx.sub_bass_layer_mix', round(val, 3), save=False)
        self.pipeline.update_field('dsp_rack.energy_reactive_fx.enabled', val > 0.01 or self.drive_sl.get_value() > 0.01)

    def _on_rewrite_toggle(self, sw, _pspec) -> None:
        if self._syncing:
            return
        on = sw.get_active()
        self.pipeline.update_field('ai_director.character_rewrite.enabled', on)
        if on and self.trans_sw.get_active():
            self.trans_sw.set_active(False)

    def _on_translate_toggle(self, sw, _pspec) -> None:
        if self._syncing:
            return
        on = sw.get_active()
        self.pipeline.update_field('ai_director.universal_translator.enabled', on)
        if on and self.rewrite_sw.get_active():
            self.rewrite_sw.set_active(False)

    def _on_lang_selected(self, dd, _pspec) -> None:
        if self._syncing:
            return
        idx = dd.get_selected()
        if 0 <= idx < len(TRANSLATE_LANGUAGES):
            self.pipeline.update_field('ai_director.universal_translator.target_language', TRANSLATE_LANGUAGES[idx])

    def _apply_ai_prompt(self) -> None:
        text = self.prompt_entry.get_text().strip()
        if not text:
            return
        self.prompt_btn.set_sensitive(False)
        self.ai_status.set_text('R9700 AI Director designing DSP patch…')

        def worker():
            try:
                updated = self.pipeline.apply_ai_dsp_prompt(text)
                GLib.idle_add(self._on_prompt_done, updated, '')
            except Exception as exc:
                GLib.idle_add(self._on_prompt_done, None, str(exc))

        threading.Thread(target=worker, daemon=True).start()

    def _on_prompt_done(self, updated: dict | None, error: str) -> None:
        self.prompt_btn.set_sensitive(True)
        if error or updated is None:
            self.ai_status.set_text(f'Prompt-to-DSP failed (is llama-server running on R9700?): {error}')
            return
        self._sync_widgets(updated)
        self.ai_status.set_text('AI DSP patch applied live!')
        self.on_toast('Prompt-to-DSP patch applied')

    def _import_wav_dialog(self) -> None:
        dlg = Gtk.FileDialog(title='Select 5–30s Reference Voice Clip (WAV / MP3 / FLAC)')
        filt = Gtk.FileFilter()
        filt.set_name('Audio clips')
        for pat in ('*.wav', '*.mp3', '*.flac', '*.ogg', '*.m4a'):
            filt.add_pattern(pat)
        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(filt)
        dlg.set_filters(store)

        def on_chosen(d, res):
            try:
                gfile = d.open_finish(res)
                if not gfile or not gfile.get_path():
                    return
                prof = self.pipeline.profiles.import_zero_shot_wav(gfile.get_path())
                self.reload_profiles(select_id=prof['id'])
                self.on_toast(f"Imported 10s voice clone: {prof['display_name']}")
            except Exception as exc:
                self.ai_status.set_text(f'Import failed: {exc}')

        dlg.open(self.window, None, on_chosen)

    def _poll_health(self) -> bool:
        def worker():
            status = self.pipeline.worker_health()
            GLib.idle_add(self._update_health_ui, status)

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _update_health_ui(self, status: dict[str, bool]) -> None:
        pairs = [
            (self.pill_vc, '1660 SUPER VC', status.get('vc_1660ti', False)),
            (self.pill_llm, 'R9700 LLM', status.get('llm_r9700', False)),
            (self.pill_tts, 'R9700 TTS', status.get('tts_r9700', False)),
            (self.pill_stt, 'CPU STT', status.get('stt_cpu', False)),
        ]
        for widget, name, ok in pairs:
            widget.set_text(f'{name}: Online' if ok else f'{name}: Offline')
            (widget.add_css_class if ok else widget.remove_css_class)('live')

        an = self.pipeline.last_analysis
        if an and an.active_trigger:
            self.trigger_badge.set_text(f'Trigger: {an.active_trigger}')
            self.trigger_badge.add_css_class('live')
        else:
            self.trigger_badge.set_text('Register: Normal')
            self.trigger_badge.remove_css_class('live')
