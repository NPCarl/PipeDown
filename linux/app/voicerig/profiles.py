"""Unified Character Profile manager, 10s drop-to-clone importer, and Prompt-to-DSP JSON schema."""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

DATA_ROOT = Path(os.getenv('XDG_DATA_HOME') or Path.home() / '.local/share') / 'pipedown' / 'voicerig'
PROFILES_DIR = DATA_ROOT / 'profiles'

REVERB_PRESETS = ['dry', 'cockpit', 'rainy_office', 'cathedral', 'cavern', 'tin_can']
VC_BACKENDS = ['dsp_only', 'rvc_v2_fp16', 'seed_vc_tiny_fp16']
TRANSLATE_LANGUAGES = ['Japanese', 'Spanish', 'German', 'French', 'Korean', 'Italian', 'Portuguese', 'Chinese']

PROMPT_TO_DSP_SCHEMA: dict[str, Any] = {
    'type': 'object',
    'properties': {
        'pitch_shift_semitones': {'type': 'number', 'minimum': -12.0, 'maximum': 12.0},
        'formant_shift': {'type': 'number', 'minimum': -0.5, 'maximum': 0.5},
        'xy_morph': {
            'type': 'object',
            'properties': {
                'x': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'y': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
            },
        },
        'radio_comms': {
            'type': 'object',
            'properties': {
                'enabled': {'type': 'boolean'},
                'bandpass_low_hz': {'type': 'number', 'minimum': 150.0, 'maximum': 800.0},
                'bandpass_high_hz': {'type': 'number', 'minimum': 1800.0, 'maximum': 6000.0},
                'static_floor_db': {'type': 'number', 'minimum': -70.0, 'maximum': -24.0},
            },
        },
        'convolution_reverb': {
            'type': 'object',
            'properties': {
                'enabled': {'type': 'boolean'},
                'preset': {'type': 'string', 'enum': REVERB_PRESETS},
                'wet_mix': {'type': 'number', 'minimum': 0.0, 'maximum': 0.75},
            },
        },
        'energy_reactive_fx': {
            'type': 'object',
            'properties': {
                'enabled': {'type': 'boolean'},
                'drive_amount': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0},
                'sub_bass_layer_mix': {'type': 'number', 'minimum': 0.0, 'maximum': 0.5},
            },
        },
    },
    'additionalProperties': False,
}


def make_default_profile(
    profile_id: str,
    display_name: str,
    *,
    pitch: float = 0.0,
    formant: float = 0.0,
    radio_enabled: bool = False,
    reverb_preset: str = 'dry',
    reverb_wet: float = 0.0,
    drive: float = 0.0,
    sub_bass: float = 0.0,
    rewrite_prompt: str = 'Rewrite the spoken line with subtle cinematic flair in under 20 words.',
    tts_style: str = 'Speak naturally and clearly.',
) -> dict[str, Any]:
    return {
        'schema_version': '1.0.0',
        'id': profile_id,
        'display_name': display_name,
        'voice_engine': {
            'live_backend': 'dsp_only',
            'zero_shot_backend': 'seed_vc_tiny_fp16',
            'device': 'cuda:0',
            'reference_wav': 'reference_10s.wav',
            'rvc_checkpoint': 'model.pth',
            'rvc_index': 'model.index',
            'rvc_index_rate': 0.45,
            'pitch_shift_semitones': pitch,
            'formant_shift': formant,
            'diffusion_steps': 10,
        },
        'actor_morph': {
            'enabled': True,
            'xy_pad': {
                'enabled': True,
                'x_axis_target_profile': profile_id,
                'y_axis_target_profile': 'cyber_comms' if profile_id != 'cyber_comms' else 'noir_detective',
                'default_x': 0.85,
                'default_y': 0.15,
                'smoothing_ms': 120,
            },
            'register_triggers': [
                {
                    'name': 'whisper_inner_monologue',
                    'condition': {'rms_db_below': -34.0, 'voiced_prob_below': 0.40, 'hold_ms': 160},
                    'override': {
                        'dsp_patch': {'convolution_reverb.enabled': True, 'convolution_reverb.wet_mix': 0.42},
                        'crossfade_ms': 180,
                    },
                },
                {
                    'name': 'growl_intensity',
                    'condition': {'f0_hz_below': 110.0, 'rms_db_above': -18.0, 'hold_ms': 110},
                    'override': {
                        'dsp_patch': {'energy_reactive_fx.enabled': True, 'energy_reactive_fx.drive_amount': 0.55},
                        'crossfade_ms': 140,
                    },
                },
            ],
        },
        'emotion_preservation': {
            'enabled': True,
            'f0_confidence_threshold': 0.42,
            'unvoiced_bypass_mix': 0.80,
            'unvoiced_formant_match': True,
            'laugh_burst_detector': {
                'enabled': True,
                'zero_crossing_variance_threshold': 0.28,
                'blend_dry_ratio': 0.65,
                'attack_ms': 15,
                'release_ms': 140,
            },
        },
        'dsp_rack': {
            'eq': {
                'highpass_hz': 90.0,
                'lowpass_hz': 14000.0,
                'mid_presence_db': 2.0,
                'mid_presence_hz': 2500.0,
            },
            'radio_comms': {
                'enabled': radio_enabled,
                'bandpass_low_hz': 320.0,
                'bandpass_high_hz': 3400.0,
                'bitcrush_bits': 12,
                'static_floor_db': -54.0,
                'ptt_squelch_enabled': True,
                'squelch_in_wav': 'foley/radio_squelch_in.wav',
                'squelch_out_wav': 'foley/radio_squelch_out.wav',
            },
            'convolution_reverb': {
                'enabled': reverb_preset != 'dry' and reverb_wet > 0.0,
                'preset': reverb_preset,
                'ir_wav': '',
                'wet_mix': reverb_wet,
                'pre_delay_ms': 12.0,
            },
            'energy_reactive_fx': {
                'enabled': drive > 0.0 or sub_bass > 0.0,
                'threshold_db': -18.0,
                'drive_amount': drive,
                'sub_bass_layer_mix': sub_bass,
                'sub_bass_octave_down': True,
            },
            'dynamics': {
                'compressor_threshold_db': -16.0,
                'compressor_ratio': 3.5,
                'limiter_ceiling_db': -1.0,
            },
        },
        'ai_director': {
            'llm_endpoint': 'http://127.0.0.1:8080/v1/chat/completions',
            'llm_model': 'qwen3-8b',
            'tts_endpoint': 'http://127.0.0.1:8081/v1/tts/stream',
            'tts_backend': 'qwen3_tts_1.7b',
            'tts_device': 'rocm:0',
            'tts_style_instruction': tts_style,
            'character_rewrite': {
                'enabled': False,
                'system_prompt': rewrite_prompt,
            },
            'universal_translator': {
                'enabled': False,
                'target_language': 'Japanese',
                'preserve_slang': True,
            },
            'stunt_double': {
                'hotkey': '<Control><Shift>d',
                'system_prompt': (
                    'Respond to the recent room transcript with one witty, in-character '
                    'one-liner under 15 words. Output only the spoken line.'
                ),
            },
            'living_soundstage': {
                'enabled': True,
                'duck_when_silent_db': -14.0,
                'cues': [
                    {'keywords': ['rain', 'storm', 'alley', 'outside'], 'bed_preset': 'rain', 'gain_db': -24.0, 'fade_ms': 1200},
                    {'keywords': ['space', 'cockpit', 'reactor', 'ship'], 'bed_preset': 'spaceship_hum', 'gain_db': -26.0, 'fade_ms': 1200},
                    {'keywords': ['cave', 'dungeon', 'dark', 'cavern'], 'bed_preset': 'cavern_wind', 'gain_db': -25.0, 'fade_ms': 1400},
                ],
            },
            'smart_censor': {
                'enabled': False,
                'lookahead_ms': 280,
                'mode': 'radio_glitch',
                'blocked_words': ['damn', 'hell'],
                'euphemism_fallback': 'fiddlesticks',
            },
        },
    }


STARTER_PROFILES = [
    make_default_profile(
        'noir_detective',
        '1940s Noir Detective',
        pitch=-2.0,
        formant=-0.12,
        radio_enabled=False,
        reverb_preset='rainy_office',
        reverb_wet=0.18,
        drive=0.22,
        sub_bass=0.10,
        rewrite_prompt='Rewrite the user line into punchy 1940s noir detective slang under 20 words. Keep the exact meaning.',
        tts_style='Speak with a world-weary, gravelly 1940s noir detective cadence.',
    ),
    make_default_profile(
        'cyber_comms',
        'Orbital Helmet Comms',
        pitch=-0.5,
        formant=0.0,
        radio_enabled=True,
        reverb_preset='cockpit',
        reverb_wet=0.14,
        drive=0.30,
        sub_bass=0.0,
        rewrite_prompt='Rewrite the user line as crisp tactical orbital flight-deck radio chatter under 18 words.',
        tts_style='Speak with calm, clipped tactical astronaut radio discipline.',
    ),
    make_default_profile(
        'clean_studio',
        'Clean Studio (Dry Clone)',
        pitch=0.0,
        formant=0.0,
        radio_enabled=False,
        reverb_preset='dry',
        reverb_wet=0.0,
        drive=0.0,
        sub_bass=0.0,
        rewrite_prompt='Polish the user line slightly while keeping it natural and under 20 words.',
        tts_style='Speak clearly with warm broadcast energy.',
    ),
]


def set_dotted(obj: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split('.')
    cur = obj
    for part in parts[:-1]:
        if part not in cur or not isinstance(cur[part], dict):
            cur[part] = {}
        cur = cur[part]
    cur[parts[-1]] = value


def apply_dsp_patch(profile: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    """Safely apply a constrained Prompt-to-DSP JSON patch onto a Character Profile."""
    out = copy.deepcopy(profile)
    ve = out.setdefault('voice_engine', {})
    dsp = out.setdefault('dsp_rack', {})
    xy = out.setdefault('actor_morph', {}).setdefault('xy_pad', {})

    if 'pitch_shift_semitones' in patch:
        ve['pitch_shift_semitones'] = max(-12.0, min(12.0, float(patch['pitch_shift_semitones'])))
    if 'formant_shift' in patch:
        ve['formant_shift'] = max(-0.5, min(0.5, float(patch['formant_shift'])))
    if isinstance(patch.get('xy_morph'), dict):
        if 'x' in patch['xy_morph']:
            xy['default_x'] = max(0.0, min(1.0, float(patch['xy_morph']['x'])))
        if 'y' in patch['xy_morph']:
            xy['default_y'] = max(0.0, min(1.0, float(patch['xy_morph']['y'])))
    if isinstance(patch.get('radio_comms'), dict):
        rc = dsp.setdefault('radio_comms', {})
        for k, lo, hi in (('bandpass_low_hz', 150.0, 800.0), ('bandpass_high_hz', 1800.0, 6000.0), ('static_floor_db', -70.0, -24.0)):
            if k in patch['radio_comms']:
                rc[k] = max(lo, min(hi, float(patch['radio_comms'][k])))
        if 'enabled' in patch['radio_comms']:
            rc['enabled'] = bool(patch['radio_comms']['enabled'])
    if isinstance(patch.get('convolution_reverb'), dict):
        rv = dsp.setdefault('convolution_reverb', {})
        if 'enabled' in patch['convolution_reverb']:
            rv['enabled'] = bool(patch['convolution_reverb']['enabled'])
        if patch['convolution_reverb'].get('preset') in REVERB_PRESETS:
            rv['preset'] = patch['convolution_reverb']['preset']
        if 'wet_mix' in patch['convolution_reverb']:
            rv['wet_mix'] = max(0.0, min(0.75, float(patch['convolution_reverb']['wet_mix'])))
    if isinstance(patch.get('energy_reactive_fx'), dict):
        efx = dsp.setdefault('energy_reactive_fx', {})
        if 'enabled' in patch['energy_reactive_fx']:
            efx['enabled'] = bool(patch['energy_reactive_fx']['enabled'])
        if 'drive_amount' in patch['energy_reactive_fx']:
            efx['drive_amount'] = max(0.0, min(1.0, float(patch['energy_reactive_fx']['drive_amount'])))
        if 'sub_bass_layer_mix' in patch['energy_reactive_fx']:
            efx['sub_bass_layer_mix'] = max(0.0, min(0.5, float(patch['energy_reactive_fx']['sub_bass_layer_mix'])))
    return out


class ProfileManager:
    def __init__(self, root: Path | None = None):
        self.root = Path(root or PROFILES_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self._ensure_starters()

    def _ensure_starters(self) -> None:
        if any(self.root.glob('*/profile.json')):
            return
        for starter in STARTER_PROFILES:
            self.save(starter)

    def list_profiles(self) -> list[dict[str, Any]]:
        found = []
        for path in sorted(self.root.glob('*/profile.json')):
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                if isinstance(data, dict) and data.get('id'):
                    found.append(data)
            except (OSError, ValueError):
                continue
        return found

    def profile_dir(self, profile_id: str) -> Path:
        safe = re.sub(r'[^a-zA-Z0-9_\-]+', '_', profile_id).strip('_') or 'custom_voice'
        return self.root / safe

    def load(self, profile_id: str) -> dict[str, Any]:
        path = self.profile_dir(profile_id) / 'profile.json'
        if path.is_file():
            return json.loads(path.read_text(encoding='utf-8'))
        profiles = self.list_profiles()
        return profiles[0] if profiles else copy.deepcopy(STARTER_PROFILES[0])

    def save(self, profile: dict[str, Any]) -> Path:
        folder = self.profile_dir(profile['id'])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'profile.json'
        tmp = folder / 'profile.json.tmp'
        tmp.write_text(json.dumps(profile, indent=2) + '\n', encoding='utf-8')
        tmp.replace(path)
        return path

    def reference_wav_path(self, profile: dict[str, Any]) -> Path:
        rel = profile.get('voice_engine', {}).get('reference_wav') or 'reference_10s.wav'
        return self.profile_dir(profile['id']) / rel

    def import_zero_shot_wav(self, wav_source: str | Path, display_name: str | None = None) -> dict[str, Any]:
        """Prepare reference audio only. Never activate an unverified backend."""
        import tempfile
        src = Path(wav_source).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(src)
        label = (display_name or src.stem).strip() or 'Voice'
        slug = re.sub(r'[^a-zA-Z0-9]+', '_', label.lower()).strip('_')[:64] or 'voice'
        folder = Path(tempfile.mkdtemp(prefix=slug+'_', dir=self.root))
        dst = folder / 'reference_10s.wav'
        try:
            proc = subprocess.run([
                'ffmpeg','-nostdin','-loglevel','error','-protocol_whitelist','file',
                '-i',str(src),'-map','0:a:0','-t','10','-ar','48000','-ac','1',
                '-c:a','pcm_s16le',str(dst)
            ],capture_output=True,timeout=25)
            if proc.returncode:
                raise ValueError('Cannot decode the selected audio file.')
            with wave.open(str(dst),'rb') as f:
                if (f.getnchannels(), f.getsampwidth(), f.getframerate()) != (1,2,48000):
                    raise ValueError('Unexpected reference audio format.')
                if not 5*48000 <= f.getnframes() <= 10*48000:
                    raise ValueError('Select at least five seconds of speech.')
                import numpy as np
                if np.max(np.abs(np.frombuffer(f.readframes(f.getnframes()),'<i2').astype(float))) < 32:
                    raise ValueError('The reference is silent.')
            profile = make_default_profile(folder.name,label)
            self.save(profile)
            return profile
        except Exception:
            shutil.rmtree(folder,ignore_errors=True)
            raise
