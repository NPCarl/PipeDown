"""Local AI Director (R9700 Vulkan llama-server + R9700 ROCm Qwen3-TTS):
- Natural-language Prompt-to-DSP JSON patching
- Character Rewrite & Universal Translator
- AI Vocal Stunt Double
- Living Soundstage keyword cues & Smart Censor trigger watcher
"""
from __future__ import annotations

import json
import queue
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .profiles import PROMPT_TO_DSP_SCHEMA


class LocalAIDirector:
    def __init__(
        self,
        get_profile: Callable[[], dict[str, Any]],
        get_reference_wav: Callable[[], Path],
        on_tts_pcm: Callable[[np.ndarray], None],
        on_foley_cue: Callable[[str, float], None],
        on_censor_trigger: Callable[[], None],
        on_status: Callable[[str], None] | None = None,
    ):
        self._get_profile = get_profile
        self._get_ref_wav = get_reference_wav
        self._on_tts_pcm = on_tts_pcm
        self._on_foley_cue = on_foley_cue
        self._on_censor = on_censor_trigger
        self._on_status = on_status or (lambda _: None)

        self._transcript_window: deque[tuple[float, str]] = deque(maxlen=40)
        self._jobs: queue.SimpleQueue[tuple[str, Any]] = queue.SimpleQueue()
        self._stop = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name='VoiceRig-AIDirector', daemon=True)
        self._worker.start()

    def close(self) -> None:
        self._stop.set()
        self._jobs.put(('quit', None))

    def _emit_status(self, msg: str) -> None:
        try:
            self._on_status(msg)
        except Exception:
            pass

    def _chat_completion(self, messages: list[dict[str, str]], *, json_schema: dict | None = None, max_tokens: int = 120) -> str:
        profile = self._get_profile()
        ai = profile.get('ai_director', {})
        url = str(ai.get('llm_endpoint', 'http://127.0.0.1:8080/v1/chat/completions'))
        payload: dict[str, Any] = {
            'model': str(ai.get('llm_model', 'qwen3-8b')),
            'messages': messages,
            'temperature': 0.25 if json_schema else 0.65,
            'max_tokens': max_tokens,
            'stream': False,
        }
        if json_schema is not None:
            payload['response_format'] = {
                'type': 'json_schema',
                'json_schema': {'name': 'dsp_patch', 'strict': True, 'schema': json_schema},
            }
        data = json.dumps(payload).encode('utf-8')
        req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            body = json.loads(resp.read().decode('utf-8'))
        content = body['choices'][0]['message']['content'].strip()
        # Strip optional Qwen3 thinking tags if enabled on server
        if '</think>' in content:
            content = content.split('</think>', 1)[1].strip()
        return content

    def prompt_to_dsp(self, prompt_text: str) -> dict[str, Any]:
        """Translate a plain-English vocal/FX description into a bounded DSP JSON patch."""
        system = (
            'You are a real-time audio DSP sound designer. Convert the user description into a JSON patch '
            'strictly matching the provided schema. Output JSON only.'
        )
        raw = self._chat_completion(
            [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt_text.strip()}],
            json_schema=PROMPT_TO_DSP_SCHEMA,
            max_tokens=220,
        )
        patch = json.loads(raw)
        if not isinstance(patch, dict):
            raise ValueError('LLM did not return a JSON object')
        return patch

    def handle_partial_transcript(self, text: str) -> None:
        """Called on low-latency partial STT tokens to drive Smart Censor immediately."""
        profile = self._get_profile()
        censor = profile.get('ai_director', {}).get('smart_censor', {})
        if not censor.get('enabled', False):
            return
        lower = text.lower()
        for word in censor.get('blocked_words', []):
            w = str(word).strip().lower()
            if w and w in lower:
                self._on_censor()
                self._emit_status(f'Smart Censor triggered on "{w}"')
                return

    def handle_final_transcript(self, text: str) -> None:
        """Called on finalized STT utterance for Living Soundstage, Rewrite, and Translation."""
        clean = text.strip()
        if not clean:
            return
        now = time.monotonic()
        self._transcript_window.append((now, clean))

        profile = self._get_profile()
        ai = profile.get('ai_director', {})

        # 1. Living Soundstage keyword cues
        ls = ai.get('living_soundstage', {})
        if ls.get('enabled', True):
            lower = clean.lower()
            for cue in ls.get('cues', []):
                if any(str(k).lower() in lower for k in cue.get('keywords', [])):
                    preset = str(cue.get('bed_preset', 'rain'))
                    self._on_foley_cue(preset, float(cue.get('gain_db', -24.0)))
                    self._emit_status(f'Soundstage bed -> {preset}')
                    break

        # 2. Universal Translator or Character Rewrite
        if ai.get('universal_translator', {}).get('enabled', False):
            self._jobs.put(('translate', clean))
        elif ai.get('character_rewrite', {}).get('enabled', False):
            self._jobs.put(('rewrite', clean))

    def fire_stunt_double(self) -> None:
        """Trigger an immediate 1-line in-character improv reply injected into the shared DSP bus."""
        cutoff = time.monotonic() - 25.0
        recent = [line for ts, line in self._transcript_window if ts >= cutoff]
        context = ' '.join(recent[-6:]) if recent else 'The room is quiet; break the ice in character.'
        self._jobs.put(('stunt_double', context))

    def _synthesize_and_inject(self, text: str) -> None:
        profile = self._get_profile()
        ai = profile.get('ai_director', {})
        tts_url = str(ai.get('tts_endpoint', 'http://127.0.0.1:8081/v1/tts/stream'))
        ref_wav = str(self._get_ref_wav())
        payload = json.dumps({
            'text': text,
            'reference_wav': ref_wav,
            'style_instruction': str(ai.get('tts_style_instruction', '')),
            'sample_rate': 48000,
        }).encode('utf-8')
        req = urllib.request.Request(tts_url, data=payload, headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=15.0) as resp:
            while True:
                chunk = resp.read(4096)
                if not chunk:
                    break
                even = len(chunk) & ~1
                if even > 0:
                    pcm = np.frombuffer(chunk[:even], dtype=np.int16).astype(np.float32) / 32768.0
                    self._on_tts_pcm(pcm)

    def _run_loop(self) -> None:
        while not self._stop.is_set():
            kind, data = self._jobs.get()
            if kind == 'quit':
                break
            profile = self._get_profile()
            ai = profile.get('ai_director', {})
            try:
                if kind == 'translate':
                    lang = str(ai.get('universal_translator', {}).get('target_language', 'Japanese'))
                    sys_prompt = f'Translate the user speech naturally into {lang}. Output ONLY the translated spoken text.'
                    out_text = self._chat_completion(
                        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': str(data)}],
                        max_tokens=90,
                    )
                    self._emit_status(f'Translated ({lang}): {out_text[:55]}')
                    self._synthesize_and_inject(out_text)
                elif kind == 'rewrite':
                    sys_prompt = str(ai.get('character_rewrite', {}).get('system_prompt', 'Rewrite in character.'))
                    out_text = self._chat_completion(
                        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': str(data)}],
                        max_tokens=90,
                    )
                    self._emit_status(f'Rewrite: {out_text[:55]}')
                    self._synthesize_and_inject(out_text)
                elif kind == 'stunt_double':
                    sys_prompt = str(ai.get('stunt_double', {}).get('system_prompt', 'Give one witty in-character line.'))
                    self._emit_status('AI Stunt Double thinking…')
                    out_text = self._chat_completion(
                        [{'role': 'system', 'content': sys_prompt}, {'role': 'user', 'content': f'Recent transcript: {data}'}],
                        max_tokens=70,
                    )
                    self._emit_status(f'Stunt Double: {out_text[:55]}')
                    self._synthesize_and_inject(out_text)
            except (urllib.error.URLError, OSError, TimeoutError, KeyError, ValueError) as exc:
                self._emit_status(f'AI Director offline/error: {exc}')
