"""PipeDown VoiceRig — Linux dual-GPU vocal workstation sidecar package."""
from .profiles import ProfileManager, PROMPT_TO_DSP_SCHEMA
from .pipeline import VoiceRigPipeline

__all__ = ['ProfileManager', 'PROMPT_TO_DSP_SCHEMA', 'VoiceRigPipeline']
