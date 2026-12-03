"""Shared paths and helpers for the voice-clone skill."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
# Project root = folder that holds .claude/
PROJECT_ROOT = SKILL_DIR.parent.parent.parent
VOICES_DIR = PROJECT_ROOT / "voices"
OUTPUT_DIR = PROJECT_ROOT / "output"

BASE_MODELS = {
    "0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    "1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",
}
DECODER_48K = "takuma104/Qwen3-TTS-Tokenizer-12Hz-48kHz"

LANGUAGES = {
    "ko": "Korean", "en": "English", "ja": "Japanese", "zh": "Chinese",
    "de": "German", "fr": "French", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "ru": "Russian",
}


def ffmpeg_to_wav(src: Path, dst: Path, sr: int = 24000, start: float = 0.0,
                  duration: float | None = None, denoise: bool = False) -> None:
    """Convert any audio/video file to mono 16-bit WAV at `sr`, loudness-normalised."""
    filters = []
    if denoise:
        filters += ["highpass=f=80", "afftdn=nf=-25"]
    filters += ["loudnorm=I=-18:TP=-1.5:LRA=11"]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start), "-i", str(src)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-vn", "-ac", "1", "-ar", str(sr), "-af", ",".join(filters),
            "-sample_fmt", "s16", str(dst)]
    subprocess.run(cmd, check=True)


def pick_device():
    import torch
    if torch.cuda.is_available():
        return "cuda:0", torch.bfloat16
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps", torch.float32
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return "cpu", torch.float32
