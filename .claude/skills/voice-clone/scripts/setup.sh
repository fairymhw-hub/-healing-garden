#!/usr/bin/env bash
# One-time install for the voice-clone skill. Safe to re-run.
# Creates a Python virtual env at $QTTS_VENV (default ~/.qtts-venv).
set -euo pipefail

VENV="${QTTS_VENV:-$HOME/.qtts-venv}"
PY="${PYTHON:-python3}"

if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/pip" install -q --upgrade pip

# PyTorch: GPU build if an NVIDIA GPU is present, otherwise CPU build.
# torch and torchaudio versions must match, so pin both.
if command -v nvidia-smi >/dev/null 2>&1; then
  "$VENV/bin/pip" install -q "torch==2.11.0" "torchaudio==2.11.0"
else
  "$VENV/bin/pip" install -q "torch==2.11.0" "torchaudio==2.11.0" \
    --index-url https://download.pytorch.org/whl/cpu
fi
"$VENV/bin/pip" install -q qwen-tts faster-whisper soundfile
# qwen-tts may pull a mismatched torchaudio; re-pin it.
if ! command -v nvidia-smi >/dev/null 2>&1; then
  "$VENV/bin/pip" install -q "torch==2.11.0" "torchaudio==2.11.0" \
    --index-url https://download.pytorch.org/whl/cpu
fi

command -v ffmpeg >/dev/null || echo "WARNING: ffmpeg not found. Install it (brew install ffmpeg / apt-get install ffmpeg)."
command -v sox >/dev/null || echo "NOTE: sox not found (optional, removes a warning). brew install sox / apt-get install sox"

cd /tmp && "$VENV/bin/python" -c "import qwen_tts, faster_whisper; print('voice-clone setup OK')"
echo "Python: $VENV/bin/python"
