"""Register a reference voice: clean the recording, transcribe it with Whisper, save it.

Usage:
  python register_voice.py RECORDING [--name me] [--text "what was said"] [--max-sec 30]

Creates voices/<name>/ref.wav (24 kHz mono) and voices/<name>/ref.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import VOICES_DIR, ffmpeg_to_wav  # noqa: E402


def transcribe(wav: Path, lang: str) -> str:
    import tempfile
    import soundfile as sf
    from faster_whisper import WhisperModel
    # Whisper wants 16 kHz; hand it a numpy array (avoids PyAV version issues).
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / "16k.wav"
        ffmpeg_to_wav(wav, tmp, sr=16000)
        audio, _ = sf.read(str(tmp), dtype="float32")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(audio, language=lang, vad_filter=True)
    return " ".join(s.text.strip() for s in segments).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recording", type=Path, help="m4a / mp3 / wav / mp4 ...")
    ap.add_argument("--name", default="me", help="voice name (folder under voices/)")
    ap.add_argument("--text", help="exact transcript of the recording (skips Whisper)")
    ap.add_argument("--lang", default="ko", help="Whisper language code (default ko)")
    ap.add_argument("--start", type=float, default=0.0, help="start offset in seconds")
    ap.add_argument("--max-sec", type=float, default=30.0, help="use at most this many seconds")
    ap.add_argument("--denoise", action="store_true", help="light noise reduction")
    args = ap.parse_args()

    if not args.recording.exists():
        sys.exit(f"Recording not found: {args.recording}")

    out_dir = VOICES_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_wav = out_dir / "ref.wav"
    ffmpeg_to_wav(args.recording, ref_wav, sr=24000, start=args.start,
                  duration=args.max_sec, denoise=args.denoise)

    import soundfile as sf
    info = sf.info(str(ref_wav))
    if info.duration < 5:
        print(f"WARNING: only {info.duration:.1f}s of audio. 15-30s works best.")

    text = args.text or transcribe(ref_wav, args.lang)
    (out_dir / "ref.txt").write_text(text + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps({
        "source": args.recording.name, "duration_sec": round(info.duration, 2),
        "lang": args.lang, "transcribed_by": "user" if args.text else "whisper-small",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Saved voice '{args.name}' -> {out_dir}")
    print(f"Duration: {info.duration:.1f}s")
    print(f"Transcript (check it, fix ref.txt if wrong):\n  {text}")


if __name__ == "__main__":
    main()
