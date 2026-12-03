"""Read text aloud in a registered (cloned) voice with Qwen3-TTS.

Usage:
  python speak.py "읽을 문장" [--voice me] [--out output/hello.wav]
  python speak.py --file script.txt --voice me --mp3 --srt

By default the 48 kHz community decoder is used (clearer than the stock 24 kHz).
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (BASE_MODELS, DECODER_48K, LANGUAGES, OUTPUT_DIR,  # noqa: E402
                    VOICES_DIR, pick_device)

MAX_CHARS = 120  # per generation chunk; long text is split on sentence ends


def split_text(text: str) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text.strip())
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    chunks: list[str] = []
    for p in paras:
        sents = re.split(r"(?<=[.!?。！？…])\s+", p)
        cur = ""
        for s in (x.strip() for x in sents if x and x.strip()):
            if cur and len(cur) + 1 + len(s) > MAX_CHARS:
                chunks.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}".strip()
        if cur:
            chunks.append(cur)
    return chunks


def srt_time(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?", help="text to read")
    ap.add_argument("--file", type=Path, help="read text from a .txt file")
    ap.add_argument("--voice", default="me", help="voice name under voices/")
    ap.add_argument("--lang", default="ko", choices=sorted(LANGUAGES))
    ap.add_argument("--model", default="0.6b", choices=sorted(BASE_MODELS),
                    help="0.6b = faster (good on CPU), 1.7b = better quality (GPU recommended)")
    ap.add_argument("--sr24", action="store_true", help="use the stock 24 kHz decoder")
    ap.add_argument("--xvector", action="store_true",
                    help="timbre-only cloning (no transcript needed, less faithful)")
    ap.add_argument("--pause", type=float, default=0.35, help="silence between chunks (s)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, help="output .wav path")
    ap.add_argument("--mp3", action="store_true", help="also write an .mp3")
    ap.add_argument("--srt", action="store_true", help="also write chunk-level .srt subtitles")
    args = ap.parse_args()

    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        sys.exit("Give text as an argument or --file.")

    vdir = VOICES_DIR / args.voice
    ref_wav, ref_txt = vdir / "ref.wav", vdir / "ref.txt"
    if not ref_wav.exists():
        sys.exit(f"Voice '{args.voice}' not found. Run register_voice.py first.")
    ref_text = ref_txt.read_text(encoding="utf-8").strip() if ref_txt.exists() else ""
    use_xvec = args.xvector or not ref_text

    import numpy as np
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer

    torch.manual_seed(args.seed)
    device, dtype = pick_device()
    t0 = time.time()
    print(f"Loading {BASE_MODELS[args.model]} on {device} ...", flush=True)
    model = Qwen3TTSModel.from_pretrained(BASE_MODELS[args.model], device_map=device, dtype=dtype)
    if not args.sr24:
        model.model.speech_tokenizer = Qwen3TTSTokenizer.from_pretrained(DECODER_48K, device_map=device)

    prompt = model.create_voice_clone_prompt(
        ref_audio=str(ref_wav), ref_text=None if use_xvec else ref_text,
        x_vector_only_mode=use_xvec)

    xvec_prompt = prompt if use_xvec else None
    chunks = split_text(text)
    print(f"{len(chunks)} chunk(s). Generating ...", flush=True)
    pieces, cues, sr, cursor = [], [], None, 0.0
    for i, chunk in enumerate(chunks, 1):
        # Cap length so a run that never emits "stop" can't babble for minutes.
        # Codec = 12.5 tokens/s; allow ~0.3 s per character + 3 s.
        cap = int(12.5 * (len(chunk) * 0.3 + 3))

        def gen(p):
            wavs, rate = model.generate_voice_clone(
                text=chunk, language=LANGUAGES[args.lang], voice_clone_prompt=p,
                max_new_tokens=cap)
            return np.asarray(wavs[0], dtype=np.float32), rate

        w, sr = gen(prompt)
        hit_cap = len(w) / sr >= cap / 12.5 * 0.95
        if hit_cap and not use_xvec:
            # Transcript mode drifted (usually: wrong ref.txt or noisy recording).
            # Retry this chunk with timbre-only mode, which is more robust.
            print(f"  chunk {i} ran long in transcript mode -> retrying timbre-only", flush=True)
            if xvec_prompt is None:
                xvec_prompt = model.create_voice_clone_prompt(
                    ref_audio=str(ref_wav), x_vector_only_mode=True)
            w, sr = gen(xvec_prompt)
            hit_cap = len(w) / sr >= cap / 12.5 * 0.95
        if hit_cap:
            print(f"  WARNING: chunk {i} hit the length cap; it may be cut off or garbled. "
                  "Try a different --seed or a cleaner reference recording.", flush=True)
        dur = len(w) / sr
        cues.append((cursor, cursor + dur, chunk))
        pieces.append(w)
        cursor += dur
        if i < len(chunks):
            pieces.append(np.zeros(int(args.pause * sr), dtype=np.float32))
            cursor += args.pause
        print(f"  [{i}/{len(chunks)}] {dur:.1f}s  {chunk[:40]}", flush=True)

    audio = np.concatenate(pieces)
    peak = float(np.max(np.abs(audio))) or 1.0
    if peak > 0.99:
        audio = audio / peak * 0.99

    out = args.out or OUTPUT_DIR / f"{args.voice}_{datetime.now():%Y%m%d_%H%M%S}.wav"
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, sr, subtype="PCM_16")
    print(f"Saved {out}  ({len(audio)/sr:.1f}s, {sr} Hz, took {time.time()-t0:.0f}s)")

    if args.mp3:
        import subprocess
        mp3 = out.with_suffix(".mp3")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out),
                        "-b:a", "192k", str(mp3)], check=True)
        print(f"Saved {mp3}")
    if args.srt:
        srt = out.with_suffix(".srt")
        srt.write_text("".join(
            f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{t}\n\n"
            for n, (a, b, t) in enumerate(cues, 1)), encoding="utf-8")
        print(f"Saved {srt}")


if __name__ == "__main__":
    main()
