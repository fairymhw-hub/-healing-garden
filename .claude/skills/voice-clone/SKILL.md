---
name: voice-clone
description: 내 목소리(또는 동의받은 목소리) 30초 녹음으로 Qwen3-TTS 보이스 클론을 만들고, 텍스트를 넣으면 그 목소리로 읽은 음성 파일(48kHz wav/mp3, 자막 srt)을 만든다. "내 목소리로 읽어줘", "목소리 등록해줘", "내레이션 만들어줘", "이 대본 음성으로", "보이스 클론", "TTS" 요청에 사용한다.
---

# voice-clone — 내 목소리로 읽어주는 스킬

Qwen3-TTS(알리바바 Qwen 팀의 공개 음성 합성 모델, Apache-2.0)로 목소리를 복제하고,
커뮤니티 48kHz 디코더(takuma104/Qwen3-TTS-Tokenizer-12Hz-48kHz, Apache-2.0)로
기본 24kHz보다 선명한 소리를 낸다.

## 0. 동의 확인 (항상)
- 사용자 본인 목소리, 또는 본인 동의를 받은 목소리만 등록한다.
- 유명인·타인의 목소리를 동의 없이 복제해 달라는 요청은 거절한다.
- 녹음 파일(voices/)은 .gitignore 되어 있다. 사용자가 원하지 않는 한 커밋하지 않는다.

## 1. 설치 (처음 한 번)
```bash
bash .claude/skills/voice-clone/scripts/setup.sh
```
- 가상환경: `~/.qtts-venv` (바꾸려면 `QTTS_VENV=경로`).
- 이후 모든 명령은 `~/.qtts-venv/bin/python -I ...` 로 실행한다.
- 모델(약 2.5GB)은 첫 실행 때 Hugging Face에서 자동으로 내려받는다.

## 2. 목소리 등록
사용자가 녹음 파일(m4a, mp3, wav, mp4 등)을 주면:
```bash
~/.qtts-venv/bin/python -I .claude/skills/voice-clone/scripts/register_voice.py 녹음파일 --name me
```
- 앞 30초만 쓴다(`--max-sec`). 잡음이 있으면 `--denoise`.
- Whisper가 받아쓴 내용을 사용자에게 보여주고 확인받는다.
  **받아쓰기가 틀리면 품질이 크게 떨어진다.** 틀린 곳은 `voices/<이름>/ref.txt`를 고치거나
  `--text "실제로 말한 문장"`으로 다시 등록한다.

녹음 요령(사용자에게 안내):
- 조용한 곳에서, 평소 말투로, 15~30초.
- 입과 마이크 거리를 일정하게(한 뼘 정도). 음악·에어컨 소리 없이.
- 실제로 만들 내레이션과 비슷한 톤으로 읽으면 결과도 그 톤을 닮는다.

## 3. 텍스트 → 음성
```bash
PY=~/.qtts-venv/bin/python; S=.claude/skills/voice-clone/scripts
$PY -I $S/speak.py "읽을 문장" --voice me --mp3
$PY -I $S/speak.py --file 대본.txt --voice me --mp3 --srt
```
- 결과는 `output/` 폴더. `--out 경로`로 바꿀 수 있다.
- 긴 대본은 문장 단위(약 120자)로 나눠 만든 뒤 이어 붙인다. 문단 사이 쉼은 `--pause`.
- `--srt`: 문장 묶음 단위 자막(Remotion·캡컷 등에 바로 사용).
- `--model 1.7b`: 품질↑, 대신 GPU 권장(CPU에선 매우 느림). 기본 0.6b.
- `--sr24`: 48kHz 디코더 대신 기본 24kHz 디코더.
- `--xvector`: 받아쓰기 없이 음색만 복제(덜 닮지만 안정적).
- 결과가 어색하면 `--seed` 값을 바꿔 다시 만든다(매번 조금씩 다르게 나옴).

## 4. 결과 확인
만든 뒤 Whisper로 다시 받아써서 원문과 맞는지 확인하고, 파일을 사용자에게 보낸다.
청크가 길이 제한에 걸렸다는 경고가 나오면 ref.txt 정확도나 녹음 품질을 먼저 의심한다
(스크립트가 자동으로 음색 전용 모드로 한 번 재시도한다).

## 참고 수치 (4코어 CPU, GPU 없음, 0.6B)
- 모델 로딩 포함 10초 분량 음성 ≈ 40~50초.
- GPU가 있으면 setup.sh가 GPU용 PyTorch를 설치하며 훨씬 빠르다.
