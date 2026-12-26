# Voice Cloning & Lyria 4 Studio

A Python CLI and local web studio for **high-accuracy voice cloning** (`gemini-3.8-flash-tts`), **natural human-friendly speech synthesis**, **transcript verification** (`gemini-transcribe-1`), and **music generation** (`lyria-4`).

## Prerequisites

- Python 3.9+ (`pip install -r requirements.txt`)
- A **Paid-tier** Gemini API key (`GEMINI_API_KEY`) — required for Voice Replication (`POST /v1beta/voices`) and `lyria-4`.

## Setup

```bash
cd /Users/ketanrawal/.gemini/antigravity/scratch/voice-cloning-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your-api-key"
```

## Run the Web Studio

```bash
python3 app.py
```

Open `http://127.0.0.1:8765` in your browser to record or upload reference + consent audio, synthesize natural speech, and generate Lyria 4 tracks.

## CLI Usage

### 1. Clone a Voice

Provide a clean **reference audio** clip (15–30 seconds of natural speech) and a **consent audio** clip where the speaker explicitly consents to voice replication:

```bash
python3 voice_studio.py clone \
  --source reference.wav \
  --consent consent.wav \
  --name "Ketan Natural"
```

This prints a JSON object with your reusable `voice_...` ID.

### 2. Generate Natural Human-Friendly Speech

```bash
python3 voice_studio.py speak \
  --voice "voice_abc123..." \
  --style conversational \
  --text "Hey there, <short pause> I just wanted to check in. <chuckle> How is everything going?" \
  --verify \
  --out ./hello.wav
```

Style presets: `conversational`, `storyteller`, `calm`, `excited`, `serious`, `whisper` (or pass any custom delivery description).

### 3. Generate Music with Lyria 4

```bash
python3 voice_studio.py music \
  --prompt "Warm lo-fi acoustic guitar and Rhodes piano, 88 BPM, instrumental only" \
  --out ./bed.mp3
```

## Tips for Maximum Accuracy & Naturalness

1. **Clean Reference Audio:** Record in a quiet room, close to the mic, with no background music, reverb, or clipping.
2. **Natural Delivery:** Speak in a relaxed, natural cadence for 15–30 seconds rather than reading stiffly.
3. **Separate Delivery from Script:** Put emotion/pacing in `--style` (`speech_metadata.style`) and use inline tags (`<short pause>`, `<long pause>`, `<breath>`, `<chuckle>`, `<laugh>`, `<sigh>`) instead of `[brackets]` or `(parens)`, which TTS models read aloud verbatim.
4. **Verify Output:** Pass `--verify` to automatically transcribe the generated WAV with `gemini-transcribe-1` and confirm zero misread words.
