# Voice Cloning & Lyria 4 Studio

A Python CLI and local web studio supporting:
- **Local Open-Source Voice Cloning (`f5-tts-mlx`)** — **100% free, runs locally on Apple Silicon, no API key or consent clip required**
- **HeyGen Voice Cloning & TTS** (`/v3/voices/clone` + `/v3/voices/speech`) — **single reference audio, no separate consent clip required** (needs `HEYGEN_API_KEY`)
- **Gemini 3.8 Flash TTS Voice Replication** (`gemini-3.8-flash-tts`) — source + consent audio, expressive `speech_metadata` delivery styles, inline vocal cues (`<short pause>`, `<breath>`, `<chuckle>`), and transcript verification (`gemini-transcribe-1`)
- **Lyria 4 Music Generation** (`lyria-4`) — 48 kHz stereo MP3/WAV tracks

## Where to Get API Keys (Optional)

- **Local Open-Source (`f5-tts-mlx`)**: **No API key needed.** Install with `pip install f5-tts-mlx`.
- **Gemini API Key**: Create one at [Google AI Studio](https://aistudio.google.com/apikey) (free tier works for standard Gemini text/chat; **Paid tier** is required for `gemini-3.8-flash-tts` Voice Replication and `lyria-4`).
- **HeyGen API Key**: Available in HeyGen Account Settings → API (paid credits).

## Prerequisites

- Python 3.9+ (`pip install -r requirements.txt`)
- For **HeyGen**: `HEYGEN_API_KEY` (or a HyperFrames sign-in in `~/.hyperframes/credentials`)
- For **Gemini & Lyria 4**: a **Paid-tier** `GEMINI_API_KEY`

## Setup

```bash
cd /Users/ketanrawal/.gemini/antigravity/scratch/voice-cloning-studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Export whichever provider(s) you use:
export HEYGEN_API_KEY="your-heygen-api-key"
export GEMINI_API_KEY="your-paid-tier-gemini-api-key"
```

## Run the Web Studio

```bash
python3 app.py
```

Open `http://127.0.0.1:8765` in your browser. Microphone recordings are automatically encoded to 16-bit PCM WAV in the browser so both HeyGen and Gemini work without `ffmpeg`.

## CLI Usage

### HeyGen (No Consent Clip Required)

```bash
# 1. Clone from a single .wav or .mp3
python3 voice_studio.py heygen-clone --source reference.wav --name "Devanshi Rawal"

# 2. Speak with the cloned voice
python3 voice_studio.py heygen-speak \
  --voice "<heygen_voice_id>" \
  --text "Hey there, I just wanted to check in and see how your day is going." \
  --out ./heygen_out.mp3

# 3. List cloned HeyGen voices
python3 voice_studio.py heygen-list
```

### Gemini 3.8 Flash TTS & Lyria 4

```bash
# 1. Clone (Gemini requires both source + consent audio)
python3 voice_studio.py clone \
  --source reference.wav \
  --consent consent.wav \
  --name "Devanshi Rawal"

# 2. Speak with natural delivery & transcript verification
python3 voice_studio.py speak \
  --voice "voice_abc123..." \
  --style conversational \
  --text "Hey there, <short pause> I just wanted to check in. <chuckle> How is everything going?" \
  --verify \
  --out ./gemini_out.wav

# 3. Generate music with Lyria 4
python3 voice_studio.py music \
  --prompt "Warm lo-fi acoustic guitar and Rhodes piano, 88 BPM, instrumental only" \
  --out ./bed.mp3
```
