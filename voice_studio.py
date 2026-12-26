#!/usr/bin/env python3
"""Voice Cloning & Lyria Audio Studio powered by Gemini 3.8 Flash TTS and Lyria 4."""

import argparse
import base64
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai


TTS_MODEL = "gemini-3.8-flash-tts"
TTS_LITE_MODEL = "gemini-3.8-flash-lite-tts"
LYRIA_MODEL = "lyria-4"
TRANSCRIBE_MODEL = "gemini-transcribe-1"

ALLOWED_INLINE_TAGS = {
    "<short pause>",
    "<long pause>",
    "<sigh>",
    "<breath>",
    "<laugh>",
    "<chuckle>",
    "<cough>",
    "<throat-clearing>",
    "<gasp>",
    "<groan>",
    "<grunt>",
}

NATURAL_STYLE_PRESETS: Dict[str, str] = {
    "conversational": "warm, natural conversational pacing, relaxed and friendly",
    "storyteller": "warm, expressive storyteller, engaging cadence, clear articulation",
    "calm": "calm, measured, soothing and steady delivery",
    "excited": "upbeat, enthusiastic, energetic and smiling",
    "serious": "grounded, composed, sincere and deliberate",
    "whisper": "soft, intimate, gentle close-mic whisper",
}


def get_client(timeout_ms: int = 300_000) -> genai.Client:
    """Create a Gemini API client configured for v1beta."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export it first: export GEMINI_API_KEY='your-key'"
        )
    return genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": timeout_ms},
    )


def sanitize_tts_text(text: str) -> str:
    """Strip Markdown formatting that Gemini TTS would otherwise read aloud verbatim."""
    cleaned = re.sub(r"[*_`#]+", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def detect_audio_mime_type(data: bytes, filename: Optional[str] = None) -> str:
    """Detect common audio MIME types from magic bytes or filename extension."""
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data[:4] == b"\x1aE\xdf\xa3":
        return "audio/webm"
    if data[:3] == b"ID3" or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mp3"
    if data[:4] == b"OggS":
        return "audio/ogg"
    if data[:4] == b"fLaC":
        return "audio/flac"
    if len(data) >= 8 and data[4:8] == b"ftyp":
        return "audio/mp4"

    if filename:
        ext = Path(filename).suffix.lower()
        ext_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mp3",
            ".webm": "audio/webm",
            ".ogg": "audio/ogg",
            ".flac": "audio/flac",
            ".m4a": "audio/mp4",
            ".mp4": "audio/mp4",
        }
        if ext in ext_map:
            return ext_map[ext]

    return "audio/wav"


def clone_voice_bytes(
    source_bytes: bytes,
    consent_bytes: bytes,
    display_name: str,
    source_mime_type: Optional[str] = None,
    consent_mime_type: Optional[str] = None,
    store: bool = True,
) -> Dict[str, Any]:
    """Create a replicated (cloned) voice profile from raw audio bytes."""
    source_mime = (source_mime_type or "").split(";")[0].strip() or detect_audio_mime_type(source_bytes)
    consent_mime = (consent_mime_type or "").split(";")[0].strip() or detect_audio_mime_type(consent_bytes)

    client = get_client()
    replicated_voice = client.voices.create(
        store=store,
        voice={
            "type": "replicated",
            "display_name": display_name,
            "replicated": {
                "source_audio": {
                    "data": source_bytes,
                    "mime_type": source_mime,
                },
                "consent_audio": {
                    "data": consent_bytes,
                    "mime_type": consent_mime,
                },
            },
        },
    )

    return {
        "id": getattr(replicated_voice, "id", None),
        "voice_key": getattr(replicated_voice, "voice_key", None),
        "display_name": getattr(replicated_voice, "display_name", display_name),
        "stored": store,
    }


def clone_voice(
    source_audio_path: Path,
    consent_audio_path: Path,
    display_name: str,
    store: bool = True,
) -> Dict[str, Any]:
    """Create a replicated (cloned) voice profile from source and consent audio files."""
    if not source_audio_path.is_file():
        raise FileNotFoundError(f"Source audio not found: {source_audio_path}")
    if not consent_audio_path.is_file():
        raise FileNotFoundError(f"Consent audio not found: {consent_audio_path}")

    source_bytes = source_audio_path.read_bytes()
    consent_bytes = consent_audio_path.read_bytes()

    return clone_voice_bytes(
        source_bytes=source_bytes,
        consent_bytes=consent_bytes,
        display_name=display_name,
        source_mime_type=detect_audio_mime_type(source_bytes, source_audio_path.name),
        consent_mime_type=detect_audio_mime_type(consent_bytes, consent_audio_path.name),
        store=store,
    )


def synthesize_speech(
    text: str,
    voice: str,
    output_path: Path,
    style: Optional[str] = None,
    fast: bool = False,
    verify: bool = False,
) -> Dict[str, Any]:
    """Synthesize natural human-friendly speech using a cloned or prebuilt voice."""
    clean_text = sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Input text is empty after sanitization.")

    client = get_client()
    model = TTS_LITE_MODEL if fast else TTS_MODEL

    # Resolve style preset if a preset key was passed
    resolved_style = NATURAL_STYLE_PRESETS.get(style, style) if style else None

    if resolved_style:
        input_payload: Any = [
            {
                "type": "text",
                "text": clean_text,
                "annotations": [
                    {
                        "type": "speech_metadata",
                        "style": resolved_style,
                    }
                ],
            }
        ]
    else:
        input_payload = clean_text

    interaction = client.interactions.create(
        model=model,
        input=input_payload,
        response_format={"type": "audio"},
        generation_config={
            "speech_config": [{"voice": voice}],
        },
    )

    audio_part = getattr(interaction, "output_audio", None)
    if not audio_part or not getattr(audio_part, "data", None):
        raise RuntimeError("No audio returned from Gemini TTS.")

    audio_bytes = (
        base64.b64decode(audio_part.data)
        if isinstance(audio_part.data, str)
        else audio_part.data
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio_bytes)

    result: Dict[str, Any] = {
        "output_path": str(output_path),
        "bytes": len(audio_bytes),
        "mime_type": getattr(audio_part, "mime_type", "audio/wav"),
        "model": model,
        "voice": voice,
        "style": resolved_style,
    }

    if verify:
        uploaded = client.files.upload(file=str(output_path))
        tx = client.interactions.create(
            model=TRANSCRIBE_MODEL,
            input=[
                {
                    "type": "audio",
                    "uri": uploaded.uri,
                    "mime_type": uploaded.mime_type,
                }
            ],
            generation_config={"transcription_config": {"mode": "verbatim"}},
        )
        result["verified_transcript"] = tx.output_text

    return result


def list_voices(custom_only: bool = True) -> List[Dict[str, Any]]:
    """List available voices from the Gemini Voices API."""
    client = get_client()
    voices = client.voices.list()
    items: List[Dict[str, Any]] = []
    for v in voices:
        v_id = getattr(v, "id", "")
        if custom_only and not str(v_id).startswith("voice_"):
            continue
        items.append(
            {
                "id": v_id,
                "display_name": getattr(v, "display_name", ""),
                "type": getattr(v, "type", ""),
            }
        )
    return items


def delete_voice(voice_id: str) -> None:
    """Delete a custom voice by ID."""
    client = get_client()
    client.voices.delete(name=voice_id)


def generate_music(
    prompt: str,
    output_path: Path,
    wav: bool = False,
) -> Dict[str, Any]:
    """Generate a 48 kHz stereo music track using Lyria 4."""
    client = get_client(timeout_ms=360_000)
    mime_type = "audio/wav" if wav else "audio/mp3"

    interaction = client.interactions.create(
        model=LYRIA_MODEL,
        input=prompt,
        response_format={"type": "audio", "mime_type": mime_type},
    )

    audio_part = getattr(interaction, "output_audio", None)
    if not audio_part or not getattr(audio_part, "data", None):
        raise RuntimeError("No audio returned from Lyria 4.")

    audio_bytes = (
        base64.b64decode(audio_part.data)
        if isinstance(audio_part.data, str)
        else audio_part.data
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio_bytes)

    return {
        "interaction_id": getattr(interaction, "id", None),
        "output_path": str(output_path),
        "bytes": len(audio_bytes),
        "mime_type": getattr(audio_part, "mime_type", mime_type),
        "model": LYRIA_MODEL,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Voice Cloning & Lyria 4 Audio Studio CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_clone = sub.add_parser("clone", help="Clone a voice from source + consent audio")
    p_clone.add_argument("--source", required=True, type=Path, help="Reference speech WAV/MP3")
    p_clone.add_argument("--consent", required=True, type=Path, help="Consent speech WAV/MP3")
    p_clone.add_argument("--name", required=True, help="Display name for the cloned voice")
    p_clone.add_argument("--stateless", action="store_true", help="Return a stateless voicekey instead of storing")

    p_speak = sub.add_parser("speak", help="Generate natural speech with a cloned or prebuilt voice")
    p_speak.add_argument("--voice", required=True, help="Custom voice_<id> or prebuilt voice name (e.g. Kore)")
    p_speak.add_argument("--text", required=True, help="Verbatim text to speak (supports <short pause>, <breath>, <chuckle>)")
    p_speak.add_argument("--style", default="conversational", help=f"Delivery style or preset ({', '.join(NATURAL_STYLE_PRESETS)})")
    p_speak.add_argument("--out", type=Path, default=Path("output.wav"), help="Output WAV path")
    p_speak.add_argument("--fast", action="store_true", help="Use gemini-3.8-flash-lite-tts")
    p_speak.add_argument("--verify", action="store_true", help="Transcribe output with gemini-transcribe-1 to verify accuracy")

    p_list = sub.add_parser("list-voices", help="List custom cloned voices")
    p_list.add_argument("--all", action="store_true", help="Include prebuilt studio voices")

    p_del = sub.add_parser("delete-voice", help="Delete a custom voice")
    p_del.add_argument("voice_id", help="Voice ID (voice_...)")

    p_music = sub.add_parser("music", help="Generate music with Lyria 4")
    p_music.add_argument("--prompt", required=True, help="Music description / song plan")
    p_music.add_argument("--out", type=Path, default=Path("track.mp3"), help="Output audio path")
    p_music.add_argument("--wav", action="store_true", help="Output uncompressed WAV instead of MP3")

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "clone":
            res = clone_voice(args.source, args.consent, args.name, store=not args.stateless)
        elif args.command == "speak":
            res = synthesize_speech(
                text=args.text,
                voice=args.voice,
                output_path=args.out,
                style=args.style,
                fast=args.fast,
                verify=args.verify,
            )
        elif args.command == "list-voices":
            res = list_voices(custom_only=not args.all)
        elif args.command == "delete-voice":
            delete_voice(args.voice_id)
            res = {"deleted": args.voice_id}
        elif args.command == "music":
            res = generate_music(args.prompt, args.out, wav=args.wav)
        else:
            parser.print_help()
            return 2

        print(json.dumps(res, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
