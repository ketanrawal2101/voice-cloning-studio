#!/usr/bin/env python3
"""Voice Cloning & Lyria Audio Studio powered by Gemini 3.8 Flash TTS and Lyria 4."""

import argparse
import base64
import importlib.util
import io
import json
import math
import os
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai


HEYGEN_BASE = "https://api.heygen.com/v3"
LOCAL_VOICES_DIR = Path(__file__).resolve().parent / "local_voices"
_LOCAL_MODEL_CACHE: Dict[str, Any] = {}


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


def design_voice(
    description: str,
    display_name: str,
    language_code: str = "en-US",
    store: bool = True,
) -> Dict[str, Any]:
    """Design a custom Gemini voice from a text description (no audio/consent clip needed)."""
    client = get_client()
    created = client.voices.create(
        store=store,
        voice={
            "type": "prompted",
            "display_name": display_name,
            "language_code": language_code,
            "prompted": {"input": description},
        },
    )
    return {
        "id": getattr(created, "id", None),
        "display_name": getattr(created, "display_name", display_name),
        "type": "prompted",
        "stored": store,
    }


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


def get_heygen_headers() -> Dict[str, str]:
    """Resolve HeyGen API key or HyperFrames credentials for HeyGen v3 REST calls."""
    token = os.environ.get("HEYGEN_ACCESS_TOKEN", "").strip()
    if token:
        return {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "X-HeyGen-Client-Source": "media-use",
        }
    api_key = os.environ.get("HEYGEN_API_KEY", "").strip() or os.environ.get("HYPERFRAMES_API_KEY", "").strip()
    if not api_key:
        creds_path = Path.home() / ".hyperframes" / "credentials"
        if creds_path.is_file():
            try:
                creds = json.loads(creds_path.read_text(encoding="utf-8"))
                if creds.get("access_token"):
                    return {
                        "Authorization": f"Bearer {creds['access_token']}",
                        "Content-Type": "application/json",
                        "X-HeyGen-Client-Source": "media-use",
                    }
                api_key = creds.get("api_key", "")
            except Exception:
                pass
    if not api_key:
        raise RuntimeError(
            "HEYGEN_API_KEY is not set (and no ~/.hyperframes/credentials found). "
            "Export it first: export HEYGEN_API_KEY='your-heygen-key'"
        )
    return {
        "X-Api-Key": api_key,
        "Content-Type": "application/json",
        "X-HeyGen-Client-Source": "media-use",
    }


def _heygen_json(path: str, method: str = "GET", body: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute a HeyGen v3 REST request."""
    base = os.environ.get("HEYGEN_API_BASE", "").strip().rstrip("/")
    url = f"{base}/v3{path}" if base else f"{HEYGEN_BASE}{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, headers=get_heygen_headers(), method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HeyGen HTTP {exc.code}: {err_body}") from exc


def heygen_clone_voice_bytes(
    audio_bytes: bytes,
    display_name: str,
    mime_type: Optional[str] = None,
    timeout_s: int = 120,
) -> Dict[str, Any]:
    """Clone a voice via HeyGen v3 /voices/clone using a single audio sample (no consent clip required)."""
    resolved_mime = (mime_type or "").split(";")[0].strip() or detect_audio_mime_type(audio_bytes)
    if resolved_mime == "audio/mp3":
        resolved_mime = "audio/mpeg"
    if resolved_mime not in ("audio/wav", "audio/mpeg"):
        raise ValueError(
            f"HeyGen /voices/clone requires audio/wav or audio/mpeg (got {resolved_mime}). "
            "Record in the Web Studio (auto-converts to WAV) or upload a .wav / .mp3 file."
        )

    b64 = base64.b64encode(audio_bytes).decode("ascii")
    created = _heygen_json(
        "/voices/clone",
        method="POST",
        body={
            "voice_name": display_name,
            "audio": {"type": "base64", "media_type": resolved_mime, "data": b64},
        },
    )
    clone_id = (created.get("data") or {}).get("voice_clone_id")
    if not clone_id:
        raise RuntimeError(f"HeyGen /voices/clone returned unexpected payload: {created}")

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status_resp = _heygen_json(f"/voices/{urllib.parse.quote(str(clone_id))}")
        voice_data = status_resp.get("data") or {}
        status = voice_data.get("status")
        if status == "complete":
            return {
                "id": voice_data.get("voice_id") or clone_id,
                "display_name": display_name,
                "provider": "heygen",
            }
        if status == "failed":
            raise RuntimeError(voice_data.get("failure_message") or "HeyGen voice clone failed")
        time.sleep(2)

    raise RuntimeError(f"HeyGen voice clone {clone_id} timed out after {timeout_s}s")


def heygen_list_voices() -> List[Dict[str, Any]]:
    """List private/cloned HeyGen voices."""
    resp = _heygen_json("/voices?type=private&limit=100")
    voices = resp.get("data") or []
    return [
        {
            "id": v.get("voice_id", ""),
            "display_name": v.get("name", ""),
            "type": "heygen_private",
        }
        for v in voices
    ]


def heygen_synthesize_speech(
    text: str,
    voice_id: str,
    output_path: Path,
    speed: float = 1.0,
    language: str = "en",
) -> Dict[str, Any]:
    """Generate speech via HeyGen v3 /voices/speech using a cloned or catalog HeyGen voice."""
    clean_text = sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Input text is empty after sanitization.")

    body: Dict[str, Any] = {
        "text": clean_text,
        "voice_id": voice_id,
        "speed": speed,
    }
    if language and language != "en":
        body["language"] = language

    payload = _heygen_json("/voices/speech", method="POST", body=body)
    inner = payload.get("data") or payload
    audio_url = inner.get("audio_url")
    if not audio_url:
        raise RuntimeError(f"HeyGen /voices/speech returned no audio_url: {payload}")

    with urllib.request.urlopen(audio_url, timeout=120) as resp:
        audio_bytes = resp.read()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(audio_bytes)

    return {
        "output_path": str(output_path),
        "bytes": len(audio_bytes),
        "mime_type": "audio/mpeg",
        "provider": "heygen",
        "voice": voice_id,
        "word_timestamps": inner.get("word_timestamps"),
    }


def local_engine_available() -> bool:
    """Return True if f5_tts_mlx is installed in the active Python environment."""
    return importlib.util.find_spec("f5_tts_mlx") is not None


def local_hindi_engine_available() -> bool:
    """Return True if mlx_audio (Chatterbox Multilingual Hindi) is installed."""
    return importlib.util.find_spec("mlx_audio") is not None


def _resample_wav_24k_mono(wav_bytes: bytes, max_seconds: float = 10.0) -> bytes:
    """Preprocess reference speech like HeyGen: 24 kHz mono, 80 Hz HPF, best-speech window selection, silence trim, and peak normalization."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        src_rate = wf.getframerate()
        n_frames = wf.getnframes()
        # Read up to 90s to find the cleanest, loudest 10s speech window
        scan_frames = min(n_frames, int(src_rate * 90.0))
        raw = wf.readframes(scan_frames)

    if sampwidth != 2:
        raise ValueError("Please provide a 16-bit PCM WAV file (or record directly in the browser).")

    total_samples = len(raw) // 2
    samples = struct.unpack(f"<{total_samples}h", raw)

    # Downmix to mono
    if n_channels > 1:
        mono = [
            sum(samples[i : i + n_channels]) / float(n_channels)
            for i in range(0, len(samples), n_channels)
        ]
    else:
        mono = [float(s) for s in samples]

    # Resample to 24 kHz
    target_rate = 24000
    if src_rate != target_rate and len(mono) > 1:
        ratio = src_rate / target_rate
        out_len = int(len(mono) / ratio)
        resampled = []
        for idx in range(out_len):
            pos = idx * ratio
            i0 = int(pos)
            i1 = min(i0 + 1, len(mono) - 1)
            frac = pos - i0
            resampled.append(mono[i0] * (1.0 - frac) + mono[i1] * frac)
    else:
        resampled = mono

    # 80 Hz 1st-order high-pass filter to remove DC offset & mic rumble
    rc = 1.0 / (2.0 * math.pi * 80.0)
    dt = 1.0 / target_rate
    alpha = rc / (rc + dt)
    filtered = [0.0] * len(resampled)
    prev_x = 0.0
    prev_y = 0.0
    for i, x in enumerate(resampled):
        y = alpha * (prev_y + x - prev_x)
        filtered[i] = y
        prev_x = x
        prev_y = y

    # Select the highest-RMS speech window of max_seconds
    win_len = int(target_rate * max_seconds) if max_seconds > 0 else len(filtered)
    if len(filtered) > win_len > 0:
        step = target_rate  # 1-second stride
        best_start = 0
        best_energy = -1.0
        for start in range(0, len(filtered) - win_len + 1, step):
            seg = filtered[start : start + win_len]
            # Sample every 4th point for fast RMS scan
            energy = sum(s * s for s in seg[::4])
            if energy > best_energy:
                best_energy = energy
                best_start = start
        filtered = filtered[best_start : best_start + win_len]

    # Trim leading/trailing silence (< -38 dBFS)
    peak = max((abs(s) for s in filtered), default=1.0) or 1.0
    thresh = peak * 0.0125  # ~ -38 dB relative to peak
    start_idx = 0
    while start_idx < len(filtered) and abs(filtered[start_idx]) < thresh:
        start_idx += 1
    end_idx = len(filtered) - 1
    while end_idx > start_idx and abs(filtered[end_idx]) < thresh:
        end_idx -= 1
    pad = int(target_rate * 0.08)
    start_idx = max(0, start_idx - pad)
    end_idx = min(len(filtered), end_idx + pad)
    trimmed = filtered[start_idx:end_idx] or filtered

    # Peak normalize to -1.5 dBFS (0.84 * 32767)
    trim_peak = max((abs(s) for s in trimmed), default=1.0) or 1.0
    gain = (32767.0 * 0.84) / trim_peak
    pcm = [max(-32768, min(32767, int(s * gain))) for s in trimmed]

    buf = io.BytesIO()
    with wave.open(buf, "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(target_rate)
        out_wf.writeframes(struct.pack(f"<{len(pcm)}h", *pcm))
    return buf.getvalue()


def _auto_transcribe_ref(wav_bytes: bytes) -> str:
    """Best-effort reference transcript via Gemini Free Tier (gemini-helium) when ref_text is omitted."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your-paid-tier-api-key":
        return ""
    try:
        client = genai.Client(api_key=api_key)
        b64 = base64.b64encode(wav_bytes).decode("ascii")
        interaction = client.interactions.create(
            model="gemini-helium",
            input=[
                {
                    "type": "text",
                    "text": "Transcribe only the exact spoken words in this audio clip verbatim in its original script (Devanagari for Hindi, Latin for English). Output only the transcript, nothing else.",
                },
                {
                    "type": "audio",
                    "data": b64,
                    "mime_type": "audio/wav",
                },
            ],
        )
        return (getattr(interaction, "output_text", "") or "").strip()
    except Exception:
        return ""


def local_save_voice_bytes(
    audio_bytes: bytes,
    display_name: str,
    ref_text: str = "",
) -> Dict[str, Any]:
    """Save a preprocessed local voice profile (24 kHz mono WAV + auto-transcribed ref_text)."""
    if audio_bytes[:4] != b"RIFF" or audio_bytes[8:12] != b"WAVE":
        raise ValueError("Local engine requires a 16-bit PCM WAV file (record in browser or upload .wav).")

    wav_24k = _resample_wav_24k_mono(audio_bytes)
    resolved_ref_text = ref_text.strip() or _auto_transcribe_ref(wav_24k)

    LOCAL_VOICES_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", display_name.strip()).strip("_").lower() or "voice"
    voice_id = f"local_{slug}"
    wav_path = LOCAL_VOICES_DIR / f"{voice_id}.wav"
    meta_path = LOCAL_VOICES_DIR / f"{voice_id}.json"

    wav_path.write_bytes(wav_24k)
    meta_path.write_text(
        json.dumps(
            {
                "id": voice_id,
                "display_name": display_name,
                "ref_text": resolved_ref_text,
                "wav_path": str(wav_path),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {
        "id": voice_id,
        "display_name": display_name,
        "ref_text": resolved_ref_text,
        "provider": "local",
    }


def local_list_voices() -> List[Dict[str, Any]]:
    """List saved local zero-shot voice profiles (deduplicated by display_name, newest first)."""
    if not LOCAL_VOICES_DIR.is_dir():
        return []
    seen_names: Dict[str, Dict[str, Any]] = {}
    meta_files = sorted(
        LOCAL_VOICES_DIR.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for meta_file in meta_files:
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            name = (meta.get("display_name") or meta_file.stem).strip()
            key = name.lower()
            if key in seen_names:
                continue
            seen_names[key] = {
                "id": meta.get("id", meta_file.stem),
                "display_name": name,
                "type": "local_f5_tts_mlx",
            }
        except Exception:
            continue
    return list(seen_names.values())


def local_synthesize_speech(
    text: str,
    voice_id: str,
    output_path: Path,
) -> Dict[str, Any]:
    """Synthesize cloned speech locally on Apple Silicon using f5-tts-mlx (no API key)."""
    if not local_engine_available():
        raise RuntimeError(
            "f5-tts-mlx is not installed. Run: pip install f5-tts-mlx"
        )
    meta_path = LOCAL_VOICES_DIR / f"{Path(voice_id).name}.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Local voice not found: {voice_id}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ref_audio = meta["wav_path"]
    ref_text = meta.get("ref_text", "")

    clean_text = sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Input text is empty after sanitization.")

    import mlx.core as mx
    from f5_tts_mlx.generate import generate

    # Newer mlx requires Python ints in shape; f5_tts_mlx passes 0-D mx.array durations.
    if not getattr(mx.random.normal, "_safe_patched", False):
        _orig_normal = mx.random.normal

        def _safe_normal(shape=(), *args, **kwargs):
            if isinstance(shape, (tuple, list)):
                shape = tuple(int(s) for s in shape)
            return _orig_normal(shape, *args, **kwargs)

        _safe_normal._safe_patched = True  # type: ignore[attr-defined]
        mx.random.normal = _safe_normal

    with wave.open(ref_audio, "rb") as wf:
        ref_duration = wf.getnframes() / float(wf.getframerate())

    # Estimate generated speech length (~12 chars/sec, min 2.0s); F5-TTS expects total duration = ref + gen.
    gen_seconds = max(2.0, len(clean_text) * 0.085)
    total_duration = ref_duration + gen_seconds

    output_path.parent.mkdir(parents=True, exist_ok=True)
    generate(
        generation_text=clean_text,
        ref_audio_path=ref_audio,
        ref_audio_text=ref_text or " ",
        duration=total_duration,
        quantization_bits=8,
        output_path=str(output_path),
    )

    size_bytes = output_path.stat().st_size if output_path.is_file() else 0
    return {
        "output_path": str(output_path),
        "bytes": size_bytes,
        "mime_type": "audio/wav",
        "provider": "local",
        "model": "f5-tts-mlx",
        "voice": voice_id,
    }


def local_hindi_synthesize_speech(
    text: str,
    voice_id: str,
    output_path: Path,
    lang_code: str = "hi",
) -> Dict[str, Any]:
    """Synthesize Hindi/multilingual cloned speech locally via Multilingual Chatterbox MLX (no API key)."""
    if not local_hindi_engine_available():
        raise RuntimeError(
            "mlx-audio is not installed. Run: pip install -U mlx-audio"
        )
    meta_path = LOCAL_VOICES_DIR / f"{Path(voice_id).name}.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Local voice not found: {voice_id}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ref_audio_path = meta["wav_path"]

    clean_text = sanitize_tts_text(text)
    if not clean_text:
        raise ValueError("Input text is empty after sanitization.")

    import mlx.core as mx
    import numpy as np
    from mlx_audio.tts.utils import load_model

    model_id = os.environ.get("CHATTERBOX_HINDI_MODEL", "YUGOROU/Chatterbox-Multilingual-MLX-4bit")
    model = _LOCAL_MODEL_CACHE.get(model_id)
    if model is None:
        model = load_model(model_id)
        _LOCAL_MODEL_CACHE[model_id] = model

    # Read 24 kHz 16-bit PCM WAV directly into float32 [-1, 1] mx.array
    with wave.open(ref_audio_path, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    samples_i16 = np.frombuffer(raw, dtype=np.int16)
    audio_mx = mx.array(samples_i16.astype(np.float32) / 32768.0)

    # Higher cfg_weight (0.7) + exaggeration (0.45) + lower temp (0.6) increases voice similarity
    exaggeration = 0.45
    conds = model.prepare_conditionals(
        audio_mx,
        audio_prompt_sr=sr,
        exaggeration=exaggeration,
    )

    chunks = []
    for result in model.generate(
        text=clean_text,
        conds=conds,
        lang_code=lang_code,
        exaggeration=exaggeration,
        cfg_weight=0.7,
        temperature=0.6,
        repetition_penalty=1.15,
    ):
        if getattr(result, "audio", None) is not None:
            chunks.append(np.array(result.audio, dtype=np.float32).reshape(-1))

    if not chunks:
        raise RuntimeError("No audio generated by Chatterbox Multilingual.")

    full_audio = np.concatenate(chunks, axis=0)
    full_audio = np.clip(full_audio, -1.0, 1.0)
    pcm_i16 = (full_audio * 32767.0).astype(np.int16)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_sr = getattr(model, "sample_rate", 24000)
    with wave.open(str(output_path), "wb") as out_wf:
        out_wf.setnchannels(1)
        out_wf.setsampwidth(2)
        out_wf.setframerate(out_sr)
        out_wf.writeframes(pcm_i16.tobytes())

    size_bytes = output_path.stat().st_size if output_path.is_file() else 0
    return {
        "output_path": str(output_path),
        "bytes": size_bytes,
        "mime_type": "audio/wav",
        "provider": "local_hindi",
        "model": model_id,
        "lang_code": lang_code,
        "voice": voice_id,
    }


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

    p_hg_clone = sub.add_parser("heygen-clone", help="Clone a voice via HeyGen (single audio, no consent clip)")
    p_hg_clone.add_argument("--source", required=True, type=Path, help="Reference speech WAV/MP3")
    p_hg_clone.add_argument("--name", required=True, help="Display name for the cloned voice")

    p_hg_speak = sub.add_parser("heygen-speak", help="Generate speech using a HeyGen voice")
    p_hg_speak.add_argument("--voice", required=True, help="HeyGen voice_id")
    p_hg_speak.add_argument("--text", required=True, help="Text to speak")
    p_hg_speak.add_argument("--speed", type=float, default=1.0, help="Speaking speed (default 1.0)")
    p_hg_speak.add_argument("--lang", default="en", help="Language code (default en)")
    p_hg_speak.add_argument("--out", type=Path, default=Path("heygen_output.mp3"), help="Output MP3 path")

    sub.add_parser("heygen-list", help="List private/cloned HeyGen voices")

    p_loc_clone = sub.add_parser("local-clone", help="Save a local zero-shot voice profile (no API key)")
    p_loc_clone.add_argument("--source", required=True, type=Path, help="Reference speech 16-bit WAV")
    p_loc_clone.add_argument("--name", required=True, help="Display name for the cloned voice")
    p_loc_clone.add_argument("--ref-text", default="", help="Optional exact transcript of reference audio")

    p_loc_speak = sub.add_parser("local-speak", help="Synthesize speech locally using f5-tts-mlx (no API key)")
    p_loc_speak.add_argument("--voice", required=True, help="Local voice_<id>")
    p_loc_speak.add_argument("--text", required=True, help="Text to speak")
    p_loc_speak.add_argument("--out", type=Path, default=Path("local_output.wav"), help="Output WAV path")

    p_hi_speak = sub.add_parser("local-hindi-speak", help="Synthesize Hindi speech locally via mlx-audio Chatterbox")
    p_hi_speak.add_argument("--voice", required=True, help="Local voice_<id>")
    p_hi_speak.add_argument("--text", required=True, help="Hindi (Devanagari) or Hinglish text")
    p_hi_speak.add_argument("--lang", default="hi", help="Language code (default hi)")
    p_hi_speak.add_argument("--out", type=Path, default=Path("hindi_output.wav"), help="Output WAV path")

    sub.add_parser("local-list", help="List saved local voice profiles")

    p_design = sub.add_parser("design", help="Design a custom Gemini voice from a text description")
    p_design.add_argument("--name", required=True, help="Display name for the voice")
    p_design.add_argument("--desc", required=True, help="Voice persona description (age, tone, accent)")
    p_design.add_argument("--lang", default="en-US", help="BCP-47 language code (default en-US)")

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
        elif args.command == "heygen-clone":
            audio_bytes = args.source.read_bytes()
            res = heygen_clone_voice_bytes(
                audio_bytes=audio_bytes,
                display_name=args.name,
                mime_type=detect_audio_mime_type(audio_bytes, args.source.name),
            )
        elif args.command == "heygen-speak":
            res = heygen_synthesize_speech(
                text=args.text,
                voice_id=args.voice,
                output_path=args.out,
                speed=args.speed,
                language=args.lang,
            )
        elif args.command == "heygen-list":
            res = heygen_list_voices()
        elif args.command == "local-clone":
            res = local_save_voice_bytes(
                audio_bytes=args.source.read_bytes(),
                display_name=args.name,
                ref_text=args.ref_text,
            )
        elif args.command == "local-speak":
            res = local_synthesize_speech(
                text=args.text,
                voice_id=args.voice,
                output_path=args.out,
            )
        elif args.command == "local-hindi-speak":
            res = local_hindi_synthesize_speech(
                text=args.text,
                voice_id=args.voice,
                output_path=args.out,
                lang_code=args.lang,
            )
        elif args.command == "local-list":
            res = local_list_voices()
        elif args.command == "design":
            res = design_voice(
                description=args.desc,
                display_name=args.name,
                language_code=args.lang,
            )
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
