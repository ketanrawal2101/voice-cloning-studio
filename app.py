#!/usr/bin/env python3
"""Lightweight local web server for Voice Cloning & Lyria 4 Studio."""

import base64
import json
import os
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

import voice_studio

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class StudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the Studio UI and JSON API endpoints."""

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            index_file = STATIC_DIR / "index.html"
            data = index_file.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if self.path == "/api/health":
            gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
            gemini_ok = bool(gemini_key) and gemini_key != "your-paid-tier-api-key"
            heygen_ok = False
            try:
                voice_studio.get_heygen_headers()
                heygen_ok = True
            except Exception:
                heygen_ok = False
            self._send_json(
                200,
                {
                    "ok": True,
                    "local_configured": voice_studio.local_engine_available(),
                    "local_hindi_configured": voice_studio.local_hindi_engine_available(),
                    "api_key_configured": gemini_ok,
                    "heygen_configured": heygen_ok,
                    "presets": voice_studio.NATURAL_STYLE_PRESETS,
                },
            )
            return

        if self.path.startswith("/api/voices"):
            try:
                if "provider=heygen" in self.path:
                    provider = "heygen"
                    voices = voice_studio.heygen_list_voices()
                elif "provider=local" in self.path:
                    provider = "local"
                    voices = voice_studio.local_list_voices()
                else:
                    provider = "gemini"
                    voices = voice_studio.list_voices(custom_only=True)
                self._send_json(200, {"voices": voices, "provider": provider})
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path.startswith("/outputs/"):
            rel = self.path[len("/outputs/") :]
            safe_name = Path(rel).name
            target = OUTPUT_DIR / safe_name
            if not target.is_file():
                self._send_json(404, {"error": "File not found"})
                return
            mime = "audio/wav" if safe_name.endswith(".wav") else "audio/mpeg"
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if self.path == "/api/clone":
            try:
                provider = (body.get("provider") or "gemini").strip().lower()
                display_name = (body.get("display_name") or "").strip() or "Cloned Voice"
                if provider == "gemini_design":
                    description = (body.get("voice_description") or "").strip()
                    if not description:
                        self._send_json(400, {"error": "voice_description is required for Gemini Voice Design."})
                        return
                    res = voice_studio.design_voice(
                        description=description,
                        display_name=display_name,
                        language_code=(body.get("language_code") or "en-US").strip(),
                        store=True,
                    )
                    self._send_json(200, res)
                    return

                source_b64 = body.get("source_audio_b64", "")
                if not source_b64:
                    self._send_json(400, {"error": "source_audio_b64 is required."})
                    return

                if provider in ("local", "local_hindi"):
                    res = voice_studio.local_save_voice_bytes(
                        audio_bytes=base64.b64decode(source_b64),
                        display_name=display_name,
                        ref_text=(body.get("ref_text") or "").strip(),
                    )
                    self._send_json(200, res)
                    return

                if provider == "heygen":
                    res = voice_studio.heygen_clone_voice_bytes(
                        audio_bytes=base64.b64decode(source_b64),
                        display_name=display_name,
                        mime_type=body.get("source_mime_type"),
                    )
                    self._send_json(200, res)
                    return

                consent_b64 = body.get("consent_audio_b64", "")
                if not consent_b64:
                    self._send_json(400, {"error": "Both source_audio_b64 and consent_audio_b64 are required for Gemini."})
                    return

                res = voice_studio.clone_voice_bytes(
                    source_bytes=base64.b64decode(source_b64),
                    consent_bytes=base64.b64decode(consent_b64),
                    display_name=display_name,
                    source_mime_type=body.get("source_mime_type"),
                    consent_mime_type=body.get("consent_mime_type"),
                    store=True,
                )

                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/api/speak":
            try:
                provider = (body.get("provider") or "gemini").strip().lower()
                voice = (body.get("voice") or "").strip()
                text = (body.get("text") or "").strip()
                style = (body.get("style") or "conversational").strip()
                verify = bool(body.get("verify", False))
                fast = bool(body.get("fast", False))
                if not voice or not text:
                    self._send_json(400, {"error": "Both voice and text are required."})
                    return

                if provider == "local_hindi":
                    out_name = f"hindi_{uuid.uuid4().hex[:10]}.wav"
                    out_path = OUTPUT_DIR / out_name
                    res = voice_studio.local_hindi_synthesize_speech(
                        text=text,
                        voice_id=voice,
                        output_path=out_path,
                        lang_code=(body.get("language") or "hi").strip(),
                    )
                elif provider == "local" or voice.startswith("local_"):
                    out_name = f"local_{uuid.uuid4().hex[:10]}.wav"
                    out_path = OUTPUT_DIR / out_name
                    res = voice_studio.local_synthesize_speech(
                        text=text,
                        voice_id=voice,
                        output_path=out_path,
                    )
                elif provider == "heygen":
                    out_name = f"heygen_{uuid.uuid4().hex[:10]}.mp3"
                    out_path = OUTPUT_DIR / out_name
                    res = voice_studio.heygen_synthesize_speech(
                        text=text,
                        voice_id=voice,
                        output_path=out_path,
                        speed=float(body.get("speed") or 1.0),
                        language=(body.get("language") or "en").strip(),
                    )
                else:
                    out_name = f"speech_{uuid.uuid4().hex[:10]}.wav"
                    out_path = OUTPUT_DIR / out_name
                    res = voice_studio.synthesize_speech(
                        text=text,
                        voice=voice,
                        output_path=out_path,
                        style=style,
                        fast=fast,
                        verify=verify,
                    )
                res["audio_url"] = f"/outputs/{out_name}"
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        if self.path == "/api/music":
            try:
                prompt = (body.get("prompt") or "").strip()
                wav = bool(body.get("wav", False))
                if not prompt:
                    self._send_json(400, {"error": "prompt is required."})
                    return

                ext = "wav" if wav else "mp3"
                out_name = f"lyria_{uuid.uuid4().hex[:10]}.{ext}"
                out_path = OUTPUT_DIR / out_name
                res = voice_studio.generate_music(prompt=prompt, output_path=out_path, wav=wav)
                res["audio_url"] = f"/outputs/{out_name}"
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})
            return

        self._send_json(404, {"error": "Not found"})


def main() -> None:
    port = int(os.environ.get("PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), StudioHandler)
    print(f"Voice Cloning & Lyria Studio running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
