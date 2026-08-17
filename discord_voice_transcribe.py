"""Transcribe a Discord voice message to text.

Discord voice messages are ordinary attachments with two non-obvious properties:

  1. They are identified by a MESSAGE FLAG, not by content type or file extension.
     `flags & 8192` is the voice-message bit. There is no other reliable tell — a
     plain `.ogg` upload looks identical on the attachment object.

  2. Attachment CDN URLs EXPIRE. A URL captured from an earlier event will 404 or
     403 once its signature lapses, so the URL must be re-fetched from the message
     immediately before download. This is the single most common cause of a
     transcription pipeline that "worked yesterday".

Audio is normalised to 16 kHz mono PCM before Whisper sees it. Whisper resamples
internally anyway, but doing it in ffmpeg is faster and avoids a class of decode
failures on Discord's Opus-in-Ogg output.

Usage:
    export DISCORD_BOT_TOKEN=...
    python discord_voice_transcribe.py <channel_id> <message_id>
    python discord_voice_transcribe.py <channel_id> <message_id> --model small --language en

Requires: requests, openai-whisper, and ffmpeg on PATH.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import requests

API = "https://discord.com/api/v10"
VOICE_MESSAGE_FLAG = 1 << 13  # 8192
FFMPEG_TIMEOUT_S = 60
HTTP_TIMEOUT_S = 30


class TranscribeError(RuntimeError):
    pass


def fetch_message(channel_id: str, message_id: str, token: str) -> dict:
    r = requests.get(
        f"{API}/channels/{channel_id}/messages/{message_id}",
        headers={"Authorization": f"Bot {token}"},
        timeout=HTTP_TIMEOUT_S,
    )
    if r.status_code == 401:
        raise TranscribeError("Discord rejected the bot token (401).")
    if r.status_code == 403:
        raise TranscribeError(
            "Discord returned 403 — the bot lacks Read Message History on this channel."
        )
    r.raise_for_status()
    return r.json()


def is_voice_message(message: dict) -> bool:
    """The ONLY reliable test. Do not infer from filename or content_type."""
    return bool(int(message.get("flags", 0)) & VOICE_MESSAGE_FLAG)


def download_attachment(message: dict, token: str) -> bytes:
    attachments = message.get("attachments") or []
    if not attachments:
        raise TranscribeError("Message has no attachments.")
    att = attachments[0]
    # Deliberately using the URL from THIS fetch — see module docstring on expiry.
    resp = requests.get(
        att["url"], headers={"Authorization": f"Bot {token}"}, timeout=HTTP_TIMEOUT_S
    )
    resp.raise_for_status()
    return resp.content


def to_wav(ogg_bytes: bytes, dest_dir: Path) -> Path:
    ogg_path, wav_path = dest_dir / "voice.ogg", dest_dir / "voice.wav"
    ogg_path.write_bytes(ogg_bytes)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-i", str(ogg_path),
         "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_path)],
        capture_output=True, timeout=FFMPEG_TIMEOUT_S,
    )
    if proc.returncode != 0:
        raise TranscribeError(
            "ffmpeg failed: " + proc.stderr.decode("utf-8", "replace")[:300]
        )
    return wav_path


def transcribe(wav_path: Path, model_name: str, language: str | None) -> str:
    import whisper  # imported late: heavy, and not needed for the failure paths above

    model = whisper.load_model(model_name)
    # fp16 is unsupported on CPU and emits a warning; let torch decide on GPU.
    use_fp16 = bool(getattr(model, "device", None) and model.device.type == "cuda")
    result = model.transcribe(
        str(wav_path), language=language, verbose=False, fp16=use_fp16
    )
    return (result.get("text") or "").strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Transcribe a Discord voice message.")
    ap.add_argument("channel_id")
    ap.add_argument("message_id")
    ap.add_argument("--model", default="base",
                    help="Whisper model: tiny|base|small|medium|large (default: base)")
    ap.add_argument("--language", default=None,
                    help="ISO code, e.g. 'en'. Omit to auto-detect.")
    args = ap.parse_args()

    token = os.environ.get("DISCORD_BOT_TOKEN")
    if not token:
        print("DISCORD_BOT_TOKEN is not set.", file=sys.stderr)
        return 2

    try:
        message = fetch_message(args.channel_id, args.message_id, token)
        if not is_voice_message(message):
            print("That message is not a Discord voice message "
                  f"(flags={message.get('flags', 0)}).", file=sys.stderr)
            return 1
        audio = download_attachment(message, token)
        with tempfile.TemporaryDirectory() as tmp:
            wav = to_wav(audio, Path(tmp))
            text = transcribe(wav, args.model, args.language)
    except TranscribeError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    except FileNotFoundError:
        # ffmpeg not on PATH is the overwhelmingly common cause here, and a raw
        # traceback would bury it.
        print("ffmpeg was not found on PATH — install it and try again.", file=sys.stderr)
        return 1
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        hint = {404: " — check the channel and message IDs.",
                429: " — rate limited by Discord; retry after a pause."}.get(status, "")
        print(f"Discord request failed with HTTP {status}{hint}", file=sys.stderr)
        return 1
    except requests.RequestException as exc:
        print(f"Network error talking to Discord: {type(exc).__name__}", file=sys.stderr)
        return 1

    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
