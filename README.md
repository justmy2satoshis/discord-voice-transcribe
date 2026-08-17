# discord-voice-transcribe

Transcribe a Discord voice message to text — Discord REST → ffmpeg → Whisper.

Built for a production Discord AI agent that let community members reply to a voice
note and get back a readable transcript, so nobody had to sit through five minutes of
audio to find one sentence.

## Why this exists

Two things about Discord voice messages are not in the obvious place in the docs, and
both will silently break a naive implementation:

**Voice messages are identified by a message flag, not by the attachment.**
`flags & 8192` is the voice-message bit. A plain `.ogg` upload is indistinguishable
from a voice note by filename or `content_type` — the flag is the only reliable test.

**Attachment CDN URLs expire.** A URL captured from an earlier gateway event will
start returning 403/404 once its signature lapses. The URL has to be re-fetched from
the message immediately before download. This is the usual reason a transcription
pipeline "worked yesterday and not today".

The rest is unremarkable, and that is the point: normalise to 16 kHz mono PCM in
ffmpeg, hand it to Whisper, return the text.

## Usage

```bash
export DISCORD_BOT_TOKEN=...          # needs Read Message History on the channel
pip install requests openai-whisper   # plus ffmpeg on PATH

python discord_voice_transcribe.py <channel_id> <message_id>
python discord_voice_transcribe.py <channel_id> <message_id> --model small --language en
```

Exit codes: `0` transcript on stdout · `1` not a voice message / fetch or decode failure
· `2` missing token.

## Notes

- **GPU:** Whisper runs ~10× faster on CUDA. Install a CUDA-enabled torch build and it
  is picked up automatically; `fp16` follows the resolved device rather than being
  forced, because forcing it on CPU only produces a warning and a slower run.
- **Model size:** `base` is the sensible default for conversational voice notes.
  `small` is a noticeable accuracy gain for accented speech at roughly 2× the time.
- **Privacy:** audio is written to a temporary directory and deleted on exit. Nothing
  is persisted, and no transcript is sent anywhere — the caller decides what to do
  with stdout.

## Provenance

Extracted and sanitised from a client deployment. The original was coupled to one
organisation's bot, workspace paths and users; this version has no client identifiers,
no credentials, no hardcoded IDs, and no dependency on the agent framework it ran in.
Only the general technique remains.

MIT.
