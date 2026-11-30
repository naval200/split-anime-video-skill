#!/usr/bin/env python3
"""Anime voice for the presenter's rewritten lines, checked word for word.

  python tts_verified.py --script script.json --out voice --voice ash

script.json: [{"id": 1, "text": "Alright, we're in the park..."}, ...]   ->   voice/01.wav, voice/02.wav, ...

Uses an audio-output chat model through OpenRouter (default openai/gpt-audio). These models like to
ad-lib, so each line is wrapped in <text> tags with a strict "read only this" instruction, transcribed
back with Whisper, and regenerated until at least 90% of the words match. Existing files are skipped.
"""
import argparse, base64, difflib, json, pathlib, re, subprocess, urllib.request, wave

from common import api_key

STYLE = ("You are a text-to-speech engine, not a storyteller. Speak ONLY the exact words inside the user's <text> tags: "
         "do not add, rephrase, continue or comment, and say nothing before or after. Delivery only: {style}")
DEFAULT_STYLE = "an energetic shonen anime hero voice, passionate and punchy, young adult, lively but not shouting, rising pitch on exciting words."


def speak(text, voice, out, model, style):
    body = {"model": model, "modalities": ["text", "audio"], "audio": {"voice": voice, "format": "pcm16"}, "stream": True,
            "messages": [{"role": "system", "content": STYLE.format(style=style)}, {"role": "user", "content": f"<text>{text}</text>"}]}
    req = urllib.request.Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + api_key("OPENROUTER_API_KEY"), "Content-Type": "application/json"})
    pcm = b""
    with urllib.request.urlopen(req, timeout=300) as reply:
        for line in reply:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            try:
                chunk = json.loads(line[5:])
            except json.JSONDecodeError:
                continue
            for choice in chunk.get("choices", []):
                audio = choice.get("delta", {}).get("audio")
                if audio and audio.get("data"):
                    pcm += base64.b64decode(audio["data"])
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(pcm)
    return len(pcm) / 48000


def heard(path):
    import mlx_whisper   # Apple Silicon; swap for another Whisper build elsewhere
    tmp = str(path) + ".16k.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(path), "-ar", "16000", "-ac", "1", tmp], check=True)
    text = mlx_whisper.transcribe(tmp, path_or_hf_repo="mlx-community/whisper-large-v3-turbo", language="en")["text"]
    pathlib.Path(tmp).unlink()
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", required=True); ap.add_argument("--out", default="voice")
    ap.add_argument("--voice", default="ash"); ap.add_argument("--model", default="openai/gpt-audio")
    ap.add_argument("--style", default=DEFAULT_STYLE)
    ap.add_argument("--match", type=float, default=0.9); ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    words = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).split()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for line in json.loads(pathlib.Path(a.script).read_text()):
        name = f"{int(line['id']):02d}" if str(line["id"]).isdigit() else str(line["id"])
        path = out / f"{name}.wav"
        if path.exists():
            continue
        for attempt in range(a.tries):
            secs = speak(line["text"], a.voice, path, a.model, a.style)
            if a.no_verify:
                print(name, f"{secs:.1f}s (not verified)"); break
            ratio = difflib.SequenceMatcher(None, words(line["text"]), words(heard(path))).ratio()
            print(name, "try", attempt + 1, "match", round(ratio, 2), f"{secs:.1f}s", flush=True)
            if ratio >= a.match:
                break
        else:
            print(name, "never matched: listen to it or reword the line")
