"""Shared helpers: API keys from the environment (never from code) and the Gemini image call."""
import base64, io, json, os, pathlib, time, urllib.error, urllib.request

from PIL import Image

GEMINI_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-2.5-flash-image")


def api_key(name):
    """Read a key from the environment, else from a .env file in the current folder or a parent."""
    if os.environ.get(name):
        return os.environ[name]
    here = pathlib.Path.cwd()
    for folder in [here, *here.parents]:
        env = folder / ".env"
        if env.is_file():
            for line in env.read_text().splitlines():
                if line.startswith(name + "="):
                    return line.split("=", 1)[1].strip().strip("\"'")
    raise SystemExit(f"{name} is not set. Export it or put it in a .env file (see .env.example).")


class SpendCap(RuntimeError):
    pass


def gemini_image(prompt, images, tries=3, wait=20):
    """Send a prompt plus PIL images to Gemini and return the first image it sends back (or None).

    A 429 here usually means the project's monthly spend cap, not a rate limit: we stop instead of looping.
    """
    parts = [{"text": prompt}]
    for im in images:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "PNG")
        parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(buf.getvalue()).decode()}})
    body = json.dumps({"contents": [{"parts": parts}], "generationConfig": {"responseModalities": ["IMAGE"]}}).encode()
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, body, {"Content-Type": "application/json", "x-goog-api-key": api_key("GEMINI_API_KEY")})
            reply = json.load(urllib.request.urlopen(req, timeout=180))
            for part in reply["candidates"][0].get("content", {}).get("parts", []):
                if part.get("inlineData"):
                    return Image.open(io.BytesIO(base64.b64decode(part["inlineData"]["data"]))).convert("RGB")
            return None  # refusal or text-only answer
        except urllib.error.HTTPError as err:
            if err.code == 429:
                raise SpendCap("Gemini returned 429. Check the monthly spend cap at ai.studio/spend before retrying.")
            if err.code in (500, 503) and attempt < tries - 1:
                time.sleep(wait)
                continue
            raise
    return None
