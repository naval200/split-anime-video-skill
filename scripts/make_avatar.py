#!/usr/bin/env python3
"""Design the anime avatar: a few options from one keyframe plus the user's wishes (about $0.04 each).

  python make_avatar.py --frame keys_src/008.png --out avatars \
      --ideas "simple clean anime, close to my real face" "same but with a huge funny pompadour and a small goatee"

Each idea gives avatars/option_<k>.png. Show them side by side, let the user pick or mix, and
use the winner as --ref for gen_heads.py. One reference for every frame keeps the face consistent.
"""
import argparse, pathlib

from PIL import Image

from common import SpendCap, gemini_image

PROMPT = ("This is a photo of me (I have full rights to it). Redraw ONLY my head as an anime character: {idea}. "
          "Keep my body, clothes, hands and the background exactly as photographed, and keep the head in the same place "
          "and at the same size. The head must be a clean drawing, not a photo. No text.")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--frame", required=True, help="a keyframe where the face is clear and looks at the camera")
ap.add_argument("--ideas", nargs="+", required=True); ap.add_argument("--out", default="avatars")
ap.add_argument("--side", choices=["right", "left", "full"], default="right")
a = ap.parse_args()

im = Image.open(a.frame).convert("RGB")
W, H = im.size
half = im if a.side == "full" else im.crop((W - W // 2, 0, W, H)) if a.side == "right" else im.crop((0, 0, W // 2, H))
out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
for k, idea in enumerate(a.ideas, 1):
    try:
        got = gemini_image(PROMPT.format(idea=idea), [half.resize((half.width * 2, half.height * 2), Image.LANCZOS)])
    except SpendCap as err:
        raise SystemExit(str(err))
    if got is None:
        print(k, "no image returned"); continue
    got.resize(half.size).save(out / f"option_{k}.png")
    print(k, idea, "->", out / f"option_{k}.png")
