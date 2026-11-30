#!/usr/bin/env python3
"""Step 1: pull one frame every N seconds and build a numbered contact sheet of the presenter's half.

  python keyframes.py --video clean.mp4 --out keys_src --every 10 --sheet keys_sheet.png

The user sorts the numbered frames into groups (hands down / hand on face / show full frame).
Frames are saved at the video's own size; the pipeline was tuned on a 478x850 working copy.
"""
import argparse, pathlib, subprocess

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--out", default="keys_src")
ap.add_argument("--every", type=float, default=10.0, help="seconds between keyframes")
ap.add_argument("--sheet", default="keys_sheet.png")
ap.add_argument("--side", choices=["right", "left"], default="right", help="which half the presenter is on")
a = ap.parse_args()

out = pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.video, "-vf", f"fps=1/{a.every}", "-start_number", "0", str(out / "%03d.png")], check=True)

files = sorted(out.glob("[0-9][0-9][0-9].png"))
thumbs = []
for f in files:
    im = Image.open(f).convert("RGB")
    w, h = im.size
    half = im.crop((w // 2, 0, w, h)) if a.side == "right" else im.crop((0, 0, w // 2, h))
    half = half.resize((120, int(120 * half.height / half.width)))
    ImageDraw.Draw(half).rectangle((0, 0, 30, 16), fill="black")
    ImageDraw.Draw(half).text((3, 2), f.stem, fill="white")
    thumbs.append(half)
cols = 10
rows = (len(thumbs) + cols - 1) // cols
th = thumbs[0].height
sheet = Image.new("RGB", (cols * 124, rows * (th + 4)), "white")
for k, t in enumerate(thumbs):
    sheet.paste(t, ((k % cols) * 124, (k // cols) * (th + 4)))
sheet.save(a.sheet)
print(f"{len(files)} keyframes in {out}/ ; contact sheet: {a.sheet}")
