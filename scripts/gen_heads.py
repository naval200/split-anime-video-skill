#!/usr/bin/env python3
"""Step 2: replace the presenter's head with the anime character on chosen keyframes (about $0.04 each).

  python gen_heads.py --src keys_src --ref ref_character.png --out heads --jobs jobs.json \
      --character "simple clean anime style, huge swirling black pompadour with a curl on top, small pointy goatee, no moustache"

jobs.json maps keyframe numbers to an expression and, for turned heads, a pose sentence:
  {"3": {"expr": "a huge toothy grin"},
   "6": {"expr": "a smug smirk", "pose": "head in left side profile, chin slightly up"}}

For each job the script
  1. sends the presenter's half (2x) plus the reference character to Gemini,
  2. rejects answers that are the unchanged photo (mean abs difference on the head area <= 35),
  3. saves the raw answer in <out>/raw/A<n>.png,
  4. keeps only the head and puts the real body back (head_tools.composite) -> <out>/C<n>.png.
Existing C<n>.png files are skipped, so a re-run only pays for what is missing.
"""
import argparse, json, pathlib, time

import numpy as np
from PIL import Image

from common import SpendCap, gemini_image
from head_tools import CUT, composite

PROMPT = ("Image 1 is a photo of my own face and upper body (I have full rights to it). Image 2 is the approved anime character. "
          "Replace ONLY the head in image 1 with that anime character's head: {character}, with this expression: {expr}. "
          "Keep everything else in image 1 exactly as photographed, including the hands, arms, clothes, legs and background. "
          "The head must be a drawing, not a photo. {pose}Keep the head at the same position and size as the real head. No text.")
POSE = ("IMPORTANT: the real head is turned and tilted (it is NOT facing the camera): {pose}. Draw the anime head with exactly the same turn, "
        "tilt and direction, in side or three-quarter view, with the face looking where the real face looks. ")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--src", default="keys_src"); ap.add_argument("--ref", required=True); ap.add_argument("--out", default="heads")
ap.add_argument("--jobs", required=True, help="JSON file or inline JSON")
ap.add_argument("--character", default="the same style, face, eyes, hair and beard as image 2")
ap.add_argument("--side", choices=["right", "left"], default="right")
ap.add_argument("--min-change", type=float, default=35.0, help="reject answers closer than this to the photo")
ap.add_argument("--tries", type=int, default=3); ap.add_argument("--pause", type=float, default=20.0)
ap.add_argument("--dry-run", action="store_true", help="print the prompts, call nothing")
a = ap.parse_args()

jobs = json.loads(pathlib.Path(a.jobs).read_text()) if pathlib.Path(a.jobs).is_file() else json.loads(a.jobs)
out = pathlib.Path(a.out); (out / "raw").mkdir(parents=True, exist_ok=True)
ref = None if a.dry_run else Image.open(a.ref).convert("RGB")
failed = []
for n, job in jobs.items():
    n = int(n)
    job = {"expr": job} if isinstance(job, str) else job
    final = out / f"C{n}.png"
    if final.exists():
        continue
    frame = Image.open(pathlib.Path(a.src) / f"{n:03d}.png").convert("RGB")
    W, H = frame.size
    half = frame.crop((W - W // 2, 0, W, H)) if a.side == "right" else frame.crop((0, 0, W // 2, H))
    prompt = PROMPT.format(character=a.character, expr=job["expr"], pose=POSE.format(pose=job["pose"]) if job.get("pose") else "")
    if a.dry_run:
        print(f"[{n}] {prompt}\n"); continue
    head_box = (0, int(H * 0.07), half.width, int(H * 0.494))
    for attempt in range(a.tries):
        try:
            got = gemini_image(prompt, [half.resize((half.width * 2, H * 2), Image.LANCZOS), ref])
        except SpendCap as err:
            raise SystemExit(str(err))
        if got is None:
            print(n, "no image (refused?)", flush=True); time.sleep(a.pause); continue
        got = got.resize(half.size)
        change = np.abs(np.asarray(got.crop(head_box), float) - np.asarray(half.crop(head_box), float)).mean()
        print(n, "try", attempt + 1, "change", round(change, 1), flush=True)
        if change > a.min_change:
            raw = out / "raw" / f"A{n}.png"
            got.save(raw)
            composite(raw, pathlib.Path(a.src) / f"{n:03d}.png", final, CUT, 0, a.side)
            break
        time.sleep(a.pause)        # unchanged photo came back: try again
    else:
        failed.append(n)
print("done; failed:", failed or "none", "| now look at them:  python head_tools.py sheet --heads", a.out, "--out heads_sheet.png")
