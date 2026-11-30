#!/usr/bin/env python3
"""Contact sheet of the strip on both sides of the seam, to spot one person crossing into the other's half.

    python seam_check.py --video preview.mp4 --seam 0.335 --start 10 --end 25 --out seam_sheet.png [--side real]

--seam is the seam position as a fraction of the frame width (seam_x / source width, e.g. 160/478).
Look for fingertips, hands or hair that sit on the wrong side. Fix by moving layout.seam_x towards the person
who is being crossed into, then re-run on a new preview.
"""
import argparse, subprocess
ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True); ap.add_argument("--seam", type=float, required=True)
ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=15)
ap.add_argument("--out", required=True); ap.add_argument("--fps", type=float, default=2.5); ap.add_argument("--cols", type=int, default=10)
a = ap.parse_args()
w = float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width", "-of", "csv=p=0", a.video], capture_output=True, text=True).stdout)
x0, cw = int(w * a.seam) - int(w * 0.12), int(w * 0.24)
rows = int((a.end - a.start) * a.fps / a.cols) + 1
subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", str(a.start), "-t", str(a.end - a.start), "-i", a.video, "-vf",
                f"fps={a.fps},crop={cw}:ih*0.5:{max(x0, 0)}:ih*0.45,scale=150:-1,tile={a.cols}x{rows}", "-frames:v", "1", a.out], check=True)
print("wrote", a.out)
