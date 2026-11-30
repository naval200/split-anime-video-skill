#!/usr/bin/env python3
"""Layout option B: put two separate recordings next to each other (or one above the other).

  python compose_two.py --a guest.mp4 --b presenter.mp4 --layout side --out clean.mp4
  python compose_two.py --a top.mp4 --b bottom.mp4 --layout stack --out stacked.mp4 --audio both

side   a on the left, b on the right, each scaled to half width of a 9:16 frame. The result feeds the
       rest of the pipeline exactly like a single recording split down the middle (b = presenter).
stack  a on top, b below, each 9:16 frame half. The anime head steps work on either half; the
       renderer's moving seam is for left/right layouts only.

Clips start together; trim them first if they were not started at the same moment.
"""
import argparse, subprocess

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--layout", choices=["side", "stack"], default="side")
ap.add_argument("--width", type=int, default=478, help="output width (working size; final render upscales)")
ap.add_argument("--audio", choices=["a", "b", "both"], default="both")
a = ap.parse_args()

W = a.width - a.width % 2
H = int(W * 16 / 9) // 2 * 2
if a.layout == "side":
    cw, ch, join = W // 2, H, "hstack=inputs=2"
else:
    cw, ch, join = W, H // 2, "vstack=inputs=2"
fit = f"scale={cw}:{ch}:force_original_aspect_ratio=increase,crop={cw}:{ch},setsar=1,fps=30"
audio = {"a": "[0:a]anull[aout]", "b": "[1:a]anull[aout]", "both": "[0:a][1:a]amix=inputs=2:normalize=0[aout]"}[a.audio]
graph = f"[0:v]{fit}[l];[1:v]{fit}[r];[l][r]{join}:shortest=1[v];{audio}"
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.a, "-i", a.b, "-filter_complex", graph, "-map", "[v]", "-map", "[aout]",
                "-shortest", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", a.out], check=True)
print("wrote", a.out, f"({W}x{H}, {a.layout})")
