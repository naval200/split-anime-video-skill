#!/usr/bin/env python3
"""Lay a full-screen clip (e.g. board_shrink.mp4) over the finished render. The main audio is kept untouched.

    python overlay_insert.py --main final.mp4 --insert board_shrink.mp4 --at 44.0 --out final_with_board.mp4
"""
import argparse, subprocess
ap = argparse.ArgumentParser()
ap.add_argument("--main", required=True); ap.add_argument("--insert", required=True); ap.add_argument("--at", type=float, required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", a.insert], capture_output=True, text=True).stdout)
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a.main, "-itsoffset", str(a.at), "-i", a.insert, "-filter_complex",
                f"[1:v]format=yuva420p,fade=t=in:st={a.at}:d=0.3:alpha=1,fade=t=out:st={a.at + dur - 0.3}:d=0.3:alpha=1[o];[0:v][o]overlay=eof_action=pass[v]",
                "-map", "[v]", "-map", "0:a", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", a.out], check=True)
print("wrote", a.out)
