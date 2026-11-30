#!/usr/bin/env python3
"""Build plan.json (the edit the renderer follows) and print a storyboard to review with the user.

  python plan_timeline.py --source clean.mp4 --labels labels.json --script script.json --voice voice \
      --intro 1,2,3,4,5 --outro 19 --guest-from 84 --guest-to 455 --words words.json --heads heads --out plan.json

Structure it produces ("two monologues", no talking over each other):
  1. intro   the anime presenter reads the chosen script lines (generated voice),
  2. guest   every stretch where only the guest speaks (real audio); presenter turns and overlaps are cut,
  3. outro   the anime presenter's closing lines.

The storyboard lists every segment with its position in the output and what is said (if --words is
given: [[start, end, "word"], ...] from Whisper). To cut a rambling part, delete its "clip" entries
from plan.json and run   python plan_timeline.py --show plan.json --words words.json   to re-read it.
"""
import argparse, json, pathlib, subprocess, wave

from head_tools import find_pairs


def clips_from_labels(labels, guest, t0, t1, min_len=0.5, join_gap=0.3):
    lab, hop = labels["lab"], labels["hop"]
    k0, k1 = int(t0 / hop), min(len(lab), int(t1 / hop))
    keep = [False] * len(lab)
    for k in range(k0, k1):
        keep[k] = lab[k] == guest
    for k in range(k0, k1):      # keep short silences that touch guest speech, so words are not clipped
        if lab[k] == "S" and (any(keep[max(0, k - 2) : k]) or any(lab[j] == guest for j in range(k + 1, min(len(lab), k + 3)))):
            keep[k] = True
    runs, k = [], k0
    while k < k1:
        if keep[k]:
            j = k
            while j < k1 and keep[j]:
                j += 1
            runs.append([k * hop, j * hop]); k = j
        else:
            k += 1
    merged = []
    for a, b in runs:
        if merged and a - merged[-1][1] < join_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= min_len]


def wav_seconds(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    return float(out.stdout.strip())


def storyboard(plan, words=None, base=pathlib.Path(".")):
    fps, t = plan.get("fps", 30), 0.0
    print(f"{'#':>3} {'out':>7} {'len':>5}  kind   what")
    for i, s in enumerate(plan["segments"]):
        if s["kind"] == "voice":
            d = wav_seconds(base / s["wav"]) + s.get("gap", 0.25)
            what = s.get("text", s["wav"])
        else:
            d = s["end"] - s["start"]
            said = " ".join(w[2].strip() for w in words if s["start"] <= w[0] < s["end"]) if words else ""
            what = f"[src {s['start']:.1f}-{s['end']:.1f}] {said}"
        print(f"{i:>3} {int(t // 60)}:{t % 60:04.1f} {d:5.1f}  {s['kind']:<6} {what[:110]}")
        t += d
    print(f"total {int(t // 60)}:{t % 60:04.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", help="print the storyboard of an existing plan.json and exit")
    ap.add_argument("--source"); ap.add_argument("--labels"); ap.add_argument("--guest-label", default="G")
    ap.add_argument("--script"); ap.add_argument("--voice", default="voice")
    ap.add_argument("--intro", default=""); ap.add_argument("--outro", default="")
    ap.add_argument("--guest-from", type=float, default=0.0); ap.add_argument("--guest-to", type=float, default=1e9)
    ap.add_argument("--words"); ap.add_argument("--heads", default="heads"); ap.add_argument("--keys", default="keys_src")
    ap.add_argument("--out", default="plan.json")
    a = ap.parse_args()
    words = json.loads(pathlib.Path(a.words).read_text()) if a.words else None
    if a.show:
        storyboard(json.loads(pathlib.Path(a.show).read_text()), words, pathlib.Path(a.show).parent)
        raise SystemExit

    script = {str(x["id"]): x for x in json.loads(pathlib.Path(a.script).read_text())}

    def voice_seg(i, gap):
        line = script[i]
        name = f"{int(i):02d}" if i.isdigit() else i
        return {"kind": "voice", "wav": f"{a.voice}/{name}.wav", "src": float(line.get("src", 0)), "gap": gap, "text": line["text"]}

    segs = [voice_seg(i, 0.25) for i in a.intro.split(",") if i]
    labels = json.loads(pathlib.Path(a.labels).read_text())
    segs += [{"kind": "clip", "start": round(s, 3), "end": round(e, 3)} for s, e in clips_from_labels(labels, a.guest_label, a.guest_from, a.guest_to)]
    segs += [voice_seg(i, 0.8) for i in a.outro.split(",") if i]

    pairs = find_pairs(a.heads) if pathlib.Path(a.heads).is_dir() else {}
    singles = sorted(int(f.stem[1:]) for f in pathlib.Path(a.heads).glob("C*.png") if f.stem[1:].isdigit() and int(f.stem[1:]) not in pairs) if pairs else []
    plan = {
        "source": a.source, "fps": 30, "keys_src": a.keys, "heads": a.heads,
        "output": {"width": 1080, "height": 1920},
        "layout": {"seam_x": 0.40, "seam_x_guest": 0.61, "guest_crop_y": 0.07, "head_crop_x": 0.19, "tag": "AI animation"},
        "poses": {
            "talk": [{"frame": n, "closed": c.name, "open": o.name} for n, (c, o) in pairs.items()],
            "calm": [{"frame": n, "image": f"C{n}.png"} for n in singles],
            "talk_every": 3.5, "calm_every": 25.0,
        },
        "full_frames": [],
        "captions": [],
        "music": None,
        "segments": segs,
    }
    pathlib.Path(a.out).write_text(json.dumps(plan, indent=1))
    storyboard(plan, words, pathlib.Path(a.out).parent)
    print("wrote", a.out, "- review the storyboard with the user before rendering")
