#!/usr/bin/env python3
"""Who speaks when (free, local): label every 0.25 s as presenter, guest, silence or overlap.

  python speakers.py --media clean.mp4 --presenter 0-40 --guest 300-330 --out labels.json

--presenter / --guest are time ranges (seconds, comma separated) where only that person talks.
Uses the speechbrain ECAPA speaker-verification model. Pitch tracking and resemblyzer were tried
first and were not reliable on two voices recorded on one phone.

Output: {"hop": 0.25, "lab": "PPPPSSGGGOO..."}  P presenter, G guest, S silence, O unclear/overlap.
"""
import argparse, json, subprocess

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--media", required=True); ap.add_argument("--presenter", required=True); ap.add_argument("--guest", required=True)
ap.add_argument("--out", default="labels.json")
ap.add_argument("--hop", type=float, default=0.25); ap.add_argument("--win", type=float, default=1.5)
ap.add_argument("--margin", type=float, default=0.12, help="score gap needed to call a speaker")
ap.add_argument("--silence", type=float, default=0.012, help="RMS below this is silence")
a = ap.parse_args()

SR = 16000
pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", a.media, "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
x = np.frombuffer(pcm, np.float32)

import torch
from speechbrain.inference.speaker import EncoderClassifier

import os
cache = os.path.join(os.path.expanduser("~"), ".cache", "split-anime-video", "ecapa")
enc = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", savedir=cache, run_opts={"device": "cpu"})


def embed(chunks):
    out = []
    for i in range(0, len(chunks), 64):
        batch = torch.tensor(np.stack(chunks[i : i + 64]))
        with torch.no_grad():
            e = enc.encode_batch(batch).squeeze(1).numpy()
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out)


n_win, n_hop = int(a.win * SR), int(a.hop * SR)
starts = list(range(0, max(1, len(x) - n_win), n_hop))
emb = embed([x[s : s + n_win] for s in starts])
rms = np.array([np.sqrt((x[s + n_win // 2 - n_hop // 2 : s + n_win // 2 + n_hop // 2] ** 2).mean()) for s in starts])
centre = np.array([(s + n_win / 2) / SR for s in starts])


def ref(spec):
    keep = np.zeros(len(starts), bool)
    for part in spec.split(","):
        t0, t1 = map(float, part.split("-"))
        keep |= (centre >= t0 + a.win / 2) & (centre <= t1 - a.win / 2) & (rms > a.silence)
    if not keep.any():
        raise SystemExit(f"no speech found in reference range {spec}")
    v = emb[keep].mean(0)
    return v / np.linalg.norm(v)


p, g = ref(a.presenter), ref(a.guest)
score = emb @ p - emb @ g           # > 0 presenter, < 0 guest
lab = []
for s, r in zip(score, rms):
    lab.append("S" if r < a.silence else "P" if s > a.margin else "G" if s < -a.margin else "O")
# labels sit at window centres: pad the start so index k means time k*hop
pad = int(round((a.win / 2) / a.hop))
lab = [lab[0]] * pad + lab
json.dump({"hop": a.hop, "lab": "".join(lab), "ref_similarity": float(p @ g)}, open(a.out, "w"))
count = {c: lab.count(c) for c in "PGSO"}
print("wrote", a.out, {k: f"{v * a.hop:.0f}s" for k, v in count.items()}, "| reference similarity", round(float(p @ g), 3), "(lower is better)")
