#!/usr/bin/env python3
"""A small royalty-free music bed, synthesized locally: a prelude-style arpeggio over kick, snare and hats.

  python music_bed.py --out voice/music.wav --seconds 24 --bpm 100

It is deliberately simple. Swap in any track you have the rights to; the renderer only needs a wav.
"""
import argparse, wave

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", default="music.wav"); ap.add_argument("--seconds", type=float, default=24); ap.add_argument("--bpm", type=float, default=100)
a = ap.parse_args()

SR = 48000
beat = 60 / a.bpm
n = int(a.seconds * SR)
out = np.zeros(n)
rng = np.random.default_rng(1)
hz = lambda midi: 440 * 2 ** ((midi - 69) / 12)


def add(sound, at):
    start = int(at * SR)
    if start < n:
        out[start : start + len(sound)] += sound[: n - start]


def piano(freq, dur, amp):
    t = np.arange(int(dur * SR)) / SR
    wave_ = sum(w * np.sin(2 * np.pi * freq * h * t) for h, w in [(1, 1), (2, .45), (3, .2), (4, .1)])
    return amp * wave_ * np.exp(-t * 4.5) * np.minimum(1, t * 400)


chords = [[48, 52, 55, 60, 64], [45, 52, 57, 60, 64], [50, 53, 57, 60, 65], [43, 50, 55, 59, 65]]   # C, Am, Dm, G7
pattern = [0, 1, 2, 3, 4, 3, 2, 3]
step, i = beat / 4, 0
while i * step < a.seconds - 1:
    chord = chords[int(i * step / (beat * 4)) % 4]
    add(piano(hz(chord[pattern[i % 8]] + 12), 0.5, 0.22), i * step)
    if i % 16 == 0:
        add(piano(hz(chord[0] - 12), 1.6, 0.5), i * step)
    i += 1
b = 0
while b * beat < a.seconds - 1:
    t = np.arange(int(.25 * SR)) / SR
    if b % 4 in (0, 2):
        add(np.sin(2 * np.pi * (55 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 14) * 0.9, b * beat)        # kick
    else:
        ts = np.arange(int(.2 * SR)) / SR
        add(rng.standard_normal(len(ts)) * np.exp(-ts * 25) * 0.5, b * beat)                              # snare
    for off in (0, .5):
        th = np.arange(int(.05 * SR)) / SR
        add(rng.standard_normal(len(th)) * np.exp(-th * 90) * 0.25, (b + off) * beat)                     # hats
    b += 1
out = out / np.abs(out).max() * 0.9
with wave.open(a.out, "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((out * 32767).astype(np.int16).tobytes())
print("wrote", a.out)
