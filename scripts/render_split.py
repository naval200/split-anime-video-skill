#!/usr/bin/env python3
"""Render the split-frame video from plan.json. Local and free: ffmpeg + numpy + Pillow.

  python render_split.py plan.json --out final.mp4                 # whole video, in 40 s batches
  python render_split.py plan.json --out preview.mp4 --only 50 62  # a quick look at one stretch

What it draws
  left   the real footage (the guest),
  right  the presenter's real body with the anime head; while a "voice" segment plays, the pose changes
         every few seconds and the mouth flips open/closed with the generated voice; while a "clip"
         (guest) segment plays, a calm pose holds still, the seam moves right and the guest gets more room,
  seam   a white line drawn last, so it never shakes (or, with layout.seam_style "soft", a feathered blend
         and faint shadow); a small tag (default "AI animation") sits beside it.

Why batches: a long render that dies loses everything. Batches are video-only and are joined with the
ffmpeg concat FILTER (re-encode). Stream-copy concat dropped one frame per join and drifted the lips.

plan.json keys (paths are relative to the plan file):
  source, fps, keys_src, heads, output{width,height}
  layout{seam_x, seam_x_guest, guest_crop_y, head_crop_x, tag}   values < 1 are fractions, else pixels
  poses{talk:[{frame, closed, open}], calm:[{frame, image}], talk_every, calm_every}
  segments:[{kind:"voice", wav, src, gap} | {kind:"clip", start, end}]
  captions:[{text, dur, at:{out: s} | {src: s} | {end: -s} | {segment: i, offset: s}}]
  full_frames:[[src_start, src_end]]     stretches of a clip shown as the whole real frame
  guest_full:[[a,b]], anime_full:[[a,b]]   edited-timeline seconds: one person fills the screen (layout.guest_full_w, guest_full_y)
  music:{wav, from_segment, volume, fade_in, fade_out}
Polish (all optional, all free and local):
  layout.seam_style "soft", layout.feather        no white line: cross-fade + soft shadow
  polish{grade, pop, punches:[{segment, offset, dur, scale}]}
        grade   gentle shared colour grade + vignette
        pop     outlined captions that pop in; caption "style": "hook" (big, top) | "cta" (yellow pill)
        punches short zoom-pops on the presenter's side, only on punchlines (offset < 0 counts from segment end)
  clip segment {"mute": true}                      silence the guest's audio for that clip
  mute_music{wav, volume}                          a track (e.g. the app's own music) plays instead of silence under muted clips
  captions style "thought" | "bubble"              thought cloud (she is silent) or speech bubble with a tail (she speaks aloud)
                                                   over the guest's head; one at a time, give each ~4 s
"""
import argparse, json, math, pathlib, subprocess, sys, wave

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SR = 48000
FONTS = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]


def audio(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def speech_rms(x):
    n = int(0.05 * SR)
    r = np.sqrt((x[: len(x) // n * n].reshape(-1, n) ** 2).mean(1))
    r = r[r > 0.01]
    return float(np.sqrt((r ** 2).mean())) if len(r) else 0.01


def font(size):
    for f in FONTS:
        if pathlib.Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default(size)


class Plan:
    def __init__(self, path):
        self.dir = pathlib.Path(path).resolve().parent
        p = self.p = json.loads(pathlib.Path(path).read_text())
        self.fps = p.get("fps", 30)
        self.src = self.dir / p["source"]
        size = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(self.src)], capture_output=True, text=True).stdout
        self.W, self.H = map(int, size.strip().split(","))
        self.HW = self.W // 2
        lay = p.get("layout", {})
        px = lambda v, full: int(round(v * full)) if 0 < v < 1 else int(v)
        self.seam = px(lay.get("seam_x", 0.40), self.W)
        self.seam_guest = px(lay["seam_x_guest"], self.W) if lay.get("seam_x_guest") else None
        self.guest_crop_y = px(lay.get("guest_crop_y", 0.07), self.H)
        self.head_crop_x = px(lay.get("head_crop_x", 0.19), self.HW)
        self.tag_text = lay.get("tag", "AI animation")
        self.pol = p.get("polish") or {}          # {"grade":true,"pop":true}: colour grade + animated pop-in captions
        self.soft = lay.get("seam_style", "line") == "soft"     # "soft": feathered blend + faint shadow instead of a white line
        self.feather = px(lay.get("feather", 0.05), self.W)
        self.build_segments()
        self.build_captions()
        self.punches = []         # occasional zoom-pops on the anime side, only for punchlines: polish.punches
        for pu in self.pol.get("punches") or []:
            i = pu["segment"]; off = pu.get("offset", 0.0)
            t0 = self.starts[i] / self.fps + (off if off >= 0 else self.segs[i]["n"] / self.fps + off)
            self.punches.append((t0, pu.get("dur", 0.7), pu.get("scale", 1.10)))
        self.guest_full = [tuple(x) for x in p.get("guest_full") or []]   # edited-timeline seconds: the guest fills the screen, no presenter
        self.anime_full = [tuple(x) for x in p.get("anime_full") or []]   # edited-timeline seconds: the presenter fills the screen
        self.gf_w = px(lay.get("guest_full_w", 0.62), self.W); self.gf_y = px(lay.get("guest_full_y", 0.10), self.H)
        self.cache = {}

    # ---------- timeline + audio ----------
    def build_segments(self):
        fps, src_audio = self.fps, audio(self.src)
        spf = SR / fps
        clips = [s for s in self.p["segments"] if s["kind"] == "clip"]
        guest_level = speech_rms(np.concatenate([src_audio[int(s["start"] * SR) : int(s["end"] * SR)] for s in clips])) if clips else None
        self.segs = []
        mm = self.p.get("mute_music")        # {"wav": track, "volume": 0.35}: this plays instead of silence while the guest is muted
        mtrack = audio(self.dir / mm["wav"]) * mm.get("volume", 0.35) if mm else None
        mpos = 0
        for s in self.p["segments"]:
            if s["kind"] == "clip":
                start = round(s["start"] * fps) / fps
                n = int(round((s["end"] - start) * fps))
                a = src_audio[int(start * SR) : int(start * SR) + int(round(n * spf))]
                a = np.pad(a, (0, int(round(n * spf)) - len(a)))
                a = a.copy()
                if s.get("mute"):
                    a *= 0.0
                    if mtrack is not None:       # continuous track, advancing only while muted
                        seg = np.take(mtrack, np.arange(mpos, mpos + len(a)), mode="wrap"); mpos += len(a); a = a + seg
                self.segs.append({"kind": "clip", "src": start, "n": n, "audio": a})
            else:
                v = audio(self.dir / s["wav"])
                if guest_level:                       # same loudness as the real voice
                    v = v * (guest_level / speech_rms(v))
                peak = np.abs(v).max()
                v = v * (0.95 / peak) if peak > 0.95 else v
                n = int(math.ceil((len(v) / SR + s.get("gap", 0.25)) * fps))
                a = np.zeros(int(round(n * spf)), np.float32)
                a[: len(v)] = v
                self.segs.append({"kind": "voice", "src": float(s.get("src", 0)), "n": n, "audio": a})
        self.total = sum(s["n"] for s in self.segs)
        starts, f = [], 0
        for s in self.segs:
            starts.append(f); f += s["n"]
        self.starts = starts
        # audio track: short fades at every cut, optional music bed
        parts = []
        for s in self.segs:
            a = s["audio"].copy(); k = min(480, len(a) // 2)
            a[:k] *= np.linspace(0, 1, k); a[-k:] *= np.linspace(1, 0, k)
            parts.append(a)
        mix = np.concatenate(parts)
        m = self.p.get("music")
        if m:
            bed = audio(self.dir / m["wav"]) * m.get("volume", 0.16)
            at = int(self.starts[m.get("from_segment", -1)] * spf)
            bed = bed[: len(mix) - at]
            fi, fo = int(m.get("fade_in", 0.8) * SR), int(m.get("fade_out", 2.0) * SR)
            bed[:fi] *= np.linspace(0, 1, min(fi, len(bed)))[: len(bed[:fi])]
            bed[-fo:] *= np.linspace(1, 0, len(bed[-fo:]))
            mix[at : at + len(bed)] += bed
        self.mix = np.clip(mix, -1, 1)
        # mouth: open on loud voice frames, closed in pauses, with hysteresis and a 3-frame hold
        env = np.zeros(self.total + 2)
        for s, f0 in zip(self.segs, self.starts):
            if s["kind"] == "voice":
                n = int(spf)
                e = np.sqrt((s["audio"][: len(s["audio"]) // n * n].reshape(-1, n) ** 2).mean(1))
                e = np.clip(e / (np.percentile(e, 95) + 1e-6), 0, 1)
                k = min(len(e), s["n"]); env[f0 : f0 + k] = e[:k]
        self.mouth = np.zeros(self.total + 2, int)
        state, hold = 0, 0
        for k in range(self.total + 2):
            hold += 1
            want = 1 if env[k] > 0.40 else 0 if env[k] < 0.22 else state
            if want != state and hold >= 3:
                state, hold = want, 0
            self.mouth[k] = state

    def out_time_of_src(self, t):
        for s, f0 in zip(self.segs, self.starts):
            if s["kind"] == "clip" and s["src"] + s["n"] / self.fps >= t:
                return f0 / self.fps + max(0.0, t - s["src"])
        return None

    def build_captions(self):
        total = self.total / self.fps
        self.caps = []
        for c in self.p.get("captions") or []:
            at = c["at"]
            if "out" in at: t = at["out"]
            elif "end" in at: t = total + at["end"]
            elif "segment" in at: t = self.starts[at["segment"]] / self.fps + at.get("offset", 0)
            else: t = self.out_time_of_src(at["src"])
            if t is None:
                print("caption skipped (its source moment was cut):", c["text"]); continue
            self.caps.append((t, t + c.get("dur", 4.0), self.card(c["text"], c.get("style")), c.get("style")))
        bub = sorted((c for c in self.caps if c[3] in ("bubble", "thought")), key=lambda c: c[0])
        for a, b in zip(bub, bub[1:]):                      # one speech bubble at a time
            if b[0] < a[1]:
                self.caps[self.caps.index(a)] = (a[0], b[0], a[2], a[3])
        k = self.W / 478
        im = Image.new("RGBA", (int(120 * k), int(24 * k)), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((int(6 * k), int(4 * k)), self.tag_text, font=font(int(13 * k)), fill=(255, 255, 255, 235))
        self.tag = np.asarray(im).astype(np.float32)

    def bubble(self, text, thought=False):
        """Speech bubble for the guest's side: white, outlined, tail pointing down at her head."""
        k = self.W / 478; size = int(19 * k); f = font(size)
        maxw = int(((self.seam_guest or self.seam) - 30 * k)); probe = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
        lines, cur = [], ""
        for w in text.split():
            t = (cur + " " + w).strip()
            if probe.textlength(t, font=f) > maxw - 24 * k and cur: lines.append(cur); cur = w
            else: cur = t
        lines.append(cur)
        lh = int(size * 1.25); pad = int(12 * k); tail = int(16 * k) if not thought else int(30 * k)
        tw = int(max(probe.textlength(l, font=f) for l in lines)); w, h = tw + 2 * pad, lh * len(lines) + 2 * pad
        im = Image.new("RGBA", (w, h + tail), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
        tx = int(w * 0.30)
        if thought:      # cloud: scalloped outline from overlapping circles, then three dots trailing down to her head
            r = int(12 * k); ink, fillc = (20, 20, 20, 255), (255, 255, 255, 245)
            pts = [(x, 2 + r // 2) for x in range(r, w - r, r)] + [(x, h - 3 - r // 2) for x in range(r, w - r, r)] + [(r // 2 + 2, y) for y in range(r, h - r, r)] + [(w - 3 - r // 2, y) for y in range(r, h - r, r)]
            for layer in (ink, fillc):
                grow = 2 if layer == ink else 0
                for (cx, cy) in pts:
                    dr.ellipse((cx - r // 2 - grow, cy - r // 2 - grow, cx + r // 2 + grow, cy + r // 2 + grow), fill=layer)
                if layer == ink:
                    dr.rounded_rectangle((r // 2, r // 2, w - r // 2, h - r // 2), 10 * k, fill=ink)
                else:
                    dr.rounded_rectangle((r // 2 + 2, r // 2 + 2, w - r // 2 - 2, h - r // 2 - 2), 10 * k, fill=fillc)
            for j, (dx, rr) in enumerate([(0, 6), (-6, 4), (-11, 2.5)]):
                cx, cy = tx + dx * k, h + 4 * k + j * 10 * k
                dr.ellipse((cx - rr * k - 1, cy - rr * k - 1, cx + rr * k + 1, cy + rr * k + 1), fill=(20, 20, 20, 255))
                dr.ellipse((cx - rr * k + 1, cy - rr * k + 1, cx + rr * k - 1, cy + rr * k - 1), fill=(255, 255, 255, 255))
            for i, ln in enumerate(lines):
                dr.text((pad, pad + i * lh), ln, font=f, fill=(20, 20, 20, 255))
            return np.asarray(im).astype(np.float32)
        dr.rounded_rectangle((0, 0, w - 1, h - 1), 16 * k, fill=(255, 255, 255, 245), outline=(20, 20, 20, 255), width=max(2, int(2.5 * k)))
        dr.polygon([(tx, h - 3), (tx + 22 * k, h - 3), (tx + 4 * k, h + tail - 1)], fill=(255, 255, 255, 245), outline=(20, 20, 20, 255))
        dr.line([(tx + 2, h - 2), (tx + 22 * k - 2, h - 2)], fill=(255, 255, 255, 255), width=int(4 * k))
        for i, ln in enumerate(lines):
            dr.text((pad, pad + i * lh), ln, font=f, fill=(20, 20, 20, 255))
        return np.asarray(im).astype(np.float32)

    def card(self, text, style=None):
        if style in ("bubble", "thought"):
            return self.bubble(text, thought=style == "thought")
        k = self.W / 478
        if not self.pol.get("pop"):          # classic: black box, full-width strip
            f = font(int(30 * k)); W = self.W
            im = Image.new("RGBA", (W, int(150 * k)), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
            words, lines = text.split(), [text]
            if dr.textlength(text, font=f) > W - 40 * k:
                h = len(words) // 2; lines = [" ".join(words[:h]), " ".join(words[h:])]
            y = 75 * k - len(lines) * 20 * k
            for ln in lines:
                w = dr.textlength(ln, font=f); x = (W - w) / 2
                dr.rounded_rectangle((x - 14 * k, y - 4 * k, x + w + 14 * k, y + 38 * k), 12 * k, fill=(0, 0, 0, 170))
                dr.text((x, y), ln, font=f, fill=(255, 255, 255, 255)); y += 44 * k
            return np.asarray(im).astype(np.float32)
        # pop style: tight image, bold outlined text; "hook" is larger, "cta" is a yellow pill
        size = int({"hook": 40, "cta": 30}.get(style, 32) * k); f = font(size); W = self.W
        probe = ImageDraw.Draw(Image.new("RGBA", (4, 4)))
        words, lines = text.split(), [text]
        if probe.textlength(text, font=f) > W - 60 * k:
            h = (len(words) + 1) // 2; lines = [" ".join(words[:h]), " ".join(words[h:])]
        lh = int(size * 1.25); pad = int(18 * k)
        tw = int(max(probe.textlength(l, font=f) for l in lines)); im = Image.new("RGBA", (tw + 2 * pad, lh * len(lines) + 2 * pad), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
        if style == "cta":
            dr.rounded_rectangle((0, 0, im.width - 1, im.height - 1), im.height // 2 if len(lines) == 1 else 22 * k, fill=(255, 214, 10, 255))
            fill, stroke = (20, 20, 20, 255), None
        else:
            fill, stroke = (255, 255, 255, 255), (0, 0, 0, 255)
        for i, ln in enumerate(lines):
            w = dr.textlength(ln, font=f)
            if stroke: dr.text(((im.width - w) / 2, pad + i * lh), ln, font=f, fill=fill, stroke_width=max(2, int(size * 0.14)), stroke_fill=stroke)
            else: dr.text(((im.width - w) / 2, pad + i * lh), ln, font=f, fill=fill)
        return np.asarray(im).astype(np.float32)

    def grade(self, fr):
        """Gentle shared grade: a touch more contrast and colour, warm highlights, soft vignette."""
        if not hasattr(self, "_vig"):
            yy, xx = np.mgrid[0 : self.H, 0 : self.W].astype(np.float32)
            d = np.sqrt(((xx - self.W / 2) / (self.W / 2)) ** 2 + ((yy - self.H / 2) / (self.H / 2)) ** 2)
            self._vig = (1 - 0.16 * np.clip(d - 0.55, 0, 1) ** 1.5)[..., None]
        g = fr.mean(2, keepdims=True)
        fr = g + (fr - g) * 1.10                                  # saturation
        fr = (fr - 128) * 1.07 + 128 + np.array([4, 1, -3], np.float32)   # contrast, warm
        return fr * self._vig

    # ---------- pictures ----------
    def pose(self, entry, mouth):
        name = entry["open" if mouth else "closed"] if "closed" in entry else entry["image"]
        key = (entry["frame"], name)
        if key not in self.cache:
            head = Image.open(self.dir / self.p["heads"] / name).convert("RGB").resize((self.W - self.HW, self.H))
            frame = Image.open(self.dir / self.p["keys_src"] / f"{entry['frame']:03d}.png").convert("RGB").resize((self.W, self.H))
            # everything right of the seam comes from the SAME source frame as the head, so nothing mismatches
            self.cache[key] = np.concatenate([np.asarray(frame)[:, self.seam : self.HW], np.asarray(head)], axis=1).astype(np.float32)
        return self.cache[key]

    def right_image(self, t, kind, mouth):
        poses = self.p["poses"]
        if kind == "voice":
            every, fade, pool = poses.get("talk_every", 3.5), 0.25, poses["talk"]
        else:
            every, fade, pool, mouth = poses.get("calm_every", 25.0), 2.0, poses.get("calm") or poses["talk"], 0
        b = int(t // every); r = t - b * every
        img = self.pose(pool[b % len(pool)], mouth)
        if r < fade and b > 0:
            w = r / fade
            return self.pose(pool[(b - 1) % len(pool)], mouth) * (1 - w) + img * w
        return img

    def frames(self, f_from, f_to):
        """Yield finished frames (uint8, source size) for output frames [f_from, f_to)."""
        W, H, HW, fps = self.W, self.H, self.HW, self.fps
        full = self.p.get("full_frames") or []
        last = np.zeros((H, W, 3), np.uint8)
        for s, f0 in zip(self.segs, self.starts):
            a, b = max(f_from, f0), min(f_to, f0 + s["n"])
            if a >= b:
                continue
            skip = a - f0
            dec = subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-ss", str(s["src"] + skip / fps), "-i", str(self.src), "-frames:v", str(b - a),
                                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            for fi in range(a, b):
                buf = dec.stdout.read(W * H * 3)
                fr = np.frombuffer(buf, np.uint8).reshape(H, W, 3).copy() if len(buf) == W * H * 3 else last.copy()
                last = fr
                t_out, t_src = fi / fps, s["src"] + (fi - f0) / fps
                img = self.right_image(t_out, s["kind"], self.mouth[fi])
                whole = s["kind"] == "clip" and any(x <= t_src <= y for x, y in full)
                seam = self.seam
                gf = s["kind"] == "clip" and not whole and any(x <= t_out < y for x, y in self.guest_full)
                af = not whole and any(x <= t_out < y for x, y in self.anime_full)
                if gf:     # guest full screen: a tighter crop of her side, scaled up
                    gh = int(self.gf_w * H / W); y0 = min(self.gf_y, H - gh)
                    fr = np.asarray(Image.fromarray(fr[y0 : y0 + gh, : self.gf_w]).resize((W, H), Image.LANCZOS)).copy()
                elif af:   # presenter full screen: the right panel scaled to the full width, top-anchored on the head
                    pw = W - seam; k = W / pw
                    big = np.asarray(Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).resize((W, int(H * k)), Image.LANCZOS))
                    oy = int(H * k * 0.03); fr = big[oy : oy + H].copy()
                elif not whole:
                    if s["kind"] == "clip" and self.seam_guest:
                        seam = self.seam_guest          # guest speaking: widen the real side, crop the still anime side
                        F = self.feather if self.soft else 0
                        left = Image.fromarray(fr[:, :HW]).resize((seam + F, int(H * (seam + F) / HW)), Image.LANCZOS).crop((0, self.guest_crop_y, seam + F, self.guest_crop_y + H))
                        fr[:, :seam + F] = np.asarray(left)
                        off = (HW - self.seam) + self.head_crop_x
                        fr[:, seam + F:] = img[:, off + F : off + (W - seam)].astype(np.uint8)
                        if F:       # cross-fade the two pictures over 2F pixels around the seam
                            t = np.linspace(0, 1, 2 * F)[None, :, None]; t = t * t * (3 - 2 * t)
                            a0 = seam - F
                            fr[:, a0 : seam + F] = (fr[:, a0 : seam + F] * (1 - t) + img[:, off - F : off + F] * t).astype(np.uint8)
                    else:
                        fr[:, seam:] = np.clip(img, 0, 255).astype(np.uint8)
                fr = fr.astype(np.float32)
                for p0, pd, ps in self.punches:
                    if not whole and not af and not gf and p0 <= t_out <= p0 + pd and s["kind"] == "voice":
                        e = math.sin(math.pi * (t_out - p0) / pd) ** 0.7          # in and back out
                        sc = 1 + (ps - 1) * e; pw = W - seam
                        panel = Image.fromarray(np.clip(fr[:, seam:], 0, 255).astype(np.uint8))
                        big = np.asarray(panel.resize((int(pw * sc), int(H * sc)), Image.BILINEAR))
                        ox = int((big.shape[1] - pw) * 0.5); oy = int(H * 0.22 * (sc - 1))   # anchor near the face
                        fr[:, seam:] = big[oy : oy + H, ox : ox + pw]
                if self.pol.get("grade"):
                    fr = self.grade(fr)
                for c0, c1, card, style in self.caps:
                    if c0 <= t_out <= c1:
                        al = max(min(1, (t_out - c0) / 0.25, (c1 - t_out) / 0.25), 0)
                        if style in ("bubble", "thought"):
                            if whole or s["kind"] != "clip": continue
                            h, w = card.shape[:2]; x0, y0 = int(8 * self.W / 478), int(H * 0.045)
                            r = min((t_out - c0) / 0.2, 1.0); dy = int((1 - r) * 12)
                            alpha = card[..., 3:4] / 255 * al; ye = min(y0 + dy + h, H)
                            sub = fr[y0 + dy : ye, x0 : x0 + w]; cc = card[: sub.shape[0], : sub.shape[1]]; alpha = alpha[: sub.shape[0], : sub.shape[1]]
                            sub[:] = sub * (1 - alpha) + cc[..., :3] * alpha
                            continue
                        if self.pol.get("pop"):
                            r = min((t_out - c0) / 0.28, 1.0); sc = 1 + 0.5 * ((r - 1) ** 3 + (r - 1) ** 2) * 1.7 if r < 1 else 1.0   # overshoot, settle
                            sc = max(sc, 0.3); img = Image.fromarray(card.astype(np.uint8))
                            if abs(sc - 1) > 0.01: img = img.resize((max(2, int(img.width * sc)), max(2, int(img.height * sc))), Image.BILINEAR)
                            c = np.asarray(img).astype(np.float32); h, w = c.shape[:2]
                            cy = int(H * (0.14 if style == "hook" else 0.80)); x0, y0 = (W - w) // 2, cy - h // 2
                            xs0, ys0 = max(x0, 0), max(y0, 0); xe, ye = min(x0 + w, W), min(y0 + h, H)
                            c = c[ys0 - y0 : ye - y0, xs0 - x0 : xe - x0]
                            alpha = c[..., 3:4] / 255 * al
                            fr[ys0:ye, xs0:xe] = fr[ys0:ye, xs0:xe] * (1 - alpha) + c[..., :3] * alpha
                            continue
                        y = int(H * 0.765); h, w = card.shape[:2]
                        alpha = card[..., 3:4] / 255 * al
                        fr[y : y + h, :w] = fr[y : y + h, :w] * (1 - alpha) + card[..., :3] * alpha
                if af:
                    th, tw = self.tag.shape[:2]
                    sub = fr[6 : 6 + th, 6 : 6 + tw]
                    alpha = self.tag[: sub.shape[0], : sub.shape[1], 3:4] / 255 * 0.9
                    sub[:] = sub * (1 - alpha) + self.tag[: sub.shape[0], : sub.shape[1], :3] * alpha
                elif not whole and not gf:
                    th, tw = self.tag.shape[:2]
                    sub = fr[6 : 6 + th, seam + 6 : seam + 6 + tw]
                    alpha = self.tag[: sub.shape[0], : sub.shape[1], 3:4] / 255 * 0.9
                    sub[:] = sub * (1 - alpha) + self.tag[: sub.shape[0], : sub.shape[1], :3] * alpha
                    if self.soft:                          # faint soft shadow so the halves still read as two panels
                        g = np.exp(-(np.arange(-24, 25) / 12.0) ** 2)[None, :, None] * 0.22
                        fr[:, seam - 24 : seam + 25] *= (1 - g)
                    else:
                        fr[:, seam - 2 : seam + 2] = 255   # the seam goes on last
                yield np.clip(fr, 0, 255).astype(np.uint8)
            dec.stdout.close(); dec.wait()


def encode(plan, f_from, f_to, out):
    o = plan.p.get("output", {"width": 1080, "height": 1920})
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{plan.W}x{plan.H}", "-r", str(plan.fps), "-i", "-",
                            "-vf", f"scale={o['width']}:{o['height']}:flags=lanczos", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out)], stdin=subprocess.PIPE)
    n = 0
    for fr in plan.frames(f_from, f_to):
        enc.stdin.write(fr.tobytes()); n += 1
    enc.stdin.close(); enc.wait()
    return n


def write_wav(path, x):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes((x * 32767).astype(np.int16).tobytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan"); ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=float, default=40.0, help="seconds per batch")
    ap.add_argument("--work", help="folder for batches (default: <out>.work)")
    ap.add_argument("--only", nargs=2, type=float, metavar=("START", "END"), help="render just this stretch of the output")
    ap.add_argument("--fresh", action="store_true", help="re-render batches that already exist")
    a = ap.parse_args()
    plan = Plan(a.plan)
    fps = plan.fps
    print(f"{len(plan.segs)} segments, {plan.total / fps:.1f} s")
    work = pathlib.Path(a.work or a.out + ".work"); work.mkdir(parents=True, exist_ok=True)
    f0, f1 = (int(a.only[0] * fps), min(plan.total, int(a.only[1] * fps))) if a.only else (0, plan.total)
    step = int(a.batch * fps)
    batches = []
    for k, start in enumerate(range(f0, f1, step)):
        end = min(f1, start + step)
        path = work / (f"only_{start}_{end}.mp4" if a.only else f"b{k:03d}_{start}_{end}.mp4")
        if a.fresh or not path.exists():
            tmp = path.with_suffix(".part.mp4")
            got = encode(plan, start, end, tmp)
            if got != end - start:
                sys.exit(f"batch {k}: {got} frames, expected {end - start}")
            tmp.rename(path)
        print("batch", k, f"{start / fps:.0f}-{end / fps:.0f}s ready", flush=True)
        batches.append(path)
    spf = SR / fps
    write_wav(work / "audio.wav", plan.mix[int(f0 * spf) : int(f1 * spf)])
    cmd = ["ffmpeg", "-v", "error", "-y"]
    for b in batches:
        cmd += ["-i", str(b)]
    cmd += ["-i", str(work / "audio.wav"), "-filter_complex", "".join(f"[{i}:v]" for i in range(len(batches))) + f"concat=n={len(batches)}:v=1:a=0[v]",
            "-map", "[v]", "-map", f"{len(batches)}:a", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", a.out]
    subprocess.run(cmd, check=True)
    count = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", a.out], capture_output=True, text=True).stdout.strip()
    print(f"wrote {a.out}: {count} frames (expected {f1 - f0})")
