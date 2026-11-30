#!/usr/bin/env python3
"""Render the split-frame video from plan.json. Local and free: ffmpeg + numpy + Pillow.

  python render_split.py plan.json --out final.mp4                 # whole video, in 40 s batches
  python render_split.py plan.json --out preview.mp4 --only 50 62  # a quick look at one stretch

What it draws
  left   the real footage (the guest),
  right  the presenter's real body with the anime head; while a "voice" segment plays, the pose changes
         every few seconds and the mouth flips open/closed with the generated voice; while a "clip"
         (guest) segment plays, a calm pose holds still, the seam moves right and the guest gets more room,
  seam   a white line drawn last, so it never shakes; a small tag (default "AI animation") sits beside it.

Why batches: a long render that dies loses everything. Batches are video-only and are joined with the
ffmpeg concat FILTER (re-encode). Stream-copy concat dropped one frame per join and drifted the lips.

plan.json keys (paths are relative to the plan file):
  source, fps, keys_src, heads, output{width,height}
  layout{seam_x, seam_x_guest, guest_crop_y, head_crop_x, tag}   values < 1 are fractions, else pixels
  poses{talk:[{frame, closed, open}], calm:[{frame, image}], talk_every, calm_every}
  segments:[{kind:"voice", wav, src, gap} | {kind:"clip", start, end}]
  captions:[{text, dur, at:{out: s} | {src: s} | {end: -s} | {segment: i, offset: s}}]
  full_frames:[[src_start, src_end]]     stretches of a clip shown as the whole real frame
  music:{wav, from_segment, volume, fade_in, fade_out}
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
        self.build_segments()
        self.build_captions()
        self.cache = {}

    # ---------- timeline + audio ----------
    def build_segments(self):
        fps, src_audio = self.fps, audio(self.src)
        spf = SR / fps
        clips = [s for s in self.p["segments"] if s["kind"] == "clip"]
        guest_level = speech_rms(np.concatenate([src_audio[int(s["start"] * SR) : int(s["end"] * SR)] for s in clips])) if clips else None
        self.segs = []
        for s in self.p["segments"]:
            if s["kind"] == "clip":
                start = round(s["start"] * fps) / fps
                n = int(round((s["end"] - start) * fps))
                a = src_audio[int(start * SR) : int(start * SR) + int(round(n * spf))]
                a = np.pad(a, (0, int(round(n * spf)) - len(a)))
                self.segs.append({"kind": "clip", "src": start, "n": n, "audio": a.copy()})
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
            self.caps.append((t, t + c.get("dur", 4.0), self.card(c["text"])))
        k = self.W / 478
        im = Image.new("RGBA", (int(120 * k), int(24 * k)), (0, 0, 0, 0))
        ImageDraw.Draw(im).text((int(6 * k), int(4 * k)), self.tag_text, font=font(int(13 * k)), fill=(255, 255, 255, 235))
        self.tag = np.asarray(im).astype(np.float32)

    def card(self, text):
        k = self.W / 478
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
                if not whole:
                    if s["kind"] == "clip" and self.seam_guest:
                        seam = self.seam_guest          # guest speaking: widen the real side, crop the still anime side
                        left = Image.fromarray(fr[:, :HW]).resize((seam, int(H * seam / HW)), Image.LANCZOS).crop((0, self.guest_crop_y, seam, self.guest_crop_y + H))
                        fr[:, :seam] = np.asarray(left)
                        off = (HW - self.seam) + self.head_crop_x
                        fr[:, seam:] = img[:, off : off + (W - seam)].astype(np.uint8)
                    else:
                        fr[:, seam:] = np.clip(img, 0, 255).astype(np.uint8)
                fr = fr.astype(np.float32)
                for c0, c1, card in self.caps:
                    if c0 <= t_out <= c1:
                        al = max(min(1, (t_out - c0) / 0.25, (c1 - t_out) / 0.25), 0)
                        y = int(H * 0.765); h, w = card.shape[:2]
                        alpha = card[..., 3:4] / 255 * al
                        fr[y : y + h, :w] = fr[y : y + h, :w] * (1 - alpha) + card[..., :3] * alpha
                if not whole:
                    th, tw = self.tag.shape[:2]
                    sub = fr[6 : 6 + th, seam + 6 : seam + 6 + tw]
                    alpha = self.tag[: sub.shape[0], : sub.shape[1], 3:4] / 255 * 0.9
                    sub[:] = sub * (1 - alpha) + self.tag[: sub.shape[0], : sub.shape[1], :3] * alpha
                    fr[:, seam - 2 : seam + 2] = 255       # the seam goes on last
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
