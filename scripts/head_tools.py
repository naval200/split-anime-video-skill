#!/usr/bin/env python3
"""Head-only compositing and talking-mouth sprites.

composite  Keep ONLY the anime head from an image model's output. Everything from the neck down
           comes from the real photo, so invented arms and floating hands can never reach the video.
    python head_tools.py composite --gen raw/A3.png --src keys_src/003.png --out heads/C3.png

mouth      Ask Gemini for the same head with the mouth open (or closed), align it to the original,
           and paste back ONLY a filled mouth ellipse. Eyes, hair and beard never change between
           the two sprites, so flipping them reads as talking.
    python head_tools.py mouth --base heads/C2.png --out heads/C2_open.png --state open
    python head_tools.py mouth --base heads/C3.png --out heads/C3_closed.png --state close

sheet      Contact sheet of every composite, or a looping GIF of the closed/open pairs.
    python head_tools.py sheet --heads heads --out heads_sheet.png
    python head_tools.py sheet --heads heads --out talk.gif --pairs

Images are the presenter's half of the frame (for a 478x850 frame: 239x850). Sizes in this file
are fractions tuned on that size and scale with the image height.
"""
import argparse, pathlib, re

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CUT = 0.465        # neck line as a fraction of the height: above = generated head, below = real photo
HEAD = 0.494       # bottom of the head box that is sent for mouth edits


def half_of(src, w, h, side):
    s = Image.open(src).convert("RGB")
    if s.width > w * 1.5:   # a full frame was given: take the presenter's half
        s = s.crop((s.width - s.width // 2, 0, s.width, s.height)) if side == "right" else s.crop((0, 0, s.width // 2, s.height))
    return s.resize((w, h)) if s.size != (w, h) else s


def composite(gen, src, out, cut=CUT, mask_left=0, side="right"):
    g0, s0 = Image.open(gen), Image.open(src)
    full_frame = s0.width / s0.height > 1.5 * g0.width / g0.height     # src is the whole frame, gen is one half
    w, h = (s0.width // 2 if full_frame else s0.width), s0.height
    s = half_of(src, w, h, side)
    g = np.asarray(Image.open(gen).convert("RGB").resize((w, h)), np.float32)
    s = np.asarray(s, np.float32)
    cut_y, feather = int(h * cut), max(8, int(h * 0.028))
    m = np.zeros((h, w), np.float32)
    m[: cut_y - feather] = 1
    m[cut_y - feather : cut_y] = np.linspace(1, 0, feather)[:, None]
    if mask_left:           # a hand drawn beside the head: keep the real pixels there
        m[:, :mask_left] = 0
    m = np.asarray(Image.fromarray((m * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(3)), np.float32)[..., None] / 255
    Image.fromarray((g * m + s * (1 - m)).astype("uint8")).save(out)


OPEN = ("This is an anime character. Redraw this exact image with only one change: the mouth is clearly open mid-word, as if talking "
        "(an open mouth showing the top teeth and a bit of tongue). Change nothing else at all: same face, eyes, eyebrows, hair, beard, "
        "no headphones on the head, background, framing and size. No text.")
CLOSE = ("This is an anime character. Redraw this exact image with only one change: the mouth is closed, lips together in a relaxed slight smile, "
         "as between two words while talking. Change nothing else at all: same face, eyes, eyebrows, hair, beard, no headphones on the head, "
         "background, framing and size. No text.")


def mouth(base, out, state="open", variant=None, center=None):
    full = np.asarray(Image.open(base).convert("RGB"), np.float32)
    h, w = full.shape[:2]
    k = h / 850.0
    px = lambda v: int(round(v * k))
    head_h = int(h * HEAD)
    b = full[:head_h]
    if variant:             # reuse an earlier model output instead of paying again
        v = Image.open(variant).convert("RGB")
    else:
        from common import gemini_image
        v = gemini_image(OPEN if state == "open" else CLOSE, [Image.fromarray(b.astype("uint8")).resize((w * 2, head_h * 2), Image.LANCZOS)])
        if v is None:
            raise SystemExit("no image returned")
        v.save(str(out).replace(".png", "_raw.png"))
    o = np.asarray(v.resize((w, head_h)), np.float32)
    # the model shifts the picture by a few pixels: align on the face before comparing
    ay0, ay1, ax0, ax1 = px(120), px(380), px(40), w - px(9)
    r = px(10)
    best = min(((np.abs(np.roll(np.roll(o, dy, 0), dx, 1)[ay0:ay1, ax0:ax1] - b[ay0:ay1, ax0:ax1]).mean(), dx, dy)
                for dy in range(-r, r + 1) for dx in range(-r, r + 1)))
    o = np.roll(np.roll(o, best[2], 0), best[1], 1)
    d = np.asarray(Image.fromarray(np.abs(o - b).mean(2).astype("uint8")).filter(ImageFilter.GaussianBlur(2)), np.float32)
    if center:
        cx, cy = map(int, center.split(","))
    else:
        # mouth = biggest change in the lower face, away from the edges and the neck
        y0, y1, x0, x1 = px(250), px(375), px(70), w - px(29)
        win = np.zeros_like(d)
        win[y0:y1, x0:x1] = d[y0:y1, x0:x1]
        sm = np.asarray(Image.fromarray(np.clip(win, 0, 255).astype("uint8")).filter(ImageFilter.BoxBlur(px(12))), np.float32)
        sm *= np.clip((np.arange(head_h) - y0) / px(60), 0.2, 1.0)[:, None]    # the model often redraws the eyes too: favour lower rows
        cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    ry, rx = px(30), px(42)
    ys, xs = np.nonzero((d > 25)[max(cy - ry, 0) : cy + ry, max(cx - rx, 0) : cx + rx])
    if len(xs) == 0:
        raise SystemExit("no change found near the mouth: the model returned the same image")
    bx0, bx1 = xs.min() + max(cx - rx, 0), xs.max() + max(cx - rx, 0)
    by0, by1 = ys.min() + max(cy - ry, 0), ys.max() + max(cy - ry, 0)
    pad = px(8)
    mk = Image.new("L", (w, head_h), 0)
    ImageDraw.Draw(mk).ellipse((bx0 - pad, by0 - pad, bx1 + pad, by1 + pad), 255)   # filled, so the old mouth cannot ghost through
    al = np.asarray(mk.filter(ImageFilter.GaussianBlur(px(5))), np.float32)[..., None] / 255
    new = full.copy()
    new[:head_h] = b * (1 - al) + o * al
    Image.fromarray(new.astype("uint8")).save(out)
    print(f"mouth at {cx},{cy}  shift {best[1]},{best[2]}  ->  {out}   (look at it; pass --center x,y if it picked the wrong spot)")


def find_pairs(heads):
    """Return {frame: (closed_path, open_path)} from files named C<n>.png + C<n>_open.png / C<n>_closed.png."""
    heads = pathlib.Path(heads)
    pairs = {}
    for f in sorted(heads.glob("C*.png")):
        m = re.fullmatch(r"C(\d+)\.png", f.name)
        if not m:
            continue
        n = int(m.group(1))
        if (heads / f"C{n}_open.png").exists():
            pairs[n] = (f, heads / f"C{n}_open.png")
        elif (heads / f"C{n}_closed.png").exists():
            pairs[n] = (heads / f"C{n}_closed.png", f)
    return pairs


def sheet(heads, out, pairs=False):
    heads = pathlib.Path(heads)
    if pairs:
        pr = find_pairs(heads)
        if not pr:
            raise SystemExit("no closed/open pairs found")
        def row(idx):
            ims = [Image.open(p[idx]).convert("RGB") for p in pr.values()]
            hh = int(ims[0].height * HEAD)
            s = Image.new("RGB", (len(ims) * 164, 200), "white")
            for k, im in enumerate(ims):
                s.paste(im.crop((0, int(hh * 0.4), im.width, hh)).resize((160, int(160 * (hh * 0.6) / im.width))), (k * 164, 4))
            return s
        a, b = row(0), row(1)
        seq = [a, b, a, b, b, a, a, b, a, b, a, a]
        a.save(out, save_all=True, append_images=seq[1:], duration=130, loop=0)
    else:
        files = sorted((f for f in heads.glob("C*.png") if re.fullmatch(r"C\d+\.png", f.name)), key=lambda f: int(f.stem[1:]))
        s = Image.new("RGB", (len(files) * 124, 450), "white")
        for k, f in enumerate(files):
            im = Image.open(f).convert("RGB")
            s.paste(im.resize((120, int(120 * im.height / im.width))), (k * 124, 20))
            ImageDraw.Draw(s).text((k * 124 + 4, 4), f.stem, fill="black")
        s.save(out)
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("composite")
    c.add_argument("--gen", required=True); c.add_argument("--src", required=True); c.add_argument("--out", required=True)
    c.add_argument("--cut", type=float, default=CUT); c.add_argument("--mask-left", type=int, default=0)
    c.add_argument("--side", choices=["right", "left"], default="right")
    m = sp.add_parser("mouth")
    m.add_argument("--base", required=True); m.add_argument("--out", required=True)
    m.add_argument("--state", choices=["open", "close"], default="open")
    m.add_argument("--variant", help="an earlier open/closed model output to reuse (no API call)")
    m.add_argument("--center", help="x,y of the mouth if detection picks the wrong spot")
    s = sp.add_parser("sheet")
    s.add_argument("--heads", required=True); s.add_argument("--out", required=True); s.add_argument("--pairs", action="store_true")
    a = ap.parse_args()
    if a.cmd == "composite":
        composite(a.gen, a.src, a.out, a.cut, a.mask_left, a.side)
    elif a.cmd == "mouth":
        mouth(a.base, a.out, a.state, a.variant, a.center)
    else:
        sheet(a.heads, a.out, a.pairs)
