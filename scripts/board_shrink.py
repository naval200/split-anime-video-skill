#!/usr/bin/env python3
"""Full-screen 'big board -> small board' animation (silent, 1080x1920) for the Halfchess split-anime video.

    python board_shrink.py --fen "<8x8 FEN>" --keep-files e-h --out board_shrink.mp4 [--still 6.0 still.png]
    Optional: --sky sky.mp4  background clip, --pieces <dir with wk.png ... bp.png>, --top "text", --bottom "text"

Timeline (7.5 s): full 8x8 board holds, the files that are not needed dim, they collapse, and the kept files
grow into the small board. The result is overlaid on the main render with overlay_insert.py.
"""
import argparse, math, pathlib, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFilter, ImageFont
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from render_split import font

W, H, FPS, T = 1080, 1920, 30, 7.5
ease = lambda x: (lambda c: c * c * (3 - 2 * c))(max(0.0, min(1.0, x)))


def parse(fen):
    rows = fen.split()[0].split("/"); B = {}
    for r, row in enumerate(rows):
        f = 0
        for ch in row:
            if ch.isdigit(): f += int(ch)
            else: B[(f, r)] = ch; f += 1          # r = 0 is the top rank
    return B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fen", required=True); ap.add_argument("--keep-files", default="e-h")
    ap.add_argument("--out", required=True); ap.add_argument("--still", nargs=2, metavar=("T", "PNG"))
    ap.add_argument("--style", choices=["flat", "3d"], default="flat", help="3d = the app's classic pocket-depth board + 3D pieces (needs Chrome, see render3d.py)")
    ap.add_argument("--sky"); ap.add_argument("--pieces", default="/Users/navalsaini/hf/halfchess/app/src/chess-board/assets")
    ap.add_argument("--top1", default="A real game position"); ap.add_argument("--top2", default="Keep only the key squares")
    ap.add_argument("--top3", default="Same puzzle, smaller board")
    a = ap.parse_args()
    k0, k1 = ("abcdefgh".index(a.keep_files[0]), "abcdefgh".index(a.keep_files[-1]))
    B = parse(a.fen); NF = 8
    S0 = 118
    pcs = {}
    def piece(p, size):
        key = (p, size)
        if key not in pcs:
            im = Image.open(f"{a.pieces}/{'w' if p.isupper() else 'b'}{p.lower()}.png").convert("RGBA")
            im = im.resize((size, size), Image.LANCZOS)
            sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); sh.putalpha(im.getchannel("A").point(lambda v: int(v * 0.35)))
            out = Image.new("RGBA", (size + 12, size + 12), (0, 0, 0, 0))
            out.alpha_composite(sh.filter(ImageFilter.GaussianBlur(4)), (6, 10)); out.alpha_composite(im, (6, 6)); pcs[key] = out
        return pcs[key]

    if a.style == "3d":
        sys.path.insert(0, "/Users/navalsaini/marketing/projects/halfchess/templates/mate-puzzle")
        import render3d
        t3 = pathlib.Path(tempfile.mkdtemp())
        st = {(f, 7 - r): p for (f, r), p in B.items()}
        keep = {k: v for k, v in st.items() if k0 <= k[0] <= k1}; small = {(k[0] - k0, k[1]): v for k, v in keep.items()}
        nk = k1 - k0 + 1; CB = int(round(S0 * 1.30))
        render3d.render3d(st, 8, 8, S0, "classic", str(t3 / "A.png")); render3d.render3d(keep, 8, 8, S0, "classic", str(t3 / "A2.png"))
        render3d.render3d(small, nk, 8, CB, "classic", str(t3 / "B.png"))
        IA, IA2, IB = (Image.open(t3 / n).convert("RGBA") for n in ("A.png", "A2.png", "B.png"))
        xs_cut = 60 + k0 * S0                       # left edge of the kept files inside A2 (pixels)

    def board3d(im, t):
        collapse = ease((t - 3.3) / 1.2); dimv = ease((t - 2.5) / 0.6) * (1 - collapse); gone = ease((t - 2.5) / 0.7)
        yface = 400 + 120 * collapse; g = 1 + (CB / S0 - 1) * collapse
        if collapse <= 0:
            base = Image.blend(IA, IA2, gone) if gone > 0 else IA
            if dimv > 0:
                shade = Image.new("RGBA", base.size, (0, 0, 0, 0)); ImageDraw.Draw(shade).rectangle((60, 120, xs_cut, 120 + int(8 * S0 * 0.903)), fill=(0, 0, 0, int(150 * dimv)))
                base = Image.alpha_composite(base, shade)
            im.alpha_composite(base, ((W - base.width) // 2, int(yface - 120))); return
        left = IA2.crop((0, 0, xs_cut, IA2.height)); right = IA2.crop((xs_cut, 0, IA2.width, IA2.height))
        wl = int(left.width * g * (1 - collapse)); rw, rh = int(right.width * g), int(right.height * g)
        right = right.resize((rw, rh), Image.LANCZOS)
        total = wl + rw; xl = (W - total) // 2
        if wl > 2: im.alpha_composite(left.resize((wl, rh), Image.LANCZOS), (xl, int(yface - 120 * g)))
        xr = xl + wl
        fade = ease((t - 4.5) / 0.35)
        if fade > 0:
            right.putalpha(right.getchannel("A").point(lambda v: int(v * (1 - fade))))
        im.alpha_composite(right, (xr, int(yface - 120 * g)))
        if fade > 0:
            b = IB.copy(); b.putalpha(b.getchannel("A").point(lambda v: int(v * fade)))
            im.alpha_composite(b, (xr - 60, int(yface - 120)))

    def frame(t):
        im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        if a.style == "3d":
            board3d(im, t)
        else:
            flat(im, d, t)
        return finish(im, d, t)

    def flat(im, d, t):
        collapse = ease((t - 3.3) / 1.3)              # 0 -> 1: removed files squeeze away
        dim = ease((t - 2.5) / 0.6) * (1 - collapse)  # removed files darken before leaving
        grow = 1 + 0.30 * collapse
        S = S0 * grow
        widths = [S * (1 - collapse) if not (k0 <= f <= k1) else S for f in range(NF)]
        total = sum(widths); x = (W - total) / 2; y0 = 330 + (1 - collapse) * 40
        xs = []
        for f in range(NF):
            xs.append(x); x += widths[f]
        d.rounded_rectangle((xs[0] - 18, y0 - 18, xs[0] + total + 18, y0 + 8 * S + 18), 26, fill=(255, 255, 255, 60))
        for f in range(NF):
            if widths[f] < 1: continue
            removed = not (k0 <= f <= k1)
            for r in range(8):
                lt = (f + r) % 2 == 1
                col = (255, 255, 255, 150) if lt else (196, 214, 240, 105)
                if removed and dim: col = (int(col[0] * (1 - 0.6 * dim)), int(col[1] * (1 - 0.6 * dim)), int(col[2] * (1 - 0.6 * dim)), col[3])
                d.rectangle((xs[f], y0 + r * S, xs[f] + widths[f], y0 + (r + 1) * S), fill=col)
        for (f, r), p in B.items():
            removed = not (k0 <= f <= k1)
            al = 1.0 if not removed else max(0.0, 1 - dim * 1.4) * (1 - collapse)
            if al <= 0.02 or widths[f] < S * 0.5 and removed: continue
            sz = int(S * 0.92); pi = piece(p, sz)
            if al < 1: pi = pi.copy(); pi.putalpha(pi.getchannel("A").point(lambda v: int(v * al)))
            im.alpha_composite(pi, (int(xs[f] + (widths[f] - sz) / 2) - 6, int(y0 + r * S + (S - sz) / 2) - 6))

    def finish(im, d, t):
        # top line: changes with the stage, cross-faded
        for text, c0, c1 in ((a.top1, 0.0, 2.6), (a.top2, 2.5, 4.9), (a.top3, 4.8, 99)):
            al = max(0.0, min(1.0, (t - c0) / 0.35, (c1 - t) / 0.35 if c1 < 99 else 1))
            if al <= 0: continue
            f = font(64); tw = d.textlength(text, font=f)
            lay = Image.new("RGBA", (W, 160), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
            ld.text(((W - tw) / 2, 40), text, font=f, fill=(255, 255, 255, int(255 * al)), stroke_width=5, stroke_fill=(20, 30, 60, int(220 * al)))
            im.alpha_composite(lay, (0, 150))
        fin = min(1, t / 0.4, (T - t) / 0.4); 
        if fin < 1: im.putalpha(im.getchannel("A").point(lambda v: int(v * max(fin, 0))))
        return im

    if a.still:
        bg = Image.new("RGBA", (W, H), (60, 90, 140, 255)); bg.alpha_composite(frame(float(a.still[0]))); bg.convert("RGB").save(a.still[1]); return
    tmp = pathlib.Path(tempfile.mkdtemp())
    for i in range(int(T * FPS)): frame(i / FPS).save(tmp / f"{i:05d}.png", compress_level=1)
    sky = ["-stream_loop", "-1", "-i", a.sky] if a.sky else ["-f", "lavfi", "-i", f"color=c=0x3c5a8c:s={W}x{H}:r={FPS}"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", *sky, "-framerate", str(FPS), "-i", str(tmp / "%05d.png"), "-filter_complex",
                    f"[0:v]scale=-2:{H},crop={W}:{H},fps={FPS},eq=brightness=-0.03:saturation=1.1[b];[b][1:v]overlay=0:0:shortest=1,format=yuv420p[v]",
                    "-map", "[v]", "-t", str(T), "-c:v", "libx264", "-crf", "18", a.out], check=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
