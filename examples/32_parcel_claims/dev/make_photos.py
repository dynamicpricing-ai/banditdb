"""
For maintainers: draw the parcel photos in images/ (synthetic, rendered in code, seeded).

    python dev/make_photos.py

30 photos, 10 per damage level, matching world.py's image_ref names:
    images/none_00.jpg ... none_09.jpg     intact box
    images/minor_00.jpg ... minor_09.jpg   dented corner, scuffs
    images/major_00.jpg ... major_09.jpg   crushed top, torn side, water stain
Lost parcels have no photo. Each claim's photo shows its true damage, so the photo is the
clue when the email's description is off.
"""
from __future__ import annotations

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "images")
W, H = 640, 480
N_PER_LEVEL = 10


def _floor(rng):
    """Wooden floor or doormat-grey concrete, with soft light from the top left."""
    img = np.zeros((H, W, 3))
    y, x = np.mgrid[0:H, 0:W]
    if rng.random() < 0.6:                                     # wood planks
        base = np.array([150, 110, 75]) * rng.uniform(0.8, 1.1)
        yy = y + 0.04 * x                                       # planks run slightly diagonal
        plank = yy // 64
        tone = 1 + 0.08 * np.sin(plank * 2.3)[..., None]
        grain = 1 + 0.035 * np.sin(x / 7.0 + 2.5 * np.sin(yy / 23 + plank * 5))[..., None]
        img = base * tone * grain * (1 + 0.02 * rng.standard_normal((H, W, 1)))
        img[(yy % 64) < 2] *= 0.7                               # plank gaps
    else:                                                      # concrete
        base = np.array([150, 148, 142]) * rng.uniform(0.85, 1.1)
        img = base * (1 + 0.06 * rng.standard_normal((H, W, 1)))
    light = 1.1 - 0.35 * (x / W * 0.4 + y / H * 0.6)
    return np.clip(img * light[..., None], 0, 255)


def _dent(u, v, cu, cv, r, depth):
    """A smooth dent centred at (cu, cv) in face coordinates 0..1."""
    return depth * np.exp(-((u - cu) ** 2 + (v - cv) ** 2) / (2 * r ** 2))


def _face(draw, corners, color, rng, n=16, warp=None, shade=1.0, crease=0.0):
    """Draw a quad face as an n x n mesh. `warp(u, v)` returns a screen offset (dx, dy);
    brightness follows the slope of the warp, so dents catch light and shadow."""
    a, b, c, d = (np.array(p, float) for p in corners)      # top-left, top-right, bottom-right, bottom-left
    us = np.linspace(0, 1, n + 1)
    P = np.zeros((n + 1, n + 1, 2))
    S = np.zeros((n + 1, n + 1))
    for i, v in enumerate(us):
        for j, u in enumerate(us):
            p = (1 - u) * (1 - v) * a + u * (1 - v) * b + u * v * c + (1 - u) * v * d
            if warp is not None:
                off = warp(u, v)
                p = p + off
                S[i, j] = off[1] * 0.012 - off[0] * 0.006     # pushed in -> darker
            P[i, j] = p
    for i in range(n):
        for j in range(n):
            slope = S[i + 1, j + 1] - S[i, j]
            k = shade * (1 - 2.2 * slope) * (1 + 0.006 * rng.standard_normal())
            if crease:                                       # folds: darker where the dent is steep
                k *= 1 - crease * min(1.0, abs(slope) * 25)
            col = tuple(int(np.clip(ch * k, 0, 255)) for ch in color)
            quad = [tuple(P[i, j]), tuple(P[i, j + 1]), tuple(P[i + 1, j + 1]), tuple(P[i + 1, j])]
            draw.polygon(quad, fill=col, outline=col)
    return P


def _on(P, u, v):
    """Screen point at face coordinates (u, v), using the drawn mesh."""
    n = P.shape[0] - 1
    j, i = min(int(u * n), n - 1), min(int(v * n), n - 1)
    fu, fv = u * n - j, v * n - i
    return tuple((1 - fu) * (1 - fv) * P[i, j] + fu * (1 - fv) * P[i, j + 1]
                 + fu * fv * P[i + 1, j + 1] + (1 - fu) * fv * P[i + 1, j])


def _strip(draw, P, u0, u1, v0, v1, color, n=12):
    """Fill a rectangle given in face coordinates, following the face's warp."""
    for k in range(n):
        va, vb = v0 + (v1 - v0) * k / n, v0 + (v1 - v0) * (k + 1) / n
        draw.polygon([_on(P, u0, va), _on(P, u1, va), _on(P, u1, vb), _on(P, u0, vb)], fill=color)


def parcel(level: str, seed: int) -> Image.Image:
    rng = np.random.default_rng([seed, {"none": 0, "minor": 1, "major": 2}[level]])
    img = Image.fromarray(_floor(rng).astype(np.uint8))

    # Box geometry: a front face and a side face in two-point-ish perspective, plus the top.
    cx, base_y = W * rng.uniform(0.42, 0.55), H * rng.uniform(0.80, 0.88)
    fw, sw, h = rng.uniform(210, 270), rng.uniform(120, 170), rng.uniform(150, 200)
    rise, depth_up = rng.uniform(18, 30), rng.uniform(60, 85)
    fl, fr = (cx - fw * 0.6, base_y), (cx + fw * 0.4, base_y + rise * 0.3)
    sr = (fr[0] + sw, fr[1] - depth_up * 0.55)
    up = lambda p: (p[0], p[1] - h)                                       # noqa: E731
    back = (fl[0] + sw, fl[1] - depth_up * 0.55)

    # Shadow under the box.
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).polygon([(fl[0] - 10, fl[1] + 6), (fr[0] + 8, fr[1] + 10), (sr[0] + 30, sr[1] + 8),
                                    (back[0] + 25, back[1])], fill=150)
    shadow = shadow.filter(ImageFilter.GaussianBlur(14))
    img = Image.composite(Image.new("RGB", (W, H), (25, 20, 15)), img, shadow.point(lambda p: p * 0.55))

    draw = ImageDraw.Draw(img)
    card = np.array([196, 150, 98]) * rng.uniform(0.9, 1.08)
    card = tuple(int(c) for c in card)

    # Damage as warps of each face (screen offsets in pixels).
    warp_top = warp_front = warp_side = None
    if level == "minor":
        cu = rng.choice([0.05, 0.95])
        warp_front = lambda u, v: np.array([0, 0]) + _dent(u, v, cu, 0.05, 0.16, 1) * np.array([4, 16])  # noqa: E731
        warp_top = lambda u, v: _dent(u, v, cu, 1.0, 0.16, 1) * np.array([3, 14])                         # noqa: E731
    elif level == "major":
        cu, cv = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.6)
        warp_top = lambda u, v: _dent(u, v, cu, cv, 0.28, 1) * np.array([-6, h * 0.32])                  # noqa: E731
        warp_front = lambda u, v: (_dent(u, v, cu, 0.0, 0.3, 1) * np.array([0, h * 0.28])                # noqa: E731
                                   + _dent(u, v, 0.7, 0.55, 0.18, 1) * np.array([-10, 6]))
        warp_side = lambda u, v: _dent(u, v, 0.4, 0.0, 0.3, 1) * np.array([0, h * 0.22])                 # noqa: E731

    # The dark inside of the box shows through wherever a face is crushed in.
    hull = [up(fl), up(back), up(sr), sr, fr, fl]
    draw.polygon(hull, fill=(48, 34, 22))
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).polygon(hull, fill=255)

    side = _face(draw, [up(fr), up(sr), sr, fr], card, rng, warp=warp_side, shade=0.72, crease=0.25 * (level == "major"))
    top = _face(draw, [up(fl), up(back), up(sr), up(fr)][::1], card, rng, warp=warp_top, shade=1.12,
                crease=0.3 * (level == "major"))
    front = _face(draw, [up(fl), up(fr), fr, fl], card, rng, warp=warp_front, shade=0.92,
                  crease=0.3 * (level == "major"))

    # Tape across the top and down the front.
    tape = (214, 190, 140) if rng.random() < 0.6 else (232, 232, 226)
    _strip(draw, top, 0.0, 1.0, 0.43, 0.57, tape)
    _strip(draw, front, 0.43, 0.57, 0.0, 0.22, tuple(int(c * 0.92) for c in tape))

    # Shipping label with a barcode.
    lu, lv = rng.uniform(0.06, 0.14), rng.uniform(0.35, 0.5)
    _strip(draw, front, lu, lu + 0.36, lv, lv + 0.38, (243, 242, 236))
    for k in range(5):
        y = lv + 0.05 + k * 0.035
        _strip(draw, front, lu + 0.03, lu + 0.03 + rng.uniform(0.12, 0.3), y, y + 0.012, (90, 90, 90), n=1)
    x = lu + 0.03
    while x < lu + 0.33:
        bw = rng.choice([0.004, 0.007, 0.011])
        _strip(draw, front, x, x + bw, lv + 0.25, lv + 0.35, (30, 30, 30), n=1)
        x += bw + rng.choice([0.004, 0.008])

    # Arrows and a "fragile" mark on the side.
    ink = (120, 60, 40)
    for k in range(2):
        u = 0.3 + 0.3 * k
        draw.line([_on(side, u, 0.55), _on(side, u, 0.3)], fill=ink, width=3)
        draw.polygon([_on(side, u - 0.07, 0.36), _on(side, u + 0.07, 0.36), _on(side, u, 0.27)], fill=ink)

    # Damage details.
    if level in ("minor", "major"):
        for _ in range(rng.integers(4, 9) * (2 if level == "major" else 1)):     # scuffs
            face = [front, side, top][rng.integers(3)]
            u, v = rng.uniform(0.05, 0.95, 2)
            du, dv = rng.normal(0, 0.06, 2)
            draw.line([_on(face, u, v), _on(face, np.clip(u + du, 0, 1), np.clip(v + dv, 0, 1))],
                      fill=tuple(int(c * 0.62) for c in card), width=int(rng.integers(1, 3)))
    if level == "major":
        # A tear in the front face, showing the corrugation inside.
        tu, tv = rng.uniform(0.74, 0.84), rng.uniform(0.55, 0.75)
        pts = [_on(front, np.clip(tu + 0.16 * np.cos(t) * rng.uniform(0.6, 1.1), 0, 1),
                   np.clip(tv + 0.14 * np.sin(t) * rng.uniform(0.6, 1.1), 0, 1))
               for t in np.linspace(0, 2 * np.pi, 14, endpoint=False)]
        draw.polygon(pts, fill=(60, 42, 28))
        xs, ys = zip(*pts)
        for yy in np.arange(min(ys) + 3, max(ys) - 2, 5):
            draw.line([(min(xs) + 4, yy), (max(xs) - 4, yy + 2)], fill=(150, 112, 70), width=2)
        # A water stain on the side.
        stain = Image.new("L", (W, H), 0)
        su, sv = rng.uniform(0.3, 0.7, 2)
        sx, sy = _on(side, su, sv)
        ImageDraw.Draw(stain).ellipse([sx - 45, sy - 30, sx + 45, sy + 40], fill=110)
        stain = stain.filter(ImageFilter.GaussianBlur(10))
        img = Image.composite(Image.new("RGB", (W, H), (110, 75, 45)), img, stain)

    # Cardboard fibre: fine streaks, only on the box.
    a = np.asarray(img).astype(float)
    fibre = 1 + 0.035 * rng.standard_normal((1, W, 1)) + 0.025 * rng.standard_normal((H, W, 1))
    m = np.asarray(mask.filter(ImageFilter.GaussianBlur(1)))[..., None] / 255
    img = Image.fromarray(np.clip(a * (1 - m) + a * fibre * m, 0, 255).astype(np.uint8))

    # Camera: soft focus, vignette, sensor noise.
    img = img.filter(ImageFilter.GaussianBlur(0.7))
    a = np.asarray(img).astype(float)
    y, x = np.mgrid[0:H, 0:W]
    vignette = 1 - 0.35 * (((x - W / 2) / W) ** 2 + ((y - H / 2) / H) ** 2) * 2
    a = a * vignette[..., None] + rng.normal(0, 3.5, a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for level in ("none", "minor", "major"):
        for k in range(N_PER_LEVEL):
            parcel(level, k).save(os.path.join(OUT, f"{level}_{k:02d}.jpg"), quality=85)
    print(f"wrote {3 * N_PER_LEVEL} photos to {OUT}")


if __name__ == "__main__":
    main()
