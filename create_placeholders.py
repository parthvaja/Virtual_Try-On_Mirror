"""Generate placeholder accessory PNGs with anti-aliased transparency.

All images are drawn at 2x resolution and downscaled with LANCZOS for
clean edges.
"""

import math
import os

from PIL import Image, ImageDraw


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _aa(w, h, s=2):
    """Create an oversized RGBA canvas for anti-aliased drawing."""
    img = Image.new("RGBA", (w * s, h * s), (0, 0, 0, 0))
    return img, ImageDraw.Draw(img), s


def _save(img, w, h, s, path):
    """Downscale and save."""
    img = img.resize((w, h), Image.LANCZOS)
    img.save(path)


def _ell(d, cx, cy, rx, ry, **kw):
    """Draw an ellipse centred at (cx, cy)."""
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], **kw)


# ---------------------------------------------------------------------------
# HATS
# ---------------------------------------------------------------------------

def make_cowboy_hat(path):
    """300x200 brown cowboy hat with wide brim and darker band."""
    W, H = 300, 200
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    brim = (139, 90, 43, 240)
    crown = (160, 105, 55, 240)
    band = (80, 45, 20, 250)

    # Wide brim
    d.ellipse([int(sw * 0.03), int(sh * 0.60), int(sw * 0.97), int(sh * 0.84)],
              fill=brim)
    # Crown
    d.rounded_rectangle([int(sw * 0.22), int(sh * 0.15), int(sw * 0.78), int(sh * 0.68)],
                        radius=int(sw * 0.06), fill=crown)
    # Crown dip
    d.ellipse([int(sw * 0.32), int(sh * 0.08), int(sw * 0.68), int(sh * 0.35)],
              fill=(130, 80, 38, 180))
    d.rounded_rectangle([int(sw * 0.22), int(sh * 0.22), int(sw * 0.78), int(sh * 0.35)],
                        radius=int(sw * 0.04), fill=crown)
    # Band
    d.rectangle([int(sw * 0.22), int(sh * 0.58), int(sw * 0.78), int(sh * 0.65)],
                fill=band)
    # Buckle
    bk = sw // 2
    d.rectangle([bk - int(s * 6), int(sh * 0.59), bk + int(s * 6), int(sh * 0.64)],
                fill=(200, 170, 80, 220))
    # Highlight
    d.arc([int(sw * 0.24), int(sh * 0.20), int(sw * 0.40), int(sh * 0.50)],
          start=180, end=350, fill=(185, 135, 80, 100), width=int(s * 3))

    _save(img, W, H, s, path)


def make_beanie(path):
    """250x180 dark charcoal knit beanie with ribbed cuff."""
    W, H = 250, 180
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    base = (55, 55, 60, 235)
    rib_dk = (40, 40, 45, 240)
    rib_lt = (70, 70, 75, 230)

    # Dome
    d.ellipse([int(sw * 0.08), int(sh * 0.05), int(sw * 0.92), int(sh * 0.85)],
              fill=base)
    d.rectangle([int(sw * 0.08), int(sh * 0.45), int(sw * 0.92), int(sh * 0.90)],
                fill=base)
    # Cuff
    ct, cb = int(sh * 0.65), int(sh * 0.90)
    d.rounded_rectangle([int(sw * 0.07), ct, int(sw * 0.93), cb],
                        radius=int(s * 4), fill=rib_dk)
    for i in range(20):
        x = int(sw * 0.10 + (sw * 0.80) * i / 19)
        col = rib_lt if i % 2 == 0 else rib_dk
        d.line([(x, ct + int(s * 3)), (x, cb - int(s * 3))], fill=col, width=int(s * 2))
    # Knit lines
    for j in range(6):
        y = int(sh * 0.20 + sh * 0.06 * j)
        d.arc([int(sw * 0.15), y - int(sh * 0.03), int(sw * 0.85), y + int(sh * 0.03)],
              start=0, end=180, fill=(65, 65, 70, 100), width=int(s))
    # Nub
    _ell(d, sw // 2, int(sh * 0.08), int(sw * 0.06), int(sh * 0.06),
         fill=(70, 70, 75, 230))

    _save(img, W, H, s, path)


def make_party_hat(path):
    """200x250 colourful cone party hat with polka dots and pom-pom."""
    W, H = 200, 250
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    tip_x, tip_y = sw // 2, int(sh * 0.06)
    bl_x, bl_y = int(sw * 0.18), int(sh * 0.92)
    br_x = int(sw * 0.82)

    d.polygon([(tip_x, tip_y), (bl_x, bl_y), (br_x, bl_y)],
              fill=(220, 55, 55, 235))

    stripes = [(55, 130, 220, 200), (255, 210, 50, 200),
               (55, 180, 90, 200), (220, 55, 55, 200)]
    for i in range(8):
        frac = 0.15 + 0.09 * i
        y = int(sh * frac)
        t = (y - tip_y) / (bl_y - tip_y) if bl_y != tip_y else 0
        hw = t * (br_x - bl_x) / 2
        cx = sw // 2
        d.rectangle([int(cx - hw), y, int(cx + hw), y + int(sh * 0.04)],
                    fill=stripes[i % 4])

    # Dots
    for i in range(12):
        fy = 0.25 + 0.55 * ((i * 7 + 3) % 11) / 10.0
        fx = 0.35 + 0.30 * math.sin(i * 2.3)
        dy = int(sh * fy)
        t = (dy - tip_y) / (bl_y - tip_y) if bl_y != tip_y else 0
        hw = t * (br_x - bl_x) / 2
        dx = int(sw // 2 + (fx - 0.5) * 2 * hw)
        if abs(dx - sw // 2) < hw - int(s * 6):
            _ell(d, dx, dy, int(s * 5), int(s * 5), fill=(255, 255, 255, 180))

    # Brim
    d.rounded_rectangle([bl_x - int(s * 3), int(sh * 0.88), br_x + int(s * 3), int(sh * 0.94)],
                        radius=int(s * 3), fill=(240, 200, 50, 230))
    # Pom-pom
    pr = int(sw * 0.06)
    _ell(d, tip_x, tip_y, pr, pr, fill=(255, 255, 255, 240))
    for a in range(0, 360, 45):
        ox = int(pr * 0.5 * math.cos(math.radians(a)))
        oy = int(pr * 0.5 * math.sin(math.radians(a)))
        _ell(d, tip_x + ox, tip_y + oy, int(pr * 0.4), int(pr * 0.4),
             fill=(245, 245, 245, 200))

    _save(img, W, H, s, path)


def make_top_hat(path):
    """250x220 classic black top hat with satin band."""
    W, H = 250, 220
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    hat_black = (25, 25, 30, 240)
    band_col = (60, 20, 20, 230)

    # Brim
    d.ellipse([int(sw * 0.05), int(sh * 0.68), int(sw * 0.95), int(sh * 0.88)],
              fill=hat_black)
    # Crown
    d.rounded_rectangle([int(sw * 0.20), int(sh * 0.08), int(sw * 0.80), int(sh * 0.76)],
                        radius=int(sw * 0.05), fill=hat_black)
    # Satin band
    d.rectangle([int(sw * 0.20), int(sh * 0.63), int(sw * 0.80), int(sh * 0.71)],
                fill=band_col)
    # Highlight
    d.arc([int(sw * 0.22), int(sh * 0.12), int(sw * 0.42), int(sh * 0.55)],
          start=190, end=340, fill=(60, 60, 65, 120), width=int(s * 3))
    # Brim rim
    d.arc([int(sw * 0.05), int(sh * 0.68), int(sw * 0.95), int(sh * 0.88)],
          start=0, end=360, fill=(40, 40, 45, 200), width=int(s * 2))

    _save(img, W, H, s, path)


# ---------------------------------------------------------------------------
# GLASSES
# ---------------------------------------------------------------------------

def make_aviator(path):
    """300x120 classic aviator sunglasses with teardrop lenses."""
    W, H = 300, 120
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    frame_col = (50, 50, 50, 250)
    lens_dark = (30, 30, 35, 210)
    lens_grad = (60, 60, 70, 160)
    wire = int(s * 2)

    for side in (-1, 1):
        cx = sw // 2 + side * int(sw * 0.22)
        cy = int(sh * 0.48)
        rx, ry = int(sw * 0.16), int(sh * 0.32)

        pts = []
        for deg in range(0, 360, 3):
            rad = math.radians(deg)
            stretch = 1.0 + 0.25 * max(0, math.sin(rad))
            pts.append((cx + rx * math.cos(rad),
                        cy + ry * stretch * math.sin(rad)))
        d.polygon(pts, fill=lens_dark)
        d.ellipse([cx - rx + int(s * 8), cy - ry + int(s * 6),
                   cx + rx - int(s * 8), cy + int(s * 4)], fill=lens_grad)
        for j in range(len(pts)):
            d.line([pts[j], pts[(j + 1) % len(pts)]], fill=frame_col, width=wire)

    # Bridge
    d.arc([int(sw * 0.38), int(sh * 0.15), int(sw * 0.62), int(sh * 0.65)],
          start=200, end=340, fill=frame_col, width=int(s * 2))
    # Temple arms
    le = int(sw * 0.22 - sw * 0.16) - int(sw * 0.02)
    re = int(sw * 0.22 + sw * 0.16 + sw * 0.44) + int(sw * 0.02)
    ay = int(sh * 0.35)
    d.line([(int(sw * 0.01), ay), (le, ay)], fill=frame_col, width=wire)
    d.line([(re, ay), (int(sw * 0.99), ay)], fill=frame_col, width=wire)

    _save(img, W, H, s, path)


def make_round_glasses(path):
    """280x110 round wire-frame glasses with thin gold frames."""
    W, H = 280, 110
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    frame_col = (150, 110, 50, 240)
    tint = (200, 190, 170, 50)
    wire = int(s * 2)
    r = int(sh * 0.33)
    cy = int(sh * 0.50)

    for side in (-1, 1):
        cx = sw // 2 + side * int(sw * 0.21)
        _ell(d, cx, cy, r, r, fill=tint, outline=frame_col, width=wire)
        _ell(d, cx, cy, r - int(s * 3), r - int(s * 3),
             outline=(170, 130, 60, 60), width=1)

    # Bridge
    d.arc([int(sw * 0.38), int(sh * 0.18), int(sw * 0.62), int(sh * 0.70)],
          start=210, end=330, fill=frame_col, width=wire)
    # Nose pads
    for side in (-1, 1):
        px = sw // 2 + side * int(sw * 0.09)
        st, en = (0, 180) if side == 1 else (180, 360)
        d.arc([px - int(s * 4), int(sh * 0.55), px + int(s * 4), int(sh * 0.70)],
              start=st, end=en, fill=frame_col, width=int(s * 1.5))
    # Temple arms
    le = sw // 2 - int(sw * 0.21) - r
    re = sw // 2 + int(sw * 0.21) + r
    ay = cy - int(s * 2)
    d.line([(int(sw * 0.01), ay), (le, ay)], fill=frame_col, width=wire)
    d.line([(re, ay), (int(sw * 0.99), ay)], fill=frame_col, width=wire)

    _save(img, W, H, s, path)


def make_pixel_shades(path):
    """300x100 blocky 8-bit pixel sunglasses."""
    W, H = 300, 100
    pixel = W // 30
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    black = (15, 15, 15, 240)
    dark = (30, 30, 30, 230)
    shine = (80, 80, 80, 180)

    rows = [
        "000111111111100011111111110000",
        "001222222222210012222222221000",
        "001233222222210012332222221000",
        "001222222222210012222222221000",
        "001222222222210012222222221000",
        "001111111111100011111111110000",
        "011000000000000000000000001100",
        "110000000000000000000000000110",
        "000000000000000000000000000000",
        "000000000000000000000000000000",
    ]
    cmap = {"0": None, "1": black, "2": dark, "3": shine}

    for gy, row in enumerate(rows):
        for gx, ch in enumerate(row):
            c = cmap.get(ch)
            if c:
                x0, y0 = gx * pixel, gy * pixel
                d.rectangle([x0, y0, x0 + pixel - 1, y0 + pixel - 1], fill=c)

    img.save(path)


def make_cat_eye(path):
    """300x110 cat-eye frame glasses with upswept corners."""
    W, H = 300, 110
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    frame_col = (120, 30, 60, 240)
    tint = (180, 150, 160, 60)
    wire = int(s * 2)

    for side in (-1, 1):
        cx = sw // 2 + side * int(sw * 0.22)
        cy = int(sh * 0.52)
        rx, ry = int(sw * 0.15), int(sh * 0.30)

        pts = []
        for deg in range(0, 360, 3):
            rad = math.radians(deg)
            # Upswept top-outer corners
            stretch_y = 1.0
            if 270 < deg < 360 or 0 < deg < 90:
                wing = 0.3 * max(0, math.cos(rad)) * side * side
                stretch_y = 1.0 - wing * 0.4
            px = cx + rx * math.cos(rad)
            py = cy + ry * stretch_y * math.sin(rad)
            # Pull top-outer corner up and out
            if (side == -1 and 300 < deg < 350) or (side == 1 and 190 < deg < 240):
                py -= int(sh * 0.08)
                px += side * int(sw * 0.02)
            pts.append((px, py))

        d.polygon(pts, fill=tint)
        for j in range(len(pts)):
            d.line([pts[j], pts[(j + 1) % len(pts)]], fill=frame_col, width=wire)

    # Bridge
    d.arc([int(sw * 0.38), int(sh * 0.22), int(sw * 0.62), int(sh * 0.72)],
          start=210, end=330, fill=frame_col, width=wire)
    # Temple arms
    ay = int(sh * 0.38)
    d.line([(int(sw * 0.01), ay), (int(sw * 0.08), ay)], fill=frame_col, width=wire)
    d.line([(int(sw * 0.92), ay), (int(sw * 0.99), ay)], fill=frame_col, width=wire)

    _save(img, W, H, s, path)


# ---------------------------------------------------------------------------
# NECKLACES
# ---------------------------------------------------------------------------

def make_gold_chain(path):
    """300x80 curved gold chain with visible link ovals."""
    W, H = 300, 80
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    gold = (218, 175, 50, 235)
    gold_dk = (170, 130, 30, 220)
    gold_lt = (245, 215, 100, 200)

    n = 22
    for i in range(n):
        t = math.pi * (0.07 + 0.86 * i / (n - 1))
        cx = sw / 2 - (sw * 0.42) * math.cos(t)
        cy = int(sh * 0.05) + int(sh * 0.75) * math.sin(t)

        dt = 0.86 * math.pi / (n - 1)
        tx = (sw * 0.42) * math.sin(t) * dt
        ty = (sh * 0.75) * math.cos(t) * dt
        angle = math.atan2(ty, tx)

        lrx, lry = int(s * 6), int(s * 3.5)
        pts = []
        for deg in range(0, 360, 10):
            rad = math.radians(deg)
            lx = lrx * math.cos(rad)
            ly = lry * math.sin(rad)
            rx = lx * math.cos(angle) - ly * math.sin(angle)
            ry = lx * math.sin(angle) + ly * math.cos(angle)
            pts.append((cx + rx, cy + ry))
        fill = gold if i % 2 == 0 else gold_dk
        d.polygon(pts, fill=fill, outline=gold_dk)

        inner_pts = []
        irx, iry = int(s * 3.5), int(s * 1.5)
        for deg in range(0, 360, 10):
            rad = math.radians(deg)
            lx = irx * math.cos(rad)
            ly = iry * math.sin(rad)
            rx = lx * math.cos(angle) - ly * math.sin(angle)
            ry = lx * math.sin(angle) + ly * math.cos(angle)
            inner_pts.append((cx + rx, cy + ry))
        d.polygon(inner_pts, fill=(0, 0, 0, 0))

    for i in range(0, n, 2):
        t = math.pi * (0.07 + 0.86 * i / (n - 1))
        cx = sw / 2 - (sw * 0.42) * math.cos(t)
        cy = int(sh * 0.05) + int(sh * 0.75) * math.sin(t)
        _ell(d, int(cx), int(cy) - int(s), int(s * 2), int(s), fill=gold_lt)

    _save(img, W, H, s, path)


def make_pendant(path):
    """280x120 thin silver chain with diamond pendant."""
    W, H = 280, 120
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    silver = (180, 180, 190, 230)
    silver_dk = (130, 130, 140, 220)
    gem = (80, 160, 230, 230)
    gem_lt = (160, 210, 255, 200)
    gem_dk = (40, 100, 170, 240)

    # Chain arc
    ac, ay = sw // 2, int(-sh * 0.30)
    arx, ary = int(sw * 0.44), int(sh * 0.80)
    d.arc([ac - arx, ay - ary, ac + arx, ay + ary],
          start=15, end=165, fill=silver, width=int(s * 2))
    for i in range(18):
        t = math.radians(15 + 150 * i / 17)
        x = ac + arx * math.cos(t)
        y = ay + ary * math.sin(t)
        _ell(d, int(x), int(y), int(s * 1.5), int(s * 1.5), fill=silver_dk)

    # Bail
    bx, by = sw // 2, int(sh * 0.42)
    _ell(d, bx, by, int(s * 4), int(s * 5), outline=silver, width=int(s * 2))

    # Gem
    gc = sw // 2
    gt, gm, gb = int(sh * 0.46), int(sh * 0.60), int(sh * 0.82)
    ghw = int(sw * 0.055)
    d.polygon([(gc, gt), (gc + ghw, gm), (gc, gm)], fill=gem_lt)
    d.polygon([(gc, gt), (gc - ghw, gm), (gc, gm)], fill=gem)
    d.polygon([(gc - ghw, gm), (gc + ghw, gm), (gc, gb)], fill=gem_dk)
    d.polygon([(gc, gt), (gc + ghw, gm), (gc, gb), (gc - ghw, gm)],
              outline=silver_dk, width=int(s))
    _ell(d, gc - int(s * 3), gm - int(s * 3), int(s * 2), int(s * 2),
         fill=(255, 255, 255, 160))

    _save(img, W, H, s, path)


def make_pearl(path):
    """300x80 pearl strand necklace along a U-shaped arc."""
    W, H = 300, 80
    img, d, s = _aa(W, H)
    sw, sh = W * s, H * s

    n = 15
    pr = int(s * 5)

    for i in range(n):
        t = math.pi * (0.06 + 0.88 * i / (n - 1))
        cx = sw / 2 - (sw * 0.44) * math.cos(t)
        cy = int(sh * 0.05) + int(sh * 0.70) * math.sin(t)
        _ell(d, int(cx), int(cy), pr, pr,
             fill=(245, 245, 240, 230), outline=(200, 200, 195, 180))
        _ell(d, int(cx) - int(s * 1.5), int(cy) - int(s * 2),
             int(s * 1.5), int(s * 1.5), fill=(255, 255, 255, 180))

    _save(img, W, H, s, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    items = [
        ("accessories/hats/cowboy_hat.png", make_cowboy_hat),
        ("accessories/hats/beanie.png", make_beanie),
        ("accessories/hats/party_hat.png", make_party_hat),
        ("accessories/hats/top_hat.png", make_top_hat),
        ("accessories/glasses/aviator.png", make_aviator),
        ("accessories/glasses/round_glasses.png", make_round_glasses),
        ("accessories/glasses/pixel_shades.png", make_pixel_shades),
        ("accessories/glasses/cat_eye.png", make_cat_eye),
        ("accessories/necklaces/gold_chain.png", make_gold_chain),
        ("accessories/necklaces/pendant.png", make_pendant),
        ("accessories/necklaces/pearl.png", make_pearl),
    ]
    for path, func in items:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        func(path)
        print(f"  {path}")


if __name__ == "__main__":
    main()
