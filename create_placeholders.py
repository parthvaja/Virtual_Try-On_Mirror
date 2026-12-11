"""Generate placeholder accessory PNGs with transparency using Pillow."""

import math
import os

from PIL import Image, ImageDraw


def draw_star(draw, cx, cy, outer_r, inner_r, points, fill):
    """Draw a star polygon centred at (cx, cy)."""
    coords = []
    for i in range(points * 2):
        angle = math.radians(-90 + i * 180 / points)
        r = outer_r if i % 2 == 0 else inner_r
        coords.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(coords, fill=fill)


def make_red_cap(path):
    """200x100 red rounded rectangle — baseball cap shape."""
    img = Image.new("RGBA", (200, 100), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Cap body
    d.rounded_rectangle([20, 25, 180, 90], radius=20, fill=(210, 40, 40, 230))
    # Brim
    d.rounded_rectangle([5, 70, 195, 95], radius=10, fill=(180, 30, 30, 240))
    img.save(path)


def make_blue_tophat(path):
    """150x150 blue tall rectangle + brim — top hat shape."""
    img = Image.new("RGBA", (150, 150), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Tall crown
    d.rounded_rectangle([35, 10, 115, 110], radius=8, fill=(30, 60, 180, 230))
    # Brim
    d.rounded_rectangle([10, 100, 140, 125], radius=10, fill=(25, 50, 160, 240))
    # Hat band
    d.rectangle([35, 90, 115, 100], fill=(20, 40, 130, 250))
    img.save(path)


def make_black_shades(path):
    """250x80 two black circles connected by a bridge — sunglasses."""
    img = Image.new("RGBA", (250, 80), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    r = 28
    # Left lens
    d.ellipse([40 - r, 40 - r, 40 + r, 40 + r], fill=(30, 30, 30, 220))
    # Right lens
    d.ellipse([210 - r, 40 - r, 210 + r, 40 + r], fill=(30, 30, 30, 220))
    # Bridge
    d.line([(40 + r, 40), (210 - r, 40)], fill=(30, 30, 30, 220), width=4)
    # Lens shine
    d.arc([40 - r + 4, 40 - r + 4, 40 + r - 12, 40 + r - 12],
          start=200, end=280, fill=(255, 255, 255, 80), width=2)
    d.arc([210 - r + 4, 40 - r + 4, 210 + r - 12, 40 + r - 12],
          start=200, end=280, fill=(255, 255, 255, 80), width=2)
    img.save(path)


def make_star_glasses(path):
    """250x80 two star shapes connected by a bridge — novelty glasses."""
    img = Image.new("RGBA", (250, 80), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Left star
    draw_star(d, 65, 40, 28, 12, 5, fill=(200, 50, 200, 220))
    # Right star
    draw_star(d, 185, 40, 28, 12, 5, fill=(200, 50, 200, 220))
    # Bridge
    d.line([(93, 40), (157, 40)], fill=(180, 40, 180, 220), width=4)
    img.save(path)


def make_gold_chain(path):
    """200x60 gold arc curve — simple chain necklace."""
    img = Image.new("RGBA", (200, 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Main arc
    d.arc([10, -40, 190, 55], start=10, end=170, fill=(218, 165, 32, 230), width=5)
    # Thinner inner arc for depth
    d.arc([18, -32, 182, 50], start=15, end=165, fill=(240, 200, 80, 180), width=2)
    img.save(path)


def make_pearl_necklace(path):
    """200x60 row of white circles — pearl necklace."""
    img = Image.new("RGBA", (200, 60), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    num_pearls = 11
    pearl_r = 7
    # Arrange pearls along an arc
    for i in range(num_pearls):
        t = math.pi * (0.08 + 0.84 * i / (num_pearls - 1))
        cx = 100 - 85 * math.cos(t)
        cy = 10 + 40 * math.sin(t)
        d.ellipse([cx - pearl_r, cy - pearl_r, cx + pearl_r, cy + pearl_r],
                  fill=(245, 245, 240, 230), outline=(200, 200, 195, 180))
        # Highlight dot
        d.ellipse([cx - 2, cy - 3, cx + 1, cy - 1],
                  fill=(255, 255, 255, 180))
    img.save(path)


def main():
    items = [
        ("accessories/hats/red_cap.png", make_red_cap),
        ("accessories/hats/blue_tophat.png", make_blue_tophat),
        ("accessories/glasses/black_shades.png", make_black_shades),
        ("accessories/glasses/star_glasses.png", make_star_glasses),
        ("accessories/necklaces/gold_chain.png", make_gold_chain),
        ("accessories/necklaces/pearl_necklace.png", make_pearl_necklace),
    ]
    for path, func in items:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        func(path)
        print(f"Created {path}")


if __name__ == "__main__":
    main()
