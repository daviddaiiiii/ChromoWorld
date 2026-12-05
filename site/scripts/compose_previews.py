"""Compose publication-grade, cohesive preview panels from sampled scientific assets."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageEnhance, ImageFilter, ImageFont

ASSETS = Path(__file__).resolve().parents[1] / "public/assets"
DATA = ASSETS.parent.parent / "src/data"
PALETTE = json.loads((DATA / "palette.json").read_text())
CLASSES = [str(n) for n in range(1, 23)] + ["X", "Y"]
PAPER_ORDER = CLASSES[:12] + ["X"] + CLASSES[12:22] + ["Y"]

BG = (7, 9, 15)          # #07090f optical darkroom
PANEL_BG = (11, 15, 24)  # #0b0f18 subtle inset surface
BORDER = (31, 41, 61)    # #1f293d crisp hairline
RULE = (42, 54, 78)      # #2a364e divider
GRID = (22, 29, 44)      # #161d2c subtle chart grid
AXIS = (86, 101, 128)    # #566580 chart axis
INK = "#eef3ff"
MUTED = "#9ba8c2"
ACCENT = "#7dd3fc"


def load_font(size, bold=False):
    avenir = Path("/System/Library/Fonts/Avenir Next.ttc")
    if avenir.is_file():
        return ImageFont.truetype(str(avenir), size, index=2 if bold else 5)
    fallback = Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf")
    if fallback.is_file():
        return ImageFont.truetype(str(fallback), size)
    return ImageFont.load_default()


def screen_paste(canvas, img, xy):
    """Blend dark-background microscopy cleanly onto the optical darkroom surface."""
    x, y = xy
    region = canvas.crop((x, y, x + img.width, y + img.height))
    a = np.asarray(region, dtype=np.float32)
    b = np.asarray(img, dtype=np.float32)
    # Soft lift of near-black floor so image edges vanish seamlessly into PANEL_BG
    mask = np.clip((b.max(axis=2, keepdims=True) - 8.0) / 28.0, 0.0, 1.0)
    blended = np.clip(a * (1.0 - mask) + np.maximum(a, b) * mask, 0, 255).astype(np.uint8)
    canvas.paste(Image.fromarray(blended), (x, y))


def draw_panel_frame(draw, box):
    draw.rounded_rectangle(box, radius=12, fill=PANEL_BG, outline=BORDER, width=1)


def draw_label_pill(draw, cx, bottom_y, text):
    f = load_font(19, bold=False)
    tw = f.getlength(text)
    px = 14
    x0, x1 = round(cx - tw / 2 - px), round(cx + tw / 2 + px)
    y0, y1 = bottom_y - 30, bottom_y
    draw.rounded_rectangle((x0, y0, x1, y1), radius=99, fill=(14, 20, 33), outline=(44, 58, 84), width=1)
    draw.text((cx, (y0 + y1) / 2), text, anchor="mm", fill=INK, font=f)


def pair(paths, labels, filename, crop=None, enhance_contrast=1.0):
    canvas = Image.new("RGB", (960, 446), BG)
    draw = ImageDraw.Draw(canvas)
    pad_x, pad_top, pad_bot, gap = 18, 16, 16, 16
    pw = (960 - 2 * pad_x - gap) // 2
    ph = 446 - pad_top - pad_bot
    for idx, (path, label) in enumerate(zip(paths, labels)):
        x0 = pad_x + idx * (pw + gap)
        y0 = pad_top
        draw_panel_frame(draw, (x0, y0, x0 + pw, y0 + ph))
        region = Image.open(ASSETS / path).convert("RGB")
        if crop:
            region = region.crop(crop)
        if enhance_contrast != 1.0:
            region = ImageEnhance.Contrast(region).enhance(enhance_contrast)
        region.thumbnail((pw - 32, ph - 66), Image.Resampling.LANCZOS)
        px = x0 + (pw - region.width) // 2
        py = y0 + 14 + ((ph - 66) - region.height) // 2
        screen_paste(canvas, region, (px, py))
        draw_label_pill(draw, x0 + pw // 2, y0 + ph - 12, label)
    canvas.save(ASSETS / filename, "WEBP", quality=93, method=5)


def atlas_preview():
    """Compose a sharp, clean G-banding vs FISH reference contour preview."""
    index = json.loads((ASSETS / "atlas/index.json").read_text())
    # Pick Chr14 (vivid green #33ff33) or Chr1 in clean fields matching existing preview story
    chr_id = "14"
    color = ImageColor.getrgb(PALETTE[chr_id])
    canvas = Image.new("RGB", (960, 446), BG)
    draw = ImageDraw.Draw(canvas)
    pad_x, pad_top, pad_bot, gap = 18, 16, 16, 16
    pw = (960 - 2 * pad_x - gap) // 2
    ph = 446 - pad_top - pad_bot

    for idx, (mode, label) in enumerate([("banding", "G-banding"), ("fish", "FISH")]):
        x0 = pad_x + idx * (pw + gap)
        y0 = pad_top
        draw_panel_frame(draw, (x0, y0, x0 + pw, y0 + ph))
        item = index[mode][chr_id][0]
        field = Image.open(ASSETS / "atlas" / item["field"]).convert("RGB")
        # Gentle vignette / edge clean-up so bright corners don't distract
        overlay = Image.new("RGBA", field.size, (0, 0, 0, 0))
        odraw = ImageDraw.Draw(overlay)
        pts = [(x * field.width, y * field.height) for x, y in item["polygon"]]
        odraw.polygon(pts, fill=(*color, 72))
        odraw.line(pts + [pts[0]], fill=(10, 14, 22, 220), width=7, joint="curve")
        odraw.line(pts + [pts[0]], fill=(*color, 255), width=3, joint="curve")
        composed = Image.alpha_composite(field.convert("RGBA"), overlay).convert("RGB")
        composed.thumbnail((pw - 32, ph - 66), Image.Resampling.LANCZOS)
        px = x0 + (pw - composed.width) // 2
        py = y0 + 14 + ((ph - 66) - composed.height) // 2
        screen_paste(canvas, composed, (px, py))
        draw_label_pill(draw, x0 + pw // 2, y0 + ph - 12, f"{label} · Chr{chr_id}")

    canvas.save(ASSETS / "atlas-preview.webp", "WEBP", quality=93, method=5)


def tracked_preview():
    feature = json.loads((DATA / "live-feature.json").read_text())
    path = f"live/ordinary/{feature['sample']}/{feature['time']}"
    with Image.open(ASSETS / (path + "-mask.webp")) as mask:
        bounds = mask.convert("L").point(lambda x: 255 if x > 20 else 0).getbbox()
        if not bounds:
            raise ValueError("The featured frame has no visible tracked instances.")
        left, top, right, bottom = bounds
        side = min(mask.width, mask.height, max(right - left, bottom - top) + 56)
        x = max(0, min(mask.width - side, (left + right - side) // 2))
        y = max(0, min(mask.height - side, (top + bottom - side) // 2))
    pair([path + "-dna.webp", path + "-mask.webp"], ["DNA projection", "Tracked instances"],
         "tracked-preview.webp", (x, y, x + side, y + side))


def morphology_pair(source, keys, captions, output):
    spaces = json.loads((ASSETS / source).read_text())
    canvas = Image.new("RGB", (960, 446), BG)
    draw = ImageDraw.Draw(canvas)
    pad_x, pad_top, pad_bot, gap = 18, 16, 16, 16
    pw = (960 - 2 * pad_x - gap) // 2
    ph = 446 - pad_top - pad_bot
    f_tag = load_font(13, bold=True)

    for index, (key, caption) in enumerate(zip(keys, captions)):
        x0 = pad_x + index * (pw + gap)
        y0 = pad_top
        draw_panel_frame(draw, (x0, y0, x0 + pw, y0 + ph))

        points = spaces[key]
        by_label = {}
        for p in points:
            cid = int(p["label"])
            lab = str(cid + 1) if cid < 22 else ("X" if cid == 22 else "Y")
            by_label[lab] = (p["x"], p["y"])

        min_x = min(v[0] for v in by_label.values())
        max_x = max(v[0] for v in by_label.values())
        min_y = min(v[1] for v in by_label.values())
        max_y = max(v[1] for v in by_label.values())

        gx0, gy0, gx1, gy1 = x0 + 44, y0 + 28, x0 + pw - 34, y0 + ph - 66
        # Subtle chart grid
        for frac in (0.25, 0.5, 0.75):
            gx = round(gx0 + (gx1 - gx0) * frac)
            gy = round(gy0 + (gy1 - gy0) * frac)
            draw.line((gx, gy0, gx, gy1), fill=GRID, width=1)
            draw.line((gx0, gy, gx1, gy), fill=GRID, width=1)
        draw.line((gx0, gy0, gx0, gy1, gx1, gy1), fill=AXIS, width=1)

        coords = {}
        for lab in PAPER_ORDER:
            vx, vy = by_label[lab]
            px = gx0 + 18 + (gx1 - gx0 - 36) * (vx - min_x) / max(max_x - min_x, 0.001)
            py = gy1 - 18 - (gy1 - gy0 - 36) * (vy - min_y) / max(max_y - min_y, 0.001)
            coords[lab] = (px, py)

        # Subtle connecting line in paper chromosome order
        ordered_pts = [coords[lab] for lab in PAPER_ORDER]
        draw.line(ordered_pts, fill=(64, 80, 110), width=1)

        for lab in PAPER_ORDER:
            px, py = coords[lab]
            draw.ellipse((px - 6.5, py - 6.5, px + 6.5, py + 6.5), fill=PALETTE[lab], outline="#f2f6ff", width=1)

        # Clean endpoint annotations placed in open space
        ex1, ey1 = coords["1"]
        draw.text((ex1 + 12, ey1 + 2), "Chr1", fill="#dbe5f8", font=f_tag, anchor="lm")
        exy, eyy = coords["Y"]
        draw.text((exy, eyy - 16), "ChrY", fill="#dbe5f8", font=f_tag, anchor="mm")

        draw_label_pill(draw, x0 + pw // 2, y0 + ph - 12, caption)

    canvas.save(ASSETS / output, "WEBP", quality=94, method=5)


def social_preview():
    """Render crisp 1200x630 Open Graph preview card matching the optical darkroom palette."""
    w, h = 1200, 630
    # Radial optical darkroom gradient
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot((xx - w * 0.72) / (w * 0.65), (yy - h * 0.16) / (h * 0.85))
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2.2
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = BG[0] + glow * 16
    base[:, :, 1] = BG[1] + glow * 32
    base[:, :, 2] = BG[2] + glow * 64
    canvas = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(canvas)

    # Top spectrum accent bar
    spec = ["#ff555c", "#ffcc00", "#33ff33", "#00d2d6", "#9955ff"]
    for i, c in enumerate(spec):
        sx = 60 + i * 26
        draw.rounded_rectangle((sx, 50, sx + 20, 56), radius=3, fill=c)

    draw.text((60, 72), "ChromoWorld", fill=INK, font=load_font(56, bold=True))
    draw.text((60, 140), "Chromosome identity across states and dimensions", fill=MUTED, font=load_font(25, bold=False))

    # Two clean showcase panels using raw microscopy pairs (no nested card borders)
    feature = json.loads((DATA / "live-feature.json").read_text())
    live_base = f"live/ordinary/{feature['sample']}/{feature['time']}"
    with Image.open(ASSETS / (live_base + "-mask.webp")) as mask:
        bounds = mask.convert("L").point(lambda x: 255 if x > 20 else 0).getbbox()
        l, t, r, b = bounds
        side = min(mask.width, mask.height, max(r - l, b - t) + 56)
        cx_crop = max(0, min(mask.width - side, (l + r - side) // 2))
        cy_crop = max(0, min(mask.height - side, (t + b - side) // 2))
        live_crop = (cx_crop, cy_crop, cx_crop + side, cy_crop + side)

    cards = [
        (["fish/hff-input.webp", "fish/hff-prediction.webp"], None, "Fixed-cell identity · ChromoPix"),
        ([live_base + "-dna.webp", live_base + "-mask.webp"], live_crop, "Live 4D mitosis tracking · ChromoPhy"),
    ]
    cw, ch = 524, 344
    for i, (pair_paths, crop_box, subtitle) in enumerate(cards):
        cx0 = 60 + i * (cw + 32)
        cy0 = 224
        draw.rounded_rectangle((cx0, cy0, cx0 + cw, cy0 + ch), radius=14, fill=PANEL_BG, outline=BORDER, width=1)
        half_w = (cw - 36) // 2
        img_h = ch - 84
        for j, rel in enumerate(pair_paths):
            im = Image.open(ASSETS / rel).convert("RGB")
            if crop_box:
                im = im.crop(crop_box)
            im.thumbnail((half_w, img_h), Image.Resampling.LANCZOS)
            px = cx0 + 14 + j * (half_w + 8) + (half_w - im.width) // 2
            py = cy0 + 18 + (img_h - im.height) // 2
            screen_paste(canvas, im, (px, py))
        draw.line((cx0 + cw // 2, cy0 + 24, cx0 + cw // 2, cy0 + ch - 68), fill=RULE, width=1)
        draw.line((cx0 + 18, cy0 + ch - 56, cx0 + cw - 18, cy0 + ch - 56), fill=BORDER, width=1)
        draw.text((cx0 + 22, cy0 + ch - 30), subtitle, fill="#dbe5f8", font=load_font(20, bold=True), anchor="lm")

    canvas.save(ASSETS / "social-preview.png", "PNG", optimize=True)


if __name__ == "__main__":
    atlas_preview()
    pair(["fish/hff-input.webp", "fish/hff-prediction.webp"], ["DNA image", "ChromoPix prediction"], "fish-preview.webp")
    pair(["live/chr18/3-candidates-tag.webp", "live/chr18/3-dna-tag.webp"], ["Tracked instances", "DNA + Tag"], "live-preview.webp")
    pair(["live/ordinary/mitosis/18-dna.webp", "live/ordinary/mitosis/18-mask.webp"], ["DNA projection", "3D instance surfaces"], "pose-preview.webp")
    tracked_preview()
    from prepare_state_maps import cover
    cover(json.loads((DATA / "state-maps.json").read_text()), ASSETS / "state-maps")
    morphology_pair("live-centroids.json", ["naive", "lifted"], ["Projected morphology", "Lifted morphology"], "lift-preview.webp")
    social_preview()
    print("All site preview assets composed successfully.")
