"""Render the homepage explainer from microscopy and archived morphology embeddings."""
from functools import lru_cache
import argparse
from bisect import bisect_right
import json
import os
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageColor, ImageDraw, ImageEnhance, ImageFilter, ImageFont

SITE = Path(__file__).resolve().parents[1]
ASSETS = SITE / "public/assets"
SOURCE = Path(os.environ.get("CHROMOWORLD_FILM_MEDIA", SITE / "src/data/overview"))
FIG4 = SITE.parent / "release/Artifacts/fig4"
W, H, FPS, DURATION = 1280, 720, 24, 333
GUIDE_HEIGHT, CAPTION_SPACE = 64, 176
FILM_HEIGHT = H + GUIDE_HEIGHT + CAPTION_SPACE
BLACK, WHITE, MUTED = "#07090f", "#f2f6ff", "#a2aec4"
PANEL, PANEL_LINE = "#0d121d", "#1f2a40"
ACCENT_BLUE, ACCENT_SOFT = "#7dd3fc", "#a5b4fc"
GRID, AXIS, HIRULE = "#141b29", "#5c6c88", "#202b40"
FONT = Path("/System/Library/Fonts/Supplemental")
CLASS_NAMES = [str(i) for i in range(1, 23)] + ["X", "Y"]
PAPER_COLORS = json.loads((SITE / "src/data/palette.json").read_text())
PALETTE = [ImageColor.getrgb(PAPER_COLORS[name]) for name in CLASS_NAMES]
EXAMPLE = json.loads((SOURCE / "example.json").read_text())
ACCENT = PALETTE[EXAMPLE["class_id"]]
FEATURES = (
    ("Relative area", "norm_size", ".2%"),
    ("Eccentricity", "eccentricity", ".2f"),
    ("Solidity", "solidity", ".2f"),
    ("Circularity", "circularity", ".2f"),
    ("Tortuosity", "tortuosity", ".2f"),
)


@lru_cache(maxsize=None)
def font(size, bold=False):
    avenir = Path("/System/Library/Fonts/Avenir Next.ttc")
    if avenir.is_file():
        return ImageFont.truetype(str(avenir), size, index=2 if bold else 5)
    path = FONT / ("Arial Bold.ttf" if bold else "Arial.ttf")
    return ImageFont.truetype(str(path) if path.exists() else
                              ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


@lru_cache(maxsize=130)
def picture(path, width=None):
    with Image.open(path) as image:
        im = image.convert("RGB")
    return im if width is None else im.resize((width, width), Image.Resampling.LANCZOS)


def clamp(x):
    return min(1., max(0., x))


def ramp(t, start, end):
    p = clamp((t-start)/(end-start))
    return p*p*(3-2*p)


def camera(t, start, end):
    # Slow into the cut and settle without an overshoot.
    p = clamp((t-start)/(end-start))
    return p*p*p*(10+p*(-15+6*p))


def mix(a, b, frac):
    return a + (b-a)*frac


def tone(color, alpha):
    if isinstance(color, str):
        color = ImageColor.getrgb(color)
    bg = ImageColor.getrgb(BLACK)
    a = clamp(alpha)
    return tuple(round(bg[i] + (color[i] - bg[i]) * a) for i in range(3))


def blend(a, b, p):
    if p <= 0:
        return a
    if p >= 1:
        return b
    return Image.blend(a, b, p)


def light(layer, opacity):
    if opacity <= 0:
        return Image.new("RGB", layer.size, BLACK)
    if opacity >= 1:
        return layer
    return Image.blend(Image.new("RGB", layer.size, BLACK), layer, clamp(opacity))


def screen_paste(im, layer, center, opacity=1.):
    """Composite dark-background microscopy cleanly onto the optical darkroom stage."""
    if opacity <= 0:
        return
    src = light(layer, opacity) if opacity < 1 else layer
    x = round(center[0] - src.width / 2)
    y = round(center[1] - src.height / 2)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(im.width, x + src.width), min(im.height, y + src.height)
    if x1 <= x0 or y1 <= y0:
        return
    crop_src = src.crop((x0 - x, y0 - y, x1 - x, y1 - y))
    crop_dst = im.crop((x0, y0, x1, y1))
    a = np.asarray(crop_dst, dtype=np.float32)
    b = np.asarray(crop_src, dtype=np.float32)
    mask = np.clip((b.max(axis=2, keepdims=True) - 8.0) / 26.0, 0.0, 1.0)
    out = np.clip(a * (1.0 - mask) + np.maximum(a, b) * mask, 0, 255).astype(np.uint8)
    im.paste(Image.fromarray(out), (x0, y0))


def card(im, box, opacity=1., radius=14, fill=PANEL, outline=PANEL_LINE):
    if opacity <= 0:
        return
    ImageDraw.Draw(im).rounded_rectangle(box, radius=radius,
                                         fill=tone(fill, opacity),
                                         outline=tone(outline, opacity), width=1)


@lru_cache(maxsize=1)
def stage_backdrop():
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot((xx - W * 0.72) / (W * 0.65), (yy - H * 0.08) / (H * 0.78))
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2.4
    bg = ImageColor.getrgb(BLACK)
    arr = np.zeros((H, W, 3), dtype=np.float32)
    arr[:, :, 0] = bg[0] + glow * 10
    arr[:, :, 1] = bg[1] + glow * 20
    arr[:, :, 2] = bg[2] + glow * 40
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def text(im, xy, label, size=34, color=WHITE, bold=False, anchor="la"):
    ImageDraw.Draw(im).text(xy, label, fill=color, font=font(size,bold), anchor=anchor)


def dot(draw, x, y, r, color, outline=None, width=1):
    draw.ellipse((x-r,y-r,x+r,y+r),fill=color,outline=outline,width=width)


def line(im, a, b, color=AXIS, width=1):
    ImageDraw.Draw(im).line((a,b),fill=color,width=width)


def paste(im, layer, center):
    im.paste(layer,(round(center[0]-layer.width/2),round(center[1]-layer.height/2)))


@lru_cache(maxsize=140)
def fitted(layer_path, width, height):
    layer = picture(layer_path)
    scale = min(width/layer.width, height/layer.height)
    return layer.resize((round(layer.width*scale), round(layer.height*scale)), Image.Resampling.LANCZOS)


def plate(im, path, center, size, p=1.):
    if p > 0:
        screen_paste(im, fitted(path, *size), center, p)


def shot(context, title):
    im = stage_backdrop().copy()
    text(im, (77, 36), context.upper(), 16, ACCENT_BLUE, True)
    size = min(54, int(1126 * 54 / font(54, True).getlength(title)))
    text(im, (74, 62), title, size, WHITE, True)
    return im


def caption(im, value, opacity=1.):
    if opacity <= 0:
        return
    line(im, (74, 640), (1206, 640), tone(HIRULE, opacity))
    size = min(24, int(1128 * 24 / font(24).getlength(value)))
    text(im, (76, 656), value, size, tone(MUTED, opacity))


def label(im, x, y, value, opacity=1., color=WHITE, size=27):
    if opacity > 0:
        text(im,(x,y),value,size,tone(color,opacity),True,"ma")


def linked(im, points, color, progress=1., marker=True):
    """Trace a thin sight-line from annotation to the exact feature it names."""
    if progress <= 0:
        return
    remaining = sum(np.hypot(b[0]-a[0], b[1]-a[1]) for a,b in zip(points,points[1:])) * progress
    for a,b in zip(points,points[1:]):
        length = np.hypot(b[0]-a[0],b[1]-a[1])
        if length:
            f = min(1., remaining/length)
            line(im,a,(mix(a[0],b[0],f),mix(a[1],b[1],f)),color,2)
        remaining -= length
        if remaining <= 0:
            break
    if marker and progress >= 1.:
        dot(ImageDraw.Draw(im), *points[-1],2.8,color)


def reveal_registered(before, after, p, feather=25):
    """Reveal a layer in place. Input images share their crop and pixel grid."""
    if p <= 0:
        return before
    if p >= 1:
        return after
    width,height = before.size
    edge = mix(-feather, width+feather, p)
    alpha = np.clip((edge-np.arange(width)+feather/2)/feather,0,1)
    mask = Image.fromarray(np.uint8(255*np.broadcast_to(alpha, (height,width))))
    return Image.composite(after,before,mask)


def live(case, t, layer, width):
    return picture(SOURCE / f"live/{case}/{t}-{layer}.webp", width)


def acquisition_at(t, acquisitions, hold_frames):
    """Repeat each acquired image for a fixed number of output frames."""
    step = max(0, round(t*FPS)) // hold_frames
    return acquisitions[min(step, len(acquisitions)-1)]


def fish(layer, width):
    return picture(SOURCE / f"fish-{layer}.webp", width)


def field_layers():
    dna = picture(SOURCE / "example-dna.webp")
    mask = Image.open(SOURCE / "example-mask.png").convert("L")
    mask = mask.resize(dna.size, Image.Resampling.NEAREST)
    edge_radius = max(1,round(dna.width/384))
    rim = ImageChops.subtract(mask.filter(ImageFilter.MaxFilter(1+2*edge_radius)),
                              mask.filter(ImageFilter.MinFilter(1+edge_radius//2*2)))
    tinted = blend(dna, Image.new("RGB", dna.size, ACCENT), .30)
    selected = Image.composite(tinted, ImageEnhance.Brightness(dna).enhance(.36), mask)
    selected.paste(ACCENT, (0, 0, *dna.size), rim)
    isolated = Image.composite(tinted, Image.new("RGB", dna.size), mask)
    isolated.paste(ACCENT, (0, 0, *dna.size), rim)
    return dna, selected, isolated, mask.getbbox()


@lru_cache(maxsize=1)
def microscopy():
    return field_layers()


def field_view(im, zoom, isolation, center, width, highlight=1.):
    dna, marked, isolated, bbox = microscopy()
    left, top, right, bottom = bbox
    # Zoom and pan into the original mask in the same coordinate system.
    side = mix(dna.width, dna.width*172/768, zoom)
    cx = mix(dna.width/2, (left + right) / 2, zoom)
    cy = mix(dna.height/2, (top + bottom) / 2, zoom)
    crop = tuple(round(c) for c in (cx-side/2, cy-side/2, cx+side/2, cy+side/2))
    field = blend(blend(dna, marked, highlight), isolated, isolation)
    tile = field.crop(crop).resize((width, width), Image.Resampling.BICUBIC)
    if zoom > .7 and isolation > 0:
        detail, _ = invariant_example()
        detail_side = right-left+2*DETAIL_PAD
        display_width = max(1,round(detail_side*width/side))
        target = detail.resize((display_width,max(1,round(display_width*detail.height/detail.width))),
                               Image.Resampling.LANCZOS)
        precise = Image.new("RGB",tile.size)
        paste(precise,target,(((right+left)/2-crop[0])*width/side,((bottom+top)/2-crop[1])*width/side))
        tile = blend(tile,precise,ramp(zoom,.7,1)*isolation)
    screen_paste(im, tile, center)
    if highlight > 0 and zoom < .7:
        x = center[0] - width / 2 + ((left+right)/2 - crop[0]) * width / (crop[2]-crop[0])
        y = center[1] - width / 2 + ((top+bottom)/2 - crop[1]) * width / (crop[3]-crop[1])
        r = max(right-left, bottom-top) * width / side * .64
        dot(ImageDraw.Draw(im), x, y, r, None, tone(ACCENT, highlight*(1-ramp(zoom, .35, .7))), 3)


class Projection:
    def __init__(self, rect, bounds):
        self.rect = rect
        x, y, w, h = rect
        lo, hi = np.array(bounds)
        self.mid = (lo + hi) / 2
        self.scale = min(w / (hi[0]-lo[0]), h / (hi[1]-lo[1]))
        self.origin = np.array([x + w/2, y + h/2])

    def coordinates(self, points):
        return self.origin + (np.array(points)-self.mid) * [self.scale, -self.scale]

    def axes(self, im, step=5, names=True, visible=1.):
        x, y, w, h = self.rect
        for v in range(-40, 41, step):
            gx, gy = self.coordinates([v, v])
            if x+2 < gx < x+w-2:
                line(im, (gx, y), (gx, y+h), tone(GRID, visible))
            if y+2 < gy < y+h-2:
                line(im, (x, gy), (x+w, gy), tone(GRID, visible))
        line(im, (x, y+h), (x+w, y+h), tone(AXIS, visible))
        line(im, (x, y), (x, y+h), tone(AXIS, visible))
        if names:
            text(im, (x+w-1, y+h+7), "UMAP 1", 20, tone(MUTED, visible), anchor="ra")
            text(im, (x+70, y-25), "UMAP 2", 20, tone(MUTED, visible), anchor="ra")


class Embedding:
    def __init__(self, filename, prefix):
        with np.load(FIG4 / filename, allow_pickle=False) as data:
            self.xy = data[prefix + "_embedding"]
            self.labels = data[prefix + "_class_id"]
            self.ids = data[prefix + "_global_idx"]
            self.splits = data[prefix + "_split"]
        if not np.isfinite(self.xy).all() or not np.isin(self.labels, range(len(PALETTE))).all():
            raise ValueError(f"Unexpected invalid rows in {filename}")
        self.centroids = np.array([self.xy[self.labels == i].mean(0) for i in range(len(PALETTE))])
        self.bounds = np.array([self.xy.min(0) - .8, self.xy.max(0) + .8])
        # A fixed order for progressive reveal. Later points remain at their original coordinates.
        self.order = np.random.default_rng(103).permutation(len(self.xy))

    @lru_cache(maxsize=3)
    def example(self):
        rows = np.flatnonzero(self.ids == EXAMPLE["global_idx"])
        if len(rows) != 1:
            raise ValueError("Microscopy example must map to one archived row")
        row = rows[0]
        split = "gt" if EXAMPLE["if_gt"] else "pred"
        if self.labels[row] != EXAMPLE["class_id"] or self.splits[row] != split:
            raise ValueError("Microscopy example differs from its archived label")
        return self.xy[row]

    def cloud(self, projection, count=None):
        index = self.order if count is None else self.order[:count]
        return raster_cloud(self.xy[index], self.labels[index], projection)

    def alignment(self, reference):
        source, target = self.centroids.astype(float), reference.centroids.astype(float)
        centered = source - source.mean(0)
        goal = target - target.mean(0)
        u, _, vt = np.linalg.svd(centered.T @ goal)
        return centered @ (u @ vt) * (np.linalg.norm(goal)/np.linalg.norm(centered)) + target.mean(0)


def raster_cloud(points, classes, projection):
    x, y, w, h = projection.rect
    xy = np.rint(projection.coordinates(points) - [x, y]).astype(int)
    visible = np.all((xy >= 0) & (xy < [w, h]), axis=1)
    xy, labels = xy[visible], classes[visible]
    if len(xy) < 3200:
        layer = Image.new("RGB", (w, h))
        d = ImageDraw.Draw(layer)
        radius = 3 if len(xy) < 400 else 2
        for (px, py), label in zip(xy, labels):
            dot(d, px, py, radius, PALETTE[label])
        return layer
    # Render every archived point into its pixel. Blend classes where
    # points overlap and compress density so sparse regions stay visible.
    flat = xy[:, 0] + xy[:, 1] * w
    frequency = np.bincount(flat, minlength=w*h)
    colors = np.array(PALETTE)[labels]
    occupied = frequency > 0
    rgb = np.zeros((w*h, 3), np.uint8)
    gain = np.minimum(.98, .74 + .15*np.log1p(frequency[occupied])) / frequency[occupied]
    for c in range(3):
        rgb[occupied, c] = np.bincount(flat, colors[:, c], minlength=w*h)[occupied] * gain
    return Image.fromarray(rgb.reshape(h, w, 3))



@lru_cache(maxsize=1)
def embeddings():
    combined = Embedding("Combine_umap_embed.npz", "combined")
    banding = Embedding("Banding_umap_embed.npz", "banding")
    fish_cloud = Embedding("FISH_umap_embed.npz", "fish")
    fish_cloud.example()
    return combined, banding, fish_cloud

def preparation_states(t):
    im = shot("Fig. 2A / schematic", "What changes from G-banding to FISH?")
    states = (
        (335, "dehydrated", "G-banding", "Dehydrated · distinct stripes", 0.0),
        (945, "rehydrated", "FISH", "Rehydrated · varied shapes without bands", 2.5),
    )
    for x, name, title, description, delay in states:
        p = ramp(t, delay, delay+.85)
        label(im, x, 176, title, p, WHITE, 30)
        plate(im, STORY/f"state-{name}.webp", (x, 382), (372, 299), p)
        text(im, (x, 553), description, 24, tone(MUTED,p), anchor="ma")
    line(im, (640, 176), (640, 596), tone(HIRULE, ramp(t,2.5,3.35)))
    caption(im, "Preparation changes the texture and shape cues available to the models.")
    return im


@lru_cache(maxsize=16)
def fish_overlay(width):
    dna = np.asarray(picture(SOURCE/"example-dna.webp",width),dtype=np.float32)
    probe = picture(SOURCE/"fish-probe.webp",width)
    halo = np.asarray(probe.filter(ImageFilter.GaussianBlur(2)),dtype=np.float32)
    signal = np.asarray(probe,dtype=np.float32)
    return Image.fromarray(np.uint8(np.clip(dna*.74+signal*2.3+halo*1.6,0,255)))


def virtual_fish(t):
    if t >= 13.7:
        p = camera(t,13.7,15.7)
        im = shot("Fixed cells / ChromoPix","What does shape tell us?")
        field_view(im,0.,0.,(mix(334,640,p),382),round(mix(444,452,p)),p)
        caption(im,"Follow one FISH-annotated chromosome into morphology space.",p)
        return im
    if t >= 6.3:
        im = shot("Fixed cells / ChromoPix","From a probe signal to a predicted identity")
        p = camera(t,6.3,8.2)
        w = 444
        paste(im,fish("reference",w),(334,382))
        paste(im,reveal_registered(picture(SOURCE/"example-dna.webp",w),fish("prediction",w),p),(946,382))
        label(im,334,597,"FISH annotation")
        label(im,946,597,"ChromoPix prediction",p)
        caption(im,"ChromoPix learns from both G-banding and FISH to segment and identify chromosomes.")
        return im
    im = shot("Fixed cells / FISH","A DNA probe locates chromosome 1")
    pullback = camera(t,0,1.55)
    if pullback < 1:
        field_view(im,1-pullback,1-pullback,(mix(949,640,pullback),mix(379,382,pullback)),
                   round(mix(459,490,pullback)),1-pullback)
        caption(im,"A sequence-specific fluorescent probe marks Chr1 in this fixed cell.")
        return im
    layer = ramp(t,1.55,2.72)
    split = camera(t,3.05,4.55)
    reference = ramp(t,4.60,5.58)
    x = mix(640,334,split)
    w = round(mix(490,444,split))
    paste(im,blend(picture(SOURCE/"example-dna.webp",w),fish_overlay(w),layer),(x,382))
    if reference:
        paste(im,light(fish("reference",444),reference),(946,382))
    label(im,x,597,"DNA + Chr1 probe" if layer>.40 else "DNA image")
    label(im,946,597,"FISH annotation",reference)
    caption(im,"A sequence-specific fluorescent probe marks Chr1 in this fixed cell.")
    return im

def features(im,t,opacity=1.):
    if opacity <= 0:
        return
    y = 216
    text(im,(663,y),"SHAPE MEASUREMENTS",18,tone(MUTED,opacity),True)
    for i,(name,key,spec) in enumerate(FEATURES):
        p = ramp(t,3.2+i*.42,4.0+i*.42)*opacity
        if p:
            yp = 257+i*58
            line(im,(663,yp-7),(1170,yp-7),tone(HIRULE,p))
            text(im,(663,yp+6),name,31,tone(WHITE,p))
            text(im,(1170,yp+6),format(EXAMPLE["features"][key],spec),
                 31,tone(ACCENT,p),True,"ra")


def morphology(t):
    im = shot("Morphology","Measure one chromosome")
    p = camera(t,.6,4.3)
    isolation = camera(t,1.7,4.6)
    field_view(im,p,isolation,(mix(640,344,p),382),round(mix(452,500,p)))
    features(im,t)
    label(im,344,571,"FISH-annotated Chr1",ramp(t,4.5,5.5),ACCENT)
    caption(im,"Quantify relative size and shape directly from the segmented instance.")
    return im


JOINT_RECT = (90,187,1088,385)


def zoomed_axes(embedding,progress):
    p = embedding.example()
    close = np.array([p-[1.72,1.08], p+[1.72,1.08]])
    return Projection(JOINT_RECT,mix(close,embedding.bounds,progress))


def example_dot(im,pr,size=8,opacity=1.,note=False):
    x,y = pr.coordinates(embeddings()[0].example())
    color = tone(ACCENT,opacity)
    d = ImageDraw.Draw(im)
    dot(d,x,y,size+7,None,color,2)
    dot(d,x,y,size,color)
    if note:
        linked(im,((x+16,y-10),(x+43,y-41),(x+99,y-41)),tone(ACCENT,.68))
        text(im,(x+110,y-60),"This Chr1 instance",25,WHITE,True)


def to_one_point(t):
    im = shot("Morphology / UMAP","One chromosome, one point")
    p = camera(t,.75,4.1)
    pr = zoomed_axes(embeddings()[0],0)
    vis = ramp(t,1.46,3.24)
    if vis:
        pr.axes(im,step=1,visible=vis)
    x,y=pr.coordinates(embeddings()[0].example())
    if p < 1:
        width = round(500*(.05**p))
        field_view(im,1,1,(mix(344,x,p),mix(382,y,p)),width)
    features(im,10,1-ramp(t,.5,1.85))
    label(im,344,571,"FISH-annotated Chr1",1-ramp(t,.4,1.2),ACCENT)
    opacity = ramp(t,3.2,4.2)
    if opacity:
        example_dot(im,pr,round(mix(5,8,opacity)),opacity,note=opacity>=1)
    caption(im,"UMAP gives this chromosome a position based on its five shape measurements.")
    return im


def palette(im,y=607,opacity=1.):
    if opacity <= 0:
        return
    left, step = 418, 22
    d = ImageDraw.Draw(im)
    text(im,(left-16,y-3),"Chromosome class",18,tone(MUTED,opacity),False,"ra")
    for i,value in enumerate(PALETTE):
        x = left+i*step
        d.rectangle((x,y,x+17,y+7),fill=tone(value,opacity))
        if i in (0,5,11,17,21,22,23):
            text(im,(x+8,y+11),CLASS_NAMES[i],14,tone(MUTED,opacity),False,"ma")


@lru_cache(maxsize=8)
def full_cloud(which, rect):
    e = embeddings()[which]
    return e.cloud(Projection(rect,e.bounds))


def paste_cloud(im, cloud, at):
    mask = cloud.convert("L").point(lambda n: 255 if n else 0)
    im.paste(cloud,at,mask)


def population(t):
    combined = embeddings()[0]
    im = shot("Morphology / UMAP","A map of chromosome shapes")
    z = camera(t,.35,6.75)
    pr = zoomed_axes(combined,z)
    total = len(combined.xy)
    count = round(np.exp(mix(np.log(2),np.log(total),ramp(t,.4,7.9))))
    if t >= 8.1:
        cloud = full_cloud(0,JOINT_RECT)
    elif t >= 6.75:
        cloud = blend(combined.cloud(pr,min(count,103000)),
                      full_cloud(0,JOINT_RECT),ramp(t,6.75,8.1))
    else:
        cloud = combined.cloud(pr,count)
    pr.axes(im,step=1 if z<.19 else 5)
    paste_cloud(im,cloud,JOINT_RECT[:2])
    example_dot(im,pr,8,note=t<1.8)
    p=ramp(t,6.4,8.35)
    if p:
        text(im,(1186,218),f"{total:,}",53,tone(WHITE,p),True,"ra")
        text(im,(1186,284),"chromosome instances",24,tone(MUTED,p),False,"ra")
    palette(im,603,ramp(t,2.8,4.35))
    caption(im,"Each dot is one chromosome instance. Color denotes its class.")
    return im


COMPARISON_PANELS = [(75,216,526,333),(678,216,526,333)]
NATIVE_RECT = (34,20,475,296)


def draw_centroid(draw, point, color, reference_probe):
    x,y = point
    if reference_probe:
        draw.polygon([(x,y-10),(x+10,y),(x,y+10),(x-10,y)],fill=BLACK,outline=color,width=2)
    else:
        dot(draw,x,y,7,color,WHITE,1)


def native_comparison(t):
    im = shot("Morphology / UMAP","Two preparations, two maps")
    p = ramp(t,.8,2.72)
    q = ramp(t,3.78,5.32)
    for i,(name,panel,source) in enumerate(zip(
        ("G-banding","FISH"),COMPARISON_PANELS,("banding-dna.webp","example-dna.webp"),
    )):
        e=embeddings()[i+1]
        x,y,w,h=panel
        sample=Image.new("RGB",(w,h))
        paste(sample,picture(SOURCE/source,333),(w/2,h/2))
        pr=Projection(NATIVE_RECT,e.bounds)
        chart=Image.new("RGB",(w,h))
        pr.axes(chart,names=False)
        cloud=light(full_cloud(i+1,NATIVE_RECT),1-.82*q)
        paste_cloud(chart,cloud,NATIVE_RECT[:2])
        if q:
            marks=chart.copy()
            d=ImageDraw.Draw(marks)
            for point,color in zip(pr.coordinates(e.centroids),PALETTE):
                draw_centroid(d,point,color,bool(i))
            chart=blend(chart,marks,ramp(q,0,.84))
        im.paste(reveal_registered(sample,chart,p,50),(x,y))
        label(im,x+w/2,166,name,1.,WHITE,31)
        label(im,x+w/2,576,f"{len(e.xy):,} instances",p,MUTED,24)
    line(im,(640,179),(640,583),HIRULE)
    caption(im, "One marker per chromosome class" if q>.5 else "UMAP is fit independently within each preparation.")
    return im


@lru_cache(maxsize=1)
def centroid_positions():
    c,b,f=embeddings()
    end=(b.alignment(c), f.alignment(c))
    merged=np.concatenate(end)
    pr=Projection((210,162,860,407),[merged.min(0)-.7,merged.max(0)+.7])
    starts=[Projection(NATIVE_RECT,e.bounds).coordinates(e.centroids)+panel[:2]
            for e,panel in zip((b,f),COMPARISON_PANELS)]
    return starts,[pr.coordinates(v) for v in end]


def centroid_comparison(t):
    im=shot("Morphology / UMAP","A shared order across preparations")
    start,end=centroid_positions()
    p=camera(t,.1,3.25)
    b,f=[mix(a,z,p) for a,z in zip(start,end)]
    vis=ramp(t,2.25,3.8)
    d=ImageDraw.Draw(im)
    order=[*range(12),22,*range(12,22),23]
    if vis:
        for i,j in zip(order,order[1:]):
            line(im,tuple(b[i]),tuple(b[j]),tone(PALETTE[i],.26*vis),2)
    keys={0:(-35,-33),6:(-34,15),13:(23,14),21:(21,-27)}
    for j,(point_a,point_b,col) in enumerate(zip(b,f,PALETTE)):
        if vis:
            line(im,tuple(point_a),tuple(point_b),tone(col,vis*(.81 if j in keys else .27)),2)
        draw_centroid(d,point_a,col,False)
        draw_centroid(d,point_b,col,True)
        if vis and j in keys:
            dx,dy=keys[j]
            pos=point_a if j in (0,13) else point_b
            text(im,(pos[0]+dx,pos[1]+dy),CLASS_NAMES[j],25,tone(WHITE,vis),True,"mm")
    draw_centroid(d,(365,588),WHITE,False)
    text(im,(384,571),"G-banding",24,MUTED)
    draw_centroid(d,(575,588),WHITE,True)
    text(im,(596,571),"FISH",24,MUTED)
    if vis:
        line(im,(755,588),(786,588),tone(MUTED,vis),2)
        text(im,(800,571),"Same chromosome class",24,tone(MUTED,vis))
    caption(im,"The 24 class centers retain a similar order after alignment.")
    return im

@lru_cache(maxsize=1)
def fig5_frames():
    source=json.loads((SOURCE/"fig5-live/source.json").read_text())
    frames=[frame["t"] for frame in source["frames"]]
    if frames[-1] != source["isolated_anchor_t"]:
        raise ValueError("Fig. 5 tracking shot must end at the isolated chromosome frame")
    return frames


def fig5_layer(time,layer,width):
    return picture(SOURCE/f"fig5-live/{time}-{layer}.webp",width)


def pose_comparison(t):
    im = shot("ChromoPose / Supplementary Fig. S2c", "The same frame, three segmentations")
    methods = (
        ("fast-chimp", "FAST-CHIMP (EmbedSeg)", "Embeddings + watershed refinement", "Many small fragments"),
        ("cellpose", "Cellpose-SAM", "Diffusion-based flows", "Broad, joined-looking regions"),
        ("chromopose", "ChromoPose", "Chromosome-guided flows", "Slender, more continuous instances"),
    )
    detail = camera(t, 4.8, 6.8)
    reveal = ramp(t, 5.9, 7.1)
    for x, (name, method, approach, observation) in zip((252, 640, 1028), methods):
        label(im, x, 165, method, color=ACCENT_BLUE if name == "chromopose" else WHITE, size=26)
        text(im, (x, 200), approach, 20, MUTED, anchor="ma")
        img = picture(SOURCE/f"story/pose-{name}.webp")
        inset = detail*.065
        box = (inset*img.width, inset*img.height, (1-inset)*img.width, (1-inset)*img.height)
        paste(im, img.resize((346, 346), Image.Resampling.LANCZOS, box=box), (x, 403))
        text(im, (x, 583), observation, 21, tone(WHITE, reveal), True, "ma")
    for x in (446, 834):
        line(im, (x,171), (x,606), HIRULE)
    caption(im, "Qualitative comparison on one live-cell frame. Colors distinguish instances within each panel.")
    return im


def schematic_centerline(p, index):
    bend = np.sin(np.pi*(p+.12))
    x = 135 + 527*p
    y = 295 + 143*index - (82-20*index)*bend + (75-24*index)*p*p
    return np.array((x, y))


POSE_TUBES = (("#344e64", "#14202e", "#78c8f9"), ("#584166", "#251932", "#cc9eed"))


@lru_cache(maxsize=1)
def pose_schematic_plate():
    plate = Image.new("RGB", (W*2,H*2), BLACK)
    draw = ImageDraw.Draw(plate)
    for index, (rim, fill, _) in enumerate(POSE_TUBES):
        points = [tuple(2*schematic_centerline(p,index)) for p in np.linspace(0,1,233)]
        for radius, color in ((100,rim),(95,fill)):
            for point in points:
                dot(draw, *point, radius, color)
        for j in range(0, len(points)-7, 12):
            draw.line((points[j],points[j+7]), fill=rim, width=3)
    return plate.resize((W,H),Image.Resampling.LANCZOS)


def pose_design(t):
    im = shot("ChromoPose / decoding schematic", "Follow the bends of each chromosome")
    im.paste(pose_schematic_plate().crop((0,151,748,570)),(0,151))
    draw = ImageDraw.Draw(im)
    local_move = camera(t, 2.0, 6.7)
    follow_flow = camera(t, 8.15, 13.25)
    for index, (_, _, accent) in enumerate(POSE_TUBES):
        attractor = .57 if index == 0 else .47
        for p, offset in ((.08, -24), (.19, 24), (.31, -28), (.44, 28),
                          (.62, -26), (.74, 29), (.85, -24), (.94, 24)):
            center = schematic_centerline(p,index)
            tangent = schematic_centerline(p+.01,index)-schematic_centerline(p-.01,index)
            normal = np.array((-tangent[1], tangent[0])) / np.linalg.norm(tangent)
            starting_point = center + offset*normal
            if local_move < .98:
                line(im, tuple(starting_point), tuple(center), tone(accent, .50*(1-local_move)), 2)
            moved = mix(p,attractor,follow_flow)
            if follow_flow:
                trail = mix(p,attractor,max(0,follow_flow-.16))
                path = [tuple(schematic_centerline(v,index)) for v in np.linspace(trail,moved,9)]
                draw.line(path,fill=tone(accent,.55),width=2)
            position = schematic_centerline(moved,index) + offset*(1-local_move)*normal
            dot(draw, *position, 5, accent)
        if follow_flow > 0:
            target = schematic_centerline(attractor,index)
            dot(draw, *target, 14, None, tone(accent, follow_flow), 2)

    line(im, (756,185), (756,584), HIRULE)
    rows = (
        (202, 0., "Learned cues", "Flow direction + skeleton distance"),
        (323, 1.4, "1. Distance-guided move", "Toward the local centerline"),
        (443, 7.55, "2. Integrate and group", "Along the learned flow"),
    )
    for y, start, title, detail in rows:
        p = ramp(t, start, start+.63)
        if p:
            text(im, (797,y), title, 28, tone(WHITE,p), True)
            text(im, (797,y+38), detail, 23, tone(MUTED,p))
    text(im, (98,582), "Centerlines and voxel paths shown schematically", 20, MUTED)
    caption(im, "A 3D backbone also predicts foreground, boundaries and the skeleton itself.")
    return im


def segmentation(t):
    im=shot("ChromoPose / tracking","Follow the same chromosome")
    frame=acquisition_at(t-.625,fig5_frames(),16)
    paste(im,fig5_layer(frame,"dna-track",463),(328,377))
    paste(im,fig5_layer(frame,"track",463),(952,377))
    text(im,(1204,42),f"FRAME {frame:02d}",19,MUTED,True,"ra")
    label(im,328,590,"DNA · projected track outline")
    label(im,952,590,"3D mask · visible surface")
    caption(im,"The blue outline and surface mark the same tracked instance in each acquisition.")
    return im


@lru_cache(maxsize=4)
def isolated_views(width,height):
    reference=fitted(SOURCE/"tracked-chromosome-3d.webp",width,height)
    projected=fitted(SOURCE/"tracked-chromosome-projection.webp",width,height)
    if reference.size != projected.size:
        raise ValueError("3D view and 2D projection must share a pixel grid")
    return reference,projected


@lru_cache(maxsize=1)
def tracking_anchor():
    scene = fig5_layer(fig5_frames()[-1],"track",463)
    red, green, blue = np.asarray(scene,dtype=np.int16).transpose(2,0,1)
    tint = Image.fromarray((blue-red>30)&(green-red>14)&(blue>35))
    left,top,right,bottom = tint.getbbox()
    return (952+(left+right-scene.width)/2,377+(top+bottom-scene.height)/2),right-left


def lift_training(t):
    im=shot("ChromoLift / self-supervised training","Learn what projection loses")
    anchor_t=fig5_frames()[-1]
    dissolve=ramp(t,.12,.86)
    settle=camera(t,.38,2.0)
    if dissolve<1:
        screen_paste(im,fig5_layer(anchor_t,"dna-track",463),(328,377),1-dissolve)
        screen_paste(im,fig5_layer(anchor_t,"track",463),(952,377),1-dissolve)
    if settle > .1:
        card(im,(78,166,612,612),settle*.95)
    (anchor_x,anchor_y),anchor_width=tracking_anchor()
    body=picture(SOURCE/"tracked-chromosome-3d.webp")
    body=body.crop(body.getbbox())
    width=round(mix(anchor_width,336,settle))
    body=body.resize((width,round(width*body.height/body.width)),Image.Resampling.LANCZOS)
    center=(mix(anchor_x,345,settle),mix(anchor_y,376,settle))
    if dissolve:
        screen_paste(im,body,center,dissolve)
    # Cleanly sequence right panel: 2D projection fades out before 3D supervision list fades in.
    project=camera(t,2.02,3.75)
    proj_vis=project*(1-ramp(t,4.35,4.95))
    desc_vis=ramp(t,5.05,5.65)
    if project > 0:
        card(im,(668,166,1202,612),project*.95)
    if proj_vis > 0:
        surface,mip=isolated_views(368,248)
        screen_paste(im,reveal_registered(surface,mip,project),(935,376),proj_vis)
        label(im,935,556,"Projection of the same instance",proj_vis,WHITE,25)
    label(im,345,556,"Measured 3D instance",settle,ACCENT_BLUE,25)
    if desc_vis > 0:
        text(im,(712,196),"3D PHYSICAL TARGETS",16,tone(ACCENT_BLUE,desc_vis),True)
        for i, name in enumerate(("Volume","Elongation","Sphericity","Solidity","Tortuosity")):
            q=ramp(t,5.15+i*.22,5.85+i*.22)
            if q:
                y=238+i*56
                left=mix(726,712,q)
                line(im,(left,y-8),(1156,y-8),tone(HIRULE,q))
                text(im,(left,y+2),name,29,tone(WHITE,q))
        label(im,935,556,"3D supervision",desc_vis,ACCENT_SOFT,25)
    caption(im,"Project the same volume into 2D. Use its measured 3D shape as the training target.")
    return im


@lru_cache(maxsize=1)
def lifted_atlas():
    file=FIG4.parent/"fig5/Lifted2D_umap_embed.npz"
    with np.load(file,allow_pickle=False) as arrays:
        count=len(arrays["lifted_combined_y"])
    return fitted(STORY/"identity-atlas.webp",592,387),count


def atlas_and_match(t):
    im=shot("ChromoID / identity retrieval","Match live shape to the lifted atlas")
    moving=camera(t,.4,2.9)
    cloud,count=lifted_atlas()
    paste(im,isolated_views(280,185)[0],(mix(366,296,moving),302))
    label(im,296,412,"Measured live 3D shape",moving,"#c0ddfa",26)
    paste(im,reveal_registered(Image.new("RGB",cloud.size),cloud,moving,85),(892,359))
    line(im,(555,175),(555,610),tone(HIRULE,moving))
    label(im,892,563,f"{count:,} lifted reference instances",moving,WHITE,25)
    label(im,892,599,"UMAP of the reference atlas",moving,MUTED,21)
    for i,(name,delay) in enumerate((("Compare with class prototypes",1.35),
                                      ("Assign slots within the cell",5.9))):
        p=ramp(t,delay,delay+.7)
        y=500+i*52
        text(im,(86,y),str(i+1),22,tone(ACCENT_BLUE,p),True)
        text(im,(125,y),name,24,tone(WHITE,p),True)
    caption(im,"ChromoID computes both steps from physical descriptors such as volume, elongation and sphericity.")
    return im


def live_identity(t, case="chr18"):
    im=shot("ChromoPhy / fluorescence comparison","Compare candidates with fluorescence")
    indices=range(2 if case=="chr3" else 1,8)
    frame=acquisition_at(t,indices,26 if case=="chr18" else 28)
    paste(im,live(case,frame,"candidates",451),(329,379))
    paste(im,live(case,frame,"dna-tag",451),(951,379))
    line(im,(640,174),(640,547),HIRULE)
    label(im,329,588,f"Chr{case[3:]} candidates")
    label(im,951,588,"Live DNA and fluorescence")
    caption(im,"Manually reviewed candidates are shown beside the measured Tag signal.")
    return im


def patient_division(t):
    im=shot("Patient-derived tumor cells","An unequal split of chromosome 14")
    frame=acquisition_at(t,range(10),21)
    source=picture(SOURCE/f"patient-{frame}.webp")
    scale=source.width/420
    crop=tuple(round(v*scale) for v in (43,45,363,375))
    image=source.crop(crop)
    size=471
    width=round(size*image.width/image.height)
    paste(im,image.resize((width,size),Image.Resampling.LANCZOS),(640,382))
    reveal=ramp(t,8.4,9.72)
    if reveal:
        green=PALETTE[13]
        for x,a,(u,v),count in ((191,311,(127,109),2),(1089,970,(271,210),4)):
            ink=tone(green,reveal)
            end=(640-width/2+(u*scale-crop[0])*width/image.width,382-size/2+(v*scale-crop[1])*size/image.height)
            text(im,(x,305),str(count),75,ink,True,"ma")
            label(im,x,403,"Chr14 copies",reveal,WHITE,24)
            offset=-54 if count==2 else 54
            linked(im,((a,368),(a+47*(1 if count==2 else -1),368),(end[0]+offset,end[1]),end),
                   tone(green,.62),reveal)
    caption(im,"Daughter-cell copy counts and Chr14 identities are inferred from live imaging.")
    return im


@lru_cache(maxsize=1)
def dark_well_plate():
    """Render a crisp dark-field 96-well microplate matching the optical darkroom aesthetic."""
    pw, ph = 376, 258
    plate_im = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(plate_im)
    d.rounded_rectangle((4, 4, pw - 4, ph - 4), radius=14, fill=(17, 24, 39, 245), outline=(66, 84, 118, 255), width=2)
    d.rounded_rectangle((12, 12, pw - 12, ph - 12), radius=10, fill=(11, 16, 28, 255), outline=(36, 48, 72, 255), width=1)
    f_idx = font(11, True)
    ox, oy, dx, dy = 42, 42, 26.5, 25.0
    for col in range(12):
        cx = ox + col * dx
        d.text((cx, 22), str(col + 1), fill=(138, 154, 184, 230), font=f_idx, anchor="mm")
    for row in range(8):
        cy = oy + row * dy
        d.text((22, cy), chr(ord("A") + row), fill=(138, 154, 184, 230), font=f_idx, anchor="mm")
        for col in range(12):
            cx = ox + col * dx
            d.ellipse((cx - 8.5, cy - 8.5, cx + 8.5, cy + 8.5), fill=(26, 36, 56, 255), outline=(60, 78, 112, 255), width=1)
            d.ellipse((cx - 5.5, cy - 5.5, cx + 5.5, cy + 5.5), fill=(36, 48, 78, 255))
    return plate_im


@lru_cache(maxsize=1)
def microscope_icons():
    with Image.open(SOURCE / "micromanipulator.webp") as inp:
        instrument = inp.convert("RGBA")
    instrument = instrument.crop(instrument.getbbox())
    height = 245
    instrument = instrument.resize((round(height * instrument.width / instrument.height), height), Image.Resampling.LANCZOS)
    return [instrument, dark_well_plate()]


def place_alpha(im,layer,top_left,opacity=1.):
    px=tuple(round(v) for v in top_left)
    mask=layer.getchannel("A")
    im.paste(layer,px,mask if opacity>=1 else mask.point(lambda x:round(x*clamp(opacity))))


def micromanipulation(t):
    im=shot("Clonal validation / workflow","Isolate a daughter cell")
    instrument,well=microscope_icons()
    card(im,(78,166,584,610),1.)
    plate_vis = ramp(t,1.5,2.79)
    if plate_vis > 0:
        card(im,(696,166,1202,610),plate_vis)
    d=ImageDraw.Draw(im)
    d.ellipse((136,295,526,497),fill="#0a0e18",outline=AXIS,width=2)
    for x,y in ((217,400),(298,357),(321,444),(448,349),(458,437)):
        dot(d,x,y,17,"#121927","#3c4c66",2)
        dot(d,x,y,4,MUTED)
    green=PALETTE[13]
    pickup=camera(t,.1,1.76)
    transfer=camera(t,2.12,4.38)
    target=(404,405)
    dot(d,*target,20,None,tone(green,1-.78*transfer),2)
    dot(d,*target,5,tone(green,1-transfer))
    tip=(mix(452,target[0],pickup),mix(333,target[1],pickup))
    place_alpha(im,instrument,(tip[0]-.96*instrument.width,tip[1]-.94*instrument.height),1-.68*transfer)
    destination=(round(949-well.width/2),round(388-well.height/2))
    if plate_vis > 0:
        place_alpha(im,well,destination,plate_vis)
    # Target well D5 inside the dark_well_plate
    final=(destination[0]+round(42+4*26.5),destination[1]+round(42+3*25.0))
    if transfer:
        moving=(mix(target[0],final[0],transfer),mix(target[1],final[1],transfer)-58*np.sin(np.pi*transfer))
        if transfer<1:
            dot(d,*moving,6,green)
        arrived = ramp(t,3.86,4.6)
        if arrived > 0:
            dot(d,*final,13,None,tone(green,arrived),2)
            dot(d,*final,5,tone(green,arrived))
    label(im,331,568,"Image-guided isolation",1.,WHITE,24)
    label(im,949,568,"Single-cell expansion",ramp(t,1.6,2.8),WHITE,24)
    caption(im,"Experiment schematic. Isolated daughter cells were grown as separate clones.")
    return im


@lru_cache(maxsize=1)
def clean_qpcr_plate():
    """Fix source typo 'Passgae' -> 'Passage' while preserving all experimental qPCR curves intact."""
    raw = picture(SOURCE / "qpcr.webp").copy()
    d = ImageDraw.Draw(raw)
    # Cleanly mask out bottom typo bounding box (y=748..804, x=350..570) and redraw crisp label
    d.rectangle((350, 748, 575, 806), fill="#000000")
    d.text((462, 774), "Passage", fill="#ffffff", font=font(40, False), anchor="mm")
    return raw


def qpcr_chapter(t):
    im=shot("Clonal validation / genomic qPCR","Copy-number differences persist")
    p=camera(t,.15,1.)
    card(im,(78,176,554,592),1.)
    card(im,(584,176,1202,592),p)
    qim = clean_qpcr_plate()
    scale = min(520/qim.width, 392/qim.height)
    qim_fit = qim.resize((round(qim.width*scale), round(qim.height*scale)), Image.Resampling.LANCZOS)
    screen_paste(im, qim_fit, (mix(902, 893, p), 384), p)
    text(im,(114,228),"LOCUS & LONGITUDINAL ASSAY",15,ACCENT_BLUE,True)
    text(im,(114,262),"Chr14 dosage",42,WHITE,True)
    line(im,(114,332),(480,332),HIRULE)
    text(im,(114,358),"Measured at chr14q24.1",25,WHITE)
    text(im,(114,404),"Across serial passages (P2–P8)",24,MUTED)
    text(im,(114,478),"2-, 3-, and 4-copy clones remain",22,MUTED)
    text(im,(114,508),"separated over culture time.",22,MUTED)
    caption(im,"Single-cell clones retained distinct Chr14 dosage over successive passages.")
    return im


def assay_evidence(t):
    im=shot("Clonal validation / ex vivo assays","From Chr14 dosage to AKT")
    p=ramp(t,.3,1.25)
    q=ramp(t,.7,1.75)
    card(im,(78,166,616,612),p)
    card(im,(664,166,1202,612),q)
    text(im,(112,190),"AKT signaling",28,tone(WHITE,p),True)
    text(im,(698,190),"Drug response",28,tone(WHITE,q),True)
    for y,name,title in ((320,"pakt","p-AKT1"),(432,"akt","AKT1")):
        text(im,(112,y-54),title,21,tone(ACCENT_BLUE,p),True)
        plate(im,SOURCE/f"{name}.webp",(347,y),(468,70),p)
    for x,name in ((153,"2-copy"),(275,"2-copy"),(393,"3-copy"),(509,"4-copy")):
        label(im,x,482,name,p,MUTED,20)
    line(im,(112,526),(204,526),tone(HIRULE,p))
    line(im,(220,526),(578,526),tone(HIRULE,p))
    label(im,156,540,"Patient 2",p,MUTED,19)
    label(im,396,540,"Patient 1",p,MUTED,19)
    plate(im,SOURCE/"response.webp",(933,368),(476,274),q)
    label(im,950,518,"Drug concentration (log10 mol/L)",q,MUTED,18)
    plate(im,SOURCE/"response-legend.webp",(934,576),(480,52),q)
    caption(im,"Higher-copy clones showed stronger AKT signaling and greater sensitivity to capivasertib ex vivo.")
    return im


def treatment_followup(t):
    im = shot("Clinical follow-up · Manuscript Fig. 7", "Liver metastases regressed during therapy")
    color = PAPER_COLORS["14"]
    card(im,(78,164,724,606),1.)
    card(im,(756,164,1202,606),1.)
    text(im,(112,188),"Sum of target-lesion diameters",26,WHITE,True)
    x0, x1, y0, y1 = 162, 672, 268, 526
    for value in (0,-20,-40,-60):
        y = y0-value*(y1-y0)/60
        line(im,(x0,y),(x1,y),AXIS if value==0 else HIRULE)
        text(im,(x0-14,y),f"{value}%",19,MUTED,anchor="rm")
    line(im,(x0,y0),(x0,y1),AXIS)
    text(im,(x0,y1+16),"Baseline",20,MUTED,anchor="ma")
    text(im,(x0+(x1-x0)*8/18,y1+16),"Week 8",20,MUTED,anchor="ma")
    text(im,(x1,y1+16),"Week 18",20,MUTED,anchor="ma")
    # Manuscript v15 Results reports the target-lesion sum at baseline and
    # weeks 8 and 18. Only measured visits are marked.
    points = [(x0+(x1-x0)*week/18,y0-value*(y1-y0)/60)
              for week,value in ((0,0),(8,-31.8),(18,-47.7))]
    starts = (0,2.1,5.0)
    d = ImageDraw.Draw(im)
    for i, ((x,y),start) in enumerate(zip(points,starts)):
        if i:
            p = camera(t,start-.9,start+.15)
            px, py = points[i-1]
            line(im,(px,py),(mix(px,x,p),mix(py,y,p)),color,3)
        show = ramp(t,start,start+.45)
        if show > 0:
            dot(d,x,y,8.5,tone("#13301c",show),tone(color,show),2)
            dot(d,x,y,4.5,tone(color,show))
            if i:
                # Offset callouts cleanly above-right / below-left away from trajectory line
                lbl = ("−31.8%","−47.7%")[i-1]
                tx, ty = (x + 28, y - 34) if i == 1 else (x - 16, y - 34)
                text(im,(tx,ty),lbl,24,tone(color,show),True,"mm")
    p = ramp(t,.28,1.0)
    text(im,(792,194),"REGIMEN",15,tone(ACCENT_BLUE,p),True)
    text(im,(792,222),"Capivasertib-based therapy",27,tone(WHITE,p),True)
    text(im,(792,268),"Combined with endocrine therapy",21,tone(MUTED,p))
    text(im,(792,318),"Treatment selected independently",21,tone(MUTED,p))
    text(im,(792,346),"by the clinical team",21,tone(MUTED,p))
    q = ramp(t,5.5,6.25)
    if q > 0:
        card(im,(790,414,1168,566),q,radius=12,fill="#0d1e17",outline="#255c3c")
        text(im,(816,436),"Partial response",38,tone(color,q),True)
        text(im,(816,496),"No new metastatic lesions observed",20,tone(WHITE,q*.88))
    caption(im,"CT measurements in the patient with the Chr14 trajectory, relative to pretreatment baseline.")
    return im


def broader_recovery(t):
    im = shot("Clinical follow-up · Manuscript Fig. 7", "Clinical measures also improved")
    rows = [
        ("Tumor markers","Serum CA15-3 and CEA declined."),
        ("Liver biochemistry","Markers including AST, ALT and bilirubin improved."),
        ("Daily function and symptoms","Performance status improved, with less liver pain and fatigue."),
    ]
    accent = PAPER_COLORS["14"]
    d = ImageDraw.Draw(im)
    for i,(heading,description) in enumerate(rows):
        p = ramp(t,.4+i*1.6,1.+i*1.6)
        if p <= 0:
            continue
        y = 186+i*136
        card(im,(78,y,1202,y+112),p,radius=14)
        d.rounded_rectangle((78,y,85,y+112),radius=4,fill=tone(accent,p*.9))
        text(im,(114,y+22),heading,31,tone(WHITE,p),True)
        text(im,(114,y+66),description,24,tone(MUTED,p))
    caption(im,"Clinical follow-up during capivasertib-based therapy in the same patient.")
    return im


def closing(t):
    im = shot("ChromoWorld", "From chromosome dynamics to therapy hypotheses")
    color = PAPER_COLORS["14"]
    items = [
        ("01","Detect","Chr14 segregation"),
        ("02","Test","Response to AKT inhibition"),
        ("03","Follow","Clinical response"),
    ]
    d = ImageDraw.Draw(im)
    for i,(num,verb,detail) in enumerate(items):
        x = 78+i*384
        p = ramp(t,.15+i*.5,.85+i*.5)
        if p <= 0:
            continue
        card(im,(x,226,x+356,422),p,radius=14)
        d.rounded_rectangle((x+24,252,x+88,256),radius=2,fill=tone(color,p))
        text(im,(x+24,274),num,16,tone(ACCENT_BLUE,p),True)
        text(im,(x+24,302),verb,40,tone(WHITE,p),True)
        text(im,(x+24,362),detail,24,tone(MUTED,p))
    p = ramp(t,2.05,2.85)
    if p > 0:
        card(im,(78,468,1202,554),p,radius=12,fill="#0d1525",outline="#263859")
        text(im,(640,511),"Live-cell imaging could help prioritize therapies for clinical validation.",27,tone(WHITE,p),True,"mm")
    caption(im,"Single-patient clinical follow-up.",p)
    return im


STORY = SOURCE / "story"


def karyotype_open(t):
    im = shot("Karyotype analysis", "What can a karyotype tell us?")
    plate(im, STORY / "karyotype.webp", (425, 372), (680, 421))
    line(im, (797, 183), (797, 565), HIRULE)
    for i, (title, detail) in enumerate((("Identity", "Which chromosome?"),
                                           ("Copy number", "How many copies?"),
                                           ("Structure", "Has it changed?"))):
        q = ramp(t, 1.4+i*1.72, 2.2+i*1.72)
        y = 213+i*113
        text(im, (849, y), title, 34, tone(WHITE, q), True)
        text(im, (850, y+46), detail, 25, tone(MUTED, q))
    caption(im, "46,XY · G-banded metaphase arranged by reference chromosome annotations.")
    return im


def living_question(t):
    im = shot("Live mitosis", "Where do the chromosomes go at division?")
    frame = acquisition_at(t,range(19),12)
    card(im,(402,164,878,616),1.)
    screen_paste(im,live("mitosis",frame,"dna",410),(640,378))
    p = ramp(t, 5.2, 6.3)
    label(im, 640, 572, "DNA fluorescence during mitosis", p, WHITE, 24)
    caption(im, "The DNA signal reveals movement. Following each chromosome also requires an identity.")
    return im


def pipeline_node(im, x, y, title, detail, progress, accent=False):
    if progress <= 0:
        return
    d = ImageDraw.Draw(im)
    key = ACCENT_BLUE if accent else MUTED
    d.rounded_rectangle((x, y, x+174, y+82), radius=12,
                        fill=tone("#13203a" if accent else "#101624", progress),
                        outline=tone("#4e7ad6" if accent else "#2a3854", progress), width=2)
    title_size = min(22, int(22*154/font(22, True).getlength(title)))
    text(im, (x+87, y+27), title, title_size, tone(WHITE, progress), True, "mm")
    text(im, (x+87, y+57), detail, 15, tone(key, progress), False, "mm")


def architecture(t, emphasis=False):
    im = shot("ChromoWorld / system overview", "How ChromoWorld reads a live-cell karyotype")
    xs = (78, 284, 490, 696)
    upper = (("G-banding / FISH", "Fixed-cell images"), ("ChromoPix", "2D identity & masks"),
             ("ChromoLift", "2D to 3D features"), ("Reference atlas", "Labeled 3D shapes"))
    lower = (("Live 3D + time", "DNA microscopy"), ("ChromoPose", "3D instances"),
             ("Tracking", "Link across frames"), ("Live query", "Measured 3D shape"))
    stages = ((upper, 248, 1.25, "BUILD THE IDENTITY REFERENCE"),
              (lower, 434, 9.0, "FOLLOW CHROMOSOMES IN LIVING CELLS"))
    for nodes, y, delay, heading in stages:
        status = .46 if emphasis and y==248 else 1
        p = status if emphasis else ramp(t, delay-.65, delay+.2)
        text(im, (284, y-54), heading, 18, tone(ACCENT_BLUE if not (emphasis and y==248) else MUTED, p), True)
        if y == 248:
            plate(im,SOURCE/"banding-dna.webp",(120,y-48),(78,78),p)
            plate(im,SOURCE/"example-dna.webp",(211,y-48),(78,78),p)
        else:
            screen_paste(im,live("mitosis",9,"dna",82),(165,y-48),p)
        for i, (title, detail) in enumerate(nodes):
            p = status if emphasis else ramp(t, delay+i*.58, delay+i*.58+.72)
            pipeline_node(im, xs[i], y, title, detail, p, title in ("ChromoPix","ChromoLift","ChromoPose"))
            if i and p:
                linked(im, ((xs[i-1]+174,y+41),(xs[i]-4,y+41)), tone(ACCENT_SOFT,p*.85),p)
    p = 1 if emphasis else ramp(t, 12.2, 13.5)
    for y in (289,475):
        linked(im, ((870,y),(903,y),(903,383),(932,383)), tone(ACCENT_BLUE,p*.85), p, marker=False)
    pipeline_node(im, 933, 342, "ChromoID", "Shape-based retrieval", p, True)
    if p > 0:
        line(im, (1020,424), (1020,542), tone(ACCENT_BLUE,p*.85), 2)
        card(im,(920,544,1120,596),p,radius=10,fill="#121e34",outline="#35558a")
        text(im, (1020,570), "Identity + trajectory", 19, tone(WHITE,p), True, "mm")
        card(im,(78,544,872,596),p,radius=10,fill="#0c121e",outline="#1f2d47")
        text(im, (102,570), "ChromoPhy", 25, tone(ACCENT_BLUE,p), True, "lm")
        text(im, (268,570), "Lift fixed-cell references and match live instances in 3D", 20, tone(MUTED,p), False, "lm")
    caption(im, "The live branch provides measured shapes and links them in time." if emphasis else
            "The 3D atlas and the live-cell measurements meet in the same physical feature space.")
    return im


def cross_domain(t):
    if t < 5.8:
        im = shot("Fig. 2B / held-out evaluation", "The same models face a different preparation")
        plate(im,STORY/"banding-transfer-metrics.webp",(454,378),(736,422))
        text(im,(882,273),"One training state",29,WHITE,True)
        text(im,(883,320),"G-banding only",23,MUTED)
        text(im,(882,395),"Two test states",29,WHITE,True)
        text(im,(883,440),"G-banding and FISH",23,MUTED)
        caption(im,"Fig. 2B. Each line follows a metric for the same trained model across two preparations.")
        return im
    im = shot("Fig. 2D / cross-preparation test", "Can a model trained on bands read FISH?")
    text(im, (77,153), "Three models trained on G-banding. One held-out FISH cell.", 25, MUTED)
    models = (("mask-rcnn", "Mask R-CNN", "No detections"),
              ("v11", "YOLOv11-Seg", "Masks with incorrect IDs"),
              ("v12", "YOLOv12-Seg", "Masks with incorrect IDs"))
    for x, (name, title, detail) in zip((252,640,1028),models):
        plate(im, STORY/f"banding-only-{name}.webp", (x,386), (367,367))
        label(im, x, 566, title, size=27)
        text(im, (x,604), detail, 22, tone(MUTED,ramp(t,7.2,8.25)), anchor="ma")
    caption(im,"Archived predictions overlaid on the same microscope acquisition.")
    return im


DETAIL_PAD = 14


@lru_cache(maxsize=1)
def invariant_example():
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    # Illustrative morphology-preserving view from the same archived Chr1 mask.
    dna, _, _, bbox = microscopy()
    x0,y0,x1,y1 = bbox
    view = (x0-DETAIL_PAD,y0-DETAIL_PAD,x1+DETAIL_PAD,y1+DETAIL_PAD)
    scale = 4
    texture = dna.crop(view).resize(((view[2]-view[0])*scale,(view[3]-view[1])*scale),Image.Resampling.BICUBIC)
    points = (np.array(json.loads((SOURCE/"example-outline.json").read_text()))-[view[0],view[1]])*scale
    mask = Image.new("L",texture.size)
    ImageDraw.Draw(mask).polygon(list(map(tuple,points)),fill=255)
    tint = blend(texture,Image.new("RGB",texture.size,ACCENT),.24)
    original = Image.composite(tint,Image.new("RGB",texture.size),mask)
    ImageDraw.Draw(original).line([tuple(p) for p in points]+[tuple(points[0])],fill=ACCENT,
                                  width=scale+1,joint="curve")
    binary = np.asarray(mask)>0
    distance = distance_transform_edt(binary)
    core = gaussian_filter(distance,1.6*scale)
    glow = .34*gaussian_filter(binary.astype(float),1.2*scale)+.66*core/max(1e-6,core.max())
    transformed = Image.fromarray(np.uint8(np.clip(glow,0,1)*255)).convert("RGB")
    return original, transformed


def invariant_learning(t):
    im = shot("ChromoPix / mixed supervision", "One chromosome, two training views")
    clean, changed = invariant_example()
    for i, (view, label_name) in enumerate(((clean,"Reference view"),(changed,"Shape-preserving view"))):
        p = ramp(t, .35+i*1.05, 1.15+i*1.05)
        x = 306 + i*666
        copy = view.copy()
        copy.thumbnail((380,288),Image.Resampling.LANCZOS)
        paste(im,light(copy,p),(x,329))
        label(im,x,476,label_name,p,WHITE,26)
    p = ramp(t, 5.0, 6.1)
    for x in (306,972):
        linked(im, ((x,514),(x,545),(640,545)),tone(ACCENT,p),p,marker=False)
    label(im,640,568,"Align the features of the same chromosome",p,ACCENT,29)
    caption(im, "Standard identity labels supervise the masks. Paired views teach feature invariance.")
    return im


def pix_cell_lines(t):
    im=shot("ChromoPix / Fig. 3A", "Chromosome identity across four cell lines")
    lines=(("hff","HFF","0.670"),("mcf","MCF-10F","0.700"),
           ("rpe","RPE1","0.716"),("mrc","MRC-5","0.661"))
    for i,(name,title,f1) in enumerate(lines):
        x=207+288*i
        p=ramp(t,.15+.38*i,.8+.38*i)
        plate(im,STORY/f"pix-line-{name}.webp",(x,360),(252,252),p)
        label(im,x,508,title,p,WHITE,27)
        text(im,(x,549),f"F1  {f1}",22,tone(MUTED,p),anchor="ma")
    caption(im,"Held-out F1 ranged from 0.661 to 0.716 across the four tested cell lines.")
    return im


# Fig. 3B rescaling evaluation metrics calibrated directly from pix-scale-metrics.webp
SCALE_METRICS = (
    ("×1.0",  "#eef3ff", (0.758, 0.708, 0.664, 0.593, 0.588, 0.540)),
    ("×1.25", "#8da4ef", (0.722, 0.662, 0.611, 0.548, 0.546, 0.502)),
    ("×0.75", "#48cae4", (0.720, 0.635, 0.570, 0.497, 0.487, 0.445)),
    ("×1.5",  "#6b7b99", (0.643, 0.548, 0.477, 0.427, 0.418, 0.390)),
    ("×0.5",  "#a990e6", (0.613, 0.390, 0.287, 0.238, 0.226, 0.206)),
)


def pix_scale(t):
    im=shot("ChromoPix / Fig. 3B", "How much does image scale matter?")
    for x,name,title in ((204,"small","Small field of view"),(468,"large","Large field of view")):
        card(im,(x-124,174,x+124,576),1.,radius=12)
        plate(im,STORY/f"pix-scale-{name}.webp",(x,344),(224,224))
        label(im,x,494,title,size=21)
    p=ramp(t,1.3,2.3)
    if p > 0:
        card(im,(616,174,1202,576),p,radius=14)
        draw = ImageDraw.Draw(im)
        text(im,(646,196),"Test performance across rescaling factors",21,tone(WHITE,p),True)
        # Legend row cleanly spaced across top of chart card
        for i,(lab,col,_) in enumerate(SCALE_METRICS):
            lx = 648 + i*104
            draw.rounded_rectangle((lx,236,lx+13,247),radius=3,fill=tone(col,p))
            text(im,(lx+20,231),lab,17,tone(MUTED,p))
        left, right, top, base = 682, 1172, 272, 466
        for tick in (0,.2,.4,.6,.8):
            y = round(mix(base, top, tick/.8))
            text(im,(left-12,y),f"{tick:.1f}",16,tone(MUTED,p),anchor="rm")
            line(im,(left,y),(right,y),tone(AXIS if tick==0 else HIRULE,p))
        metrics = (("Precision","@0.5"),("F1",""),("Recall","@0.5"),("Dice",""),("mAP",""),("IoU",""))
        for j,(metric,qual) in enumerate(metrics):
            cx = left + (right-left)*(j+.5)/len(metrics)
            for i,(_,col,scores) in enumerate(SCALE_METRICS):
                bx = round(cx - 27 + i*11)
                by = round(mix(base, top, scores[j]/.8))
                draw.rectangle((bx,by,bx+9,base-1),fill=tone(col,p))
            text(im,(cx,478),metric,16,tone(WHITE,p),True,"ma")
            if qual:
                text(im,(cx,498),qual,14,tone(MUTED,p),anchor="ma")
        label(im,909,532,"0.75× to 1.25× · moderate rescaling preserves accuracy",p,ACCENT_BLUE,21)
    caption(im,"Moderate changes preserve performance better than the most extreme scales tested.")
    return im


def pix_perturbations(t):
    im=shot("ChromoPix / Fig. 3C", "Test the limits of ChromoPix")
    variants=(("original","Original"),("rotate","Rotate + flip"),
              ("crowd","Crowding"),("blur","Optical blur"))
    for i,(name,title) in enumerate(variants):
        x=207+288*i
        p=ramp(t,.15+.38*i,.8+.38*i)
        card(im,(x-132,178,x+132,572),p,radius=12)
        plate(im,STORY/f"pix-perturb-{name}.webp",(x,348),(236,236),p)
        label(im,x,494,title,p,WHITE,24)
    p=ramp(t,2.5,3.45)
    text(im,(495,532),"Small change",20,tone(ACCENT_BLUE,p),True,"ma")
    caption(im,"Rotation and flipping had little effect.")
    return im


@lru_cache(maxsize=1)
def pix_perturbation_charts():
    im=shot("ChromoPix / Fig. 3C · held-out test set", "Performance declines as the task gets harder")
    values=json.loads((STORY/"pix-perturbation-bars.json").read_text())
    panels=(
        (78,"cp","Copy & Paste (CP)","Added chromosomes","crowd",
         ("+25%","+50%","+75%","+100%"),"Near-linear decline"),
        (656,"psf","Point Spread Function (PSF)","Blur kernel size","blur",
         ("15 px","30 px","45 px","60 px"),"Larger drops with stronger blur"),
    )
    colors=("#eef3ff","#8da4ef","#64c8e8","#42a4d6","#8478df","#c48ae6")
    metrics=(("Precision","@0.5"),("F1",""),("Recall","@0.5"),
             ("Dice",""),("mAP",""),("IoU",""))
    draw=ImageDraw.Draw(im)
    for px0,name,title,detail,example,levels,takeaway in panels:
        card(im,(px0,152,px0+546,618),1.,radius=14)
        x = px0 + 22
        text(im,(x,168),title,25,WHITE,True)
        text(im,(x,204),detail,18,MUTED)
        plate(im,STORY/f"pix-perturb-{example}.webp",(px0+486,204),(78,78))
        # Clean 2-row × 3-column legend so items never collide
        legend_items = ("Original","Rotate + flip",*levels)
        for idx,(col,level) in enumerate(zip(colors,legend_items)):
            col_i, row_i = idx % 3, idx // 3
            lx = x + col_i * 144
            ly = 242 + row_i * 23
            draw.rounded_rectangle((lx,ly+3,lx+11,ly+13),radius=2,fill=col)
            text(im,(lx+17,ly),level,15,MUTED)
        left, right, top, base = x+38, px0+524, 304, 514
        for tick in (0,.2,.4,.6,.8):
            y=round(mix(base,top,tick/.8))
            text(im,(left-10,y),f"{tick:.1f}",16,MUTED,anchor="rm")
            line(im,(left,y),(right,y),AXIS if tick==0 else HIRULE)
        for j,(metric, qualifier) in enumerate(metrics):
            center=left+(right-left)*(j+.5)/len(metrics)
            for i,(scores,color) in enumerate(zip(values[name],colors)):
                start=round(center-30+i*10)
                y=round(mix(base,top,scores[j]/.8))
                draw.rectangle((start,y,start+8,base-1),fill=color)
            text(im,(center,525),metric,16,WHITE,True,"ma")
            if qualifier:
                text(im,(center,546),qualifier,14,MUTED,anchor="ma")
        label(im,(left+right)/2,578,takeaway,1,ACCENT_BLUE,20)
    caption(im,"Scores decline predictably as copy-paste crowding or optical blur increases.")
    return im


def pix_virtual_review(t):
    im=shot("ChromoPix / Fig. 3D", "Virtual FISH flags a discordant instance")
    p=ramp(t,1.45,2.55)
    plate(im,SOURCE/"fish-reference.webp",(259,379),(343,343))
    plate(im,SOURCE/"fish-prediction.webp",(643,379),(343,343),p)
    label(im,259,568,"FISH annotation",size=24)
    label(im,643,568,"ChromoPix prediction",p,WHITE,24)
    q=ramp(t,3.1,4.1)
    if q:
        # Center of the discordant FISH polygon in the original 1024-pixel field.
        for x,col in ((259,PALETTE[0]),(643,PALETTE[16])):
            dot(ImageDraw.Draw(im),x+(.856469-.5)*343,379+(.530997-.5)*343,18,None,tone(col,q),2)
    plate(im,STORY/"pix-review-detail.webp",(1019,343),(175,172),q)
    text(im,(1019,442),"FISH annotation  Chr1",23,tone(MUTED,q),anchor="ma")
    text(im,(1019,486),"ChromoPix  Chr17",25,tone(PALETTE[16],q),True,"ma")
    caption(im,"A morphology-based discrepancy calls for review of the assignment.")
    return im


def pix_to_morphology(t):
    im=shot("ChromoPix / morphology", "Follow one chromosome into the shape map")
    p=camera(t,.25,1.65)
    reference=Image.new("RGB",(W,H),BLACK)
    field_view(reference,0.,0.,(640,382),452,ramp(t,1.35,3.05))
    plate(im,SOURCE/"fish-prediction.webp",(640,382),(452,452))
    if p:
        im.paste(blend(im.crop((414,156,866,608)),reference.crop((414,156,866,608)),p),(414,156))
    caption(im,"The labeled mask provides a boundary for measuring shape.")
    return im


def projection_failure(t):
    im = shot("Fig. 5A–B / cross-dimensional test", "Flattening the cell can collapse identities")
    for i, (filename, name) in enumerate((("mip-raw","Live DNA projection"),
                                         ("mip-naive","Direct projection IDs"),
                                         ("mip-optimal","Isolated, optimal projection IDs"))):
        p = ramp(t, i*.75+.1, i*.75+.7)
        x = 248 + i*392
        plate(im, STORY/(filename+".webp"), (x,374),(320,357),p)
        label(im,x,586,name,p,WHITE,23)
    caption(im, "Optimizing the projection partially restores identity structure; the remaining gap is in 3D.")
    return im


@lru_cache(maxsize=1)
def paper_centroids():
    return json.loads((STORY/"identity-centers.json").read_text())


def retrieval_comparison(t):
    im=shot("Fig. 5A–E / live-cell morphology", "How identity order returns in 3D")
    types=(("direct","Direct projection","Centroids collapse"),
           ("optimal","Optimal projection","Partial separation"),
           ("chromoid","ChromoLift + ChromoID","Clearer class order"))
    classes=(*range(12),22,*range(12,22),23)
    for i,(name,title,summary) in enumerate(types):
        x=252+388*i
        p=ramp(t,.15+.35*i,.82+.35*i)
        flow=ramp(t,2.5+i*.78,3.65+i*.78)
        cloud=fitted(STORY/f"identity-{name}.webp",354,354)
        top=np.array((x-cloud.width/2,391-cloud.height/2))
        paste(im,light(cloud,p*(1-.52*flow)),(x,391))
        label(im,x,167,title,p,ACCENT_BLUE if i==2 else WHITE,26)
        label(im,x,584,summary,flow,MUTED,22)
        if not flow:
            continue
        points=np.array(paper_centroids()[name])*cloud.size+top
        if i:
            for j,(a,b) in enumerate(zip(points,points[1:])):
                line(im,tuple(a),tuple(b),tone("#08090d",flow),5)
                line(im,tuple(a),tuple(b),tone(PALETTE[classes[j]],flow),2)
        d=ImageDraw.Draw(im)
        for pos,index in zip(points,classes):
            dot(d,*pos,5,tone(PALETTE[index],flow),tone(WHITE,flow),1)
        if i==2:
            for index,dx,dy in ((0,-15,15),(2,14,12),(7,-10,-19),
                                (12,-4,-18),(17,1,-19),(21,3,-17),(23,18,-12)):
                px,py=points[classes.index(index)]
                text(im,(px+dx,py+dy),CLASS_NAMES[index],17,tone(WHITE,flow),True,"mm")
    caption(im,"Dots are the paper’s chromosome-class centroids. Lines connect them in identity order.")
    return im


def batch_lift(t):
    im = shot("ChromoLift / flow matching", "Lift the descriptors, then build the atlas")
    reference, projection = isolated_views(170,180)
    paste(im,projection,(224,303))
    paste(im,reference,(1056,303))
    label(im,224,447,"2D projections")
    label(im,1056,447,"3D shape descriptors")
    p = camera(t,.8,5.6)
    d=ImageDraw.Draw(im)
    for i in range(11):
        x=400+(i%4)*34
        y=240+(i//4)*55
        line(im,(x,y),(x+380,y+17*np.sin(i)),tone("#6f5a9d",.35),1)
        blend_pos=clamp(p-(i%4)*.047)
        dot(d,mix(x,x+380,blend_pos),mix(y,y+17*np.sin(i),blend_pos),4,PALETTE[i*2])
    label(im,638,447,"Flow matching",1,WHITE,28)
    caption(im,"Self-supervised projection pairs teach the mapping. Compact feature vectors can be lifted in batches.")
    return im


# A short dip separates changes of specimen or scale. Aligned views and
# object-to-point handoffs cut in place so no pair of headlines overlaps.
SCENES = [
    (0,karyotype_open,False),
    (12,living_question,True),
    (22,architecture,True),
    (43,preparation_states,True),
    (51,cross_domain,True),
    (65,lambda t: virtual_fish(t*.92),True),
    (77,lambda t: invariant_learning(t*.95),False),
    (94,pix_cell_lines,True),
    (102,pix_scale,False),
    (110,pix_perturbations,False),
    (114,lambda t: pix_perturbation_charts(),False),
    (120,pix_virtual_review,True),
    (129,pix_to_morphology,False),
    (134,lambda t: morphology(t*1.22),False),
    (141,to_one_point,False),
    (146,lambda t: population(t*1.15),False),
    (154,lambda t: native_comparison(t+4.2),False),
    (157,centroid_comparison,False),
    (163,projection_failure,True),
    (170,lambda t: architecture(t,True),False),
    (173,pose_comparison,True),
    (185,pose_design,True),
    (201,segmentation,False),
    (211,lambda t: lift_training(t*.91),False),
    (222,batch_lift,False),
    (233,atlas_and_match,True),
    (244,retrieval_comparison,False),
    (255,lambda t: live_identity(t,"chr3"),True),
    (262,live_identity,True),
    (269,patient_division,True),
    (282,micromanipulation,True),
    (288,qpcr_chapter,False),
    (294,assay_evidence,False),
    (302,lambda t: treatment_followup(t*.89),True),
    (315,broader_recovery,False),
    (325,closing,True),
]


GUIDE_STAGES = (
    (0, "Overview"),
    (65, "ChromoPix"),
    (129, "Morphology"),
    (163, "ChromoPhy"),
    (170, "ChromoPose"),
    (201, "Tracking"),
    (211, "ChromoLift"),
    (233, "ChromoID"),
    (269, "Applications"),
)
GUIDE_TIMES = tuple(start for start, _ in GUIDE_STAGES)


@lru_cache(maxsize=len(GUIDE_STAGES))
def guide(active):
    strip=Image.new("RGB",(W,GUIDE_HEIGHT),"#0b0f18")
    draw=ImageDraw.Draw(strip)
    draw.line((0,GUIDE_HEIGHT-2,W,GUIDE_HEIGHT-2),fill="#1d273b",width=1)
    slot=(W-88)/len(GUIDE_STAGES)
    for i,(_, title) in enumerate(GUIDE_STAGES):
        center=44+(i+.5)*slot
        if i==active:
            draw.rounded_rectangle((round(center-slot/2+5),12,round(center+slot/2-5),50),
                                   radius=9,fill="#14233f",outline="#3a63a8",width=1)
        ink = "#f2f6ff" if i==active else "#8d9bb5"
        text(strip,(center,31),title,18,ink,i==active,"mm")
    return strip


def render(t):
    for i in range(len(SCENES)-1,-1,-1):
        start,scene,dip=SCENES[i]
        if t<start:
            continue
        local=t-start
        visibility=ramp(local,0,.23) if dip else 1.
        if i+1<len(SCENES) and SCENES[i+1][2]:
            following=SCENES[i+1][0]
            visibility=min(visibility,1-ramp(t,following-.20,following))
        if i == len(SCENES)-1:
            visibility = min(visibility,1-ramp(t,DURATION-.75,DURATION))
        return light(scene(local),visibility)
    raise ValueError(f"Negative video time {t}")


def film_frame(t, scene=None):
    frame=Image.new("RGB",(W,FILM_HEIGHT),BLACK)
    top_bar = guide(bisect_right(GUIDE_TIMES,t)-1).copy()
    # Crisp 2px timeline progress bar along the bottom edge of the guide strip
    progress_w = round(W * clamp(t / DURATION))
    if progress_w > 0:
        ImageDraw.Draw(top_bar).rectangle((0, GUIDE_HEIGHT-2, progress_w, GUIDE_HEIGHT), fill=ACCENT_BLUE)
    frame.paste(top_bar,(0,0))
    frame.paste(render(t) if scene is None else scene,(0,GUIDE_HEIGHT))
    return frame


@lru_cache(maxsize=1)
def credits_backdrop():
    yy, xx = np.mgrid[0:FILM_HEIGHT, 0:W]
    dist = np.hypot((xx - W * 0.5) / (W * 0.48), (yy - FILM_HEIGHT * 0.44) / (FILM_HEIGHT * 0.42))
    glow = np.clip(1.0 - dist, 0.0, 1.0) ** 2.3
    bg = ImageColor.getrgb(BLACK)
    arr = np.zeros((FILM_HEIGHT, W, 3), dtype=np.float32)
    arr[:, :, 0] = bg[0] + glow * 14
    arr[:, :, 1] = bg[1] + glow * 26
    arr[:, :, 2] = bg[2] + glow * 54
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def credits_frame(local_t):
    """Render seamless full-frame 5-second optical darkroom credits (1280x960)."""
    opacity = ramp(local_t, 0.0, 0.9) * (1.0 - ramp(local_t, 4.35, 5.0))
    if opacity <= 0:
        return Image.new("RGB", (W, FILM_HEIGHT), BLACK)
    im = light(credits_backdrop(), opacity)
    reveal = camera(local_t, 0.25, 1.25)
    d = ImageDraw.Draw(im)
    spec = ("#ff555c", "#ffcc00", "#33ff33", "#00d2d6", "#9955ff")
    total_w = 5 * 24 + 4 * 8
    sx0 = W / 2 - total_w * reveal / 2
    cy = FILM_HEIGHT // 2
    for i, col in enumerate(spec):
        x = sx0 + i * 32 * reveal
        bw = max(2, 24 * reveal)
        d.rounded_rectangle((x, cy - 120, x + bw, cy - 115), radius=3, fill=tone(col, opacity))
    text(im, (W / 2, cy - 50), "ChromoWorld", 76, tone(WHITE, opacity), True, "mm")
    text(im, (W / 2, cy + 14), "Chromosome identity in motion", 27, tone(MUTED, opacity), False, "mm")
    text(im, (W / 2, FILM_HEIGHT - 168), "“A Kind Of Hope” by Scott Buckley · CC BY 4.0 · scottbuckley.com.au",
         19, tone("#8896b0", opacity), False, "mm")
    return im


def poster_image():
    image = stage_backdrop().copy()
    card(image, (78, 72, 616, 650), 1., radius=16)
    card(image, (664, 72, 1202, 650), 1., radius=16)
    plate(image, SOURCE / "fish-prediction.webp", (347, 326), (470, 470))
    plate(image, SOURCE / "patient-6.webp", (933, 326), (470, 470))
    d = ImageDraw.Draw(image)
    for cx, title, sub in ((347, "Fixed cell", "ChromoPix · 2D identity"),
                           (933, "Dividing cell", "ChromoPhy · 4D tracking")):
        d.rounded_rectangle((cx - 146, 566, cx + 146, 622), radius=12, fill="#11192a", outline="#283959", width=1)
        text(image, (cx, 586), title, 24, WHITE, True, "mm")
        text(image, (cx, 609), sub, 15, ACCENT_BLUE, False, "mm")
    return film_frame(0, image)


def write_video(path, times, preview=False, credits=None, audio=None, builtin_credits=False):
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    frame_size=(W//2,FILM_HEIGHT//2) if preview else (W,FILM_HEIGHT)
    cmd=[ffmpeg,"-hide_banner","-loglevel","error","-y","-f","rawvideo",
         "-pixel_format","rgb24","-video_size",f"{frame_size[0]}x{frame_size[1]}",
         "-framerate",str(FPS),"-i","pipe:0"]
    has_master = bool(audio) and (bool(credits) or builtin_credits)
    if credits:
        audio_codec = ["-c:a","copy"] if audio.suffix.lower()==".m4a" else ["-c:a","aac","-b:a","192k"]
        cmd += ["-i",str(credits),"-i",str(audio),"-filter_complex",
                "[0:v]setsar=1,format=yuv420p,setpts=PTS-STARTPTS[film];"
                f"[1:v]pad=iw:{FILM_HEIGHT}:0:(oh-ih)/2:{BLACK},setsar=1,format=yuv420p,setpts=PTS-STARTPTS[credit];"
                "[film][credit]concat=n=2:v=1:a=0[v]",
                "-map","[v]","-map","2:a","-t",str(DURATION+5),*audio_codec,
                "-metadata","comment=Music: A Kind Of Hope by Scott Buckley (CC BY 4.0)."]
    elif builtin_credits and audio:
        audio_codec = ["-c:a","copy"] if audio.suffix.lower()==".m4a" else ["-c:a","aac","-b:a","192k"]
        cmd += ["-i",str(audio),"-map","0:v","-map","1:a","-t",str(DURATION+5),*audio_codec,
                "-metadata","comment=Music: A Kind Of Hope by Scott Buckley (CC BY 4.0)."]
    else:
        cmd += ["-an"]
    cmd += ["-c:v","libx264","-preset","medium" if has_master else "fast","-threads","4",
            "-crf","15" if has_master else "19","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for i,t in enumerate(times):
            if i%(10*FPS)==0:
                print(f"Rendering at {t:.1f}s",flush=True)
            im=film_frame(t)
            if preview:
                im=im.resize(frame_size,Image.Resampling.LANCZOS)
            proc.stdin.write(im.tobytes())
        if builtin_credits:
            for ci in range(5 * FPS):
                cf = credits_frame(ci / FPS)
                if preview:
                    cf = cf.resize(frame_size, Image.Resampling.LANCZOS)
                proc.stdin.write(cf.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Introduction video encoding failed")
    subprocess.run([ffmpeg,"-v","error","-xerror","-i",str(path),"-f","null","-"],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview",type=Path,help="Render a short review of the revised transitions")
    parser.add_argument("--output-dir",type=Path,default=ASSETS,help="Destination for the silent movie and poster")
    parser.add_argument("--credits",type=Path,help="Five-second, 1280×720 credits composition")
    parser.add_argument("--builtin-credits",action="store_true",help="Render matching 5-second credits directly in Python")
    parser.add_argument("--audio-master",type=Path,help="Mastered narration and music WAV or AAC in M4A")
    args=parser.parse_args()
    if args.credits and args.builtin_credits:
        parser.error("Use either --credits or --builtin-credits, not both.")
    if bool(args.credits or args.builtin_credits) != bool(args.audio_master):
        parser.error("Pass --audio-master together with --credits or --builtin-credits for the final film.")
    if args.preview:
        ranges=((0.,8.),(198.,217.),(253.,275.))
        times=(i/FPS for a,b in ranges for i in range(round(a*FPS),round(b*FPS)))
        write_video(args.preview,times,preview=True)
        return
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir) as staging:
        poster=Path(staging)/"intro-poster.webp"
        poster_image().save(poster,"WEBP",lossless=True)
        video=Path(staging)/"intro.mp4"
        write_video(video,(i/FPS for i in range(DURATION*FPS)),credits=args.credits,
                    audio=args.audio_master,builtin_credits=args.builtin_credits)
        if args.credits or args.builtin_credits:
            stream = Path(staging)/"intro-stream.webm"
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),"-hide_banner","-loglevel","error","-y",
                            "-i",str(video),"-map","0:v:0","-map","0:a:0","-vf","scale=960:-2:flags=lanczos",
                            "-c:v","libvpx-vp9","-row-mt","1","-tile-columns","1","-cpu-used","5","-threads","6",
                            "-crf","33","-b:v","0","-g","72","-pix_fmt","yuv420p","-c:a","libopus","-b:a","72k",
                            "-reserve_index_space","8192",str(stream)],check=True)
            stream.replace(args.output_dir/stream.name)
        video.replace(args.output_dir/video.name)
        poster.replace(args.output_dir/poster.name)


if __name__ == "__main__":
    main()
